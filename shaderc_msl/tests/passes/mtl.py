import hashlib
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import sim

ROOT = os.path.abspath(os.path.join(sim.HERE, "..", "..", ".."))
BUILD = os.path.join(ROOT, "build", "msl-passes-arm64")
CACHE = os.path.join(BUILD, "mtl")
TOOLS = sim.TOOLS
sys.path.insert(0, TOOLS)
import shaderc_msl as R  # noqa: E402

STD = R.RECIPE["std"]
FLAGS = R.RECIPE["metal"]
WORDS = 4096 + 400
ROUNDS = 4096

PRELUDE = """
template<typename T, size_t Num>
struct spvUnsafeArray
{
    T elements[Num ? Num : 1];

    thread T& operator [] (size_t pos) thread { return elements[pos]; }
    constexpr const thread T& operator [] (size_t pos) const thread { return elements[pos]; }

    device T& operator [] (size_t pos) device { return elements[pos]; }
    constexpr const device T& operator [] (size_t pos) const device { return elements[pos]; }

    constexpr const constant T& operator [] (size_t pos) const constant { return elements[pos]; }

    threadgroup T& operator [] (size_t pos) threadgroup { return elements[pos]; }
    constexpr const threadgroup T& operator [] (size_t pos) const threadgroup { return elements[pos]; }
};

template<typename T>
inline T spvFindLSB(T x)
{
    return select(ctz(x), T(-1), x == T(0));
}

template<typename T>
inline ulong spvBase(const device T& t)
{
    return reinterpret_cast<ulong>(&t);
}

struct Mesh_t
{
    device uint* o;
    uint l;
    void set_index(uint i, uint v) thread
    {
        o[i < 1000u ? ((l * 32u) + i) : (4096u + (i - 1000u))] = v;
    }
};
"""

ENTRY = "[[mesh]] void main0(Mesh_t spvMesh, "


def kernel(msl):
    if ENTRY not in msl or "using namespace metal;\n" not in msl:
        raise ValueError("not a synthetic program")
    msl = msl.replace("using namespace metal;\n", "using namespace metal;\n" + PRELUDE, 1)
    msl = msl.replace(ENTRY, "kernel void main0(device uint* _mo [[buffer(1)]], uint _mg [[threadgroup_position_in_grid]], ", 1)
    first = msl.index("\n{", msl.index("kernel void main0(")) + 2
    msl = msl[:first] + "\n    Mesh_t spvMesh = { _mo + (_mg * %du), gl_LocalInvocationIndex };" % WORDS + msl[first:]
    end = msl.index("\n}\n", first)
    zero, at = [], None
    for m in re.finditer(r"\n    threadgroup (?:spvUnsafeArray<uint, (\d+)> (\w+)|uint (\w+)\[(\d+)\]);", msl[:end]):
        if m.start() < first:
            continue
        name, size = (m.group(2), m.group(1)) if m.group(2) else (m.group(3), m.group(4))
        zero.append("    for (uint _mz = gl_LocalInvocationIndex; _mz < %su; _mz += 128u)\n    {\n        %s[_mz] = 0u;\n    }\n" % (size, name))
        at = m.end() + 1
    if zero:
        msl = msl[:at] + "".join(zero) + "    threadgroup_barrier(mem_flags::mem_threadgroup);\n" + msl[at:]
    n = [0]

    def bound(m):
        n[0] += 1
        lim = ROUNDS if m.group(1) == "    " else 65538
        v = "_mguard%d" % n[0]
        return "\n%sfor (uint %s = 0u; %s < %du; %s++)\n" % (m.group(1), v, v, lim, v)

    return re.sub(r"\n(\s*)for \(;;\)\n", bound, msl)


def compile_text(src, opt=None):
    os.makedirs(CACHE, exist_ok=True)
    key = hashlib.sha256((STD + " ".join(FLAGS) + str(opt) + src).encode()).hexdigest()[:24]
    lib = os.path.join(CACHE, key + ".metallib")
    meta = lib + ".t"
    if os.path.exists(lib) and os.path.exists(meta):
        with open(meta) as f:
            return lib, "", float(f.read()), os.path.getsize(lib)
    tmp = os.path.join(CACHE, "%s.%d.%d" % (key, os.getpid(), threading.get_ident()))
    with open(tmp + ".metal", "w") as f:
        f.write(src)
    cmd = ["xcrun", "metal", "-std=" + STD] + FLAGS + ([opt] if opt else []) + [tmp + ".metal", "-o", tmp + ".air"]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    dt = time.perf_counter() - t0
    try:
        if r.returncode != 0:
            return None, r.stderr, dt, 0
        r2 = subprocess.run(["xcrun", "metallib", tmp + ".air", "-o", lib], capture_output=True, text=True, timeout=600)
        if r2.returncode != 0:
            return None, r2.stderr, dt, 0
        with open(meta, "w") as f:
            f.write("%.4f" % dt)
        return lib, "", dt, os.path.getsize(lib)
    finally:
        for ext in (".metal", ".air"):
            if os.path.exists(tmp + ext):
                os.remove(tmp + ext)


def compile_msl(msl, opt=None):
    return compile_text(kernel(msl), opt)


def clear():
    shutil.rmtree(CACHE, ignore_errors=True)


LOCK = os.environ.get("GTA6RT_GPU_LOCK")
RUNNER = os.path.join(BUILD, "runner")


def build_runner():
    src = os.path.join(sim.HERE, "runner.mm")
    if os.path.exists(RUNNER) and os.path.getmtime(RUNNER) > os.path.getmtime(src):
        return RUNNER
    r = subprocess.run(["clang++", "-std=c++17", "-O2", "-fobjc-arc", "-arch", "arm64", "-framework", "Metal", "-framework",
                        "Foundation", src, "-o", RUNNER + ".part"], capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError("clang++: " + r.stderr[:3000])
    os.replace(RUNNER + ".part", RUNNER)
    return RUNNER


def gpu(libs, seeds, groups=4, regs=None, timed=0, reps=1, dump=None, secs=30):
    cmd = [build_runner(), str(WORDS), str(groups), "128", ",".join(map(str, seeds))] + list(libs)
    cmd += ["--regs", str(regs if regs is not None else WORDS)]
    if timed:
        cmd += ["--time", str(timed), "--reps", str(reps)]
    if dump:
        cmd += ["--dump", dump]
    if LOCK:
        cmd = [LOCK, "gpu", str(secs)] + cmd
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=1900 if LOCK else secs + 60)
    if r.returncode not in (0, 1):
        raise RuntimeError("runner rc %d: %s %s" % (r.returncode, r.stdout[-2000:], r.stderr[-2000:]))
    diffs, times = {}, {}
    for line in r.stdout.splitlines():
        f = line.split()
        if f[0] == "diff":
            diffs[(f[1], int(f[2]))] = (int(f[3]), int(f[4]))
        elif f[0] == "time":
            times[int(f[1])] = (float(f[3]), float(f[5]), float(f[7]))
    return diffs, times
