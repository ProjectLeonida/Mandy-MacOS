import hashlib
import os
import re
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.abspath(os.path.join(HERE, "..", "..", "tools"))
D3D = os.path.abspath(os.path.join(HERE, "..", "..", "..", "d3d12_metal", "tools"))
for p in (TOOLS, D3D):
    if p not in sys.path:
        sys.path.insert(0, p)
sys.dont_write_bytecode = True
os.environ["SHADERC_PASS_FIXES"] = "1"

CACHE = os.path.join(tempfile.gettempdir(), "msl-passes-sim")
MAIN = """
static uint shim_tab[1024];
template <typename T> void shim_go(void (*f)(Mesh_t, const T&, uint), uint lane)
{
    Mesh_t m;
    f(m, *reinterpret_cast<const T*>(shim_tab), lane);
}
int main(int argc, char** argv)
{
    uint s = argc > 1 ? uint(strtoul(argv[1], 0, 10)) : 1u;
    for (int i = 0; i < 1024; ++i)
    {
        s = s * 1664525u + 1013904223u;
        shim_tab[i] = argc > 2 ? 0u : (s >> 8);
    }
    return shim::run([](uint lane) { shim_go(main0, lane); });
}
"""


def build(msl, main=MAIN):
    os.makedirs(CACHE, exist_ok=True)
    with open(os.path.join(HERE, "shim", "metal_stdlib")) as f:
        shim = f.read()
    src = re.sub(r"(?m)^(\s*)threadgroup (?=[\w<>, ]+ \w+(?:\[\d+\])?;)", r"\1static ", msl) + main
    key = hashlib.sha256((shim + src).encode()).hexdigest()[:24]
    exe = os.path.join(CACHE, key)
    if not os.path.exists(exe):
        tmp = "%s.%d.%d" % (exe, os.getpid(), threading.get_ident())
        cpp = tmp + ".cpp"
        with open(cpp, "w") as f:
            f.write(src)
        defs = ["-D_XOPEN_SOURCE=700", "-D_DARWIN_C_SOURCE"] if sys.platform == "darwin" else []
        try:
            r = subprocess.run(["g++", "-std=c++17", "-O0", "-w", "-ffp-contract=off"] + defs + ["-I", os.path.join(HERE, "shim"), cpp,
                                "-o", tmp + ".part"], capture_output=True, text=True, timeout=300)
            if r.returncode != 0:
                raise RuntimeError("g++: " + r.stderr[:3000])
            os.replace(tmp + ".part", exe)
        finally:
            for p in (cpp, tmp + ".part"):
                if os.path.exists(p):
                    os.remove(p)
    return exe


def run(msl, seed=1, zero=False, main=MAIN):
    exe = build(msl, main)
    r = subprocess.run([exe, str(seed)] + (["z"] if zero else []), capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError("run rc %d: %s" % (r.returncode, r.stderr[:1000]))
    stats = dict(zip(r.stderr.split()[0::2], map(int, r.stderr.split()[1::2])))
    return r.stdout, stats
