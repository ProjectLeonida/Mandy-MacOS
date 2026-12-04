import gzip
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys

import prog as P

HERE = os.path.dirname(os.path.realpath(__file__))
FORK = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(os.path.dirname(FORK))
TOOLS = os.path.join(FORK, "tools")
sys.path.insert(0, os.path.join(REPO, "shaderc_msl", "tools"))
os.environ["RDNA_ANALYSIS_FIXES"] = "1"
os.environ["RDNA_LANES_WIDE"] = "1"
os.environ["SHADERC_WIDE_BIT_OPS"] = "1"

import rdna2_decode as D  # noqa: E402
import shaderc_msl as S  # noqa: E402

BUILD = os.environ.get("E2E_BUILD", os.path.join(REPO, "build", "e2e-shader-arm64"))
LOCK = os.environ.get("GTA6RT_GPU_LOCK")
RUNNER = os.path.join(BUILD, "e2e_run")
BASE = ["--wave64-emulate", "--f16-interp-fallback"]
LOOP = 397


def free_gib():
    st = os.statvfs(REPO)
    return st.f_bavail * st.f_frsize / 2 ** 30


def ready(need=2.0):
    g = free_gib()
    if g < need:
        raise SystemExit("stop: %.2f GiB free, under %.1f" % (g, need))
    return g


def build_runner():
    src = os.path.join(HERE, "runner.mm")
    if os.path.exists(RUNNER) and os.path.getmtime(RUNNER) >= os.path.getmtime(src):
        return
    ready(2.5)
    os.makedirs(BUILD, exist_ok=True)
    subprocess.run(["nice", "-n", "10", "xcrun", "clang++", "-std=c++20", "-O2", "-fobjc-arc", "-arch", "arm64", src,
                    "-framework", "Metal", "-framework", "Foundation", "-o", RUNNER], check=True)


def listing(root, name, text, threads, lds=0):
    os.makedirs(os.path.join(root, "disasm"), exist_ok=True)
    os.makedirs(os.path.join(root, "fspx"), exist_ok=True)
    out, _ = D.disasm_bytes(P.words(text), name=name)
    with open(os.path.join(root, "disasm", name + ".s"), "w") as f:
        f.write("; %s code 0x0..0x0 (synthetic)\n" % name + out)
    with open(os.path.join(root, "fspx", name + ".json"), "w") as f:
        json.dump({"rsrc2": P.rsrc2(lds), "threads": [threads, 1, 1], "wave32": False}, f)


def translate(root, tag, flags, loop=LOOP):
    out = os.path.join(root, "spv-" + tag)
    shutil.rmtree(out, ignore_errors=True)
    cmd = [sys.executable, "-I", "-B", os.path.join(TOOLS, "rdna2spirv.py"), os.path.join(root, "disasm"), "--out", out,
           "--no-asm", "--loop-limit", str(loop)] + BASE + list(flags)
    r = subprocess.run(["nice", "-n", "10"] + cmd, capture_output=True, text=True)
    index = {}
    if os.path.exists(os.path.join(out, "index.json")):
        with open(os.path.join(out, "index.json")) as f:
            index = json.load(f)
    return out, index, r.stdout + r.stderr


def digest(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def metal(spv, keep=False):
    cas = os.path.join(BUILD, "cas")
    r = S.compile_one(spv, "cs", cas, {"translator": None}, {}, tmp=os.path.join(BUILD, "tmp", str(os.getpid())),
                      keep_msl=keep)
    if r.get("status") == "ok":
        r["lib"] = os.path.join(cas, r["key"][:2], r["key"] + ".metallib")
    return r


def msl(rec):
    p = os.path.join(BUILD, "cas", rec["key"][:2], rec["key"] + ".metal.gz")
    with gzip.open(p) as f:
        return f.read().decode()


def drop(rec):
    d = os.path.join(BUILD, "cas", rec["key"][:2])
    for ext in (".metallib", ".json", ".metal.gz"):
        try:
            os.remove(os.path.join(d, rec["key"] + ext))
        except OSError:
            pass


def gpu(jobs, seconds=60, tag="jobs"):
    build_runner()
    os.makedirs(os.path.join(BUILD, "jobs"), exist_ok=True)
    path = os.path.join(BUILD, "jobs", "%s-%d.json" % (tag, os.getpid()))
    with open(path, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    try:
        if LOCK:
            r = subprocess.run([LOCK, "gpu", str(seconds), RUNNER, path], capture_output=True, text=True)
        else:
            r = subprocess.run([RUNNER, path], capture_output=True, text=True, timeout=seconds)
    except subprocess.TimeoutExpired as e:
        r = subprocess.CompletedProcess(e.cmd, 142, e.stdout or "", e.stderr or "")
        if isinstance(r.stdout, bytes):
            r.stdout, r.stderr = r.stdout.decode(errors="replace"), (e.stderr or b"").decode(errors="replace")
    os.remove(path)
    res = []
    for line in r.stdout.splitlines():
        try:
            res.append(json.loads(line))
        except ValueError:
            res.append({"result": "BAD_LINE", "error": line[:200]})
    while len(res) < len(jobs):
        res.append({"result": "NO_RESULT", "error": "rc %d %s" % (r.returncode, r.stderr[-200:])})
    return res


def heap_file(lay, seed, root):
    d = os.path.join(root, "heap")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "%s-%d.bin" % (lay.key(), seed))
    init = lay.init(seed)
    if not os.path.exists(path):
        with open(path, "wb") as f:
            f.write(init)
    return path, init


def job(ident, lib, lay, heap, push, out_file=None, push_index=0, threads=None):
    j = {"id": ident, "lib": lib, "threads": [threads or lay.threads, 1, 1], "groups": [lay.groups, 1, 1], "push": push,
         "push_index": push_index, "va0": P.VA0, "heap": {"bytes": lay.heap, "file": heap, "fill": P.FILL},
         "out_off": lay.out, "out_bytes": lay.out_bytes, "limit_s": 2.0}
    if out_file:
        j["out_file"] = out_file
    return j


def read_out(path):
    with open(path, "rb") as f:
        b = f.read()
    return list(struct.unpack("<%dI" % (len(b) // 4), b))


def diff(want, got, limit=8):
    bad = []
    for i, (x, y) in enumerate(zip(want, got)):
        if x != y:
            lane, slot = divmod(i, P.ROW)
            bad.append((lane >> 6, lane & 63, slot, x, y))
    return len(bad), bad[:limit]


TOK = re.compile(r"\b(?:for|while|do)\b|[(){};]")


def word(w):
    return re.compile(r"(?<![\w.])%s(?!\w)" % re.escape(w))


def reason(index, text, name):
    e = index.get(name)
    if isinstance(e, dict) and (e.get("error") or e.get("status")):
        return str(e.get("error") or e.get("status"))[:300]
    hits = [x for x in text.splitlines() if name in x]
    return (hits[-1] if hits else text[-300:])[:300]
