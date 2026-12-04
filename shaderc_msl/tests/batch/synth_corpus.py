import json
import os
import shutil
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TOOLS = os.path.join(ROOT, "shaderc_msl", "tools")
FORK = os.path.join(ROOT, "shaders_vk", "translator-fork")
SPEED = os.path.join(FORK, "tests", "speed")
FLAGS = ["--no-asm", "--assembler", "python", "--no-validate", "--loop-limit", "397", "--wave64-emulate",
         "--f16-interp-fallback"]


def translate(dst, names=None):
    if SPEED not in sys.path:
        sys.path.insert(0, SPEED)
    import progs
    root = os.path.join(dst, "src")
    os.makedirs(os.path.join(root, "disasm"), exist_ok=True)
    os.makedirs(os.path.join(root, "fspx"), exist_ok=True)
    want = set(names) if names else None
    for name, code, threads, rsrc2, wave32 in progs.programs():
        if want is None or name in want:
            progs.listing(root, name, code, threads, rsrc2, wave32)
    out = os.path.join(dst, "spirv")
    r = subprocess.run([sys.executable, "-I", "-B", os.path.join(FORK, "tools", "rdna2spirv.py"),
                        os.path.join(root, "disasm"), "--out", out] + FLAGS, capture_output=True, text=True)
    if not os.path.exists(os.path.join(out, "index.json")):
        raise RuntimeError("rdna2spirv: " + (r.stdout + r.stderr)[-600:])
    shutil.rmtree(root, ignore_errors=True)
    return out


def with_generator(blob, gen):
    w = list(struct.unpack("<%dI" % (len(blob) // 4), blob))
    w[2] = gen
    return struct.pack("<%dI" % len(w), *w)


def add_dupes(spirv, gen_dupes=0, copy_dupes=0, sources=None):
    index = json.load(open(os.path.join(spirv, "index.json")))
    base = sorted(sources or [k for k in index if "_g" not in k and "_c" not in k],
                  key=lambda k: os.path.getsize(os.path.join(spirv, k + ".spv")))
    made = []
    for i in range(gen_dupes):
        k = base[(3 * i) % len(base)]
        n = "%s_g%d" % (k, i)
        blob = open(os.path.join(spirv, k + ".spv"), "rb").read()
        open(os.path.join(spirv, n + ".spv"), "wb").write(with_generator(blob, 0x00080000 + i + 1))
        index[n] = index[k]
        made.append(n)
    for i in range(copy_dupes):
        k = base[-1 - i % len(base)]
        n = "%s_c%d" % (k, i)
        shutil.copyfile(os.path.join(spirv, k + ".spv"), os.path.join(spirv, n + ".spv"))
        index[n] = index[k]
        made.append(n)
    json.dump(index, open(os.path.join(spirv, "index.json"), "w"), indent=1, sort_keys=True)
    return made


def make(dst, names=None, gen_dupes=0, copy_dupes=0):
    out = translate(dst, names)
    add_dupes(out, gen_dupes, copy_dupes)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("dst")
    ap.add_argument("--names", default="")
    ap.add_argument("--from-spirv", default="")
    ap.add_argument("--max-kb", type=int, default=0)
    ap.add_argument("--gen-dupes", type=int, default=0)
    ap.add_argument("--copy-dupes", type=int, default=0)
    a = ap.parse_args()
    if a.from_spirv:
        out = os.path.join(a.dst, "spirv")
        os.makedirs(out, exist_ok=True)
        index = json.load(open(os.path.join(a.from_spirv, "index.json")))
        keep = {}
        for k, v in index.items():
            p = os.path.join(a.from_spirv, k + ".spv")
            if not a.max_kb or os.path.getsize(p) <= a.max_kb * 1024:
                shutil.copyfile(p, os.path.join(out, k + ".spv"))
                keep[k] = v
        json.dump(keep, open(os.path.join(out, "index.json"), "w"), indent=1, sort_keys=True)
        made = add_dupes(out, a.gen_dupes, a.copy_dupes)
    else:
        out = translate(a.dst, [x for x in a.names.split(",") if x] or None)
        made = add_dupes(out, a.gen_dupes, a.copy_dupes)
    n = len(json.load(open(os.path.join(out, "index.json"))))
    mb = sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out) if f.endswith(".spv")) / 2**20
    print("%s: %d shaders (%d dupes), %.1f MB SPIR-V" % (out, n, len(made), mb))


if __name__ == "__main__":
    main()
