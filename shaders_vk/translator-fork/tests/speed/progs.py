import hashlib
import json
import os
import random
import struct
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
TESTS = os.path.dirname(HERE)
for d in ("isel", "e2e", "wave"):
    sys.path.insert(0, os.path.join(TESTS, d))

import asm  # noqa: E402
import gen  # noqa: E402
import prog as P  # noqa: E402
import scaling  # noqa: E402
import synth  # noqa: E402
import test_fuzz  # noqa: E402
import digest as WD  # noqa: E402
import rdna2_decode as D  # noqa: E402

BASE = dict(valu=8, cmp=4, salu=4, maskop=4, rfl=3, mem=4, count=1)
E2E = {
    "flat": dict(w=dict(BASE, cmpx=1, half=1, wide=1, uni=2, gates=2, execop=1)),
    "loop": dict(w=dict(BASE, loop=3, cmpx=1, wide=1, uni=1, gates=1, execop=1)),
    "lane": dict(w=dict(BASE, rlane=10, loop=1, uni=2, half=1), spill=True),
    "lds": dict(w=dict(BASE, lds=12, bar=4, loop=1)),
    "dpp": dict(w=dict(BASE, dpp=10, half=1, uni=1)),
    "exec": dict(w=dict(BASE, execop=4, cmp=6, if_exec=8, if_else=3, maskop=2, loop=1)),
    "uni": dict(w=dict(BASE, uni=10, gates=6, short_if=4, cmpx=1)),
    "burst": dict(w=dict(BASE, burst=8, rlane=4, uni=2), spill=True),
    "water": dict(w=dict(BASE, water=6)),
    "brk": dict(w=dict(BASE, brk=8, if_exec=3)),
}
E2E_SIZES = (6, 12, 60)
E2E_BIG = (("loop", 500), ("exec", 400), ("water", 300), ("lds", 500), ("uni", 600))
SYNTH = ((40, 0), (40, 1), (300, 0), (300, 1), (1200, 0), (1200, 1), (3500, 0), (3500, 1), (6000, 1))
WAVE_SIZES = (8, 60)
WAVE_BIG = ((2, 400, 5), (6, 300, 5), (4, 350, 4))
SHAPES = (("straight", 500), ("diamonds", 450), ("nested", 60), ("loops", 500), ("nested_loops", 40),
          ("waterfalls", 300))
BIG = ((400, 1), (900, 3))


def listing(root, name, code, threads, rsrc2, wave32):
    text, _ = D.disasm_bytes(code, name=name)
    with open(os.path.join(root, "disasm", name + ".s"), "w", encoding="utf-8", newline="\n") as f:
        f.write("; %s code 0x0..0x0 (synthetic)\n" % name + text)
    with open(os.path.join(root, "fspx", name + ".json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"rsrc2": rsrc2, "threads": [threads, 1, 1], "wave32": wave32}, f)
    return sum(1 for line in text.splitlines() if line.startswith("\t"))


def programs():
    for n, w64 in SYNTH:
        w = synth.program(n, seed=n + w64, wave64=bool(w64), dump=True)
        yield "cs_synth_%d_w%d" % (n, 64 if w64 else 32), struct.pack("<%dI" % len(w), *w), 64, 16 << 15, not w64
    for profile in sorted(E2E):
        p = E2E[profile]
        for k, n in enumerate(E2E_SIZES):
            rng = random.Random("%s/%d" % (profile, n))
            lay = P.Layout(2, (64, 128, 192)[k])
            text, g = P.build(rng, lay, p["w"], n=n, spill=p.get("spill", False))
            yield "cs_e2e_%s_%d" % (profile, n), P.words(text), lay.threads, P.rsrc2(P.lds_bytes(g, lay)), False
    for profile, n in E2E_BIG:
        p = E2E[profile]
        rng = random.Random("%s/big" % profile)
        lay = P.Layout(2, 128 if profile in ("lds", "water") else 64)
        text, g = P.build(rng, lay, p["w"], n=n, depth=4, spill=p.get("spill", False))
        yield "cs_e2e_%s_%d" % (profile, n), P.words(text), lay.threads, P.rsrc2(P.lds_bytes(g, lay)), False
    for k, w in enumerate(test_fuzz.PROFILES):
        for n in WAVE_SIZES:
            text = gen.program(random.Random(100 * k + n), w, n=n, init=True)
            yield "cs_wave_p%d_%d" % (k, n), asm.assemble(text)[0], 64 if n < 60 else 128, P.rsrc2(0), False
    for k, n, depth in WAVE_BIG:
        text = gen.program(random.Random(7000 + k), test_fuzz.PROFILES[k], n=n, depth=depth, init=True)
        yield "cs_wave_p%d_%d" % (k, n), asm.assemble(text)[0], 64, P.rsrc2(0), False
    for seed in range(4):
        text = gen.waterfall(random.Random(seed))
        yield "cs_wfall_%d" % seed, asm.assemble(text)[0], 64, P.rsrc2(0), False
    by_name = dict((s[0], s[1]) for s in scaling.SHAPES)
    for name, n in SHAPES:
        text = "\n".join(by_name[name](n) + ["s_endpgm"])
        yield "cs_shape_%s_%d" % (name, n), asm.assemble(text)[0], 64, P.rsrc2(0), False
    for n, depth in BIG:
        yield "cs_big_%d_x%d" % (n, depth), asm.assemble(WD.big(n, depth))[0], 64, P.rsrc2(0), False


def main(root):
    os.makedirs(os.path.join(root, "disasm"), exist_ok=True)
    os.makedirs(os.path.join(root, "fspx"), exist_ok=True)
    rows = []
    for name, code, threads, rsrc2, wave32 in programs():
        rows.append((name, listing(root, name, code, threads, rsrc2, wave32), threads, wave32))
    h = hashlib.sha256()
    for sub in ("disasm", "fspx"):
        for f in sorted(os.listdir(os.path.join(root, sub))):
            with open(os.path.join(root, sub, f), "rb") as fh:
                h.update(f.encode() + b"\0" + fh.read() + b"\0")
    with open(os.path.join(root, "set.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("set %s\n" % h.hexdigest())
        for row in rows:
            f.write("%s %d insns, %d threads, wave%d\n" % (row[0], row[1], row[2], 32 if row[3] else 64))
    print("%d programs, %d instructions, %d over 3000, set %s" % (
        len(rows), sum(r[1] for r in rows), sum(1 for r in rows if r[1] > 3000), h.hexdigest()[:16]))


if __name__ == "__main__":
    main(sys.argv[1])
