import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import *
import ref

EDGE = [0, 1, 2, 3, 7, 8, 15, 16, 24, 31, 32, 33, 63, 64, 0xFF, 0x80, 0x7FFF, 0x8000, 0xFFFF, 0x10000, 0x7FFFFF,
        0x800000, 0xFFFFFF, 0x1000000, 0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFE, 0xFFFFFFFF, 0x0C0D0E0F,
        0x00FF00FF]


def values(rng, n):
    out = []
    for _ in range(n):
        out.append(rng.choice(EDGE) if rng.random() < 0.6 else rng.getrandbits(32))
    return out


def check(name, words, regs, want, fails):
    try:
        got, body, ins = run(words, regs)
    except Exception as e:
        fails.append((name, regs, f"{type(e).__name__}: {e}"))
        return
    for k, w in want.items():
        if w == "skip" or w is None:
            continue
        g = got.get(k, 0)
        if g != w:
            fails.append((name, {kk: hex(x) for kk, x in regs.items() if isinstance(x, int)},
                          f"{k}: got {g:#x} want {w:#x}"))
            return


def main(n=60, seed=1, only=None):
    rng = random.Random(seed)
    fails = []
    counts = {}

    def want_ops(table):
        return [k for k in table if (only is None or k in only)]

    for op in want_ops(ref.VOP2):
        if op not in OPS["VOP2"]:
            continue
        for _ in range(n):
            a, b = values(rng, 2)
            check(op, vop2(op, 1, v(2), 3), {("v", 2): a, ("v", 3): b}, {("v", 1): ref.VOP2[op](a, b)["d"]}, fails)
            counts[op] = counts.get(op, 0) + 1
    for op in want_ops(ref.VOP2_CI):
        for _ in range(n):
            a, b = values(rng, 2)
            c = rng.choice([0, 1])
            d, co = ref.VOP2_CI[op](a, b, c)
            check(op, vop2(op, 1, v(2), 3), {("v", 2): a, ("v", 3): b, ("n", "%vcc"): ref.mask(c)},
                  {("v", 1): d, ("n", "%vcc"): ref.mask(co)}, fails)
            counts[op] = counts.get(op, 0) + 1
    for op in want_ops(ref.VOP3B):
        for _ in range(n):
            a, b = values(rng, 2)
            d, co = ref.VOP3B[op](a, b)
            check(op, vop3(op, 1, v(2), v(3), sdst=10), {("v", 2): a, ("v", 3): b},
                  {("v", 1): d, ("s", 10): ref.mask(co)}, fails)
            counts[op] = counts.get(op, 0) + 1
    for op in want_ops(ref.VOP1):
        if ref.VOP1[op] is None:
            continue
        for _ in range(n):
            a, = values(rng, 1)
            check(op, vop1(op, 1, v(2)), {("v", 2): a}, {("v", 1): ref.VOP1[op](a)["d"]}, fails)
            counts[op] = counts.get(op, 0) + 1
    for op in want_ops(ref.VOP3):
        if ref.VOP3[op] is None or op not in OPS["VOP3"]:
            continue
        for _ in range(n):
            a, b, c = values(rng, 3)
            if op == "v_perm_b32" and rng.random() < 0.7:
                c = int.from_bytes(bytes(rng.randrange(16) for _ in range(4)), "little")
            check(op, vop3(op, 1, v(2), v(3), v(4)), {("v", 2): a, ("v", 3): b, ("v", 4): c},
                  {("v", 1): ref.VOP3[op](a, b, c)["d"]}, fails)
            counts[op] = counts.get(op, 0) + 1
    for op in want_ops(ref.VOP3_CLAMP):
        for _ in range(n):
            a, b = values(rng, 2)
            check(op + " clamp", vop3(op, 1, v(2), v(3), clamp=1), {("v", 2): a, ("v", 3): b},
                  {("v", 1): ref.VOP3_CLAMP[op](a, b)}, fails)
            counts[op + " clamp"] = counts.get(op + " clamp", 0) + 1
    for op in want_ops(ref.SOP2):
        if op not in OPS["SOP2"]:
            continue
        for _ in range(n):
            a, b = values(rng, 2)
            c = rng.choice([0, 1])
            d, scc = ref.SOP2[op](a, b, c)
            if scc == "nz":
                scc = int(d != 0) if d != "skip" else None
            check(op, sop2(op, 1, 2, 3), {("s", 2): a, ("s", 3): b, ("n", "%scc"): c},
                  {("s", 1): d, ("n", "%scc"): scc if scc is not None else None}, fails)
            counts[op] = counts.get(op, 0) + 1
    for op in want_ops(ref.SOP1):
        if op not in OPS["SOP1"]:
            continue
        for _ in range(n):
            a, = values(rng, 1)
            c = rng.choice([0, 1])
            d, scc = ref.SOP1[op](a, c)
            check(op, sop1(op, 1, 2), {("s", 2): a, ("n", "%scc"): c}, {("s", 1): d, ("n", "%scc"): scc}, fails)
            counts[op] = counts.get(op, 0) + 1
    for op in want_ops(ref.SOPC):
        for _ in range(n):
            a, b = values(rng, 2)
            check(op, sopc(op, 2, 3), {("s", 2): a, ("s", 3): b}, {("n", "%scc"): int(ref.SOPC[op](a, b))}, fails)
            counts[op] = counts.get(op, 0) + 1
    for op in want_ops(ref.VOPC_I):
        if op not in OPS["VOPC"]:
            continue
        for _ in range(n):
            a, b = values(rng, 2)
            check(op, vopc(op, v(2), 3), {("v", 2): a, ("v", 3): b}, {("n", "%vcc"): ref.mask(ref.VOPC_I[op](a, b))},
                  fails)
            counts[op] = counts.get(op, 0) + 1
    return fails, counts


if __name__ == "__main__":
    only = set(sys.argv[1].split(",")) if len(sys.argv) > 1 and sys.argv[1] else None
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    fails, counts = main(n, 1, only)
    seen = set()
    for f in fails:
        if f[0] in seen:
            continue
        seen.add(f[0])
        print("FAIL", f)
    print(len(counts), "ops", sum(counts.values()), "cases", len(fails), "failures")
    sys.exit(1 if fails else 0)
