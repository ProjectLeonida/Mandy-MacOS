import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import *
from spv_interp import Interp, b2f, is_nan32

M = 0xFFFFFFFF
VALS = [0, 0x80000000, 0x3F800000, 0xBF800000, 0x40000000, 0xC0000000, 0x7F800000, 0xFF800000, 0x7FC00000,
        0xFFC00000, 0x00000001, 0x80000001, 0x7F7FFFFF, 0xFF7FFFFF, 0x3F000000, 0xBF000000, 0x00800000, 0x80800000]

CMP = {
    "f": lambda x, y, u: False, "lt": lambda x, y, u: not u and x < y, "eq": lambda x, y, u: not u and x == y,
    "le": lambda x, y, u: not u and x <= y, "gt": lambda x, y, u: not u and x > y,
    "lg": lambda x, y, u: not u and x != y, "ge": lambda x, y, u: not u and x >= y,
    "o": lambda x, y, u: not u, "u": lambda x, y, u: u, "nge": lambda x, y, u: u or not x >= y,
    "nlg": lambda x, y, u: u or x == y, "ngt": lambda x, y, u: u or not x > y,
    "nle": lambda x, y, u: u or not x <= y, "neq": lambda x, y, u: u or x != y,
    "nlt": lambda x, y, u: u or not x < y, "tru": lambda x, y, u: True,
}


def fval(u):
    return b2f(u)


def fma_ref(a, b, c):
    if is_nan32(a) or is_nan32(b) or is_nan32(c):
        return "nan"
    return Interp({}).fma32(a, b, c)


def neg(u, bit):
    return u ^ 0x80000000 if bit else u


def main(n):
    rng = random.Random(5)
    fails, cases = [], 0

    def pick():
        return rng.choice(VALS) if rng.random() < 0.7 else rng.getrandbits(32)

    for nm, f in CMP.items():
        op = f"v_cmp_{nm}_f32"
        if op not in OPS["VOPC"]:
            continue
        for _ in range(n):
            x, y = pick(), pick()
            got, _, _ = run(vopc(op, v(2), 3), {("v", 2): x, ("v", 3): y})
            un = bool(is_nan32(x) or is_nan32(y))
            want = M if f(fval(x), fval(y), un) else 0
            cases += 1
            if got.get(("n", "%vcc")) != want:
                fails.append((op, hex(x), hex(y), f"got {got.get(('n', '%vcc'))} want {want:#x}"))
    for _ in range(n * 4):
        a, b, c = pick(), pick(), pick()
        if rng.random() < 0.5:
            c = rng.choice([0, 0x80000000])
            a = rng.choice([0, 0x80000000, a])
        ng = rng.randrange(8)
        got, _, _ = run(vop3("v_fma_f32", 1, v(2), v(3), v(4), neg=ng), {("v", 2): a, ("v", 3): b, ("v", 4): c})
        g = got.get(("v", 1))
        w = fma_ref(neg(a, ng & 1), neg(b, ng & 2), neg(c, ng & 4))
        cases += 1
        if (w == "nan" and not is_nan32(g)) or (w != "nan" and g != w):
            fails.append(("v_fma_f32 neg", ng, hex(a), hex(b), hex(c), f"got {g:#x} want {w}"))
    for _ in range(n * 2):
        a, b = pick(), pick()
        if rng.random() < 0.4:
            b = a ^ rng.choice([0, 0x80000000])
        ng = rng.randrange(4)
        got, _, _ = run(vop3("v_add_f32", 1, v(2), v(3), neg=ng), {("v", 2): a, ("v", 3): b})
        g = got.get(("v", 1))
        x, y = neg(a, ng & 1), neg(b, ng & 2)
        w = "nan" if is_nan32(x) or is_nan32(y) else Interp({}).fma32(x, 0x3F800000, y)
        cases += 1
        if (w == "nan" and not is_nan32(g)) or (w != "nan" and g != w):
            fails.append(("v_add_f32 neg", ng, hex(a), hex(b), f"got {g:#x} want {w:#x}"))
    return fails, cases


if __name__ == "__main__":
    fails, cases = main(int(sys.argv[1]) if len(sys.argv) > 1 else 120)
    seen = {}
    for f in fails:
        seen.setdefault(f[0], []).append(f)
    for k, fs in seen.items():
        print("FAIL", k, len(fs), fs[:3])
    print(cases, "cases", len(fails), "failures")
    sys.exit(1 if fails else 0)
