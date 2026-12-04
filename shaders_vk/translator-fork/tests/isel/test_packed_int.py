import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import *
from ref import sx

M = 0xFFFFFFFF
EDGE16 = [0, 1, 2, 15, 16, 17, 0x7FFF, 0x8000, 0x8001, 0xFFFF, 0xFFFE, 0x00FF, 0xFF00, 0x0F0F]


def word(rng):
    if rng.random() < 0.5:
        return rng.choice(EDGE16) | (rng.choice(EDGE16) << 16)
    if rng.random() < 0.3:
        return rng.choice([0x80808080, 0x7F7F7F7F, 0xFFFFFFFF, 0x88888888, 0x77777777, 0x80007FFF, 0x7FFF8000])
    return rng.getrandbits(32)


def halves(x):
    return x & 0xFFFF, x >> 16


def sel(x, opsel_bit, opsel_hi_bit):
    lo, hi = halves(x)
    return (hi if opsel_bit else lo), (hi if opsel_hi_bit else lo)


def sat(v, signed, w):
    lo, hi = (-(1 << (w - 1)), (1 << (w - 1)) - 1) if signed else (0, (1 << w) - 1)
    return max(lo, min(hi, v)) & ((1 << w) - 1)


PK = {
    "v_pk_add_u16": (False, lambda a, b, c: a + b),
    "v_pk_sub_u16": (False, lambda a, b, c: a - b),
    "v_pk_add_i16": (True, lambda a, b, c: a + b),
    "v_pk_sub_i16": (True, lambda a, b, c: a - b),
    "v_pk_mul_lo_u16": (False, lambda a, b, c: a * b),
    "v_pk_max_i16": (True, lambda a, b, c: max(a, b)),
    "v_pk_min_i16": (True, lambda a, b, c: min(a, b)),
    "v_pk_max_u16": (False, lambda a, b, c: max(a, b)),
    "v_pk_min_u16": (False, lambda a, b, c: min(a, b)),
    "v_pk_mad_u16": (False, lambda a, b, c: a * b + c),
    "v_pk_mad_i16": (True, lambda a, b, c: a * b + c),
    "v_pk_lshlrev_b16": (False, lambda a, b, c: b << (a & 15)),
    "v_pk_lshrrev_b16": (False, lambda a, b, c: b >> (a & 15)),
    "v_pk_ashrrev_i16": (None, lambda a, b, c: sx(b, 16) >> (a & 15)),
}
CLAMPS = {"v_pk_add_u16", "v_pk_sub_u16", "v_pk_add_i16", "v_pk_sub_i16", "v_pk_mad_u16", "v_pk_mad_i16"}


def pk_ref(op, x, y, z, op_sel, op_sel_hi, clamp):
    signed, f = PK[op]
    out = 0
    for i in (0, 1):
        vals = []
        for k, s in enumerate((x, y, z)):
            lo, hi = sel(s, (op_sel >> k) & 1, (op_sel_hi >> k) & 1)
            h = hi if i else lo
            vals.append(sx(h, 16) if signed else h)
        r = f(*vals)
        r = sat(r, signed, 16) if clamp else r & 0xFFFF
        out |= r << (16 * i)
    return out


DOT = {
    "v_dot2_i32_i16": (16, True), "v_dot2_u32_u16": (16, False), "v_dot4_i32_i8": (8, True),
    "v_dot4_u32_u8": (8, False), "v_dot8_i32_i4": (4, True), "v_dot8_u32_u4": (4, False),
}


def dot_ref(op, x, y, acc, clamp):
    w, signed = DOT[op]
    s = 0
    for k in range(32 // w):
        a, b = (x >> (w * k)) & ((1 << w) - 1), (y >> (w * k)) & ((1 << w) - 1)
        if signed:
            a, b = sx(a, w), sx(b, w)
        s += a * b
    s += sx(acc, 32) if signed else acc
    return sat(s, signed, 32) if clamp else s & M


def main(n):
    rng = random.Random(11)
    fails, cases, refused = [], 0, {}

    def go(name, words, regs, want):
        nonlocal cases
        try:
            got, body, ins = run(words, regs)
        except R.Unsupported as e:
            refused[name] = str(e)
            return
        except Exception as e:
            fails.append((name, f"{type(e).__name__}: {e}"))
            return
        cases += 1
        g = got.get(("v", 1), 0)
        if g != want:
            fails.append((name, {k: hex(x) for k, x in regs.items()}, f"got {g:#x} want {want:#x}"))

    for op in PK:
        nsrc = 3 if "mad" in op else 2
        for _ in range(n):
            x, y, z = word(rng), word(rng), word(rng)
            op_sel = rng.randrange(1 << nsrc) if rng.random() < 0.5 else 0
            op_sel_hi = rng.randrange(1 << nsrc) if rng.random() < 0.5 else 7
            if nsrc == 2:
                op_sel_hi |= 4
            clamp = int(op in CLAMPS and rng.random() < 0.4)
            go(f"{op} op_sel={op_sel} hi={op_sel_hi} clamp={clamp}",
               vop3p(op, 1, v(2), v(3), v(4) if nsrc == 3 else 0x80, clamp=clamp, op_sel=op_sel, op_sel_hi=op_sel_hi),
               {("v", 2): x, ("v", 3): y, ("v", 4): z}, pk_ref(op, x, y, z, op_sel, op_sel_hi, clamp))
    for op in DOT:
        for _ in range(n):
            x, y, acc = word(rng), word(rng), word(rng)
            if rng.random() < 0.3:
                acc = rng.choice([0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x7FFFFF00, 0x80000100])
            clamp = int(rng.random() < 0.5)
            opsel, opsel_hi = 0, 7
            if op == "v_dot4_i32_i8" and rng.random() < 0.6:
                opsel, opsel_hi = rng.randrange(4), rng.randrange(4) | 4
            ex = sel(x, opsel & 1, opsel_hi & 1)
            ey = sel(y, (opsel >> 1) & 1, (opsel_hi >> 1) & 1)
            want = dot_ref(op, ex[0] | (ex[1] << 16), ey[0] | (ey[1] << 16), acc, clamp)
            go(f"{op} op_sel={opsel} hi={opsel_hi} clamp={clamp}",
               vop3p(op, 1, v(2), v(3), v(4), clamp=clamp, op_sel=opsel, op_sel_hi=opsel_hi),
               {("v", 2): x, ("v", 3): y, ("v", 4): acc}, want)
    return fails, cases, refused


if __name__ == "__main__":
    fails, cases, refused = main(int(sys.argv[1]) if len(sys.argv) > 1 else 150)
    seen = set()
    for f in fails:
        k = f[0].split()[0]
        if k not in seen:
            seen.add(k)
            print("FAIL", f)
    for k, e in sorted(refused.items())[:20]:
        print("refused", k, "-", e)
    print(cases, "cases", len(fails), "failures", len(refused), "refused forms")
    sys.exit(1 if fails else 0)
