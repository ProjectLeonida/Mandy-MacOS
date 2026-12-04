import math
import os
import random
import struct
import sys
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import *
from spv_interp import b2f, f2b, frac_of, is_nan32, round_frac32

M = 0xFFFFFFFF
SPECIAL = [0, 0x80000000, 0x3F800000, 0xBF800000, 0x3F000000, 0xBF000000, 0x3EFFFFFF, 0xBEFFFFFF, 0x3FC00000,
           0x40200000, 0xC0200000, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x7F800001, 0x4F000000,
           0x4EFFFFFF, 0xCF000000, 0xCF000001, 0x4F800000, 0x4F7FFFFF, 0x00000001, 0x80000001, 0x007FFFFF,
           0x00800000, 0x477FE000, 0x477FF000, 0x477FEFFF, 0x387FC000, 0x33800000, 0x33000000, 0x33000001,
           0x7F7FFFFF, 0xFF7FFFFF, 0x4B000000, 0x4B000001, 0x4B7FFFFF, 0xCB000001, 0x3F7FFFFF, 0xBF7FFFFF]


def fvals(rng, n):
    return [rng.choice(SPECIAL) if rng.random() < 0.5 else rng.getrandbits(32) for _ in range(n)]


def sat(q, lo, hi):
    return max(lo, min(hi, q))


def cvt_i(x, rnd, lo, hi):
    if is_nan32(x):
        return 0
    if x & 0x7FFFFFFF == 0x7F800000:
        return (hi if not x >> 31 else lo) & M
    return sat(rnd(frac_of(x)), lo, hi) & M


def f16_bits(q, sign):
    if q == 0:
        return sign << 15
    a = abs(q)
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    e = max(e, -14)
    m = a / Fraction(2) ** (e - 10)
    n = math.floor(m)
    r = m - n
    if r > Fraction(1, 2) or (r == Fraction(1, 2) and n & 1):
        n += 1
    if n >= 1 << 11:
        n >>= 1
        e += 1
    s = (1 if q < 0 else 0) << 15
    if e > 15:
        return s | 0x7C00
    if n < 1 << 10:
        return s | n
    return s | ((e + 15) << 10) | (n & 0x3FF)


def ref_cvt_f16_f32(x):
    if is_nan32(x):
        return "nan16"
    if x & 0x7FFFFFFF == 0x7F800000:
        return 0x7C00 | ((x >> 16) & 0x8000)
    return f16_bits(frac_of(x), x >> 31)


def half_val(h):
    e, m = (h >> 10) & 31, h & 0x3FF
    v = Fraction(m, 1 << 24) if e == 0 else Fraction(m | 0x400) * Fraction(2) ** (e - 25)
    return -v if h >> 15 else v


def ref_cvt_f32_f16(h):
    if (h >> 10) & 31 == 31:
        return "nan" if h & 0x3FF else (0x7F800000 | ((h & 0x8000) << 16))
    return round_frac32(half_val(h), (h & 0x8000) << 16)


def rpi(q):
    return math.floor(q + Fraction(1, 2))


def cvt_sign_sat(x, rnd):
    if (x >> 23) & 0xFF == 0xFF:
        return 0x80000000 if x >> 31 else 0x7FFFFFFF
    if not (x >> 23) & 0xFF:
        x = 0
    return cvt_i(x, rnd, -(1 << 31), (1 << 31) - 1)


VOP1_F = {
    "v_cvt_i32_f32": lambda x: cvt_i(x, math.trunc, -(1 << 31), (1 << 31) - 1),
    "v_cvt_u32_f32": lambda x: cvt_i(x, math.trunc, 0, M),
    "v_cvt_flr_i32_f32": lambda x: cvt_sign_sat(x, math.floor),
    "v_cvt_rpi_i32_f32": lambda x: cvt_sign_sat(x, rpi),
    "v_cvt_f32_i32": lambda x: round_frac32(Fraction(x - (1 << 32) if x >> 31 else x)),
    "v_cvt_f32_u32": lambda x: round_frac32(Fraction(x)),
    "v_cvt_f32_ubyte0": lambda x: round_frac32(Fraction(x & 255)),
    "v_cvt_f32_ubyte1": lambda x: round_frac32(Fraction((x >> 8) & 255)),
    "v_cvt_f32_ubyte2": lambda x: round_frac32(Fraction((x >> 16) & 255)),
    "v_cvt_f32_ubyte3": lambda x: round_frac32(Fraction(x >> 24)),
    "v_cvt_f16_f32": None,
    "v_cvt_f32_f16": lambda x: ref_cvt_f32_f16(x & 0xFFFF),
}


def main(n):
    rng = random.Random(3)
    fails, cases = [], 0
    for op, f in VOP1_F.items():
        for i in range(n):
            x, = fvals(rng, 1)
            if op == "v_cvt_f32_f16" and rng.random() < 0.5:
                x = rng.choice([0x0001, 0x03FF, 0x0400, 0x7BFF, 0x7C00, 0xFC00, 0x7E00, 0x8001, 0x3C00, 0x8000])
            try:
                got, body, ins = run(vop1(op, 1, v(2)), {("v", 2): x})
            except Exception as e:
                fails.append((op, hex(x), f"{type(e).__name__}: {e}"))
                continue
            cases += 1
            g = got.get(("v", 1), 0)
            if op == "v_cvt_f16_f32":
                w = ref_cvt_f16_f32(x)
                ok = (g & 0x7C00 == 0x7C00 and g & 0x3FF) if w == "nan16" else (g & 0xFFFF) == w
            else:
                w = f(x)
                ok = is_nan32(g) if w == "nan" else g == w
            if not ok:
                fails.append((op, hex(x), f"got {g:#x} want {w if isinstance(w, str) else hex(w)}"))
    return fails, cases


if __name__ == "__main__":
    fails, cases = main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
    seen = {}
    for f in fails:
        seen.setdefault(f[0], []).append(f)
    for k, fs in seen.items():
        print("FAIL", k, len(fs), fs[:3])
    print(cases, "cases", len(fails), "failures")
    sys.exit(1 if fails else 0)
