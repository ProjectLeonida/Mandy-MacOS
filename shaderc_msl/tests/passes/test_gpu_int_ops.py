import collections
import os
import struct
import subprocess
import sys
import tempfile
import unittest

import mtl
import sim  # noqa: F401

HAVE = sys.platform == "darwin"
M32 = 0xFFFFFFFF
M64 = 0xFFFFFFFFFFFFFFFF
THREADS = 16
GROUPS = 8


def s32(x):
    return x - (1 << 32) if x & 0x80000000 else x


def sext(x, bits):
    x &= (1 << bits) - 1
    return (x | (M32 & ~((1 << bits) - 1))) if x >> (bits - 1) else x


def f32(x):
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def rotl(a, n):
    return ((a << n) | (a >> (32 - n))) & M32 if n else a


def ext_u(a, off, bits):
    return (a >> off) & ((1 << bits) - 1)


def ext_s(a, off, bits):
    return sext(ext_u(a, off, bits), bits) if bits < 32 else a


def ins(base, v, off, bits):
    mask = ((1 << bits) - 1) << off
    return (base & ~mask & M32) | ((v << off) & mask)


def sat_s(x):
    return max(-(1 << 31), min((1 << 31) - 1, x)) & M32


def ctz(a):
    return 32 if a == 0 else (a & -a).bit_length() - 1


def rev(a):
    return int(format(a, "032b")[::-1], 2)


SHAPES = [
    ("raw", "%s", lambda y: y),
    ("bool", "(((%s & 1u) != 0u) ? 4294967295u : 0u)", lambda y: M32 if y & 1 else 0),
    ("short", "uint(int(short(%s)))", lambda y: sext(y, 16)),
    ("ashr16", "uint(int(%s) >> 16)", lambda y: sext(y >> 16, 16)),
    ("zext16", "(%s & 65535u)", lambda y: y & 0xFFFF),
    ("char", "uint(int(char(%s)))", lambda y: sext(y, 8)),
]
OFF = "(b & 15u)"
BITS = "(1u + ((b >> 4u) & 15u))"
BINARY = [
    ("add", "a + b", lambda a, b: (a + b) & M32),
    ("sub", "a - b", lambda a, b: (a - b) & M32),
    ("mul", "a * b", lambda a, b: (a * b) & M32),
    ("udiv", "a / (b | 1u)", lambda a, b: a // (b | 1)),
    ("umod", "a % (b | 1u)", lambda a, b: a % (b | 1)),
    ("and", "a & b", lambda a, b: a & b),
    ("or", "a | b", lambda a, b: a | b),
    ("xor", "a ^ b", lambda a, b: a ^ b),
    ("shl", "a << (b & 31u)", lambda a, b: (a << (b & 31)) & M32),
    ("lshr", "a >> (b & 31u)", lambda a, b: a >> (b & 31)),
    ("ashr", "uint(int(a) >> (b & 31u))", lambda a, b: (s32(a) >> (b & 31)) & M32),
    ("ult", "uint(a < b)", lambda a, b: int(a < b)),
    ("slt", "uint(int(a) < int(b))", lambda a, b: int(s32(a) < s32(b))),
    ("eq", "uint(a == b)", lambda a, b: int(a == b)),
    ("umin", "min(a, b)", lambda a, b: min(a, b)),
    ("umax", "max(a, b)", lambda a, b: max(a, b)),
    ("smin", "uint(min(int(a), int(b)))", lambda a, b: min(s32(a), s32(b)) & M32),
    ("smax", "uint(max(int(a), int(b)))", lambda a, b: max(s32(a), s32(b)) & M32),
    ("umulhi", "mulhi(a, b)", lambda a, b: (a * b) >> 32),
    ("smulhi", "uint(mulhi(int(a), int(b)))", lambda a, b: ((s32(a) * s32(b)) >> 32) & M32),
    ("rotate", "rotate(a, b & 31u)", lambda a, b: rotl(a, b & 31)),
    ("extract_u", "extract_bits(a, %s, %s)" % (OFF, BITS), lambda a, b: ext_u(a, b & 15, 1 + ((b >> 4) & 15))),
    ("extract_s", "uint(extract_bits(int(a), %s, %s))" % (OFF, BITS), lambda a, b: ext_s(a, b & 15, 1 + ((b >> 4) & 15))),
    ("insert_lo", "insert_bits(a, b, 4u, 12u)", lambda a, b: ins(a, b, 4, 12)),
    ("insert_hi", "insert_bits(a, b, 16u, 16u)", lambda a, b: ins(a, b, 16, 16)),
    ("uaddsat", "addsat(a, b)", lambda a, b: min(a + b, M32)),
    ("usubsat", "subsat(a, b)", lambda a, b: max(a - b, 0)),
    ("saddsat", "uint(addsat(int(a), int(b)))", lambda a, b: sat_s(s32(a) + s32(b))),
    ("ssubsat", "uint(subsat(int(a), int(b)))", lambda a, b: sat_s(s32(a) - s32(b))),
    ("absdiff", "absdiff(a, b)", lambda a, b: abs(a - b)),
    ("wide_lo", "uint(ulong(a) * ulong(b))", lambda a, b: (a * b) & M32),
    ("wide_hi", "uint((ulong(a) * ulong(b)) >> 32ul)", lambda a, b: (a * b) >> 32),
    ("swide_hi", "uint((long(int(a)) * long(int(b))) >> 32l)", lambda a, b: ((s32(a) * s32(b)) >> 32) & M32),
    ("pair_shr", "uint(((ulong(a) << 32ul) | ulong(b)) >> ulong(b & 63u))", lambda a, b: (((a << 32) | b) >> (b & 63)) & M32),
    ("sext64_hi", "uint(ulong(long(int(a))) >> 32ul)", lambda a, b: M32 if a & 0x80000000 else 0),
    ("select", "select(a, b, (a & 32768u) != 0u)", lambda a, b: b if a & 0x8000 else a),
]
UNARY = [
    ("not", "~a", lambda a: a ^ M32),
    ("neg", "0u - a", lambda a: (-a) & M32),
    ("abs", "uint(abs(int(a)))", lambda a: abs(s32(a)) & M32),
    ("reverse", "reverse_bits(a)", rev),
    ("ctz", "ctz(a)", ctz),
    ("utof", "as_type<uint>(float(a))", f32),
    ("stof", "as_type<uint>(float(int(a)))", lambda a: f32(s32(a))),
    ("trunc16", "uint(ushort(a))", lambda a: a & 0xFFFF),
    ("sext16", "uint(int(short(a)))", lambda a: sext(a, 16)),
    ("ushr16", "a >> 16u", lambda a: a >> 16),
    ("sshr31", "uint(int(a) >> 31)", lambda a: M32 if a & 0x80000000 else 0),
    ("nonzero", "uint(a != 0u)", lambda a: int(a != 0)),
    ("mul3", "a * 3u", lambda a: (a * 3) & M32),
    ("div7", "a / 7u", lambda a: a // 7),
    ("sdiv7", "uint(int(a) / 7)", lambda a: int(s32(a) / 7) & M32),
    ("to64", "uint(popcount(ulong(a) | 4294967296ul) & 1ul) + uint(ulong(a) >> 16ul)", None),
]
UNARY = [u for u in UNARY if u[2] is not None]
PER = len(BINARY) * len(SHAPES) ** 2 + len(UNARY) * len(SHAPES) + 2


def source():
    out = ["#include <metal_stdlib>", "using namespace metal;", ""]
    for i, (_, expr, _) in enumerate(BINARY):
        out += ["static inline __attribute__((always_inline)) uint b%d(uint a, uint b)" % i, "{", "    return %s;" % expr, "}", ""]
    for i, (_, expr, _) in enumerate(UNARY):
        out += ["static inline __attribute__((always_inline)) uint u%d(uint a)" % i, "{", "    return %s;" % expr, "}", ""]
    out += ["kernel void main0(const device uint* in [[buffer(0)]], device uint* out [[buffer(1)]], uint g [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]])",
            "{",
            "    uint t = (g * %du) + l;" % THREADS,
            "    uint y0 = in[(t * 2u) & 1023u];",
            "    uint y1 = in[((t * 2u) + 1u) & 1023u];",
            "    device uint* o = out + (t * %du);" % PER,
            "    o[0] = y0;",
            "    o[1] = y1;"]
    for i, (_, shape, _) in enumerate(SHAPES):
        out.append("    uint p%d = %s;" % (i, shape % "y0"))
        out.append("    uint q%d = %s;" % (i, shape % "y1"))
    k = 2
    for i in range(len(BINARY)):
        for sa in range(len(SHAPES)):
            for sb in range(len(SHAPES)):
                out.append("    o[%d] = b%d(p%d, q%d);" % (k, i, sa, sb))
                k += 1
    for i in range(len(UNARY)):
        for sa in range(len(SHAPES)):
            out.append("    o[%d] = u%d(p%d);" % (k, i, sa))
            k += 1
    out += ["}", ""]
    return "\n".join(out)


def expect(y0, y1):
    p = [f(y0) for _, _, f in SHAPES]
    q = [f(y1) for _, _, f in SHAPES]
    out = [(None, y0), (None, y1)]
    for name, _, f in BINARY:
        for sa in range(len(SHAPES)):
            for sb in range(len(SHAPES)):
                out.append(((name, SHAPES[sa][0], SHAPES[sb][0]), f(p[sa], q[sb]) & M32))
    for name, _, f in UNARY:
        for sa in range(len(SHAPES)):
            out.append(((name, SHAPES[sa][0], ""), f(p[sa]) & M32))
    return out


def run(lib, seed):
    with tempfile.NamedTemporaryFile(dir=mtl.BUILD, suffix=".bin") as f:
        cmd = [mtl.build_runner(), str(PER * THREADS), str(GROUPS), str(THREADS), str(seed), lib, "--dump", f.name]
        if mtl.LOCK:
            cmd = [mtl.LOCK, "gpu", "60"] + cmd
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1900 if mtl.LOCK else 120)
        if r.returncode not in (0, 1):
            raise RuntimeError("runner rc %d: %s %s" % (r.returncode, r.stdout[-2000:], r.stderr[-2000:]))
        return struct.unpack("<%dI" % (PER * THREADS * GROUPS), f.read())


@unittest.skipUnless(HAVE, "no Metal")
class IntOps(unittest.TestCase):
    def test_integer_ops_by_input_shape(self):
        os.makedirs(mtl.BUILD, exist_ok=True)
        lib, err, _, _ = mtl.compile_text(source())
        self.assertIsNotNone(lib, err[:3000])
        bad, first, checked = collections.Counter(), {}, 0
        for seed in (1, 2, 3, 4):
            got = run(lib, seed)
            for t in range(THREADS * GROUPS):
                row = got[t * PER:(t + 1) * PER]
                for k, (key, v) in enumerate(expect(row[0], row[1])):
                    checked += 1
                    if row[k] != v:
                        bad[key] += 1
                        first.setdefault(key, (row[0], row[1], row[k], v))
        lines = ["%s %s %s: %d wrong, first y0=%08x y1=%08x got=%08x want=%08x" % (k + (n,) + first[k])
                 for k, n in sorted(bad.items())]
        self.assertEqual(lines, [], "%d of %d words wrong\n%s" % (sum(bad.values()), checked, "\n".join(lines[:60])))


if __name__ == "__main__":
    unittest.main()
