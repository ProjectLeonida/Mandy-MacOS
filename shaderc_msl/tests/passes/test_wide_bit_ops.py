import os
import struct
import sys
import tempfile
import unittest
from unittest import mock

import mtl
import sim  # noqa: F401

import bit_ops
import shaderc_msl as R

HAVE = sys.platform == "darwin"
SLOTS = 32
SOURCE = """#include <metal_stdlib>
using namespace metal;

template<typename T>
inline T spvFindUMSB(T x)
{
    return select(clz(T(0)) - (clz(x) + T(1)), T(-1), x == T(0));
}

kernel void main0(const device uint* in [[buffer(0)]], device uint* out [[buffer(1)]], uint g [[threadgroup_position_in_grid]], uint l [[thread_index_in_threadgroup]])
{
    uint y = in[(l + (g * 128u)) & 1023u];
    device uint* o = out + ((g * %du) + (l * 32u));
    bool c = y != 0u;
    uint s0 = c ? 4294967295u : 0u;
    uint s1 = uint(int(short(y)));
    uint s2 = uint(int(y) >> 16);
    uint s3 = ~s0;
    uint s4 = uint(int(char(y)));
    ulong w = c ? 18446744073709551615ul : 0ul;
    o[0] = y;
    o[1] = popcount(s0);
    o[2] = popcount(s1);
    o[3] = popcount(s2);
    o[4] = popcount(s3);
    o[5] = popcount(s4);
    o[6] = popcount(y);
    o[7] = clz(s0);
    o[8] = clz(s1);
    o[9] = clz(s2);
    o[10] = clz(s3);
    o[11] = clz(s4);
    o[12] = clz(y);
    o[13] = uint(popcount(int(s1)));
    o[14] = uint(clz(int(s2)));
    uint2 p = popcount(uint2(s0, s1));
    uint2 q = clz(uint2(s1, s2));
    o[15] = p.x;
    o[16] = p.y;
    o[17] = q.x;
    o[18] = q.y;
    o[19] = uint(popcount(w));
    o[20] = uint(clz(w));
    o[21] = spvFindUMSB(s1);
    o[22] = uint(spvFindUMSB(int(s2)));
    o[23] = popcount(s0) + popcount(s0);
    int3 r = clz(int3(int(s0), int(s1), int(y)));
    o[24] = uint(r.x);
    o[25] = uint(r.y);
    o[26] = uint(r.z);
    o[27] = uint(popcount(long(w)));
    o[28] = uint(clz(ulong(y) << 20ul));
}
""" % mtl.WORDS


def pc(x):
    return bin(x).count("1")


def clz(x, bits=32):
    return bits - x.bit_length()


def sext(x, bits):
    x &= (1 << bits) - 1
    return (x | (0xFFFFFFFF & ~((1 << bits) - 1))) if x >> (bits - 1) else x


def umsb(x):
    return 0xFFFFFFFF if x == 0 else x.bit_length() - 1


def want(y):
    s0 = 0xFFFFFFFF if y else 0
    s1 = sext(y, 16)
    s2 = sext(y >> 16, 16)
    s3 = s0 ^ 0xFFFFFFFF
    s4 = sext(y, 8)
    w = 0xFFFFFFFFFFFFFFFF if y else 0
    return [y, pc(s0), pc(s1), pc(s2), pc(s3), pc(s4), pc(y), clz(s0), clz(s1), clz(s2), clz(s3), clz(s4), clz(y),
            pc(s1), clz(s2), pc(s0), pc(s1), clz(s1), clz(s2), pc(w), clz(w, 64), umsb(s1), umsb(s2), 2 * pc(s0),
            clz(s0), clz(s1), clz(y), pc(w), clz((y << 20) & 0xFFFFFFFFFFFFFFFF, 64)]


def module(*insts):
    words = [0x07230203, 0x00010600, 0, 100, 0]
    for op, operands in insts:
        words.append(((len(operands) + 1) << 16) | op)
        words += operands
    return words


def name(text):
    b = text.encode() + b"\0"
    b += b"\0" * (-len(b) % 4)
    return list(struct.unpack("<%dI" % (len(b) // 4), b))


class Rewrite(unittest.TestCase):
    def test_renames_and_helpers(self):
        t, n = bit_ops.rewrite(SOURCE)
        self.assertEqual(n, SOURCE.count("popcount(") + SOURCE.count("clz("))
        body = t.split(bit_ops.helpers(), 1)
        self.assertEqual(len(body), 2)
        self.assertNotRegex(body[1], r"(?<![\w.])(popcount|clz)\(")
        self.assertEqual(body[1].count("spvPopcount("), SOURCE.count("popcount("))
        self.assertEqual(body[1].count("spvClz("), SOURCE.count("clz("))
        self.assertTrue(body[0].endswith(bit_ops.MARK))

    def test_idempotent(self):
        t, _ = bit_ops.rewrite(SOURCE)
        self.assertEqual(bit_ops.rewrite(t), (t, 0))

    def test_untouched(self):
        plain = "#include <metal_stdlib>\nusing namespace metal;\n\nuint f(uint x)\n{\n    return ctz(x) + my_popcount(x) + s.clz(x);\n}\n"
        self.assertEqual(bit_ops.rewrite(plain), (plain, 0))

    def test_no_mark(self):
        with self.assertRaises(RuntimeError):
            bit_ops.rewrite("uint f(uint x)\n{\n    return popcount(x);\n}\n")

    def test_helper_types(self):
        h = bit_ops.helpers()
        for t in ("uint", "int", "uint2", "int2", "uint3", "int3", "uint4", "int4", "ulong", "long"):
            self.assertIn(" %s spvPopcount(%s x)" % (t, t), h)
            self.assertIn(" %s spvClz(%s x)" % (t, t), h)
        self.assertEqual(h.count("template<typename T>"), 2)


class Uses(unittest.TestCase):
    def test_bit_count(self):
        self.assertTrue(bit_ops.uses(module((bit_ops.OP_BIT_COUNT, [1, 2, 3]))))

    def test_find_msb(self):
        imp = (bit_ops.OP_EXT_IMPORT, [7] + name("GLSL.std.450"))
        for inst, hit in ((bit_ops.FIND_UMSB, True), (bit_ops.FIND_SMSB, True), (73, False), (26, False)):
            self.assertEqual(bit_ops.uses(module(imp, (bit_ops.OP_EXT_INST, [1, 2, 7, inst, 3]))), hit, inst)

    def test_other_set(self):
        imp = (bit_ops.OP_EXT_IMPORT, [7] + name("NonSemantic.Shader.DebugInfo.100"))
        self.assertFalse(bit_ops.uses(module(imp, (bit_ops.OP_EXT_INST, [1, 2, 7, bit_ops.FIND_UMSB, 3]))))

    def test_none(self):
        self.assertFalse(bit_ops.uses(module((61, [1, 2, 3]), (62, [2, 3]))))


class Recipe(unittest.TestCase):
    def passes(self, words, opts):
        return [p["pass"] for p in R.prepare(words, "cs", opts)[1]]

    def test_prepare(self):
        hit = module((bit_ops.OP_BIT_COUNT, [1, 2, 3]))
        miss = module((61, [1, 2, 3]))
        with mock.patch.object(R, "WIDE_BIT_OPS", True):
            self.assertIn("wide_bit_ops", self.passes(hit, {}))
            self.assertNotIn("wide_bit_ops", self.passes(hit, {"wide_bit_ops": False}))
            self.assertNotIn("wide_bit_ops", self.passes(miss, {}))
        with mock.patch.object(R, "WIDE_BIT_OPS", False):
            self.assertNotIn("wide_bit_ops", self.passes(hit, {}))
            self.assertIn("wide_bit_ops", self.passes(hit, {"wide_bit_ops": True}))
            self.assertNotIn("wide_bit_ops", self.passes(miss, {"wide_bit_ops": True}))

    def test_fixups(self):
        on = [{"pass": "wide_bit_ops", "level": "msl", "version": bit_ops.VERSION}]
        text, info = R.msl_fixups(SOURCE, on)
        self.assertEqual(text, bit_ops.rewrite(SOURCE)[0])
        self.assertEqual(info["wide_bit_ops_sites"], bit_ops.rewrite(SOURCE)[1])
        self.assertEqual(R.msl_fixups(SOURCE, []), (None, {}))


@unittest.skipUnless(HAVE, "no Metal")
class Gpu(unittest.TestCase):
    def run_lib(self, lib, seed):
        with tempfile.NamedTemporaryFile(dir=mtl.BUILD, suffix=".bin") as f:
            mtl.gpu([lib], [seed], groups=2, dump=f.name)
            return struct.unpack("<%dI" % (2 * mtl.WORDS), f.read())

    def bad(self, got):
        out = []
        for g in range(2):
            for l in range(128):
                at = g * mtl.WORDS + l * SLOTS
                w = want(got[at])
                for k, v in enumerate(w):
                    if got[at + k] != v:
                        out.append((g, l, k, got[at], got[at + k], v))
        return out

    def test_fixed_matches_reference(self):
        os.makedirs(mtl.BUILD, exist_ok=True)
        lib, err, _, _ = mtl.compile_text(bit_ops.rewrite(SOURCE)[0])
        self.assertIsNotNone(lib, err[:2000])
        raw, err, _, _ = mtl.compile_text(SOURCE)
        self.assertIsNotNone(raw, err[:2000])
        zero = 0
        for seed in (1, 2, 3, "z"):
            got = self.run_lib(lib, seed)
            zero += sum(got[g * mtl.WORDS + l * SLOTS] == 0 for g in range(2) for l in range(128))
            bad = self.bad(got)
            self.assertEqual(bad, [], "seed %s: %d wrong, first %r" % (seed, len(bad), bad[:4]))
            n = len(self.bad(self.run_lib(raw, seed)))
            print("wide_bit_ops seed %s: builtin popcount/clz wrong in %d of %d words on this GPU" % (seed, n, 2 * 128 * 29))
        self.assertGreater(zero, 0)


if __name__ == "__main__":
    unittest.main()
