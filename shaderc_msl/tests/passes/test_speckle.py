import unittest

import sim

import speckle_msl as S

WRITE = "    %s.write(uint4(_lo, _hi, 1554098974u, 1688666460u), uint2(_x, uint(_y[2])));\n"
CAST = "(*static_cast<const device texture2d<ulong, access::read_write>*>(static_cast<const device void*>(&%s)))"
CALL = ".atomic_max(uint2(_x, uint(_y[2])), (ulong(_hi) << 32) | ulong(_lo));\n"


class Speckle(unittest.TestCase):
    def one(self, recv):
        src = "void f()\n{\n    uint a = 1u;\n" + WRITE % recv + "    _t[1].write(uint4(1u, 2u, 3u, 4u), uint2(0u));\n}\n"
        out, n = S.atomic64_texture(src)
        self.assertEqual(n, 1)
        self.assertEqual(out, "void f()\n{\n    uint a = 1u;\n    " + CAST % recv + CALL +
                         "    _t[1].write(uint4(1u, 2u, 3u, 4u), uint2(0u));\n}\n")

    def test_subscript(self):
        self.one("_tex[_idx[3] + 1u]")

    def test_member_chain(self):
        self.one("spvDescriptorSet0._m0[_idx]")
        self.one("_a[2]._m1[_idx]")

    def test_marker_left(self):
        with self.assertRaises(ValueError):
            S.atomic64_texture("    uint a = 1688666460u;\n")

    def test_early_fragment_tests(self):
        out, n = S.early_fragment_tests("struct o\n{\n};\nfragment o main0()\n{\n}\n")
        self.assertEqual((out.count("[[early_fragment_tests]] fragment o main0()"), n), (1, 1))
        with self.assertRaises(ValueError):
            S.early_fragment_tests("fragment o main0()\n{\n}\nstruct o\n{\n    float d [[depth(any)]];\n};\n")


if __name__ == "__main__":
    unittest.main()
