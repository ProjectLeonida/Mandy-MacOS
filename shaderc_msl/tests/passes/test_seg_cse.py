import shutil
import unittest

import sim  # noqa: F401
import synth

import mspeed_passes2 as P2

SRC = """using namespace metal;

static inline __attribute__((always_inline))
void _100(thread uint& _o, uint _7)
{
    spvUnsafeArray<uint, 4> _121 = spvUnsafeArray<uint, 4>({ 0u, 0u, 0u, 0u });
    _121[1u] = _7;
    uint _1 = extract_bits(_121[1u], 16u, 14u);
    uint _2 = _1 * 3u;
    _121[2u] = 9u;
    uint _3 = extract_bits(_121[1u], 16u, 14u);
    uint _4 = _3 * 3u;
    uint _5 = _4;
    _121[1u] = _5;
    uint _6 = extract_bits(_121[1u], 16u, 14u);
    if (_7 > 3u)
    {
        uint _8 = _6 + 1u;
        _o = _8;
    }
    uint _9 = _6 + 1u;
    for (uint _10 = 0u; _10 < 2u; _10++)
    {
        uint _11 = _9 * 5u;
        uint _12 = _9 * 5u;
        _o = _o + _11 + _12;
    }
    uint _13 = _9 * 5u;
    _o = _o + _2 + _4 + _5 + _9 + _13;
}
"""


class SegCse(unittest.TestCase):
    def test_unit(self):
        new, info = P2.seg_cse(SRC)
        self.assertEqual(info, {"cse": 3, "copies": 1})
        for gone in ("uint _3 ", "uint _4 ", "uint _5 ", "uint _12 "):
            self.assertNotIn(gone, new)
        self.assertIn("_121[1u] = _2;", new)
        self.assertIn("uint _6 = extract_bits(_121[1u], 16u, 14u);", new)
        self.assertIn("uint _9 = _6 + 1u;", new)
        self.assertIn("uint _13 = _9 * 5u;", new)
        self.assertIn("_o = _o + _11 + _11;", new)
        self.assertIn("_o = _o + _2 + _2 + _2 + _9 + _13;", new)
        self.assertEqual(P2.seg_cse(new)[0], new)

    def test_refusals(self):
        src = SRC.replace("    _121[2u] = 9u;\n", "    _121[1u] = 9u;\n").replace("uint _5 = _4;", "uint _5 = _4;\n    _4 = 1u;")
        new, info = P2.seg_cse(src)
        self.assertIn("uint _3 = extract_bits(_121[1u], 16u, 14u);", new)
        self.assertIn("uint _5 = _4;", new)
        self.assertIn("why", P2.seg_cse("using namespace metal;\n")[1])

    def test_sim(self):
        self.assertGreater(synth.sim_equal(self, lambda m: P2.seg_cse(m)[0]), 4)

    @unittest.skipUnless(shutil.which("xcrun"), "no Metal")
    def test_gpu(self):
        self.assertGreater(synth.gpu_equal(self, lambda m: P2.seg_cse(m)[0]), 4)


if __name__ == "__main__":
    unittest.main()
