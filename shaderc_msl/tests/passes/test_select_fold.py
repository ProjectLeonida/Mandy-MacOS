import shutil
import unittest

import sim  # noqa: F401
import synth

import mspeed_passes2 as P2

SRC = """using namespace metal;

static inline __attribute__((always_inline))
void _100(thread uint& _o, uint _7, float _8, bool _9)
{
    uint _1 = _9 ? (_7 + 1u) : (_7 + 1u);
    uint _2 = (_7 == (2u & 63u)) ? _1 : 0u;
    uint _3 = ((_7 != _7) && _9) ? 4294967295u : 0u;
    bool _4 = (_8 != _8) && _9;
    uint _5 = (true ? _1 : _2) + (3u << 31u) + (1u << 40u);
    uint _6 = _9 ? _100b(_o) : _100b(_o);
    _o = _1 + _2 + _3 + uint(_4) + _5 + _6;
}
"""


class SelectFold(unittest.TestCase):
    def test_unit(self):
        new, info = P2.select_fold(SRC)
        self.assertIn("uint _1 = (_7 + 1u);", new)
        self.assertIn("uint _2 = (_7 == 2u) ? _1 : 0u;", new)
        self.assertIn("uint _3 = 0u;", new)
        self.assertIn("bool _4 = (_8 != _8) && _9;", new)
        self.assertIn("uint _5 = _1 + 2147483648u + (1u << 40u);", new)
        self.assertIn("uint _6 = _100b(_o);", new)
        self.assertEqual(P2.select_fold(new)[0], new)

    def test_refusals(self):
        src = SRC.replace("(2u & 63u)", "uint(_8)").replace("_9 ? _100b(_o) : _100b(_o)", "_9 ? _100b(_o) : 0u").replace("_9 ? (_7 + 1u) : (_7 + 1u)", "_9 ? _7 : 1u")
        src = src.replace("(_7 != _7)", "(_7 != 1u)").replace("(true ? _1 : _2)", "_1").replace(" + (3u << 31u)", "")
        new, info = P2.select_fold(src)
        self.assertEqual(new, src)
        self.assertEqual(info["why"], "nothing to fold")

    def test_sim(self):
        self.assertGreater(synth.sim_equal(self, lambda m: P2.select_fold(m)[0]), 3)

    @unittest.skipUnless(shutil.which("xcrun"), "no Metal")
    def test_gpu(self):
        self.assertGreater(synth.gpu_equal(self, lambda m: P2.select_fold(m)[0]), 3)


if __name__ == "__main__":
    unittest.main()
