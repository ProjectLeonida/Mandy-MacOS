import shutil
import unittest

import sim  # noqa: F401
import synth

import mspeed_passes2 as P2

SRC = """using namespace metal;

static inline __attribute__((always_inline))
void _100(thread spvUnsafeArray<uint, 4>& _40, uint _7)
{
    spvUnsafeArray<uint, 8> _121 = spvUnsafeArray<uint, 8>({ 1u, 2u, 3u });
    spvUnsafeArray<uint, 4> _122 = spvUnsafeArray<uint, 4>({ 0u, 0u, 0u, 0u });
    spvUnsafeArray<uint, 4> _123 = spvUnsafeArray<uint, 4>({ 0u, 0u, 0u, 0u });
    _121[6u] = _121[1u] + _7;
    _122[_7 & 3u] = 5u;
    _123[1u] = _40[2u];
    _40[0u] = _121[6u] + _121[0u] + _122[1u] + _123[1u];
}
"""


class ScalarRegs(unittest.TestCase):
    def test_unit(self):
        new, info = P2.scalar_regs(SRC)
        self.assertEqual(info["arrays"], 2)
        self.assertIn("uint _121_r0 = 1u;", new)
        self.assertIn("uint _121_r6 = uint(0);", new)
        self.assertIn("_121_r6 = _121_r1 + _7;", new)
        self.assertIn("_123_r1 = _40[2u];", new)
        self.assertEqual(info["refused"], {"_122": "not a constant index"})
        self.assertNotIn("_40_r", new)
        self.assertEqual(P2.scalar_regs(new)[0], new)

    def test_refusals(self):
        for src, arr, why in ((SRC.replace("_121[6u] = ", "_121[9u] = "), "_121", "index 9 out of range"),
                              (SRC.replace("_123[1u] = _40[2u];", "_96(_123);"), "_123", "not a constant index"),
                              (SRC.replace("_123[1u] = _40[2u];", "_96(&_123[1u]);"), "_123", "address taken")):
            new, info = P2.scalar_regs(src)
            self.assertEqual(info["refused"].get(arr), why)
            self.assertIn("spvUnsafeArray<uint, %s> %s" % ("8" if arr == "_121" else "4", arr), new)
        self.assertIn("why", P2.scalar_regs("using namespace metal;\n")[1])

    def test_sim(self):
        self.assertGreater(synth.sim_equal(self, lambda m: P2.scalar_regs(m)[0]), 4)

    @unittest.skipUnless(shutil.which("xcrun"), "no Metal")
    def test_gpu(self):
        self.assertGreater(synth.gpu_equal(self, lambda m: P2.scalar_regs(m)[0]), 4)


if __name__ == "__main__":
    unittest.main()
