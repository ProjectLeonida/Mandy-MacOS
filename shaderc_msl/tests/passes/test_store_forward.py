import shutil
import unittest

import sim  # noqa: F401
import synth

import mspeed_passes2 as P2

SRC = """using namespace metal;

static inline __attribute__((always_inline))
void _100(thread uint& _o, uint _7, bool _9)
{
    spvUnsafeArray<uint, 4> _121 = spvUnsafeArray<uint, 4>({ 0u, 0u, 0u, 0u });
    uint _60 = 0u;
    bool _61 = false;
    uint _1 = _7 << 6u;
    _121[2u] = _1;
    uint _2 = _121[2u];
    if (_9)
    {
        uint _3 = _2 + 1u;
        _121[1u] = _3;
        _o = _121[1u];
    }
    _o = _o + _121[1u] + _121[2u];
    _60 = _7;
    _7 = 3u;
    _o = _o + _60;
    _121[3u] = 5u;
    _61 = _9;
    _121[0u] = _61;
    _o = _o + _121[0u];
    for (uint _4 = 0u; _4 < 2u; _4++)
    {
        _o = _o + _121[3u];
        _121[3u] = _o;
    }
}
"""


class StoreForward(unittest.TestCase):
    def test_unit(self):
        new, info = P2.store_forward(SRC)
        self.assertEqual(info, {"forwarded": 4})
        self.assertIn("uint _2 = _1;", new)
        self.assertIn("        _o = _3;", new)
        self.assertIn("    _o = _o + _121[1u] + _1;", new)
        self.assertIn("    _o = _o + _60;", new)
        self.assertIn("    _121[0u] = _9;\n    _o = _o + _121[0u];", new)
        self.assertIn("        _o = _o + _121[3u];", new)
        self.assertEqual(P2.store_forward(new)[0], new)

    def test_refusals(self):
        s = SRC.replace("    uint _2 = _121[2u];\n", "    _1 = 4u;\n    uint _2 = _121[2u];\n")
        self.assertIn("uint _2 = _121[2u];", P2.store_forward(s)[0])
        s = SRC.replace("    uint _2 = _121[2u];\n", "    threadgroup_barrier(mem_flags::mem_threadgroup);\n    uint _2 = _121[2u];\n")
        self.assertIn("uint _2 = _121[2u];", P2.store_forward(s)[0])
        self.assertIn("why", P2.store_forward("using namespace metal;\n")[1])

    def test_sim(self):
        progs = synth.corpus2() + [("cse%d" % s, P2.scalar_regs(synth.cs_program(s))[0]) for s in range(3)]
        self.assertGreater(synth.sim_equal(self, lambda m: P2.store_forward(m)[0], progs), 4)

    @unittest.skipUnless(shutil.which("xcrun"), "no Metal")
    def test_gpu(self):
        progs = synth.corpus2() + [("cse%d" % s, P2.scalar_regs(synth.cs_program(s))[0]) for s in range(3)]
        self.assertGreater(synth.gpu_equal(self, lambda m: P2.store_forward(m)[0], progs), 4)


if __name__ == "__main__":
    unittest.main()
