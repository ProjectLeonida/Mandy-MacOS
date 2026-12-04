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
    _121[2u] = _7;
    _121[3u] = _7;
    _60 = uint(_7 != 0u);
    uint _1 = _7 ^ 5u;
    if (_9)
    {
        _121[1u] = _1;
    }
    _121[2u] = _1;
    _121[3u] = _121[3u] + _1;
    _60 = uint(_1 > 3u);
    _121[1u] = _7 * 3u;
    _o = _121[2u] + _121[3u] + _60;
    _121[0u] = _121[1u];
    _o = _o + _121[0u];
}
"""


class DeadStores(unittest.TestCase):
    def test_unit(self):
        new, info = P2.dead_stores(SRC)
        self.assertEqual(info, {"removed": 2})
        self.assertNotIn("_121[2u] = _7;", new)
        self.assertNotIn("_60 = uint(_7 != 0u);", new)
        self.assertIn("_121[3u] = _7;", new)
        self.assertIn("        _121[1u] = _1;", new)
        self.assertEqual(P2.dead_stores(new)[0], new)

    def test_refusals(self):
        for a, b in (("    _121[2u] = _1;\n", "    threadgroup_barrier(mem_flags::mem_threadgroup);\n    _121[2u] = _1;\n"),
                     ("    _121[2u] = _1;\n", "    _96(_o);\n    _121[2u] = _1;\n"),
                     ("    uint _1 = _7 ^ 5u;\n", "    uint _1 = _7 ^ 5u;\n    if (_9)\n    {\n        return;\n    }\n"),
                     ("    _60 = uint(_7 != 0u);\n", "    _60 = uint(_7 != 0u);\n    _o = _121[_7 & 3u];\n")):
            s = SRC.replace(a, b).replace("    _60 = uint(_7 != 0u);\n", "")
            new, info = P2.dead_stores(s)
            self.assertIn("_121[2u] = _7;", new, b)
        s = SRC.replace("_121[2u] = _7;", "_121[2u] = _98(_7);")
        self.assertIn("_121[2u] = _98(_7);", P2.dead_stores(s)[0])

    def test_sim(self):
        self.assertGreater(synth.sim_equal(self, lambda m: P2.dead_stores(m)[0]), 4)

    @unittest.skipUnless(shutil.which("xcrun"), "no Metal")
    def test_gpu(self):
        self.assertGreater(synth.gpu_equal(self, lambda m: P2.dead_stores(m)[0]), 4)


if __name__ == "__main__":
    unittest.main()
