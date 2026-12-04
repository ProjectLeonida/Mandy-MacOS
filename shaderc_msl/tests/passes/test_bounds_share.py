import shutil
import unittest

import sim  # noqa: F401
import synth

import mspeed_passes2 as P2

COND = "_66 && ((_2 == 0u) ? (_1 < _121[3u]) : (_121[3u] != 0u))"
SRC = """using namespace metal;

static inline __attribute__((always_inline))
void _100(thread uint& _o, const device uint* _10, uint _1, uint _2, bool _66)
{
    spvUnsafeArray<uint, 4> _121 = spvUnsafeArray<uint, 4>({ 0u, 7u, 0u, 9u });
    uint _5 = 0u;
    if (%(c)s)
    {
        _5 = _10[_1];
    }
    _121[1u] = _5;
    if (%(c)s)
    {
        _5 = _5 + _10[_1 + 1u];
    }
    _121[3u] = _5;
    if (%(c)s)
    {
        _5 = _5 + 1u;
    }
    _o = _5 + _121[1u];
}
""" % {"c": COND}


class BoundsShare(unittest.TestCase):
    def test_unit(self):
        new, info = P2.bounds_share(SRC)
        self.assertEqual(info, {"shared": 1, "conditions": 1})
        self.assertIn("    bool _mspeed_bc0 = %s;\n    if (_mspeed_bc0)" % COND, new)
        self.assertEqual(new.count("if (_mspeed_bc0)"), 2)
        self.assertEqual(new.count("if (%s)" % COND), 1)
        self.assertEqual(P2.bounds_share(new)[0], new)

    def test_refusals(self):
        src = SRC.replace("    _121[1u] = _5;\n", "    _2 = _5;\n")
        for s in (src, SRC.replace("_121[3u])", "_10[3u])").replace("(_121[3u] != 0u)", "(_10[3u] != 0u)")):
            new, info = P2.bounds_share(s)
            self.assertEqual(new, s)
            self.assertEqual(info["why"], "no repeated condition with unchanged operands")

    def test_sim(self):
        progs = [(n, P2.seg_cse(m)[0]) for n, m in synth.corpus2()]
        self.assertGreater(synth.sim_equal(self, lambda m: P2.bounds_share(m)[0], progs), 4)

    @unittest.skipUnless(shutil.which("xcrun"), "no Metal")
    def test_gpu(self):
        progs = [(n, P2.seg_cse(m)[0]) for n, m in synth.corpus2()]
        self.assertGreater(synth.gpu_equal(self, lambda m: P2.bounds_share(m)[0], progs), 4)


if __name__ == "__main__":
    unittest.main()
