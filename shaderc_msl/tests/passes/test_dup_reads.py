import os
import unittest

import sim
import synth
import synth_dup

import mspeed_passes as MP

SEEDS = range(int(os.environ.get("MSL_PASSES_DUP_SEEDS", "40")))

FIXED = """    uint _a = _90(_44[0u], _44[1u], 7u, 7u, 4294967295u, 4294967295u, 4294967295u, 4294967295u, _10);
    uint _t = _44[0u] + 3u;
    _40[2u] = _40[2u] + _a;
    uint _b = _90(_44[0u], _44[1u], 7u, 7u, 4294967295u, 4294967295u, 4294967295u, 4294967295u, _10);
    uint _u = _44[0u] + 3u;
    uint _c = _90(_u, _t, 7u, 7u, 4294967295u, 4294967295u, 4294967295u, 4294967295u, _10);
    uint _d = _90(_t, _t, 7u, 7u, 4294967295u, 4294967295u, 4294967295u, 4294967295u, _10);
    _44[1u] = _b;
    uint _e = _90(_44[0u], _44[1u], 7u, 7u, 4294967295u, 4294967295u, 4294967295u, 4294967295u, _10);
    uint _f = _90(_t, _u, 7u, 7u, 4294967295u, 4294967295u, 4294967295u, 4294967295u, _10);
    if (_e > _f)
    {
        uint _g = _90(_t, _t, 7u, 7u, 4294967295u, 4294967295u, 4294967295u, 4294967295u, _10);
        _60 = _60 + _g;
    }
    uint _m = _44[2u];
    uint _h1 = _90(_m, 7u, 7u, 7u, 4294967295u, 4294967295u, 4294967295u, 4294967295u, _10);
    _96(_m);
    uint _h2 = _90(_m, 7u, 7u, 7u, 4294967295u, 4294967295u, 4294967295u, 4294967295u, _10);
    uint _h3 = _90(_44[3u], 7u, 7u, 7u, 4294967295u, 4294967295u, 4294967295u, 4294967295u, _10);
    _96(_44[3u]);
    uint _h4 = _90(_44[3u], 7u, 7u, 7u, 4294967295u, 4294967295u, 4294967295u, 4294967295u, _10);
    _60 = _60 + _a + _b + _c + _d + _e + _f + _h1 + _h2 + _h3 + _h4;
"""


def fixed():
    msl = synth_dup.program(0, 0)
    return msl.replace("    uint _60 = 0u;\n    _40[15u] = _60;", "    uint _60 = 0u;\n" + FIXED + "    _40[15u] = _60;")


class DupReads(unittest.TestCase):
    def test_fixed(self):
        msl = fixed()
        new, info = MP.dup_reads(msl)
        self.assertEqual(info["dup_reads"], 4)
        self.assertIn("uint _b = _a;", new)
        self.assertIn("uint _d = _c;", new)
        self.assertIn("uint _f = _c;", new)
        self.assertIn("uint _g = _c;", new)
        self.assertIn("uint _e = _90(", new)
        self.assertIn("uint _h2 = _90(", new)
        self.assertIn("uint _h4 = _90(", new)
        self.assertIn("uint _u = _44[0u] + 3u;", new)
        self.assertEqual(sim.run(new, 3)[0], sim.run(msl, 3)[0])
        self.assertEqual(MP.dup_reads(new)[0], new)

    def test_random(self):
        total = 0
        for seed in SEEDS:
            msl = synth_dup.program(seed)
            new, info = MP.dup_reads(msl)
            total += info["dup_reads"]
            if new != msl:
                self.assertEqual(sim.run(new, seed)[0], sim.run(msl, seed)[0], "seed %d" % seed)
            self.assertEqual(MP.dup_reads(new)[0], new, "seed %d" % seed)
        self.assertGreater(total, 2 * len(SEEDS))

    def test_scheduler_programs(self):
        for seed in range(4):
            msl = synth.program(seed, kinds=["hash", "hash", "hash8", "s", "v", "load", "x", "branch"])
            for text in (msl, MP.hash_memo(msl)[0]):
                new, info = MP.dup_reads(text)
                self.assertEqual(sim.run(new, seed)[0], sim.run(msl, seed)[0], "seed %d" % seed)

    def test_device_writes_untouched(self):
        msl = fixed().replace("uint gl_LocalInvocationIndex [[thread_index_in_threadgroup]])",
                              "uint gl_LocalInvocationIndex [[thread_index_in_threadgroup]], device uint* _77 [[buffer(1)]])")
        self.assertEqual(MP.dup_reads(msl)[0], msl)


if __name__ == "__main__":
    unittest.main()
