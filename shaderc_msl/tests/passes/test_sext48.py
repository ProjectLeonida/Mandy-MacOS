import unittest

import sim
import synth

import mspeed_passes as MP

KINDS = ["addr", "addr", "v", "s", "x", "branch"]


class Sext48(unittest.TestCase):
    def test_sim(self):
        n = 0
        for seed in range(6):
            msl = synth.program(seed, kinds=KINDS)
            new, info = MP.sext48(msl)
            n += info["sext48"]
            self.assertNotIn("<< ulong(16u)", new)
            self.assertEqual(sim.run(new, seed)[0], sim.run(msl, seed)[0], "seed %d" % seed)
            self.assertEqual(MP.sext48(new)[0], new)
        self.assertGreater(n, 10)

    def test_only_ulong_operands(self):
        src = ("using namespace metal;\nulong _1 = 5ul;\nuint _2 = 3u;\n"
               "ulong _3 = ulong(long(_1 << ulong(16u)) >> long(16u));\n"
               "ulong _4 = ulong(long(_2 << ulong(16u)) >> long(16u));\n"
               "ulong _5 = ulong(long(_1 & _1 << ulong(16u)) >> long(16u));\n"
               "ulong _6 = ulong(long((_1 + 4ul) << ulong(16u)) >> long(16u));\n"
               "ulong _7 = ulong(long(ulong(_2) << ulong(16u)) >> long(16u));\n"
               "ulong _8 = ulong(long(_1 << ulong(16u)) >> long(17u));\n")
        new, info = MP.sext48(src)
        self.assertEqual(info["sext48"], 2)
        self.assertIn("ulong _3 = _msext48(_1);", new)
        self.assertIn("ulong _7 = _msext48(ulong(_2));", new)
        for k in ("_4", "_5", "_6", "_8"):
            line = [l for l in src.splitlines() if l.startswith("ulong %s " % k)][0]
            self.assertIn(line, new)


if __name__ == "__main__":
    unittest.main()
