import unittest

import sim
import synth

import mspeed_passes as MP

KINDS = ["v", "s", "xx", "xx", "x", "branch"]


def regs(out):
    return [l for l in out.splitlines() if int(l.split()[1]) < 1000]


class RflBatch(unittest.TestCase):
    def test_sim(self):
        chains = 0
        for seed in range(10):
            for kinds in (None, KINDS):
                msl = synth.program(seed, kinds=kinds)
                base, st = sim.run(msl, seed)
                new, info = MP.rfl_batch(msl)
                chains += info["chains"]
                out, st2 = sim.run(new, seed)
                self.assertEqual(regs(out), regs(base), "seed %d" % seed)
                self.assertLessEqual(st2["barriers"], st["barriers"])
        self.assertGreater(chains, 5)


if __name__ == "__main__":
    unittest.main()
