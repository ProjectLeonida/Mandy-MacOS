import unittest

import sim
import synth

import mspeed_passes as MP
import sstruct_passes as SP
from test_chain_flags import PASSES, chained

KINDS = ["v", "s", "ptr", "ptr", "x", "branch"]


def regs(out):
    return [l for l in out.splitlines() if int(l.split()[1]) < 1000]


class ChainPointer(unittest.TestCase):
    def test_threadgroup_pointer(self):
        for seed in range(8):
            msl = synth.program(seed, kinds=KINDS)
            base, _ = sim.run(msl, seed)
            for fn, budget in PASSES:
                new, info = fn(msl)
                for text in chained(new, budget):
                    self.assertNotIn("_21[", text, "seed %d" % seed)
                self.assertEqual(regs(sim.run(new, seed)[0]), regs(base), "seed %d" % seed)


if __name__ == "__main__":
    unittest.main()
