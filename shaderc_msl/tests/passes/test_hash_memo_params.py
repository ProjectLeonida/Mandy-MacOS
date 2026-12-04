import unittest

import sim
import synth

import mspeed_passes as MP


class HashMemoParams(unittest.TestCase):
    def test_template_parameter_type(self):
        for seed in range(3):
            msl = synth.program(seed, table="array")
            base, _ = sim.run(msl, seed)
            new, info = MP.hash_memo(msl)
            self.assertEqual(info["memo"], 1)
            self.assertEqual(sim.run(new, seed)[0], base)


if __name__ == "__main__":
    unittest.main()
