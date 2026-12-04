import unittest

import sim
import synth

import mspeed_passes as MP


def split_word(msl):
    a = "        uint _69 = 398u;\n"
    assert msl.count(a) == 1
    return msl.replace(a, "        uint _69 = 390u + (gl_LocalInvocationIndex & 1u);\n")


class RoundCounts(unittest.TestCase):
    def test_checked_same_word(self):
        for seed in range(4):
            msl = synth.program(seed)
            new, info = MP.round_counts_checked(msl)
            self.assertEqual(info["round_counts"], 1)
            self.assertEqual(sim.run(new, seed)[0], sim.run(msl, seed)[0])
            self.assertEqual(MP.round_counts_checked(new)[0], new)

    def test_checked_word_differs_in_a_group(self):
        for seed in range(4):
            msl = split_word(synth.program(seed))
            base = sim.run(msl, seed)[0]
            self.assertEqual(sim.run(MP.round_counts_checked(msl)[0], seed)[0], base)
            self.assertNotEqual(sim.run(MP.round_counts_simd(msl)[0], seed)[0], base)

    def test_with_default_list(self):
        names = ["chain_segments", "round_counts_checked", "barrier_tg_only", "simd_votes", "fp_inline", "hash_memo"]
        for seed in range(3):
            msl = synth.program(seed)
            regs = lambda o: [l for l in o.splitlines() if int(l.split()[1]) < 1000]
            self.assertEqual(regs(sim.run(MP.apply(msl, names)[0], seed)[0]), regs(sim.run(msl, seed)[0]))


if __name__ == "__main__":
    unittest.main()
