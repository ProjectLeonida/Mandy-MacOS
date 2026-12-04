import os
import unittest

import sim
import synth

import mspeed_passes as MP
import sstruct_passes as SP
import wired2_passes as W2

SEEDS = range(int(os.environ.get("MSL_PASSES_SEEDS", "4")))
DEFAULT = ["chain_segments", "round_counts_simd", "barrier_tg_only", "simd_votes", "fp_inline", "hash_memo"]


def regs(out):
    return [l for l in out.splitlines() if int(l.split()[1]) < 1000]


class Sim(unittest.TestCase):
    def check(self, fn, rounds_change=False, zero=False):
        for seed in SEEDS:
            msl = synth.program(seed)
            base, st = sim.run(msl, seed, zero)
            new = fn(msl)
            out, st2 = sim.run(new, seed, zero)
            if rounds_change:
                self.assertEqual(regs(out), regs(base), "seed %d" % seed)
                self.assertLessEqual(st2["barriers"], st["barriers"])
            else:
                self.assertEqual(out, base, "seed %d" % seed)

    def test_chain_segments(self):
        self.check(lambda m: MP.chain_segments(m)[0], True)

    def test_chain_segments_all(self):
        self.check(lambda m: SP.chain_segments_all(m)[0], True)

    def test_round_counts_simd(self):
        self.check(lambda m: MP.round_counts_simd(m)[0])

    def test_barrier_tg_only(self):
        self.check(lambda m: MP.barrier_tg_only(m)[0])

    def test_simd_votes(self):
        self.check(lambda m: MP.simd_votes(m)[0])

    def test_fp_inline(self):
        self.check(lambda m: MP.fp_inline(m)[0])

    def test_hash_memo(self):
        self.check(lambda m: MP.hash_memo(m)[0])
        self.check(lambda m: MP.hash_memo(m)[0], zero=True)

    def test_default_list(self):
        self.check(lambda m: MP.apply(m, DEFAULT)[0], True)
        self.check(lambda m: MP.apply(m, DEFAULT)[0], True, zero=True)

    def test_wired2(self):
        self.check(lambda m: W2.hash_noinline(m)[0])
        self.check(lambda m: W2.int_helpers_noinline(m, 2, 100)[0])
        self.check(lambda m: W2.hash_noinline(MP.hash_memo(m)[0])[0])


if __name__ == "__main__":
    unittest.main()
