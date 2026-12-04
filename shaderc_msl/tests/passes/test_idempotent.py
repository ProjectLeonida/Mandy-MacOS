import unittest

import sim
import synth

import mspeed_passes as MP
import sstruct_passes as SP
import wired2_passes as W2


def regs(out):
    return [l for l in out.splitlines() if int(l.split()[1]) < 1000]


class Idempotent(unittest.TestCase):
    def twice(self, fn):
        for seed in range(6):
            once = fn(synth.program(seed))
            self.assertEqual(fn(once), once, "seed %d" % seed)

    def test_chain_segments(self):
        self.twice(lambda m: MP.chain_segments(m)[0])

    def test_chain_segments_all(self):
        self.twice(lambda m: SP.chain_segments_all(m)[0])

    def test_hash_memo(self):
        self.twice(lambda m: MP.hash_memo(m)[0])

    def test_others(self):
        for n in ("round_counts_simd", "barrier_tg_only", "simd_votes", "fp_inline"):
            self.twice(lambda m, n=n: MP.PASSES[n](m)[0])
        self.twice(lambda m: W2.hash_noinline(m)[0])
        self.twice(lambda m: W2.int_helpers_noinline(m, 2, 100)[0])

    def test_default_list_twice_runs(self):
        names = ["chain_segments", "round_counts_simd", "barrier_tg_only", "simd_votes", "fp_inline", "hash_memo"]
        msl = synth.program(1)
        base, _ = sim.run(msl, 1)
        out, _ = sim.run(MP.apply(MP.apply(msl, names)[0], names)[0], 1)
        self.assertEqual(regs(out), regs(base))


if __name__ == "__main__":
    unittest.main()
