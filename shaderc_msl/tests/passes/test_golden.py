import hashlib
import json
import os
import sys
import unittest

import sim
import synth

import mspeed_passes as MP
import sstruct_passes as SP
import wired2_passes as W2

GOLD = os.path.join(sim.HERE, "golden.json")
SEEDS = range(12)


def variants():
    v = {n: (lambda m, n=n: MP.PASSES[n](m)[0]) for n in MP.PASSES if n != "merge_typed_reads"}
    v["default_list"] = lambda m: MP.apply(m, ["chain_segments", "round_counts_simd", "barrier_tg_only", "simd_votes",
                                               "fp_inline", "hash_memo"])[0]
    v["chain_segments_all"] = lambda m: SP.chain_segments_all(m)[0]
    v["hash_noinline"] = lambda m: W2.hash_noinline(m)[0]
    v["int_helpers_noinline"] = lambda m: W2.int_helpers_noinline(m, 2, 100)[0]
    v["memo_noinline"] = lambda m: W2.hash_noinline(MP.hash_memo(m)[0])[0]
    return v


def digests():
    out = {}
    for seed in SEEDS:
        msl = synth.program(seed, cases=14 + seed * 3)
        out["%d:source" % seed] = hashlib.sha256(msl.encode()).hexdigest()[:16]
        for name, fn in sorted(variants().items()):
            out["%d:%s" % (seed, name)] = hashlib.sha256(fn(msl).encode()).hexdigest()[:16]
    return out


class Golden(unittest.TestCase):
    def test_bytes(self):
        want = json.load(open(GOLD))
        got = digests()
        self.assertEqual(sorted(got), sorted(want))
        for k in sorted(want):
            self.assertEqual(got[k], want[k], k)


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        json.dump(digests(), open(GOLD, "w"), indent=0, sort_keys=True)
    else:
        unittest.main()
