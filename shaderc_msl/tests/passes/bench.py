import cProfile
import pstats
import sys
import time

import sim
import synth

import mspeed_passes as MP
import sstruct_passes as SP
import wired2_passes as W2

DEFAULT = ["chain_segments", "round_counts_simd", "barrier_tg_only", "simd_votes", "fp_inline", "hash_memo"]


def work(msl):
    out, _ = MP.apply(msl, DEFAULT)
    SP.chain_segments_all(msl)
    W2.hash_noinline(out)
    W2.int_helpers_noinline(out, 2, 100)
    return out


def main():
    cases = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    msl = synth.program(7, cases=cases)
    t = time.perf_counter()
    for _ in range(3):
        work(msl)
    dt = (time.perf_counter() - t) / 3
    print("%d cases, %d bytes: %.3f s a shader" % (cases, len(msl), dt))
    for n in DEFAULT:
        t = time.perf_counter()
        MP.PASSES[n](msl)
        print("  %-20s %.3f" % (n, time.perf_counter() - t))
    if "--profile" in sys.argv:
        p = cProfile.Profile()
        p.runcall(work, msl)
        pstats.Stats(p).sort_stats("cumulative").print_stats(14)


if __name__ == "__main__":
    main()
