import collections
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import props  # noqa: E402
import test_fuzz  # noqa: E402

import wave_uniform as WU  # noqa: E402


def main(n):
    c = collections.Counter()
    for seed, text, u in test_fuzz.units(n):
        wu = WU.analyse(u.blocks, u.succ, u.masks)
        g = props.plan(u)
        d = props.plan(u, wave_rounds=False)
        c["programs"] += 1
        c["blocks"] += len(u.blocks)
        c["wu_rfl"] += len(wu["rfl"])
        c["wu_votes"] += len(wu["votes"])
        for k in ("rfl", "votes", "fallthrough", "own_bit", "guard"):
            c["wr_" + k] += len(g.wr[k])
        c["wr_gate_defs"] += len(g.wr["gate_defs"])
        for k, v in g.wr["refused"].items():
            c["refused:" + k] += v
        for k, v in g.wr["ft_refused"].items():
            c["ft:" + k] += v
        c["folds_default"] += len(d.folds[0])
        c["folds_wr"] += len(g.folds[0])
        c["fold_blocks_default"] += len(d.folds[2])
        c["fold_blocks_wr"] += len(g.folds[2])
    for k in sorted(c):
        print("%-40s %d" % (k, c[k]))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 150)
