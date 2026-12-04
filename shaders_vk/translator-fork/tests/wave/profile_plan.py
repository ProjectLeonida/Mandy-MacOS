import cProfile
import os
import pstats
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import asm  # noqa: E402
import digest  # noqa: E402
import gen  # noqa: E402
import props  # noqa: E402


def work(units, wr):
    for u in units:
        props.plan(u, wave_rounds=wr)


if __name__ == "__main__":
    kind = sys.argv[1] if len(sys.argv) > 1 else "long"
    wr = (sys.argv[2] if len(sys.argv) > 2 else "1") == "1"
    if kind == "long":
        units = [asm.Unit(gen.program(random.Random(1000 + s), dict(loop=1, gates=2, uni=3), n=120, depth=5))
                 for s in range(10)]
    else:
        units = [asm.Unit(digest.big(int(kind), 3))]
    print("blocks", sum(len(u.blocks) for u in units), "insns", sum(len(u.insns) for u in units))
    pr = cProfile.Profile()
    pr.enable()
    work(units, wr)
    pr.disable()
    pstats.Stats(pr).sort_stats("cumulative").print_stats(22)
