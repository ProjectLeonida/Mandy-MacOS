import collections
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import asm  # noqa: E402
import gen  # noqa: E402
import props  # noqa: E402

import wave64_halves as WH  # noqa: E402

PROFILES = (
    dict(),
    dict(uni=6, rfl=4, if_exec=6),
    dict(if_exec=8, if_else=4, short_if=4, valu=6, if_scc=0, if_vcc=1),
    dict(rlane=4, uni=4, valu=6, if_exec=4, if_scc=0, if_vcc=0, maskop=1),
    dict(loop=2, valu=6, if_exec=4, if_scc=0, if_vcc=0, maskop=0, salu=1),
)


def main(n, show):
    c = collections.Counter()
    for seed in range(n):
        rng = random.Random(seed)
        text = gen.program(rng, PROFILES[seed % len(PROFILES)], init=True)
        u = asm.Unit(text)
        r = WH.analyse(u.blocks, u.succ, u.masks, "vs")
        c["tier " + r["tier"]] += 1
        for x in r["reasons"]:
            c["why:" + x] += 1
        for x in r["idioms"]:
            c["idiom:" + x] += 1
        if r["tier"] != "C":
            bad = props.halves_claims(u)
            if bad:
                c["BAD " + r["tier"]] += 1
                if show > 0:
                    show -= 1
                    print(seed, r["tier"], r["idioms"], bad[:3])
                    print(text)
    for k in sorted(c):
        print("%-40s %d" % (k, c[k]))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 600, int(sys.argv[2]) if len(sys.argv) > 2 else 0)
