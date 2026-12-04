import os
import random
import unittest

import asm
import gen
import props

import wave_uniform as WU

N = int(os.environ.get("WAVE_FUZZ", "150"))
PROFILES = (
    dict(),
    dict(cmpx=1, half=1, wide=1),
    dict(loop=2, cmpx=1),
    dict(if_exec=8, if_else=4, short_if=4, if_vcc=6, valu=4),
    dict(gates=6, uni=6, if_exec=6),
    dict(uni=10, valu=3, cmp=2, maskop=1, short_if=4, cmpx=1),
    dict(execop=4, cmp=6, if_exec=8, if_else=3, maskop=2, loop=1),
)


def units(n=N):
    for seed in range(n):
        rng = random.Random(seed)
        text = gen.program(rng, PROFILES[seed % len(PROFILES)])
        yield seed, text, asm.Unit(text)


class Fuzz(unittest.TestCase):
    def report(self, bad):
        if bad:
            seed, text, what = bad[0]
            self.fail("%d programs fail; first seed %d: %s\n%s" % (len(bad), seed, what, text))

    def test_uniform(self):
        bad = []
        for seed, text, u in units():
            what = props.uniform_claims(u, WU.analyse(u.blocks, u.succ, u.masks), range(3))
            if what:
                bad.append((seed, text, what))
        self.report(bad)

    def test_wave_rounds(self):
        bad = []
        for seed, text, u in units():
            what = props.wround_claims(u, props.plan(u), range(3))
            if what:
                bad.append((seed, text, what))
        self.report(bad)

    def test_cmp_empty(self):
        bad = []
        for seed, text, u in units():
            what = props.wround_claims(u, props.plan(u, cmp_empty=True), range(3))
            if what:
                bad.append((seed, text, what))
        self.report(bad)

    def test_waterfalls(self):
        import waterfall_fold as WF
        bad, folded = [], 0
        for seed in range(N):
            text = gen.waterfall(random.Random(seed))
            u = asm.Unit(text)
            insns, report = WF.fold(u.insns, asm.next_pc, asm.target)
            if not report["folded"]:
                continue
            folded += 1
            what = props.waterfall_claims(u, insns)
            if what:
                bad.append((seed, text, what[:6]))
        self.report(bad)
        self.assertGreater(folded, N // 8)

    def test_folds_default(self):
        bad = []
        for seed, text, u in units():
            what = props.fold_claims(u, props.plan(u, wave_rounds=False), range(2))
            if what:
                bad.append((seed, text, what))
        self.report(bad)

    def test_folds_wave_rounds(self):
        bad = []
        for seed, text, u in units():
            what = props.fold_claims(u, props.plan(u), range(2))
            if what:
                bad.append((seed, text, what))
        self.report(bad)


if __name__ == "__main__":
    unittest.main()
