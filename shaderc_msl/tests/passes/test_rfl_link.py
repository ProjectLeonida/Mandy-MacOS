import re
import unittest

import sim
import synth

import mspeed_passes as MP

KINDS = ["v", "s", "xx", "xx", "x", "branch"]
OTHER = "    uint _65 = _64 * 64u;\n    uint _72 = _64 ^ 1u;\n    uint _73 = _72 * 64u;\n"


def regs(out):
    return [l for l in out.splitlines() if int(l.split()[1]) < 1000]


def cases(msl):
    return [m for m in re.finditer(r"\n {16}case (\d+)u:\n {16}\{\n(.*?)\n {16}\}(?=\n)", msl, re.S)]


def other_wave(msl, which, wv, lb):
    msl = msl.replace("    uint _65 = _64 * 64u;\n", OTHER, 1)
    out, at = [], 0
    for m in cases(msl):
        body = m.group(2)
        head = "spvFindLSB" in body
        tail = "atomic_fetch_or_explicit" in body
        if head and (which == "all" or tail == (which == "mid")):
            new = body
            if wv:
                new = re.sub(r"(\(\(\(\(_(?!63 )\d+ % 3u\) \* 2u\) \+ )_64\)", r"\1_72)", new)
            if lb:
                new = new.replace(" + _65) + ", " + _73) + ")
            out += [msl[at:m.start(2)], new]
            at = m.end(2)
    if not out:
        return None
    return "".join(out) + msl[at:]


class RflLink(unittest.TestCase):
    def check(self, which, wv, lb):
        tried = 0
        for seed in range(12):
            msl = other_wave(synth.program(seed, kinds=KINDS), which, wv, lb)
            if msl is None:
                continue
            new, info = MP.rfl_batch(msl)
            if new == msl:
                continue
            tried += 1
            base, st = sim.run(msl, seed)
            out, st2 = sim.run(new, seed)
            self.assertEqual(regs(out), regs(base), "seed %d" % seed)
        return tried

    def test_all_lane_base(self):
        self.check("all", False, True)

    def test_mid_wave(self):
        self.check("mid", True, False)

    def test_mid_lane_base(self):
        self.check("mid", False, True)

    def test_last_wave(self):
        self.check("last", True, False)

    def test_last_lane_base(self):
        self.check("last", False, True)

    def test_same_wave_still_batched(self):
        n = 0
        for seed in range(12):
            msl = synth.program(seed, kinds=KINDS).replace("    uint _65 = _64 * 64u;\n", OTHER, 1)
            n += MP.rfl_batch(msl)[1]["chains"]
        self.assertGreater(n, 5)


if __name__ == "__main__":
    unittest.main()
