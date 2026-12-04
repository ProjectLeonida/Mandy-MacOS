import re
import unittest

import sim
import synth

import mspeed
import mspeed_passes as MP
import wired2_passes as W2

HELPERS = """static inline __attribute__((always_inline))
uint _7%d(uint _1, int2 _2, const device _9& _3)
{
    uint _4 = _1 + uint(_2.x) + _3._m0[%d];
    if (_4 > 5u)
    {
        _4 = _4 * 3u;
    }
    return _4;
}

"""


def old_functions(msl):
    out = {}
    for m in re.finditer(r"^(?:static inline __attribute__\(\(always_inline\)\)\n|(?:static )?__attribute__\(\(noinline\)\)\n|static inline )?"
                         r"([\w:<>, ]+?)\s+(\w+)\(([^;{]*?)\)\s*\n\{", msl, re.M):
        depth, i = 0, m.end() - 1
        while i < len(msl):
            c = msl[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        out[m.group(2)] = (m.start(), m.end() - 1, i + 1)
    return out


def old_int_helpers(msl, min_calls, min_chars):
    f = old_functions(msl)
    done, out = [], msl
    for name, (s, bs, be) in sorted(f.items(), key=lambda kv: -kv[1][0]):
        head = msl[s:bs]
        if name == "main0" or not head.startswith(W2.ATTR + "\n"):
            continue
        m = re.match(re.escape(W2.ATTR) + r"\n([\w:<>, ]+?)\s+(\w+)\((.*)\)\s*$", head, re.S)
        if not m or not W2.int_signature(m.group(1), m.group(3)):
            continue
        calls = len(re.findall(r"(?<![\w.])" + re.escape(name) + r"\(", msl)) - 1
        if calls < min_calls or be - bs < min_chars:
            continue
        done.append(name)
    for name in done:
        s, bs, be = old_functions(out)[name]
        out = out[:s] + "static __attribute__((noinline))\n" + out[s + len(W2.ATTR) + 1:]
    return out, done


def with_helpers(msl, n):
    at = msl.index("static inline __attribute__((always_inline))\nvoid _100(")
    calls = "".join("    _40[%du] = _7%d(_40[%du], int2(3, 4), _10) + _7%d(7u, int2(1, 2), _10);\n" % (i, i, i + 1, i) for i in range(n))
    msl = msl[:at] + "".join(HELPERS % (i, i) for i in range(n)) + msl[at:]
    return msl.replace("    for (;;)\n    {\n        for (;;)", calls + "    for (;;)\n    {\n        for (;;)", 1)


class Driver(unittest.TestCase):
    def test_functions(self):
        for seed in range(6):
            msl = synth.program(seed)
            for text in (msl, MP.apply(msl, ["chain_segments", "simd_votes", "fp_inline", "hash_memo"])[0]):
                self.assertEqual(MP.functions(text), mspeed.functions(text))
                self.assertEqual(W2.functions(text), old_functions(text))
                self.assertEqual(MP.program_function(text), mspeed.program_function(text))
                for name, (s, lp, rp, bs, be) in mspeed.functions(text).items():
                    self.assertEqual(MP.match_brace(text, bs), mspeed.match_brace(text, bs))

    def test_functions_cache_follows_the_text(self):
        a, b = synth.program(1), synth.program(2)
        fa = MP.functions(a)
        self.assertEqual(MP.functions(b), mspeed.functions(b))
        self.assertEqual(MP.functions(a), fa)

    def test_int_helpers(self):
        for seed in range(4):
            msl = with_helpers(synth.program(seed), 5)
            want, names = old_int_helpers(msl, 2, 100)
            got, info = W2.int_helpers_noinline(msl, 2, 100)
            self.assertGreaterEqual(len(names), 5)
            self.assertEqual(info["int_helpers_noinline"], len(names))
            self.assertEqual(got, want)
            self.assertEqual(sim.run(got, seed)[0], sim.run(msl, seed)[0])


if __name__ == "__main__":
    unittest.main()
