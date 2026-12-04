import re
import unittest

import sim
import synth

import mspeed_passes as MP
import sstruct_passes as SP

KINDS = ["v", "s", "nsw", "end", "end", "wait", "flag", "x", "branch"]
PASSES = ((MP.chain_segments, "_mspeed_chain"), (SP.chain_segments_all, "_sstruct_chain"))


def chained(msl, budget):
    out = []
    for m in re.finditer(r"\n\s*case (\d+)u:\n\s*\{\n(.*?)\n\s*break;\n\s*\}(?=\n\s*(?:case|default))", msl, re.S):
        if budget + "++" in m.group(2):
            out.append(m.group(2))
    return out


class ChainFlags(unittest.TestCase):
    def test_done_flag_after_nested_default(self):
        for seed in range(8):
            msl = synth.program(seed, kinds=KINDS)
            self.assertIn("_32 = true;\n                    _30", msl)
            for fn, budget in PASSES:
                new, info = fn(msl)
                self.assertGreater(info["chained"], 0)
                for text in chained(new, budget):
                    self.assertNotIn("_32 = true;", text, "seed %d" % seed)
                    if "_33 = _33 && " in msl:
                        self.assertNotIn("_33 = ", text, "seed %d" % seed)


if __name__ == "__main__":
    unittest.main()
