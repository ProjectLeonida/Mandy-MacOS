import shutil
import unittest

import sim  # noqa: F401
import synth

import mspeed_passes as MP
import mspeed_passes2 as P2


def case_ids(msl):
    import re
    return sorted(int(x) for x in re.findall(r"case (\d+)u:", msl))


class SegMerge(unittest.TestCase):
    def test_unit(self):
        msl = synth.program(0, kinds=["v", "s", "x", "branch"])
        new, info = P2.seg_merge(msl)
        self.assertGreater(info["merged"], 0)
        self.assertEqual(info["merged"], info["cases_removed"])
        self.assertEqual(len(case_ids(new)), len(case_ids(msl)) - info["merged"])
        self.assertEqual(P2.seg_merge(new)[0], new)
        chained, ci = MP.chain_segments(new)
        self.assertGreater(ci["chained"], 0)

    def test_refusals(self):
        msl = synth.program(0, kinds=["v", "s", "x", "branch"])
        for s, why in ((msl.replace("_30 = 3u;", "_30 = _44[3u] & 3u;"), "the PC is set to a computed value"),
                       (msl.replace("uint gl_LocalInvocationIndex [[thread_index_in_threadgroup]])",
                                    "uint gl_LocalInvocationIndex [[thread_index_in_threadgroup]], device uint* _77 [[buffer(1)]])"), "device or texture writes"),
                       (msl.replace("            _31 = false;\n", "            _31 = true;\n"), "no chain flag"),
                       (MP.chain_segments(msl)[0], "no memory-free segment that is the only way into its successor")):
            new, info = P2.seg_merge(s)
            self.assertEqual(new, s)
            self.assertEqual(info["why"], why)
        tg = synth.program(0, kinds=["wait", "wait", "x"])
        self.assertEqual(P2.seg_merge(tg)[1]["merged"], 0)

    def test_sim(self):
        progs = synth.corpus2() + [("v%d" % s, synth.program(s, kinds=["v", "s", "loop", "x", "branch"])) for s in range(3)]
        self.assertGreater(synth.sim_equal(self, lambda m: P2.seg_merge(m)[0], progs, rounds=True), 4)

    @unittest.skipUnless(shutil.which("xcrun"), "no Metal")
    def test_gpu(self):
        progs = synth.corpus2() + [("v%d" % s, synth.program(s, kinds=["v", "s", "loop", "x", "branch"])) for s in range(3)]
        self.assertGreater(synth.gpu_equal(self, lambda m: P2.seg_merge(m)[0], progs, rounds=True), 4)


if __name__ == "__main__":
    unittest.main()
