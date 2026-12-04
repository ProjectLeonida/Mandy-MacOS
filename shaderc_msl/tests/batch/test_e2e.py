import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import synth_corpus  # noqa: E402

BATCH = os.path.join(synth_corpus.TOOLS, "batch.py")
NAMES = ["cs_wave_p1_8", "cs_wave_p0_8", "cs_wfall_2", "cs_wave_p4_8", "cs_synth_40_w32", "cs_e2e_flat_6"]
GEN, COPY = 3, 1


def batch(spirv, build, *args):
    r = subprocess.run([sys.executable, "-B", BATCH, "--spirv-dir", spirv, "--build", build, "--extra-dirs", "",
                        "--runtime-logs", os.path.join(build, "no-logs", "*.log"), "--jobs", "3"] + list(args),
                       capture_output=True, text=True, timeout=1800)
    if r.returncode:
        raise AssertionError("batch.py %s failed:\n%s" % (" ".join(args), (r.stdout + r.stderr)[-2000:]))
    run = os.path.join(build, "runs", "main")
    man = json.load(open(os.path.join(run, "manifest.json")))
    libs = {}
    for k, v in man.items():
        with open(os.path.join(build, v["metallib"]), "rb") as f:
            libs[k] = (v["key"], hashlib.sha256(f.read()).hexdigest())
    return libs, json.load(open(os.path.join(run, "summary.json"))), open(os.path.join(run, "manifest.tsv")).read(), r.stdout


class BatchE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(prefix="batch_e2e_")
        cls.spirv = synth_corpus.make(cls.d, NAMES, GEN, COPY)
        cls.n = len(NAMES) + GEN + COPY

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d, ignore_errors=True)

    def test_modes(self):
        a_build = os.path.join(self.d, "a")
        a_libs, a_sum, a_tsv, _ = batch(self.spirv, a_build)
        self.assertEqual(len(a_libs), self.n)
        self.assertEqual(a_sum["this_invocation"]["new"], self.n)
        self.assertNotIn("batch_options", a_sum)
        self.assertFalse(os.path.exists(os.path.join(a_build, "cas", "src")))

        w_libs, w_sum, w_tsv, _ = batch(self.spirv, a_build)
        self.assertEqual(w_sum["this_invocation"]["cached"], self.n)
        self.assertEqual((w_libs, w_tsv), (a_libs, a_tsv))

        b_build = os.path.join(self.d, "b")
        on = ["--src-dedupe", "--order", "size", "--auto-jobs", "--max-auto-jobs", "4", "--index", "--progress-s", "1",
              "--mem-reserve-gb", "1", "--nice", "5"]
        b_libs, b_sum, b_tsv, out = batch(self.spirv, b_build, *on)
        self.assertEqual(b_libs, a_libs)
        self.assertEqual(b_tsv, a_tsv)
        self.assertGreaterEqual(b_sum["batch_options"]["src_hits"], GEN)
        self.assertLessEqual(b_sum["batch_options"]["src_cache"]["metallibs"], len(NAMES))
        self.assertIn("progress ", out)

        bw_libs, bw_sum, bw_tsv, out = batch(self.spirv, b_build, *on)
        self.assertEqual(bw_sum["batch_options"]["index_skipped"], self.n)
        self.assertEqual(bw_sum["this_invocation"]["new"] + bw_sum["this_invocation"]["cached"], 0)
        self.assertEqual((bw_libs, bw_tsv), (a_libs, a_tsv))

        c_build = os.path.join(self.d, "c")
        c_libs, c_sum, _, _ = batch(self.spirv, c_build, "--o0-direct-mb", "0.03")
        rows = {json.loads(l)["stem"]: json.loads(l) for l in open(os.path.join(c_build, "runs", "main", "results.jsonl"))}
        big = {k for k, r in rows.items() if r["spv_bytes"] >= int(0.03 * 2**20)}
        self.assertTrue(big and len(big) < self.n)
        for k, r in rows.items():
            self.assertEqual(r["opt"], "O0" if k in big else "default")
            self.assertEqual(r["key"] == a_libs[k][0], k not in big)
            self.assertEqual("o0_direct" in r, k in big)


if __name__ == "__main__":
    unittest.main()
