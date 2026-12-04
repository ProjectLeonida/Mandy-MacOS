import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import synth_corpus  # noqa: E402

sys.path.insert(0, synth_corpus.TOOLS)

import batch as B  # noqa: E402
import batch_index as BI  # noqa: E402
import batch_sched as BS  # noqa: E402
import cas_check as CC  # noqa: E402
import src_cache as SC  # noqa: E402

BATCH = os.path.join(synth_corpus.TOOLS, "batch.py")
PASSES = os.path.join(synth_corpus.ROOT, "shaderc_msl", "tests", "passes")
NAMES = ["cs_wave_p1_8", "cs_wave_p0_8", "cs_wfall_2", "cs_wave_p4_8", "cs_synth_40_w32", "cs_e2e_flat_6"]
BASE = ["--extra-dirs", "", "--runtime-logs", "/nonexistent/*.log", "--jobs", "3"]


def batch(spirv, build, *args, env=None):
    r = subprocess.run([sys.executable, "-B", BATCH, "--spirv-dir", spirv, "--build", build] + BASE + list(args),
                       capture_output=True, text=True, env=env)
    if r.returncode:
        raise AssertionError((r.stdout + r.stderr)[-2000:])
    with open(os.path.join(build, "runs", "main", "manifest.tsv")) as f:
        tsv = f.read()
    with open(os.path.join(build, "runs", "main", "summary.json")) as f:
        return tsv, json.load(f), r.stdout


def holder(lock, out_q, hold_s):
    state = SC.hold(lock, lambda: os.path.exists(lock + ".done"), wait_s=60)
    if state == "owner":
        time.sleep(hold_s)
        open(lock + ".done", "w").close()
        SC.unlock(lock)
    out_q.put(state)


class ModelTest(unittest.TestCase):
    def test_save_load_roundtrip(self):
        d = tempfile.mkdtemp()
        try:
            m = BS.Model()
            for i in range(6):
                m.add_row("cs", {"spv_bytes": 2 << 20, "cross_s": 1.0, "metal_s": 9.0, "metal_rss_mb": 200 + i})
            m.add_row("cs", {"spv_bytes": 2 << 20, "cross_s": 1.0, "metal_s": 600.0, "opt": "O0"})
            p = os.path.join(d, "m.json")
            m.save(p)
            m2 = BS.Model()
            self.assertTrue(m2.load(p))
            self.assertAlmostEqual(m2.s_per_byte("cs"), m.s_per_byte("cs"))
            self.assertAlmostEqual(m2.s_per_byte("cs") * 2**20, 5.0)
            self.assertEqual(m2.rss_of(2 << 20), m.rss_of(2 << 20))
            self.assertEqual(m2.timeout_for("cs", 2 << 20), 120)
            self.assertEqual(m2.timeout_for("cs", 200 << 20), BS.TIMEOUT_MAX_S)
            self.assertIsNone(m2.timeout_for("vs", 1 << 20))
            self.assertEqual(m2.s_per_byte("vs"), BS.PRIOR_S_PER_MB["vs"] / 2**20)
            open(p, "w").write("{bad")
            self.assertFalse(BS.Model().load(p))
        finally:
            shutil.rmtree(d)

    def test_cap(self):
        m = BS.Model()
        for _ in range(30):
            m.add("ps", 1000, 1.0)
        d = tempfile.mkdtemp()
        try:
            doc = m.save(os.path.join(d, "m.json"), cap_rows=10)
            self.assertEqual(doc["stages"]["ps"]["rows"], 10)
            self.assertAlmostEqual(doc["stages"]["ps"]["s_per_mb"], 2**20 / 1000, places=2)
        finally:
            shutil.rmtree(d)

    def test_volatile_opts(self):
        self.assertEqual(BI.opts_hash({"a": 1}), BI.opts_hash({"a": 1, "metal_timeout_s": 300}))
        self.assertNotEqual(BI.opts_hash({"a": 1}), BI.opts_hash({"a": 2}))

    def test_fast_bundle(self):
        a = B.make_parser().parse_args(["--spirv-dir", "x", "--build", "y", "--fast"])
        B.apply_fast(a)
        self.assertTrue(a.auto_jobs and a.src_dedupe and a.index and a.model and a.key_lock)
        self.assertEqual((a.order, a.verify_cas), ("lpt", "incremental"))
        self.assertEqual(B.extra_opts(a), {"src_dedupe": True, "key_lock": True})
        off = B.make_parser().parse_args(["--spirv-dir", "x", "--build", "y"])
        if os.environ.get(B.FAST_ENV) != "1":
            B.apply_fast(off)
            self.assertEqual(B.extra_opts(off), {})
            self.assertFalse(off.auto_jobs or off.model or off.verify_cas)

    def test_key_hold_concurrent(self):
        d = tempfile.mkdtemp()
        try:
            lock = os.path.join(d, "k.lock")
            q = mp.Queue()
            ps = [mp.Process(target=holder, args=(lock, q, 0.3)) for _ in range(6)]
            for p in ps:
                p.start()
            res = sorted(q.get(timeout=60) for _ in ps)
            for p in ps:
                p.join()
            self.assertEqual(res.count("owner"), 1)
            self.assertEqual(res.count("ready"), 5)
            self.assertFalse(os.path.exists(lock))
        finally:
            shutil.rmtree(d)


class CasCheckTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.cas = os.path.join(self.d, "cas")

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def entry(self, key, status="ok", lib=b"MTLB" + b"\0" * 60, meta=None, sub=None):
        d = os.path.join(self.cas, sub or "", key[:2])
        os.makedirs(d, exist_ok=True)
        if meta is not False:
            with open(os.path.join(d, key + ".json"), "w") as f:
                f.write(meta if isinstance(meta, str) else json.dumps({"status": status, "metallib_bytes": len(lib or b"")}))
        if lib is not None:
            with open(os.path.join(d, key + ".metallib"), "wb") as f:
                f.write(lib)
        old = time.time() - 3600
        for f in os.listdir(d):
            os.utime(os.path.join(d, f), (old, old))
        return d

    def test_repairs(self):
        k = lambda c: c * 64
        self.entry(k("a"))
        self.entry(k("b"), lib=None)
        self.entry(k("c"), lib=b"")
        self.entry(k("d"), meta="{half")
        self.entry(k("e"), lib=b"XXXX" + b"\0" * 60)
        self.entry(k("f"), status="metal_fail", lib=None)
        d = self.entry(k("1"), meta=False)
        part = os.path.join(d, k("1") + ".metallib.999999.1.part")
        open(part, "w").close()
        with open(os.path.join(d, k("1") + ".lock"), "w") as f:
            f.write("999999 %.3f\n" % (time.time() - 10))
        self.entry(k("2"), sub="src")
        self.entry(k("3"), sub="src", lib=None)
        r = CC.verify(self.cas)
        self.assertEqual(sorted(r["bad_keys"]), sorted([k("b"), k("c"), k("d"), k("e"), k("3")]))
        self.assertEqual(r["removed"].get("part"), 1)
        self.assertEqual(r["removed"].get("stale_lock"), 1)
        self.assertTrue(os.path.exists(os.path.join(self.cas, "aa", k("a") + ".metallib")))
        self.assertTrue(os.path.exists(os.path.join(self.cas, "ff", k("f") + ".json")))
        self.assertFalse(os.path.exists(os.path.join(self.cas, "bb", k("b") + ".json")))
        self.assertFalse(os.path.exists(part))
        r2 = CC.verify(self.cas)
        self.assertEqual((r2["dirs_checked"], r2["removed"]), (0, {}))
        pa = os.path.join(self.cas, "aa", k("a") + ".metallib")
        open(pa, "w").close()
        os.utime(pa, (time.time() - 3600, time.time() - 3600))
        r3 = CC.verify(self.cas)
        self.assertEqual((r3["dirs_checked"], r3["bad_keys"]), (1, [k("a")]))

    def test_young_entries_kept(self):
        d = os.path.join(self.cas, "ab")
        os.makedirs(d)
        open(os.path.join(d, "ab" * 32 + ".metallib"), "wb").write(b"MTLB")
        r = CC.verify(self.cas)
        self.assertEqual((r["in_progress"], r["removed"]), (1, {}))
        self.assertNotIn("ab", CC.load_state(os.path.join(self.cas, CC.STATE)))


class BatchRound2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(prefix="round2_")
        cls.spirv = synth_corpus.make(cls.d, NAMES, 2, 1)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d, ignore_errors=True)

    def test_model_timeout_and_repair(self):
        ref_tsv, _, _ = batch(self.spirv, os.path.join(self.d, "ref"))
        b = os.path.join(self.d, "m")
        tsv, s, _ = batch(self.spirv, b, "--model", "--scaled-timeout")
        self.assertEqual(tsv, ref_tsv)
        mp_ = os.path.join(b, B.MODEL_FILE)
        doc = json.load(open(mp_))
        self.assertGreaterEqual(doc["stages"]["cs"]["rows"], len(NAMES))
        b2 = os.path.join(self.d, "m2")
        os.makedirs(b2)
        shutil.copyfile(mp_, os.path.join(b2, B.MODEL_FILE))
        tsv2, _, _ = batch(self.spirv, b2, "--model", "--scaled-timeout")
        self.assertEqual(tsv2, ref_tsv)
        rows = [json.loads(l) for l in open(os.path.join(b2, "runs", "main", "results.jsonl"))]
        self.assertTrue(all(r.get("metal_timeout_s", 0) >= BS.TIMEOUT_MIN_S for r in rows if not r.get("cached")
                            and r.get("metal_s")))
        man = json.load(open(os.path.join(b2, "runs", "main", "manifest.json")))
        keys = [m["key"] for m in man.values()]
        victims = sorted(v for v, m in man.items() if keys.count(m["key"]) == 1)[:3]
        cas = os.path.join(b2, "cas")
        k0, k1, k2 = (man[v]["key"] for v in victims)
        open(os.path.join(cas, k0[:2], k0 + ".metallib"), "w").close()
        os.remove(os.path.join(cas, k1[:2], k1 + ".metallib"))
        open(os.path.join(cas, k2[:2], k2 + ".json"), "w").write("{")
        old = time.time() - 3600
        for k in (k0, k1, k2):
            for ext in (".json", ".metallib"):
                p = os.path.join(cas, k[:2], k + ext)
                if os.path.exists(p):
                    os.utime(p, (old, old))
        tsv3, s3, out = batch(self.spirv, b2, "--fast-resume", "--verify-cas")
        self.assertIn("cas check:", out)
        self.assertGreaterEqual(s3["batch_options"]["cas_check"]["bad_keys"], 3)
        self.assertEqual(s3["this_invocation"]["new"], 3)
        self.assertEqual(tsv3, ref_tsv)
        for k in (k0, k1, k2):
            self.assertTrue(CC.lib_ok(os.path.join(cas, k[:2], k + ".metallib")))

    def test_key_lock_same_output(self):
        ref_tsv, _, _ = batch(self.spirv, os.path.join(self.d, "ref2"))
        tsv, s, _ = batch(self.spirv, os.path.join(self.d, "kl"), "--key-lock")
        self.assertEqual(tsv, ref_tsv)
        left = [f for _, _, fs in os.walk(os.path.join(self.d, "kl", "cas")) for f in fs if f.endswith(".lock")]
        self.assertEqual(left, [])


class RunPyTest(unittest.TestCase):
    def test_two_runs_at_once(self):
        tmp = tempfile.mkdtemp(prefix="runpy_")
        try:
            env = dict(os.environ, TMPDIR=tmp)
            cmd = [sys.executable, "-B", os.path.join(PASSES, "run.py"), "dead_stores", "chain_pointer"]
            ps = [subprocess.Popen(cmd, cwd=PASSES, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                  for _ in range(2)]
            outs = [p.communicate(timeout=1200)[0] for p in ps]
            for p, o in zip(ps, outs):
                self.assertEqual(p.returncode, 0, o)
                self.assertNotIn("ERROR", o)
            self.assertEqual([f for f in os.listdir(tmp) if f.startswith("msl-passes")], [])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
