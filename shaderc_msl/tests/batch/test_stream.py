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

sys.path.insert(0, synth_corpus.TOOLS)
sys.path.insert(0, os.path.join(synth_corpus.ROOT, "shaders_vk", "tools"))

import shard_pool  # noqa: E402
import stream_batch as SB  # noqa: E402

STUB = os.path.join(HERE, "stub_translator.py")
FORK = os.path.join(synth_corpus.FORK, "tools", "rdna2spirv.py")
FORK_FLAGS = ["--assembler", "python", "--no-validate", "--loop-limit", "397", "--wave64-emulate",
              "--f16-interp-fallback"]
NAMES = ["cs_wave_p1_8", "cs_wave_p0_8", "cs_wfall_2", "cs_wave_p4_8", "cs_synth_40_w32", "cs_e2e_flat_6",
         "cs_wfall_1", "cs_wave_p5_8"]
VOLATILE = {"pre_s", "cross_s", "metal_s", "metal_o0_s", "metallib_s", "total_s", "cross_rss_mb", "metal_rss_mb",
            "wall_s", "peak_child_rss_mb", "src_state", "first_key", "spv"}
ARGS = ["--extra-dirs", "", "--runtime-logs", "/nonexistent/*.log", "--src-dedupe", "--jobs", "3"]


def cas_state(build):
    cas = os.path.join(build, "cas")
    out = {}
    for root, _, files in os.walk(cas):
        for f in files:
            if f.startswith(".") or f.endswith((".lock", ".part")):
                continue
            p = os.path.join(root, f)
            rel = os.path.relpath(p, cas)
            if f.endswith(".json"):
                d = json.load(open(p))
                if isinstance(d, dict):
                    d = {k: v for k, v in d.items() if k not in VOLATILE}
                    d.pop("src_hit", None)
                    d.pop("src_first_key", None)
                out[rel] = json.dumps(d, sort_keys=True)
            else:
                with open(p, "rb") as fh:
                    out[rel] = hashlib.sha256(fh.read()).hexdigest()
    return out


def manifest(build):
    with open(os.path.join(build, "runs", "main", "manifest.tsv")) as f:
        return f.read()


def two_stage(translator, src, out, build, flags, over=2):
    r = shard_pool.translate(translator, src, out, 2, list(flags), over=over)
    assert not r["bad"] and r["merge_rc"] == 0, r
    b = subprocess.run([sys.executable, "-B", os.path.join(synth_corpus.TOOLS, "batch.py"), "--spirv-dir", out,
                        "--build", build, "--fast-resume"] + ARGS, capture_output=True, text=True)
    assert b.returncode == 0, b.stderr[-2000:]


def stub_src(root, spirv):
    src = os.path.join(root, "disasm")
    lib = os.path.join(root, "lib")
    os.makedirs(src)
    shutil.copytree(spirv, lib)
    for f in os.listdir(lib):
        if f.endswith(".spv"):
            open(os.path.join(src, f[:-4] + ".s"), "w").close()
    return src


class StreamTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(prefix="stream_")
        cls.spirv = synth_corpus.make(os.path.join(cls.d, "corpus"), NAMES, 3, 1)
        cls.src = stub_src(os.path.join(cls.d, "stub"), cls.spirv)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d, ignore_errors=True)

    def check_same(self, b1, b2):
        self.assertEqual(manifest(b1), manifest(b2))
        c1, c2 = cas_state(b1), cas_state(b2)
        self.assertEqual(sorted(c1), sorted(c2))
        self.assertEqual({k: v for k, v in c1.items() if c2[k] != v}, {})

    def test_stub_stream_equals_two_stage(self):
        os.environ["STUB_DELAY"] = "0.3"
        two_stage(STUB, self.src, os.path.join(self.d, "s1"), os.path.join(self.d, "b1"), [])
        r = SB.drive(STUB, self.src, os.path.join(self.d, "s2"), os.path.join(self.d, "b2"), 2, 4, over=3, args=ARGS)
        self.assertTrue(r["ok"], r)
        self.assertGreater(r["stream"]["accepted"], 0)
        self.assertLess(r["timeline"].get("first_shard", 1e9), r["timeline"]["translated"])
        self.assertEqual(r["stream"]["rejected"], 0)
        self.check_same(os.path.join(self.d, "b1"), os.path.join(self.d, "b2"))
        rows = SB.read_rows(os.path.join(self.d, "b2", "runs", "main", "results.jsonl"))
        self.assertEqual(sum(1 for x in rows.values() if "stream_opts" in x), r["stream"]["accepted"])

    def test_real_translator_stream(self):
        root = os.path.join(self.d, "fork")
        os.makedirs(os.path.join(root, "disasm"))
        os.makedirs(os.path.join(root, "fspx"))
        sys.path.insert(0, synth_corpus.SPEED)
        import progs
        want = set(NAMES)
        for name, code, threads, rsrc2, wave32 in progs.programs():
            if name in want:
                progs.listing(root, name, code, threads, rsrc2, wave32)
        src = os.path.join(root, "disasm")
        two_stage(FORK, src, os.path.join(root, "s1"), os.path.join(root, "b1"), FORK_FLAGS)
        r = SB.drive(FORK, src, os.path.join(root, "s2"), os.path.join(root, "b2"), 2, 4, FORK_FLAGS, over=4,
                     args=ARGS)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["stream"]["rejected"], 0)
        self.check_same(os.path.join(root, "b1"), os.path.join(root, "b2"))

    def test_finalize_rejects_changed_module(self):
        out = os.path.join(self.d, "s3")
        build = os.path.join(self.d, "b3")
        os.environ["STUB_DELAY"] = "0"
        r = shard_pool.translate(STUB, self.src, out, 2, [], over=1)
        self.assertEqual(r["merge_rc"], 0)
        a = SB.batch_args(out, build, ARGS)
        fol = SB.follower_for(a, max_jobs=2).start()
        fol.drain(2)
        keys = [rec["row"]["key"] for rec in fol.rows.values()]
        victim = sorted(k for k, rec in fol.rows.items() if keys.count(rec["row"]["key"]) == 1)[0]
        key = fol.rows[victim]["row"]["key"]
        with open(os.path.join(out, victim + ".spv"), "ab") as f:
            f.write(b"\0\0\0\0")
        index = json.load(open(os.path.join(out, "index.json")))
        fin = fol.finalize(index)
        self.assertEqual(fin["rejected"], 1)
        self.assertFalse(os.path.exists(os.path.join(build, "cas", key[:2], key + ".json")))
        rows = SB.read_rows(os.path.join(build, "runs", "main", "results.jsonl"))
        self.assertNotIn(victim, rows)
        self.assertEqual(len(rows), fin["accepted"])

    def test_make_game_translate_streams(self):
        root = os.path.join(self.d, "mg")
        tools = os.path.join(root, "tools")
        os.makedirs(tools)
        shutil.copyfile(STUB, os.path.join(tools, "rdna2spirv.py"))
        spirv, store, ref = (os.path.join(root, x) for x in ("spirv", "store", "ref"))
        sys.path.insert(0, os.path.join(synth_corpus.ROOT, "shaders_vk", "translator"))
        import make_game as MG
        env = {"LEONIDA_FAST_SETUP": "1", "LEONIDA_STREAM_STORE": store, "LEONIDA_MAX_JOBS": "4",
               "LEONIDA_SHARD_OVER": "3", "STUB_DELAY": "0.3"}
        saved = {k: os.environ.get(k) for k in env}
        old_tools = MG.TOOLS
        os.environ.update(env)
        MG.TOOLS = tools
        try:
            MG.translate(self.src, spirv, 2)
            MG.finish_stream()
        finally:
            MG.TOOLS = old_tools
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        rep = json.load(open(os.path.join(store, "runs", "main", "stream.report.json")))
        self.assertTrue(rep["ok"])
        self.assertGreater(rep["accepted"], 0)
        rows = SB.read_rows(os.path.join(store, "runs", "main", "results.jsonl"))
        self.assertEqual(sum(1 for r in rows.values() if "stream_opts" in r), rep["accepted"])
        fast = ["--fast", "--fast-resume", "--extra-dirs", "", "--runtime-logs", "/nonexistent/*.log"]
        envb = dict(os.environ, LEONIDA_MAX_JOBS="4")
        for b in (store, ref):
            r = subprocess.run([sys.executable, "-B", os.path.join(synth_corpus.TOOLS, "batch.py"), "--spirv-dir", spirv,
                                "--build", b] + fast, capture_output=True, text=True, env=envb)
            self.assertEqual(r.returncode, 0, r.stderr[-2000:])
        self.check_same(ref, store)
        summ = json.load(open(os.path.join(store, "runs", "main", "summary.json")))
        self.assertEqual(summ["this_invocation"]["new"] + summ["this_invocation"]["cached"], 0)

    def test_budget(self):
        b = SB.Budget(6)
        self.assertEqual(b.compile_slots(2), 4)
        self.assertEqual(b.compile_slots(9), 0)
        p = os.path.join(self.d, "budget")
        SB.write_budget(p, 3)
        self.assertEqual(SB.Budget(6, p).compile_slots(5), 3)
        SB.write_budget(p, 30)
        self.assertEqual(SB.Budget(6, p).compile_slots(), 6)


if __name__ == "__main__":
    unittest.main()
