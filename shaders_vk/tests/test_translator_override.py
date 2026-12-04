import contextlib
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FORK = os.path.join(ROOT, "translator-fork", "tools")
sys.path.insert(0, os.path.join(ROOT, "translator"))
sys.path.insert(0, os.path.join(ROOT, "translator-fork", "tests", "speed"))
sys.dont_write_bytecode = True

import make_game as MG  # noqa: E402
import progs  # noqa: E402

LOCAL = "--assembler python --no-validate"
LEAN = ("--desc-memo,--lane-once,--store-merge,--reg-forward,--dead-writes,--select-fold,--const-fold,"
        "--expr-memo,--reg-once")
KEYS = ("LEONIDA_TRANSLATOR", "LEONIDA_TRANSLATOR_FLAGS", "LEONIDA_FAST_SETUP", "LEONIDA_SHARD_OVER")
ARGS = types.SimpleNamespace(f16_interp_fallback=True, loop_limit=397)


@contextlib.contextmanager
def env(**kw):
    saved = {k: os.environ.get(k) for k in KEYS}
    for k in KEYS:
        os.environ.pop(k, None)
    os.environ.update(kw)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def modules(out):
    res = {}
    for f in sorted(os.listdir(out)):
        if f.endswith(".spv"):
            with open(os.path.join(out, f), "rb") as h:
                res[f] = hashlib.sha256(h.read()).hexdigest()
    with open(os.path.join(out, "index.json")) as h:
        return res, json.load(h)


def size(out):
    return sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out) if f.endswith(".spv"))


class Override(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = tempfile.mkdtemp(prefix="translator-override-")
        root = os.path.join(cls.d, "src")
        os.makedirs(os.path.join(root, "disasm"))
        os.makedirs(os.path.join(root, "fspx"))
        cls.names = []
        for i, (name, code, threads, rsrc2, wave32) in enumerate(progs.programs()):
            if i % 3 == 0:
                progs.listing(root, name, code, threads, rsrc2, wave32)
                cls.names.append(name)
        cls.src = os.path.join(root, "disasm")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.d, ignore_errors=True)

    def translate(self, out):
        with contextlib.redirect_stdout(io.StringIO()):
            MG.translate(self.src, out, 2, emulate=True, fallbacks=MG.fallback_flags(ARGS))
        return modules(out)

    def test_unset_is_the_old_behaviour(self):
        with env():
            self.assertEqual(MG.translator_tools(), MG.TOOLS)
            self.assertEqual(MG.translator_extra_flags(), ())
            self.assertEqual(MG.fallback_flags(ARGS), ("--f16-interp-fallback", "--loop-limit=397"))
            self.assertEqual(MG.translation_sources_digest(), MG.sources_digest(MG.TOOLS, MG.TRANSLATION_SOURCES))

    def test_paths_and_digests(self):
        with env():
            plain = MG.translator_digest(), MG.translation_sources_digest()
        for path in (FORK, os.path.join(FORK, "rdna2spirv.py")):
            with env(LEONIDA_TRANSLATOR=path):
                self.assertEqual(MG.translator_tools(), FORK)
                self.assertNotEqual(MG.translator_digest(), plain[0])
                self.assertNotEqual(MG.translation_sources_digest(), plain[1])
        with env(LEONIDA_TRANSLATOR_FLAGS=" --a,--b  --c=1 ,"):
            self.assertEqual(MG.translator_extra_flags(), ("--a", "--b", "--c=1"))
            self.assertEqual(MG.fallback_flags(ARGS)[-3:], ("--a", "--b", "--c=1"))
        with env(LEONIDA_TRANSLATOR=os.path.join(self.d, "none")):
            with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                self.assertRaises(SystemExit, MG.translator_tools)

    def test_fork_writes_the_same_modules(self):
        with env(LEONIDA_TRANSLATOR_FLAGS=LOCAL):
            a = self.translate(os.path.join(self.d, "main"))
        with env(LEONIDA_TRANSLATOR=FORK, LEONIDA_TRANSLATOR_FLAGS=LOCAL):
            b = self.translate(os.path.join(self.d, "fork"))
        self.assertEqual(len(a[0]), len(self.names))
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[1], b[1])

    def test_flags_reach_the_translator_and_redo_the_shards(self):
        out = os.path.join(self.d, "lean")
        with env(LEONIDA_TRANSLATOR=FORK, LEONIDA_TRANSLATOR_FLAGS=LOCAL):
            a = self.translate(out)
            before = size(out)
        with env(LEONIDA_TRANSLATOR=FORK, LEONIDA_TRANSLATOR_FLAGS=LOCAL + " " + LEAN):
            b = self.translate(out)
            with open(os.path.join(out, MG.SHARD_PLAN)) as f:
                plan = json.load(f)
        self.assertEqual(sorted(a[0]), sorted(b[0]))
        self.assertIn("--reg-once", plan["fallbacks"])
        self.assertNotEqual(a[0], b[0])
        self.assertLess(size(out), before * 0.9)

    def test_build_corpus_reads_the_same_switches(self):
        code = "import build_corpus as b; print(b.TRANSLATOR); print(' '.join(b.EXTRA_FLAGS))"
        e = dict(os.environ, LEONIDA_TRANSLATOR=FORK, LEONIDA_TRANSLATOR_FLAGS="--desc-memo,--lane-once",
                 PYTHONPATH=os.path.join(ROOT, "tools"))
        r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=e)
        self.assertEqual(r.stdout.split("\n")[:2], [os.path.join(FORK, "rdna2spirv.py"), "--desc-memo --lane-once"], r.stderr)
        for k in ("LEONIDA_TRANSLATOR", "LEONIDA_TRANSLATOR_FLAGS"):
            e.pop(k)
        r = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=e)
        self.assertEqual(r.stdout.split("\n")[:2], [os.path.join(ROOT, "translator", "tools", "rdna2spirv.py"), ""], r.stderr)


if __name__ == "__main__":
    unittest.main()
