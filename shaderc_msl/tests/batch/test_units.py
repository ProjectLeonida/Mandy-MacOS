import json
import multiprocessing as mp
import os
import shutil
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools"))

import batch_index as BI  # noqa: E402
import batch_sched as BS  # noqa: E402
import src_cache as SC  # noqa: E402


def racer(root, k, payload, out_q, hold_s):
    state, m = SC.acquire(root, k, wait_s=60)
    if state == "owner":
        lib = os.path.join(root, "w%d.bin" % os.getpid())
        with open(lib, "wb") as f:
            f.write(payload)
        time.sleep(hold_s)
        SC.publish(root, k, {"status": "ok", "opt": "default", "first_key": str(os.getpid())}, lib)
        SC.release(root, k)
        os.remove(lib)
    m = SC.lookup(root, k)
    out_q.put((state, open(m["metallib"], "rb").read() == payload, m["first_key"]))


class SrcCacheTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_key(self):
        v = {"metal": "x"}
        self.assertEqual(SC.key([b"a"], ["-c"], v), SC.key([b"a"], ["-c"], v))
        self.assertNotEqual(SC.key([b"a"], ["-c"], v), SC.key([b"a"], ["-c", "-O0"], v))
        self.assertNotEqual(SC.key([b"a"], ["-c"], v), SC.key([b"a"], ["-c"], {"metal": "y"}))
        self.assertNotEqual(SC.key([b"ab"], ["-c"], v), SC.key([b"a", b"b"], ["-c"], v))

    def test_publish_lookup_failure(self):
        k = SC.key([b"src"], [], {})
        self.assertIsNone(SC.lookup(self.d, k))
        self.assertEqual(SC.acquire(self.d, k)[0], "owner")
        SC.publish(self.d, k, {"status": "metal_fail", "error": "e"})
        SC.release(self.d, k)
        state, m = SC.acquire(self.d, k)
        self.assertEqual((state, m["status"], m["metallib"]), ("hit", "metal_fail", None))

    def test_stale_lock(self):
        k = SC.key([b"stale"], [], {})
        d, lib, meta, lock = SC.paths(self.d, k)
        os.makedirs(d)
        p = mp.Process(target=time.sleep, args=(0,))
        p.start()
        p.join()
        with open(lock, "w") as f:
            f.write("%d %.3f\n" % (p.pid, time.time()))
        self.assertEqual(SC.acquire(self.d, k, wait_s=5)[0], "owner")

    def test_meta_without_lib_is_miss(self):
        k = SC.key([b"x"], [], {})
        SC.publish(self.d, k, {"status": "ok"})
        self.assertIsNone(SC.lookup(self.d, k))

    def test_concurrent_writers(self):
        k = SC.key([b"race"], ["-c"], {})
        payload = os.urandom(1 << 20)
        q = mp.Queue()
        ps = [mp.Process(target=racer, args=(self.d, k, payload, q, 0.3)) for _ in range(8)]
        for p in ps:
            p.start()
        res = [q.get(timeout=120) for _ in ps]
        for p in ps:
            p.join()
        self.assertTrue(all(ok for _, ok, _ in res))
        self.assertEqual(sum(s == "owner" for s, _, _ in res), 1)
        self.assertEqual(len({fk for _, _, fk in res}), 1)
        left = [f for _, _, fs in os.walk(self.d) for f in fs if f.endswith((".part", ".lock")) or "stale" in f]
        self.assertEqual(left, [])

    def test_place_is_atomic_link(self):
        src = os.path.join(self.d, "a")
        open(src, "wb").write(b"1234")
        dst = os.path.join(self.d, "b")
        open(dst, "wb").write(b"old")
        SC.place(src, dst)
        self.assertEqual(open(dst, "rb").read(), b"1234")
        self.assertEqual(sorted(os.listdir(self.d)), ["a", "b"])
        self.assertEqual(os.stat(src).st_ino, os.stat(dst).st_ino)

    def test_enabled(self):
        old = os.environ.pop("SHADERC_SRC_DEDUPE", None)
        try:
            self.assertFalse(SC.enabled({}))
            self.assertTrue(SC.enabled({"src_dedupe": True}))
            os.environ["SHADERC_SRC_DEDUPE"] = "1"
            self.assertTrue(SC.enabled({}))
        finally:
            os.environ.pop("SHADERC_SRC_DEDUPE", None)
            if old is not None:
                os.environ["SHADERC_SRC_DEDUPE"] = old


class SchedTest(unittest.TestCase):
    items = [("a", "vs", {}), ("b", "cs", {}), ("c", "ps", {}), ("d", "cs", {})]
    sizes = {"a": 900, "b": 100, "c": 500, "d": 300}

    def size_of(self, it):
        return self.sizes[it[0]]

    def test_orders(self):
        self.assertEqual([i[0] for i in BS.order_items(self.items, self.size_of, "default")], ["a", "b", "c", "d"])
        self.assertEqual([i[0] for i in BS.order_items(self.items, self.size_of, "size")], ["a", "c", "d", "b"])
        self.assertEqual([i[0] for i in BS.order_items(self.items, self.size_of, "lpt")], ["d", "c", "b", "a"])
        with self.assertRaises(ValueError):
            BS.order_items(self.items, self.size_of, "nope")

    def test_model_learns(self):
        m = BS.Model()
        for i in range(BS.MIN_ROWS):
            m.add_row("vs", {"spv_bytes": 1000, "cross_s": 1.0, "metal_s": 9.0, "metal_rss_mb": 100 + i})
        self.assertAlmostEqual(m.s_per_byte("vs"), 0.01)
        m.add_row("vs", {"spv_bytes": 1000, "cross_s": 1.0, "metal_s": 100.0, "cached": True})
        self.assertAlmostEqual(m.s_per_byte("vs"), 0.01)
        self.assertGreaterEqual(m.rss_of(1000), 104 * 2**20 - 1)

    def test_auto_jobs(self):
        self.assertEqual(BS.auto_jobs(4, 6, None, 1, 0), 7)
        self.assertEqual(BS.auto_jobs(4, 6, None, 1, 0, background=True), 6)
        self.assertEqual(BS.auto_jobs(4, 6, 10 << 30, 2 << 30, 4 << 30), 3)
        self.assertEqual(BS.auto_jobs(4, 6, 1 << 30, 2 << 30, 4 << 30), 1)

    def test_mem_guard(self):
        free = [8 << 30]
        m = BS.Model()
        g = BS.MemGuard(4 << 30, m, BS.FreeMem(ttl=0, probe=lambda: free[0]))
        self.assertTrue(g.admit(1 << 20, busy=True))
        free[0] = 4 << 30
        self.assertFalse(g.admit(1 << 20, busy=True))
        self.assertTrue(g.admit(1 << 20, busy=False))
        self.assertEqual(g.held, 1)
        self.assertTrue(BS.MemGuard(0, m).admit(10 << 30, busy=True))

    def test_progress_eta(self):
        now = [0.0]
        lines = []
        items = [("a", "cs", {}), ("b", "cs", {}), ("c", "cs", {})]
        sizes = {"a": 2 << 20, "b": 1 << 20, "c": 1 << 20}
        p = BS.Progress(items, lambda it: sizes[it[0]], BS.Model(), every_s=5, out=lines.append,
                        clock=lambda: now[0])
        self.assertIsNone(p.eta())
        now[0] = 20.0
        p.finish("a", {"spv_bytes": 2 << 20, "cross_s": 1, "metal_s": 19})
        self.assertAlmostEqual(p.eta(), 20.0)
        self.assertIsNotNone(p.tick())
        self.assertIsNone(p.tick())
        self.assertIn("eta 0m20s", lines[0])

    def test_o0_threshold(self):
        t = 600
        rows = [{"spv_bytes": b, "cross_s": 1, "opt": o, "metal_s": s} for b, o, s in
                [(9e6, "O0", 600.1), (8e6, "O0", 600.2), (7e6, "O0", 600.0), (6e6, "default", 300), (5e6, "O0", 600)]]
        self.assertEqual(BS.o0_threshold(rows, t), 7e6)
        self.assertIsNone(BS.o0_threshold(rows[1:], t))
        rows.append({"spv_bytes": 9.5e6, "cross_s": 1, "opt": "O0", "metal_s": 0.0, "o0_direct": {"pass": "o0_direct"}})
        self.assertEqual(BS.o0_threshold(rows, t), 7e6)

    def test_free_mem(self):
        f = BS.free_mem()
        self.assertTrue(f is None or f > 0)
        p, e = BS.cores()
        self.assertGreaterEqual(p, 1)


class IndexTest(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.spv = os.path.join(self.d, "s.spv")
        open(self.spv, "wb").write(b"\x03\x02\x23\x07" * 8)
        self.p = os.path.join(self.d, "run", "index.tsv")

    def tearDown(self):
        shutil.rmtree(self.d, ignore_errors=True)

    def test_roundtrip_and_invalidation(self):
        fp = BI.fingerprint(self.spv, {"vs_route": "lane"})
        ix = BI.Index(self.p, "env1")
        self.assertIsNone(ix.get("s", fp))
        ix.put("s", fp, "k1", "ok")
        ix.put("t", fp, "k2", "driver_error")
        ix.close()
        ix = BI.Index(self.p, "env1")
        self.assertEqual(ix.get("s", fp), ("k1", "ok"))
        self.assertIsNone(ix.get("t", fp))
        self.assertIsNone(ix.get("s", BI.fingerprint(self.spv, {"vs_route": "kernel"})))
        self.assertIsNone(BI.Index(self.p, "env2").get("s", fp))
        time.sleep(0.01)
        open(self.spv, "ab").write(b"\0\0\0\0")
        self.assertNotEqual(BI.fingerprint(self.spv, {"vs_route": "lane"}), fp)

    def test_env_change_rewrites(self):
        ix = BI.Index(self.p, "env1")
        ix.put("s", "fp", "k1", "ok")
        ix.close()
        ix = BI.Index(self.p, "env2")
        ix.put("u", "fp", "k3", "ok")
        ix.close()
        lines = open(self.p).read().splitlines()
        self.assertEqual(lines, [BI.HEADER + "env2", "u\tfp\tk3\tok"])

    def test_truncated_tail_and_compaction(self):
        ix = BI.Index(self.p, "e")
        for i in range(5):
            ix.put("s", "fp%d" % i, "k%d" % i, "ok")
        ix.close()
        with open(self.p, "a") as f:
            f.write("half\tline")
        ix = BI.Index(self.p, "e")
        self.assertEqual(ix.get("s", "fp4"), ("k4", "ok"))
        ix.put("v", "fp", "kv", "ok")
        ix.close()
        ix = BI.Index(self.p, "e")
        self.assertEqual(sorted(ix.rows), ["s", "v"])
        self.assertEqual(len(open(self.p).read().splitlines()), 3)

    def test_env_hash_tracks_code(self):
        tools = os.path.join(self.d, "tools")
        os.makedirs(tools)
        open(os.path.join(tools, "a.py"), "w").write("x = 1\n")
        h1 = BI.env_hash({"t": 1}, {"metal": "v"}, {"version": 1}, tools)
        open(os.path.join(tools, "a.py"), "w").write("x = 2\n")
        self.assertNotEqual(h1, BI.env_hash({"t": 1}, {"metal": "v"}, {"version": 1}, tools))


if __name__ == "__main__":
    unittest.main()
