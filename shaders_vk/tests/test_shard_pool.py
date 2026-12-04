import json
import os
import shutil
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
import shard_pool  # noqa: E402

STUB = r'''
import json, os, sys, time
a = sys.argv[1:]
src, out = a[0], a[a.index("--out") + 1]
files = sorted(f for f in os.listdir(src) if f.endswith(".s"))
if "--merge" in a:
    parts = sorted(f for f in os.listdir(out) if f.startswith("index.part"))
    counts = {json.load(open(os.path.join(out, f.replace("index.part", "shard"))))["count"] for f in parts}
    if len(counts) != 1 or len(parts) != counts.pop():
        sys.exit(3)
    index = {}
    for f in parts:
        index.update(json.load(open(os.path.join(out, f))))
    json.dump(index, open(os.path.join(out, "index.json"), "w"), sort_keys=True)
    print("merged %d" % len(index))
    sys.exit(0)
i, n = (int(x) for x in a[a.index("--shard") + 1].split("/"))
json.dump({"index": i, "count": n}, open(os.path.join(out, "shard%d.json" % i), "w"))
with open(os.path.join(out, "trace.log"), "a") as t:
    t.write("start %d %.6f\n" % (i, time.time()))
fail = os.path.join(out, "fail.%d" % i)
if os.path.exists(fail):
    left = int(open(fail).read())
    if left > 0:
        open(fail, "w").write(str(left - 1))
        sys.exit(7)
index = {}
for f in files[i::n]:
    time.sleep(os.path.getsize(os.path.join(src, f)) / 4000.0)
    open(os.path.join(out, f[:-2] + ".spv"), "a").write("x")
    index[f[:-2]] = {"shard": i, "flags": [x for x in a if x.startswith("--f")]}
with open(os.path.join(out, "trace.log"), "a") as t:
    t.write("end %d %.6f\n" % (i, time.time()))
json.dump(index, open(os.path.join(out, "index.part%d.json" % i), "w"))
'''


def overlap(out):
    events = []
    with open(os.path.join(out, "trace.log")) as f:
        for line in f:
            kind, i, t = line.split()
            events.append((float(t), 1 if kind == "start" else -1))
    live = peak = 0
    for _, d in sorted(events, key=lambda e: (e[0], e[1])):
        live += d
        peak = max(peak, live)
    return peak


class Pool(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.src = os.path.join(self.root, "disasm")
        self.out = os.path.join(self.root, "spv")
        os.makedirs(self.src)
        os.makedirs(self.out)
        self.stub = os.path.join(self.root, "stub.py")
        with open(self.stub, "w") as f:
            f.write(STUB)
        for k in range(60):
            with open(os.path.join(self.src, "p%03d.s" % k), "w") as f:
                f.write("x" * (40 + (k * 37) % 160))
        self.lines = []

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def go(self, jobs=3, over=4, retries=1, flags=("--f1",)):
        return shard_pool.translate(self.stub, self.src, self.out, jobs, list(flags), self.lines.append, over, retries,
                                    least=4)

    def index(self):
        with open(os.path.join(self.out, "index.json")) as f:
            return json.load(f)

    def test_all_once(self):
        r = self.go()
        self.assertEqual((r["bad"], r["merge_rc"], r["files"], r["count"], r["kept"]), ([], 0, 60, 12, 0))
        index = self.index()
        self.assertEqual(sorted(index), ["p%03d" % k for k in range(60)])
        self.assertEqual({m["flags"][0] for m in index.values()}, {"--f1"})
        for k in range(60):
            self.assertEqual(os.path.getsize(os.path.join(self.out, "p%03d.spv" % k)), 1)
        self.assertLessEqual(overlap(self.out), 3)
        self.assertEqual(r["peak"], 3)

    def test_resume_keeps_finished(self):
        self.go()
        os.remove(os.path.join(self.out, "index.part5.json"))
        os.remove(os.path.join(self.out, "trace.log"))
        r = self.go()
        self.assertEqual((r["kept"], r["bad"], r["merge_rc"]), (11, [], 0))
        with open(os.path.join(self.out, "trace.log")) as f:
            self.assertEqual([l.split()[1] for l in f], ["5", "5"])
        self.assertEqual(len(self.index()), 60)

    def test_other_count_dropped(self):
        self.go(over=2)
        r = self.go(over=4)
        self.assertEqual((r["kept"], r["count"], r["bad"]), (0, 12, []))
        self.assertEqual(len(self.index()), 60)
        self.assertEqual(len([f for f in os.listdir(self.out) if f.startswith("index.part")]), 12)

    def test_retry_then_ok(self):
        with open(os.path.join(self.out, "fail.2"), "w") as f:
            f.write("1")
        r = self.go()
        self.assertEqual((r["bad"], r["retried"], r["merge_rc"]), ([], 1, 0))
        self.assertEqual(len(self.index()), 60)

    def test_failure_reported_no_merge(self):
        with open(os.path.join(self.out, "fail.2"), "w") as f:
            f.write("5")
        r = self.go()
        self.assertEqual(r["bad"], [(2, 7)])
        self.assertNotIn("merge_rc", r)
        self.assertFalse(os.path.exists(os.path.join(self.out, "index.json")))

    def test_over_one_is_one_shard_per_job(self):
        r = self.go(jobs=3, over=1)
        self.assertEqual((r["count"], r["peak"], r["bad"]), (3, 3, []))
        self.assertEqual(len(self.index()), 60)


class Plan(unittest.TestCase):
    def test_shard_count(self):
        self.assertEqual(shard_pool.shard_count(4000, 8, 8), 64)
        self.assertEqual(shard_pool.shard_count(1000, 8, 8), 31)
        self.assertEqual(shard_pool.shard_count(1000, 8, 1), 8)
        self.assertEqual(shard_pool.shard_count(40, 8, 8, 4), 10)
        self.assertEqual(shard_pool.shard_count(3, 8, 8), 8)
        self.assertEqual(shard_pool.shard_count(0, 8, 8), 8)

    def test_defaults(self):
        fast, slow = shard_pool.cores()
        self.assertGreaterEqual(fast, 1)
        self.assertGreaterEqual(shard_pool.default_jobs(), 1)
        self.assertLessEqual(shard_pool.default_jobs(), max(1, fast + slow - 1))
        self.assertIn(shard_pool.default_over(), (4, 8))


if __name__ == "__main__":
    unittest.main()
