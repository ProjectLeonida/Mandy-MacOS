#!/usr/bin/env python3
import argparse, concurrent.futures as cf, hashlib, json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import batch as B  # noqa: E402
import batch_index as BI  # noqa: E402
import batch_sched as BS  # noqa: E402
import shaderc_msl as S  # noqa: E402

PART_RE = re.compile(r"^index\.part(\d+)\.json$")
FINAL = ("ok", "cross_fail", "metal_fail", "metallib_fail", "variant_fail")
STREAM = "stream.jsonl"
SHARD_POOL = os.path.join(os.path.dirname(os.path.dirname(HERE)), "shaders_vk", "tools")


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def read_rows(path):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
                out[r["stem"]] = r
            except (ValueError, KeyError, TypeError):
                pass
    return out


def batch_args(spirv, build, args):
    a = B.make_parser().parse_args(["--spirv-dir", spirv, "--build", build] + list(args))
    B.apply_fast(a)
    return a


class Budget:
    def __init__(self, total, path=None):
        self.total, self.path = total, path

    def compile_slots(self, translators_wanted=0):
        if self.path:
            try:
                with open(self.path) as f:
                    return max(0, min(self.total, int(f.read().split()[0])))
            except (OSError, ValueError, IndexError):
                pass
        return max(0, self.total - translators_wanted)


def write_budget(path, n):
    part = "%s.%d.part" % (path, os.getpid())
    with open(part, "w") as f:
        f.write("%d\n" % max(0, n))
    os.replace(part, path)


class Follower:
    def __init__(self, spirv_dir, build, extra, run="main", vs_route="lane", huge_mb=6.0, max_jobs=4,
                 defer=("ms",), model=None, log=None, nice=0, background=False):
        self.spirv = os.path.abspath(spirv_dir)
        self.build = build
        self.cas = os.path.join(build, "cas")
        self.run_dir = os.path.join(build, "runs", run)
        os.makedirs(self.run_dir, exist_ok=True)
        self.stream_p = os.path.join(self.run_dir, STREAM)
        self.res_p = os.path.join(self.run_dir, "results.jsonl")
        self.extra = dict(extra)
        self.vs_route = vs_route
        self.huge_b = int(huge_mb * 2**20)
        self.max_jobs = max(1, max_jobs)
        self.defer = set(defer)
        self.dxbc_dir = os.path.join(os.path.dirname(self.spirv), "dxbc")
        self.model = model or BS.Model()
        self.log = log or (lambda m: None)
        self.nice, self.background = nice, background
        self.parts = set()
        self.meta = {}
        self.queue = []
        self.pending = {}
        self.rows = {}
        self.deferred = []
        self.reused = 0
        self.compiled = 0
        self.busy_s = 0.0
        self.peak = 0
        self.prev = read_rows(self.stream_p)
        done = read_rows(self.res_p)
        self.skip = {k for k, r in done.items() if r.get("status") in FINAL}
        self.tr = None
        self.ex = None
        self.fo = None

    def opts(self, index, name):
        o = B.shader_opts(index, name, {}, self.dxbc_dir, self.vs_route)
        o.update(self.extra)
        return o

    def path(self, name):
        return os.path.join(self.spirv, name + ".spv")

    def start(self):
        self.tr = S.translator_id(self.spirv)
        S.tool_versions()
        self.ex = cf.ProcessPoolExecutor(self.max_jobs, initializer=B.init_worker,
                                         initargs=(self.spirv, self.cas, self.tr, os.path.join(self.build, "tmp"),
                                                   dict(S._TOOLS), self.nice, self.background))
        self.fo = open(self.stream_p, "a")
        return self

    def scan(self):
        new = 0
        try:
            names = os.listdir(self.spirv)
        except OSError:
            return 0
        for f in sorted(names):
            m = PART_RE.match(f)
            if not m or int(m.group(1)) in self.parts:
                continue
            doc = read_json(os.path.join(self.spirv, f))
            if not isinstance(doc, dict):
                continue
            self.parts.add(int(m.group(1)))
            for name in sorted(doc):
                new += self.add(name, doc[name])
        if new:
            sizes = {it[0]: os.path.getsize(self.path(it[0])) for it in self.queue}
            self.queue = BS.order_items(self.queue, lambda it: sizes[it[0]], "lpt", self.model)
            self.queue.reverse()
        return new

    def add(self, name, meta):
        if name in self.meta or name in self.skip or "/" in name:
            return 0
        self.meta[name] = meta
        st = meta.get("stage")
        if st in self.defer:
            self.deferred.append(name)
            return 0
        o = self.opts(self.meta, name)
        p = self.prev.get(name)
        if p and p.get("opts") == BI.opts_hash(o) and p.get("tr") == self.tr and p["row"].get("status") in FINAL:
            try:
                if sha_file(self.path(name)) == p["sha"]:
                    self.rows[name] = p
                    self.reused += 1
                    return 0
            except OSError:
                pass
        self.queue.append((name, st, o))
        return 1

    def submit(self, slots):
        cap = min(slots, self.max_jobs)
        while len(self.pending) < cap and self.queue:
            running_huge = any(v[3] for v in self.pending.values())
            pick = None
            for j in range(len(self.queue) - 1, -1, -1):
                big = os.path.getsize(self.path(self.queue[j][0])) >= self.huge_b
                if not (big and running_huge):
                    pick = (j, big)
                    break
            if pick is None:
                return
            item = self.queue.pop(pick[0])
            sha = sha_file(self.path(item[0]))
            fut = self.ex.submit(B.work, item)
            self.pending[fut] = (item, sha, BI.opts_hash(item[2]), pick[1], time.monotonic())
        self.peak = max(self.peak, len(self.pending))

    def collect(self, timeout):
        if not self.pending:
            if timeout:
                time.sleep(timeout)
            return 0
        fin, _ = cf.wait(set(self.pending), timeout=timeout, return_when=cf.FIRST_COMPLETED)
        for f in fin:
            item, sha, oh, _, t0 = self.pending.pop(f)
            self.busy_s += time.monotonic() - t0
            r = f.result()
            rec = {"stem": item[0], "stage": item[1], "sha": sha, "opts": oh, "tr": self.tr, "row": r}
            self.fo.write(json.dumps(rec) + "\n")
            self.fo.flush()
            self.rows[item[0]] = rec
            self.compiled += 1
            self.model.add_row(item[1], r)
        return len(fin)

    def step(self, slots, timeout):
        self.scan()
        self.submit(slots)
        self.collect(timeout)
        self.submit(slots)

    def drain(self, slots, poll=0.5):
        self.scan()
        while self.queue or self.pending:
            self.step(max(1, slots), poll)

    def finalize(self, index):
        tr_now = S.translator_id(self.spirv)
        done = read_rows(self.res_p)
        accepted, rejected = [], []
        for stem, rec in sorted(self.rows.items()):
            r = rec["row"]
            meta = index.get(stem)
            ok = (tr_now == rec.get("tr") and meta is not None and meta.get("stage") == rec["stage"]
                  and r.get("status") in FINAL and r.get("key") and stem not in done)
            if ok:
                try:
                    ok = BI.opts_hash(self.opts(index, stem)) == rec["opts"] and sha_file(self.path(stem)) == rec["sha"]
                except OSError:
                    ok = False
            (accepted if ok else rejected).append(rec)
        keep = {rec["row"]["key"] for rec in accepted} | {r.get("key") for r in done.values()}
        removed = 0
        for rec in rejected:
            k = rec["row"].get("key")
            if not k or rec["row"].get("cached") or k in keep:
                continue
            for ext in (".json", ".metallib", ".metal.gz"):
                try:
                    os.remove(os.path.join(self.cas, k[:2], k + ext))
                    removed += 1
                except OSError:
                    pass
        with open(self.res_p, "a") as fo:
            for rec in accepted:
                r = dict(rec["row"])
                r["stream_opts"] = rec["opts"]
                r["batch_ts"] = round(time.time(), 1)
                fo.write(json.dumps(r) + "\n")
        self.close()
        try:
            os.remove(self.stream_p)
        except OSError:
            pass
        return {"accepted": len(accepted), "rejected": len(rejected), "removed_files": removed,
                "deferred": len(self.deferred), "compiled": self.compiled, "reused": self.reused,
                "parts": len(self.parts), "peak": self.peak, "compile_busy_s": round(self.busy_s, 1)}

    def close(self):
        if self.ex is not None:
            self.ex.shutdown(wait=True, cancel_futures=True)
            self.ex = None
        if self.fo is not None:
            self.fo.close()
            self.fo = None


def follower_for(a, model=None, log=None, max_jobs=4):
    done = read_rows(os.path.join(a.build, "runs", a.run, "results.jsonl"))
    extra = B.extra_opts(a, B.o0_direct_bytes(a.o0_direct_mb, done.values()))
    if model is None and a.model:
        model = BS.Model()
        model.load(os.path.join(a.build, B.MODEL_FILE))
    return Follower(a.spirv_dir, a.build, extra, a.run, a.vs_route, a.huge_mb, max_jobs, model=model, log=log,
                    nice=a.nice, background=a.background)


def final_pass(spirv, build, args, python=None, log=None):
    cmd = [python or sys.executable, "-B", os.path.join(HERE, "batch.py"), "--spirv-dir", spirv, "--build", build,
           "--fast-resume"] + list(args)
    t0 = time.monotonic()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if log:
        log("final pass rc=%d in %.1f s" % (r.returncode, time.monotonic() - t0))
    return r


def drive(translator, src, spirv, build, tr_jobs, budget, flags=(), over=None, args=(), log=None, retries=1,
          python=None, max_compiles=4, least=32):
    log = log or (lambda m: None)
    if SHARD_POOL not in sys.path:
        sys.path.insert(0, SHARD_POOL)
    import shard_pool
    a = batch_args(spirv, build, [x for x in args if x != "--fast-resume"])
    fol = follower_for(a, log=log, max_jobs=min(budget, max_compiles))
    t0 = time.monotonic()
    timeline = {"start": 0.0}

    def wait(running, queued, poll):
        if fol.ex is None:
            fol.start()
        wanted = min(tr_jobs, running + queued)
        fol.step(max(0, budget - wanted), poll)

    def done(i):
        timeline.setdefault("first_shard", round(time.monotonic() - t0, 2))

    try:
        r = shard_pool.translate(translator, src, spirv, tr_jobs, list(flags), log, over, retries, python=python,
                                 least=least, slots=tr_jobs, wait=wait, on_done=done)
        timeline["translated"] = round(time.monotonic() - t0, 2)
        if r["bad"] or r.get("merge_rc") != 0:
            fol.close()
            return {"ok": False, "translate": r, "timeline": timeline}
        if fol.ex is None:
            fol.start()
        fol.drain(min(budget, max_compiles))
        timeline["streamed"] = round(time.monotonic() - t0, 2)
        index = read_json(os.path.join(spirv, "index.json")) or {}
        fin = fol.finalize(index)
    except BaseException:
        fol.close()
        raise
    fp = final_pass(spirv, build, args, python, log)
    timeline["done"] = round(time.monotonic() - t0, 2)
    return {"ok": fp.returncode == 0, "translate": {k: r[k] for k in ("count", "files", "peak", "seconds")},
            "stream": fin, "timeline": timeline, "final_rc": fp.returncode,
            "final_out": (fp.stdout + fp.stderr)[-1500:]}


def follow(spirv, build, args, budget_total, budget_file=None, parent=None, poll=1.0, log=None, max_compiles=4):
    log = log or (lambda m: None)
    a = batch_args(spirv, build, args)
    fol = follower_for(a, log=log, max_jobs=min(budget_total, max_compiles)).start()
    bud = Budget(budget_total, budget_file)
    index_p = os.path.join(spirv, "index.json")
    t0 = time.monotonic()
    try:
        while True:
            if parent and not alive(parent):
                log("translator driver %d is gone: stopping, %d rows kept for the next run" % (parent, len(fol.rows)))
                fol.close()
                return {"ok": False, "reason": "parent exited", "compiled": fol.compiled}
            merged = os.path.exists(index_p)
            fol.step(bud.compile_slots(), poll)
            if merged:
                break
        fol.drain(max(1, min(budget_total, max_compiles)))
        index = None
        for _ in range(60):
            index = read_json(index_p)
            if index is not None:
                break
            time.sleep(1.0)
        fin = fol.finalize(index or {})
    except BaseException:
        fol.close()
        raise
    fin["ok"] = True
    fin["seconds"] = round(time.monotonic() - t0, 1)
    log("stream: " + json.dumps(fin))
    return fin


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    tail = []
    if "--" in argv:
        at = argv.index("--")
        argv, tail = argv[:at], argv[at + 1:]
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("drive")
    d.add_argument("--translator", required=True)
    d.add_argument("--src", required=True)
    d.add_argument("--tr-jobs", type=int, default=3)
    d.add_argument("--over", type=int)
    d.add_argument("--least", type=int, default=32)
    f = sub.add_parser("follow")
    f.add_argument("--budget-file", default="")
    f.add_argument("--parent-pid", type=int, default=0)
    f.add_argument("--poll", type=float, default=1.0)
    for p in (d, f):
        p.add_argument("--spirv-dir", required=True)
        p.add_argument("--build", required=True)
        p.add_argument("--budget", type=int, default=0)
        p.add_argument("--max-compiles", type=int, default=int(os.environ.get("LEONIDA_STREAM_COMPILES", "4")))
        p.add_argument("--batch-arg", action="append", default=[])
        p.add_argument("--report", default="")
    a = ap.parse_args(argv)

    def log(msg):
        print("[%s] stream: %s" % (time.strftime("%H:%M:%S"), msg), flush=True)

    budget = a.budget or BS.auto_jobs(*BS.cores(), BS.free_mem(), 1 << 30, 4 << 30)
    if a.cmd == "drive":
        r = drive(a.translator, a.src, a.spirv_dir, a.build, a.tr_jobs, budget, tail, a.over, a.batch_arg, log,
                  max_compiles=a.max_compiles, least=max(1, a.least))
    else:
        r = follow(a.spirv_dir, a.build, a.batch_arg, budget, a.budget_file or None, a.parent_pid or None, a.poll,
                   log, a.max_compiles)
    if a.report:
        part = a.report + ".part"
        with open(part, "w") as fo:
            json.dump(r, fo, indent=1)
        os.replace(part, a.report)
    print(json.dumps({k: v for k, v in r.items() if k != "final_out"}))
    return 0 if r.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
