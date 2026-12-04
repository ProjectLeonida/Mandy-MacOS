import json, os, re, subprocess, sys, time

PRIOR_S_PER_MB = {"vs": 0.35, "ps": 2.5, "cs": 9.0, "ms": 2.5, "gs": 1.0}
PRIOR_RSS_BASE = 96 << 20
PRIOR_RSS_PER_BYTE = 400.0
MIN_ROWS = 5
MODEL_VERSION = 1
MODEL_CAP_ROWS = 20000
TIMEOUT_FACTOR = 10.0
TIMEOUT_MIN_S = 120
TIMEOUT_MAX_S = 1800


def sysctl_int(name, default=None):
    try:
        out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=5).stdout.strip()
        return int(out)
    except (OSError, ValueError, subprocess.SubprocessError):
        return default


def cores():
    p = sysctl_int("hw.perflevel0.physicalcpu")
    e = sysctl_int("hw.perflevel1.physicalcpu", 0)
    if p is None:
        return os.cpu_count() or 1, 0
    return p, e or 0


def total_mem():
    return sysctl_int("hw.memsize") or 0


VM_RE = re.compile(r"^Pages (free|inactive|speculative|purgeable)[^:]*:\s+(\d+)", re.M)


def free_mem():
    if sys.platform != "darwin":
        try:
            for line in open("/proc/meminfo"):
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
        except OSError:
            return None
        return None
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.search(r"page size of (\d+) bytes", out)
    page = int(m.group(1)) if m else 16384
    return sum(int(n) for _, n in VM_RE.findall(out)) * page


class FreeMem:
    def __init__(self, ttl=1.0, probe=free_mem):
        self.ttl, self.probe, self.t, self.v = ttl, probe, -1e9, None

    def __call__(self):
        now = time.monotonic()
        if now - self.t >= self.ttl:
            self.v, self.t = self.probe(), now
        return self.v

    def spend(self, n):
        if self.v is not None:
            self.v -= n


def auto_jobs(perf, eff, free_bytes, per_job_bytes, reserve_bytes, background=False):
    want = eff if background and eff else perf + eff // 2
    want = max(1, want)
    if free_bytes is None or per_job_bytes <= 0:
        return want
    fit = int(max(0, free_bytes - reserve_bytes) // per_job_bytes)
    return max(1, min(want, fit))


class Model:
    def __init__(self, prior_s_per_mb=None):
        self.prior = dict(PRIOR_S_PER_MB, **(prior_s_per_mb or {}))
        self.t = {}
        self.b = {}
        self.n = {}
        self.m = {}
        self.rss = []
        self.saved = {}
        self.saved_rss = None

    def add(self, stage, spv_bytes, step_s, rss_bytes=None, metal_s=None):
        if spv_bytes and step_s is not None:
            self.t[stage] = self.t.get(stage, 0.0) + step_s
            self.b[stage] = self.b.get(stage, 0) + spv_bytes
            self.n[stage] = self.n.get(stage, 0) + 1
            self.m[stage] = self.m.get(stage, 0.0) + (metal_s if metal_s is not None else step_s)
        if spv_bytes and rss_bytes:
            self.rss.append((spv_bytes, rss_bytes))

    def add_row(self, stage, r):
        if r.get("cached") or r.get("src_hit") or r.get("cross_s") is None:
            return
        if r.get("opt") == "O0" or r.get("status") in ("killed", "driver_error"):
            return
        step = sum(r.get(k) or 0 for k in ("pre_s", "cross_s", "metal_s", "metal_o0_s", "metallib_s"))
        rss = max(r.get("metal_rss_mb") or 0, r.get("cross_rss_mb") or 0) * 2**20
        self.add(stage, r.get("spv_bytes"), step, rss or None, r.get("metal_s"))

    def sums(self, stage):
        t, b, n, m = self.saved.get(stage, (0.0, 0, 0, 0.0))
        return t + self.t.get(stage, 0.0), b + self.b.get(stage, 0), n + self.n.get(stage, 0), m + self.m.get(stage, 0.0)

    def measured(self, stage):
        return self.sums(stage)[2] >= MIN_ROWS

    def s_per_byte(self, stage):
        t, b, n, _ = self.sums(stage)
        if n >= MIN_ROWS and b:
            return t / b
        return self.prior.get(stage, 2.0) / 2**20

    def metal_s_per_byte(self, stage):
        _, b, n, m = self.sums(stage)
        if n >= MIN_ROWS and b:
            return m / b
        return None

    def seconds(self, stage, spv_bytes):
        return spv_bytes * self.s_per_byte(stage)

    def envelope(self):
        pts = list(self.rss)
        base = slope = None
        n = len(pts)
        if self.saved_rss:
            base, slope, n0 = self.saved_rss
            n += n0
        if pts:
            b0 = min(r for _, r in pts)
            base = b0 if base is None else min(base, b0)
            s0 = max((r - base) / b for b, r in pts if b)
            slope = s0 if slope is None else max(slope, s0)
        return base, slope, n

    def rss_of(self, spv_bytes):
        base, slope, n = self.envelope()
        if n >= MIN_ROWS and base is not None:
            return int(base + max(slope, 1.0) * spv_bytes)
        return int(PRIOR_RSS_BASE + PRIOR_RSS_PER_BYTE * spv_bytes)

    def timeout_for(self, stage, spv_bytes, factor=TIMEOUT_FACTOR, lo=TIMEOUT_MIN_S, hi=TIMEOUT_MAX_S):
        r = self.metal_s_per_byte(stage)
        if r is None:
            return None
        return int(min(hi, max(lo, factor * r * spv_bytes)))

    def load(self, path):
        try:
            with open(path) as f:
                d = json.load(f)
        except (OSError, ValueError):
            return False
        if d.get("version") != MODEL_VERSION:
            return False
        for st, v in (d.get("stages") or {}).items():
            self.saved[st] = (float(v["seconds"]), int(v["bytes"]), int(v["rows"]), float(v.get("metal_seconds", v["seconds"])))
        r = d.get("rss")
        if r and r.get("rows"):
            self.saved_rss = (float(r["base"]), float(r["per_byte"]), int(r["rows"]))
        return True

    def save(self, path, cap_rows=MODEL_CAP_ROWS):
        stages = {}
        for st in set(self.saved) | set(self.n):
            t, b, n, m = self.sums(st)
            if n > cap_rows:
                k = cap_rows / n
                t, b, n, m = t * k, int(b * k), cap_rows, m * k
            if n:
                stages[st] = {"seconds": round(t, 3), "bytes": b, "rows": n, "metal_seconds": round(m, 3),
                              "s_per_mb": round(t / b * 2**20, 4) if b else None}
        base, slope, n = self.envelope()
        d = {"version": MODEL_VERSION, "stages": stages,
             "rss": {"base": base, "per_byte": slope, "rows": min(n, cap_rows)} if base is not None else None}
        part = "%s.%d.part" % (path, os.getpid())
        with open(part, "w") as f:
            json.dump(d, f, indent=1, sort_keys=True)
        os.replace(part, path)
        return d


def order_items(items, size_of, mode, model=None):
    if mode in ("", "default", None):
        return list(items)
    if mode == "size":
        return sorted(items, key=lambda it: (-size_of(it), it[0]))
    if mode == "lpt":
        model = model or Model()
        return sorted(items, key=lambda it: (-model.seconds(it[1], size_of(it)), it[0]))
    raise ValueError("order %r: default, size or lpt" % mode)


class MemGuard:
    def __init__(self, reserve_bytes, model, free=None):
        self.reserve = reserve_bytes
        self.model = model
        self.free = free or FreeMem()
        self.inflight = {}
        self.held = 0

    def admit(self, spv_bytes, busy):
        if not self.reserve:
            return True
        f = self.free()
        if f is None:
            return True
        need = self.model.rss_of(spv_bytes)
        if f - need >= self.reserve or not busy:
            return True
        self.held += 1
        return False

    def started(self, fut, spv_bytes):
        if self.reserve:
            need = self.model.rss_of(spv_bytes)
            self.inflight[fut] = need
            self.free.spend(need)

    def finished(self, fut):
        self.inflight.pop(fut, None)


def set_priority(nice=0, background=False):
    if nice:
        try:
            os.setpriority(os.PRIO_PROCESS, 0, min(20, os.getpriority(os.PRIO_PROCESS, 0) + nice))
        except OSError:
            pass
    if background and hasattr(os, "PRIO_DARWIN_PROCESS"):
        try:
            os.setpriority(os.PRIO_DARWIN_PROCESS, 0, os.PRIO_DARWIN_BG)
        except OSError:
            pass


def fmt_s(s):
    s = int(max(0, s))
    return "%dh%02dm" % (s // 3600, s % 3600 // 60) if s >= 3600 else "%dm%02ds" % (s // 60, s % 60)


def _say(line):
    print(line, flush=True)


class Progress:
    def __init__(self, items, size_of, model, every_s=30.0, out=_say, clock=time.monotonic):
        self.model, self.every, self.out, self.clock = model, every_s, out, clock
        self.left = {it[0]: (it[1], size_of(it)) for it in items}
        self.total = len(items)
        self.t0 = self.last = clock()
        self.fin = []
        self.n = self.new = 0

    def remaining_work(self):
        return sum(self.model.seconds(st, b) for st, b in self.left.values())

    def finish(self, stem, r):
        st, b = self.left.pop(stem, (r.get("stage"), r.get("spv_bytes") or 0))
        self.n += 1
        if not r.get("cached"):
            self.new += 1
            self.fin.append((st, b))
            self.model.add_row(st, r)

    def eta(self):
        el = self.clock() - self.t0
        done = sum(self.model.seconds(st, b) for st, b in self.fin)
        if done <= 0 or el <= 0:
            return None
        return self.remaining_work() / (done / el)

    def tick(self, force=False):
        now = self.clock()
        if not self.every or (not force and now - self.last < self.every):
            return None
        self.last = now
        e = self.eta()
        el = now - self.t0
        line = "progress %d/%d %s new %d (%.0f/h) left %d eta %s" % (
            self.n, self.total, fmt_s(el), self.new, 3600 * self.new / max(el, 1e-9), len(self.left),
            fmt_s(e) if e is not None else "?")
        self.out(line)
        return line


def o0_threshold(rows, timeout_s, min_rows=3):
    rs = sorted((r for r in rows if r.get("spv_bytes") and r.get("cross_s") is not None and not r.get("src_hit")),
                key=lambda r: -r["spv_bytes"])
    n, t = 0, None
    for r in rs:
        if r.get("o0_direct"):
            continue
        if r.get("opt") == "O0" and (r.get("metal_s") or 0) >= 0.95 * (r.get("metal_timeout_s") or timeout_s):
            n, t = n + 1, r["spv_bytes"]
        else:
            break
    return t if n >= min_rows else None
