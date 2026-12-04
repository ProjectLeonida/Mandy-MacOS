#!/usr/bin/env python3
import argparse, collections, hashlib, json, os, re, sys, time

MAGIC = b"MTLB"
DIR_RE = re.compile(r"^[0-9a-f]{2}$")
PART_RE = re.compile(r"\.(\d+)(?:\.\d+)?\.part$")
STATE = ".verified.json"
STATE_VERSION = 1
LOCK_STALE_S = 1800.0


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def entry_key(name):
    if name.endswith(".part"):
        return None
    for ext in (".metallib", ".json", ".metal.gz", ".lock"):
        if name.endswith(ext):
            return name[:-len(ext)], ext
    return None


def signature(entries):
    h = hashlib.sha256()
    for name, st in sorted(entries.items()):
        h.update(b"%s\0%d\0%d\n" % (name.encode(), st.st_size, st.st_mtime_ns))
    return h.hexdigest()[:24]


def listing(d):
    out = {}
    with os.scandir(d) as it:
        for e in it:
            try:
                if e.is_file(follow_symlinks=False):
                    out[e.name] = e.stat(follow_symlinks=False)
            except OSError:
                pass
    return out


def lib_ok(path, size=None):
    try:
        with open(path, "rb") as f:
            head = f.read(4)
        n = os.path.getsize(path)
    except OSError:
        return False
    return head == MAGIC and n > 0 and (size is None or n == size)


class Checker:
    def __init__(self, fix=True, grace_s=120.0, now=None, log=None):
        self.fix, self.grace = fix, grace_s
        self.now = now or time.time()
        self.log = log or (lambda m: None)
        self.removed = collections.Counter()
        self.seen = collections.Counter()
        self.bad_keys = set()
        self.young = 0

    def drop(self, path, why, key=None):
        self.removed[why] += 1
        if key:
            self.bad_keys.add(key)
        if self.fix:
            try:
                os.remove(path)
            except OSError:
                pass

    def fresh(self, st):
        return self.now - st.st_mtime < self.grace

    def check_dir(self, d, src=False):
        files = listing(d)
        groups = collections.defaultdict(dict)
        for name, st in files.items():
            if name.endswith(".part"):
                m = PART_RE.search(name)
                pid = int(m.group(1)) if m else None
                if (pid is not None and pid != os.getpid() and not alive(pid)) or not self.fresh(st):
                    self.drop(os.path.join(d, name), "part")
                else:
                    self.young += 1
                continue
            ek = entry_key(name)
            if ek is None:
                continue
            groups[ek[0]][ek[1]] = st
        for key, g in groups.items():
            self.check_entry(d, key, g, src)
        return files

    def check_entry(self, d, key, g, src):
        p = lambda ext: os.path.join(d, key + ext)
        if ".lock" in g:
            self.check_lock(p(".lock"), g[".lock"])
        young = any(self.fresh(st) for ext, st in g.items() if ext != ".lock")
        if young:
            self.young += 1
            return
        for ext, st in list(g.items()):
            if ext != ".lock" and st.st_size == 0:
                self.drop(p(ext), "empty", key)
                del g[ext]
        if ".json" not in g:
            if ".metallib" in g:
                self.seen["orphan_metallib"] += 1
                if not lib_ok(p(".metallib")):
                    self.drop(p(".metallib"), "bad_metallib", key)
            return
        self.seen["entries"] += 1
        try:
            with open(p(".json")) as f:
                m = json.load(f)
            status = m.get("status")
        except (OSError, ValueError, AttributeError):
            self.drop(p(".json"), "bad_json", key)
            if ".metallib" in g:
                self.drop(p(".metallib"), "bad_json", key)
            return
        if status != "ok":
            return
        if ".metallib" not in g:
            self.drop(p(".json"), "missing_metallib", key)
            return
        want = None if src else m.get("metallib_bytes")
        if not lib_ok(p(".metallib"), want):
            self.drop(p(".json"), "bad_metallib", key)
            self.drop(p(".metallib"), "bad_metallib", key)

    def check_lock(self, path, st):
        try:
            with open(path) as f:
                pid, ts = f.read().split()[:2]
            pid, ts = int(pid), float(ts)
        except (OSError, ValueError):
            pid, ts = None, st.st_mtime
        if (pid is not None and not alive(pid)) or self.now - ts > LOCK_STALE_S or (pid is None and not self.fresh(st)):
            self.drop(path, "stale_lock")


def dirs_of(cas):
    out = []
    for root in (cas, os.path.join(cas, "src")):
        if not os.path.isdir(root):
            continue
        for n in sorted(os.listdir(root)):
            if DIR_RE.match(n) and os.path.isdir(os.path.join(root, n)):
                out.append((os.path.relpath(os.path.join(root, n), cas), root != cas))
    return out


def load_state(path):
    try:
        with open(path) as f:
            s = json.load(f)
        if s.get("version") == STATE_VERSION:
            return s.get("dirs", {})
    except (OSError, ValueError, AttributeError):
        pass
    return {}


def save_state(path, dirs):
    part = "%s.%d.part" % (path, os.getpid())
    with open(part, "w") as f:
        json.dump({"version": STATE_VERSION, "dirs": dirs}, f, sort_keys=True)
    os.replace(part, path)


def verify(cas, fix=True, full=False, grace_s=120.0, log=None):
    t0 = time.monotonic()
    state_p = os.path.join(cas, STATE)
    old = {} if full else load_state(state_p)
    new = {}
    c = Checker(fix, grace_s, log=log)
    checked = skipped = 0
    for rel, src in dirs_of(cas):
        d = os.path.join(cas, rel)
        try:
            sig = signature(listing(d))
        except OSError:
            continue
        if old.get(rel) == sig:
            new[rel] = sig
            skipped += 1
            continue
        young0 = c.young
        c.check_dir(d, src)
        checked += 1
        if c.young == young0:
            new[rel] = signature(listing(d))
    if fix and os.path.isdir(cas):
        save_state(state_p, new)
    return {"dirs_checked": checked, "dirs_skipped": skipped, "entries": c.seen["entries"],
            "orphan_metallibs": c.seen["orphan_metallib"], "removed": dict(c.removed), "in_progress": c.young,
            "bad_keys": sorted(c.bad_keys), "seconds": round(time.monotonic() - t0, 3)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cas")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--grace-s", type=float, default=120.0)
    a = ap.parse_args(argv)
    r = verify(a.cas, fix=not a.dry_run, full=a.full, grace_s=a.grace_s)
    r["bad_keys"] = len(r["bad_keys"])
    print(json.dumps(r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
