import errno, hashlib, json, os, shutil, threading, time

FINAL = ("ok", "metal_fail", "metallib_fail")
LOCK_STALE_S = 1800.0


def enabled(opts):
    v = (opts or {}).get("src_dedupe")
    if v is None:
        v = os.environ.get("SHADERC_SRC_DEDUPE") == "1"
    return bool(v)


def root_of(cas):
    return os.path.join(cas, "src")


def key(sources, flags, versions):
    h = hashlib.sha256()
    h.update(json.dumps({"flags": list(flags), "tools": versions}, sort_keys=True).encode())
    for s in sources:
        h.update(b"\0%d\0" % len(s))
        h.update(hashlib.sha256(s).digest())
    return h.hexdigest()


def paths(root, k):
    d = os.path.join(root, k[:2])
    return d, os.path.join(d, k + ".metallib"), os.path.join(d, k + ".json"), os.path.join(d, k + ".lock")


def _part(path):
    return "%s.%d.%d.part" % (path, os.getpid(), threading.get_ident())


def lookup(root, k):
    d, lib, meta, _ = paths(root, k)
    try:
        with open(meta) as f:
            m = json.load(f)
    except (OSError, ValueError):
        return None
    if m.get("status") == "ok" and not os.path.exists(lib):
        return None
    m["metallib"] = lib if m.get("status") == "ok" else None
    return m


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _lock_owner(lock):
    try:
        with open(lock) as f:
            pid, ts = f.read().split()[:2]
        return int(pid), float(ts)
    except (OSError, ValueError):
        return None, None


def _try_lock(lock):
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as f:
        f.write("%d %.3f\n" % (os.getpid(), time.time()))
    return True


def _break_stale(lock):
    pid, ts = _lock_owner(lock)
    if pid is None:
        try:
            age = time.time() - os.path.getmtime(lock)
        except OSError:
            return
        if age < 5:
            return
    elif _alive(pid) and time.time() - ts < LOCK_STALE_S:
        return
    tomb = _part(lock + ".stale")
    try:
        os.rename(lock, tomb)
    except OSError:
        return
    pid2, _ = _lock_owner(tomb)
    if pid2 is not None and pid2 != pid:
        try:
            os.rename(tomb, lock)
        except OSError:
            pass
        return
    try:
        os.remove(tomb)
    except OSError:
        pass


def hold(lock, ready, wait_s=900.0, poll_s=0.05):
    t0 = time.monotonic()
    delay = poll_s
    while True:
        if ready():
            return "ready"
        if _try_lock(lock):
            if ready():
                unlock(lock)
                return "ready"
            return "owner"
        _break_stale(lock)
        if time.monotonic() - t0 > wait_s:
            return "timeout"
        time.sleep(delay)
        delay = min(delay * 1.5, 1.0)


def unlock(lock):
    pid, _ = _lock_owner(lock)
    if pid in (None, os.getpid()):
        try:
            os.remove(lock)
        except OSError:
            pass


def acquire(root, k, wait_s=900.0, poll_s=0.05):
    d, lib, meta, lock = paths(root, k)
    os.makedirs(d, exist_ok=True)
    found = []

    def ready():
        m = lookup(root, k)
        if m is not None:
            found.append(m)
        return m is not None

    state = hold(lock, ready, wait_s, poll_s)
    if state == "ready":
        return "hit", found[-1]
    return state, None


def release(root, k):
    unlock(paths(root, k)[3])


def place(src, dst):
    part = _part(dst)
    try:
        os.link(src, part)
    except OSError as e:
        if e.errno not in (errno.EXDEV, errno.EPERM, errno.EMLINK, errno.ENOTSUP, errno.EEXIST):
            raise
        shutil.copyfile(src, part)
    os.replace(part, dst)


def publish(root, k, info, lib=None):
    d, dst, meta, _ = paths(root, k)
    os.makedirs(d, exist_ok=True)
    if lib is not None:
        place(lib, dst)
    part = _part(meta)
    with open(part, "w") as f:
        json.dump(info, f)
    os.replace(part, meta)


def stats(root):
    n = ok = fail = 0
    by = 0
    for sub in os.listdir(root) if os.path.isdir(root) else []:
        p = os.path.join(root, sub)
        if not os.path.isdir(p):
            continue
        for f in os.listdir(p):
            if f.endswith(".json"):
                n += 1
            elif f.endswith(".metallib"):
                ok += 1
                by += os.path.getsize(os.path.join(p, f))
    fail = n - ok
    return {"sources": n, "metallibs": ok, "failures": fail, "bytes": by}
