import fcntl
import os
import shutil
import subprocess
import sys
import tempfile
import time

import sim
import mtl

HERE = os.path.dirname(os.path.abspath(__file__))
RUN_PREFIX = "msl-passes-run-"
MTL_CAP = int(os.environ.get("MSL_PASSES_MTL_CAP_MB", "2048")) << 20


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def prune_runs(base):
    for d in os.listdir(base):
        if not d.startswith(RUN_PREFIX):
            continue
        p = os.path.join(base, d)
        try:
            with open(os.path.join(p, "pid")) as f:
                pid = int(f.read())
        except (OSError, ValueError):
            pid = None
        if pid is None or not alive(pid):
            shutil.rmtree(p, ignore_errors=True)


def tree_bytes(d):
    n = 0
    for root, _, files in os.walk(d):
        for f in files:
            try:
                n += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return n


class SharedCache:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.fd = os.open(path + ".lock", os.O_CREAT | os.O_RDWR, 0o644)
        fcntl.flock(self.fd, fcntl.LOCK_SH)

    def alone(self):
        try:
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        return True

    def tidy(self, idle_s=600):
        if self.alone():
            shutil.rmtree(self.path, ignore_errors=True)
            fcntl.flock(self.fd, fcntl.LOCK_SH)
            return "cleared"
        if tree_bytes(self.path) <= MTL_CAP:
            return "shared"
        now = time.time()
        for f in os.listdir(self.path) if os.path.isdir(self.path) else []:
            p = os.path.join(self.path, f)
            try:
                if now - os.path.getmtime(p) > idle_s:
                    os.remove(p)
            except OSError:
                pass
        return "pruned"

    def close(self):
        self.tidy()
        fcntl.flock(self.fd, fcntl.LOCK_UN)
        os.close(self.fd)


def main():
    names = sys.argv[1:] or sorted(f[5:-3] for f in os.listdir(HERE) if f.startswith("test_") and f.endswith(".py"))
    base = tempfile.gettempdir()
    prune_runs(base)
    run_tmp = tempfile.mkdtemp(prefix=RUN_PREFIX, dir=base)
    with open(os.path.join(run_tmp, "pid"), "w") as f:
        f.write(str(os.getpid()))
    sim_cache = os.path.join(run_tmp, os.path.basename(sim.CACHE))
    env = dict(os.environ, TMPDIR=run_tmp)
    shared = SharedCache(mtl.CACHE)
    bad = 0
    try:
        for n in names:
            r = subprocess.run([sys.executable, os.path.join(HERE, "test_%s.py" % n)], capture_output=True, text=True,
                               timeout=1800, env=env)
            tail = [l for l in r.stderr.splitlines() if l.startswith(("FAIL", "ERROR", "OK", "Ran", "AssertionError")) or "Error:" in l]
            print("%-22s %s" % (n, " | ".join(t[:150] for t in tail[-6:])), flush=True)
            bad += r.returncode != 0
            shutil.rmtree(sim_cache, ignore_errors=True)
            shared.tidy()
    finally:
        shared.close()
        shutil.rmtree(run_tmp, ignore_errors=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
