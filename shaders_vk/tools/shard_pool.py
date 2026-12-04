#!/usr/bin/env python3
import argparse
import collections
import json
import os
import re
import subprocess
import sys
import time

PART = "index.part%d.json"
MARKER = "shard%d.json"
OWNED = re.compile(r"(?:index\.part|shard)(\d+)\.json")


def sysctl(key):
    try:
        r = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5)
        return int(r.stdout.strip())
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return 0


def cores():
    fast, slow = sysctl("hw.perflevel0.physicalcpu"), sysctl("hw.perflevel1.physicalcpu")
    if fast:
        return fast, slow
    return os.cpu_count() or 1, 0


def memory_gb():
    n = sysctl("hw.memsize")
    if n:
        return n / 2**30
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError):
        return 8.0


def default_jobs(reserve=1, gb_per_job=1.5):
    fast, slow = cores()
    by_cpu = max(1, fast + slow - reserve)
    by_mem = max(1, int(memory_gb() / gb_per_job))
    return min(by_cpu, by_mem)


def default_over():
    fast, slow = cores()
    return 8 if slow else 4


def shard_count(files, jobs, over, least=32):
    if over <= 1 or files <= 0:
        return max(1, jobs)
    return max(jobs, min(jobs * over, max(1, files // least)))


def marker(out, i):
    try:
        with open(os.path.join(out, MARKER % i)) as f:
            m = json.load(f)
        return m.get("index"), m.get("count")
    except (OSError, ValueError, AttributeError):
        return None, None


def finished(out, i, count):
    return os.path.isfile(os.path.join(out, PART % i)) and marker(out, i) == (i, count)


def drop_stale(out, count):
    names = [f for f in os.listdir(out) if OWNED.fullmatch(f)]
    stale = False
    for f in names:
        i = int(OWNED.fullmatch(f).group(1))
        if i >= count or (f.startswith("shard") and marker(out, i) != (i, count)):
            stale = True
    if not stale:
        return 0
    for f in names:
        os.remove(os.path.join(out, f))
    return len(names)


def eta(done, kept, count, t0):
    made = done - kept
    if made <= 0:
        return ""
    left = (count - done) * (time.time() - t0) / made
    return ", about %d min left" % (left // 60 + 1) if left >= 60 else ", about %d s left" % (left + 1)


def stop(running):
    for p, lf, _ in running.values():
        try:
            p.terminate()
        except OSError:
            pass
    for p, lf, _ in running.values():
        try:
            p.wait(timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            try:
                p.kill()
            except OSError:
                pass
        lf.close()


def run(command, out, count, jobs, log=None, retries=1, poll=0.2, wait=None, on_done=None):
    log = log or (lambda m: None)
    os.makedirs(out, exist_ok=True)
    dropped = drop_stale(out, count)
    if dropped:
        log("  dropped %d files of another shard set" % dropped)
    queue = collections.deque(i for i in range(count) if not finished(out, i, count))
    kept = count - len(queue)
    if kept:
        log("  keeping %d of %d shards finished by the run before" % (kept, count))
    running, tries, bad, spent = {}, collections.Counter(), [], []
    done, t0, peak = kept, time.time(), 0
    try:
        while queue or running:
            slots = jobs() if callable(jobs) else jobs
            while queue and len(running) < slots:
                i = queue.popleft()
                lf = open(os.path.join(out, "translate.shard%d.log" % i), "a")
                running[i] = (subprocess.Popen(command(i, count), stdout=lf, stderr=subprocess.STDOUT), lf, time.time())
            peak = max(peak, len(running))
            if wait is not None:
                wait(len(running), len(queue), poll)
            else:
                time.sleep(poll)
            for i, (p, lf, started) in list(running.items()):
                rc = p.poll()
                if rc is None:
                    continue
                lf.close()
                del running[i]
                if rc == 0 and finished(out, i, count):
                    done += 1
                    spent.append(time.time() - started)
                    log("  shard %d/%d done in %.0f s (%d of %d%s)" % (i, count, spent[-1], done, count, eta(done, kept, count, t0)))
                    if on_done is not None:
                        on_done(i)
                elif tries[i] < retries:
                    tries[i] += 1
                    log("  shard %d/%d exited with %s, running it again" % (i, count, rc))
                    queue.append(i)
                else:
                    bad.append((i, rc))
                    log("  shard %d/%d exited with %s" % (i, count, rc))
    except BaseException:
        stop(running)
        raise
    return {"count": count, "kept": kept, "bad": bad, "retried": sum(tries.values()), "peak": peak,
            "seconds": time.time() - t0, "shard_seconds": spent}


def translate(translator, src, out, jobs, flags, log=None, over=None, retries=1, python=None, least=32, slots=None,
              wait=None, on_done=None):
    python = python or sys.executable
    jobs = jobs or default_jobs()
    over = default_over() if over is None else over
    with os.scandir(src) as entries:
        files = sum(1 for e in entries if e.name.endswith(".s") and e.is_file())
    count = shard_count(files, jobs, over, least)

    def command(i, n):
        return [python, "-I", translator, src, "--out", out, "--shard", "%d/%d" % (i, n), "--no-asm", *flags]

    r = run(command, out, count, slots or min(jobs, count), log, retries, wait=wait, on_done=on_done)
    r["files"] = files
    if r["bad"]:
        return r
    m = subprocess.run([python, "-I", translator, src, "--out", out, "--merge"], capture_output=True, text=True)
    r["merge_rc"] = m.returncode
    r["merge_out"] = (m.stdout.strip().splitlines() or [""])[-1]
    r["merge_err"] = m.stderr
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("translator")
    ap.add_argument("src")
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--over", type=int)
    ap.add_argument("--retries", type=int, default=1)
    ap.add_argument("--least", type=int, default=32)
    argv = list(sys.argv[1:] if argv is None else argv)
    flags = []
    if "--" in argv:
        at = argv.index("--")
        argv, flags = argv[:at], argv[at + 1:]
    a = ap.parse_args(argv)

    def log(msg):
        print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)

    r = translate(a.translator, a.src, a.out, a.jobs, flags, log, a.over, a.retries, least=max(1, a.least))
    log("%d files in %d shards, %d kept, %d retried, at most %d at once, %.0f s" %
        (r["files"], r["count"], r["kept"], r["retried"], r["peak"], r["seconds"]))
    if r["bad"]:
        log("failed shards: %s" % ", ".join("%d (%s)" % b for b in r["bad"]))
        return 1
    if r["merge_rc"] != 0:
        log("merge failed: %s" % r["merge_err"].strip()[-800:])
        return 1
    log("merge: %s" % r["merge_out"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
