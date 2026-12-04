import argparse
import contextlib
import hashlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
TOOLS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools")
EMU = ["--wave64-emulate", "--f16-interp-fallback", "--no-asm", "--loop-limit", "397"]
SETS = (("none", []), ("emu", EMU), ("opt", EMU + ["--opt"]),
        ("rounds", EMU + ["--opt", "--uniform-votes", "--wave-rounds"]))
LOCAL = ["--assembler", "python", "--no-validate"]
WHY = re.compile(r"^\s+\d+  (.*)$", re.M)
os.environ["RDNA_ANALYSIS_FIXES"] = "1"
os.environ["RDNA_OPT_FOLDS"] = "1"


def read(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


def result(out, name, text):
    spv = read(os.path.join(out, name + ".spv"))
    index = {}
    raw = read(os.path.join(out, "index.json"))
    if raw:
        index = json.loads(raw.decode("utf-8"))
    if spv is None or name not in index:
        why = "\n".join(WHY.findall(text)) if text is not None else ""
        return "refused", hashlib.sha256(why.encode()).hexdigest() if text is not None else "-"
    h = hashlib.sha256()
    h.update(spv)
    h.update(b"\0" + json.dumps(index[name], sort_keys=True).encode() + b"\0")
    h.update(read(os.path.join(out, name + ".spvasm")) or b"-")
    return "ok", h.hexdigest()


def run_each(R, src, out, flags):
    argv, sys.argv = sys.argv, ["rdna2spirv.py", src, "--out", out] + flags
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            try:
                R.main()
            except SystemExit as e:
                buf.write("exit %s\n" % e.code)
    finally:
        sys.argv = argv
    return buf.getvalue()


def run_proc(tools, src, out, flags):
    r = subprocess.run([sys.executable, "-I", "-B", os.path.join(tools, "rdna2spirv.py"), src, "--out", out] + flags,
                       capture_output=True, text=True)
    return r.stdout + r.stderr


def load(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 4 and not line.startswith("#"):
                rows[(p[0], p[1])] = (p[2], p[3])
    return rows


def compare(want, got):
    bad = []
    for key in sorted(set(want) | set(got)):
        a, b = want.get(key), got.get(key)
        if a is None or b is None:
            bad.append("%s %s: %s" % (key[0], key[1], "not in the saved file" if a is None else "not produced"))
        elif a[0] != b[0] or (a[1] != b[1] and "-" not in (a[1], b[1])):
            bad.append("%s %s: saved %s %s, now %s %s" % (key[0], key[1], a[0], a[1][:16], b[0], b[1][:16]))
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--tools", default=TOOLS)
    ap.add_argument("--work")
    ap.add_argument("--out")
    ap.add_argument("--check")
    ap.add_argument("--mode", choices=("each", "proc", "folder"), default="each")
    ap.add_argument("--order", default="fwd")
    ap.add_argument("--sets", default=",".join(s[0] for s in SETS))
    ap.add_argument("--only", default="")
    ap.add_argument("--spirv-as", action="store_true")
    ap.add_argument("--profile")
    a = ap.parse_args()
    tools = os.path.abspath(a.tools)
    disasm = os.path.join(os.path.abspath(a.set), "disasm")
    work = os.path.abspath(a.work or os.path.join(a.set, "work-%d" % os.getpid()))
    names = sorted(f[:-2] for f in os.listdir(disasm) if f.endswith(".s") and a.only in f)
    sets = [s for s in SETS if s[0] in a.sets.split(",")]
    local = [] if a.spirv_as else LOCAL
    pairs = [(n, s) for s in sets for n in names]
    if a.order == "rev":
        pairs.reverse()
    elif a.order.startswith("seed:"):
        random.Random(int(a.order[5:])).shuffle(pairs)
    shutil.rmtree(work, ignore_errors=True)
    rows, secs, by_set = {}, {}, dict((s[0], 0.0) for s in sets)
    sync = [0.0]
    fsync = os.fsync

    def timed_fsync(fd):
        t = time.perf_counter()
        fsync(fd)
        sync[0] += time.perf_counter() - t
    t_all = time.perf_counter()
    if a.mode == "folder":
        for tag, flags in sets:
            out = os.path.join(work, tag)
            t0 = time.perf_counter()
            run_proc(tools, disasm, out, flags + local)
            by_set[tag] = time.perf_counter() - t0
            for n in names:
                rows[(n, tag)] = result(out, n, None)
                secs[(n, tag)] = by_set[tag] / len(names)
    else:
        R = None
        if a.mode == "each":
            sys.path.insert(0, tools)
            import rdna2spirv as R
            os.fsync = timed_fsync
        prof = None
        if a.profile:
            import cProfile
            prof = cProfile.Profile()
            prof.enable()
        for n, (tag, flags) in pairs:
            out = os.path.join(work, tag, n)
            src = os.path.join(disasm, n + ".s")
            t0, s0 = time.perf_counter(), sync[0]
            text = run_each(R, src, out, flags + local) if R else run_proc(tools, src, out, flags + local)
            secs[(n, tag)] = time.perf_counter() - t0 - (sync[0] - s0)
            by_set[tag] += secs[(n, tag)]
            rows[(n, tag)] = result(out, n, text)
        if prof:
            prof.disable()
            prof.dump_stats(a.profile)
        os.fsync = fsync
    total = time.perf_counter() - t_all
    shutil.rmtree(work, ignore_errors=True)
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            f.write("# mode %s, %d programs, %d pairs, %.2f s\n" % (a.mode, len(names), len(rows), total))
            for key in sorted(rows):
                f.write("%s %s %s %s %.3f\n" % (key[0], key[1], rows[key][0], rows[key][1], secs[key]))
    ok = sum(1 for r in rows.values() if r[0] == "ok")
    print("%s: %d programs, %d pairs, %d ok, %d refused, %.2f s wall, %.2f s in fsync, %.2f s translating (%s), "
          "load %s" % (
        a.mode, len(names), len(rows), ok, len(rows) - ok, total, sync[0], sum(by_set.values()),
        ", ".join("%s %.2f" % (s[0], by_set[s[0]]) for s in sets), " ".join("%.2f" % x for x in os.getloadavg())))
    if a.check:
        want = load(a.check)
        if a.only or len(sets) != len(SETS):
            want = dict((k, v) for k, v in want.items() if k in rows)
        bad = compare(want, rows)
        for line in bad[:40]:
            print("DIFF " + line)
        print("check %s: %s" % (a.check, "%d differences" % len(bad) if bad else "identical"))
        return 1 if bad else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
