import os
import statistics
import subprocess
import sys
import tempfile
import time

import corpus
import mtl
import synth
import synth_dup

import mspeed_passes as MP

GROUPS = int(os.environ.get("BENCH_GROUPS", "64"))
REPS = int(os.environ.get("BENCH_REPS", "10"))
ROUNDS = int(os.environ.get("BENCH_ROUNDS", "40"))


def programs():
    return [("sched", synth.program(101, cases=60)), ("hash", synth.program(102, cases=60, kinds=corpus.HASH)),
            ("rfl", synth.program(103, cases=60, kinds=corpus.RFL)), ("addr", synth.program(105, cases=60, kinds=corpus.ADDR)),
            ("dup", synth_dup.program(104, 120))]


def compile_time(src, n=3):
    out = []
    with tempfile.TemporaryDirectory(dir=mtl.BUILD) as d:
        with open(os.path.join(d, "a.metal"), "w") as f:
            f.write(src)
        for _ in range(n):
            t0 = time.perf_counter()
            subprocess.run(["xcrun", "metal", "-std=" + mtl.STD] + mtl.FLAGS + [os.path.join(d, "a.metal"), "-o", os.path.join(d, "a.air")],
                           check=True, capture_output=True, timeout=600)
            out.append(time.perf_counter() - t0)
    return statistics.median(out)


def main():
    names = sys.argv[1:] or None
    vs = corpus.variants()
    rows = {}
    for pname, msl in programs():
        texts = [("source", msl)]
        for vn, fn in vs.items():
            if names and vn not in names:
                continue
            t, err = corpus.guarded(fn, msl)
            if err or t == msl:
                continue
            texts.append((vn, t))
        libs = []
        for vn, t in texts:
            lib, err, dt, size = mtl.compile_msl(t)
            if lib is None:
                raise RuntimeError("%s %s: %s" % (pname, vn, err[:500]))
            libs.append(lib)
            rows.setdefault(vn, {})[pname] = {"bytes": size, "compile": compile_time(mtl.kernel(t))}
        diffs, times = mtl.gpu(libs, [1], groups=GROUPS, regs=4096, timed=ROUNDS, reps=REPS, secs=120)
        for (seed, v), (a, r) in diffs.items():
            want = corpus.expect(pname, texts[v][0])
            if not {"all": a == 0, "regs": r == 0, "differs": a > 0}[want]:
                print("MISMATCH", pname, texts[v][0], a, r, file=sys.stderr)
        for i, (vn, t) in enumerate(texts):
            rows[vn][pname]["time"] = times[i]
        print("done", pname, len(texts), file=sys.stderr, flush=True)
    progs = [p for p, m in programs()]
    print("| variant | " + " | ".join("%s us (p10-p90) | %s KB | %s compile s" % (p, p, p) for p in progs) + " |")
    print("|---|" + "---:|" * (3 * len(progs)))
    for vn in rows:
        cells = []
        for p in progs:
            r = rows[vn].get(p)
            if not r:
                cells += ["", "", ""]
                continue
            m, lo, hi = r["time"]
            cells += ["%.1f (%.1f-%.1f)" % (m, lo, hi), "%.1f" % (r["bytes"] / 1024), "%.2f" % r["compile"]]
        print("| %s | %s |" % (vn, " | ".join(cells)))


if __name__ == "__main__":
    try:
        main()
    finally:
        mtl.clear()
