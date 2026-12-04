import argparse
import collections
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e2e"))
sys.path.insert(0, HERE)

import run as R  # noqa: E402
import chain as C  # noqa: E402
import shapes  # noqa: E402


def spec(profile, seed, groups=2, dump="full"):
    if profile in shapes.PROFILES:
        return shapes.spec(profile, seed, groups, dump)
    return R.spec(profile, seed, groups, dump)


def check(a, sets):
    lo, hi = (int(x) for x in a.seeds.split(":"))
    total = collections.Counter()
    os.makedirs(C.BUILD, exist_ok=True)
    with open(os.path.join(C.BUILD, "check.jsonl"), "a") as log:
        for profile in a.profile.split(","):
            for at in range(lo, hi, a.batch):
                t0 = time.time()
                res = R.batch([spec(profile, seed) for seed in range(at, min(hi, at + a.batch))], sets, a.loop, log=log)
                R.tally(res, sets, total)
                print("%s %d..%d %.0f s, %.2f GiB free" % (profile, at, min(hi, at + a.batch), time.time() - t0,
                                                         C.free_gib()), flush=True)
    R.report(total, sets)
    return int(any(k[1] in ("mismatch", "gpu", "unsafe") for k in total))


def timing(a, sets):
    lo, hi = (int(x) for x in a.seeds.split(":"))
    R.STEPS = min(R.STEPS, a.loop - 16)
    ratios = collections.defaultdict(list)
    for profile in a.profile.split(","):
        for at in range(lo, hi, a.batch):
            specs = [spec(profile, seed, a.groups, "light") for seed in range(at, min(hi, at + a.batch))]
            res = R.batch(specs, sets, a.loop, timing=(a.runs, a.dispatches), budget=a.budget)
            for s in specs:
                r = res[s["name"]]
                base = r["sets"].get("default", {}).get("ms")
                if not base:
                    print("  %s not timed: %s" % (s["name"], r["skip"] or r.get("time") or
                                                 {t: e.get("verdict") or e["status"] for t, e in r["sets"].items()}))
                    continue
                row = {t: statistics.median(e["ms"]) for t, e in r["sets"].items() if "ms" in e}
                print("  %s threads %d %s" % (s["name"], s["threads"], " ".join("%s=%.3f" % kv for kv in row.items())))
                for t, ms in row.items():
                    if t != "default":
                        ratios[profile, t].append(ms / row["default"])
    for (profile, t), xs in ratios.items():
        print("%-8s %-8s %3d timed, time / default: geomean %.3f best %.3f worst %.3f" % (
            profile, t, len(xs), statistics.geometric_mean(xs), min(xs), max(xs)))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "timing"))
    ap.add_argument("--profile", default=",".join(shapes.PROFILES))
    ap.add_argument("--seeds", default="0:8")
    ap.add_argument("--sets", default="default,lanes")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--loop", type=int, default=C.LOOP)
    ap.add_argument("--groups", type=int, default=64)
    ap.add_argument("--runs", type=int, default=15)
    ap.add_argument("--dispatches", type=int, default=8)
    ap.add_argument("--budget", type=float, default=R.BUDGET)
    a = ap.parse_args()
    return {"check": check, "timing": timing}[a.cmd](a, a.sets.split(","))


if __name__ == "__main__":
    sys.exit(main())
