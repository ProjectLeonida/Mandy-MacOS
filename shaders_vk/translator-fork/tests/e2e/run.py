import argparse
import collections
import glob
import json
import os
import random
import shutil
import statistics
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)

import prog as P  # noqa: E402
import chain as C  # noqa: E402
import ref  # noqa: E402
import sim  # noqa: E402

WORK = os.path.join(C.BUILD, "work")
FAIL = os.path.join(C.BUILD, "fail")
KEPT = os.path.join(HERE, "regress")
BUDGET = 2e8
STEPS = 400
TRIPS = 8

SETS = collections.OrderedDict([
    ("default", []),
    ("fold", ["--fold-waterfalls"]),
    ("batch", ["--readlane-batch"]),
    ("votes", ["--uniform-votes"]),
    ("tail", ["--barrier-tail"]),
    ("rounds", ["--wave-rounds"]),
    ("empty", ["--wave-rounds", "--cmp-empty"]),
    ("half", ["--half-shuffle"]),
    ("spill", ["--spill-lanes"]),
    ("lanes", ["--lanes-in-thread-cs"]),
    ("title", ["--fold-waterfalls", "--barrier-tail", "--wave-rounds", "--half-shuffle"]),
    ("all", ["--fold-waterfalls", "--readlane-batch", "--uniform-votes", "--barrier-tail", "--wave-rounds",
             "--cmp-empty", "--half-shuffle", "--spill-lanes"]),
    ("descmemo", ["--desc-memo"]),
    ("laneonce", ["--lane-once"]),
    ("storemerge", ["--store-merge"]),
    ("regfwd", ["--reg-forward"]),
    ("deadwrites", ["--dead-writes"]),
    ("selfold", ["--select-fold"]),
    ("constfold", ["--const-fold"]),
    ("exprmemo", ["--expr-memo"]),
    ("regonce", ["--reg-once"]),
    ("lean", ["--desc-memo", "--lane-once", "--store-merge", "--reg-forward", "--dead-writes", "--select-fold",
              "--const-fold", "--expr-memo", "--reg-once"]),
    ("leantitle", ["--fold-waterfalls", "--barrier-tail", "--wave-rounds", "--half-shuffle", "--desc-memo",
                   "--lane-once", "--store-merge", "--reg-forward", "--dead-writes", "--select-fold", "--const-fold",
                   "--expr-memo", "--reg-once"]),
])

BASE = dict(valu=8, cmp=4, salu=4, maskop=4, rfl=3, mem=4, count=1)
PROFILES = {
    "flat": dict(w=dict(BASE, cmpx=1, half=1, wide=1, uni=2, gates=2, execop=1)),
    "loop": dict(w=dict(BASE, loop=3, cmpx=1, wide=1, uni=1, gates=1, execop=1)),
    "lane": dict(w=dict(BASE, rlane=10, loop=1, uni=2, half=1), spill=True, n=(6, 12)),
    "lds": dict(w=dict(BASE, lds=12, bar=4, loop=1), n=(6, 12)),
    "dpp": dict(w=dict(BASE, dpp=10, half=1, uni=1), ref=False, n=(6, 12)),
    "exec": dict(w=dict(BASE, execop=4, cmp=6, if_exec=8, if_else=3, maskop=2, loop=1)),
    "uni": dict(w=dict(BASE, uni=10, gates=6, short_if=4, cmpx=1)),
    "burst": dict(w=dict(BASE, burst=8, rlane=4, uni=2), spill=True, n=(6, 12)),
    "water": dict(w=dict(BASE, water=6), n=(4, 8)),
    "brk": dict(w=dict(BASE, brk=8, if_exec=3)),
}


def spec(profile, seed, groups=2, dump="full"):
    p = PROFILES[profile]
    rng = random.Random("%s/%d" % (profile, seed))
    lay = P.Layout(groups, rng.choice((64, 64, 128, 192)))
    text, g = P.build(rng, lay, p["w"], n=rng.randint(*p.get("n", (3, 8))), dump=dump, spill=p.get("spill", False))
    return dict(name="cs_%s_%d" % (profile, seed), text=text, groups=lay.groups, threads=lay.threads, seed=seed,
                push=lay.push(rng), lds=P.lds_bytes(g, lay), ref=p.get("ref", True))


def expect(s):
    lay = P.Layout(s["groups"], s["threads"])
    try:
        P.words(s["text"])
    except Exception as e:
        return None, "asm " + str(e)[:80]
    try:
        out, steps, trips = ref.run(s["text"], lay, lay.init(s["seed"]), s["push"], STEPS)
    except sim.Stop as e:
        why = str(e)
        if why.startswith(("op ", "dpp")) and not s.get("ref", True) and "execnz" not in s["text"]:
            return None, ""
        return None, "sim " + why
    if trips > TRIPS:
        return None, "trips %d" % trips
    return out, ""


def shape(text):
    stack, pend, par, most, n = [], False, 0, 0, 0
    for m in C.TOK.finditer(text):
        t = m.group(0)
        if t == "(":
            par += 1
        elif t == ")":
            par -= 1
        elif t == "{":
            stack.append(pend)
            n += pend
            pend = False
            most = max(most, sum(stack))
        elif t == "}":
            if stack:
                stack.pop()
        elif t == ";":
            if not par:
                pend = False
        else:
            pend = True
    return n, most


def safe(text, s, loop, budget=BUDGET):
    n, depth = shape(text)
    guards = len(C.word(str(loop) + "u").findall(text))
    if guards < n:
        return "loop without guard (%d loops, %d guards)" % (n, guards)
    cost = float(loop) ** depth * s["groups"] * s["threads"]
    if cost > budget:
        return "bound %.1e (depth %d)" % (cost, depth)
    return ""


def batch(specs, sets, loop=C.LOOP, show=0, keep=False, log=None, expect=None, gpu=True, timing=None, budget=BUDGET):
    C.ready()
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(os.path.join(WORK, "out"))
    res = {}
    live = []
    for s in specs:
        want, why = (expect or globals()["expect"])(s)
        r = res[s["name"]] = dict(name=s["name"], want=want, skip=why, sets={})
        if why:
            continue
        C.listing(WORK, s["name"], s["text"], s["threads"], s["lds"])
        live.append(s)
    if not live:
        return res
    dirs = {}
    for tag in sets:
        dirs[tag], index, text = C.translate(WORK, tag, SETS[tag], loop)
        for s in live:
            if not os.path.exists(os.path.join(dirs[tag], s["name"] + ".spv")):
                res[s["name"]]["sets"][tag] = dict(status="untranslated", why=C.reason(index, text, s["name"]))
    jobs, recs = [], {}
    for s in live:
        lay = P.Layout(s["groups"], s["threads"])
        heap, _ = C.heap_file(lay, s["seed"], WORK)
        r = res[s["name"]]
        seen = {}
        for tag in sets:
            if tag in r["sets"]:
                continue
            spv = os.path.join(dirs[tag], s["name"] + ".spv")
            h = C.digest(spv)
            if h in seen:
                r["sets"][tag] = dict(status="same", of=seen[h])
                continue
            seen[h] = tag
            rec = C.metal(spv, keep=True)
            e = r["sets"][tag] = dict(status=rec.get("status"), spv=os.path.getsize(spv))
            if rec.get("status") != "ok":
                e["why"] = str(rec.get("error", rec))[:300]
                continue
            recs[s["name"], tag] = rec
            text = C.msl(rec)
            e.update(lib=rec["metallib_bytes"], msl=len(text), metal_s=rec["metal_s"], barriers=text.count("threadgroup_barrier"))
            if show > 0:
                show -= 1
                print("// %s %s loops %d depth %d %s" % ((s["name"], tag) + shape(text) + (safe(text, s, loop) or "safe",)))
                print(text)
            bad = safe(text, s, loop, budget)
            if bad:
                e.update(status="unsafe", why=bad)
                continue
            if not gpu:
                continue
            e["out"] = os.path.join(WORK, "out", "%s-%s.bin" % (s["name"], tag))
            jobs.append(C.job(s["name"] + "/" + tag, rec["lib"], lay, heap, s["push"], e["out"], rec["plan"].get("push", 0)))
    if jobs:
        for j, g in zip(jobs, C.gpu(jobs, 20 + 2 * len(jobs))):
            name, tag = j["id"].split("/")
            e = res[name]["sets"][tag]
            e["gpu"] = g.get("result")
            if g.get("result") != "OK":
                e.update(status="gpu", why=str(g)[:300])
                continue
            e.update(gpu_ms=g["gpu_ms"], pso_s=g.get("pso_s"), tg_mem=g.get("tg_mem"))
            e["got"] = C.read_out(e.pop("out"))
    for s in live:
        r = res[s["name"]]
        d = r["sets"].get("default", {})
        base = d.get("got")
        if base is not None and r["want"] is not None:
            n, first = C.diff(r["want"], base)
            d["verdict"] = "pass" if not n else "mismatch"
            if n:
                d.update(bad=n, first=first)
        elif base is not None:
            d["verdict"] = "noref"
        for tag, e in r["sets"].items():
            if tag == "default" or "got" not in e:
                continue
            against = base if base is not None else r["want"]
            if against is None:
                continue
            n, first = C.diff(against, e["got"])
            e["verdict"] = "pass" if not n else "mismatch"
            if n:
                e.update(bad=n, first=first)
        bad = [t for t, e in r["sets"].items() if e.get("verdict") == "mismatch" or e.get("status") in ("gpu", "unsafe")]
        if bad:
            save(s, r, bad)
        r["clean"] = not bad
    if timing:
        byid = {j["id"]: j for j in jobs}
        tjobs = []
        for s in live:
            r = res[s["name"]]
            tags = [t for t, e in r["sets"].items() if e.get("verdict") in ("pass", "noref")]
            if not r["clean"] or "default" not in tags:
                continue
            var = [{k: v for k, v in byid[s["name"] + "/" + t].items() if k != "out_file"} for t in tags]
            tjobs.append(dict(kind="time", id=s["name"], tags=tags, variants=var, runs=timing[0], dispatches=timing[1],
                              heap=var[0]["heap"], limit_s=2.0))
        for j, g in zip(tjobs, C.gpu(tjobs, 30 + 4 * len(tjobs), "time") if tjobs else []):
            if g.get("result") != "OK":
                res[j["id"]]["time"] = str(g)[:300]
                continue
            for t, ms in zip(j["tags"], g["samples"]):
                res[j["id"]]["sets"][t]["ms"] = [x / timing[1] for x in ms]
    for s in live:
        r = res[s["name"]]
        for e in r["sets"].values():
            e.pop("got", None)
        r.pop("want")
        if log:
            log.write(json.dumps(r) + "\n")
    for rec in recs.values():
        C.drop(rec)
    if not keep:
        shutil.rmtree(WORK, ignore_errors=True)
    return res


def save(s, r, bad):
    os.makedirs(FAIL, exist_ok=True)
    with open(os.path.join(FAIL, s["name"] + ".json"), "w") as f:
        json.dump(dict(s, bad={t: {k: v for k, v in r["sets"][t].items() if k != "got"} for t in bad}), f, indent=1)


def tally(res, sets, total):
    for r in res.values():
        if r["skip"]:
            total["skip", r["skip"].split()[0]] += 1
            continue
        total["programs"] += 1
        for tag in sets:
            e = r["sets"].get(tag, {})
            total[tag, e.get("verdict") or e.get("status")] += 1
            if e.get("verdict") == "mismatch" or e.get("status") not in ("ok", "same", "untranslated"):
                print("  %s %s %s %s %s" % (r["name"], tag, e.get("verdict") or e.get("status"), e.get("bad", ""),
                                             e.get("first", e.get("why", ""))))


def report(total, sets):
    print("programs %d, skipped %s" % (total["programs"], {k[1]: v for k, v in total.items() if k[0] == "skip"}))
    for tag in sets:
        print("  %-8s %s" % (tag, " ".join("%s=%d" % (k[1], v) for k, v in sorted(total.items(), key=str) if k[0] == tag)))


def check(a):
    sets = a.sets.split(",") if a.sets else list(SETS)
    lo, hi = (int(x) for x in a.seeds.split(":"))
    total = collections.Counter()
    os.makedirs(C.BUILD, exist_ok=True)
    with open(os.path.join(C.BUILD, "check.jsonl"), "a") as log:
        for profile in a.profile.split(","):
            for at in range(lo, hi, a.batch):
                t0 = time.time()
                res = batch([spec(profile, seed) for seed in range(at, min(hi, at + a.batch))], sets, a.loop, a.show,
                            log=log)
                a.show = 0
                tally(res, sets, total)
                print("%s %d..%d %.0f s, %.2f GiB free" % (profile, at, min(hi, at + a.batch), time.time() - t0, C.free_gib()),
                      flush=True)
    report(total, sets)


def quart(xs):
    xs = sorted(xs)
    return xs[len(xs) // 4], statistics.median(xs), xs[(3 * len(xs)) // 4]


def timing(a):
    global STEPS
    STEPS = min(STEPS, a.loop - 16)
    sets = a.sets.split(",") if a.sets else list(SETS)
    lo, hi = (int(x) for x in a.seeds.split(":"))
    path = os.path.join(C.BUILD, "time.jsonl")
    with open(path, "a") as log:
        for profile in a.profile.split(","):
            for at in range(lo, hi, a.batch):
                specs = [spec(profile, seed, a.groups, "light") for seed in range(at, min(hi, at + a.batch))]
                res = batch(specs, sets, a.loop, timing=(a.runs, a.dispatches), budget=a.budget)
                for s in specs:
                    r = res[s["name"]]
                    base = r["sets"].get("default", {}).get("ms")
                    if not base:
                        print("  %s not timed: %s" % (s["name"], r["skip"] or r.get("time") or
                                                     {t: e.get("verdict") or e["status"] for t, e in r["sets"].items()}))
                        continue
                    row = dict(name=s["name"], profile=profile, threads=s["threads"], groups=s["groups"], sets={})
                    for t, e in r["sets"].items():
                        if "ms" in e:
                            q = quart(e["ms"])
                            row["sets"][t] = dict(ms=q[1], lo=q[0], hi=q[2], least=min(e["ms"]), lib=e["lib"], metal_s=e["metal_s"],
                                                  pso_s=e["pso_s"], msl=e["msl"], barriers=e["barriers"], spv=e["spv"])
                        else:
                            row["sets"][t] = dict(same=e.get("of"), status=e.get("verdict") or e["status"])
                    log.write(json.dumps(row) + "\n")
                    log.flush()
                    print("  %s %s" % (s["name"], " ".join("%s=%.3f" % (t, e["ms"]) for t, e in row["sets"].items() if "ms" in e)))
                print("%s %d..%d, %.2f GiB free" % (profile, at, min(hi, at + a.batch), C.free_gib()), flush=True)
    return table(a)


def gmean(xs):
    return statistics.geometric_mean(xs) if xs else float("nan")


def table(a):
    rows = []
    with open(os.path.join(C.BUILD, "time.jsonl")) as f:
        for line in f:
            rows.append(json.loads(line))
    print("%d programs timed" % len(rows))
    print("%-8s %5s %5s %7s %7s %7s %7s %7s %7s %7s" % ("set", "diff", "same", "time", "best", "worst", "spread", "lib", "metal", "pso"))
    for tag in SETS:
        diff = [(r["sets"][tag], r["sets"]["default"]) for r in rows if "ms" in r["sets"].get(tag, {})]
        same = sum(1 for r in rows if r["sets"].get(tag, {}).get("status") == "same")
        if not diff:
            print("%-8s %5d %5d" % (tag, 0, same))
            continue
        ratio = [e["ms"] / d["ms"] for e, d in diff]
        print("%-8s %5d %5d %7.3f %7.3f %7.3f %7.3f %7.3f %7.3f %7.3f" % (
            tag, len(diff), same, gmean(ratio), min(ratio), max(ratio),
            statistics.median((e["hi"] - e["lo"]) / e["ms"] for e, d in diff),
            gmean([e["lib"] / d["lib"] for e, d in diff]), gmean([e["metal_s"] / d["metal_s"] for e, d in diff]),
            gmean([e["pso_s"] / d["pso_s"] for e, d in diff])))
    return 0


def faulty(kind):
    def f(s):
        old = ref.s8, ref.Wave.addr, ref.Wave.first_lane
        if kind == "dot":
            ref.s8 = lambda x: x & 255
        elif kind == "bound":
            ref.Wave.addr = lambda w, a, mods, lane, v: v[0] + v[2] + (
                ((w.vsrc(a[1], lane) if "offen" in mods else 0) + v[3]) & P.M32)
        elif kind == "first":
            ref.Wave.first_lane = lambda w: 0
        try:
            return expect(s)
        finally:
            ref.s8, ref.Wave.addr, ref.Wave.first_lane = old
    return f


def selftest(a):
    lo, hi = (int(x) for x in a.seeds.split(":"))
    specs = [spec(p, seed) for p in a.profile.split(",") for seed in range(lo, hi)]
    bad = 0
    for kind in ("none", "dot", "bound", "first"):
        res = batch(specs, ["default"], a.loop, expect=faulty(kind))
        n = collections.Counter(r["sets"].get("default", {}).get("verdict", r["skip"] or "none") for r in res.values())
        hit = [r for r in res.values() if r["sets"].get("default", {}).get("verdict") == "mismatch"]
        print(kind, dict(n), hit[0]["name"] + " " + str(hit[0]["sets"]["default"]["first"][:2]) if hit else "")
        bad += bool(hit) == (kind == "none")
    shutil.rmtree(FAIL, ignore_errors=True)
    return bad


def msl(a):
    lo, hi = (int(x) for x in a.seeds.split(":"))
    sets = a.sets.split(",") if a.sets else ["default"]
    for profile in a.profile.split(","):
        batch([spec(profile, seed) for seed in range(lo, hi)], sets, a.loop, show=len(sets) * (hi - lo), gpu=False)


def dry(a):
    lo, hi = (int(x) for x in a.seeds.split(":"))
    for profile in a.profile.split(","):
        n = collections.Counter()
        for seed in range(lo, hi):
            want, why = expect(spec(profile, seed))
            n[" ".join(why.split()[:2]) or ("ref" if want else "noref")] += 1
        print(profile, dict(n))


def case(name, body, threads=64, groups=2, seed=1, lds=0, note=""):
    rng = random.Random(name)
    lay = P.Layout(groups, threads)
    return dict(name="cs_" + name, text=P.wrap(body, lay, rng), groups=groups, threads=threads, seed=seed,
                push=lay.push(rng), lds=lds, ref=True, note=note)


def keep(s):
    os.makedirs(KEPT, exist_ok=True)
    with open(os.path.join(KEPT, s["name"] + ".json"), "w") as f:
        json.dump(s, f, indent=1)


def replay(a):
    total = collections.Counter()
    specs = []
    for path in sorted(glob.glob(os.path.join(a.dir or KEPT, "*.json"))):
        with open(path) as f:
            s = json.load(f)
        specs.append({k: s[k] for k in ("name", "text", "groups", "threads", "seed", "push", "lds")} | {"ref": s.get("ref", True)})
    sets = a.sets.split(",") if a.sets else list(SETS)
    for at in range(0, len(specs), a.batch):
        tally(batch(specs[at:at + a.batch], sets, a.loop), sets, total)
    report(total, sets)
    return int(any(k[1] in ("mismatch", "gpu", "unsafe") for k in total))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "replay", "dry", "selftest", "msl", "timing", "table"):
        p = sub.add_parser(name)
        p.add_argument("--profile", default="flat")
        p.add_argument("--seeds", default="0:16")
        p.add_argument("--sets", default="")
        p.add_argument("--batch", type=int, default=8)
        p.add_argument("--loop", type=int, default=C.LOOP)
        p.add_argument("--show", type=int, default=0)
        p.add_argument("--dir", default="")
        p.add_argument("--groups", type=int, default=64)
        p.add_argument("--runs", type=int, default=15)
        p.add_argument("--dispatches", type=int, default=8)
        p.add_argument("--budget", type=float, default=BUDGET)
    a = ap.parse_args()
    return {"check": check, "replay": replay, "dry": dry, "selftest": selftest, "msl": msl, "timing": timing,
            "table": table}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
