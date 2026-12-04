#!/usr/bin/env python3
"""Row verification for lanes-in-thread mesh rows (round 17): w64p.py's A/B with two safety rules on top.

  w64v.py ab WORK NAME --var KEY=SPEC [--var ...] [--inputs zero] [--groups G] [--reps R] [--max-ms MS]
         [--owners OWNERS.tsv]

- Every variant, the shipped row included, has the loop cap compiled into each loop (tmem.loop_cap), not only the
  lanes variants: every probed kernel is bounded.
- An input other than `zero` runs only for a shader it was built for: OWNERS.tsv lines `INPUT TAB NAME` (the build
  tree's input_owners.tsv by default); a missing owner line refuses the input. `zero` (all push words 0, empty heap)
  is built for no shader and runs everywhere. never_pairs.tsv still applies.
Results: WORK/ab.jsonl, one line per call, as w64p.py.

  w64v.py capab WORK NAME --input INP --var KEY=SPEC [--var ...] [--groups G] [--reps R] [--max-ms MS]

A/B on a converted mesh capture (mcap_input.py; INP.* in build/r20-verify-x86_64/inputs): the owner line AND the
capture's recorded owner must name NAME. Probe gta6rt_w64c_probe (captured textures bound). Every variant sees the
captured grid (w64c.wrap_grid). (1) exact grid, one rep: every variant and a census copy of it (w64c.census: heap loads
by kind, every bindless lookup with its answer), outputs compared with the first variant; (2) the captured groups
repeated up to G groups, best of R: time a group, outputs compared. Results: WORK/capab.jsonl.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w64p  # noqa: E402
import tmem  # noqa: E402
import mspeed  # noqa: E402
import w64c  # noqa: E402
import w64p_msl as W  # noqa: E402
import capfile  # noqa: E402

SS = w64p.SS
R20 = os.path.join(SS.PORT, "build", "r20-verify-x86_64")
CAPIN = os.path.join(R20, "inputs")
CPROBE = os.path.join(R20, "probe", "gta6rt_w64c_probe")
OWNERS = ",".join([os.path.join(SS.PORT, "build", "r17-meshrows-x86_64", "input_owners.tsv"),
                   os.path.join(R20, "input_owners.tsv")])
M32 = 0xFFFFFFFF


def owners(paths):
    out = set()
    for path in paths.split(","):
        if os.path.exists(path):
            out |= {tuple(l.rstrip("\n").split("\t")[:2]) for l in open(path) if l.strip() and not l.startswith("#")}
    return out


def capped_variants(orig):
    def variant_msl(work, name, spec):
        msl, info = orig(work, name, spec)
        if info.get("lit"):
            return msl, info
        capped, n = tmem.loop_cap(msl)
        info = dict(info, loop_caps_pre=n)
        return capped, info
    return variant_msl


def build_variant(work, name, spec):
    spec, _, mt = spec.partition("@")
    msl, info = w64p.variant_msl(work, name, spec)
    safe, _ = mspeed.safe(msl)
    if info.get("lit"):
        import w64l
        safe, ncap = tmem.loop_cap(safe)
        if "private_mesh_outputs_pairs" in info["passes"]:
            cap, cinfo = W.capture_pairs(safe)
        else:
            cap, cinfo = w64l.capture_staged(safe)
        threads = info["threads"]
    else:
        cap, cinfo = w64p.capture_any(safe)
        ncap = info.get("loop_caps_pre")
        threads = int(mt) if mt else 128
    if not ncap and "for (;;)" in cap:
        raise RuntimeError("variant %s: loops without the loop cap" % spec)
    return msl, cap, cinfo, threads, dict(info, loop_caps=ncap)


def run_probe(job, jp):
    json.dump(job, open(jp, "w"))
    r = subprocess.run([SS.SLOT, CPROBE, jp], capture_output=True, text=True)
    times, mem, captex = {}, {}, None
    for line in r.stdout.splitlines():
        f = line.split("\t")
        if f[0] == "TIME":
            m = re.search(r"([\d.]+) us a group \(best\)\t([\d.]+) \(median\)", line)
            times[f[1]] = (float(m.group(1)), float(m.group(2)))
        elif f[0] == "MEM":
            mem[f[1]] = f[2:]
        elif f[0] == "CAPTEX":
            captex = f[1:]
        elif f[0] in ("FAIL", "SLOW"):
            raise RuntimeError("probe: " + line)
    if r.returncode != 0:
        raise RuntimeError("probe rc %d: %s" % (r.returncode, (r.stdout + r.stderr)[-800:]))
    return times, mem, captex


def classify(look, tex_by_key, slots):
    kinds = {}
    pairs = set()
    for key, r in look:
        pairs.add((key, r))
    for key, r in pairs:
        if list(key[4:]) == [M32] * 4:
            k = "sampler_hit" if r else "sampler_miss"
        elif r:
            k = "tex_captured" if str(r) in slots else "tex_synthetic"
        else:
            e = tex_by_key.get(key)
            k = "tex_miss_" + (e["status"] if e else "not_planned")
        kinds[k] = kinds.get(k, 0) + 1
    return kinds, pairs


def capab(work, name, variants, inp, target, reps, max_ms):
    import math
    os.makedirs(work, exist_ok=True)
    base = os.path.join(CAPIN, inp)
    meta = json.load(open(base + ".meta.json"))
    if meta["owner"] != name:
        sys.exit("refused: capture %s was recorded for %s, not %s" % (inp, meta["owner"], name))
    if meta.get("split"):
        sys.exit("refused: split64 capture (no split probe)")
    grid = meta["grid"]
    G = grid[0] * grid[1] * grid[2]
    if (name, inp) in w64p.never_pairs():
        sys.exit("refused: never_pairs.tsv")
    tag = __import__("hashlib").sha256((name + inp).encode()).hexdigest()[:10]
    res = {"name": name, "input": inp, "grid": grid, "variants": dict(variants), "source": meta["source"]}
    built = []
    for key, spec in variants:
        msl, cap, cinfo, threads, info = build_variant(work, name, spec)
        res["info_" + key] = info
        p = os.path.join(work, "%s.%s.metal" % (tag, key))
        res["metal_s_" + key] = round(SS.compile_msl(w64c.wrap_grid(cap, grid), p), 1)
        cen, nh = w64c.census(cap)
        pc = os.path.join(work, "%s.%s-census.metal" % (tag, key))
        SS.compile_msl(w64c.wrap_grid(cen, grid), pc)
        res["census_hash_fns_" + key] = nh
        built.append({"key": key, "lib": p[:-6] + ".metallib", "clib": pc[:-6] + ".metallib", "rec": cinfo["record_words"],
                      "threads": threads, "msl": msl})
    rec = built[0]["rec"]
    if any(b["rec"] != rec for b in built):
        raise RuntimeError("output layout differs between variants")
    heap_bytes = max(meta["heap_bytes"], 64 << 20)

    def job(libs, threads, groups, nreps, prefix):
        j = SS.mesh_job(built[0]["msl"], libs, "zero", groups, nreps, prefix, rec)
        j["push"] = json.load(open(base + ".push.json"))
        j["heap_image"] = base + ".heap"
        j["hash_words"] = base + ".hash"
        j["heap_bytes"] = heap_bytes
        j["textures"] = max(meta["textures"], 16)
        if meta.get("cap_textures"):
            j["cap_textures"] = meta["cap_textures"]
        j["out_bytes"] = G * 129 * rec * 4
        j["mesh_threads"] = threads
        if max_ms:
            j["max_ms"] = max_ms
        return j

    tex = capfile.read_tex(meta["cap_textures"]["file"]) if meta.get("cap_textures") else {"entries": []}
    tex_by_key = {tuple(e["key"]): e for e in tex["entries"]}
    slots = meta.get("cap_textures", {}).get("slots", {})
    prefix = os.path.join(work, "%s.exact" % tag)
    libs = [b["clib"] for b in built] + [b["lib"] for b in built]
    thr = [b["threads"] for b in built] * 2
    times, mem, captex = run_probe(job(libs, thr, G, 1, prefix), prefix + ".job.json")
    ex = {"captex": captex}
    fa = "%s.%s.out" % (prefix, os.path.basename(built[0]["lib"]))
    pairsets = []
    kinds_of = [{"kind": r["kind"]} for r in capfile.read_ms(meta["source"])["regions"]]
    for b in built:
        for lib, kind in ((b["lib"], ""), (b["clib"], "census_")):
            fb = "%s.%s.out" % (prefix, os.path.basename(lib))
            if lib != built[0]["lib"]:
                st, first = __import__("mspeed_cmp").compare(rec, fa, fb)
                ex["cmp_" + kind + b["key"]] = st
                ex["first_" + kind + b["key"]] = first[:3]
        c = w64c.read_census("%s.%s.trace" % (prefix, os.path.basename(b["clib"])), heap_bytes // 4)
        kinds, pairs = classify(c.pop("lookup_log"), tex_by_key, slots)
        c["heap_read"] = w64c.read_stats(c.pop("read_words"), base + ".heap", kinds_of)
        pairsets.append(pairs)
        c["lookup_kinds"] = kinds
        c["lookup_keys"] = [[["%08x" % w for w in k], v] for k, v in sorted(pairs)[:8]]
        c["oor_vas"] = [hex(v) for v in c["oor_vas"][:8]]
        ex["census_" + b["key"]] = c
    ex["lookup_sets_equal"] = all(p == pairsets[0] for p in pairsets)
    st0 = __import__("mspeed_cmp").compare(rec, fa, fa)[0]
    ex["emitting_groups"] = st0["groups"]
    ex["vertices"], ex["primitives"], ex["nonzero_vertex_words"] = st0["vertices"], st0["primitives"], st0["nonzero_vertex_words"]
    res["exact"] = ex
    if not reps:
        res["repeated"] = None
        for f in os.listdir(work):
            if f.startswith(tag + ".") and f.endswith((".out", ".trace", ".metallib", ".metal", ".job.json")):
                os.remove(os.path.join(work, f))
        return res
    groups = int(math.ceil(target / float(G))) * G
    prefix = os.path.join(work, "%s.rep" % tag)
    warm = built[0]["lib"][:-len(".metallib")] + ".warm.metallib"
    late = built[0]["lib"][:-len(".metallib")] + ".late.metallib"
    shutil.copyfile(built[0]["lib"], warm)
    shutil.copyfile(built[0]["lib"], late)
    libs = [warm] + [b["lib"] for b in built] + [late]
    thr = [built[0]["threads"]] + [b["threads"] for b in built] + [built[0]["threads"]]
    times, mem, captex = run_probe(job(libs, thr, groups, reps, prefix), prefix + ".job.json")
    rp = {"groups": groups, "us_warm": times[os.path.basename(warm)], "us_late": times[os.path.basename(late)]}
    fa = "%s.%s.out" % (prefix, os.path.basename(built[0]["lib"]))
    for b in built:
        bn = os.path.basename(b["lib"])
        rp["us_" + b["key"]] = times[bn]
        rp["mem_" + b["key"]] = mem.get(bn)
        if b is not built[0]:
            st, first = __import__("mspeed_cmp").compare(rec, fa, "%s.%s.out" % (prefix, bn))
            rp["cmp_" + b["key"]] = st
            rp["first_" + b["key"]] = first[:3]
    res["repeated"] = rp
    for f in os.listdir(work):
        if f.startswith(tag + ".") and f.endswith((".out", ".trace", ".metallib", ".metal", ".job.json")):
            os.remove(os.path.join(work, f))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("work")
    ap.add_argument("name")
    ap.add_argument("--var", action="append", default=[])
    ap.add_argument("--inputs", default="zero")
    ap.add_argument("--groups", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-ms", type=float, default=0)
    ap.add_argument("--owners", default=OWNERS)
    ap.add_argument("--input")
    a = ap.parse_args()
    if a.cmd not in ("ab", "capab"):
        ap.error("unknown command")
    own = owners(a.owners)
    if a.cmd == "capab":
        if not a.input or (a.input, a.name) not in own:
            sys.exit("refused: input %s was not built for %s (%s)" % (a.input, a.name, a.owners))
        w64p.variant_msl = capped_variants(w64p.variant_msl)
        res = capab(a.work, a.name, [tuple(v.split("=", 1)) for v in a.var], a.input, a.groups, a.reps, a.max_ms)
        with open(os.path.join(a.work, "capab.jsonl"), "a") as f:
            f.write(json.dumps(res) + "\n")
        print(json.dumps(res, indent=1))
        return
    inputs = a.inputs.split(",")
    for inp in inputs:
        if inp != "zero" and (inp, a.name) not in own:
            sys.exit("refused: input %s was not built for %s (%s)" % (inp, a.name, a.owners))
    w64p.variant_msl = capped_variants(w64p.variant_msl)
    variants = [tuple(v.split("=", 1)) for v in a.var]
    res = w64p.ab(a.work, a.name, variants, inputs, a.groups, a.reps, a.max_ms)
    with open(os.path.join(a.work, "ab.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
