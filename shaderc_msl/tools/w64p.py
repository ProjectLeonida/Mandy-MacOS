#!/usr/bin/env python3
"""Wave64 emulation work (round 17): A/B of mesh-shader variants on the offline probe (w64p_probe.mm), every output
word of a variant compared with the first one, time a group, driver memory around the pipeline and the first draw.

  w64p.py ab WORK NAME --var KEY=SPEC [--var ...] [--inputs zero,fol_a] [--groups G] [--reps R] [--max-ms MS]
  SPEC: ship                 the shipped row (corpus translation, store recipe, private outputs, the mesh-speed passes)
        ship-nomemo          the same without hash_memo
        ship-nohash          ship with every bindless lookup answering 0 (attribution only: outputs differ)
        row:OVERLAY.tsv      that overlay's row for NAME (its .metal.gz)
        fork:F1,F2[;P1,P2]   the fork with flags F (translator-fork), mesh-speed passes P (default: sstruct's list)
        lit:F1,F2[;P1,P2]    the fork with --lanes-in-thread (+ flags F; outputs=staged|private), threads from the
                             translation (64, or 128 with --lanes-keep-threads) (w64l.py)
        lit-nohash:...       the same with every bindless lookup answering 0 (attribution only)
        lit-oneload:...      the same with every lookup one table load at a slot from the key (attribution only)
        litrow:OVERLAY.tsv   a lanes-in-thread overlay's row for NAME (the exact row MSL)
Results: WORK/ab.jsonl (one line per call).
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sstruct as SS  # noqa: E402
import mspeed  # noqa: E402
import mspeed_cmp  # noqa: E402
import mspeed_overlay as MO  # noqa: E402
import w64p_msl as W  # noqa: E402

SS.TREE = os.path.join(SS.PORT, "build", "r15-wave64-x86_64")
SS.PROBE = os.path.join(SS.TREE, "probe", "gta6rt_w64p_probe")
SS.MY_INPUTS = os.path.join(SS.TREE, "inputs")
import wrounds  # noqa: E402,F401  (capture fallback for shaders with no local gl_Position)

SS.TREE = os.path.join(SS.PORT, "build", "r15-wave64-x86_64")
SS.PROBE = os.path.join(SS.TREE, "probe", "gta6rt_w64p_probe")
SS.MY_INPUTS = os.path.join(SS.TREE, "inputs")


def never_pairs():
    """Shader/input pairs no probe may run (a GPU lockup on record), from the tree's never_pairs.tsv (NAME TAB INPUT);
    kept out of this file (shader names are game data). A missing list refuses every job."""
    path = os.path.join(SS.TREE, "never_pairs.tsv")
    if not os.path.exists(path):
        raise RuntimeError("no %s: refusing to probe without the lockup list" % path)
    return {tuple(l.rstrip("\n").split("\t")[:2]) for l in open(path) if l.strip() and not l.startswith("#")}


def row_msl(overlay, name):
    for line in open(overlay):
        f = line.rstrip("\n").split("\t")
        if f[0] == name:
            lib = os.path.normpath(os.path.join(SS.P.STORE_ROOT, f[4]))
            with gzip.open(lib[: -len(".metallib")] + ".metal.gz", "rt") as g:
                return g.read()
    raise KeyError("%s not in %s" % (name, overlay))


def no_hash(msl):
    """Every bindless lookup (the FNV function and its memo wrapper) answers 0: what the lookups cost (wrong outputs)."""
    f = mspeed.functions(msl)
    hs = [nm for nm, (s, lp, rp, bs, be) in f.items() if "2166136261u" in msl[bs:be] and nm != "main0"]
    if len(hs) != 1:
        raise ValueError("%d hash functions" % len(hs))
    h = hs[0]
    wrapper = h[: -len("_mspeed")] if h.endswith("_mspeed") else h
    for nm in {h, wrapper}:
        s, lp, rp, bs, be = mspeed.functions(msl)[nm]
        msl = msl[:bs] + "{\n    return 0u;\n}" + msl[be:]
    return msl


def capture_any(msl):
    """mspeed.capture, also for a variant whose mesh outputs stay staged in threadgroup arrays (lane pairs: a thread
    writes two vertices): thread t records element t of each staged array, the vertex and primitive t."""
    out, info = mspeed.capture(msl)
    s, lp, rp, bs, be = mspeed.functions(out)["main0"]
    body = out[bs:be]
    staged = set(re.findall(r"threadgroup spvUnsafeArray<[\w]+, \d+> (\w+);", body))
    if not staged:
        return out, info
    a = body.index("device uint* mo = _mout")
    z = body.index("if (spvMeshSizes.y == 0)", a)
    seg = body[a:z]
    for n in staged:
        seg = re.sub(r"(?<![\w.])" + re.escape(n) + r"\.", n + "[gl_LocalInvocationIndex].", seg)
    body = body[:a] + seg + body[z:]
    return out[:bs] + body + out[be:], info


def one_load(msl):
    """Every bindless lookup becomes one table load at a slot taken from all eight key words (the descriptor loads stay
    live; what a lookup costs when the index is one dependent load); attribution only (wrong answers wherever the table
    is not empty)."""
    f = mspeed.functions(msl)
    hs = [nm for nm, (s, lp, rp, bs, be) in f.items() if "2166136261u" in msl[bs:be] and nm != "main0"]
    if len(hs) != 1:
        raise ValueError("%d hash functions" % len(hs))
    h = hs[0]
    wrapper = h[: -len("_mspeed")] if h.endswith("_mspeed") else h
    s, lp, rp, bs, be = mspeed.functions(msl)[wrapper]
    params = msl[lp + 1:rp - 1]
    ws = re.findall(r"uint (_\d+)", params)[:8]
    table = re.search(r"const device \w+& (\w+)", params).group(1)
    return msl[:bs] + "{\n    return %s._m0[((%s) & 1023u) * 10u + 9u];\n}" % (table, " ^ ".join(ws)) + msl[be:]


def variant_msl(work, name, spec):
    if spec in ("ship", "ship-nomemo", "ship-nohash"):
        passes = [p for p in MO.DEFAULT_PASSES if not (spec == "ship-nomemo" and p == "hash_memo")]
        r = SS.build_lib(work, SS.CORPUS, name, passes)
        if r.get("status") != "ok":
            raise RuntimeError("ship build %s: %s" % (r.get("status"), r.get("error", "")))
        msl = SS.msl_of(r)
        return (no_hash(msl) if spec == "ship-nohash" else msl), {"lib": r["metallib"], "passes": r.get("passes")}
    if spec.startswith("row:"):
        return row_msl(spec[4:], name), {"row": spec[4:]}
    if spec.startswith("litrow:"):
        msl = row_msl(spec[7:], name)
        passes = next(l.split("\t")[8].split(",") for l in open(spec[7:]) if l.split("\t", 1)[0] == name)
        m = re.search(r"constant uint3 gl_WorkGroupSize \[\[maybe_unused\]\] = uint3\((\d+)u?, (\d+)u?, (\d+)u?\);", msl)
        if not m:
            raise RuntimeError("litrow: no workgroup size in the row's MSL")
        return msl, {"row": spec[7:], "lit": True, "passes": passes,
                     "threads": int(m.group(1)) * int(m.group(2)) * int(m.group(3))}
    if spec.startswith("fork:"):
        body = spec[5:]
        flags, _, passes = body.partition(";")
        flags = [x for x in flags.split(",") if x]
        passes = [x for x in passes.split(",") if x] or SS.FORK_PASSES
        tag = hashlib.sha256((name + spec).encode()).hexdigest()[:10]
        spv = os.path.join(work, "spv-" + tag)
        meta = SS.translate(spv, [name], flags)[name] or {}
        r = SS.build_lib(work, spv, name, passes)
        if r.get("status") != "ok":
            raise RuntimeError("fork build %s: %s" % (r.get("status"), r.get("error", "")))
        return SS.msl_of(r), {"lib": r["metallib"], "passes": r.get("passes"), "control_flow": meta.get("control_flow")}
    if spec.startswith(("lit:", "lit-nohash:", "lit-oneload:")):
        import w64l
        nohash = spec.split(":", 1)[0]
        body = spec.split(":", 1)[1]
        flags, _, passes = body.partition(";")
        flags = [x for x in flags.split(",") if x]
        out_mode = next((f.split("=", 1)[1] for f in flags if f.startswith("outputs=")), "auto")
        flags = [f for f in flags if not f.startswith("outputs=")]
        passes = [x for x in passes.split(",") if x] if passes else None
        tag = hashlib.sha256((name + "lit" + ",".join(flags)).encode()).hexdigest()[:10]
        spv = os.path.join(work, "spv-" + tag)
        meta = w64l.translate(spv, [name], flags)[name] or {}
        r = w64l.build(work, spv, name, passes, outputs=out_mode)
        if r.get("status") != "ok":
            raise RuntimeError("lit build %s: %s" % (r.get("status"), r.get("error", "")))
        msl = SS.msl_of(r)
        msl = {"lit": lambda m: m, "lit-nohash": no_hash, "lit-oneload": one_load}[nohash](msl)
        return msl, {"lib": r["metallib"], "passes": r.get("passes"),
                                                   "control_flow": meta.get("control_flow"), "lit": True,
                                                   "threads": (meta.get("local_size") or [64])[0]}
    raise ValueError("unknown variant " + spec)


def ab(work, name, variants, inputs, groups, reps, max_ms):
    os.makedirs(work, exist_ok=True)
    tag = hashlib.sha256(name.encode()).hexdigest()[:10]
    res = {"name": name, "variants": dict(variants), "groups": groups}
    built = []
    threads = []
    for key, spec in variants:
        spec, _, mt = spec.partition("@")
        threads.append(int(mt) if mt else 128)
        msl, info = variant_msl(work, name, spec)
        res["info_" + key] = info
        res["cases_" + key] = len(re.findall(r"\n\s*case \d+u:", msl))
        safe, _ = mspeed.safe(msl)
        if info.get("lit"):
            import w64l
            import tmem
            safe, ncap = tmem.loop_cap(safe)
            res["loop_caps_" + key] = ncap
            if "private_mesh_outputs_pairs" in info["passes"]:
                cap, cinfo = W.capture_pairs(safe)
            else:
                cap, cinfo = w64l.capture_staged(safe)
            threads[-1] = info["threads"]
        else:
            cap, cinfo = capture_any(safe)
        path = os.path.join(work, "%s.%s.cap.metal" % (tag, key))
        res["metal_s_" + key] = round(SS.compile_msl(cap, path), 1)
        built.append((key, path[: -len(".metal")] + ".metallib", cinfo, msl))
    rec = built[0][2]["record_words"]
    for key, lib, cinfo, _ in built:
        if cinfo["record_words"] != rec:
            raise RuntimeError("output layout differs: " + key)
    warm = built[0][1][: -len(".metallib")] + ".warm.metallib"
    late = built[0][1][: -len(".metallib")] + ".late.metallib"
    shutil.copyfile(built[0][1], warm)
    shutil.copyfile(built[0][1], late)
    libs = [warm] + [b[1] for b in built] + [late]
    res["inputs"] = {}
    for inp in inputs:
        if (name, inp) in never_pairs():
            res["inputs"][inp] = {"skipped": "shader/input pair that locked the GPU (never_pairs.tsv)"}
            continue
        prefix = os.path.join(work, "%s.%s" % (tag, inp))
        job = SS.mesh_job(built[0][3], libs, inp, groups, reps, prefix, rec)
        job["mesh_threads"] = [threads[0]] + threads + [threads[0]]
        if max_ms:
            job["max_ms"] = max_ms
        jp = prefix + ".job.json"
        json.dump(job, open(jp, "w"))
        r = subprocess.run([SS.SLOT, SS.PROBE, jp], capture_output=True, text=True)
        times, mem = {}, {}
        for line in r.stdout.splitlines():
            f = line.split("\t")
            if f[0] == "TIME":
                m = re.search(r"([\d.]+) us a group \(best\)\t([\d.]+) \(median\)", line)
                times[f[1]] = (float(m.group(1)), float(m.group(2)))
            elif f[0] == "MEM":
                mem[f[1]] = f[2:]
            elif f[0] in ("FAIL", "SLOW"):
                raise RuntimeError("probe: " + line)
        if r.returncode != 0:
            raise RuntimeError("probe rc %d: %s" % (r.returncode, (r.stdout + r.stderr)[-800:]))
        ri = {"us_warm": times[os.path.basename(warm)], "us_late": times[os.path.basename(late)]}
        fa = "%s.%s.out" % (prefix, os.path.basename(built[0][1]))
        for key, lib, _, _ in built:
            b = os.path.basename(lib)
            ri["us_" + key] = times[b]
            ri["mem_" + key] = mem.get(b)
            if key != built[0][0]:
                fb = "%s.%s.out" % (prefix, b)
                st, first = mspeed_cmp.compare(rec, fa, fb)
                ri["cmp_" + key] = st
                ri["first_" + key] = first[:3]
        for f in os.listdir(work):
            if f.startswith(tag + "." + inp) and (f.endswith(".out") or f.endswith(".trace")):
                os.remove(os.path.join(work, f))
        res["inputs"][inp] = ri
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("work")
    ap.add_argument("name")
    ap.add_argument("--var", action="append", default=[])
    ap.add_argument("--inputs", default="zero,fol_a")
    ap.add_argument("--groups", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-ms", type=float, default=0)
    a = ap.parse_args()
    if a.cmd != "ab":
        ap.error("unknown command")
    variants = [tuple(v.split("=", 1)) for v in a.var]
    res = ab(a.work, a.name, variants, a.inputs.split(","), a.groups, a.reps, a.max_ms)
    with open(os.path.join(a.work, "ab.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
