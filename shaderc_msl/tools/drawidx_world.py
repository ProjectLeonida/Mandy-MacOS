#!/usr/bin/env python3
"""Every library a world run loads, re-translated with translator-fork --draw-index and rebuilt with its row's own
recipe, as one overlay placed first, plus the draw-index table the layer reads (GTA6RT_METAL_DRAW_INDEX=1).

  drawidx_world.py plan WORK [--sample N] [--limit N] [--names-from PCACHE_MANIFEST ...]
                                   the default tiers' shaders resolved through the default overlays (rehash_world's plan)
  drawidx_world.py build WORK [--jobs J] [--extra-flags "FORK FLAGS"]
                                   translate (BASE flags + the row's own fork flags + --draw-index), then per shader with
                                   draw-index slots: the row's recipe (store prepare options, private mesh outputs, the
                                   row's MSL passes; hash_noinline where the row's lookup is noinline; no hash_memo when
                                   every site became direct), metal -c; resumable
  drawidx_world.py manifest WORK   WORK/prebuild.manifest.txt + WORK/catalog.tsv for prepare_shaders (rehash_world's)
  drawidx_world.py overlay WORK    WORK/overlay.tsv (keys "drawidx:"-prefixed), WORK/drawidx.tsv (the layer's table),
                                   WORK/defaults-drawidx.txt (this overlay first and WORK/arch as a tier when it exists, then
                                   the defaults manifest's lines),
                                   WORK/report.json (sites, slots, classes by stage)
A pixel row keeps every output variant (main0_o<code>) its source row has: each is rebuilt from the same SPIR-V with
the same passes and linked into the library.
Rows skipped (kept as shipped): vertex-stage rows (DRAWIDX_SKIP_STAGES, default "vs": rows of ms + vs wash the world out
in 101 of 102 presents, ms rows alone in none; r26-diequiv); no slot; split64 / mesh-as-compute / dual-source rows; hand-written
MSL overrides; and a row whose recipe, run on the corpus SPIR-V, does not give back the row's own kept MSL text.
`overlay` leaves out a built row whose source is no longer the layer's first match under the defaults manifest (a
default overlay added since the plan, e.g. r26-pslink's linked pixel rows): placed first, it would undo that row's fix.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PORT, "d3d12_metal", "tools"))
import drawidx  # noqa: E402
import rehash_world as RW  # noqa: E402

FORK = os.path.join(PORT, "shaders_vk", "translator-fork", "tools", "rdna2spirv.py")
BASE_FLAGS = ["--wave64-emulate", "--f16-interp-fallback"]
import port_defaults  # noqa: E402
PY = os.environ.get("DRAWIDX_PY") or port_defaults.newest_python()
MSL_PASSES = ["chain_segments", "chain_segments_all", "round_counts_simd", "barrier_tg_only", "simd_votes", "fp_inline",
              "hash_memo", "merge_typed_reads", "rfl_batch"]
VERSION = "drawidx_world 1"
EXTRA_FLAGS = []
SKIP_STAGES = set(os.environ.get("DRAWIDX_SKIP_STAGES", "vs").split(",")) - {""}


class _Parts(dict):
    def __missing__(self, part):
        import port_defaults as PD
        return os.path.join(PD.shader_work(), part, "disasm")


def disasm_parts():
    import port_defaults as PD
    return _Parts({"": os.path.join(PD.shader_work(), "dxbc", "disasm")})


def fork_flags(row_info):
    """The fork flags a row was translated with (sstruct rows record theirs), else none beyond BASE_FLAGS."""
    man = row_info["manifest"]
    if "sstruct-x86_64" in man:
        root = os.path.dirname(os.path.join(row_info["root"], row_info["row"][4]))
        while root and os.path.basename(root) != "cas" and root != "/":
            root = os.path.dirname(root)
        log = os.path.join(os.path.dirname(root), "sstruct.jsonl")
        if os.path.exists(log):
            for line in open(log):
                x = json.loads(line)
                if x.get("name") == row_info["row"][0]:
                    return list(x.get("flags") or [])
    return []


def translate(out, names_flags, jobs, draw=True):
    """{name: meta}: one translator run per (part, flags) group, the names split over `jobs` processes."""
    parts = disasm_parts()
    groups = {}
    for n, flags in names_flags.items():
        part, _, base = n.rpartition("/")
        groups.setdefault((part, tuple(flags)), []).append((n, base))
    procs, res = [], {}
    for (part, flags), items in groups.items():
        tag = hashlib.sha256(("%s|%s|%s" % (part, ",".join(flags), draw)).encode()).hexdigest()[:8]
        for k in range(jobs):
            chunk = items[k::jobs]
            if not chunk:
                continue
            dst = os.path.join(out, "spv", tag, str(k), part)
            stage = os.path.join(out, "spv", tag, str(k), ".stage", "disasm")
            shutil.rmtree(os.path.dirname(stage), ignore_errors=True)
            os.makedirs(stage)
            os.makedirs(dst, exist_ok=True)
            for n, base in chunk:
                src = os.path.join(parts[part], base + ".s")
                if os.path.exists(src):
                    os.symlink(src, os.path.join(stage, base + ".s"))
            p = subprocess.Popen(["nice", "-n", "14", PY, "-I", FORK, stage, "--out", dst, "--no-asm", *BASE_FLAGS,
                                  *flags, *(EXTRA_FLAGS + ["--draw-index"] if draw else [])],
                                 stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            procs.append((p, dst, stage, chunk))
    for p, dst, stage, chunk in procs:
        _, err = p.communicate()
        shutil.rmtree(os.path.dirname(stage), ignore_errors=True)
        idx = json.load(open(os.path.join(dst, "index.json"))) if os.path.exists(os.path.join(dst, "index.json")) else {}
        for n, base in chunk:
            m = idx.get(base) or {}
            res[n] = {"spv": os.path.join(dst, base + ".spv"), "meta": m.get("draw_index"),
                      "ok": os.path.exists(os.path.join(dst, base + ".spv"))}
    return res


def shipped_msl(row_info):
    lib = os.path.normpath(os.path.join(row_info["root"], row_info["row"][4]))
    gz = lib[:-9] + ".metal.gz"
    if os.path.exists(gz):
        return gzip.open(gz, "rt").read()
    if os.path.exists(lib[:-9] + ".msl"):
        return open(lib[:-9] + ".msl").read()
    return None


def source_variants(row_info):
    """{output variant code: None} of the source row's library (its CAS record lists them), else {}."""
    lib = os.path.normpath(os.path.join(row_info["root"], row_info["row"][4]))
    meta = lib[:-9] + ".json"
    if row_info["row"][2] != "ps" or not os.path.exists(meta):
        return {}
    return {c: None for p in json.load(open(meta)).get("passes", []) if p["pass"] == "output_variants" for c in p["codes"]}


def row_text(spv_path, name, row_info, store_row, passes, tmp, meta=None):
    """The row's recipe on one SPIR-V: (msl, pass names) or raises."""
    stage = store_row[2]
    if stage == "ms":
        import mesh_tg_pack as P
        import mesh_out_private as MOP
        import mspeed_passes as MP
        import sstruct_passes as SP
        MP.PASSES.setdefault("chain_segments_all", SP.chain_segments_all)
        saved = P.SPIRV
        P.SPIRV = spv_path[: -len(name + ".spv")]
        try:
            msl, rpasses, _ = P.cross(name, store_row, tmp)
        finally:
            P.SPIRV = saved
        if msl is None:
            raise RuntimeError("spirv-cross failed")
        names = [p["pass"] for p in rpasses]
        new, _, _ = MOP.privatize(msl)
        if new is not None:
            msl = new
            names.append(MOP.PASS)
        out, info = MP.apply(msl, [p for p in passes if p in MP.PASSES])
        return out, names + [p for p in passes if p in MP.PASSES and out != msl]
    msl, applied, rp = drawidx.row_msl(spv_path, name, stage, store_row, passes, tmp, meta=meta)
    return msl, rp + applied


def compile_lib(msl, work, tmp, variants=None):
    variants = variants or {}
    key = hashlib.sha256((VERSION + "\n" + msl + "".join("\n%s\n%s" % (c, variants[c]["text"]) for c in sorted(variants))).encode()).hexdigest()
    d = os.path.join(work, "cas", key[:2])
    os.makedirs(d, exist_ok=True)
    lib = os.path.join(d, key + ".metallib")
    if not os.path.exists(lib):
        RW.compile_msl(msl, lib, tmp, [variants[c]["air"] for c in sorted(variants)])
        with gzip.open(lib[:-9] + ".metal.gz", "wb", compresslevel=1) as g:
            g.write(msl.encode())
    return key, lib


def rebuild(name, ri, spv, ctl_spv, tmp, di=None, audit=False):
    """The row's recipe on one SPIR-V: the same code with and without the draw-index flag (di: the flagged translation's
    meta, None for the no-flag audit). The prepare options come from the CAS record of the row the layer uses, else
    from the store row's. Returns {msl, variants, names, extra, ship, opts_from, key_ok, notes}."""
    import mesh_tg_pack as P
    row = ri["row"]
    head, rows = P.manifest_rows()
    store_row = rows.get(name)
    if store_row is None:
        raise RuntimeError("not in the store")
    meta = None if os.environ.get("DRAWIDX_LEGACY_OPTS") else used_meta(ri)
    meta_ctl = None
    if meta:
        meta_ctl = dict(meta, passes=[p for p in meta.get("passes", []) if p["pass"] != "output_variants"])
    passes = [p for p in row[8].split(",") if p in MSL_PASSES]
    if "sstruct-x86_64" in ri["manifest"]:
        passes = ["chain_segments_all" if p == "chain_segments" else p for p in passes]
    ship = shipped_msl(ri)
    corpus = ctl_spv or os.path.join(drawidx_corpus(), name + ".spv")
    used = used_meta(ri)
    if audit and ship is None and used and row[2] != "ms":
        import msl_instrument as MI
        want = meta_ctl or dict(MI.cas_meta(store_row, row[2]) or {})
        want = dict(want, passes=[p for p in want.get("passes", []) if p["pass"] != "output_variants"])
        return {"msl": None, "variants": {}, "names": [], "extra": [], "ship": None, "opts_from": "row" if meta else "store",
                "key_ok": key_matches(spv, corpus, row[2], want, used), "notes": []}
    ctl, _ = row_text(corpus, name, ri, store_row, passes, tmp, meta_ctl)
    import wired2_passes as W
    extra = None
    for combo in ([], ["hash_noinline"], ["hash_noinline", "int_helpers_noinline"], ["int_helpers_noinline"]):
        t = ctl
        for wp in combo:
            t, _ = W.PASSES[wp](t)
        if ship is None or t == ship:
            extra = combo
            break
    if extra is None:
        raise StopIteration("recipe_mismatch")
    if di is not None and di["kept"] == 0 and "hash_memo" in passes:
        passes = [p for p in passes if p != "hash_memo"]
    variants = source_variants(ri)

    def post(t):
        for wp in extra:
            t, _ = W.PASSES[wp](t)
        return t

    if variants:
        msl, applied, rp = drawidx.row_msl(spv, name, store_row[2], store_row, passes, tmp, variants, corpus, post, meta)
        names = rp + applied
        if sorted(variants) != sorted(source_variants(ri)):
            raise RuntimeError("output variants %s of the source row not all rebuilt" % sorted(source_variants(ri)))
    else:
        msl, names = row_text(spv, name, ri, store_row, passes, tmp, meta_ctl)
    msl = post(msl)
    out = {"msl": msl, "variants": variants, "names": names + list(extra), "extra": extra, "ship": ship,
           "opts_from": "row" if meta else "store", "key_ok": None, "notes": []}
    return out


def key_matches(spv, corpus, stage, meta_ctl, meta):
    """The row's own CAS key recomputed from the options the recipe uses (rows with no kept MSL text)."""
    if open(spv, "rb").read() != open(corpus, "rb").read():
        return None
    opts = RW.opts_of(meta_ctl)
    opts.pop("declared_output_variants", None)
    raw = open(spv, "rb").read()
    words = list(struct.unpack("<%dI" % (len(raw) // 4), raw))
    import shaderc_msl as R
    w, passes, extra = R.prepare(words, stage, opts)
    for d in (RW.SPIRV, os.path.dirname(spv)):
        if R.cache_key(raw, R.translator_id(d), passes, extra) == meta["key"]:
            return True
    return False


def one(job, work):
    name, ri, tr = job["name"], job["row_info"], job["tr"]
    done = os.path.join(work, "done", hashlib.sha256(name.encode()).hexdigest()[:24] + ".json")
    if os.path.exists(done):
        return json.load(open(done))
    r = {"name": name, "stage": ri["row"][2], "manifest": os.path.relpath(ri["manifest"], PORT), "di": tr.get("meta")}
    tmp = os.path.join(work, "tmp", str(os.getpid()))
    t0 = time.monotonic()
    try:
        row = ri["row"]
        di = tr.get("meta")
        if ri["row"][2] in SKIP_STAGES:
            r["status"] = "stage_" + ri["row"][2]
            raise StopIteration
        if not tr.get("ok"):
            raise RuntimeError("translation failed")
        if not di or di.get("hash") is None:
            r["status"] = "no_slots"
            raise StopIteration
        if "msl-overrides" in ri["manifest"]:
            r["status"] = "msl_override"
            raise StopIteration
        if len(row) > 10 and row[10] not in ("-", "hw", ""):
            r["status"] = "route_" + row[10]
            raise StopIteration
        try:
            b = rebuild(name, ri, tr["spv"], job.get("ctl_spv"), tmp, di)
        except StopIteration:
            r["status"] = "recipe_mismatch"
            raise
        key, lib = compile_lib(b["msl"], work, tmp, b["variants"])
        for v in b["variants"].values():
            os.remove(v["air"])
        r.update(status="ok", key=key, metallib=lib, passes=b["names"] + ["draw_index"], checked=b["ship"] is not None)
    except StopIteration:
        pass
    except Exception as e:
        r.update(status="failed", error=str(e)[:300])
    r["s"] = round(time.monotonic() - t0, 1)
    os.makedirs(os.path.dirname(done), exist_ok=True)
    json.dump(r, open(done, "w"))
    return r


def used_meta(ri):
    lib = os.path.normpath(os.path.join(ri["root"], ri["row"][4]))
    return json.load(open(lib[:-9] + ".json")) if os.path.exists(lib[:-9] + ".json") else None


_FIRST = {}


def first_match(name):
    """The first default overlay (default_overlays.txt order, then the main store) with a row for name."""
    if not _FIRST:
        for ov in [os.path.join(PORT, o) for o in RW.DEFAULT_OVERLAYS] + [RW.MAIN]:
            if not os.path.exists(ov):
                continue
            for line in open(ov):
                if (line.startswith("#") and "\t" not in line) or not line.strip():
                    continue
                f = line.rstrip("\n").split("\t")
                _FIRST.setdefault(f[0], (ov, f))
    return _FIRST.get(name, (None, None))


def audit_one(job, work):
    """The row rebuilt with no --draw-index (the fork's no-flag SPIR-V, the tool's recipe) against the row the layer uses."""
    name, ri, nf = job["name"], job["row_info"], job["nf"]
    r = {"name": name, "stage": ri["row"][2], "manifest": os.path.relpath(ri["manifest"], PORT), "diffs": []}
    tmp = os.path.join(work, "tmp", str(os.getpid()))
    d = r["diffs"]
    try:
        mf, row = first_match(name)
        if mf != ri["manifest"] or row != ri["row"]:
            d.append("source_row")
        corpus = os.path.join(drawidx_corpus(), name + ".spv")
        flags = fork_flags(ri)
        if not nf.get("ok"):
            raise RuntimeError("no-flag translation failed")
        if not flags and open(nf["spv"], "rb").read() != open(corpus, "rb").read():
            d.append("toolchain_spirv")
        meta = used_meta(ri)
        deep = int(os.environ.get("DRAWIDX_AUDIT_DEEP", "1"))
        if (job.get("built") and not flags and not d and shipped_msl(ri) is not None and ri["row"][2] != "ms" and
                int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) % deep):
            r["shallow"] = "spv identical, recipe checked against the kept MSL when the row was built"
            r["status"] = "same"
            return r
        try:
            b = rebuild(name, ri, nf["spv"], job.get("ctl_spv"), tmp, None, audit=True)
        except StopIteration:
            d.append("recipe_mismatch")
            b = None
        if b:
            r["passes"] = b["names"]
            if b["ship"] is not None and b["msl"] != b["ship"]:
                d.append("msl")
            r["opts_from"] = b["opts_from"]
            if b["key_ok"] is False:
                d.append("key")
            for k in b["notes"]:
                d.append(k)
    except Exception as e:
        d.append("failed")
        r["error"] = str(e)[:300]
    r["status"] = "same" if not d else "diff"
    return r


def drawidx_corpus():
    import port_defaults as PD
    return PD.spirv_dir()


def build(work, jobs_n):
    p = json.load(open(os.path.join(work, "plan.json")))
    names = {}
    for n, ri in p["rows"].items():
        if ri["row"][2] in ("ms", "ps", "cs", "vs"):
            names[n] = ri
    tr_path = os.path.join(work, "translated.json")
    tr = json.load(open(tr_path)) if os.path.exists(tr_path) else {}
    todo = {n: fork_flags(ri) for n, ri in names.items() if n not in tr}
    if todo:
        t0 = time.monotonic()
        tr.update(translate(work, todo, jobs_n))
        ctl = translate(work, {n: f for n, f in todo.items() if f}, jobs_n, draw=False)
        for n, c in ctl.items():
            tr[n]["ctl_spv"] = c["spv"] if c.get("ok") else None
        json.dump(tr, open(tr_path, "w"))
        print("translated %d in %.0f s" % (len(todo), time.monotonic() - t0), flush=True)
    t0 = time.monotonic()
    out = []
    with open(os.path.join(work, "build.jsonl"), "a") as log, ProcessPoolExecutor(jobs_n) as ex:
        futs = [ex.submit(one, {"name": n, "row_info": ri, "tr": tr.get(n, {}), "ctl_spv": tr.get(n, {}).get("ctl_spv")}, work)
                for n, ri in sorted(names.items())]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            out.append(r)
            log.write(json.dumps(r) + "\n")
            log.flush()
            if i % 25 == 0 or i == len(futs):
                el = time.monotonic() - t0
                by = {}
                for x in out:
                    by[x["status"]] = by.get(x["status"], 0) + 1
                print("%d/%d in %.0f s; %s" % (i, len(futs), el, by), flush=True)
    shutil.rmtree(os.path.join(work, "spv"), ignore_errors=True)
    shutil.rmtree(os.path.join(work, "tmp"), ignore_errors=True)
    return out


def audit(work, jobs_n, only=None, tag="audit"):
    """Every rebuilt row (done status ok) rebuilt with no --draw-index and diffed with the row the layer uses.
    WORK/audit/rows.jsonl; prints the groups."""
    p = json.load(open(os.path.join(work, "plan.json")))
    adir = os.path.join(work, tag)
    os.makedirs(adir, exist_ok=True)
    names, built = {}, set()
    for f in sorted(os.listdir(os.path.join(work, "done"))):
        r = json.load(open(os.path.join(work, "done", f)))
        if r["status"] in ("ok", "recipe_mismatch") and (only is None or r["name"] in only):
            names[r["name"]] = p["rows"][r["name"]]
            if r["status"] == "ok":
                built.add(r["name"])
    tr_path = os.path.join(adir, "translated.json")
    tr = json.load(open(tr_path)) if os.path.exists(tr_path) else {}
    todo = {n: fork_flags(ri) for n, ri in names.items() if n not in tr}
    if todo:
        t0 = time.monotonic()
        tr.update(translate(adir, todo, jobs_n, draw=False))
        json.dump(tr, open(tr_path, "w"))
        print("translated %d without the flag in %.0f s" % (len(todo), time.monotonic() - t0), flush=True)
    out = []
    with open(os.path.join(adir, "rows.jsonl"), "w") as log, ProcessPoolExecutor(jobs_n) as ex:
        futs = [ex.submit(audit_one, {"name": n, "row_info": ri, "nf": tr.get(n, {}), "built": n in built, "ctl_spv": tr.get(n, {}).get("spv") if fork_flags(ri) else None}, adir)
                for n, ri in sorted(names.items())]
        for f in as_completed(futs):
            r = f.result()
            out.append(r)
            log.write(json.dumps(r) + "\n")
            log.flush()
    shutil.rmtree(os.path.join(adir, "tmp"), ignore_errors=True)
    groups = {}
    for r in out:
        groups.setdefault((r["stage"], r["manifest"].split("/")[1], ",".join(sorted(r["diffs"])) or "same"), []).append(r["name"])
    for k, v in sorted(groups.items()):
        print("%5d  %s  %s  e.g. %s" % (len(v), "/".join(k[:2]), k[2], v[0]))
    print("rows %d, differing %d" % (len(out), sum(1 for r in out if r["diffs"])))
    return out


def overlay(work):
    import mesh_tg_pack as P
    p = json.load(open(os.path.join(work, "plan.json")))
    rows = []
    stats = {}
    table = []
    stale = []
    for f in sorted(os.listdir(os.path.join(work, "done"))):
        r = json.load(open(os.path.join(work, "done", f)))
        st = stats.setdefault(r["stage"], {"shaders": 0, "with_slots": 0, "ok": 0, "sites": 0, "kept": 0,
                                           "slots": 0, "classes": {}, "image_ops": 0, "status": {}})
        st["shaders"] += 1
        st["status"][r["status"]] = st["status"].get(r["status"], 0) + 1
        di = r.get("di") or {}
        st["sites_all"] = st.get("sites_all", 0) + di.get("sites", 0)
        st["kept_all"] = st.get("kept_all", 0) + di.get("kept", 0)
        if di.get("slots"):
            st["with_slots"] += 1
        if r["status"] != "ok":
            continue
        ri = p["rows"][r["name"]]
        mf, now = first_match(r["name"])
        if mf is None or os.path.normpath(mf) != os.path.normpath(ri["manifest"]) or now != ri["row"]:
            st["status"]["stale_source"] = st["status"].get("stale_source", 0) + 1
            stale.append(r["name"])
            continue
        st["ok"] += 1
        st["sites"] += di["sites"]
        st["kept"] += di["kept"]
        st["slots"] += len(di["slots"])
        for c in di.get("classes", []):
            st["classes"][c] = st["classes"].get(c, 0) + 1
        row = list(ri["row"])
        row[1] = hashlib.sha256(("drawidx:" + r["key"]).encode()).hexdigest()
        row[4] = os.path.relpath(r["metallib"], P.STORE_ROOT)
        row[8] = ",".join(r["passes"])
        rows.append("\t".join(row) + "\n")
        table.append(drawidx.table_line(r["name"], di))
    rel_root = os.path.relpath(P.STORE_ROOT, work)
    with open(os.path.join(work, "overlay.tsv"), "w") as f:
        for head in open(RW.MAIN).readlines()[:2]:
            if head.startswith("#"):
                f.write(re.sub(r"root=\S+", "root=" + rel_root, head))
        f.writelines(rows)
    with open(os.path.join(work, "drawidx.tsv"), "w") as f:
        f.writelines(table)
    lines = ["overlay %s\n" % os.path.abspath(os.path.join(work, "overlay.tsv"))]
    if os.path.isdir(os.path.join(work, "arch")):
        lines.append("tier %s\n" % os.path.abspath(os.path.join(work, "arch")))
    for line in open(p["defaults"]):
        if line.strip() and not line.startswith("#"):
            k, v = line.split()
            lines.append("%s %s\n" % (k, v))
    open(os.path.join(work, "defaults-drawidx.txt"), "w").writelines(lines)
    json.dump(stats, open(os.path.join(work, "report.json"), "w"), indent=1)
    print(json.dumps(stats, indent=1))
    print("rows %d -> %s; table %s" % (len(rows), os.path.join(work, "overlay.tsv"), os.path.join(work, "drawidx.tsv")))
    if stale:
        print("%d rows left out: the layer's first match for them is no longer the row they were built from, e.g. %s"
              % (len(stale), stale[0]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("plan", "build", "overlay", "manifest", "audit"))
    ap.add_argument("work")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--names-from", nargs="*", default=[])
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--extra-flags", default="", help="build: more translator-fork flags for the --draw-index translation (the recipe check still runs on the row's own flags)")
    ap.add_argument("--legacy-opts", action="store_true", help="audit: the previous recipe (prepare options from the store row)")
    ap.add_argument("--deep", type=int, default=1, help="audit: rebuild 1 in N rows that keep MSL text (others: spv identity only)")
    ap.add_argument("--only", default="", help="audit: comma-separated shader names")
    ap.add_argument("--by-stage", default="", help="ps=70,cs=60,ms=50,vs=20: a random sample of shaders by stage")
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    if a.cmd == "plan":
        RW.plan(work, a.limit, a.sample, a.names_from)
        p = json.load(open(os.path.join(work, "plan.json")))
        if a.sample or a.limit:
            keep = {n for j in p["jobs"] for n in j["names"]}
            p["rows"] = {n: v for n, v in p["rows"].items() if n in keep}
            json.dump(p, open(os.path.join(work, "plan.json"), "w"))
        elif a.by_stage:
            import random
            rng = random.Random(26)
            keep = set()
            for kv in a.by_stage.split(","):
                st, k = kv.split("=")
                pool = sorted(n for n, v in p["rows"].items() if v["row"][2] == st)
                keep |= set(rng.sample(pool, min(int(k), len(pool))))
            p["rows"] = {n: v for n, v in p["rows"].items() if n in keep}
            json.dump(p, open(os.path.join(work, "plan.json"), "w"))
        print("shaders to rebuild: %d" % len(p["rows"]))
    elif a.cmd == "build":
        EXTRA_FLAGS[:] = a.extra_flags.split()
        build(work, a.jobs)
    elif a.cmd == "audit":
        if a.legacy_opts:
            os.environ["DRAWIDX_LEGACY_OPTS"] = "1"
        os.environ["DRAWIDX_AUDIT_DEEP"] = str(a.deep)
        audit(work, a.jobs, set(a.only.split(",")) if a.only else None, "audit-legacy" if a.legacy_opts else "audit")
    elif a.cmd == "overlay":
        overlay(work)
    else:
        RW.manifest(work)


if __name__ == "__main__":
    main()
