#!/usr/bin/env python3
"""The Metal store's descriptor-table lookups from bare FNV-1a to fnv1a_fmix32 (portable/src/descriptor_table.h), for
every library a world run loads, as one overlay placed first.

  rehash_world.py plan WORK [--limit N] [--sample N] [--names-from PCACHE_MANIFEST ...] [--msl-from DIR ...]
                                                       resolve the shaders of the default tiers' pipelines (and of the
                                                       pcache manifests named) through the default overlay list; a
                                                       library with no MSL beside it takes its <key>.metal.gz from
                                                       DIR/cas/<key[:2]>/ (mesh_tg_pack.py's OUT: its libraries are
                                                       named by the hash of the MSL they hold)
  rehash_world.py build WORK [--jobs J]                one job per library (resumable: a finished job is skipped)
  rehash_world.py variants WORK                        give libraries of an older WORK their output-type entries
  rehash_world.py overlay WORK                         WORK/overlay.tsv (rows whose libraries changed) + WORK/report.json
  rehash_world.py manifest WORK                        WORK/prebuild.manifest.txt + WORK/catalog.tsv for prepare_shaders
  rehash_world.py coverage WORK PCACHE_MANIFEST ...    shaders those runs used that the rebuild does not cover
  rehash_world.py probetest WORK [--keys N] [--spirv-sample N]  the CPU table (descriptor_table.h, fnv1a_fmix32) against every
                                                       distinct lookup function of WORK's rebuilt MSL, run as Python

The overlay and tier lists are the defaults manifest's (d3d12_metal/tools/default_overlays.txt, or GTA6RT_METAL_DEFAULTS);
its fmix32-* lines are not read here.

A library's MSL comes from its sibling <key>.metal.gz / <key>.msl (the overlays keep the text they compiled), else it
is rebuilt from the corpus SPIR-V with shaderc_msl.compile_one and the options its result row records (the row's own
key is recomputed first: a mismatch fails the job). shaderc_msl.hash_fmix32 then wraps every 8-word FNV expression; a
library with no lookup keeps its metallib; a pixel library whose metallib has output-type entries (main0_ofu, main0_ou)
is rebuilt from its store row's SPIR-V recipe with every entry (the kept text for main0, its line edits carried over).Sources this cannot read fail the job loudly (report.json lists them).
Use: "fmix32-overlay WORK/overlay.tsv" and "fmix32-tier WORK/arch" in the defaults manifest (the table then hashes with
fnv1a_fmix32 and on-demand builds get SHADERC_HASH_KIND); or by hand GTA6RT_METAL_TABLE_HASH=fnv1a_fmix32,
GTA6RT_METAL_SHADER_OVERLAY=WORK/overlay.tsv:<default list>, GTA6RT_METAL_ARCHIVE_TIERS=WORK/arch:<default tiers>.
"""
import argparse
import difflib
import gzip
import hashlib
import json
import os
import re
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

PORT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(PORT)
sys.path.insert(0, os.path.join(PORT, "shaderc_msl", "tools"))
import shaderc_msl as R  # noqa: E402
import port_defaults as PD  # noqa: E402

TIER = os.path.join(PORT, "build", "pc7", "arch-world", "pcache-tier.txt")
MAIN = os.path.join(PORT, "build", "shaderc_msl", "runs", "main", "manifest.tsv")
SPIRV = PD.spirv_dir()
DEFAULTS = os.environ.get("GTA6RT_METAL_DEFAULTS") or os.path.join(PORT, "d3d12_metal", "tools", "default_overlays.txt")


def read_defaults(path=DEFAULTS):
    """{"overlay": [...], "tier": [...], "fmix32-overlay": [...], "fmix32-tier": [...]}, paths as written (relative to
    the port root unless absolute), in order. Fails loudly on a line it does not know."""
    out = {"overlay": [], "tier": [], "fmix32-overlay": [], "fmix32-tier": []}
    if path == "off":
        return out
    for n, line in enumerate(open(path), 1):
        f = line.split()
        if not f or f[0].startswith("#"):
            continue
        if len(f) != 2 or f[0] not in out:
            raise SystemExit("%s:%d: bad line %r" % (path, n, line.rstrip("\n")))
        out[f[0]].append(f[1])
    return out


DEFAULT_OVERLAYS = read_defaults()["overlay"]
DEFAULT_TIERS = read_defaults()["tier"]


def tier_manifests():
    """The pcache-tier.txt of every default tier that has one (the world tier first when listed)."""
    out = []
    for t in DEFAULT_TIERS:
        p = os.path.join(PORT, t, "pcache-tier.txt")
        if os.path.exists(p):
            out.append(p)
    return out or [TIER]
LIB_COLS = (4, 11, 12, 18, 19)
KNOWN_PASSES = {"split_bindings", "x_buf_device", "dual_source", "output_variants", "lower_vertex_lane",
                "vertex_for_tessellation", "drop_outputs", "shrink_lds", "noinline_hot_helpers", "merge_typed_reads",
                "loop_cap", "soft_f64", "argbuf_raster_order_strip", "cull_distance_local", "trim_outputs",
                "pack_mesh_struct"}


FNV_WORD = 0x811C9DC5
MSL_DIRS = []


def sibling(lib, ext):
    """The file with the library's name and EXT: beside it, else in an --msl-from directory's cas."""
    stem = lib[:-9] if lib.endswith(".metallib") else lib
    cands = [stem + ext] + [os.path.join(d, "cas", os.path.basename(os.path.dirname(stem)), os.path.basename(stem) + ext)
                            for d in MSL_DIRS]
    return next((c for c in cands if os.path.exists(c)), None)


def load_msl_dirs(work):
    p = os.path.join(work, "plan.json")
    if os.path.exists(p):
        MSL_DIRS[:] = json.load(open(p)).get("msl_dirs", [])


def read_text(lib, kind):
    if kind == "msl":
        return open(sibling(lib, ".msl")).read()
    return gzip.open(sibling(lib, ".metal.gz"), "rt").read()


def spv_of(meta, names):
    for n in names:
        p = os.path.join(SPIRV, n + ".spv")
        if os.path.exists(p):
            return p
    return os.path.join(SPIRV, meta["spv"])


def lookup_count(lib, names):
    """Cheap: FNV basis sites in the MSL, or 1/0 for its presence in the corpus SPIR-V."""
    stem, kind = lib[:-9], source_kind(lib)
    if kind in ("msl", "metal.gz"):
        return read_text(lib, kind).count(R.FNV_BASIS)
    if kind == "spirv":
        meta = json.load(open(stem + ".json"))
        raw = open(spv_of(meta, names), "rb").read()
        return int(FNV_WORD in R.spv.struct.unpack("<%dI" % (len(raw) // 4), raw))
    return -1


def count(work):
    p = json.load(open(os.path.join(work, "plan.json")))
    by = {}
    for j in p["jobs"]:
        k = source_kind(j["lib"])
        n = lookup_count(j["lib"], j["names"])
        e = by.setdefault(k, {"libraries": 0, "with_lookups": 0})
        e["libraries"] += 1
        e["with_lookups"] += int(n > 0)
    json.dump(by, open(os.path.join(work, "count.json"), "w"), indent=1)
    print(json.dumps(by))


def dec(t):
    return re.sub(r"~([0-9a-f]{2})", lambda m: chr(int(m.group(1), 16)), t)


def manifest_root(path):
    with open(path) as f:
        head = f.readline()
    m = re.search(r"root=(\S+)", head)
    return os.path.normpath(os.path.join(os.path.dirname(path), m.group(1) if m else "."))


def tier_names(sources=None):
    names = set()
    for src in sources or [TIER]:
        for line in open(src):
            if line.startswith("#"):
                continue
            for m in re.finditer(r"\b(?:vs|ps|ms|cs|os)=([^ @\t]+)@", line):
                names.add(dec(m.group(1)))
    return names


def plan(work, limit, sample, names_from=(), stamp=False, msl_from=()):
    os.makedirs(work, exist_ok=True)
    MSL_DIRS[:] = [os.path.abspath(d) for d in msl_from]
    sources = tier_manifests() + [os.path.abspath(p) for p in names_from]
    names = tier_names(sources)
    won, jobs = {}, {}
    for ov in [os.path.join(PORT, o) for o in DEFAULT_OVERLAYS] + [MAIN]:
        if not os.path.exists(ov):
            continue
        root = manifest_root(ov)
        for line in open(ov):
            if (line.startswith("#") and "\t" not in line) or not line.strip():
                continue
            f = line.rstrip("\n").split("\t")
            if f[0] not in names or f[0] in won:
                continue
            won[f[0]] = {"manifest": ov, "root": root, "row": f}
            for c in LIB_COLS:
                if c < len(f) and f[c] not in ("-", ""):
                    lib = os.path.normpath(os.path.join(root, f[c]))
                    jobs.setdefault(lib, {"lib": lib, "stage": f[2], "names": []})["names"].append(f[0])
    missing = sorted(names - set(won))
    order = sorted(jobs)
    if sample:
        by_kind = {}
        for lib in order:
            by_kind.setdefault(source_kind(lib), []).append(lib)
        picked = []
        while len(picked) < sample and any(by_kind.values()):
            for k in sorted(by_kind):
                if by_kind[k] and len(picked) < sample:
                    picked.append(by_kind[k].pop(len(by_kind[k]) // 2))
        order = picked
    elif limit:
        order = order[:limit]
    p = {"names": len(names), "resolved": len(won), "unresolved": missing, "rows": won,
         "jobs": [jobs[l] for l in order], "created": time.time(), "sources": sources,
         "overlays": DEFAULT_OVERLAYS, "defaults": DEFAULTS, "stamp": stamp, "msl_dirs": list(MSL_DIRS)}
    json.dump(p, open(os.path.join(work, "plan.json"), "w"))
    kinds = {}
    for j in p["jobs"]:
        kinds[source_kind(j["lib"])] = kinds.get(source_kind(j["lib"]), 0) + 1
    print("names %d, resolved %d, unresolved %d; libraries %d by source %s" % (len(names), len(won), len(missing),
                                                                               len(p["jobs"]), kinds))


def source_kind(lib):
    stem = lib[:-9] if lib.endswith(".metallib") else lib
    if sibling(lib, ".msl"):
        return "msl"
    if sibling(lib, ".metal.gz"):
        return "metal.gz"
    if os.path.exists(stem + ".json"):
        return "spirv"
    return "none"


def opts_of(r):
    opts = {"declared_output_variants": False}
    for p in r.get("passes", []):
        k = p["pass"]
        if k not in KNOWN_PASSES:
            raise RuntimeError("pass %s is not rebuilt by this tool" % k)
        if k == "x_buf_device":
            opts["x_buf_device"] = True
        elif k == "dual_source":
            opts["dual_source"] = True
        elif k == "output_variants":
            opts["output_variants"] = list(p["codes"])
        elif k == "lower_vertex_lane":
            opts["vs_route"] = "lane"
        elif k == "vertex_for_tessellation":
            opts["vs_route"] = "kernel"
        elif k == "drop_outputs":
            opts["drop_outputs"] = list(p["locations"])
        elif k == "shrink_lds":
            opts["shrink_lds"] = p["dwords"]
        elif k == "merge_typed_reads":
            opts["merge_typed_reads"] = True
        elif k == "loop_cap":
            opts["loop_cap"] = p["cap"]
        elif k == "trim_outputs":
            opts["trim_outputs"] = {int(a): b for a, b in p["widths"].items()}
    if r.get("object_key") or r.get("split_chunks"):
        raise RuntimeError("split mesh libraries are not rebuilt by this tool")
    return opts


def compile_msl(text, out_lib, tmp, airs=()):
    base = os.path.join(tmp, os.path.basename(out_lib)[:-9])
    open(base + ".metal", "w").write(text)
    rc, o, e, dt = R.run([R.tool("metal"), "-std=" + R.RECIPE["std"], *R.RECIPE["metal"], base + ".metal", "-o",
                          base + ".air"], R.RECIPE["metal_timeout"])
    if rc != 0:
        raise RuntimeError("metal failed: " + ("TIMEOUT" if rc is None else (e or b"").decode("utf-8", "replace")[-600:]))
    part = out_lib + ".%d.part" % os.getpid()
    rc, o, e, dt2 = R.run([R.tool("metallib"), base + ".air", *airs, "-o", part], R.RECIPE["metal_timeout"])
    if rc != 0:
        raise RuntimeError("metallib failed")
    os.replace(part, out_lib)
    for ext in (".metal", ".air"):
        try:
            os.remove(base + ext)
        except OSError:
            pass
    return dt + dt2


VARIANT_RE = re.compile(rb"main0_o([fiu]+)")
_STORE = {}


def entry_codes(path):
    """Output-type codes of the pixel entries main0_o<code> that a metallib carries beside main0."""
    return sorted({m.decode() for m in VARIANT_RE.findall(open(path, "rb").read())})


def store_rows():
    if not _STORE:
        root = manifest_root(MAIN)
        with open(MAIN) as f:
            for line in f:
                if line.startswith("#") and "\t" not in line:
                    continue
                c = line.rstrip("\n").split("\t")
                if len(c) > 4 and c[4] not in ("-", ""):
                    _STORE[c[0]] = os.path.normpath(os.path.join(root, c[4]))
    return _STORE


def hunks(base, kept):
    sm = difflib.SequenceMatcher(None, base, kept, autojunk=False)
    return [op for op in sm.get_opcodes() if op[0] != "equal"]


def transplant(base, variant, kept, hs):
    """kept's line edits of base (hunks hs) applied to variant: each edited base range must appear in variant as the
    same lines matched contiguously; an insertion needs its base neighbour matched. Raises otherwise."""
    sm = difflib.SequenceMatcher(None, base, variant, autojunk=False)
    m = {}
    for a, b, n in sm.get_matching_blocks():
        for k in range(n):
            m[a + k] = b + k
    out = list(variant)
    edits = []
    for tag, i1, i2, j1, j2 in hs:
        if i2 > i1:
            if any(k not in m for k in range(i1, i2)) or m[i2 - 1] - m[i1] != i2 - 1 - i1:
                raise RuntimeError("hunk at main0 line %d (%s) has no single match in the variant" % (i1 + 1, tag))
            edits.append((m[i1], m[i2 - 1] + 1, kept[j1:j2]))
        elif i1 - 1 in m:
            edits.append((m[i1 - 1] + 1, m[i1 - 1] + 1, kept[j1:j2]))
        elif i1 in m:
            edits.append((m[i1], m[i1], kept[j1:j2]))
        else:
            raise RuntimeError("insertion at main0 line %d has no matched neighbour in the variant" % (i1 + 1))
    for s, e, new in sorted(edits, key=lambda x: -x[0]):
        out[s:e] = new
    return out


def rebuild_variants(r, work, tmp):
    """A pixel library whose original metallib has output-type entries (main0_o<code>): compiling the kept main0 text
    alone would lose them and Metal refuses the pipeline on integer targets. It is rebuilt with compile_one from the
    store row's SPIR-V recipe (that is where the variant entries come from): main0 = the kept text, every variant
    text = its recipe text with the kept text's line edits of the recipe's main0 carried over, all with
    fnv1a_fmix32. The rebuilt entry set must equal the original's."""
    if r.get("stamp_sites"):
        raise RuntimeError("desc_stamp is not supported for libraries with output-type entries")
    lib = r["lib"]
    stem = lib[:-9]
    kept = read_text(lib, r["source"])
    codes = entry_codes(lib)
    store = store_rows()
    slib = next((store[n] for n in r["names"] if n in store), None)
    if not slib or not os.path.exists(slib[:-9] + ".json"):
        raise RuntimeError("no store row with a recipe for " + ",".join(r["names"][:3]))
    meta = json.load(open(slib[:-9] + ".json"))
    spv_path = spv_of(meta, r["names"])
    if not os.path.exists(spv_path):
        raise RuntimeError("no corpus SPIR-V " + spv_path)
    import out_types
    ref = opts_of(meta)
    signature = out_types.dxbc_targets(R.dxbc_of(spv_path))
    if "output_variants" in ref:
        ref["output_signature"] = signature
    raw = open(spv_path, "rb").read()
    words = list(R.spv.struct.unpack("<%dI" % (len(raw) // 4), raw))
    _, passes, extra = R.prepare(words, meta["stage"], ref)
    translator = next((R.translator_id(d) for d in (SPIRV, os.path.dirname(spv_path))
                       if R.cache_key(raw, R.translator_id(d), passes, extra) == meta["key"]), None)
    if translator is None:
        raise RuntimeError("the store row's options do not give its key back")
    opts = dict(ref, output_variants=codes, output_signature=signature, hash_kind="fnv1a_fmix32", force=True,
                desc_stamp=False)
    orig = R.msl_fixups
    st = {"base": None, "hunks": None, "sites": [], "texts": []}
    kl = kept.split("\n")

    def fx(text, ps):
        t, info = orig(text, [p for p in ps if p["pass"] != "hash_fmix32"])
        cur = (t if t is not None else text).split("\n")
        if st["base"] is None:
            st["base"], st["hunks"] = cur, hunks(cur, kl)
            res = kl
        else:
            res = transplant(st["base"], cur, kl, st["hunks"])
        new, sites = R.hash_fmix32("\n".join(res))
        st["sites"].append(sites)
        st["texts"].append(new)
        info["hash_fmix32_sites"] = sites
        return new, info

    scas = os.path.join(tmp, "vcas")
    R.msl_fixups = fx
    try:
        nr = R.compile_one(spv_path, meta["stage"], scas, translator, opts, tmp=tmp)
    finally:
        R.msl_fixups = orig
    if nr.get("status") != "ok":
        raise RuntimeError("compile_one: %s %s" % (nr.get("status"), nr.get("error", "")[:300]))
    built = os.path.join(scas, nr["key"][:2], nr["key"] + ".metallib")
    got = entry_codes(built)
    if got != codes:
        raise RuntimeError("entries differ: original main0_o%s, rebuilt main0_o%s" % (codes, got))
    if not st["sites"] or min(st["sites"]) < 1 or len(set(st["sites"])) != 1:
        raise RuntimeError("fmix32 sites per entry %s" % st["sites"])
    h = hashlib.sha256("\0".join(st["texts"]).encode()).hexdigest()
    out = os.path.join(work, "cas", h[:2], h + ".metallib")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    shutil.move(built, out)
    with gzip.open(out[:-9] + ".metal.gz", "wt", compresslevel=1) as g:
        g.write(st["texts"][0])
    if r["source"] == "msl":
        open(out[:-9] + ".msl", "w").write(st["texts"][0])
    shutil.rmtree(scas, ignore_errors=True)
    r.update(sites=st["sites"][0], new_lib=out, variant_codes=codes, variant_hunks=len(st["hunks"]),
             variant_sites=st["sites"], compile_s=round(nr.get("total_s", 0), 2))


def one(job, work):
    if not MSL_DIRS:
        load_msl_dirs(work)
    lib = job["lib"]
    key = hashlib.sha256(lib.encode()).hexdigest()[:24]
    done = os.path.join(work, "done", key + ".json")
    if os.path.exists(done):
        return json.load(open(done))
    if os.environ.get("REHASH_WAIT_FOR_GAME"):
        import subprocess
        while subprocess.run(["pgrep", "-x", "gta6rt"], capture_output=True).returncode == 0:
            time.sleep(5)
    t0 = time.monotonic()
    r = {"lib": lib, "names": job["names"], "source": source_kind(lib)}
    tmp = os.path.join(work, "tmp", str(os.getpid()))
    os.makedirs(tmp, exist_ok=True)
    try:
        stem = lib[:-9]
        if r["source"] in ("msl", "metal.gz"):
            text = read_text(lib, r["source"])
            new, sites = R.hash_fmix32(text)
            if sites and job.get("stamp"):
                new, r["stamp_sites"] = R.desc_stamp(new)
            r["sites"] = sites
            if sites and entry_codes(lib):
                rebuild_variants(r, work, tmp)
            elif sites:
                h = hashlib.sha256(new.encode()).hexdigest()
                out = os.path.join(work, "cas", h[:2], h + ".metallib")
                os.makedirs(os.path.dirname(out), exist_ok=True)
                if not os.path.exists(out):
                    r["compile_s"] = round(compile_msl(new, out, tmp), 2)
                if r["source"] == "msl":
                    open(out[:-9] + ".msl", "w").write(new)
                r["new_lib"] = out
        elif r["source"] == "spirv":
            meta = json.load(open(stem + ".json"))
            spv_path = spv_of(meta, job["names"])
            if not os.path.exists(spv_path):
                raise RuntimeError("no corpus SPIR-V " + spv_path)
            opts = opts_of(meta)
            if "output_variants" in opts:
                import out_types
                opts["output_signature"] = out_types.dxbc_targets(R.dxbc_of(spv_path))
            raw = open(spv_path, "rb").read()
            words = list(R.spv.struct.unpack("<%dI" % (len(raw) // 4), raw))
            if FNV_WORD not in words:
                r.update(status="ok", sites=0, wall_s=round(time.monotonic() - t0, 2))
                os.makedirs(os.path.dirname(done), exist_ok=True)
                json.dump(r, open(done + ".tmp", "w"))
                os.replace(done + ".tmp", done)
                return r
            w, passes, extra = R.prepare(words, meta["stage"], opts)
            translator = None
            for d in (SPIRV, os.path.dirname(spv_path)):
                if R.cache_key(raw, R.translator_id(d), passes, extra) == meta["key"]:
                    translator = R.translator_id(d)
                    break
            if translator is None:
                raise RuntimeError("the recorded options do not give the row's key back")
            opts["hash_kind"] = "fnv1a_fmix32"
            opts["desc_stamp"] = bool(job.get("stamp"))
            cas = os.path.join(work, "cas")
            nr = R.compile_one(spv_path, meta["stage"], cas, translator, opts, tmp=tmp)
            if nr.get("status") != "ok":
                raise RuntimeError("compile_one: %s %s" % (nr.get("status"), nr.get("error", "")[:300]))
            r["sites"] = nr.get("hash_fmix32_sites", 0)
            r["stamp_sites"] = nr.get("desc_stamp_sites", 0)
            if r["sites"]:
                r["new_lib"] = os.path.join(cas, nr["key"][:2], nr["key"] + ".metallib")
                r["compile_s"] = round(nr.get("total_s", 0), 2)
            r["cached"] = bool(nr.get("cached"))
        else:
            raise RuntimeError("no MSL and no result row beside the metallib")
        r["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        r["status"] = "fail"
        r["error"] = str(e)[:800]
    r["wall_s"] = round(time.monotonic() - t0, 2)
    os.makedirs(os.path.dirname(done), exist_ok=True)
    if r["status"] == "ok":
        json.dump(r, open(done + ".tmp", "w"))
        os.replace(done + ".tmp", done)
    return r


def variants(work):
    """Gives the libraries of an older WORK (built before one() rebuilt output-type entries) their entries."""
    ddir = os.path.join(work, "done")
    n = bad = 0
    for f in sorted(os.listdir(ddir)):
        path = os.path.join(ddir, f)
        r = json.load(open(path))
        if not (r.get("new_lib") and r["source"] in ("msl", "metal.gz") and not r.get("variant_codes")
                and entry_codes(r["lib"])):
            continue
        tmp = os.path.join(work, "tmp", str(os.getpid()))
        os.makedirs(tmp, exist_ok=True)
        try:
            rebuild_variants(r, work, tmp)
            json.dump(r, open(path + ".tmp", "w"))
            os.replace(path + ".tmp", path)
            n += 1
        except Exception as e:  # noqa: BLE001
            bad += 1
            os.remove(path)
            print("variants: FAILED %s: %s" % (r["lib"], str(e)[:300]))
    print("variants: %d rebuilt with their output-type entries, %d failed (rerun build to report them)" % (n, bad))
    return 1 if bad else 0


def build(work, jobs_n):
    p = json.load(open(os.path.join(work, "plan.json")))
    stamp = bool(p.get("stamp"))
    t0 = time.monotonic()
    results = []
    with open(os.path.join(work, "build.jsonl"), "a") as log, ProcessPoolExecutor(jobs_n) as ex:
        futs = [ex.submit(one, dict(j, stamp=stamp), work) for j in p["jobs"]]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            results.append(r)
            log.write(json.dumps(r) + "\n")
            log.flush()
            if i % 25 == 0 or i == len(futs):
                el = time.monotonic() - t0
                print("%d/%d in %.0f s (%.1f s a library; ETA %.0f s); failed %d" %
                      (i, len(futs), el, el / i, el / i * (len(futs) - i), sum(r["status"] != "ok" for r in results)),
                      flush=True)
    return results


def overlay(work):
    p = json.load(open(os.path.join(work, "plan.json")))
    done = {}
    for f in os.listdir(os.path.join(work, "done")):
        r = json.load(open(os.path.join(work, "done", f)))
        done[r["lib"]] = r
    fails = []
    if os.path.exists(os.path.join(work, "build.jsonl")):
        for line in open(os.path.join(work, "build.jsonl")):
            r = json.loads(line)
            if r["status"] != "ok" and r["lib"] not in done:
                fails.append(r)
    store = manifest_root(MAIN)
    head = "# shaderc_msl manifest v3 root=%s\n" % os.path.relpath(store, os.path.abspath(work))
    with open(MAIN) as f:
        f.readline()
        cols = f.readline()
    lines, changed_names, not_done = [], [], []
    for name, w in p["rows"].items():
        f = list(w["row"])
        changed = False
        for c in LIB_COLS:
            if c < len(f) and f[c] not in ("-", ""):
                lib = os.path.normpath(os.path.join(w["root"], f[c]))
                r = done.get(lib)
                if r is None:
                    not_done.append(lib)
                    continue
                if r.get("new_lib"):
                    f[c] = os.path.relpath(os.path.abspath(r["new_lib"]), store)
                    changed = True
                else:
                    f[c] = os.path.relpath(lib, store)
        if changed:
            f[1] = hashlib.sha256((("fmix32+stamp:" if p.get("stamp") else "fmix32:") + f[1]).encode()).hexdigest()
            lines.append("\t".join(f) + "\n")
            changed_names.append(name)
    with open(os.path.join(work, "overlay.tsv"), "w") as o:
        o.write(head)
        o.write(cols)
        o.writelines(sorted(lines))
    rep = {"rows_changed": len(changed_names), "rows": len(p["rows"]), "libraries_done": len(done),
           "libraries_not_done": len(set(not_done)), "failed": [{k: r.get(k) for k in ("lib", "error")} for r in fails],
           "unresolved_names": p["unresolved"][:50], "unresolved": len(p["unresolved"]),
           "stamp": bool(p.get("stamp")), "sites": sum(r.get("sites", 0) for r in done.values()),
           "stamp_sites": sum(r.get("stamp_sites", 0) for r in done.values()),
           "libraries_with_sites": sum(1 for r in done.values() if r.get("sites"))}
    json.dump(rep, open(os.path.join(work, "report.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("failed", "unresolved_names")}))
    return rep


def prebuild_manifest(out, overlay_path, sources):
    """The pcache manifest lines of SOURCES whose pipeline uses a shader OVERLAY has a row for (names may start
    with '#': a header line is one with no tab)."""
    names = set()
    for line in open(overlay_path):
        if line.strip() and not (line.startswith("#") and "\t" not in line):
            names.add(line.split("\t", 1)[0])
    head, seen, lines = [], set(), []
    for src in sources:
        for line in open(src):
            if line.startswith("#"):
                if len(head) < 2 and line not in head:
                    head.append(line)
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 5 or f[0] in seen:
                continue
            used = {dec(x.split("=", 1)[1].rsplit("@", 1)[0]) for x in f[4].split() if re.match(r"(ms|ps|vs|cs|os)=", x)}
            if used & names:
                seen.add(f[0])
                lines.append(line if line.endswith("\n") else line + "\n")
    with open(out, "w") as fo:
        fo.writelines(head + lines)
    return len(lines), len(names)


def manifest(work):
    import subprocess
    p = json.load(open(os.path.join(work, "plan.json")))
    if p.get("overlays", DEFAULT_OVERLAYS) != DEFAULT_OVERLAYS:
        raise SystemExit("the defaults manifest's overlays changed since the plan: plan again into a new WORK")
    n, rows = prebuild_manifest(os.path.join(work, "prebuild.manifest.txt"), os.path.join(work, "overlay.tsv"),
                                p.get("sources", [TIER]))
    print("prebuild manifest: %d pipelines for %d rows" % (n, rows))
    ovs = [os.path.join(PORT, o) for o in reversed(DEFAULT_OVERLAYS) if os.path.exists(os.path.join(PORT, o))]
    cmd = [sys.executable, "-I", os.path.join(PORT, "d3d12_metal", "cache", "tools", "catalog_merge.py"), "--base", MAIN]
    for o in ovs + [os.path.join(work, "overlay.tsv")]:
        cmd += ["--overlay", o]
    subprocess.run(cmd + ["--out", os.path.join(work, "catalog.tsv")], check=True)


def coverage(work, manifests):
    """Shaders the pcache MANIFESTS used whose winning row has a library with lookups the rebuild did not cover:
    with fnv1a_fmix32 they would probe the table with the wrong hash."""
    p = json.load(open(os.path.join(work, "plan.json")))
    covered = set(p["rows"])
    used = tier_names([os.path.abspath(m) for m in manifests])
    miss = sorted(used - covered)
    bad = []
    for name in miss:
        for ov in [os.path.join(PORT, o) for o in DEFAULT_OVERLAYS] + [MAIN]:
            if not os.path.exists(ov):
                continue
            root = manifest_root(ov)
            hit = None
            for line in open(ov):
                if line.startswith(name + "\t"):
                    hit = line.rstrip("\n").split("\t")
                    break
            if hit is None:
                continue
            for c in LIB_COLS:
                if c < len(hit) and hit[c] not in ("-", ""):
                    lib = os.path.normpath(os.path.join(root, hit[c]))
                    if lookup_count(lib, [name]) != 0:
                        bad.append(name)
                        break
            break
    print(json.dumps({"used": len(used), "not_in_plan": len(miss), "not_in_plan_with_lookups": len(bad)}))
    for n in bad[:40]:
        print("  " + n)
    return 1 if bad else 0


PROBE_CPP = r"""
#include "descriptor_table.h"
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
// argv: keys seed out. Inserts keys of three shapes (random T#s, S#s with an all-ones tail, T#s that differ only in a
// high nibble of word 0), erases a tenth, then writes the GPU buffer and every key with the index lookup() gives.
int main(int argc, char** argv) {
    const int n = std::atoi(argv[1]);
    std::mt19937 rng(std::atoi(argv[2]));
    leonida::DescriptorTable t(16, leonida::DescriptorHashKind::fnv1a_fmix32);
    std::vector<std::array<std::uint32_t, 8>> keys;
    std::uint32_t base[8];
    for (auto& w : base) w = rng();
    for (int i = 0; i < n; ++i) {
        std::array<std::uint32_t, 8> k;
        for (auto& w : k) w = rng();
        if (i % 3 == 1) k[4] = k[5] = k[6] = k[7] = 0xffffffffu;
        if (i % 3 == 2) {
            for (int j = 0; j < 8; ++j) k[j] = base[j];
            k[0] = (base[0] & 0x0fffffffu) | (std::uint32_t(i % 16) << 28);
            k[1] = base[1] + std::uint32_t(i / 16);
        }
        keys.push_back(k);
        t.insert(k.data(), std::uint32_t(i + 1));
    }
    for (int i = 0; i < n; i += 10) t.erase(keys[i].data());
    for (int i = 0; i < n / 4; ++i) {
        std::array<std::uint32_t, 8> k;
        for (auto& w : k) w = rng();
        keys.push_back(k);
    }
    std::vector<std::uint8_t> buf(t.size_bytes());
    t.write_to_buffer(buf.data());
    FILE* f = std::fopen(argv[3], "wb");
    const std::uint32_t nk = std::uint32_t(keys.size()), words = std::uint32_t(buf.size() / 4);
    std::fwrite(&nk, 4, 1, f);
    std::fwrite(&words, 4, 1, f);
    for (const auto& k : keys) {
        std::fwrite(k.data(), 4, 8, f);
        const std::uint32_t idx = t.lookup(k.data());
        std::fwrite(&idx, 4, 1, f);
    }
    std::fwrite(buf.data(), 1, buf.size(), f);
    std::fclose(f);
    return 0;
}
"""


class U32(int):
    """uint arithmetic of MSL: every result mod 2^32."""
    def __new__(cls, v):
        return int.__new__(cls, int(v) & 0xFFFFFFFF)

    def _op(f):
        return lambda a, b: U32(f(int(a), int(b)))
    __add__ = __radd__ = _op(lambda a, b: a + b)
    __sub__ = _op(lambda a, b: a - b)
    __rsub__ = _op(lambda a, b: b - a)
    __mul__ = __rmul__ = _op(lambda a, b: a * b)
    __xor__ = __rxor__ = _op(lambda a, b: a ^ b)
    __and__ = __rand__ = _op(lambda a, b: a & b)
    __or__ = __ror__ = _op(lambda a, b: a | b)
    __rshift__ = _op(lambda a, b: a >> (b & 31))
    __lshift__ = _op(lambda a, b: a << (b & 31))
    __floordiv__ = _op(lambda a, b: a // b)


class MslTable:
    def __init__(self, words):
        self._m0 = words


def msl_fmix32(h):
    """shaderc_msl's spvDescriptorFmix32, line by line."""
    h = U32(h)
    h ^= h >> U32(16)
    h *= U32(0x85EBCA6B)
    h ^= h >> U32(13)
    h *= U32(0xC2B2AE35)
    h ^= h >> U32(16)
    return h


def msl_lookup_to_python(fn_text):
    """One lookup function of the translated MSL (8 key words and the table in, the index out) as a Python function.
    Handles exactly the statement forms spirv-cross writes for it; anything else raises (the shape changed)."""
    lines = fn_text.strip("\n").split("\n")
    m = re.match(r"uint (\w+)\(((?:uint \w+, ){8})(?:const )?device \w+& (\w+)\)$", lines[0])
    if not m or lines[1] != "{" or lines[-1] != "}":
        raise ValueError("not a lookup function: " + lines[0][:120])
    args = re.findall(r"uint (\w+)", m.group(2)) + [m.group(3)]

    def expr(e):
        e = re.sub(r"\b(\d+)u\b", r"U32(\1)", e)
        e = e.replace("&&", " and ").replace("||", " or ").replace("true", "True").replace("false", "False")
        if re.search(r"[?:!]|\+\+|--|\bulong\b|\bint\b|/", e.replace("!=", "")):
            raise ValueError("expression form not modelled: " + e[:120])
        return e

    out, depth, pending = ["def f(%s):" % ", ".join(args)], 1, None
    for raw in lines[2:-1]:
        t = raw.strip()
        if t == "{":
            if pending is None:
                raise ValueError("a block with no head")
            out.append("    " * depth + pending)
            depth, pending = depth + 1, None
            continue
        if pending is not None:
            raise ValueError("a head with no block: " + pending)
        if t == "}":
            depth -= 1
            continue
        if t == "for (;;)":
            pending = "while True:"
        elif re.match(r"if \(\+\+(\w+) > (\d+)u\)$", t):
            v, n = re.match(r"if \(\+\+(\w+) > (\d+)u\)$", t).groups()
            out.append("    " * depth + "%s = %s + U32(1)" % (v, v))
            pending = "if %s > U32(%s):" % (v, n)
        elif t.startswith("if (") and t.endswith(")"):
            pending = "if %s:" % expr(t[3:])
        elif t == "else":
            pending = "else:"
        elif t in ("break;", "continue;"):
            out.append("    " * depth + t[:-1])
        elif re.match(r"(\w+)\+\+;$", t):
            v = t[:-3]
            out.append("    " * depth + "%s = %s + U32(1)" % (v, v))
        elif re.match(r"uint \w+;$", t):
            out.append("    " * depth + "%s = U32(0)" % t[5:-1])
        elif re.match(r"return \w+;$", t):
            out.append("    " * depth + t[:-1])
        else:
            a = re.match(r"(?:uint )?(\w+) = (.*);$", t)
            if not a:
                raise ValueError("statement form not modelled: " + t[:120])
            out.append("    " * depth + "%s = U32(%s)" % (a.group(1), expr(a.group(2))))
    if depth != 1:
        raise ValueError("unbalanced blocks")
    env = {"U32": U32, "spvDescriptorFmix32": msl_fmix32}
    exec("\n".join(out), env)  # noqa: S102 - our own translation of a translator-written function
    return env["f"]


def lookup_functions(text):
    """The text of every function that holds a wrapped FNV expression (each one is a lookup)."""
    fns = []
    for m in re.finditer(r"spvDescriptorFmix32\(\(", text):
        head = text.rfind("\n{\n", 0, m.start())
        start = text.rfind("\n", 0, head) + 1
        end = text.find("\n}\n", m.start())
        fns.append(text[start:end + 2])
    return fns


def spirv_row_msl(r, cas, tmp):
    """The MSL a SPIR-V row of the rebuild compiles from (compile_one again with keep_msl, into CAS)."""
    stem = r["lib"][:-9]
    meta = json.load(open(stem + ".json"))
    spv_path = spv_of(meta, r["names"])
    opts = opts_of(meta)
    if "output_variants" in opts:
        import out_types
        opts["output_signature"] = out_types.dxbc_targets(R.dxbc_of(spv_path))
    raw = open(spv_path, "rb").read()
    words = list(R.spv.struct.unpack("<%dI" % (len(raw) // 4), raw))
    _, passes, extra = R.prepare(words, meta["stage"], opts)
    translator = next(R.translator_id(d) for d in (SPIRV, os.path.dirname(spv_path))
                      if R.cache_key(raw, R.translator_id(d), passes, extra) == meta["key"])
    opts["hash_kind"] = "fnv1a_fmix32"
    opts["desc_stamp"] = bool(r.get("stamp_sites"))
    nr = R.compile_one(spv_path, meta["stage"], cas, translator, opts, tmp=tmp, keep_msl=True)
    return gzip.open(os.path.join(cas, nr["key"][:2], nr["key"] + ".metal.gz"), "rt").read()


def probetest(work, keys_n, spirv_sample=0):
    import random
    import subprocess
    import struct
    import tempfile
    shapes = {}
    seen_libs, spirv_rows = 0, []
    for f in sorted(os.listdir(os.path.join(work, "done"))):
        r = json.load(open(os.path.join(work, "done", f)))
        if not r.get("sites") or not r.get("new_lib"):
            continue
        stem = r["lib"][:-9]
        if r["source"] == "metal.gz":
            text, _ = R.hash_fmix32(read_text(r["lib"], "metal.gz"))
        elif r["source"] == "msl":
            text = open(r["new_lib"][:-9] + ".msl").read()
        else:
            spirv_rows.append(r)
            continue
        seen_libs += 1
        for fn in lookup_functions(text):
            norm = re.sub(r"\b_\d+(_mspeed)?\b", "_", fn)
            shapes.setdefault(norm, fn)
    with tempfile.TemporaryDirectory() as tmp:
        for r in random.Random(16).sample(spirv_rows, min(spirv_sample, len(spirv_rows))):
            text = spirv_row_msl(r, os.path.join(tmp, "cas"), os.path.join(tmp, "build"))
            seen_libs += 1
            for fn in lookup_functions(text):
                shapes.setdefault(re.sub(r"\b_\d+(_mspeed)?\b", "_", fn), fn)
        open(os.path.join(tmp, "t.cpp"), "w").write(PROBE_CPP)
        subprocess.run(["clang++", "-std=c++20", "-O1", "-I" + os.path.join(PORT, "portable", "src"),
                        os.path.join(tmp, "t.cpp"), "-o", os.path.join(tmp, "t")], check=True)
        bad, total, control_missed = 0, 0, 0
        for seed in (1, 2, 3):
            out = os.path.join(tmp, "dump%d" % seed)
            subprocess.run([os.path.join(tmp, "t"), str(keys_n), str(seed), out], check=True)
            raw = open(out, "rb").read()
            nk, nw = struct.unpack_from("<II", raw, 0)
            rec = [struct.unpack_from("<9I", raw, 8 + 36 * i) for i in range(nk)]
            words = [U32(w) for w in struct.unpack_from("<%dI" % nw, raw, 8 + 36 * nk)]
            table = MslTable(words)
            fns = [msl_lookup_to_python(fn) for fn in shapes.values()]
            for r9 in rec:
                key, want = [U32(w) for w in r9[:8]], r9[8]
                h = U32(0x811C9DC5)
                for w in key:
                    h = (h ^ w) * U32(0x01000193)
                h = msl_fmix32(h)
                model = 0
                for k in range(8):
                    s = (h + U32(k)) & words[0]
                    if words[1 + 10 * s:9 + 10 * s] == key:
                        model = words[9 + 10 * s]
                        break
                got = {int(f(*key, table)) for f in fns}
                total += 1
                if got != {want} or model != want:
                    bad += 1
                if want:
                    h = U32(0x811C9DC5)
                    for w in key:
                        h = (h ^ w) * U32(0x01000193)
                    control_missed += all(words[1 + 10 * ((h + U32(k)) & words[0]):
                                                9 + 10 * ((h + U32(k)) & words[0])] != key for k in range(8))
            print("seed %d: %d keys (%d present), table %d slots; %d MSL lookup shapes from %d libraries"
                  % (seed, nk, sum(1 for r9 in rec if r9[8]), words[0] + 1, len(shapes), seen_libs), flush=True)
    print("probetest: %d of %d lookups differ from descriptor_table.h's lookup(); control: bare FNV-1a probes miss "
          "%d present keys" % (bad, total, control_missed))
    return 1 if bad or not shapes or not control_missed else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "count", "build", "overlay", "manifest", "coverage", "probetest", "variants"])
    ap.add_argument("work")
    ap.add_argument("extra", nargs="*")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--names-from", action="append", default=[])
    ap.add_argument("--msl-from", action="append", default=[])
    ap.add_argument("--keys", type=int, default=40000)
    ap.add_argument("--spirv-sample", type=int, default=0)
    a = ap.parse_args()
    if a.cmd != "plan":
        load_msl_dirs(a.work)
    if a.cmd == "plan":
        plan(a.work, a.limit, a.sample, a.names_from, os.environ.get("REHASH_STAMP") == "1", a.msl_from)
    elif a.cmd == "coverage":
        return coverage(a.work, a.extra)
    elif a.cmd == "build":
        res = build(a.work, a.jobs)
        return 1 if any(r["status"] != "ok" for r in res) else 0
    elif a.cmd == "overlay":
        rep = overlay(a.work)
        return 1 if rep["failed"] or rep["libraries_not_done"] else 0
    elif a.cmd == "manifest":
        manifest(a.work)
    elif a.cmd == "variants":
        return variants(a.work)
    elif a.cmd == "count":
        count(a.work)
    elif a.cmd == "probetest":
        return probetest(a.work, a.keys, a.spirv_sample)
    return 0


if __name__ == "__main__":
    sys.exit(main())
