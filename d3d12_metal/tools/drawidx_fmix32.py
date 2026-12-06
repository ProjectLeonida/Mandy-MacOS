#!/usr/bin/env python3
"""The r28-drawidx overlay's pixel libraries with output-type entries, rebuilt with fnv1a_fmix32 lookups.

rehash_world.py cannot carry its variant entries over (the draw-index text is renumbered against the store recipe).
Here each failed library is rebuilt the way drawidx_world.py built it (fork translation with --draw-index, the row's
recipe, its variants through the same passes) with hash_fmix32 applied to the main text and every variant text.

  drawidx_fmix32.py WORK DRAWIDX_WORK [--jobs N] [--limit N]
     WORK: rehash_world's work dir (plan.json, done/, cas/); DRAWIDX_WORK: the dir drawidx_world.py built into (plan.json)
     writes WORK/done/<key>.json for every library rebuilt (its main text must equal hash_fmix32 of the shipped text)
     env DRAWIDX_PY: the python drawidx_world.py runs its translation with (its default when unset)
"""
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

PORT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PORT, "shaderc_msl", "tools"))
sys.path.insert(0, os.path.join(PORT, "d3d12_metal", "tools"))
import drawidx  # noqa: E402
import drawidx_world as DW  # noqa: E402
import rehash_world as RW  # noqa: E402

R = RW.R
_orig_row_msl = drawidx.row_msl


def row_msl_fmix(spv_path, name, stage, store_row, msl_passes, tmp, variants=None, sig_path=None, post=None, meta=None):
    def p2(t):
        return R.hash_fmix32(post(t) if post else t)[0]
    return _orig_row_msl(spv_path, name, stage, store_row, msl_passes, tmp, variants, sig_path, p2, meta)


drawidx.row_msl = row_msl_fmix


def todo(work):
    p = json.load(open(os.path.join(work, "plan.json")))
    done = {f for f in os.listdir(os.path.join(work, "done"))}
    out = []
    for j in p["jobs"]:
        key = hashlib.sha256(j["lib"].encode()).hexdigest()[:24] + ".json"
        if key not in done:
            out.append(j)
    return out


def rebuild_one(job, work, dplan, tmp_root):
    lib = job["lib"]
    key = hashlib.sha256(lib.encode()).hexdigest()[:24]
    t0 = time.monotonic()
    r = {"lib": lib, "names": job["names"], "source": RW.source_kind(lib)}
    tmp = os.path.join(tmp_root, str(os.getpid()))
    os.makedirs(tmp, exist_ok=True)
    try:
        name = next((n for n in job["names"] if n in dplan["rows"]), None)
        if name is None:
            raise RuntimeError("no row of the draw-index plan names this library")
        ri = dplan["rows"][name]
        flags = DW.fork_flags(ri)
        tr = DW.translate(tmp, {name: flags}, 1)[name]
        if not tr["ok"] or not tr["meta"] or tr["meta"].get("hash") is None:
            raise RuntimeError("translation: ok %s meta %s" % (tr["ok"], bool(tr["meta"])))
        ctl = None
        if flags:
            c = DW.translate(tmp, {name: flags}, 1, draw=False)[name]
            ctl = c["spv"] if c["ok"] else None
        b = DW.rebuild(name, ri, tr["spv"], ctl, tmp, tr["meta"])
        msl = R.hash_fmix32(b["msl"])[0]
        ship = RW.read_text(lib, r["source"])
        if R.hash_fmix32(ship)[0] != msl:
            raise RuntimeError("main text differs from hash_fmix32 of the shipped text")
        sites = R.hash_fmix32(ship)[1]
        k, newlib = DW.compile_lib(msl, work, tmp, b["variants"])
        for v in b["variants"].values():
            try:
                os.remove(v["air"])
            except OSError:
                pass
        codes = RW.entry_codes(lib)
        if RW.entry_codes(newlib) != codes:
            raise RuntimeError("entries differ: %s vs %s" % (codes, RW.entry_codes(newlib)))
        r.update(status="ok", sites=sites, new_lib=newlib, variant_codes=codes, drawidx_fmix32=True)
    except Exception as e:  # noqa: BLE001
        r.update(status="fail", error=str(e)[:400])
    r["wall_s"] = round(time.monotonic() - t0, 2)
    shutil.rmtree(tmp, ignore_errors=True)
    if r["status"] == "ok":
        out = os.path.join(work, "done", key + ".json")
        json.dump(r, open(out + ".tmp", "w"))
        os.replace(out + ".tmp", out)
    return r


def main():
    a = sys.argv[1:]
    work, dwork = os.path.abspath(a[0]), os.path.abspath(a[1])
    jobs = int(a[a.index("--jobs") + 1]) if "--jobs" in a else 2
    limit = int(a[a.index("--limit") + 1]) if "--limit" in a else 0
    RW.load_msl_dirs(work)
    dplan = json.load(open(os.path.join(dwork, "plan.json")))
    jl = todo(work)
    if limit:
        jl = jl[:limit]
    print("drawidx_fmix32: %d libraries to rebuild" % len(jl), flush=True)
    tmp_root = os.path.join(work, "tmp", "dx")
    ok = bad = 0
    t0 = time.monotonic()
    with ProcessPoolExecutor(jobs) as ex, open(os.path.join(work, "dx.jsonl"), "a") as log:
        futs = [ex.submit(rebuild_one, j, work, dplan, tmp_root) for j in jl]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            log.write(json.dumps(r) + "\n")
            log.flush()
            if r["status"] == "ok":
                ok += 1
            else:
                bad += 1
                print("FAILED %s: %s" % (r["lib"].split("/build/")[1][-50:], r["error"][:160]), flush=True)
            if i % 10 == 0 or i == len(futs):
                el = time.monotonic() - t0
                print("%d/%d in %.0f s; ok %d failed %d" % (i, len(futs), el, ok, bad), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
