#!/usr/bin/env python3
"""Every library a world run loads, rebuilt with the desc_slots pass (for GTA6RT_METAL_TABLE_KIND=slots), as one
overlay placed first: d3d12_metal/tools/rehash_world.py's plan / build / overlay / manifest / coverage with the slot
rewrite in place of fmix32 (MSL sources: desc_slots.rewrite; SPIR-V sources: compile_one with table_kind slots).

  desc_slots_world.py plan WORK [--limit N] [--sample N] [--names-from PCACHE_MANIFEST ...]
  desc_slots_world.py build WORK [--jobs J]
  desc_slots_world.py overlay WORK        WORK/overlay.tsv (row keys "slots:"-prefixed, so no pipeline key is shared
                                          with the store or an fmix32 rebuild) + WORK/defaults-slots.txt
  desc_slots_world.py manifest WORK       WORK/prebuild.manifest.txt + WORK/catalog.tsv for prepare_shaders
  desc_slots_world.py coverage WORK PCACHE_MANIFEST ...
Then (heavy, the lead): prepare_shaders --manifest WORK/prebuild.manifest.txt --catalog WORK/catalog.tsv
--archive-dir WORK/arch, and runs with GTA6RT_METAL_TABLE_KIND=slots GTA6RT_METAL_DEFAULTS=WORK/defaults-slots.txt.
"""
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PORT, "d3d12_metal", "tools"))
import desc_slots as D  # noqa: E402
import rehash_world as RW  # noqa: E402

_compile_one = RW.R.compile_one


def _compile_one_slots(spv_path, stage, cas, translator, opts=None, tmp=None, keep_msl=False):
    opts = dict(opts or {})
    opts["hash_kind"] = "fnv1a"
    opts["table_kind"] = "slots"
    opts.pop("desc_stamp", None)
    nr = _compile_one(spv_path, stage, cas, translator, opts, tmp=tmp, keep_msl=keep_msl)
    nr["hash_fmix32_sites"] = nr.get("desc_slots_sites", 0)
    return nr


RW.R.hash_fmix32 = lambda text: D.rewrite(text)
RW.R.compile_one = _compile_one_slots


def one(job, work):
    return RW.one(dict(job, stamp=False), work)


def build(work, jobs_n):
    p = json.load(open(os.path.join(work, "plan.json")))
    t0 = time.monotonic()
    results = []
    with open(os.path.join(work, "build.jsonl"), "a") as log, ProcessPoolExecutor(jobs_n) as ex:
        futs = [ex.submit(one, j, work) for j in p["jobs"]]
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
    rep = RW.overlay(work)
    path = os.path.join(work, "overlay.tsv")
    lines = open(path).read().split("\n")
    out = []
    for line in lines:
        if line and not line.startswith("#"):
            f = line.split("\t")
            f[1] = hashlib.sha256(("slots:" + f[1]).encode()).hexdigest()
            line = "\t".join(f)
        out.append(line)
    open(path, "w").write("\n".join(out))
    rel = os.path.relpath(os.path.abspath(work), PORT)
    src = RW.DEFAULTS
    with open(os.path.join(work, "defaults-slots.txt"), "w") as o:
        o.write("# %s with the slot rebuild first (GTA6RT_METAL_TABLE_KIND=slots runs only)\n" % os.path.relpath(src, PORT))
        o.write("overlay %s/overlay.tsv\n" % rel)
        for line in open(src):
            if line.split()[:1] in (["fmix32-overlay"], ["fmix32-tier"]):
                continue
            o.write(line)
        o.write("tier %s/arch\n" % rel)
    return rep


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "build", "overlay", "manifest", "coverage"])
    ap.add_argument("work")
    ap.add_argument("extra", nargs="*")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--names-from", action="append", default=[])
    a = ap.parse_args()
    if a.cmd == "plan":
        RW.plan(a.work, a.limit, a.sample, a.names_from, False)
    elif a.cmd == "build":
        res = build(a.work, a.jobs)
        return 1 if any(r["status"] != "ok" for r in res) else 0
    elif a.cmd == "overlay":
        rep = overlay(a.work)
        return 1 if rep["failed"] or rep["libraries_not_done"] else 0
    elif a.cmd == "manifest":
        RW.manifest(a.work)
    elif a.cmd == "coverage":
        return RW.coverage(a.work, a.extra)
    return 0


if __name__ == "__main__":
    sys.exit(main())
