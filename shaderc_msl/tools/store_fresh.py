#!/usr/bin/env python3
"""Fresh build of base-store rows whose libraries are gone (round 34; round 33's store_restore.py rebuilds a row only
when its key reproduces from the row's pass names, which leaves out the mesh_fit dead-output/trim lists and the LDS
shrink, and it never rebuilds the split or mesh-as-compute libraries).

  store_fresh.py --out OUT [--names FILE] [--jobs 2] [--until HHMM] [--floor GIB] [--list] [--probe]

Rows: the first row of each name in build/shaderc_msl/runs/main/manifest.tsv whose metallib, split_metallib,
split_object_metallib, msc_cs_metallib or msc_vs_metallib column names a file the store does not have; --names keeps
those names only. --list prints them (name, stage, mesh_route, missing columns) and stops.
Each row is built the way the store build made it, with today's tools: the main library with batch.shader_opts
(mesh_fit drop/trim lists, LDS shrink or x_buf_device; vs_route from the row) and shaderc_msl.compile_one; a split64
row's split variant as mesh_route.py build compiles it, at the row's chunks/vmax/pmax (--probe also creates its Metal
pipeline with mesh_route's probe); a mesh_as_compute row's kernel and vertex shader with mesh_msc.py (run as is, with
--build OUT). A library the store still has is not rebuilt (the row's key is still checked).
Output in OUT: cas/, rows.jsonl (one line per finished name), msc.jsonl (mesh_msc.py), overlay.tsv (manifest v3,
root= the store; library columns the store lacks point at OUT/cas; only rows whose every library exists),
compare.tsv (each built row against the store row: key and the columns that differ).
Resumable: names already ok in rows.jsonl are skipped. --until HHMM (or UNTIL) and --floor GiB free (or FLOOR) stop
taking new names; running ones finish, then the overlay is written.
"""
import argparse
import concurrent.futures as cf
import datetime
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import batch  # noqa: E402
import port_defaults  # noqa: E402
import shaderc_msl as S  # noqa: E402
import store_restore  # noqa: E402

STORE = store_restore.STORE
STORE_ROOT = store_restore.STORE_ROOT
LIB_COLS = {4: "metallib", 11: "split_metallib", 12: "split_object_metallib", 18: "msc_cs_metallib",
            19: "msc_vs_metallib"}
COLS = batch.MANIFEST_COLUMNS[2:].split() + ["x_buf_buffer"]


def store_rows(path):
    rows = {}
    for l in open(path):
        if l.startswith("#"):
            continue
        t = l.rstrip("\n").split("\t")
        if t[0] not in rows:
            rows[t[0]] = t
    return rows


def missing(row):
    return [c for c in LIB_COLS if len(row) > c and row[c] != "-" and not os.path.exists(os.path.join(STORE_ROOT, row[c]))]


def deadline(hm):
    if not hm:
        return None
    now = datetime.datetime.now()
    d = now.replace(hour=int(hm[:2]), minute=int(hm[2:]), second=0, microsecond=0)
    return d if d > now else d + datetime.timedelta(days=1)


def free_gib(path):
    return shutil.disk_usage(path).free / 2**30


def keep(r):
    return {k: v for k, v in r.items() if k not in ("output_variants",)} if r else r


def build_one(item):
    name, stage, opts, need_main, split, out, corpus, tr, probe = item
    t0 = time.monotonic()
    cas = os.path.join(out, "cas")
    tmp = os.path.join(out, "tmp", str(os.getpid()))
    os.makedirs(tmp, exist_ok=True)
    spv_path = os.path.join(corpus, name + ".spv")
    res = {"name": name, "status": "ok"}
    try:
        if need_main:
            r = S.compile_one(spv_path, stage, cas, tr, dict(opts), tmp=tmp)
            res["main"] = keep(r)
            if r.get("status") != "ok":
                res.update(status="main_" + str(r.get("status")), error=(r.get("error") or "")[:300])
        else:
            res["key"] = store_restore.key_of(spv_path, stage, tr, dict(opts))
        if split and res["status"] == "ok":
            r = S.compile_one(spv_path, "ms", cas, tr, dict(split["opts"]), tmp=tmp)
            res["split"] = keep(r)
            res["split_req"] = split["opts"]["split_mesh"]
            if r.get("status") != "ok":
                res.update(status="split_" + str(r.get("status")), error=(r.get("error") or "")[:300])
            elif probe:
                import mesh_route
                lib = lambda k: os.path.join(cas, k[:2], k + ".metallib")
                pr = mesh_route._PROBE.ms(lib(r["key"]), lib(r["object_key"]))
                res["probe"] = pr.get("result")
                if pr.get("result") != "OK":
                    res.update(status="split_pipeline_" + str(pr.get("result")), error=(pr.get("error") or "")[:300])
    except Exception as e:  # noqa: BLE001
        res.update(status="error", error=repr(e)[:300])
    res["wall_s"] = round(time.monotonic() - t0, 3)
    return res


def split_info(r, req):
    return {"route": "split64", "key": r["key"], "object_key": r["object_key"], "chunks": req["chunks"],
            "vmax": req["vmax"], "pmax": req["pmax"], "plan": r.get("plan")}


def msc_info(m):
    return {"route": "mesh_as_compute", "cs_key": m["cs_key"], "vs_key": m["vs_key"], "layout": m["layout"],
            "local_size": m["local_size"], "cs_push": m["cs_push"], "vs_push": m["vs_push"], "cs_sets": m["cs_sets"],
            "vs_sets": m["vs_sets"]}


def place(p, out):
    """A library path of the build-folder form (cas/xx/k.metallib) as the overlay writes it (relative to the store):
    the store's own file if it has it, else OUT's; None when neither has it."""
    if p == "-":
        return p
    if os.path.exists(os.path.join(STORE_ROOT, p)):
        return p
    q = os.path.join(out, p)
    return os.path.relpath(q, STORE_ROOT) if os.path.exists(q) else None


def assemble(row, res, msc_row, route):
    """Store-relative manifest columns of a fresh row (library columns still build-folder relative)."""
    if res.get("main"):
        m = batch.manifest_entry(res["main"], row[2], route if row[2] == "ms" else None)
        f = batch.manifest_fields(row[0], m)
    else:
        f = list(row)
    if res.get("split"):
        f[11:26] = batch.mesh_cols(split_info(res["split"], res["split_req"]))
    elif msc_row:
        f[11:26] = batch.mesh_cols(msc_info(msc_row))
    elif res.get("main"):
        f[11:26] = row[11:26]
    return f


def compare(row, f):
    diff = []
    for i, (a, b) in enumerate(zip(row, f)):
        if i == 0:
            continue
        if i in LIB_COLS:
            a, b = os.path.basename(a), os.path.basename(b)
        if a != b:
            diff.append("%s:%s->%s" % (COLS[i] if i < len(COLS) else i, a[:16], b[:16]))
    if len(row) != len(f):
        diff.append("columns:%d->%d" % (len(row), len(f)))
    return diff


def python_for_translator():
    if os.environ.get("GTA6RT_MAKE_GAME_PYTHON"):
        return os.environ["GTA6RT_MAKE_GAME_PYTHON"]
    for v in ("3.14", "3.15", "3.13", "3.12", "3.11", "3.10"):
        for d in ("/opt/homebrew/bin", "/usr/local/bin"):
            p = os.path.join(d, "python" + v)
            if os.access(p, os.X_OK):
                return p
    return shutil.which("python3")


def run_msc(stems, out, corpus, dl, floor):
    path = os.path.join(out, "msc_stems.txt")
    open(path, "w").write("\n".join(stems) + "\n")
    env = dict(os.environ, GTA6RT_SHADER_WORK=os.path.dirname(corpus), GTA6RT_MAKE_GAME_PYTHON=python_for_translator())
    log = open(os.path.join(out, "msc.log"), "a")
    p = subprocess.Popen([sys.executable, "-I", os.path.join(HERE, "mesh_msc.py"), "--stems", path, "--work",
                          os.path.join(out, "msc_work"), "--build", out, "--out", os.path.join(out, "msc.jsonl")], env=env,
                         stdout=log, stderr=subprocess.STDOUT)
    while p.poll() is None:
        if (dl and datetime.datetime.now() >= dl) or free_gib(out) < floor:
            print("msc: stop (time or disk floor); resumable", flush=True)
            p.terminate()
            p.wait()
            return
        time.sleep(2)


def jsonl(path):
    out = {}
    if os.path.exists(path):
        for l in open(path):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            out[r.get("name") or r.get("stem")] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", default="")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--corpus", default=port_defaults.spirv_dir())
    ap.add_argument("--until", default=os.environ.get("UNTIL", ""), help="HHMM local: take no new names from then")
    ap.add_argument("--floor", type=float, default=float(os.environ.get("FLOOR", "60")), help="GiB free to keep")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--probe", action="store_true", help="create each split variant's mesh pipeline (GPU)")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    rows = store_rows(STORE)
    sel = {n: missing(t) for n, t in rows.items()}
    sel = {n: m for n, m in sel.items() if m}
    if a.names:
        want = [x.rstrip("\n") for x in open(a.names) if x.strip()]
        sel = {n: sel.get(n, []) for n in want if n in rows}
    if a.list:
        for n in sorted(sel):
            print("%s\t%s\t%s\t%s" % (n, rows[n][2], rows[n][10], ",".join(LIB_COLS[c] for c in sel[n]) or "-"))
        return
    os.makedirs(os.path.join(out, "cas"), exist_ok=True)
    dl = deadline(a.until)
    if free_gib(out) < a.floor + 1:
        sys.exit("need %.0f GiB free to start, have %.1f" % (a.floor + 1, free_gib(out)))
    index = batch.load_index(a.corpus, ",".join(d for d in "library,exe,fspx,bvh".split(",")
                                                if os.path.exists(os.path.join(a.corpus, d, "index.json"))))
    mo = batch.mesh_opts(os.path.join(STORE_ROOT, "mesh", "mesh_fit.jsonl"))
    mr_path = os.path.join(STORE_ROOT, "mesh", "mesh_route.json")
    mroute = json.load(open(mr_path)) if os.path.exists(mr_path) else {}
    dxbc_dir = os.path.join(os.path.dirname(os.path.abspath(a.corpus)), "dxbc")
    tr = S.translator_id(a.corpus)
    res_p = os.path.join(out, "rows.jsonl")
    done = jsonl(res_p)
    msc_done = jsonl(os.path.join(out, "msc.jsonl"))
    todo, msc_stems, notes = [], [], {}
    for n in sorted(sel):
        row, miss = rows[n], sel[n]
        if n not in index:
            notes[n] = "not in the corpus"
            continue
        route = (mroute.get(n) or {}).get("route") or row[10]
        if n in done and done[n]["status"] == "ok" and (done[n].get("main") or {}).get("key", row[1]) == row[1]:
            if route == "mesh_as_compute" and (18 in miss or 19 in miss) and n not in msc_done:
                msc_stems.append(n)
            continue
        opts = batch.shader_opts(index, n, mo, dxbc_dir, "kernel" if row[7] == "1" else "lane")
        passes = row[8].split(",")
        if "dual_source" in passes:
            opts["dual_source"] = True
        # store rows built before a pass existed: leave it out so the key matches the row
        if index[n]["stage"] == "ps" and "output_variants" not in passes:
            opts["declared_output_variants"] = False
        if "shrink_lds" not in passes:
            opts.pop("shrink_lds", None)
        split = None
        if route == "split64" and (11 in miss or 12 in miss):
            sp = {"chunks": int(row[13]), "vmax": int(row[14]), "pmax": int(row[15])} if row[13] != "-" else \
                {k: mroute[n][k] for k in ("chunks", "vmax", "pmax")}
            split = {"opts": dict(mo.get(n, {"vs_route": "lane"}), split_mesh=sp)}
        if route == "mesh_as_compute" and (18 in miss or 19 in miss):
            msc_stems.append(n)
        todo.append((n, index[n]["stage"], opts, 4 in miss, split, out, a.corpus, tr, a.probe))
    print("store_fresh: %d rows selected, %d already done, %d to build (%d mesh-as-compute), %d skipped; free %.0f GiB" %
          (len(sel), sum(1 for n in sel if n in done and done[n]["status"] == "ok"), len(todo), len(msc_stems),
           len(notes), free_gib(out)), flush=True)
    stop = False
    t0 = time.monotonic()
    with open(res_p, "a") as fo, cf.ProcessPoolExecutor(max(1, a.jobs)) as ex:
        pending = set()
        todo.reverse()
        while todo or pending:
            if dl and datetime.datetime.now() >= dl and not stop:
                print("time limit: no new names (resumable)", flush=True)
                stop = True
            if free_gib(out) < a.floor and not stop:
                print("disk floor: no new names (resumable)", flush=True)
                stop = True
            while not stop and todo and len(pending) < a.jobs:
                pending.add(ex.submit(build_one, todo.pop()))
            if not pending:
                break
            fin, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
            for f in fin:
                r = f.result()
                fo.write(json.dumps(r) + "\n")
                fo.flush()
                done[r["name"]] = r
                print("%s\t%s\t%.1fs%s" % (r["name"], r["status"], r["wall_s"],
                                           "\t" + r.get("error", "")[:120] if r.get("error") else ""), flush=True)
    if msc_stems and not stop:
        run_msc(msc_stems, out, a.corpus, dl, a.floor)
    msc = jsonl(os.path.join(out, "msc.jsonl"))
    lines, cmp_lines, counts = [], [], {}
    for n in sorted(done):
        res = done[n]
        if res["status"] != "ok" or n not in rows:
            continue
        row = rows[n]
        route = (mroute.get(n) or {}).get("route") or row[10]
        m = msc.get(n) if route == "mesh_as_compute" and row[18] != "-" and not res.get("split") else None
        if m is not None and m.get("status") != "ok":
            counts["msc_fail"] = counts.get("msc_fail", 0) + 1
            continue
        if m is None and route == "mesh_as_compute" and any(c in (18, 19) for c in missing(row)):
            counts["msc_pending"] = counts.get("msc_pending", 0) + 1
            continue
        f = assemble(row, res, m, route)
        key = (res.get("main") or {}).get("key") or res.get("key")
        diff = compare(row, f)
        if key != row[1] and "key:" not in " ".join(diff):
            diff.insert(0, "key:%s->%s" % (row[1][:16], (key or "")[:16]))
        placed = [place(x, out) if i in LIB_COLS else x for i, x in enumerate(f)]
        if None in placed:
            counts["incomplete"] = counts.get("incomplete", 0) + 1
            continue
        lines.append("\t".join(placed))
        cmp_lines.append("%s\t%s\t%s" % (n, "same" if not diff else "diff", ",".join(diff) or "-"))
        counts["same" if not diff else "diff"] = counts.get("same" if not diff else "diff", 0) + 1
    with open(os.path.join(out, "overlay.tsv"), "w") as o:
        o.write("# shaderc_msl manifest v3 root=%s\n" % os.path.relpath(STORE_ROOT, out))
        o.write("# rows of runs/main/manifest.tsv whose libraries were gone, built fresh into %s (store_fresh.py)\n"
                % os.path.relpath(os.path.join(out, "cas"), STORE_ROOT))
        o.write(batch.MANIFEST_COLUMNS)
        o.write("".join(l + "\n" for l in lines))
    with open(os.path.join(out, "compare.tsv"), "w") as o:
        o.write("# name same|diff differing columns (store -> fresh; library columns compared by key)\n")
        o.write("".join(l + "\n" for l in cmp_lines))
    fails = {n: r["status"] for n, r in done.items() if r["status"] != "ok"}
    print(json.dumps({"overlay_rows": len(lines), "counts": counts, "failed": len(fails), "skipped": notes,
                      "wall_s": round(time.monotonic() - t0, 1), "free_gib": round(free_gib(out), 1)}), flush=True)


if __name__ == "__main__":
    main()
