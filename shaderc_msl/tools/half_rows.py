#!/usr/bin/env python3
"""Hw-route rows for the two split64 vehicle-skin mesh shaders: the shipped program unsplit (store recipe, private mesh
outputs, the mesh-speed passes) with the half-derived outputs declared half (mesh_half_outputs.py), so the vertex
struct fits Metal's mesh output size at 128 vertices and no meshlet split is needed.

  half_rows.py OUT NAME... | --names FILE
                                  OUT/overlay.tsv (route hw, mspeed overlay layout), OUT/half_rows.jsonl, OUT/cas
"""
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w64sl  # noqa: E402
import mesh_half_outputs as MH  # noqa: E402
import mesh_out_private as MOP  # noqa: E402
import mspeed_passes as MP  # noqa: E402
import shaderc_msl as R  # noqa: E402
import mesh_route  # noqa: E402

P, SS = w64sl.P, w64sl.SS
VERSION = "half_rows 1"
SPEED = ["chain_segments", "round_counts_simd", "barrier_tg_only", "simd_votes", "fp_inline", "hash_memo"]


def pso_check(lib):
    req = json.dumps({"mode": "ms", "lib": lib, "fn": "main0", "mesh_threads": 128}) + "\n"
    pr = subprocess.run([mesh_route.PROBE], input=req, capture_output=True, text=True)
    return json.loads(pr.stdout.strip().splitlines()[-1]) if pr.stdout.strip() else {"result": "NO_OUTPUT"}


def build(out, name, store_row, passes=SPEED, half=True):
    r = {"name": name}
    tmp = os.path.join(out, "tmp", str(os.getpid()))
    row = list(store_row)
    row[10] = "hw"
    msl, rpasses, base = P.cross(name, row, tmp)
    if msl is None:
        raise RuntimeError("cross failed")
    names = [p["pass"] for p in rpasses]
    msl, arrays, why = MOP.privatize(msl)
    if msl is None:
        raise RuntimeError("private outputs: " + str(why))
    names.append(MOP.PASS)
    done = []
    if half:
        msl, done = MH.half_outputs(msl)
        if not done:
            raise RuntimeError("no half outputs")
        msl, _ = R.pack_mesh_struct(msl)
        names.append(MH.PASS)
    r["half_members"] = len(done)
    plan = R.msl_plan(msl)
    push = plan.get("push")
    tables = ",".join("%d:%d" % (int(k) - 1, v) for k, v in sorted(plan["sets"].items(), key=lambda kv: int(kv[0]))
                      if int(k) < 30) or "-"
    if str(push if push is not None else "-") != store_row[5] or tables != store_row[6]:
        raise RuntimeError("binding plan push %s tables %s differs from the row's %s / %s" % (push, tables, store_row[5], store_row[6]))
    new, info = MP.apply(msl, passes)
    names += [p for p in passes if p in info and any(v for k, v in info[p].items() if k != "why" and isinstance(v, int))]
    key = hashlib.sha256((VERSION + "\n" + ",".join(passes) + "\n" + new).encode()).hexdigest()
    d = os.path.join(out, "cas", key[:2])
    os.makedirs(d, exist_ok=True)
    lib = os.path.join(d, key + ".metallib")
    if not os.path.exists(lib):
        with gzip.open(os.path.join(d, key + ".metal.gz"), "wb", compresslevel=1) as g:
            g.write(new.encode())
        os.makedirs(tmp, exist_ok=True)
        src = os.path.join(tmp, key[:16] + ".metal")
        r["metal_s"] = round(SS.compile_msl(new, src), 1)
        os.replace(src[: -len(".metal")] + ".metallib", lib)
        os.remove(src)
    r.update(status="ok", key=key, metallib=lib, passes=names, pso=pso_check(lib))
    return r


def overlay_row(store_row, r):
    f = list(store_row)
    f[1] = r["key"]
    f[4] = os.path.relpath(os.path.realpath(r["metallib"]), os.path.realpath(P.STORE_ROOT))
    f[8] = ",".join(r["passes"])
    f[10] = "hw"
    for i in range(11, len(f)):
        f[i] = "-"
    return f


def main():
    out = os.path.abspath(sys.argv[1])
    names = [l.rstrip("\n") for l in open(sys.argv[3])] if sys.argv[2] == "--names" else sys.argv[2:]
    os.makedirs(out, exist_ok=True)
    head, store = P.manifest_rows()
    res = []
    for n in names:
        try:
            res.append(build(out, n, store[n]))
        except (RuntimeError, ValueError) as e:
            res.append({"name": n, "status": "error", "error": str(e)[:300]})
        print(json.dumps({k: v for k, v in res[-1].items() if k != "metallib"}), flush=True)
    with open(os.path.join(out, "half_rows.jsonl"), "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    rel_root = os.path.relpath(os.path.realpath(P.STORE_ROOT), os.path.realpath(out))
    with open(os.path.join(out, "overlay.tsv"), "w") as f:
        for h in head:
            f.write(re.sub(r"root=\S+", "root=" + rel_root, h) if "root=" in h else h)
        for r in res:
            if r["status"] == "ok":
                f.write("\t".join(overlay_row(store[r["name"]], r)) + "\n")
    return 0 if all(r["status"] == "ok" for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
