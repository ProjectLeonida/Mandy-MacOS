#!/usr/bin/env python3
"""Lanes-in-thread mesh rows (translator fork --lanes-in-thread): two console lanes a thread, one SIMD group a wave.

  w64l.py spv OUTDIR NAME...                 fork translation (--lanes-in-thread) of NAMEs into OUTDIR
  w64l.py lib WORK SPVDIR NAME [--passes a,b] [--outputs auto|staged|private]
                                             store recipe -> MSL, two-slot private outputs, passes, metallib
  w64l.py overlay OUT --names-file F [--passes ...] [--keep-threads]
                                             overlay rows (mspeed layout) of every NAME that builds

--keep-threads (overlay): translate with --lanes-keep-threads, so the program also runs with the console's thread count
(the layer dispatches the catalog's 128 threads a mesh group): threads past the half hold no lanes and only meet the
others at the barrier before the mesh outputs.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sstruct as SS  # noqa: E402
import mspeed  # noqa: E402
import mspeed_passes as MP  # noqa: E402
import mspeed_overlay as MO  # noqa: E402
import w64p_msl as W  # noqa: E402

P = SS.P
R = MO.R
VERSION = "w64l 1"
PASSES = ["fp_inline", "hash_memo"]
TREE = os.path.join(SS.PORT, "build", "r15-wave64-x86_64")
FLAGS = ["--lanes-in-thread"]


def translate(out, names, flags=()):
    return SS.translate(out, names, FLAGS + list(flags))


def capture_staged(msl):
    """mspeed.capture for a program whose mesh outputs stay staged in threadgroup arrays (any thread count): every
    element e < 128 of each staged array goes to record 1 + e (vertex / primitive e)."""
    s, lp, rp, bs, be = mspeed.functions(msl)["main0"]
    body = msl[bs:be]
    st = re.search(r"struct spvPerVertex\n\{\n(.*?)\n\};", msl, re.S).group(1)
    attrs = re.findall(r"float4 m_(\d+) \[\[user\(locn(\d+)\)\]\];", st)
    for n in ["gl_Position", "gl_PrimitiveTriangleIndicesEXT", "gl_MeshPrimitivesEXT"] + ["_" + m for m, _ in attrs]:
        if not re.search(r"threadgroup spvUnsafeArray<\w+, 128> %s;" % re.escape(n), body):
            raise ValueError("capture_staged: %s is not a staged array" % n)
    rec = 4 + 4 * len(attrs) + 4
    lines = ["    {", "        device uint* mo = _mout + (gl_WorkGroupID.x * 129u) * %du;" % rec,
             "        if (gl_LocalInvocationIndex == 0) { mo[0] = spvMeshSizes.x; mo[1] = spvMeshSizes.y; mo[2] = 0x5eed5eedu; }",
             "        for (uint e = gl_LocalInvocationIndex; e < 128u; e += gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z)",
             "        {",
             "        device uint* r = mo + (1u + e) * %du;" % rec,
             "        r[0] = as_type<uint>(gl_Position[e].x); r[1] = as_type<uint>(gl_Position[e].y); r[2] = as_type<uint>(gl_Position[e].z); r[3] = as_type<uint>(gl_Position[e].w);"]
    for j, (m, loc) in enumerate(attrs):
        o = 4 + 4 * j
        lines.append("        r[%d] = as_type<uint>(_%s[e].x); r[%d] = as_type<uint>(_%s[e].y); r[%d] = as_type<uint>(_%s[e].z); r[%d] = as_type<uint>(_%s[e].w);"
                     % (o, m, o + 1, m, o + 2, m, o + 3, m))
    o = 4 + 4 * len(attrs)
    lines.append("        r[%d] = gl_PrimitiveTriangleIndicesEXT[e].x; r[%d] = gl_PrimitiveTriangleIndicesEXT[e].y; r[%d] = gl_PrimitiveTriangleIndicesEXT[e].z; r[%d] = uint(gl_MeshPrimitivesEXT[e].gl_CullPrimitiveEXT);"
                 % (o, o + 1, o + 2, o + 3))
    lines += ["        }", "    }"]
    anchor = "    threadgroup_barrier(mem_flags::mem_threadgroup);\n    if (spvMeshSizes.y == 0)"
    if anchor not in body:
        raise ValueError("capture_staged: no copy section")
    body = body.replace(anchor, "    threadgroup_barrier(mem_flags::mem_threadgroup);\n" + "\n".join(lines) + "\n    if (spvMeshSizes.y == 0)", 1)
    msl = msl[:bs] + body + msl[be:]
    s, lp, rp, bs, be = mspeed.functions(msl)["main0"]
    msl = msl[:rp - 1] + ", device uint* _mout [[buffer(30)]]" + msl[rp - 1:]
    return msl, {"record_words": rec, "attributes": [int(l) for _, l in attrs]}


def copy_loops_as_slots(msl):
    """SPIRV-Cross copies staged outputs in loops (`for (uint spvVI = gl_LocalInvocationIndex; ...; spvVI +=
    spvThreadCount)`) when the workgroup is smaller than the output count; privatize_pairs takes the one-element form
    (`const uint spvVI = gl_LocalInvocationIndex; if (gl_LocalInvocationIndex < spvMeshSizes.x)`) and rewrites it per
    slot, so the loops are put in that form first (each thread then copies exactly its two lanes)."""
    for v, n in (("spvVI", "x"), ("spvPI", "y")):
        a = "    for (uint %s = gl_LocalInvocationIndex; %s < spvMeshSizes.%s; %s += spvThreadCount)\n" % (v, v, n, v)
        if msl.count(a) == 0 and msl.count("    const uint %s = gl_LocalInvocationIndex;\n" % v) == 1:
            continue
        if msl.count(a) != 1:
            raise ValueError("copy loop of %s" % v)
        msl = msl.replace(a, "    const uint %s = gl_LocalInvocationIndex;\n    if (gl_LocalInvocationIndex < spvMeshSizes.%s)\n"
                          % (v, n))
    return msl


def build(work, spv_dir, name, passes=None, outputs="auto"):
    passes = PASSES if passes is None else passes
    head, rows = P.manifest_rows()
    row = rows[name]
    r = {"name": name}
    tmp = os.path.join(work, "tmp", str(os.getpid()))
    old = P.SPIRV
    P.SPIRV = spv_dir
    try:
        msl, rpasses, base = P.cross(name, row, tmp)
    finally:
        P.SPIRV = old
    if msl is None:
        r["status"] = "cross_fail"
        return r
    names = [p["pass"] for p in rpasses]
    tg = P.tg_bytes(msl)[0]
    if outputs == "private" or (outputs == "auto" and (tg is None or P.over(tg, P.mesh_bytes(msl)))):
        new, why = W.privatize_pairs(copy_loops_as_slots(msl))
        if new is None:
            r.update(status="privatize_fail", error=why, tg_bytes=tg)
            return r
        msl = new
        names.append("private_mesh_outputs_pairs")
    elif tg is None or P.over(tg, P.mesh_bytes(msl)):
        r.update(status="over_limits", tg_bytes=tg)
        return r
    out, info = MP.apply(msl, passes)
    names += [p for p in passes if p in info and any(v for k, v in info[p].items() if k != "why" and isinstance(v, int))]
    key = hashlib.sha256((VERSION + "\n" + ",".join(passes) + "\n" + out).encode()).hexdigest()
    d = os.path.join(work, "cas", key[:2])
    os.makedirs(d, exist_ok=True)
    lib = os.path.join(d, key + ".metallib")
    if not os.path.exists(lib):
        with gzip.open(os.path.join(d, key + ".metal.gz"), "wb", compresslevel=1) as g:
            g.write(out.encode())
        os.makedirs(tmp, exist_ok=True)
        src = os.path.join(tmp, key[:16] + ".metal")
        r["metal_s"] = round(SS.compile_msl(out, src), 1)
        os.replace(src[: -len(".metal")] + ".metallib", lib)
        os.remove(src)
    r.update(status="ok", key=key, metallib=lib, passes=names, tg_bytes=P.tg_bytes(out)[0])
    return r


def overlay(out, names, passes, keep, outputs):
    """Rows (mspeed overlay layout) of every NAME whose lanes-in-thread build succeeds; results in OUT/w64l.jsonl."""
    os.makedirs(out, exist_ok=True)
    spv = os.path.join(out, "spv")
    meta = translate(spv, names, ["--lanes-keep-threads"] if keep else [])
    head, rows = P.manifest_rows()
    res = []
    for n in names:
        if not meta.get(n):
            res.append({"name": n, "status": "translate_fail"})
            continue
        try:
            r = build(out, spv, n, passes, outputs)
        except Exception as e:  # noqa: BLE001 - one shader's failure is recorded, the others still build
            r = {"name": n, "status": "error", "error": str(e)[:300]}
        r["threads"] = (meta[n].get("local_size") or [0])[0]
        res.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "metallib"}), flush=True)
    with open(os.path.join(out, "w64l.jsonl"), "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    rel_root = os.path.relpath(P.STORE_ROOT, out)
    ok = [r for r in res if r["status"] == "ok"]
    with open(os.path.join(out, "overlay.tsv.part"), "w") as f:
        for h in head:
            f.write(re.sub(r"root=\S+", "root=" + rel_root, h) if "root=" in h else h)
        for r in ok:
            f.write("\t".join(MO.overlay_row(rows[r["name"]], r)) + "\n")
    os.replace(os.path.join(out, "overlay.tsv.part"), os.path.join(out, "overlay.tsv"))
    print("# %d of %d rows -> %s" % (len(ok), len(names), os.path.join(out, "overlay.tsv")), file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--passes", default=",".join(PASSES))
    ap.add_argument("--keep-threads", action="store_true")
    ap.add_argument("--outputs", default="auto", choices=("auto", "staged", "private"))
    ap.add_argument("--names-file")
    a = ap.parse_args()
    passes = [p for p in a.passes.split(",") if p]
    if a.cmd == "spv":
        print(json.dumps({k: (v or {}).get("control_flow") for k, v in translate(a.args[0], a.args[1:]).items()}))
    elif a.cmd == "lib":
        work, spv_dir, name = a.args
        print(json.dumps(build(work, spv_dir, name, passes, a.outputs), indent=1))
    elif a.cmd == "overlay":
        out = os.path.abspath(a.args[0])
        names = [l.strip() for l in open(a.names_file) if l.strip()] if a.names_file else a.args[1:]
        overlay(out, names, passes, a.keep_threads, a.outputs)
    else:
        ap.error("unknown command")


if __name__ == "__main__":
    main()
