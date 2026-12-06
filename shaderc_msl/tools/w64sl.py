#!/usr/bin/env python3
"""Lanes-in-thread rows for split64-route mesh shaders (round 18): the fork's --lanes-in-thread --lanes-keep-threads
translation, the store recipe (prepare with the store row's options), the slot-aware split (mesh_split_lanes.py) with
the store row's chunks / vmax / pmax, SPIRV-Cross, the MSL fixups, pack_threadgroup_vec3 when the staged outputs are
over Metal's limits (as the shipped split rows), the lanes passes (w64l.PASSES). The object stage is the store's
(mesh_split.task_module(chunks), checked to be the library the row names). Plus an A/B on the object + mesh probe
(w64sp_probe.mm): every variant runs the object stage, its outputs are captured per (original group, chunk) from
the staged mesh outputs and compared word by word with the first variant.

  w64sl.py rows OUT NAME... [--outputs staged|private]
                                       OUT/overlay.tsv (mspeed overlay layout, route split64), OUT/w64sl.jsonl, OUT/cas;
                                       staged: SPIRV-Cross's threadgroup staging (+ pack_threadgroup_vec3 when over the
                                       limits, as the shipped split rows); private: privatize_split
  w64sl.py ab WORK NAME --var KEY=SPEC [--var ...] [--inputs zero|INPUT,...] [--groups G] [--reps R] [--max-ms MS]
           [--owners OWNERS.tsv] [--input-dir DIR]
           [--keep-attrs KEY,...]   those variants' capture keeps every mesh attribute live and the probe fragment reads all
                                    locations (the emit path with its full struct; a staged row does not fit that way)
  SPEC: shipped            the split row the layer uses today (first listed in default_overlays.txt, else the store)
        row:OVERLAY.tsv    that overlay's split row for NAME
Every variant gets mspeed.safe (loads outside the heap read 0) and the loop cap (tmem.loop_cap) compiled in. An input
other than zero runs only for the shader its meta.json "owner" names AND an OWNERS.tsv line `INPUT TAB NAME` lists;
never_pairs.tsv (w64p) applies. Inputs: INPUT.push.json / .heap / .hash / .meta.json (mcap_input.py) in --input-dir.
Results: WORK/ab.jsonl.
  w64sl.py selftest WORK NAME [--groups G]
                                       mutate_strip on NAME's lanes program (zero input; counts 128 / 126, lane L at
                                       x = L, triangle (L, L+1, L+2)), both output forms split, run, and every group's
                                       chunks checked against the 126-triangle strip on the CPU; staged vs private
                                       compared word by word. Exit 1 on any difference.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w64p  # noqa: E402
import w64l  # noqa: E402
import mesh_split as MS  # noqa: E402
import mesh_split_lanes as MSL  # noqa: E402
import mspeed  # noqa: E402
import mspeed_passes as MP  # noqa: E402
import mesh_out_private as MOP  # noqa: E402
import w64p_msl as W  # noqa: E402
import tmem  # noqa: E402
import spv  # noqa: E402

SS = w64p.SS
P = SS.P
R = w64l.R
VERSION = "w64sl 1"
PASSES = w64l.PASSES
TREE = os.path.join(SS.PORT, "build", "r18-split-x86_64")
PROBE = os.path.join(TREE, "probe", "gta6rt_w64sp_probe")
DEFAULTS = os.path.join(SS.PORT, "d3d12_metal", "tools", "default_overlays.txt")
MESH_THREADS = 128
MAX_OUT_MB = 768


def cross_split(spv_dir, name, row, tmp, mutate=None):
    """Store recipe + lanes split -> (msl, pass names, plan); row = the store manifest row (route split64)."""
    words = spv.load(os.path.join(spv_dir, name + ".spv"))
    w, passes, extra = R.prepare(words, "ms", P.opts_of(row))
    if mutate:
        w = mutate(w)
        passes.append({"pass": "selftest_mutant"})
    chunks, vmax, pmax = int(row[13]), int(row[14]), int(row[15])
    mesh, task, rep = MSL.split_mesh_lanes(w, chunks, vmax, pmax)
    if task != MS.assemble(MS.task_module(chunks)):
        raise RuntimeError("object stage differs from mesh_split.task_module(%d)" % chunks)
    passes.append({"pass": "split_mesh_lanes", "chunks": chunks, "vmax": vmax, "pmax": pmax, "version": MSL.VERSION})
    if not any(p["pass"] == "pack_mesh_struct" for p in passes):
        passes.append({"pass": "pack_mesh_struct", "level": "msl"})
    os.makedirs(tmp, exist_ok=True)
    base = os.path.join(tmp, hashlib.sha256(name.encode()).hexdigest()[:16])
    open(base + ".spv", "wb").write(spv.to_bytes(mesh))
    rc, out, err, dt = R.run([R.SPIRV_CROSS, base + ".spv", *R.RECIPE["cross"], "--msl-version",
                              str(R.RECIPE["msl_version"]), *extra, "--output", base + ".metal"], R.RECIPE["cross_timeout"])
    if rc != 0:
        raise RuntimeError("spirv-cross: " + (err or b"").decode("utf-8", "replace")[-400:])
    text = open(base + ".metal", encoding="utf-8", errors="replace").read()
    for ext in (".spv", ".metal"):
        os.remove(base + ext)
    fixed, _ = R.msl_fixups(text, passes)
    return (fixed if fixed is not None else text), [p["pass"] for p in passes], rep, task


def object_key(task):
    blob = spv.to_bytes(task)
    return hashlib.sha256(json.dumps({"spv": hashlib.sha256(blob).hexdigest(), "recipe": R.RECIPE,
                                      "tools": R.tool_versions()}, sort_keys=True).encode()).hexdigest()


def build(out, spv_dir, name, row, outputs="staged", mutate=None):
    r = {"name": name}
    tmp = os.path.join(out, "tmp", str(os.getpid()))
    msl, names, rep, task = cross_split(spv_dir, name, row, tmp, mutate)
    r["split"] = {k: v for k, v in rep.items() if k != "lane_map"}
    okey = object_key(task)
    if os.path.basename(row[12]) != okey + ".metallib":
        raise RuntimeError("object library of the row (%s) is not this recipe's (%s)" % (row[12], okey))
    tg, arrays = P.tg_bytes(msl)
    if outputs == "private":
        msl, why = privatize_split(msl, rep["lane_map"])
        if msl is None:
            raise RuntimeError("private outputs: " + why)
        names.append("private_mesh_outputs_split")
    elif tg is not None and P.over(tg, P.mesh_bytes(msl)):
        msl, npk = P.pack(msl, arrays)
        names.append("pack_threadgroup_vec3")
    tg2 = P.tg_bytes(msl)[0]
    if tg2 is None or P.over(tg2, P.mesh_bytes(msl)):
        raise RuntimeError("threadgroup + mesh outputs over the limits (%s)" % tg2)
    plan = R.msl_plan(msl)
    push = plan.get("push")
    tables = ",".join("%d:%d" % (int(k) - 1, v) for k, v in sorted(plan["sets"].items(), key=lambda kv: int(kv[0]))
                      if int(k) < 30) or "-"
    if str(push if push is not None else "-") != row[16] or tables != row[17]:
        raise RuntimeError("binding plan push %s tables %s differs from the row's %s / %s" % (push, tables, row[16], row[17]))
    new, info = MP.apply(msl, PASSES)
    names += [p for p in PASSES if p in info and any(v for k, v in info[p].items() if k != "why" and isinstance(v, int))]
    key = hashlib.sha256((VERSION + "\n" + ",".join(PASSES) + "\n" + new).encode()).hexdigest()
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
    r.update(status="ok", key=key, metallib=lib, passes=names, tg_bytes=P.tg_bytes(new)[0], push=push, tables=tables)
    return r


def overlay_row(row, r):
    f = list(row) + ["-"] * max(0, 28 - len(row))
    f[1] = r["key"]
    f[8] = ",".join(r["passes"])
    f[11] = os.path.relpath(r["metallib"], P.STORE_ROOT)
    return f[: len(row)] if len(row) >= 18 else f


def rows(out, names, outputs="staged", mutate=None):
    out = os.path.abspath(out)
    os.makedirs(out, exist_ok=True)
    spv_dir = os.path.join(out, "spv")
    meta = w64l.translate(spv_dir, names, ["--lanes-keep-threads"])
    head, store = P.manifest_rows()
    res = []
    for n in names:
        row = store.get(n)
        if row is None or len(row) < 18 or row[10] != "split64":
            res.append({"name": n, "status": "not a split64 store row"})
        elif not meta.get(n):
            res.append({"name": n, "status": "translate_fail"})
        elif (meta[n].get("local_size") or [0])[0] != MESH_THREADS:
            res.append({"name": n, "status": "threads %s" % meta[n].get("local_size")})
        else:
            try:
                res.append(build(out, spv_dir, n, row, outputs, mutate))
            except (MS.SplitError, RuntimeError, ValueError) as e:
                res.append({"name": n, "status": "error", "error": str(e)[:400]})
        print(json.dumps({k: v for k, v in res[-1].items() if k != "metallib"}), flush=True)
    with open(os.path.join(out, "w64sl.jsonl"), "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    rel_root = os.path.relpath(P.STORE_ROOT, out)
    ok = [r for r in res if r["status"] == "ok"]
    with open(os.path.join(out, "overlay.tsv.part"), "w") as f:
        for h in head:
            f.write(re.sub(r"root=\S+", "root=" + rel_root, h) if "root=" in h else h)
        for r in ok:
            f.write("\t".join(overlay_row(store[r["name"]], r)) + "\n")
    os.replace(os.path.join(out, "overlay.tsv.part"), os.path.join(out, "overlay.tsv"))
    print("# %d of %d rows -> %s" % (len(ok), len(names), os.path.join(out, "overlay.tsv")), file=sys.stderr)
    return 0 if len(ok) == len(names) else 1


def overlay_lookup(overlay, name):
    root = None
    for line in open(overlay):
        if line.startswith("#"):
            m = re.search(r"root=(\S+)", line)
            if m:
                root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(overlay)), m.group(1)))
            continue
        f = line.rstrip("\n").split("\t")
        if f[0] == name:
            return f, root
    return None, root


def shipped_row(name):
    for line in open(DEFAULTS):
        p = line.split()
        if len(p) == 2 and p[0] == "overlay" and os.path.exists(os.path.join(SS.PORT, p[1])):
            f, root = overlay_lookup(os.path.join(SS.PORT, p[1]), name)
            if f:
                return os.path.join(SS.PORT, p[1]), f, root
    head, store = P.manifest_rows()
    return os.path.join(P.STORE, "manifest.tsv"), store[name], P.STORE_ROOT


def split_row_msl(overlay, f, root):
    """The MSL of a split row's mesh library: its .metal.gz, or (a mesh_tg_pack row: no source kept) the store split
    rebuilt and packed, accepted only when its key equals the library's name; a store split row without source is
    rebuilt from the store and accepted only when the recompiled library is byte-equal (W64SL_PACK_REBUILT=1 then packs
    its threadgroup arrays, for a capture variant that is over the limit)."""
    if len(f) < 18 or f[10] != "split64":
        raise RuntimeError("%s: not a split64 row in %s" % (f[0], overlay))
    lib = os.path.normpath(os.path.join(root, f[11]))
    gz = lib[: -len(".metallib")] + ".metal.gz"
    if os.path.exists(gz):
        with gzip.open(gz, "rt") as g:
            return g.read(), lib, "metal.gz"
    head, store = P.manifest_rows()
    tmp = os.path.join(TREE, "tmp", str(os.getpid()))
    if f[8].split(",")[-1] != "pack_threadgroup_vec3":
        if store.get(f[0], [None] * 12)[11:12] != [f[11]]:
            raise RuntimeError("%s: no source beside %s and not a store split row" % (f[0], lib))
        msl, passes, base = P.cross(f[0], store[f[0]], tmp)
        if msl is None:
            raise RuntimeError("%s: the store split row does not cross" % f[0])
        src = os.path.join(tmp, hashlib.sha256(f[0].encode()).hexdigest()[:8] + "_rebuilt.metal")
        SS.compile_msl(msl, src)
        built = src[: -len(".metal")] + ".metallib"
        same = open(built, "rb").read() == open(lib, "rb").read()
        os.remove(src)
        os.remove(built)
        if not same:
            raise RuntimeError("%s: the rebuilt store split library is not %s" % (f[0], os.path.basename(lib)))
        if os.environ.get("W64SL_PACK_REBUILT"):
            tg, arrays = P.tg_bytes(msl)
            msl, _ = P.pack(msl, arrays)
            return msl, lib, "rebuilt (library bytes equal), threadgroup arrays packed"
        return msl, lib, "rebuilt (library bytes equal)"
    msl, passes, base = P.cross(f[0], store[f[0]], tmp)
    tg, arrays = P.tg_bytes(msl)
    packed, n = P.pack(msl, arrays)
    key = hashlib.sha256((P.VERSION + "\n" + packed).encode()).hexdigest()
    if os.path.basename(lib) != key + ".metallib":
        raise RuntimeError("%s: rebuilt mesh_tg_pack source key %s is not %s" % (f[0], key, os.path.basename(lib)))
    return packed, lib, "rebuilt (key equal)"


def variant(name, spec):
    if spec == "shipped":
        overlay, f, root = shipped_row(name)
    elif spec.startswith("row:"):
        overlay = os.path.abspath(spec[4:])
        f, root = overlay_lookup(overlay, name)
        if f is None:
            raise RuntimeError("%s not in %s" % (name, overlay))
    else:
        raise ValueError("unknown variant " + spec)
    msl, lib, how = split_row_msl(overlay, f, root)
    obj = os.path.normpath(os.path.join(P.STORE_ROOT, f[12]))
    return msl, {"overlay": os.path.relpath(overlay, SS.PORT), "mesh_lib": os.path.relpath(lib, SS.PORT), "source": how,
                 "object_lib": os.path.relpath(obj, SS.PORT), "chunks": int(f[13]), "vmax": int(f[14]),
                 "pmax": int(f[15]), "passes": f[8]}, obj


WIDTH = {"float4": 4, "float3": 3, "packed_float3": 3, "float2": 2, "float": 1, "uint4": 4, "uint3": 3, "uint2": 2,
         "uint": 1, "int4": 4, "int3": 3, "int2": 2, "int": 1}


def privatize_split(msl, lane_map):
    """Private mesh outputs for a lanes split row: each staged output array (written in the epilogue at two index
    variables, slot 0's then slot 1's) becomes two thread variables, and the copy section runs once per slot: slot k of
    thread t emits its vertex at vt[L_k] >> 8 & 127 when that tag's emit bit is set, its primitive at pn[L_k] >> 24
    when not 255 (L_k = w64p_msl.LANE0 + 32 k, checked against the split's lane map). No staged vertex array is left
    (threadgroup memory: the tags and the counts)."""
    want = [[((t >> 5) << 6) + (t & 31) + 32 * k for t in range(128)] for k in (0, 1)]
    if lane_map != want:
        return None, "lane map is not LANE0 / LANE0 + 32"
    arrays = MOP.staged_arrays(msl)
    if not arrays:
        return None, "no staged outputs"
    s0, lp0, rp0, bs0, be0 = mspeed.functions(msl)["main0"]
    body = msl[bs0:be0]
    if not re.search(r"threadgroup spvUnsafeArray<uint, 128> split_vt;", body) or \
            not re.search(r"threadgroup spvUnsafeArray<uint, 128> split_pn;", body):
        return None, "no split_vt / split_pn in main0"
    ca, cz = W._copy_section(body)
    copy = body[ca:cz]
    out = msl[:bs0] + body[:ca]
    pairs = {}
    for name, t, n in arrays:
        e = re.escape(name)
        idx = []
        for m in re.finditer(r"(?<![.\w])" + e + r"\[(\w+)\]", out):
            if m.group(1) not in idx:
                idx.append(m.group(1))
        kind = "p" if re.search(r"(?<![.\w])" + e + r"\[spvPI\]", copy) else "v"
        if len(idx) != 2 or any(not re.fullmatch(r"_\d+", i) for i in idx) or pairs.setdefault(kind, idx) != idx:
            return None, "%s: index variables %s" % (name, idx[:6])
        i0, i1 = idx
        decl = "threadgroup spvUnsafeArray<%s, %d> %s;" % (t, n, name)
        param = "threadgroup spvUnsafeArray<%s, %d>& %s" % (t, n, name)
        uses = len(re.findall(r"(?<![.\w])" + e + r"\b", out))
        n_decl = out.count(decl)
        n_param = len(re.findall(re.escape(param) + r"(?=[,)])", out))
        n_sub = len(re.findall(r"(?<![.\w])" + e + r"\[(?:%s|%s)\]" % (i0, i1), out))
        n_arg = len(re.findall(r"(?<=[(,] )" + e + r"(?=[,)])|(?<=\()" + e + r"(?=[,)])", out))
        member = len(re.findall(r"^\s*\w+ " + e + r"(?: \[\[[^\]]*\]\])?;", out, re.M))
        if n_decl != 1 or n_decl + n_param + n_sub + n_arg + member != uses:
            return None, "%s: %d uses, %d explained" % (name, uses, n_decl + n_param + n_sub + n_arg + member)
        out = out.replace(decl, "%s %s_0 = {};\n    %s %s_1 = {};" % (t, name, t, name))
        out = re.sub(re.escape(param) + r"(?=[,)])", "thread %s& %s_0, thread %s& %s_1" % (t, name, t, name), out)
        out = re.sub(r"(?<![.\w])" + e + r"\[" + i0 + r"\]", name + "_0", out)
        out = re.sub(r"(?<![.\w])" + e + r"\[" + i1 + r"\]", name + "_1", out)
        out = re.sub(r"(?<=[(,] )" + e + r"(?=[,)])|(?<=\()" + e + r"(?=[,)])", "%s_0, %s_1" % (name, name), out)
    if set(pairs) != {"v", "p"} or pairs["v"] == pairs["p"]:
        return None, "vertex / primitive index variables %s" % pairs
    names = [nm for nm, _, _ in arrays]
    va, pa = "    const uint spvVI = gl_LocalInvocationIndex;\n", "    const uint spvPI = gl_LocalInvocationIndex;\n"
    vc, pc = "    if (gl_LocalInvocationIndex < spvMeshSizes.x)\n", "    if (gl_LocalInvocationIndex < spvMeshSizes.y)\n"
    if any(copy.count(x) != 1 for x in (va, pa, vc, pc)):
        return None, "copy section"
    head_end = copy.index(va)
    head, per = copy[:head_end], copy[head_end:]
    slots = []
    for k in (0, 1):
        lane = W.LANE0 if k == 0 else "(%s + 32u)" % W.LANE0
        p = per.replace(va, "    const uint spvL = %s;\n    const uint spvVT = split_vt[spvL & 127u];\n"
                            "    const uint spvVI = (spvVT >> 8u) & 127u;\n" % lane)
        p = p.replace(vc, "    if (spvL < 128u && (spvVT & 32768u) != 0u && spvVI < spvMeshSizes.x)\n")
        p = p.replace(pa, "    const uint spvPI = split_pn[spvL & 127u] >> 24u;\n")
        p = p.replace(pc, "    if (spvL < 128u && spvPI != 255u && spvPI < spvMeshSizes.y)\n")
        for nm in names:
            p = re.sub(r"(?<![.\w])" + re.escape(nm) + r"\[(?:spvVI|spvPI)\]", "%s_%d" % (nm, k), p)
        for nm in names:
            if re.search(r"(?<![.\w])" + re.escape(nm) + r"\b(?!_[01])", p):
                return None, "copy section: other use of " + nm
        if "gl_LocalInvocationIndex" in p.replace(lane, ""):
            return None, "copy section reads the thread index"
        slots.append("    {\n" + p + "    }\n")
    return out + head + "".join(slots) + body[cz:] + msl[be0:], None


def capture_split(msl, chunks, vmax, pmax, keep_attrs=False):
    """Records the mesh outputs of each (original group, chunk) in SPIRV-Cross's copy section (staged or private):
    header (vertex count, primitive count, 0x5eed5eed) after the barrier that ends the program, each vertex where it is
    set (position + every attribute, as bits, from the values the copy assigns; columns by location) and each primitive
    where it is set (three indices, cull flag); record (linear original group * chunks + chunk) of buffer 30. The user
    attributes then leave the mesh object (as w64s.py): with every attribute live, threadgroup + mesh output size is
    over Metal's limit for a staged row (a real fragment reads fewer). A capture variant is for the comparison only;
    time the rows without it."""
    s, lp, rp, bs, be = mspeed.functions(msl)["main0"]
    sig, body = msl[lp:rp], msl[bs:be]
    pm = re.search(r"const object_data (\w+)& (\w+) \[\[payload\]\]", sig)
    if not pm:
        raise ValueError("capture_split: no payload parameter")
    st = re.search(r"struct %s\n\{\n\s*uint3 (\w+);\n\s*uint3 (\w+);\n\};" % re.escape(pm.group(1)), msl)
    if not st:
        raise ValueError("capture_split: payload is not two uint3")
    pv = re.search(r"struct spvPerVertex\n\{\n(.*?)\n\};", msl, re.S)
    mm = re.search(r"mesh<spvPerVertex, spvPerPrimitive, (\d+), (\d+), topology::triangle>", msl)
    if not pv or not mm or (int(mm.group(1)), int(mm.group(2))) != (vmax, pmax):
        raise ValueError("capture_split: mesh declaration is not %d / %d" % (vmax, pmax))
    loc, width = {}, {}
    for t, member, attr in re.findall(r"^\s*(\w+) (\w+) \[\[(\w+(?:\(locn\d+\))?)\]\];", pv.group(1), re.M):
        loc[member] = -1 if attr == "position" else int(re.search(r"\d+", attr).group(0))
        if t not in WIDTH:
            raise ValueError("capture_split: vertex member %s %s" % (t, member))
        width[member] = WIDTH[t]
    order = sorted(loc, key=lambda m_: loc[m_])
    offs, vw = {}, 0
    for m_ in order:
        offs[m_] = vw
        vw += width[m_]
    rec = 8 + vmax * vw + pmax * 4
    pay = pm.group(2)
    head = ["    uint3 spG = %s.%s; uint3 spN = %s.%s;" % (pay, st.group(1), pay, st.group(2)),
            "    device uint* mo = _mout + (((spG.z * spN.y + spG.y) * spN.x + spG.x) * %du + gl_WorkGroupID.x) * %du;" % (chunks, rec),
            "    if (gl_LocalInvocationIndex == 0) { mo[0] = spvMeshSizes.x; mo[1] = spvMeshSizes.y; mo[2] = 0x5eed5eedu; }"]
    a_ = "    threadgroup_barrier(mem_flags::mem_threadgroup);\n    if (spvMeshSizes.y == 0)"
    if body.count(a_) != 1:
        raise ValueError("capture_split: no single end-of-program barrier")
    body = body.replace(a_, "    threadgroup_barrier(mem_flags::mem_threadgroup);\n" + "\n".join(head) + "\n    if (spvMeshSizes.y == 0)", 1)
    comp = "xyzw"
    nv = np_ = 0

    def vblock(m):
        nonlocal nv
        blk = m.group(0)
        sets = dict(re.findall(r"\n\s*spvV\.(\w+) = ([^;]+);", blk))
        if sorted(sets) != sorted(loc):
            raise ValueError("capture_split: a copy block does not set every vertex member")
        L = ["        {", "        device uint* r = mo + 8u + spvVI * %du;" % vw]
        for m_ in order:
            w, o, ex = width[m_], offs[m_], sets[m_]
            if w == 1:
                L.append("        r[%d] = as_type<uint>(%s);" % (o, ex))
            else:
                L.append("        " + " ".join("r[%d] = as_type<uint>((%s).%s);" % (o + j, ex, comp[j]) for j in range(w)))
        L.append("        }")
        nv += 1
        return blk[: -len(m.group(1))] + "\n".join(L) + "\n" + m.group(1)

    def pblock(m):
        nonlocal np_
        blk = m.group(0)
        ix = dict(re.findall(r"spvMesh\.set_index\(spvPI \* 3u \+ (\d)u, ([^;]+)\);", blk))
        cu = re.findall(r"spvP\.gl_CullPrimitiveEXT = ([^;]+);", blk)
        if sorted(ix) != ["0", "1", "2"] or len(cu) != 1:
            raise ValueError("capture_split: primitive copy block")
        L = ["        {", "        device uint* r = mo + %du + spvPI * 4u;" % (8 + vmax * vw),
             "        r[0] = uint(%s); r[1] = uint(%s); r[2] = uint(%s); r[3] = uint(%s);" % (
                 ix["0"], ix["1"], ix["2"], cu[0]), "        }"]
        np_ += 1
        return blk[: -len(m.group(1))] + "\n".join(L) + "\n" + m.group(1)

    body = re.sub(r"spvPerVertex spvV = \{\};(?:(?!spvMesh\.set_vertex).)*?(        spvMesh\.set_vertex\(spvVI, spvV\);)",
                  vblock, body, flags=re.S)
    body = re.sub(r"spvMesh\.set_index\(spvPI \* 3u \+ 0u(?:(?!spvMesh\.set_primitive\().)*?(        spvMesh\.set_primitive\(spvPI, spvP\);)",
                  pblock, body, flags=re.S)
    if nv == 0 or nv != np_:
        raise ValueError("capture_split: %d vertex and %d primitive copy blocks" % (nv, np_))
    if not keep_attrs:
        body = re.sub(r"\n\s*spvV\.m_\d+ = [^;]+;", "", body)
    msl = msl[:bs] + body + msl[be:]
    if not keep_attrs:
        msl = msl.replace(pv.group(1), re.sub(r"\n\s*\w+ m_\d+ \[\[user\(locn\d+\)\]\];", "", "\n" + pv.group(1))[1:], 1)
    s, lp, rp, bs, be = mspeed.functions(msl)["main0"]
    msl = msl[:rp - 1] + ", device uint* _mout [[buffer(30)]]" + msl[rp - 1:]
    layout = {"record_words": rec, "vertex_words": vw, "columns": [(loc[m_], width[m_]) for m_ in order], "vmax": vmax,
              "pmax": pmax, "chunks": chunks}
    return msl, layout


def compare(layout, groups, fa, fb):
    from array import array
    wa, wb = array("I"), array("I")
    wa.frombytes(open(fa, "rb").read())
    wb.frombytes(open(fb, "rb").read())
    rec, vw, vmax, pmax = layout["record_words"], layout["vertex_words"], layout["vmax"], layout["pmax"]
    if len(wa) != len(wb) or len(wa) != groups * layout["chunks"] * rec:
        return {"error": "sizes differ"}, []
    st = {"records": groups * layout["chunks"], "words_differ": 0, "v": 0, "p": 0, "v_nonzero_words": 0,
          "chunks_used": 0, "bad_magic": 0}
    first = []
    for r in range(groups * layout["chunks"]):
        o = r * rec
        if wa[o + 2] != 0x5eed5eed or wb[o + 2] != 0x5eed5eed:
            st["bad_magic"] += 1
        nv, np_ = min(wa[o], vmax), min(wa[o + 1], pmax)
        st["v"] += nv
        st["p"] += np_
        st["chunks_used"] += np_ > 0
        st["v_nonzero_words"] += sum(1 for x in wa[o + 8:o + 8 + nv * vw] if x)
        if wa[o:o + rec] != wb[o:o + rec]:
            for j in range(rec):
                if wa[o + j] != wb[o + j]:
                    st["words_differ"] += 1
                    if len(first) < 5:
                        first.append({"record": r, "word": j, "a": wa[o + j], "b": wb[o + j]})
    return st, first


def user_locations(msl):
    pv = re.search(r"struct spvPerVertex\n\{\n(.*?)\n\};", msl, re.S)
    return [int(l) for l in re.findall(r"\[\[user\(locn(\d+)\)\]\]", pv.group(1))]


def input_files(inp, input_dir, name, owners_path):
    if inp == "zero":
        return None
    own = w64p_owners(owners_path)
    if (inp, name) not in own:
        raise SystemExit("refused: input %s is not listed for %s in %s" % (inp, name, owners_path))
    meta = json.load(open(os.path.join(input_dir, inp + ".meta.json")))
    if meta.get("owner") != name:
        raise SystemExit("refused: input %s was captured for %s, not %s" % (inp, meta.get("owner"), name))
    return meta


def w64p_owners(path):
    if not path or not os.path.exists(path):
        return set()
    return {tuple(l.rstrip("\n").split("\t")[:2]) for l in open(path) if l.strip() and not l.startswith("#")}


def ab(work, name, variants, inputs, groups, reps, max_ms, owners_path, input_dir, keep_out=False, keep_keys=()):
    os.makedirs(work, exist_ok=True)
    tag = hashlib.sha256(name.encode()).hexdigest()[:10]
    res = {"name": name, "variants": dict(variants), "groups": groups}
    metas = {inp: input_files(inp, input_dir, name, owners_path) for inp in inputs}
    built, layout0 = [], None
    for key, spec in variants:
        msl, info, obj = variant(name, spec)
        res["info_" + key] = info
        safe, _ = mspeed.safe(msl)
        safe, ncap = tmem.loop_cap(safe)
        res["loop_caps_" + key] = ncap
        cap, layout = capture_split(safe, info["chunks"], info["vmax"], info["pmax"], key in keep_keys)
        if layout0 is None:
            layout0 = layout
        elif layout != layout0:
            raise RuntimeError("output layout of %s differs from the first variant's" % key)
        path = os.path.join(work, "%s.%s.time.metal" % (tag, key))
        res["metal_s_" + key] = round(SS.compile_msl(safe, path), 1)
        cpath = os.path.join(work, "%s.%s.cap.metal" % (tag, key))
        SS.compile_msl(cap, cpath)
        built.append((key, path[: -len(".metal")] + ".metallib", obj, msl, cpath[: -len(".metal")] + ".metallib"))
    res["layout"] = {k: layout0[k] for k in ("record_words", "vertex_words", "vmax", "pmax", "chunks")}
    import shutil
    warm = built[0][1][: -len(".metallib")] + ".warm.metallib"
    late = built[0][1][: -len(".metallib")] + ".late.metallib"
    shutil.copyfile(built[0][1], warm)
    shutil.copyfile(built[0][1], late)
    libs = [warm] + [b[1] for b in built] + [late] + [b[4] for b in built]
    objs = [built[0][2]] + [b[2] for b in built] + [built[0][2]] + [b[2] for b in built]
    res["inputs"] = {}
    never = w64p.never_pairs()
    for inp in inputs:
        if (name, inp) in never:
            res["inputs"][inp] = {"skipped": "shader/input pair that locked the GPU (never_pairs.tsv)"}
            continue
        prefix = os.path.join(work, "%s.%s" % (tag, inp))
        meta = metas[inp]
        if meta:
            grid = list(meta["grid"])
            job = SS.mesh_job(built[0][3], libs, "zero", groups, reps, prefix, layout0["record_words"])
            job["push"] = json.load(open(os.path.join(input_dir, inp + ".push.json")))
            job["heap_image"] = os.path.join(input_dir, inp + ".heap")
            job["hash_words"] = os.path.join(input_dir, inp + ".hash")
            job["heap_bytes"] = max(job["heap_bytes"], (meta["heap_bytes"] + 4095) & ~4095)
            job["textures"] = max(16, meta.get("textures", 16))
            if meta.get("cap_textures"):
                job["cap_textures"] = meta["cap_textures"]
        else:
            grid = [groups, 1, 1]
            job = SS.mesh_job(built[0][3], libs, "zero", groups, reps, prefix, layout0["record_words"])
        ngroups = grid[0] * grid[1] * grid[2]
        out_mb = ngroups * layout0["chunks"] * layout0["record_words"] * 4 * len(built) / 2**20
        if out_mb > MAX_OUT_MB:
            raise SystemExit("refused: %s: %d groups make %.0f MiB of capture files (limit %d); probe fewer variants"
                             % (inp, ngroups, out_mb, MAX_OUT_MB))
        job["grid"] = grid
        job["groups"] = ngroups
        job["out_bytes"] = ngroups * layout0["chunks"] * layout0["record_words"] * 4
        job["object_libs"] = objs
        job["out_write"] = [i >= len(libs) - len(built) for i in range(len(libs))]
        job["no_fragment_inputs"] = job["out_write"]
        if keep_keys:
            ck = [b[0] in keep_keys for b in built]
            job["no_fragment_inputs"] = [not (i >= len(libs) - len(built) and ck[i - (len(libs) - len(built))]) for i in range(len(libs))]
            job["locations"] = user_locations(built[0][3])
        job["payload_bytes"] = 24
        job["mesh_threads"] = [MESH_THREADS] * len(libs)
        if max_ms:
            job["max_ms"] = max_ms
        jp = prefix + ".job.json"
        json.dump(job, open(jp, "w"))
        r = subprocess.run([SS.SLOT, PROBE, jp], capture_output=True, text=True)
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
        ri = {"grid": grid, "us_warm": times[os.path.basename(warm)], "us_late": times[os.path.basename(late)]}
        fa = "%s.%s.out" % (prefix, os.path.basename(built[0][4]))
        for key, lib, _, _, clib in built:
            b = os.path.basename(lib)
            ri["us_" + key] = times[b]
            ri["mem_" + key] = mem.get(b)
            ri["us_cap_" + key] = times[os.path.basename(clib)]
            fb = "%s.%s.out" % (prefix, os.path.basename(clib))
            if key == built[0][0]:
                ri["first_variant"], _ = compare(layout0, ngroups, fa, fa)
            else:
                ri["cmp_" + key], ri["diff_" + key] = compare(layout0, ngroups, fa, fb)
        for key, lib, _, _, clib in built:
            ri.setdefault("out_files", {})[key] = "%s.%s.out" % (prefix, os.path.basename(clib))
        for f in os.listdir(work):
            if f.startswith(tag + "." + inp) and f.endswith(".trace"):
                os.remove(os.path.join(work, f))
            elif f.startswith(tag + "." + inp) and f.endswith(".out") and not (keep_out and os.path.join(work, f) in ri["out_files"].values()):
                os.remove(os.path.join(work, f))
        res["inputs"][inp] = ri
    return res


def mutate_strip(words):
    """Self-test mutant of a prepared lanes program (zero input stays the only input): from OpSetMeshOutputsEXT on, the
    counts are 128 vertices / 126 primitives, every lane's vertex and primitive conditions true, console lane L's
    position (L, 0, 0, 1) and its triangle (L, L+1, L+2) (packed as the translator packs it, cull bit 0). The split
    must then emit, over its chunks, exactly the 126 triangles of a strip: every slot of every thread takes part."""
    lines = MS.disassemble(words).split("\n")
    smo = next(i for i, l in enumerate(lines) if "OpSetMeshOutputsEXT" in l)
    fend = next(i for i in range(smo, len(lines)) if re.match(r"\s*OpFunctionEnd", lines[i]))
    V, Pc = re.match(r"\s*OpSetMeshOutputsEXT (%\w+) (%\w+)", lines[smo]).groups()
    bi = {m.group(2): m.group(1) for m in (re.match(r"\s*OpDecorate (%\w+) BuiltIn (\w+)", l) for l in lines) if m}
    ty = {}
    for l in lines:
        m = re.match(r"\s*(%\w+) = (OpType\w+)(?: (.*))?$", l)
        if m:
            ty.setdefault((m.group(2), m.group(3) or ""), m.group(1))
    uint, boolt, flt = ty[("OpTypeInt", "32 0")], ty[("OpTypeBool", "")], ty[("OpTypeFloat", "32")]
    v4 = ty[("OpTypeVector", flt + " 4")]
    defs = {m.group(1): i for i, m in ((i, DEF_RE_(l)) for i, l in enumerate(lines)) if m}
    region = range(smo + 1, fend)
    out_vars = {m.group(1) for m in (re.match(r"\s*(%\w+) = OpVariable %\w+ Output", l) for l in lines) if m}
    slots, pos_store, idx_store = [], {}, {}
    chain = {}
    for i in region:
        m = re.match(r"\s*(%\w+) = OpAccessChain %\w+ (%\w+) (%\w+)", lines[i])
        if m and m.group(2) in out_vars:
            if m.group(3) not in slots:
                slots.append(m.group(3))
            chain[m.group(1)] = (m.group(2), slots.index(m.group(3)))
    if len(slots) != 2:
        raise RuntimeError("mutant: %d slot ids" % len(slots))
    src = []
    for L in slots:
        x = L
        while x in defs and defs[x] > smo and "OpCopyObject" in lines[defs[x]]:
            x = lines[defs[x]].split()[-1]
        if x in defs and defs[x] > smo:
            raise RuntimeError("mutant: slot id %s is computed in the epilogue" % L)
        src.append(x)
    swap = {}
    for i in region:
        m = re.match(r"\s*OpStore (%\w+) (%\w+)$", lines[i])
        if m and m.group(1) in chain:
            var, k = chain[m.group(1)]
            if var == bi["Position"]:
                pos_store[i] = k
            elif var == bi["PrimitiveTriangleIndicesEXT"]:
                idx_store[k] = m.group(2)
        m = re.match(r"\s*(%\w+) = OpULessThan %\w+ (%\w+) (%\w+)$", lines[i])
        if m and m.group(2) in slots and m.group(3) in (V, Pc):
            cond = m.group(1)
            for j in region:
                a = re.match(r"\s*%\w+ = OpLogicalAnd %\w+ (%\w+) (%\w+)$", lines[j])
                if a and cond in a.groups():
                    other = a.group(1) if a.group(2) == cond else a.group(2)
                    swap[(j, other)] = "%mt_true"
    if sorted(pos_store.values()) != [0, 1] or sorted(idx_store) != [0, 1]:
        raise RuntimeError("mutant: position / index stores per slot not found")
    packed = {}
    for k, root in idx_store.items():
        need, stack, ext = set(), [root], set()
        while stack:
            x = stack.pop()
            if x in need:
                continue
            need.add(x)
            if x in defs and defs[x] > smo:
                for t in re.findall(r"%\w+", lines[defs[x]].split("=", 1)[1]):
                    stack.append(t)
            elif x in defs and not re.search(r"= Op(Constant|Type)", lines[defs[x]]):
                ext.add(x)
        if len(ext) != 1:
            raise RuntimeError("mutant: slot %d triangle has inputs %s" % (k, sorted(ext)))
        packed[k] = ext.pop()
    new = list(lines)
    for i in region:
        ln = new[i]
        for (j, other), rep_ in swap.items():
            if j == i:
                ln = re.sub(re.escape(other) + r"\b", rep_, ln)
        if i in pos_store:
            ln = re.sub(r"(OpStore %\w+ )%\w+$", r"\g<1>%%mt_pos_%d" % pos_store[i], ln)
        for k, pk in packed.items():
            ln = re.sub(re.escape(pk) + r"\b", "%%mt_tri_%d" % k, ln)
        ln = re.sub(re.escape(V) + r"\b", "%mt_u128", ln)
        ln = re.sub(re.escape(Pc) + r"\b", "%mt_u126", ln)
        new[i] = ln
    ins = []
    for k in (0, 1):
        s_ = src[k]
        ins += ["%%mt_f_%d = OpConvertUToF %s %s" % (k, flt, s_),
                "%%mt_pos_%d = OpCompositeConstruct %s %%mt_f_%d %%mt_f0 %%mt_f0 %%mt_f1" % (k, v4, k),
                "%%mt_a_%d = OpIAdd %s %s %%mt_u1" % (k, uint, s_), "%%mt_b_%d = OpIAdd %s %s %%mt_u2" % (k, uint, s_),
                "%%mt_as_%d = OpShiftLeftLogical %s %%mt_a_%d %%mt_u10" % (k, uint, k),
                "%%mt_bs_%d = OpShiftLeftLogical %s %%mt_b_%d %%mt_u20" % (k, uint, k),
                "%%mt_t0_%d = OpBitwiseOr %s %s %%mt_as_%d" % (k, uint, s_, k),
                "%%mt_tri_%d = OpBitwiseOr %s %%mt_t0_%d %%mt_bs_%d" % (k, uint, k, k)]
    new[smo] = "OpSetMeshOutputsEXT %mt_u128 %mt_u126\n" + "\n".join(ins)
    consts = ["%%mt_u%d = OpConstant %s %d" % (v, uint, v) for v in (1, 2, 10, 20, 126, 128)]
    consts += ["%%mt_f0 = OpConstant %s 0" % flt, "%%mt_f1 = OpConstant %s 1" % flt, "%%mt_true = OpConstantTrue %s" % boolt]
    first_fn = next(i for i, l in enumerate(new) if re.match(r"\s*%\w+ = OpFunction ", l))
    new[first_fn:first_fn] = consts
    return MS.assemble("\n".join(MS.hoist_types("\n".join(new).split("\n"))))


def DEF_RE_(line):
    return MS.DEF_RE.match(line)


def strip_check(layout, groups, path):
    """The mutant's captured chunks against the strip: per original group the union over its chunks of emitted
    triangles, as corner positions, must be the 126 triangles (L, L+1, L+2) with cull 0; every index below its chunk's
    vertex count, vertex count <= vmax."""
    import struct
    from array import array
    w = array("I")
    w.frombytes(open(path, "rb").read())
    rec, vw, vmax, pmax, ch = layout["record_words"], layout["vertex_words"], layout["vmax"], layout["pmax"], layout["chunks"]
    want = sorted((float(L), float(L + 1), float(L + 2)) for L in range(126))
    bad, used = [], []
    fl = lambda u: struct.unpack("<f", struct.pack("<I", u))[0]  # noqa: E731
    for g in range(groups):
        tris, nchunks = [], 0
        for c in range(ch):
            o = (g * ch + c) * rec
            nv, np_ = w[o], w[o + 1]
            if np_:
                nchunks += 1
            if nv > vmax or np_ > pmax:
                bad.append("group %d chunk %d: counts %d / %d" % (g, c, nv, np_))
                continue
            for p in range(np_):
                q = o + 8 + vmax * vw + p * 4
                i0, i1, i2, cull = w[q:q + 4]
                if max(i0, i1, i2) >= nv or cull:
                    bad.append("group %d chunk %d prim %d: %s" % (g, c, p, (i0, i1, i2, cull)))
                    continue
                tris.append(tuple(fl(w[o + 8 + i * vw]) for i in (i0, i1, i2)))
        used.append(nchunks)
        if sorted(tris) != want:
            bad.append("group %d: %d triangles, %d equal to the strip's" % (g, len(tris), len(set(tris) & set(want))))
    return {"groups": groups, "bad": len(bad), "first_bad": bad[:5], "chunks_used": sorted(set(used))}


def selftest(work, name, groups):
    work = os.path.abspath(work)
    res = {"name": name}
    for o in ("staged", "private"):
        rc = rows(os.path.join(work, "mut-" + o), [name], o, mutate_strip)
        if rc:
            raise RuntimeError("mutant rows (%s) failed" % o)
    r = ab(os.path.join(work, "ab"), name, [("staged", "row:" + os.path.join(work, "mut-staged", "overlay.tsv")),
                                            ("private", "row:" + os.path.join(work, "mut-private", "overlay.tsv"))],
           ["zero"], groups, 2, 2000, None, None, keep_out=True)
    ri = r["inputs"]["zero"]
    res["cmp_private"] = ri["cmp_private"]
    res["us"] = {k: ri["us_" + k] for k in ("staged", "private")}
    for k, f in ri["out_files"].items():
        res["strip_" + k] = strip_check(r["layout"], groups, f)
        os.remove(f)
    with open(os.path.join(work, "selftest.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))
    ok = all(res["strip_" + k]["bad"] == 0 for k in ("staged", "private")) and ri["cmp_private"]["words_differ"] == 0
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("rows", "ab", "selftest"))
    ap.add_argument("args", nargs="*")
    ap.add_argument("--var", action="append", default=[])
    ap.add_argument("--inputs", default="zero")
    ap.add_argument("--groups", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-ms", type=float, default=0)
    ap.add_argument("--owners", default=os.path.join(TREE, "input_owners.tsv"))
    ap.add_argument("--input-dir", default=os.path.join(TREE, "inputs"))
    ap.add_argument("--outputs", default="staged", choices=("staged", "private"))
    ap.add_argument("--keep-attrs", default="", help="variant keys whose capture keeps the mesh attributes live (real emit path)")
    a = ap.parse_args()
    if a.cmd == "rows":
        return rows(a.args[0], a.args[1:], a.outputs)
    if a.cmd == "selftest":
        return selftest(a.args[0], a.args[1], a.groups)
    work, name = a.args
    variants = [tuple(v.split("=", 1)) for v in a.var]
    res = ab(os.path.abspath(work), name, variants, a.inputs.split(","), a.groups, a.reps, a.max_ms, a.owners,
             a.input_dir, keep_keys=tuple(k for k in a.keep_attrs.split(",") if k))
    with open(os.path.join(work, "ab.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
