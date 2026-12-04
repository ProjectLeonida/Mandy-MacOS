#!/usr/bin/env python3
"""Private mesh outputs for split64 rows of the emulated translation (one console lane a thread, round 21).

In a store split64 row (mesh_split.py over the translator's wave64-emulated mesh program) the epilogue of the program
writes lane L's vertex into every staged output array at ONE index variable (the vertex's number in this chunk, from
the walk's tag) and its primitive at another, only when this chunk emits them; SPIRV-Cross's copy section in main0 then
gathers element spvVI / spvPI = the thread index into the mesh object. Each chunk-local index is written by exactly one
lane (the walk numbers first uses), so the gather can be turned around: every staged array becomes one thread
variable, the writing thread remembers its index (spvSplitV / spvSplitP, ~0u when it emits nothing) and the copy
section emits the thread's own values at that index. Values, indices, counts and the cull flag are the ones the staged
form copies; only the threadgroup staging goes (Metal: threadgroup memory = tags, counts, the LDS emulation).
Anything else (another index, a use the pass cannot explain, a write outside the function main0 calls) is refused.

  tgm_split.py rows OUT NAME...       store rows (route split64) rebuilt with the store recipe + this pass:
                                      OUT/overlay.tsv (private rows), OUT/ref/overlay.tsv (the same split staged with
                                      pack_threadgroup_vec3: the comparison reference), OUT/tgm_split.jsonl
  tgm_split.py pso OUT --pair MESH=FRAG[,FRAG...]
                                      store / ref / private pipelines of each MESH with its real fragment rows (G-buffer
                                      formats) and an all-attributes fragment, made by tgm_pso_probe (nothing drawn)
  tgm_split.py ab OUT NAME [--groups G] [--reps R] [--mutant]
                                      ref against private on r18's object + mesh probe (w64sl.ab), zero input; with
                                      --mutant on mutate_strip1's program, plus the strip check of both
  Probes run through tmem_slot.sh, or under a slot already held (TGM_SLOT_HELD=1 under slot_lib's slot_take).
  TGM_NEGATIVE=1 (rows): the private form emits each vertex one index off (negative control for the A/B only).
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PORT, "d3d12_metal", "tools"))
import mesh_tg_pack as P  # noqa: E402
import mesh_out_private as MOP  # noqa: E402
import mspeed  # noqa: E402
import shaderc_msl as R  # noqa: E402

VERSION = "tgm_split 1"
PASS = "private_mesh_outputs_split1"
NONE = "0xffffffffu"


class Refused(Exception):
    pass


def _uses(text, name):
    return re.findall(r"(?<![.\w])" + re.escape(name) + r"\b", text)


def privatize(msl):
    fns = mspeed.functions(msl)
    if "main0" not in fns:
        raise Refused("no main0")
    s0, lp0, rp0, bs0, be0 = fns["main0"]
    body = msl[bs0:be0]
    ca = body.index("    spvMesh.set_primitive_count(")
    copy = body[ca:]
    arrays = MOP.staged_arrays(msl)
    if not arrays:
        raise Refused("no staged outputs")
    kinds, index = {}, {}
    rest = msl[:bs0 + ca]
    for name, t, n in arrays:
        k = "p" if re.search(r"(?<![.\w])" + re.escape(name) + r"\[spvPI\]", copy) else "v"
        if re.search(r"(?<![.\w])" + re.escape(name) + r"\[spvVI\]", copy) and k == "p":
            raise Refused("%s read at both spvVI and spvPI" % name)
        kinds[name] = k
        subs = set(re.findall(r"(?<![.\w])" + re.escape(name) + r"\[(\w+)\]", rest))
        if len(subs) != 1 or not re.fullmatch(r"_\d+", next(iter(subs))):
            raise Refused("%s: index variables %s" % (name, sorted(subs)[:6]))
        iv = next(iter(subs))
        if index.setdefault(k, iv) != iv:
            raise Refused("%s: kind %s indexed by %s and %s" % (name, k, iv, index[k]))
    if set(index) != {"v", "p"} or index["v"] == index["p"]:
        raise Refused("vertex / primitive index variables %s" % index)
    holders = set()
    for name, t, n in arrays:
        param = "threadgroup spvUnsafeArray<%s, %d>& %s" % (t, n, name)
        for fname, (s, lp, rp, bs, be) in fns.items():
            if fname == "main0":
                continue
            if re.search(r"(?<![.\w])" + re.escape(name) + r"\[" + index[kinds[name]] + r"\]", msl[bs:be]):
                if param not in msl[lp:rp]:
                    raise Refused("%s written in %s without its parameter" % (name, fname))
                holders.add(fname)
        decl = "threadgroup spvUnsafeArray<%s, %d> %s;" % (t, n, name)
        uses = len(_uses(msl, name))
        n_decl = msl.count(decl)
        n_param = len(re.findall(re.escape(param) + r"(?=[,)])", msl))
        n_sub = len(re.findall(r"(?<![.\w])" + re.escape(name) + r"\[(?:%s|spvVI|spvPI)\]" % index[kinds[name]], msl))
        n_arg = len(re.findall(r"(?<=[(,] )" + re.escape(name) + r"(?=[,)])|(?<=\()" + re.escape(name) + r"(?=[,)])", msl))
        member = len(re.findall(r"^\s*\w+ " + re.escape(name) + r"(?: \[\[[^\]]*\]\])?;", msl, re.M))
        if n_decl != 1 or body.count(decl) != 1 or n_decl + n_param + n_sub + n_arg + member != uses:
            raise Refused("%s: %d uses, %d explained" % (name, uses, n_decl + n_param + n_sub + n_arg + member))
    if len(holders) != 1:
        raise Refused("staged outputs written in %s" % sorted(holders))
    holder = holders.pop()
    calls = re.findall(r"(?<![.\w])" + re.escape(holder) + r"\(", msl)
    hs, hlp, hrp, hbs, hbe = fns[holder]
    if len(calls) != 2 or len(re.findall(r"(?<![.\w])" + re.escape(holder) + r"\(", body)) != 1:
        raise Refused("%s is not called once, from main0" % holder)
    for v in ("spvVI", "spvPI"):
        if copy.count("const uint %s = gl_LocalInvocationIndex;" % v) != 1:
            raise Refused(v + " is not the thread index")
    for c, s in (("x", "spvVI"), ("y", "spvPI")):
        if copy.count("    if (gl_LocalInvocationIndex < spvMeshSizes.%s)\n" % c) != 1:
            raise Refused("copy condition for " + s)
    hbody = msl[hbs:hbe]
    nset = {"v": 0, "p": 0}

    def mark(m):
        ind, name = m.group(1), m.group(2)
        k = kinds[name]
        nset[k] += 1
        return "%s%s = %s; %s[%s]" % (ind, "spvSplitV" if k == "v" else "spvSplitP", index[k], name, index[k])

    names_re = "|".join(re.escape(n) for n, _, _ in arrays)
    hbody = re.sub(r"(?m)^(\s*)(" + names_re + r")\[(?:" + index["v"] + "|" + index["p"] + r")\](?=(?:\.\w+(?:\[\w+\])?)? = )",
                   mark, hbody)
    if not nset["v"] or not nset["p"]:
        raise Refused("writes found: %s" % nset)
    out = msl[:hlp] + msl[hlp:hrp - 1] + ", thread uint& spvSplitV, thread uint& spvSplitP" + msl[hrp - 1:hbs] + hbody + msl[hbe:]
    s0, lp0, rp0, bs0, be0 = mspeed.functions(out)["main0"]
    body = out[bs0:be0]
    call = re.search(r"(?m)^(\s*)" + re.escape(holder) + r"\((.*)\);$", body)
    if not call:
        raise Refused("call of %s in main0 is not one statement" % holder)
    body = (body[:call.start()] + "%suint spvSplitV = %s;\n%suint spvSplitP = %s;\n" % (call.group(1), NONE, call.group(1), NONE)
            + "%s%s(%s, spvSplitV, spvSplitP);" % (call.group(1), holder, call.group(2)) + body[call.end():])
    ca = body.index("    spvMesh.set_primitive_count(")
    head, copy = body[:ca], body[ca:]
    copy = copy.replace("const uint spvVI = gl_LocalInvocationIndex;", "const uint spvVI = spvSplitV;")
    copy = copy.replace("const uint spvPI = gl_LocalInvocationIndex;", "const uint spvPI = spvSplitP;")
    copy = copy.replace("    if (gl_LocalInvocationIndex < spvMeshSizes.x)\n", "    if (spvVI < spvMeshSizes.x)\n")
    copy = copy.replace("    if (gl_LocalInvocationIndex < spvMeshSizes.y)\n", "    if (spvPI < spvMeshSizes.y)\n")
    if "gl_LocalInvocationIndex" in copy:
        raise Refused("copy section reads the thread index elsewhere")
    body = head + copy
    out = out[:bs0] + body + out[be0:]
    for name, t, n in arrays:
        e = re.escape(name)
        out = out.replace("threadgroup spvUnsafeArray<%s, %d> %s;" % (t, n, name), "%s %s = {};" % (t, name))
        out = re.sub(re.escape("threadgroup spvUnsafeArray<%s, %d>& %s" % (t, n, name)) + r"(?=[,)])",
                     "thread %s& %s" % (t, name), out)
        out = re.sub(r"(?<![.\w])" + e + r"\[(?:%s|spvVI|spvPI)\]" % index[kinds[name]], name, out)
        if re.search(r"(?<![.\w])" + e + r"\[", out):
            raise Refused("%s still subscripted" % name)
    return out, {"arrays": len(arrays), "vertex_index": index["v"], "primitive_index": index["p"], "holder": holder,
                 "vertex_writes": nset["v"], "primitive_writes": nset["p"]}


def store_key_check(name, row):
    raw = open(os.path.join(P.SPIRV, name + ".spv"), "rb").read()
    words = list(R.spv.struct.unpack("<%dI" % (len(raw) // 4), raw))
    opts = P.opts_of(row)
    w, passes, extra = R.prepare(words, "ms", opts)
    opts["split_mesh"] = {"chunks": int(row[13]), "vmax": int(row[14]), "pmax": int(row[15])}
    R.apply_split(w, passes, opts)
    key = R.cache_key(raw, R.translator_id(P.SPIRV), passes, extra)
    return key == os.path.basename(row[11])[: -len(".metallib")], key


def compile_into(out_dir, msl, tag):
    key = hashlib.sha256((tag + "\n" + msl).encode()).hexdigest()
    d = os.path.join(out_dir, "cas", key[:2])
    os.makedirs(d, exist_ok=True)
    lib = os.path.join(d, key + ".metallib")
    if not os.path.exists(lib):
        tmp = os.path.join(out_dir, "tmp", str(os.getpid()))
        os.makedirs(tmp, exist_ok=True)
        src = os.path.join(tmp, key[:16] + ".metal")
        open(src, "w").write(msl)
        air = src[: -len(".metal")] + ".air"
        rc, o, e, dt = R.run([R.tool("metal"), "-std=" + R.RECIPE["std"], *R.RECIPE["metal"], src, "-o", air],
                             R.RECIPE["metal_timeout"])
        if rc != 0:
            raise RuntimeError("metal: " + (e or b"").decode("utf-8", "replace")[-600:])
        part = "%s.%d.part" % (lib, os.getpid())
        rc, o, e, dt = R.run([R.tool("metallib"), air, "-o", part], R.RECIPE["metal_timeout"])
        if rc != 0:
            raise RuntimeError("metallib: " + (e or b"").decode("utf-8", "replace")[-600:])
        with gzip.open(os.path.join(d, key + ".metal.gz"), "wb", compresslevel=1) as g:
            g.write(msl.encode())
        os.replace(part, lib)
        for p in (src, air):
            if os.path.exists(p):
                os.remove(p)
    return key, lib


def mutate_strip1(words):
    """Self-test mutant of a prepared emulated program (zero input stays the only input): from OpSetMeshOutputsEXT on,
    the counts are 128 vertices / 126 primitives, every lane's vertex and primitive conditions are true, lane L's
    position is (L, 0, 0, 1) and its packed triangle L | (L+1) << 10 | (L+2) << 20 (cull bit 0). Over its chunks the
    split must emit exactly the strip's 126 triangles; both chunks of a 2-chunk row take part."""
    import mesh_split as MS
    lines = MS.disassemble(words).split("\n")
    smo = next(i for i, l in enumerate(lines) if "OpSetMeshOutputsEXT" in l)
    fend = next(i for i in range(smo, len(lines)) if re.match(r"\s*OpFunctionEnd", lines[i]))
    V, Pc = re.match(r"\s*OpSetMeshOutputsEXT (%\w+) (%\w+)", lines[smo]).groups()
    bi = {m.group(2): m.group(1) for m in (re.match(r"\s*OpDecorate (%\w+) BuiltIn (\w+)", l) for l in lines) if m}
    pos_struct = {m.group(1) for m in (re.match(r"\s*OpMemberDecorate (%\w+) 0 BuiltIn Position", l) for l in lines) if m}
    ty, consts, defs = {}, {}, {}
    for i, l in enumerate(lines):
        m = re.match(r"\s*(%\w+) = (OpType\w+)(?: (.*))?$", l)
        if m:
            ty.setdefault((m.group(2), m.group(3) or ""), m.group(1))
            ty[m.group(1)] = (m.group(2), m.group(3) or "")
        m = re.match(r"\s*(%\w+) = OpConstant %\w+ (\d+)$", l)
        if m:
            consts[m.group(1)] = int(m.group(2))
        m = MS.DEF_RE.match(l)
        if m:
            defs[m.group(1)] = i
    uint, boolt, flt = ty[("OpTypeInt", "32 0")], ty[("OpTypeBool", "")], ty[("OpTypeFloat", "32")]
    v4 = ty[("OpTypeVector", flt + " 4")]
    region = range(smo + 1, fend)
    lii = bi["LocalInvocationIndex"]
    slots = [m.group(1) for m in (re.match(r"\s*(%\w+) = OpLoad %\w+ " + re.escape(lii) + r"$", lines[i]) for i in region) if m]
    if len(slots) != 1:
        raise Refused("mutant: %d loads of the lane index in the epilogue" % len(slots))
    L = slots[0]
    out_ptr = {}
    for l in lines:
        m = re.match(r"\s*(%\w+) = OpVariable (%\w+) Output", l)
        if m:
            out_ptr[m.group(1)] = m.group(2)

    def pointee(ptr):
        return ty.get(ptr, ("", ""))[1].split()[-1]

    pos_vars = set()
    for v, p in out_ptr.items():
        t = ty.get(pointee(p), ("", ""))
        if t[0] == "OpTypeArray" and t[1].split()[0] in pos_struct:
            pos_vars.add(v)
    chains = {}
    for i in region:
        m = re.match(r"\s*(%\w+) = OpAccessChain %\w+ (%\w+) (%\w+)(.*)$", lines[i])
        if m and m.group(2) in out_ptr:
            if m.group(3) != L:
                raise Refused("mutant: output chain not indexed by the lane index: " + lines[i].strip())
            chains[m.group(1)] = (m.group(2), m.group(4).split())
    pos_store, tri_store = [], []
    for i in region:
        m = re.match(r"\s*OpStore (%\w+) (%\w+)$", lines[i])
        if m and m.group(1) in chains:
            var, rest = chains[m.group(1)]
            if (var in pos_vars and len(rest) == 1 and consts.get(rest[0]) == 0) or (var == bi.get("Position") and not rest):
                pos_store.append(i)
            elif var == bi.get("PrimitiveTriangleIndicesEXT"):
                tri_store.append(m.group(2))
    if len(pos_store) != 1 or len(tri_store) != 1:
        raise Refused("mutant: %d position and %d triangle stores" % (len(pos_store), len(tri_store)))
    roots, stack, seen = [], [tri_store[0]], set()
    while stack:
        x = stack.pop()
        if x in seen or x not in defs or defs[x] <= smo:
            continue
        seen.add(x)
        dm = re.match(r"\s*%\w+ = OpLoad %\w+ (%\w+)$", lines[defs[x]])
        if dm:
            roots.append(x)
            continue
        stack += re.findall(r"%\w+", lines[defs[x]].split("=", 1)[1])
    if len(roots) != 1:
        raise Refused("mutant: triangle from %d loads" % len(roots))
    swap = {}
    for i in region:
        m = re.match(r"\s*(%\w+) = OpULessThan %\w+ (%\w+) (%\w+)$", lines[i])
        if m and m.group(2) == L and m.group(3) in (V, Pc):
            for j in region:
                a = re.match(r"\s*%\w+ = OpLogicalAnd %\w+ (%\w+) (%\w+)$", lines[j])
                if a and m.group(1) in a.groups():
                    swap[j] = a.group(1) if a.group(2) == m.group(1) else a.group(2)
    if len(swap) != 2:
        raise Refused("mutant: %d emit conditions" % len(swap))
    new = list(lines)
    for i in region:
        ln = new[i]
        if i in swap:
            ln = re.sub(re.escape(swap[i]) + r"\b", "%mt_true", ln)
        if i == pos_store[0]:
            ln = re.sub(r"(OpStore %\w+ )%\w+$", r"\g<1>%mt_pos", ln)
        if i == defs[roots[0]]:
            ln = "%s = OpCopyObject %s %%mt_tri" % (roots[0], uint)
        ln = re.sub(re.escape(V) + r"\b", "%mt_u128", ln)
        ln = re.sub(re.escape(Pc) + r"\b", "%mt_u126", ln)
        new[i] = ln
    at = defs[L]
    new[at] = lines[at] + "\n" + "\n".join([
        "%%mt_f = OpConvertUToF %s %s" % (flt, L),
        "%%mt_pos = OpCompositeConstruct %s %%mt_f %%mt_f0 %%mt_f0 %%mt_f1" % v4,
        "%%mt_a = OpIAdd %s %s %%mt_u1" % (uint, L), "%%mt_b = OpIAdd %s %s %%mt_u2" % (uint, L),
        "%%mt_as = OpShiftLeftLogical %s %%mt_a %%mt_u10" % uint, "%%mt_bs = OpShiftLeftLogical %s %%mt_b %%mt_u20" % uint,
        "%%mt_t0 = OpBitwiseOr %s %s %%mt_as" % (uint, L), "%%mt_tri = OpBitwiseOr %s %%mt_t0 %%mt_bs" % uint])
    new[smo] = "OpSetMeshOutputsEXT %mt_u128 %mt_u126"
    cdecl = ["%%mt_u%d = OpConstant %s %d" % (v, uint, v) for v in (1, 2, 10, 20, 126, 128)]
    cdecl += ["%%mt_f0 = OpConstant %s 0" % flt, "%%mt_f1 = OpConstant %s 1" % flt, "%%mt_true = OpConstantTrue %s" % boolt]
    first_fn = next(i for i, l in enumerate(new) if re.match(r"\s*%\w+ = OpFunction ", l))
    new[first_fn:first_fn] = cdecl
    return MS.assemble("\n".join(MS.hoist_types("\n".join(new).split("\n"))))


def cross(name, row, tmp, mutate=None):
    """The store recipe of a split64 row (as mesh_tg_pack.cross), with an optional mutation between the SPIR-V
    pre-passes and the split; the object stage must be the row's library."""
    import mesh_split as MS
    import w64sl
    raw = open(os.path.join(P.SPIRV, name + ".spv"), "rb").read()
    words = list(R.spv.struct.unpack("<%dI" % (len(raw) // 4), raw))
    opts = P.opts_of(row)
    w, passes, extra = R.prepare(words, "ms", opts)
    if mutate:
        w = mutate(w)
        passes.append({"pass": "selftest_mutant"})
    opts["split_mesh"] = {"chunks": int(row[13]), "vmax": int(row[14]), "pmax": int(row[15])}
    w, task = R.apply_split(w, passes, opts)
    if w64sl.object_key(task) != os.path.basename(row[12])[: -len(".metallib")]:
        raise Refused("object stage is not the row's library")
    os.makedirs(tmp, exist_ok=True)
    base = os.path.join(tmp, hashlib.sha256(name.encode()).hexdigest()[:16])
    open(base + ".spv", "wb").write(R.spv.to_bytes(w))
    rc, out, err, dt = R.run([R.SPIRV_CROSS, base + ".spv", *R.RECIPE["cross"], "--msl-version",
                              str(R.RECIPE["msl_version"]), *extra, "--output", base + ".metal"], R.RECIPE["cross_timeout"])
    if rc != 0:
        raise Refused("spirv-cross: " + (err or b"").decode("utf-8", "replace")[-300:])
    text = open(base + ".metal", encoding="utf-8", errors="replace").read()
    for ext in (".spv", ".metal"):
        os.remove(base + ext)
    fixed, _ = R.msl_fixups(text, passes)
    return (fixed if fixed is not None else text), passes


def build(out_dir, name, row, mutate=None):
    if len(row) < 18 or row[10] != "split64":
        raise Refused("not a split64 store row")
    ok, k = store_key_check(name, row)
    r = {"name": name, "store_key_equal": ok}
    if not ok:
        raise Refused("store recipe key %s is not the row's split library %s" % (k, row[11]))
    msl, passes = cross(name, row, os.path.join(out_dir, "tmp", str(os.getpid())), mutate)
    before, arrays = P.tg_bytes(msl)
    r.update(staged_tg=before, mesh_model=P.mesh_bytes(msl))
    new, info = privatize(msl)
    r.update(info)
    if os.environ.get("TGM_NEGATIVE") == "1":
        iv = info["vertex_index"]
        k = new.count("spvSplitV = %s;" % iv)
        new = new.replace("spvSplitV = %s;" % iv, "spvSplitV = (%s ^ 1u);" % iv)
        r["negative_control"] = k
    r["private_tg"] = P.tg_bytes(new)[0]
    plan = R.msl_plan(new)
    push = plan.get("push")
    tables = ",".join("%d:%d" % (int(k) - 1, v) for k, v in sorted(plan["sets"].items(), key=lambda kv: int(kv[0]))
                      if int(k) < 30) or "-"
    if str(push if push is not None else "-") != row[16] or tables != row[17]:
        raise Refused("binding plan push %s tables %s differs from the row's %s / %s" % (push, tables, row[16], row[17]))
    r["key"], r["metallib"] = compile_into(out_dir, new, VERSION)
    packed, npk = P.pack(msl, arrays)
    r["ref_tg"] = P.tg_bytes(packed)[0]
    r["ref_key"], r["ref_metallib"] = compile_into(os.path.join(out_dir, "ref"), packed, P.VERSION)
    r["passes"] = [p["pass"] for p in passes]
    r["status"] = "ok"
    return r


def overlay_row(row, key, lib, passes):
    f = list(row) + ["-"] * max(0, 28 - len(row))
    f[1] = key
    f[8] = ",".join(passes)
    f[11] = os.path.relpath(lib, P.STORE_ROOT)
    return f[: len(row)] if len(row) >= 18 else f


def write_overlay(path, head, rows):
    rel_root = os.path.relpath(P.STORE_ROOT, os.path.dirname(path))
    with open(path + ".part", "w") as f:
        for h in head:
            f.write(re.sub(r"root=\S+", "root=" + rel_root, h) if "root=" in h else h)
        for r in rows:
            f.write("\t".join(r) + "\n")
    os.replace(path + ".part", path)


def rows(out_dir, names, mutate=None):
    out_dir = os.path.abspath(out_dir)
    os.makedirs(os.path.join(out_dir, "ref"), exist_ok=True)
    head, store = P.manifest_rows()
    res = []
    for n in names:
        try:
            if n not in store:
                raise Refused("no store row")
            res.append(build(out_dir, n, store[n], mutate))
        except (Refused, RuntimeError, ValueError) as e:
            res.append({"name": n, "status": "refused", "error": str(e)[:400]})
        print(json.dumps({k: v for k, v in res[-1].items() if not k.endswith("metallib")}), flush=True)
    with open(os.path.join(out_dir, "tgm_split.jsonl"), "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    ok = [r for r in res if r["status"] == "ok"]
    write_overlay(os.path.join(out_dir, "overlay.tsv"), head,
                  [overlay_row(store[r["name"]], r["key"], r["metallib"], r["passes"] + [PASS]) for r in ok])
    write_overlay(os.path.join(out_dir, "ref", "overlay.tsv"), head,
                  [overlay_row(store[r["name"]], r["ref_key"], r["ref_metallib"], r["passes"] + ["pack_threadgroup_vec3"])
                   for r in ok])
    print("# %d of %d rows -> %s" % (len(ok), len(names), os.path.join(out_dir, "overlay.tsv")), file=sys.stderr)
    return 0 if len(ok) == len(names) else 1


GBUFFER = [71, 70, 70, 70, 65, 70]
DEPTH = 260
PSO_PROBE = os.path.join(PORT, "build", "r21-tgmem-x86_64", "probe", "gta6rt_tgm_pso_probe")
LOCK = os.path.join(PORT, "build", "tmem-x86_64", ".probe.lock")


def slot_prefix():
    """tmem_slot.sh, or nothing when the caller already holds the slot (TGM_SLOT_HELD=1 under slot_lib's slot_take,
    which takes the same lock and waits for no gta6rt* process): the probe then runs under that lock."""
    if os.environ.get("TGM_SLOT_HELD") == "1":
        if not os.path.isdir(LOCK):
            raise SystemExit("TGM_SLOT_HELD=1 but the probe lock is not held")
        return []
    return [os.path.join(HERE, "tmem_slot.sh")]
FLAT = ("uint", "int", "ushort", "short")


def allread_fragment(msl):
    pv = re.search(r"struct spvPerVertex\n\{\n(.*?)\n\};", msl, re.S)
    members = re.findall(r"^\s*(\w+?)(\d?) (m_\d+) \[\[user\((locn\d+)\)\]\];", pv.group(1), re.M)
    if not members:
        raise Refused("no user attributes")
    src = ["#include <metal_stdlib>", "using namespace metal;", "struct FI", "{"]
    acc = []
    for base, n, m, loc in members:
        flat = " [[flat]]" if base in FLAT else ""
        src.append("    %s%s %s [[user(%s)]]%s;" % (base, n, m, loc, flat))
        k = int(n or 1)
        v = "float%s(i.%s)" % (n if k > 1 else "", m)
        acc.append("float4(%s%s)" % (v, ", 0" * (4 - k)) if k < 4 else v)
    src += ["};", "fragment float4 tgm_f(FI i [[stage_in]])", "{", "    float4 s = float4(0);"]
    src += ["    s += %s;" % a for a in acc]
    src += ["    return s;", "}", ""]
    return "\n".join(src)


def shipped_lib(name):
    import w64sl
    overlay, f, root = w64sl.shipped_row(name)
    return os.path.normpath(os.path.join(root, f[4])), os.path.relpath(overlay, PORT)


def pso(out_dir, pairs):
    import subprocess
    out_dir = os.path.abspath(out_dir)
    head, store = P.manifest_rows()
    forms = [("store", None), ("ref", os.path.join(out_dir, "ref", "overlay.tsv")), ("private", os.path.join(out_dir, "overlay.tsv"))]
    pipes, meta = [], []
    for name, frags in pairs:
        row = store[name]
        obj = os.path.normpath(os.path.join(P.STORE_ROOT, row[12]))
        priv = None
        for form, ov in forms:
            f = row
            if ov:
                import w64sl
                f, root = w64sl.overlay_lookup(ov, name)
                if f is None:
                    raise Refused("%s not in %s" % (name, ov))
            lib = os.path.normpath(os.path.join(P.STORE_ROOT, f[11]))
            if form == "private":
                with gzip.open(lib[: -len(".metallib")] + ".metal.gz", "rt") as g:
                    priv = g.read()
            for fr in frags:
                flib, fov = shipped_lib(fr)
                pipes.append({"label": "%s|%s|%s" % (form, name, fr), "kind": "mesh", "object": obj, "mesh": lib,
                              "fragment": flib, "colors": GBUFFER, "depth": DEPTH, "payload": 24, "mesh_threads": 128})
                meta.append({"label": pipes[-1]["label"], "fragment_row": fov, "mesh_lib": os.path.relpath(lib, PORT)})
            pipes.append({"label": "%s|%s|allread" % (form, name), "kind": "mesh", "object": obj, "mesh": lib,
                          "fragment": "", "fragment_src": None, "colors": [125], "depth": DEPTH, "payload": 24,
                          "mesh_threads": 128})
        for p in pipes:
            if p["label"].endswith("|%s|allread" % name):
                p["fragment_src"] = allread_fragment(priv)
    jp = os.path.join(out_dir, "pso.job.json")
    json.dump({"pipelines": pipes}, open(jp, "w"), indent=1)
    r = subprocess.run(slot_prefix() + [PSO_PROBE, jp], capture_output=True, text=True)
    res = {"rc": r.returncode, "lines": r.stdout.splitlines(), "stderr": r.stderr[-800:], "meta": meta}
    with open(os.path.join(out_dir, "pso.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    print(r.stdout + r.stderr[-800:])
    return r.returncode


from w64sl import WIDTH as W64SL_WIDTH  # noqa: E402


def capture_split(msl, chunks, vmax, pmax):  # w64sl.capture_split + clip distances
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
    for t, member, attr in re.findall(r"^\s*(\w+) (\w+) \[\[(position|user\((?:locn|clip)\d+\))\]\];", pv.group(1), re.M):
        loc[member] = -1 if attr == "position" else int(re.search(r"\d+", attr).group(0)) + (1000 if "clip" in attr else 0)
        if t not in W64SL_WIDTH:
            raise ValueError("capture_split: vertex member %s %s" % (t, member))
        width[member] = W64SL_WIDTH[t]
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
    body = re.sub(r"\n\s*spvV\.m_\d+ = [^;]+;", "", body)
    msl = msl[:bs] + body + msl[be:]
    msl = msl.replace(pv.group(1), re.sub(r"\n\s*\w+ m_\d+ \[\[user\(locn\d+\)\]\];", "", "\n" + pv.group(1))[1:], 1)
    s, lp, rp, bs, be = mspeed.functions(msl)["main0"]
    msl = msl[:rp - 1] + ", device uint* _mout [[buffer(30)]]" + msl[rp - 1:]
    layout = {"record_words": rec, "vertex_words": vw, "columns": [(loc[m_], width[m_]) for m_ in order], "vmax": vmax,
              "pmax": pmax, "chunks": chunks}
    return msl, layout



def ab(out_dir, name, groups, reps, mutant=False):
    """ref (staged + packed) against private on the object + mesh probe (r18's w64sp_probe through tmem_slot.sh), zero
    input, both with mspeed.safe and the loop cap; outputs captured per (original group, chunk) and compared word by
    word; with mutant, rows of mutate_strip1 and the strip check on both captures."""
    import w64sl
    if not slot_prefix():
        w64sl.SS.SLOT = "/usr/bin/env"
    w64sl.capture_split = capture_split
    out_dir = os.path.abspath(out_dir)
    src = os.path.join(out_dir, "mut") if mutant else out_dir
    if mutant and rows(src, [name], mutate_strip1):
        raise Refused("mutant rows failed")
    res = w64sl.ab(os.path.join(out_dir, "ab"), name, [("ref", "row:" + os.path.join(src, "ref", "overlay.tsv")),
                                                       ("private", "row:" + os.path.join(src, "overlay.tsv"))],
                   ["zero"], groups, reps, 2000, None, None, keep_out=mutant)
    ri = res["inputs"]["zero"]
    s = {"name": name, "mutant": mutant, "groups": groups, "cmp_private": ri["cmp_private"], "diff": ri.get("diff_private"),
         "ref_records": ri["first_variant"], "us": {k: ri["us_" + k] for k in ("ref", "private")},
         "us_cap": {k: ri["us_cap_" + k] for k in ("ref", "private")}, "mem": {k: ri["mem_" + k] for k in ("ref", "private")}}
    if mutant:
        for k, f in ri["out_files"].items():
            s["strip_" + k] = w64sl.strip_check(res["layout"], groups, f)
            os.remove(f)
    with open(os.path.join(out_dir, "ab.jsonl"), "a") as f:
        f.write(json.dumps(s) + "\n")
    print(json.dumps(s, indent=1))
    ok = s["cmp_private"]["words_differ"] == 0 and s["cmp_private"].get("bad_magic", 0) == 0
    if mutant:
        ok = ok and all(s["strip_" + k]["bad"] == 0 for k in ("ref", "private"))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("rows")
    a.add_argument("out")
    a.add_argument("names", nargs="+")
    c = sub.add_parser("ab", help="ref against private on zero input (or the strip mutant with --mutant)")
    c.add_argument("out")
    c.add_argument("name")
    c.add_argument("--groups", type=int, default=16)
    c.add_argument("--reps", type=int, default=2)
    c.add_argument("--mutant", action="store_true")
    b = sub.add_parser("pso", help="store / ref / private split rows of each NAME with its real fragments (first listed "
                                   "row in default_overlays.txt, G-buffer formats) and an all-attributes fragment")
    b.add_argument("out")
    b.add_argument("--pair", action="append", required=True, help="MESH=FRAG[,FRAG...]")
    args = ap.parse_args()
    if args.cmd == "rows":
        return rows(args.out, args.names)
    if args.cmd == "pso":
        return pso(args.out, [(p.split("=", 1)[0], p.split("=", 1)[1].split(",")) for p in args.pair])
    if args.cmd == "ab":
        return ab(args.out, args.name, args.groups, args.reps, args.mutant)


if __name__ == "__main__":
    sys.exit(main())
