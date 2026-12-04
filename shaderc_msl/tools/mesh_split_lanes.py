#!/usr/bin/env python3
"""Meshlet split (tools/mesh_split.py) for a lanes-in-thread mesh shader (translator fork --lanes-in-thread
--lanes-keep-threads): each thread holds console lanes in slots, thread t stores its outputs at L_k(t) for slot k
(today L_0 = 64 (t / 32) + t % 32 and L_1 = L_0 + 32; threads 64..127 hold no lane, their L_k >= 128).

Same object stage, payload, walk and tag layout as mesh_split.split_mesh; what differs is per slot:
  tags         every thread t clears vt[t] / pn[t]; slot k writes the triangle key of console primitive L_k to pk[L_k]
               (only when L_k < 128), from its own copy of the stored triangle value and of the primitive's other
               condition (the cone of each slot's index store, duplicated as in mesh_split)
  epilogue     slot k's output access chains, bounds tests and index store use vt[L_k] / pn[L_k] (the slot's chunk
               vertex / primitive number, emit flags and renumbered triangle), the emit flags false when L_k >= 128

The lane map is checked by evaluating the slots' lane ids for t = 0..127: every console lane 0..127 must be held by
exactly one (thread, slot), every other slot value must be >= 128; the report carries the whole map. The tag arrays
are named split_vt / split_pn (OpName; w64sl.py's private outputs read them). Anything else raises SplitError.

  mesh_split_lanes.py SPV --out PREFIX [--chunks 2] [--vmax 116] [--pmax 128]
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mesh_split as MS  # noqa: E402

SplitError = MS.SplitError
VERSION = 1
ID_RE, DEF_RE = MS.ID_RE, MS.DEF_RE
EVAL_OPS = {"OpIAdd": lambda a, b: a + b, "OpISub": lambda a, b: a - b, "OpIMul": lambda a, b: a * b,
            "OpShiftLeftLogical": lambda a, b: a << (b & 31), "OpShiftRightLogical": lambda a, b: a >> (b & 31),
            "OpBitwiseAnd": lambda a, b: a & b, "OpBitwiseOr": lambda a, b: a | b, "OpBitwiseXor": lambda a, b: a ^ b,
            "OpUDiv": lambda a, b: a // b, "OpUMod": lambda a, b: a % b}


def lane_values(x, defs, lines, lid_v, consts, t, memo):
    if x in consts:
        return consts[x]
    key = (x, t)
    if key in memo:
        return memo[key]
    if x not in defs:
        raise SplitError("lane id %s: no definition" % x)
    ln = lines[defs[x]]
    m = re.match(r"\s*%\w+ = (Op\w+) %\w+ (.*)$", ln)
    if not m:
        raise SplitError("lane id: cannot read " + ln.strip())
    op, args = m.group(1), m.group(2).split()
    if op == "OpLoad" and args[0] == lid_v:
        v = t
    elif op == "OpCopyObject":
        v = lane_values(args[0], defs, lines, lid_v, consts, t, memo)
    elif op in EVAL_OPS and len(args) == 2:
        v = EVAL_OPS[op](lane_values(args[0], defs, lines, lid_v, consts, t, memo),
                         lane_values(args[1], defs, lines, lid_v, consts, t, memo)) & 0xFFFFFFFF
    else:
        raise SplitError("lane id: %s is not an integer function of LocalInvocationIndex" % ln.strip())
    memo[key] = v
    return v


def split_mesh_lanes(words, chunks=2, vmax=64, pmax=64, capture=False):
    """Returns (mesh_words, task_words, report)."""
    if capture:
        raise SplitError("capture mode is not implemented for the lanes split (capture at MSL level instead)")
    text = MS.disassemble(words)
    lines = MS.hoist_types(text.split("\n"))
    n = len(lines)

    def one(pat, what):
        hits = [i for i in range(n) if re.search(pat, lines[i])]
        if len(hits) != 1:
            raise SplitError(f"{what}: {len(hits)} matches")
        return hits[0]

    ep = one(r"OpEntryPoint MeshEXT ", "mesh entry point")
    m = re.match(r"\s*OpEntryPoint MeshEXT (%\w+) \"(\w+)\"((?: %\w+)*)", lines[ep])
    fn = m.group(1)
    if re.search(r"OpExecutionMode %\w+ LocalSize (?!128 1 1)", text):
        raise SplitError("local size is not 128 1 1")
    if "OutputTrianglesEXT" not in text:
        raise SplitError("not a triangle mesh shader")
    em_v = one(r"OpExecutionMode %\w+ OutputVertices \d+", "OutputVertices")
    em_p = one(r"OpExecutionMode %\w+ OutputPrimitivesEXT \d+", "OutputPrimitivesEXT")

    builtin = {}
    for i in range(n):
        mm = re.match(r"\s*OpDecorate (%\w+) BuiltIn (\w+)", lines[i])
        if mm:
            builtin[mm.group(2)] = mm.group(1)
    for need in ("WorkgroupId", "LocalInvocationIndex", "PrimitiveTriangleIndicesEXT"):
        if need not in builtin:
            raise SplitError("no BuiltIn " + need)
    add_nwg = "NumWorkgroups" not in builtin
    wgid_v, nwg_v, lid_v, idx_v = (builtin["WorkgroupId"], builtin.get("NumWorkgroups", "%sp_nwv"),
                                   builtin["LocalInvocationIndex"], builtin["PrimitiveTriangleIndicesEXT"])

    types = {}
    for i in range(n):
        mm = re.match(r"\s*(%\w+) = (OpType\w+)(?: (.*))?$", lines[i])
        if mm:
            types[mm.group(1)] = (mm.group(2), (mm.group(3) or "").split(), i)
    uint = next((k for k, (o, a, _) in types.items() if o == "OpTypeInt" and a == ["32", "0"]), None)
    boolt = next((k for k, (o, a, _) in types.items() if o == "OpTypeBool"), None)
    v3uint = next((k for k, (o, a, _) in types.items() if o == "OpTypeVector" and a == [uint, "3"]), None)
    ptr_wg_uint = next((k for k, (o, a, _) in types.items() if o == "OpTypePointer" and a == ["Workgroup", uint]), None)
    if None in (uint, boolt, v3uint):
        raise SplitError("missing uint / bool / v3uint types")
    consts = {}
    for ln in lines:
        mm = re.match(r"\s*(%\w+) = OpConstant " + re.escape(uint) + r" (\d+)$", ln)
        if mm:
            consts[mm.group(1)] = int(mm.group(2))

    out_vars = {}
    for i in range(n):
        mm = re.match(r"\s*(%\w+) = OpVariable (%\w+) Output\b", lines[i])
        if mm:
            out_vars[mm.group(1)] = mm.group(2)
    per_prim_struct = {mm.group(1) for mm in (re.match(r"\s*OpMemberDecorate (%\w+) \d+ PerPrimitiveEXT", x) for x in lines) if mm}
    per_prim_var = {mm.group(1) for mm in (re.match(r"\s*OpDecorate (%\w+) PerPrimitiveEXT", x) for x in lines) if mm}
    prim_struct_vars = set()
    for v, pt in out_vars.items():
        elem = types[types[pt][1][1]]
        if elem[0] == "OpTypeArray" and elem[1][0] in per_prim_struct:
            prim_struct_vars.add(v)
    prim_vars = {idx_v} | prim_struct_vars | (per_prim_var & set(out_vars))
    vert_vars = [v for v in out_vars if v not in prim_vars]

    fstart = one(r"^\s*" + re.escape(fn) + r" = OpFunction", "entry function")
    fend = MS.find(lines, r"^\s*OpFunctionEnd", fstart)
    smo = [i for i in range(n) if "OpSetMeshOutputsEXT" in lines[i]]
    if len(smo) != 1 or not (fstart < smo[0] < fend):
        raise SplitError("OpSetMeshOutputsEXT is not unique or not in the entry function")
    smo = smo[0]
    V, P = re.match(r"\s*OpSetMeshOutputsEXT (%\w+) (%\w+)", lines[smo]).groups()

    ov_alt = "|".join(re.escape(v) for v in out_vars)
    ov_rx = re.compile(r"(= OpAccessChain %\w+ |^\s*OpStore )(" + ov_alt + r")\b")
    for i in range(n):
        if not (smo < i < fend) and ov_rx.search(lines[i]):
            raise SplitError("output written outside the epilogue: " + lines[i].strip())

    fn_defs, region_defs = {}, {}
    for i in range(fstart, fend):
        mm = DEF_RE.match(lines[i])
        if mm:
            fn_defs[mm.group(1)] = i
            if i > smo:
                region_defs[mm.group(1)] = i

    slots_of = []
    for i in range(smo + 1, fend):
        mm = re.match(r"\s*(%\w+) = OpAccessChain (%\w+) (%\w+) (%\w+)(.*)$", lines[i])
        if mm and mm.group(3) in out_vars and mm.group(4) not in slots_of:
            slots_of.append(mm.group(4))
    if len(slots_of) != 2:
        raise SplitError("expected 2 slot lane ids indexing the outputs, found %d" % len(slots_of))
    memo = {}
    held = {}
    for t in range(128):
        for k, lk in enumerate(slots_of):
            e = lane_values(lk, fn_defs, lines, lid_v, consts, t, memo)
            if e < 128:
                if e in held:
                    raise SplitError("console lane %d held by thread %d slot %d and thread %d slot %d" % ((e,) + held[e] + (t, k)))
                held[e] = (t, k)
    if sorted(held) != list(range(128)):
        raise SplitError("lane map covers %d of 128 console lanes" % len(held))
    S = len(slots_of)
    slot_index = {lk: k for k, lk in enumerate(slots_of)}

    ac_rest, prim_ac, vert_ac = {}, {}, {}
    ac_slot = {}
    cond_v, cond_p = {k: [] for k in range(S)}, {k: [] for k in range(S)}
    new_region = {}
    idx_store = {}
    for i in range(smo + 1, fend):
        ln = lines[i]
        mm = re.match(r"\s*(%\w+) = OpAccessChain (%\w+) (%\w+) (%\w+)(.*)$", ln)
        if mm and mm.group(3) in out_vars:
            r, pt, var, ix, rest = mm.groups()
            if ix not in slot_index:
                raise SplitError("output access chain not indexed by a slot lane id: " + ln.strip())
            k = slot_index[ix]
            target = ("%%sp_ps_%d" if var in prim_vars else "%%sp_vs_%d") % k
            (prim_ac if var in prim_vars else vert_ac)[r] = var
            ac_rest[r] = (pt, rest.strip())
            ac_slot[r] = k
            new_region[i] = f"{r} = OpAccessChain {pt} {var} {target}{rest}"
            continue
        mm = re.match(r"\s*(%\w+) = OpULessThan " + re.escape(boolt) + r" (%\w+) (%\w+)$", ln)
        if mm and mm.group(2) in slot_index and mm.group(3) in (V, P):
            k = slot_index[mm.group(2)]
            isv = mm.group(3) == V
            (cond_v if isv else cond_p)[k].append((i, mm.group(1)))
            new_region[i] = "%s = OpCopyObject %s %%sp_%s_%d" % (mm.group(1), boolt, "vok" if isv else "pok", k)
            continue
        mm = re.match(r"\s*OpStore (%\w+) (%\w+)(.*)$", ln)
        if mm and mm.group(1) in prim_ac and prim_ac[mm.group(1)] == idx_v:
            k = ac_slot[mm.group(1)]
            if k in idx_store:
                raise SplitError("more than one store to PrimitiveTriangleIndicesEXT in slot %d" % k)
            idx_store[k] = (i, mm.group(2))
            new_region[i] = f"OpStore {mm.group(1)} %sp_ntri_{k}{mm.group(3)}"
            continue
        for lk in slot_index:
            if i not in new_region and re.search(re.escape(lk) + r"\b", ln.split("=", 1)[-1]):
                raise SplitError("slot lane id used outside an output access chain or bounds test: " + ln.strip())
    for k in range(S):
        if k not in idx_store or not cond_p[k] or not cond_v[k]:
            raise SplitError("slot %d epilogue pattern not found (idx store %s, prim cond %d, vertex cond %d)"
                             % (k, k in idx_store, len(cond_p[k]), len(cond_v[k])))

    def cone(root):
        need, stack = set(), [root]
        while stack:
            x = stack.pop()
            if x in need or x not in region_defs:
                continue
            need.add(x)
            ln = lines[region_defs[x]]
            op = DEF_RE.match(ln).group(2)
            if op in ("OpPhi", "OpFunctionCall", "OpLabel") or op.startswith("OpAtomic"):
                raise SplitError(f"cone of {root} contains {op}")
            for t in ID_RE.findall(ln.split("=", 1)[1]):
                if t in region_defs:
                    stack.append(t)
        return sorted(need, key=lambda k_: region_defs[k_])

    def dup(order, suffix):
        mp = {x: x + suffix for x in order}
        out = []
        for x in order:
            lhs, rhs = lines[region_defs[x]].split("=", 1)
            rhs = ID_RE.sub(lambda m_: mp.get(m_.group(0), m_.group(0)), rhs)
            out.append("%s = %s" % (mp[x], rhs.strip()))
        return out, mp

    per_slot = []
    for k in range(S):
        val_root = idx_store[k][1]
        tri_lines, tri_map = dup(cone(val_root), "_sp%dt" % k)
        pcond_id = cond_p[k][0][1]
        A = None
        for i in range(smo + 1, fend):
            mm = re.match(r"\s*(%\w+) = OpLogicalAnd " + re.escape(boolt) + r" (%\w+) (%\w+)$", lines[i])
            if mm and pcond_id in (mm.group(2), mm.group(3)):
                A = mm.group(3) if mm.group(2) == pcond_id else mm.group(2)
                break
        if A is None:
            a_lines, a_val = [], None
        else:
            a_lines, a_map = dup(cone(A), "_sp%da" % k)
            a_val = a_map.get(A, A)
        per_slot.append((tri_lines, tri_map.get(val_root, val_root), a_lines, a_val))

    cnames = {}

    def c(v):
        cnames[v] = f"%sp_c{v}"
        return cnames[v]

    decl = []
    if ptr_wg_uint is None:
        ptr_wg_uint = "%sp_pwu"
        decl.append(f"{ptr_wg_uint} = OpTypePointer Workgroup {uint}")
    decl += [f"%sp_true = OpConstantTrue {boolt}", f"%sp_false = OpConstantFalse {boolt}",
             f"%sp_arr = OpTypeArray {uint} {c(128)}",
             "%sp_parr = OpTypePointer Workgroup %sp_arr",
             f"%sp_pay_t = OpTypeStruct {v3uint} {v3uint}",
             "%sp_ppay = OpTypePointer TaskPayloadWorkgroupEXT %sp_pay_t",
             f"%sp_ppay_v3 = OpTypePointer TaskPayloadWorkgroupEXT {v3uint}",
             f"%sp_ppay_u = OpTypePointer TaskPayloadWorkgroupEXT {uint}",
             "%sp_vt = OpVariable %sp_parr Workgroup", "%sp_pk = OpVariable %sp_parr Workgroup",
             "%sp_pn = OpVariable %sp_parr Workgroup", "%sp_cnt = OpVariable %sp_parr Workgroup",
             "%sp_payload = OpVariable %sp_ppay TaskPayloadWorkgroupEXT"]
    new_ifaces = ["%sp_payload", "%sp_vt", "%sp_pk", "%sp_pn", "%sp_cnt"]
    if add_nwg:
        pin = next((k for k, (o_, a_, _) in types.items() if o_ == "OpTypePointer" and a_ == ["Input", v3uint]), None)
        if pin is None:
            pin = "%sp_pinv3"
            decl.append(f"{pin} = OpTypePointer Input {v3uint}")
        decl.append(f"%sp_nwv = OpVariable {pin} Input")
        new_ifaces.append("%sp_nwv")

    retype, retype_decl, retype_first, out_var_new = {}, {}, {}, {}
    for v, pt in out_vars.items():
        want = pmax if v in prim_vars else vmax
        arr = types[pt][1][1]
        key = (arr, want)
        if key not in retype:
            k = len(retype)
            retype[key] = (f"%sp_oa{k}", f"%sp_op{k}")
            retype_decl[key] = [f"%sp_oa{k} = OpTypeArray {types[arr][1][0]} {c(want)}",
                                f"%sp_op{k} = OpTypePointer Output %sp_oa{k}"]
            retype_first[key] = v
        out_var_new[v] = retype[key][1]

    o = []
    A_ = o.append
    early = []
    for k, lk in enumerate(slots_of):
        x = lk
        while x in region_defs and DEF_RE.match(lines[region_defs[x]]).group(2) == "OpCopyObject":
            x = lines[region_defs[x]].split()[-1]
        if x in region_defs:
            ls, lmap = dup(cone(x), "_sp%dl" % k)
            o += ls
            x = lmap[x]
        early.append(x)
    A_(f"%sp_t0 = OpLoad {uint} {lid_v}")
    A_(f"%sp_vtp0 = OpAccessChain {ptr_wg_uint} %sp_vt %sp_t0")
    A_(f"OpStore %sp_vtp0 {c(0)}")
    A_(f"%sp_pnp0 = OpAccessChain {ptr_wg_uint} %sp_pn %sp_t0")
    A_(f"OpStore %sp_pnp0 {c(0xFFFFFFFF)}")
    for k, (tri_lines, tri_val, a_lines, a_val) in enumerate(per_slot):
        L = early[k]
        o += tri_lines
        o += a_lines
        s = f"%sp_{k}_"
        A_(f"{s}lt0 = OpULessThan {boolt} {L} {P}")
        if a_val:
            A_(f"{s}pv = OpLogicalAnd {boolt} {a_val} {s}lt0")
        else:
            A_(f"{s}pv = OpCopyObject {boolt} {s}lt0")
        for j in range(3):
            A_(f"{s}te{j} = OpCompositeExtract {uint} {tri_val} {j}")
            A_(f"{s}tm{j} = OpBitwiseAnd {uint} {s}te{j} {c(127)}")
        A_(f"{s}ts1 = OpShiftLeftLogical {uint} {s}tm1 {c(8)}")
        A_(f"{s}ts2 = OpShiftLeftLogical {uint} {s}tm2 {c(16)}")
        A_(f"{s}tpv = OpSelect {uint} {s}pv {c(1)} {c(0)}")
        A_(f"{s}tsv = OpShiftLeftLogical {uint} {s}tpv {c(24)}")
        A_(f"{s}tk0 = OpBitwiseOr {uint} {s}tm0 {s}ts1")
        A_(f"{s}tk1 = OpBitwiseOr {uint} {s}tk0 {s}ts2")
        A_(f"{s}tk2 = OpBitwiseOr {uint} {s}tk1 {s}tsv")
        A_(f"{s}in = OpULessThan {boolt} {L} {c(128)}")
        A_(f"OpSelectionMerge {s}km None")
        A_(f"OpBranchConditional {s}in {s}kb {s}km")
        A_(f"{s}kb = OpLabel")
        A_(f"{s}tkp = OpAccessChain {ptr_wg_uint} %sp_pk {L}")
        A_(f"OpStore {s}tkp {s}tk2")
        A_(f"OpBranch {s}km")
        A_(f"{s}km = OpLabel")
    walk = MS_WALK.format(uint=uint, boolt=boolt, ptr=ptr_wg_uint, P=P, wgid=wgid_v, v3uint=v3uint,
                          vmax=c(vmax), pmax=c(pmax), c0=c(0), c1=c(1), c2=c(2), c8=c(8), c16=c(16), c24=c(24),
                          c127=c(127), c255=c(255), cFF00=c(0xFF00), c8000=c(0x8000), c264=c(264))
    o += [x.strip() for x in walk.strip().split("\n")]
    for k in range(S):
        L = early[k]
        s = f"%sp_{k}_"
        A_(f"{s}in3 = OpULessThan {boolt} {L} {c(128)}")
        A_(f"{s}lc = OpBitwiseAnd {uint} {L} {c(127)}")
        A_(f"{s}vtp3 = OpAccessChain {ptr_wg_uint} %sp_vt {s}lc")
        A_(f"{s}vtw = OpLoad {uint} {s}vtp3")
        A_(f"{s}vss = OpShiftRightLogical {uint} {s}vtw {c(8)}")
        A_(f"%sp_vs_{k} = OpBitwiseAnd {uint} {s}vss {c(127)}")
        A_(f"{s}vm = OpBitwiseAnd {uint} {s}vtw {c(0x8000)}")
        A_(f"{s}vf = OpINotEqual {boolt} {s}vm {c(0)}")
        A_(f"%sp_vok_{k} = OpLogicalAnd {boolt} {s}vf {s}in3")
        A_(f"{s}pnp3 = OpAccessChain {ptr_wg_uint} %sp_pn {s}lc")
        A_(f"{s}pnw = OpLoad {uint} {s}pnp3")
        A_(f"%sp_ps_{k} = OpShiftRightLogical {uint} {s}pnw {c(24)}")
        A_(f"{s}pf = OpINotEqual {boolt} %sp_ps_{k} {c(255)}")
        A_(f"%sp_pok_{k} = OpLogicalAnd {boolt} {s}pf {s}in3")
        A_(f"{s}n0 = OpBitwiseAnd {uint} {s}pnw {c(255)}")
        A_(f"{s}n1s = OpShiftRightLogical {uint} {s}pnw {c(8)}")
        A_(f"{s}n1 = OpBitwiseAnd {uint} {s}n1s {c(255)}")
        A_(f"{s}n2s = OpShiftRightLogical {uint} {s}pnw {c(16)}")
        A_(f"{s}n2 = OpBitwiseAnd {uint} {s}n2s {c(255)}")
        A_(f"%sp_ntri_{k} = OpCompositeConstruct {v3uint} {s}n0 {s}n1 {s}n2")

    out = list(lines)
    for v, npt in out_var_new.items():
        i = one(r"^\s*" + re.escape(v) + r" = OpVariable ", "output variable " + v)
        out[i] = re.sub(r"OpVariable %\w+ Output", "OpVariable " + npt + " Output", out[i])
    for i, ln in new_region.items():
        out[i] = "         " + ln
    cnt = [0]
    for i in range(fstart, fend):
        mc = re.match(r"\s*(%\w+) = OpAccessChain (%\w+) (%\w+) (%\w+)$", out[i])
        if mc and mc.group(3) in (wgid_v, nwg_v):
            member = c(0) if mc.group(3) == wgid_v else c(1)
            out[i] = f"         {mc.group(1)} = OpAccessChain %sp_ppay_u %sp_payload {member} {mc.group(4)}"
            continue
        mm = re.match(r"\s*(%\w+) = OpLoad " + re.escape(v3uint) + r" (%\w+)$", out[i])
        if mm and mm.group(2) in (wgid_v, nwg_v):
            member = c(0) if mm.group(2) == wgid_v else c(1)
            k = cnt[0]
            cnt[0] += 1
            out[i] = (f"         %sp_pa{k} = OpAccessChain %sp_ppay_v3 %sp_payload {member}\n"
                      f"         {mm.group(1)} = OpLoad {v3uint} %sp_pa{k}")
    for i in range(n):
        if not (fstart <= i < fend) and re.search(r"\b(%s|%s)\b" % (re.escape(wgid_v), re.escape(nwg_v)), lines[i]) \
                and not re.match(r"\s*(OpDecorate|OpEntryPoint|OpName|%\w+ = OpVariable)", lines[i]):
            raise SplitError("WorkgroupId / NumWorkgroups read outside the entry function: " + lines[i].strip())
    out[smo] = "\n".join("         " + x for x in o)
    out[ep] = re.sub(r"(OpEntryPoint MeshEXT %\w+ \"\w+\"(?: %\w+)*)", lambda m_: m_.group(1) + " " + " ".join(new_ifaces), out[ep])
    out[em_v] = re.sub(r"OutputVertices \d+", f"OutputVertices {vmax}", out[em_v])
    out[em_p] = re.sub(r"OutputPrimitivesEXT \d+", f"OutputPrimitivesEXT {pmax}", out[em_p])
    ins = [(types[uint][2] + 1, [f"{cnames[v]} = OpConstant {uint} {v}" for v in sorted(cnames)])]
    for key, lines_ in retype_decl.items():
        vi = next(i for i in range(n) if re.match(r"\s*" + re.escape(retype_first[key]) + r" = OpVariable ", lines[i]))
        ins.append((vi, lines_))
    ins.append((MS.find(lines, r"^\s*%\w+ = OpFunction"), decl))
    for at, items in sorted(ins, key=lambda x: -x[0]):
        out[at:at] = ["         " + d for d in items]
    if add_nwg:
        out = MS.insert_before(out, r"OpDecorate %\w+ BuiltIn", ["OpDecorate %sp_nwv BuiltIn NumWorkgroups"])
    out = MS.insert_before(out, r"^\s*OpDecorate ", ['OpName %sp_vt "split_vt"', 'OpName %sp_pn "split_pn"'])
    mesh = MS.assemble("\n".join(out))
    task = MS.assemble(MS.task_module(chunks))
    rep = {"chunks": chunks, "vmax": vmax, "pmax": pmax, "slots": S, "vertex_outputs": len(vert_vars),
           "prim_outputs": len(prim_vars), "tri_cone_lines": [len(p[0]) for p in per_slot],
           "lane_map": [[lane_values(slots_of[k], fn_defs, lines, lid_v, consts, t, memo) for t in range(128)]
                        for k in range(S)]}
    return mesh, task, rep


MS_WALK = """
OpControlBarrier {c2} {c2} {c264}
%sp_wg3 = OpLoad {v3uint} {wgid}
%sp_wgx = OpCompositeExtract {uint} %sp_wg3 0
%sp_ch1 = OpIAdd {uint} %sp_wgx {c1}
%sp_is0 = OpIEqual {boolt} %sp_t0 {c0}
OpSelectionMerge %sp_pm None
OpBranchConditional %sp_is0 %sp_pb %sp_pm
%sp_pb = OpLabel
OpBranch %sp_lh
%sp_lh = OpLabel
%sp_p = OpPhi {uint} {c0} %sp_pb %sp_p_n %sp_lc
%sp_cur = OpPhi {uint} {c1} %sp_pb %sp_cur_n %sp_lc
%sp_nv = OpPhi {uint} {c0} %sp_pb %sp_nv_n %sp_lc
%sp_np = OpPhi {uint} {c0} %sp_pb %sp_np_n %sp_lc
%sp_mv = OpPhi {uint} {c0} %sp_pb %sp_mv_n %sp_lc
%sp_mp = OpPhi {uint} {c0} %sp_pb %sp_mp_n %sp_lc
OpLoopMerge %sp_lm %sp_lc None
OpBranch %sp_lcond
%sp_lcond = OpLabel
%sp_go = OpULessThan {boolt} %sp_p {P}
OpBranchConditional %sp_go %sp_body %sp_lm
%sp_body = OpLabel
%sp_kp = OpAccessChain {ptr} %sp_pk %sp_p
%sp_kw = OpLoad {uint} %sp_kp
%sp_kv = OpShiftRightLogical {uint} %sp_kw {c24}
%sp_isv = OpINotEqual {boolt} %sp_kv {c0}
%sp_i0 = OpBitwiseAnd {uint} %sp_kw {c127}
%sp_k1 = OpShiftRightLogical {uint} %sp_kw {c8}
%sp_i1 = OpBitwiseAnd {uint} %sp_k1 {c127}
%sp_k2 = OpShiftRightLogical {uint} %sp_kw {c16}
%sp_i2 = OpBitwiseAnd {uint} %sp_k2 {c127}
%sp_ap0 = OpAccessChain {ptr} %sp_vt %sp_i0
%sp_a0 = OpLoad {uint} %sp_ap0
%sp_g0 = OpBitwiseAnd {uint} %sp_a0 {c255}
%sp_nn0 = OpINotEqual {boolt} %sp_g0 %sp_cur
%sp_ex0s = OpShiftRightLogical {uint} %sp_a0 {c8}
%sp_ex0 = OpBitwiseAnd {uint} %sp_ex0s {c127}
%sp_ap1 = OpAccessChain {ptr} %sp_vt %sp_i1
%sp_a1 = OpLoad {uint} %sp_ap1
%sp_g1 = OpBitwiseAnd {uint} %sp_a1 {c255}
%sp_nn1 = OpINotEqual {boolt} %sp_g1 %sp_cur
%sp_ex1s = OpShiftRightLogical {uint} %sp_a1 {c8}
%sp_ex1 = OpBitwiseAnd {uint} %sp_ex1s {c127}
%sp_ap2 = OpAccessChain {ptr} %sp_vt %sp_i2
%sp_a2 = OpLoad {uint} %sp_ap2
%sp_g2 = OpBitwiseAnd {uint} %sp_a2 {c255}
%sp_nn2 = OpINotEqual {boolt} %sp_g2 %sp_cur
%sp_ex2s = OpShiftRightLogical {uint} %sp_a2 {c8}
%sp_ex2 = OpBitwiseAnd {uint} %sp_ex2s {c127}
%sp_d10 = OpINotEqual {boolt} %sp_i1 %sp_i0
%sp_d20 = OpINotEqual {boolt} %sp_i2 %sp_i0
%sp_d21 = OpINotEqual {boolt} %sp_i2 %sp_i1
%sp_d2 = OpLogicalAnd {boolt} %sp_d20 %sp_d21
%sp_ne0 = OpCopyObject {boolt} %sp_nn0
%sp_ne1 = OpLogicalAnd {boolt} %sp_nn1 %sp_d10
%sp_ne2 = OpLogicalAnd {boolt} %sp_nn2 %sp_d2
%sp_u0 = OpSelect {uint} %sp_ne0 {c1} {c0}
%sp_u1 = OpSelect {uint} %sp_ne1 {c1} {c0}
%sp_u2 = OpSelect {uint} %sp_ne2 {c1} {c0}
%sp_ua = OpIAdd {uint} %sp_u0 %sp_u1
%sp_add = OpIAdd {uint} %sp_ua %sp_u2
%sp_nva = OpIAdd {uint} %sp_nv %sp_add
%sp_ov1 = OpUGreaterThan {boolt} %sp_nva {vmax}
%sp_ov2 = OpUGreaterThanEqual {boolt} %sp_np {pmax}
%sp_ov3 = OpLogicalOr {boolt} %sp_ov1 %sp_ov2
%sp_ov = OpLogicalAnd {boolt} %sp_ov3 %sp_isv
%sp_cur1 = OpIAdd {uint} %sp_cur {c1}
%sp_cur2 = OpSelect {uint} %sp_ov %sp_cur1 %sp_cur
%sp_en0 = OpSelect {boolt} %sp_ov %sp_true %sp_ne0
%sp_en1 = OpSelect {boolt} %sp_ov %sp_d10 %sp_ne1
%sp_en2 = OpSelect {boolt} %sp_ov %sp_d2 %sp_ne2
%sp_eu0 = OpSelect {uint} %sp_en0 {c1} {c0}
%sp_eu1 = OpSelect {uint} %sp_en1 {c1} {c0}
%sp_eu2 = OpSelect {uint} %sp_en2 {c1} {c0}
%sp_eua = OpIAdd {uint} %sp_eu0 %sp_eu1
%sp_eut = OpIAdd {uint} %sp_eua %sp_eu2
%sp_nvb = OpSelect {uint} %sp_ov {c0} %sp_nv
%sp_npb = OpSelect {uint} %sp_ov {c0} %sp_np
%sp_nv2 = OpIAdd {uint} %sp_nvb %sp_eut
%sp_np2 = OpIAdd {uint} %sp_npb {c1}
%sp_mine = OpIEqual {boolt} %sp_cur2 %sp_ch1
%sp_doit = OpLogicalAnd {boolt} %sp_isv %sp_mine
%sp_m1 = OpIAdd {uint} %sp_mv %sp_eu0
%sp_m2 = OpIAdd {uint} %sp_m1 %sp_eu1
OpSelectionMerge %sp_vm1 None
OpBranchConditional %sp_isv %sp_vb1 %sp_vm1
%sp_vb1 = OpLabel
%sp_s0 = OpSelect {uint} %sp_en0 %sp_mv %sp_ex0
%sp_f1b = OpSelect {uint} %sp_d10 %sp_ex1 %sp_s0
%sp_s1 = OpSelect {uint} %sp_en1 %sp_m1 %sp_f1b
%sp_f2a = OpSelect {uint} %sp_d21 %sp_ex2 %sp_s1
%sp_f2 = OpSelect {uint} %sp_d20 %sp_f2a %sp_s0
%sp_s2 = OpSelect {uint} %sp_en2 %sp_m2 %sp_f2
%sp_kp0 = OpBitwiseAnd {uint} %sp_a0 {cFF00}
%sp_keep0 = OpBitwiseOr {uint} %sp_kp0 %sp_cur2
%sp_sh0 = OpShiftLeftLogical {uint} %sp_s0 {c8}
%sp_nw0a = OpBitwiseOr {uint} %sp_sh0 %sp_cur2
%sp_nw0 = OpBitwiseOr {uint} %sp_nw0a {c8000}
%sp_dn0 = OpLogicalAnd {boolt} %sp_doit %sp_en0
%sp_w0 = OpSelect {uint} %sp_dn0 %sp_nw0 %sp_keep0
%sp_kp1 = OpBitwiseAnd {uint} %sp_a1 {cFF00}
%sp_keep1 = OpBitwiseOr {uint} %sp_kp1 %sp_cur2
%sp_sh1 = OpShiftLeftLogical {uint} %sp_s1 {c8}
%sp_nw1a = OpBitwiseOr {uint} %sp_sh1 %sp_cur2
%sp_nw1 = OpBitwiseOr {uint} %sp_nw1a {c8000}
%sp_dn1 = OpLogicalAnd {boolt} %sp_doit %sp_en1
%sp_w1 = OpSelect {uint} %sp_dn1 %sp_nw1 %sp_keep1
%sp_kp2 = OpBitwiseAnd {uint} %sp_a2 {cFF00}
%sp_keep2 = OpBitwiseOr {uint} %sp_kp2 %sp_cur2
%sp_sh2 = OpShiftLeftLogical {uint} %sp_s2 {c8}
%sp_nw2a = OpBitwiseOr {uint} %sp_sh2 %sp_cur2
%sp_nw2 = OpBitwiseOr {uint} %sp_nw2a {c8000}
%sp_dn2 = OpLogicalAnd {boolt} %sp_doit %sp_en2
%sp_w2 = OpSelect {uint} %sp_dn2 %sp_nw2 %sp_keep2
OpStore %sp_ap0 %sp_w0
OpSelectionMerge %sp_wm1 None
OpBranchConditional %sp_d10 %sp_wb1 %sp_wm1
%sp_wb1 = OpLabel
OpStore %sp_ap1 %sp_w1
OpBranch %sp_wm1
%sp_wm1 = OpLabel
OpSelectionMerge %sp_wm2 None
OpBranchConditional %sp_d2 %sp_wb2 %sp_wm2
%sp_wb2 = OpLabel
OpStore %sp_ap2 %sp_w2
OpBranch %sp_wm2
%sp_wm2 = OpLabel
OpSelectionMerge %sp_wm3 None
OpBranchConditional %sp_doit %sp_wb3 %sp_wm3
%sp_wb3 = OpLabel
%sp_q1 = OpShiftLeftLogical {uint} %sp_s1 {c8}
%sp_q2 = OpShiftLeftLogical {uint} %sp_s2 {c16}
%sp_q3 = OpShiftLeftLogical {uint} %sp_mp {c24}
%sp_q4 = OpBitwiseOr {uint} %sp_s0 %sp_q1
%sp_q5 = OpBitwiseOr {uint} %sp_q4 %sp_q2
%sp_q6 = OpBitwiseOr {uint} %sp_q5 %sp_q3
%sp_qp = OpAccessChain {ptr} %sp_pn %sp_p
OpStore %sp_qp %sp_q6
OpBranch %sp_wm3
%sp_wm3 = OpLabel
OpBranch %sp_vm1
%sp_vm1 = OpLabel
%sp_cur_n = OpSelect {uint} %sp_isv %sp_cur2 %sp_cur
%sp_nv_n = OpSelect {uint} %sp_isv %sp_nv2 %sp_nv
%sp_np_n = OpSelect {uint} %sp_isv %sp_np2 %sp_np
%sp_mvi = OpSelect {uint} %sp_doit %sp_eut {c0}
%sp_mv_n = OpIAdd {uint} %sp_mv %sp_mvi
%sp_mpi = OpSelect {uint} %sp_doit {c1} {c0}
%sp_mp_n = OpIAdd {uint} %sp_mp %sp_mpi
OpBranch %sp_lc
%sp_lc = OpLabel
%sp_p_n = OpIAdd {uint} %sp_p {c1}
OpBranch %sp_lh
%sp_lm = OpLabel
%sp_cp0 = OpAccessChain {ptr} %sp_cnt {c0}
OpStore %sp_cp0 %sp_mv
%sp_cp1 = OpAccessChain {ptr} %sp_cnt {c1}
OpStore %sp_cp1 %sp_mp
%sp_cp2 = OpAccessChain {ptr} %sp_cnt {c2}
OpStore %sp_cp2 %sp_cur
OpBranch %sp_pm
%sp_pm = OpLabel
OpControlBarrier {c2} {c2} {c264}
%sp_rc0p = OpAccessChain {ptr} %sp_cnt {c0}
%sp_rc0 = OpLoad {uint} %sp_rc0p
%sp_rc1p = OpAccessChain {ptr} %sp_cnt {c1}
%sp_rc1 = OpLoad {uint} %sp_rc1p
%sp_rc2p = OpAccessChain {ptr} %sp_cnt {c2}
%sp_rc2 = OpLoad {uint} %sp_rc2p
OpSetMeshOutputsEXT %sp_rc0 %sp_rc1
"""


def main():
    import argparse
    import spv
    ap = argparse.ArgumentParser()
    ap.add_argument("spv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks", type=int, default=2)
    ap.add_argument("--vmax", type=int, default=116)
    ap.add_argument("--pmax", type=int, default=128)
    a = ap.parse_args()
    mesh, task, rep = split_mesh_lanes(spv.load(a.spv), a.chunks, a.vmax, a.pmax)
    spv.save(mesh, a.out + ".mesh.spv")
    spv.save(task, a.out + ".task.spv")
    print(rep)
    for nm, x in (("mesh", mesh), ("task", task)):
        ok, msg = MS.validate(x)
        print(nm, "spirv-val vulkan1.3:", "ok" if ok else msg)


if __name__ == "__main__":
    main()
