#!/usr/bin/env python3
"""MSL passes for lanes-in-thread mesh rows (translator fork --lanes-in-thread: two console lanes a thread).

privatize_pairs: SPIRV-Cross stages every mesh output in a threadgroup array that main0 copies into the mesh object.
In a lane-pair program each thread writes two elements of each array, at its two console lanes (slot 0 first, then
slot 1, each through one index variable), and nothing else reads them. Each array becomes two thread variables; the
copy section runs once per slot with the slot's lane (L0 = 64 (t / 32) + t % 32, L1 = L0 + 32) as the vertex and
primitive index. A program with any other use is left alone.
capture_pairs: mspeed.capture for such a program: thread t writes the records of its two lanes.
"""
import re
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "d3d12_metal", "tools"))
import mspeed  # noqa: E402
import mesh_out_private as MOP  # noqa: E402

LANE0 = "(((gl_LocalInvocationIndex >> 5u) << 6u) + (gl_LocalInvocationIndex & 31u))"


def _copy_section(body):
    a = body.index("    spvMesh.set_primitive_count(")
    z = body.rindex("}")
    return a, z


def privatize_pairs(msl):
    arrays = MOP.staged_arrays(msl)
    if not arrays:
        return None, "no staged outputs"
    s0, lp0, rp0, bs0, be0 = mspeed.functions(msl)["main0"]
    body = msl[bs0:be0]
    ca, cz = _copy_section(body)
    copy = body[ca:cz]
    pre = msl[:bs0] + body[:ca]
    idx = []
    for name, t, n in arrays:
        for m in re.finditer(r"(?<![.\w])" + re.escape(name) + r"\[(\w+)\]", pre):
            if m.group(1) not in idx:
                idx.append(m.group(1))
    if len(idx) != 2 or any(not re.fullmatch(r"_\d+", i) for i in idx):
        return None, "index variables %s" % idx[:6]
    i0, i1 = idx
    out = pre
    for name, t, n in arrays:
        e = re.escape(name)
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
    names = [n for n, _, _ in arrays]
    if "const uint spvVI = gl_LocalInvocationIndex;" not in copy or "const uint spvPI = gl_LocalInvocationIndex;" not in copy:
        return None, "copy section"
    head_end = copy.index("    const uint spvVI")
    head, per = copy[:head_end], copy[head_end:]
    per = per.replace("if (gl_LocalInvocationIndex < spvMeshSizes.x)", "if (spvVI < spvMeshSizes.x)")
    per = per.replace("if (gl_LocalInvocationIndex < spvMeshSizes.y)", "if (spvPI < spvMeshSizes.y)")
    if "gl_LocalInvocationIndex" in per.replace("const uint spvVI = gl_LocalInvocationIndex;", "").replace(
            "const uint spvPI = gl_LocalInvocationIndex;", ""):
        return None, "copy section reads the thread index"
    slots = []
    for k in (0, 1):
        lane = LANE0 if k == 0 else "(%s + 32u)" % LANE0
        p = per.replace("const uint spvVI = gl_LocalInvocationIndex;", "const uint spvVI = %s;" % lane)
        p = p.replace("const uint spvPI = gl_LocalInvocationIndex;", "const uint spvPI = %s;" % lane)
        for n in names:
            p = re.sub(r"(?<![.\w])" + re.escape(n) + r"\[(?:spvVI|spvPI)\]", "%s_%d" % (n, k), p)
        for n in names:
            if re.search(r"(?<![.\w])" + re.escape(n) + r"\b(?!_[01])", p):
                return None, "copy section: other use of " + n
        slots.append("    {\n" + p + "    }\n")
    new = out + head + "".join(slots) + body[cz:] + msl[be0:]
    return new, None


def capture_pairs(msl):
    """mspeed.capture for a privatize_pairs program: per group 129 records of R words (record 0: mesh sizes), lane L
    at record 1 + L, written by the thread that holds L (each thread its two lanes)."""
    s, lp, rp, bs, be = mspeed.functions(msl)["main0"]
    body = msl[bs:be]
    st = re.search(r"struct spvPerVertex\n\{\n(.*?)\n\};", msl, re.S).group(1)
    attrs = re.findall(r"float4 m_(\d+) \[\[user\(locn(\d+)\)\]\];", st)
    rec = 4 + 4 * len(attrs) + 4
    lines = ["    {", "        device uint* mo = _mout + (gl_WorkGroupID.x * 129u) * %du;" % rec,
             "        if (gl_LocalInvocationIndex == 0) { mo[0] = spvMeshSizes.x; mo[1] = spvMeshSizes.y; mo[2] = 0x5eed5eedu; }"]
    pos = "gl_Position_%d" if re.search(r"\bgl_Position_0\b", body) else "gl_MeshVerticesEXT_%d.gl_Position"
    for k in (0, 1):
        lane = LANE0 if k == 0 else "(%s + 32u)" % LANE0
        p = pos % k
        lines += ["        if (%s < 128u)" % lane, "        {",
                  "        device uint* r = mo + (1u + %s) * %du;" % (lane, rec),
                  "        r[0] = as_type<uint>(%s.x); r[1] = as_type<uint>(%s.y); r[2] = as_type<uint>(%s.z); r[3] = as_type<uint>(%s.w);" % (p, p, p, p)]
        for j, (m, loc) in enumerate(attrs):
            o = 4 + 4 * j
            v = "_%s_%d" % (m, k)
            lines.append("        r[%d] = as_type<uint>(%s.x); r[%d] = as_type<uint>(%s.y); r[%d] = as_type<uint>(%s.z); r[%d] = as_type<uint>(%s.w);"
                         % (o, v, o + 1, v, o + 2, v, o + 3, v))
        o = 4 + 4 * len(attrs)
        lines.append("        r[%d] = gl_PrimitiveTriangleIndicesEXT_%d.x; r[%d] = gl_PrimitiveTriangleIndicesEXT_%d.y; r[%d] = gl_PrimitiveTriangleIndicesEXT_%d.z; r[%d] = uint(gl_MeshPrimitivesEXT_%d.gl_CullPrimitiveEXT);"
                     % (o, k, o + 1, k, o + 2, k, o + 3, k))
        lines.append("        }")
    lines.append("    }")
    anchor = "    threadgroup_barrier(mem_flags::mem_threadgroup);\n    if (spvMeshSizes.y == 0)"
    if anchor not in body:
        raise ValueError("capture: no copy section")
    body = body.replace(anchor, "    threadgroup_barrier(mem_flags::mem_threadgroup);\n" + "\n".join(lines) + "\n    if (spvMeshSizes.y == 0)", 1)
    msl = msl[:bs] + body + msl[be:]
    s, lp, rp, bs, be = mspeed.functions(msl)["main0"]
    msl = msl[:rp - 1] + ", device uint* _mout [[buffer(30)]]" + msl[rp - 1:]
    return msl, {"record_words": rec, "attributes": [int(l) for _, l in attrs]}
