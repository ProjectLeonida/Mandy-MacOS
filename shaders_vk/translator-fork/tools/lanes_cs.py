"""translator-fork --lanes-in-thread-cs: a wave64 compute kernel with two console lanes in each invocation.

The compute counterpart of lanes_in_thread.py (whose helpers it imports; that module is not changed). The kernel is
translated in the native wave64 form, then rewritten on the SSA form: invocation t (t = the linear thread index of the
console's workgroup size, which the runtime keeps launching) holds console lanes L0 = t % 32 and L1 = L0 + 32 of wave
t / 32 when t < size / 2; invocations at or past the half return at once (whole SIMD groups). Each slot sees its own
console LocalInvocationId / LocalInvocationIndex / SubgroupLocalInvocationId. Lane-uniform values once, varying values
and varying-condition selections once per slot, Any/All/Ballot/FindLSB/BitExtract/BroadcastFirst/Shuffle and
BitwiseOr reductions as SIMD-group operations over both slots (lanes_in_thread's rules), atomics per slot.
Not handled by this rewrite: workgroup (LDS) memory, a barrier on a path that is not lane-uniform, a varying loop or
switch, a subgroup operation, return or store to non-function memory under lane-varying control, scans, a workgroup
that is not whole waves, GlobalInvocationId and other builtins. A kernel this rewrite takes keeps its output; one it
does not take fails the shader loudly (Refused), or with RDNA_LANES_WIDE=1 goes to lanes_wide.py (masked loops,
returns, switches and subgroup operations, workgroup memory that stays in the lane's wave, partial waves), and what
that refuses too fails the shader. RDNA_LANES_DUMP=<dir> keeps the SSA text each kernel was rewritten from.
"""
import os
import re
import tempfile

import lanes_in_thread as LIT
import lanes_wide
from lanes_in_thread import Refused, _succ, _RES, _ID, SUFFIX

ON = False


def add_arguments(ap):
    ap.add_argument("--lanes-in-thread-cs", action="store_true",
                    help="translator-fork (tools/lanes_cs.py): wave64 compute kernels are translated in the native form "
                         "and rewritten with two console lanes an invocation, one 32-wide SIMD group a wave; the "
                         "console's workgroup size is kept and the upper half of the invocations returns at once; "
                         "kernels with workgroup memory are refused; needs spirv-opt, spirv-dis, spirv-as on PATH")


def configure(a):
    global ON
    ON = bool(getattr(a, "lanes_in_thread_cs", False))


def wants_native(stage, wave64):
    return ON and wave64 and stage == "cs"


def note_meta(m):
    m["lanes_in_thread"] = "keep threads"
    m["control_flow"] = "lanes in thread (structured)"


def rewrite_file(spv):
    d = os.path.dirname(os.path.abspath(spv))
    with tempfile.TemporaryDirectory(prefix=".litcs-", dir=d) as tmp:
        ssa = os.path.join(tmp, "ssa.spv")
        LIT._run(["spirv-opt", "--target-env=vulkan1.2", "--skip-validation", "--preserve-interface",
                  "--preserve-bindings", "--scalar-replacement=0", "--ssa-rewrite", "--eliminate-dead-code-aggressive",
                  spv, "-o", ssa])
        text = LIT._run(["spirv-dis", "--raw-id", ssa]).stdout
        dump = os.environ.get("RDNA_LANES_DUMP")
        if dump:
            os.makedirs(dump, exist_ok=True)
            with open(os.path.join(dump, os.path.splitext(os.path.basename(spv))[0] + ".ssa.spvasm"), "w") as f:
                f.write(text)
        out = transform(text)
        sa = os.path.join(tmp, "lit.spvasm")
        open(sa, "w").write(out)
        lit = os.path.join(tmp, "lit.spv")
        LIT._run(["spirv-as", "--target-env", "vulkan1.2", sa, "-o", lit])
        if out.startswith(lanes_wide.MARK):
            lit = lanes_wide.finish(tmp, lit)
        LIT._run(["spirv-val", "--target-env", "vulkan1.2", "--allow-offset-texture-operand", lit])
        os.replace(lit, spv)
    return True


class Module(LIT.Module):
    def __init__(self, text):
        self.lines = [l.strip() for l in text.splitlines() if l.strip() and not l.lstrip().startswith(";")]
        L = self.lines
        ep = next(l for l in L if l.startswith("OpEntryPoint"))
        if ep.split()[1] != "GLCompute":
            raise Refused("not a compute kernel")
        self.main = ep.split()[2]
        self.builtin = {}
        for l in L:
            m = re.match(r"^OpDecorate (%[\w.]+) BuiltIn (\w+)$", l)
            if m:
                self.builtin[m.group(1)] = m.group(2)
        self.a = next(i for i, l in enumerate(L) if l.startswith(self.main + " = OpFunction"))
        self.z = next(i for i in range(self.a, len(L)) if L[i] == "OpFunctionEnd")
        self.first_fn = next(i for i, l in enumerate(L) if " = OpFunction " in l)
        self.types = {}
        for l in L[:self.first_fn]:
            m = re.match(r"^(%[\w.]+) = (OpType\w+)(.*)$", l)
            if m:
                self.types[(m.group(2) + m.group(3)).strip()] = m.group(1)
        self.glsl = next((l.split()[0] for l in L[:self.first_fn] if 'OpExtInstImport "GLSL.std.450"' in l), None)
        self.workgroup_vars = [l.split()[0] for l in L[:self.first_fn]
                               if re.match(r"^%[\w.]+ = OpVariable %[\w.]+ Workgroup", l)]
        fn = L[self.a + 1:self.z]
        self.params = [l for l in fn if " = OpFunctionParameter " in l]
        self.blocks, self.order = {}, []
        cur = None
        for l in fn:
            m = re.match(r"^(%[\w.]+) = OpLabel$", l)
            if m:
                cur = m.group(1)
                self.blocks[cur] = []
                self.order.append(cur)
            elif cur is not None:
                self.blocks[cur].append(l)


LANE_KINDS = ("LocalInvocationIndex", "SubgroupLocalInvocationId", "LocalInvocationId")


def transform(text):
    try:
        return narrow(text)
    except Refused as e:
        if not lanes_wide.enabled():
            raise
        first = str(e)
    try:
        return lanes_wide.transform(Module(text))
    except Refused as e:
        raise Refused("%s (first: %s)" % (e, first[:80]))


def narrow(text):
    M = Module(text)
    uint = M.types.get("OpTypeInt 32 0")
    boolt = M.types.get("OpTypeBool")
    v4u = M.types.get("OpTypeVector %s 4" % uint)
    v3u = M.types.get("OpTypeVector %s 3" % uint)
    if not (uint and boolt and v4u and M.glsl):
        raise Refused("missing uint/bool/uvec4 type or GLSL.std.450")
    if M.workgroup_vars:
        raise Refused("workgroup memory %s" % M.workgroup_vars)
    lane_vars = {v: k for v, k in M.builtin.items() if k in LANE_KINDS}
    if any(k in ("GlobalInvocationId", "SubgroupId", "NumSubgroups", "SubgroupSize") for k in M.builtin.values()):
        raise Refused("another invocation builtin is used")
    blocks, order = M.blocks, M.order
    inputs = [l.split()[0] for l in M.lines[:M.first_fn] if re.match(r"^%[\w.]+ = OpVariable %[\w.]+ Input$", l)]
    known = LANE_KINDS + ("WorkgroupId", "NumWorkgroups")
    loaded = {_ID.findall(l)[2] for b in order for l in blocks[b] if " = OpLoad " in l and len(_ID.findall(l)) > 2}
    for v in inputs:
        if v in loaded and M.builtin.get(v) not in known:
            raise Refused("input %s (%s) is read" % (v, M.builtin.get(v, "not a builtin")))
    for l in M.lines[M.first_fn:M.a] + M.lines[M.z + 1:]:
        if " = OpLoad " in l and len(_ID.findall(l)) > 2 and _ID.findall(l)[2] in lane_vars:
            raise Refused("a helper function reads the invocation index")
        op = (_RES.match(l).group(2) if _RES.match(l) else l.split()[0])
        if op.startswith("OpGroupNonUniform") or op == "OpControlBarrier":
            raise Refused("a helper function has %s" % op)
    for b in order:
        for l in blocks[b]:
            if re.search(r"OpGroupNonUniform\w+ %[\w.]+ %[\w.]+ (InclusiveScan|ExclusiveScan|ClusteredReduce)", l):
                raise Refused("subgroup scan: " + l[:60])
    if v3u is None and any(k == "LocalInvocationId" for k in lane_vars.values()):
        raise Refused("no uvec3 type")
    fvars = {l.split()[0] for l in blocks[order[0]] if re.match(r"^%[\w.]+ = OpVariable %[\w.]+ Function", l)}
    base = {}
    for b in order:
        for l in blocks[b]:
            m = re.match(r"^(%[\w.]+) = OpAccessChain %[\w.]+ (%[\w.]+)", l)
            if m:
                base[m.group(1)] = base.get(m.group(2), m.group(2))
    V = set()
    region, owner, vheads, vmerge = set(), {}, {}, set()
    changed = True
    while changed:
        changed = False
        for b in order:
            inr = b in region
            for l in blocks[b]:
                m = _RES.match(l)
                if m:
                    r, op, rest = m.groups()
                    if r in V:
                        continue
                    toks = _ID.findall(rest)
                    if inr:
                        v = True
                    elif op == "OpLoad":
                        v = toks[1] in lane_vars or toks[1] in V
                    elif op in ("OpGroupNonUniformAny", "OpGroupNonUniformAll", "OpGroupNonUniformBallot",
                                "OpGroupNonUniformBallotFindLSB", "OpGroupNonUniformBroadcastFirst",
                                "OpGroupNonUniformBitwiseOr"):
                        v = False
                    elif op in ("OpGroupNonUniformShuffle", "OpGroupNonUniformBallotBitExtract"):
                        v = toks[-1] in V
                    elif op == "OpPhi":
                        v = b in vmerge or any(t in V for t in toks[1::2])
                    elif op == "OpVariable":
                        v = False
                    elif op.startswith("OpAtomic") and op != "OpAtomicLoad":
                        v = True
                    else:
                        v = any(t in V for t in toks[1:])
                    if v:
                        V.add(r)
                        changed = True
                    continue
                p = l.split()
                if p[0] == "OpStore":
                    tgt = base.get(p[1], p[1])
                    if tgt in fvars and tgt not in V and (inr or p[2] in V or p[1] in V):
                        V.add(tgt)
                        changed = True
        for b in order:
            if b in region:
                continue
            term = blocks[b][-1].split()
            if term[0] == "OpBranchConditional" and term[1] in V and b not in vheads:
                mg = [l.split()[1] for l in blocks[b] if l.startswith("OpSelectionMerge ")]
                if not mg:
                    raise Refused("lane-varying branch without a selection merge (a varying loop) in " + b)
                mrg = mg[0]
                seen, work = [], [s for s in term[2:4] if s != mrg]
                while work:
                    x = work.pop()
                    if x in seen or x == mrg:
                        continue
                    if x not in blocks:
                        raise Refused("varying construct leaves the function")
                    seen.append(x)
                    work += _succ(blocks[x][-1])
                vheads[b] = (term[1], mrg, term[2], term[3], [x for x in order if x in set(seen)])
                vmerge.add(mrg)
                for x in seen:
                    region.add(x)
                    owner.setdefault(x, b)
                changed = True
            elif term[0] == "OpSwitch" and term[1] in V:
                raise Refused("lane-varying switch in " + b)
        for h in [h for h in vheads if h in region]:
            vmerge.discard(vheads[h][1])
            del vheads[h]
    outer = {h: info for h, info in vheads.items() if h not in region}
    for h, (c, mrg, t, f, rg) in outer.items():
        rs = set(rg)
        for x in rg:
            for s in _succ(blocks[x][-1]):
                if s not in rs and s != mrg:
                    raise Refused("varying construct %s branches out of its region to %s" % (h, s))
        for x in rg:
            for l in blocks[x]:
                op = (_RES.match(l).group(2) if _RES.match(l) else l.split()[0])
                if op.startswith("OpGroupNonUniform") or op in ("OpControlBarrier", "OpMemoryBarrier", "OpReturn",
                                                                "OpReturnValue", "OpKill", "OpTerminateInvocation",
                                                                "OpUnreachable"):
                    raise Refused("%s under lane-varying control in %s" % (op, x))
                if op in ("OpAtomicStore", "OpStore") and l.split()[1] not in V and \
                        base.get(l.split()[1], l.split()[1]) not in fvars:
                    raise Refused("memory store under lane-varying control in %s" % x)
        preds = [y for y in order if mrg in _succ(blocks[y][-1])]
        if any(y != h and y not in rs for y in preds):
            raise Refused("merge %s of %s has a predecessor outside the construct" % (mrg, h))
    size = None
    for l in M.lines[:M.first_fn]:
        m = re.match(r"^OpExecutionMode %s LocalSize (\d+) (\d+) (\d+)$" % re.escape(M.main), l)
        if m:
            size = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    threads = size[0] * size[1] * size[2] if size else None
    if not threads or threads % 64:
        raise Refused("workgroup of %s invocations (whole waves only)" % threads)
    return _emit(M, V, region, outer, vmerge, fvars, base, lane_vars, size,
                 {"uint": uint, "bool": boolt, "v4u": v4u, "v3u": v3u})


def _emit(M, V, region, outer, vmerge, fvars, base, lane_vars, size, T):
    blocks, order = M.blocks, M.order
    uint, boolt, v4u, v3u, glsl = T["uint"], T["bool"], T["v4u"], T["v3u"], M.glsl
    threads = size[0] * size[1] * size[2]
    P1 = set(V) | region
    for b in region:
        for l in blocks[b]:
            m = _RES.match(l)
            if m:
                P1.add(m.group(1))
    consts = {}

    def cu(n):
        if n not in consts:
            consts[n] = "%%litc_c%d" % n
        return consts[n]

    fresh = [0]

    def tmp():
        fresh[0] += 1
        return "%%litc_t%d" % fresh[0]

    def m1(tok, hmap=None):
        if hmap and tok in hmap:
            return hmap[tok]
        return tok + SUFFIX if tok in P1 else tok

    def map1(line, hmap=None):
        return _ID.sub(lambda m: m1(m.group(0), hmap), line)

    def ver(tok, k):
        return m1(tok) if k else tok

    lane_src = {}
    for v, kind in lane_vars.items():
        lane_src[v] = {"LocalInvocationIndex": ("%litc_li0", "%litc_li1"),
                       "SubgroupLocalInvocationId": ("%litc_ln0", "%litc_ln1"),
                       "LocalInvocationId": ("%litc_id0", "%litc_id1")}[kind]

    def lane_load(l, k, hmap=None):
        m = _RES.match(l)
        if m and m.group(2) == "OpLoad":
            toks = _ID.findall(m.group(3))
            if toks[1] in lane_src:
                r = m.group(1) if not k else m1(m.group(1), hmap)
                return "%s = OpCopyObject %s %s" % (r, toks[0], lane_src[toks[1]][k])
        return None

    def group(l):
        r, op, rest = _RES.match(l).groups()
        toks = _ID.findall(rest)
        ty, scope = toks[0], toks[1]
        o = []
        if op in ("OpGroupNonUniformAny", "OpGroupNonUniformAll"):
            b = toks[2]
            if b in V:
                t = tmp()
                o.append("%s = %s %s %s %s" % (t, "OpLogicalOr" if op.endswith("Any") else "OpLogicalAnd", boolt, b, m1(b)))
                o.append("%s = %s %s %s %s" % (r, op, ty, scope, t))
            else:
                o.append("%s = OpCopyObject %s %s" % (r, ty, b))
        elif op == "OpGroupNonUniformBitwiseOr":
            if "Reduce" not in rest.split():
                raise Refused("BitwiseOr group operation " + rest[:40])
            b = toks[-1]
            if b in V:
                t = tmp()
                o.append("%s = OpBitwiseOr %s %s %s" % (t, ty, b, m1(b)))
                o.append("%s = OpGroupNonUniformBitwiseOr %s %s Reduce %s" % (r, ty, scope, t))
            else:
                o.append("%s = OpCopyObject %s %s" % (r, ty, b))
        elif op == "OpGroupNonUniformBallot":
            b = toks[2]
            if b in V:
                w0, w1, x0, x1 = tmp(), tmp(), tmp(), tmp()
                o += ["%s = OpGroupNonUniformBallot %s %s %s" % (w0, ty, scope, b),
                      "%s = OpGroupNonUniformBallot %s %s %s" % (w1, ty, scope, m1(b)),
                      "%s = OpCompositeExtract %s %s 0" % (x0, uint, w0),
                      "%s = OpCompositeExtract %s %s 0" % (x1, uint, w1),
                      "%s = OpCompositeConstruct %s %s %s %s %s" % (r, ty, x0, x1, cu(0), cu(0))]
            else:
                x = tmp()
                o += ["%s = OpSelect %s %s %s %s" % (x, uint, b, cu(0xFFFFFFFF), cu(0)),
                      "%s = OpCompositeConstruct %s %s %s %s %s" % (r, ty, x, x, cu(0), cu(0))]
        elif op == "OpGroupNonUniformBallotFindLSB":
            bal = toks[2]
            if bal in V:
                raise Refused("varying ballot in FindLSB")
            x, y, lx, ly, hy, nz = (tmp() for _ in range(6))
            o += ["%s = OpCompositeExtract %s %s 0" % (x, uint, bal), "%s = OpCompositeExtract %s %s 1" % (y, uint, bal),
                  "%s = OpExtInst %s %s FindILsb %s" % (lx, uint, glsl, x),
                  "%s = OpExtInst %s %s FindILsb %s" % (ly, uint, glsl, y),
                  "%s = OpIAdd %s %s %s" % (hy, uint, ly, cu(32)),
                  "%s = OpINotEqual %s %s %s" % (nz, boolt, x, cu(0)),
                  "%s = OpSelect %s %s %s %s" % (r, ty, nz, lx, hy)]
        elif op == "OpGroupNonUniformBallotBitExtract":
            bal, idx = toks[2], toks[3]
            if bal in V:
                raise Refused("varying ballot in BallotBitExtract")
            x, y = tmp(), tmp()
            o += ["%s = OpCompositeExtract %s %s 0" % (x, uint, bal), "%s = OpCompositeExtract %s %s 1" % (y, uint, bal)]
            for k in ((0,) if idx not in V else (0, 1)):
                ik = ver(idx, k)
                rk = r if k == 0 else m1(r)
                lo, w, i5, sh, bit = tmp(), tmp(), tmp(), tmp(), tmp()
                o += ["%s = OpULessThan %s %s %s" % (lo, boolt, ik, cu(32)),
                      "%s = OpSelect %s %s %s %s" % (w, uint, lo, x, y),
                      "%s = OpBitwiseAnd %s %s %s" % (i5, uint, ik, cu(31)),
                      "%s = OpShiftRightLogical %s %s %s" % (sh, uint, w, i5),
                      "%s = OpBitwiseAnd %s %s %s" % (bit, uint, sh, cu(1)),
                      "%s = OpINotEqual %s %s %s" % (rk, ty, bit, cu(0))]
        elif op == "OpGroupNonUniformBroadcastFirst":
            x = toks[2]
            o.append(l if x in V else "%s = OpCopyObject %s %s" % (r, ty, x))
        elif op == "OpGroupNonUniformShuffle":
            v, idx = toks[2], toks[3]
            v1 = m1(v) if v in V else v
            if v not in V:
                o.append("%s = OpCopyObject %s %s" % (r, ty, v))
                if idx in V:
                    o.append("%s = OpCopyObject %s %s" % (m1(r), ty, v))
                return o
            for k in ((0,) if idx not in V else (0, 1)):
                ik = ver(idx, k)
                rk = r if k == 0 else m1(r)
                lo, i5 = tmp(), tmp()
                o += ["%s = OpULessThan %s %s %s" % (lo, boolt, ik, cu(32)),
                      "%s = OpBitwiseAnd %s %s %s" % (i5, uint, ik, cu(31))]
                if idx not in V:
                    sv = tmp()
                    o += ["%s = OpSelect %s %s %s %s" % (sv, ty, lo, v, v1),
                          "%s = OpGroupNonUniformShuffle %s %s %s %s" % (rk, ty, scope, sv, i5)]
                else:
                    s0, s1 = tmp(), tmp()
                    o += ["%s = OpGroupNonUniformShuffle %s %s %s %s" % (s0, ty, scope, v, i5),
                          "%s = OpGroupNonUniformShuffle %s %s %s %s" % (s1, ty, scope, v1, i5),
                          "%s = OpSelect %s %s %s %s" % (rk, ty, lo, s0, s1)]
        else:
            raise Refused("subgroup operation " + op)
        return o

    def uniform_line(l, b, i):
        if l.startswith("OpControlBarrier"):
            return []
        m = _RES.match(l)
        if m:
            r, op = m.group(1), m.group(2)
            ll = lane_load(l, 0)
            if ll:
                return [ll, lane_load(l, 1)]
            if op.startswith("OpGroupNonUniform"):
                return group(l)
            if op == "OpVariable":
                return [l, map1(l)] if r in V else [l]
            if r in V:
                return [l, map1(l)]
            return [l]
        p = l.split()
        if p[0] == "OpStore" and (base.get(p[1], p[1]) in V or p[1] in V):
            return [l, map1(l)]
        return [l]

    def clone(rb, k, h, mrg, ms0):
        lab = rb if k == 0 else m1(rb)
        o = [lab + " = OpLabel"]
        hmap = {h: ms0} if k else None
        for l in blocks[rb]:
            ll = lane_load(l, k, hmap)
            if ll:
                o.append(ll)
                continue
            if k == 0:
                if _succ(l) or l.startswith(("OpSelectionMerge", "OpLoopMerge")):
                    l = _ID.sub(lambda m: ms0 if m.group(0) == mrg else m.group(0), l)
                o.append(l)
            else:
                o.append(map1(l, hmap))
        return o

    def merge_phis(mrg, k, h, ms0):
        o = []
        for l in blocks[mrg]:
            m = _RES.match(l)
            if not m or m.group(2) != "OpPhi":
                continue
            r, rest = m.group(1), m.group(3)
            toks = _ID.findall(rest)
            ty, pairs = toks[0], toks[1:]
            parts = []
            for j in range(0, len(pairs), 2):
                val, lab = pairs[j], pairs[j + 1]
                if k == 0:
                    parts += [val, lab]
                else:
                    parts += [m1(val), ms0 if lab == h else m1(lab)]
            o.append("%s = OpPhi %s %s" % (r if k == 0 else m1(r), ty, " ".join(parts)))
        return o

    entry = order[0]
    merge_of = {mrg: h for h, (c, mrg, t, f, rg) in outer.items()}
    out = []
    for b in order:
        if b in region:
            continue
        out.append(b + " = OpLabel")
        lines = blocks[b]
        body = list(enumerate(lines))
        if b in merge_of:
            h = merge_of[b]
            out += merge_phis(b, 1, h, b + "_s0")
            body = [(i, l) for i, l in body if not (_RES.match(l) and _RES.match(l).group(2) == "OpPhi")]
        if b == entry:
            nvar = 0
            while nvar < len(lines) and re.match(r"^%[\w.]+ = OpVariable ", lines[nvar]):
                nvar += 1
            for l in lines[:nvar]:
                out += uniform_line(l, b, -1)
            out += lane_setup(size, uint, boolt, v3u, cu, lane_vars)
            out += ["OpSelectionMerge %litc_go None", "OpBranchConditional %litc_on %litc_go %litc_idle",
                    "%litc_idle = OpLabel", "OpReturn", "%litc_go = OpLabel"]
            body = body[nvar:]
        if b in outer:
            c, mrg, t, f, rg = outer[b]
            body = [(i, l) for i, l in body if not l.startswith("OpSelectionMerge ")]
            for i, l in body[:-1]:
                out += uniform_line(l, b, i)
            ms0 = mrg + "_s0"
            out += ["OpSelectionMerge %s None" % ms0,
                    "OpBranchConditional %s %s %s" % (c, ms0 if t == mrg else t, ms0 if f == mrg else f)]
            for rb in rg:
                out += clone(rb, 0, b, mrg, ms0)
            out.append(ms0 + " = OpLabel")
            out += merge_phis(mrg, 0, b, ms0)
            out += ["OpSelectionMerge %s None" % mrg,
                    "OpBranchConditional %s %s %s" % (m1(c), mrg if t == mrg else m1(t), mrg if f == mrg else m1(f))]
            for rb in rg:
                out += clone(rb, 1, b, mrg, ms0)
        else:
            for i, l in body:
                out += uniform_line(l, b, i)
    tail_from = out.index("%litc_go = OpLabel")
    for i in range(tail_from, len(out)):
        m = _RES.match(out[i])
        if m and m.group(2) == "OpPhi":
            out[i] = re.sub(r"(?<=\s)%s(?=\s|$)" % re.escape(entry), "%litc_go", out[i])
    L = M.lines
    head = L[:M.first_fn]
    head += ["%s = OpConstant %s %d" % (cid, uint, n) for n, cid in sorted(consts.items())]
    fn_head = L[M.a:M.a + 1] + M.params
    return "\n".join(head + L[M.first_fn:M.a] + fn_head + out + ["OpFunctionEnd"] + L[M.z + 1:]) + "\n"


def lane_setup(size, uint, boolt, v3u, cu, lane_vars):
    """Slot k of invocation t (t = x + X * (y + Y * z) of the launched id) is console index (t / 32) * 64 + t % 32 + 32 k
    of the same workgroup size; invocations t >= half return."""
    X, Y, Z = size
    threads = X * Y * Z
    src = next((v for v, k in lane_vars.items() if k == "LocalInvocationId"), None)
    lidx = next((v for v, k in lane_vars.items() if k == "LocalInvocationIndex"), None)
    o = []
    if lidx is not None:
        o.append("%%litc_t = OpLoad %s %s" % (uint, lidx))
    elif src is not None:
        o += ["%%litc_id = OpLoad %s %s" % (v3u, src),
              "%%litc_ix = OpCompositeExtract %s %%litc_id 0" % uint,
              "%%litc_iy = OpCompositeExtract %s %%litc_id 1" % uint,
              "%%litc_iz = OpCompositeExtract %s %%litc_id 2" % uint,
              "%%litc_zy = OpIMul %s %%litc_iz %s" % (uint, cu(Y)),
              "%%litc_yy = OpIAdd %s %%litc_zy %%litc_iy" % uint,
              "%%litc_yx = OpIMul %s %%litc_yy %s" % (uint, cu(X)),
              "%%litc_t = OpIAdd %s %%litc_yx %%litc_ix" % uint]
    else:
        raise Refused("no invocation index input to derive the lanes from")
    o += ["%%litc_on = OpULessThan %s %%litc_t %s" % (boolt, cu(threads // 2)),
          "%%litc_w = OpShiftRightLogical %s %%litc_t %s" % (uint, cu(5)),
          "%%litc_ln0 = OpBitwiseAnd %s %%litc_t %s" % (uint, cu(31)),
          "%%litc_wb = OpShiftLeftLogical %s %%litc_w %s" % (uint, cu(6)),
          "%%litc_li0 = OpIAdd %s %%litc_wb %%litc_ln0" % uint,
          "%%litc_li1 = OpIAdd %s %%litc_li0 %s" % (uint, cu(32)),
          "%%litc_ln1 = OpIAdd %s %%litc_ln0 %s" % (uint, cu(32))]
    if src is not None:
        for k in (0, 1):
            li = "%%litc_li%d" % k
            o += ["%%litc_x%d = OpUMod %s %s %s" % (k, uint, li, cu(X)),
                  "%%litc_q%d = OpUDiv %s %s %s" % (k, uint, li, cu(X)),
                  "%%litc_y%d = OpUMod %s %%litc_q%d %s" % (k, uint, k, cu(Y)),
                  "%%litc_z%d = OpUDiv %s %%litc_q%d %s" % (k, uint, k, cu(Y)),
                  "%%litc_id%d = OpCompositeConstruct %s %%litc_x%d %%litc_y%d %%litc_z%d" % (k, v3u, k, k, k)]
    return o


if __name__ == "__main__":
    import shutil
    import sys
    if len(sys.argv) != 3:
        raise SystemExit("lanes_cs.py IN.spv OUT.spv")
    shutil.copyfile(sys.argv[1], sys.argv[2])
    rewrite_file(sys.argv[2])
    print("ok")
