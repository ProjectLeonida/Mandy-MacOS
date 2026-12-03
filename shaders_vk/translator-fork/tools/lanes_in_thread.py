"""translator-fork --lanes-in-thread: a wave64 mesh shader with two console lanes in each invocation.

The shader is translated in the translator's native wave64 form (structured, subgroup operations over a 64-lane
wave), then rewritten here: invocation t (SIMD group t / 32, SIMD lane t % 32) holds console lanes
L0 = t % 32 and L1 = L0 + 32 of wave t / 32, so a wave is one 32-wide SIMD group and every cross-lane operation is a
SIMD-group operation. Nothing goes through threadgroup memory and there is no round scheduler.

On the SSA form (spirv-opt scalar replacement + SSA rewrite + dead-code elimination):
- a lane-uniform value (scalars, wave votes, ballots, first-lane reads) is computed once; a lane-varying value twice,
  slot 0 under its own id, slot 1 under "<id>_p1";
- a selection construct whose condition varies by lane runs twice in sequence (slot 0's, then slot 1's), each copy
  specialised to its slot; its merge phis get one version per slot;
- Any/All over (slot 0, slot 1); Ballot = (SIMD ballot of slot 0, of slot 1); BallotFindLSB / BallotBitExtract on
  those 64 bits;
  Shuffle reads lane i from slot i / 32 of SIMD lane i % 32; BroadcastFirst reads lane 0 (every lane is on at
  uniform control flow, the only place the native form has subgroup operations); over a lane-uniform operand each of
  them is that operand (Ballot: all 64 bits or none);
- LocalInvocationIndex / SubgroupLocalInvocationId become the slot's console index / lane;
- atomics other than load/store run once per slot.
Refused (Refused, never a silent fallback): a varying loop or switch, a subgroup operation, barrier, return or
mesh-output count under lane-varying control, workgroup memory other than the mesh-count word, a last barrier that is
not on every path or sits in a loop, reads of other invocation inputs (all workgroup barriers but the last are dropped:
with no LDS they order nothing). --lanes-keep-threads keeps the console's workgroup size: invocations past the half
skip everything before that last barrier and write no output.
"""
import os
import re
import subprocess
import tempfile

ON = False
KEEP_THREADS = False
SUFFIX = "_p1"
_ID = re.compile(r"%[\w.]+")
_RES = re.compile(r"^(%[\w.]+) = (Op\w+)(.*)$")
UNIFORM_GROUP = ("OpGroupNonUniformAny", "OpGroupNonUniformAll", "OpGroupNonUniformBallot",
                 "OpGroupNonUniformBallotFindLSB", "OpGroupNonUniformBroadcastFirst", "OpGroupNonUniformShuffle")


class Refused(Exception):
    pass


def add_arguments(ap):
    ap.add_argument("--lanes-in-thread", action="store_true",
                    help="translator-fork (tools/lanes_in_thread.py): wave64 mesh shaders are translated in the native "
                         "form and rewritten with two console lanes an invocation, one 32-wide SIMD group a wave "
                         "(half the threads, no exchange rounds); takes precedence over --wave64-emulate for mesh "
                         "shaders; needs spirv-opt, spirv-dis, spirv-as on PATH")
    ap.add_argument("--lanes-keep-threads", action="store_true",
                    help="translator-fork, with --lanes-in-thread: keep the console's workgroup size; invocations past "
                         "the half hold no lanes, skip the program and only meet the others at the barrier before the "
                         "mesh outputs (for a runtime that launches the console's thread count)")


def configure(a):
    global ON, KEEP_THREADS
    ON = bool(getattr(a, "lanes_in_thread", False))
    KEEP_THREADS = bool(getattr(a, "lanes_keep_threads", False))


def wants_native(stage, wave64):
    return ON and wave64 and stage == "ms"


def note_meta(m):
    """Index entry of a rewritten module: half the invocations, two console lanes each."""
    ls = m.get("local_size")
    if isinstance(ls, list) and ls and ls[0] % 2 == 0 and not KEEP_THREADS:
        m["local_size"] = [ls[0] // 2] + ls[1:]
    m["lanes_in_thread"] = "keep threads" if KEEP_THREADS else True
    m["control_flow"] = "lanes in thread (structured)"


def _run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise Refused("%s: %s" % (os.path.basename(cmd[0]), (r.stderr or r.stdout).strip()[:300]))
    return r


def rewrite_file(spv):
    """Rewrite the native module at spv in place (validated); Refused when the shape is not supported."""
    d = os.path.dirname(os.path.abspath(spv))
    with tempfile.TemporaryDirectory(prefix=".lit-", dir=d) as tmp:
        ssa = os.path.join(tmp, "ssa.spv")
        _run(["spirv-opt", "--target-env=vulkan1.2", "--skip-validation", "--preserve-interface", "--preserve-bindings",
              "--scalar-replacement=0", "--ssa-rewrite", "--eliminate-dead-code-aggressive", spv, "-o", ssa])
        text = _run(["spirv-dis", "--raw-id", ssa]).stdout
        out = transform(text)
        sa = os.path.join(tmp, "lit.spvasm")
        open(sa, "w").write(out)
        lit = os.path.join(tmp, "lit.spv")
        _run(["spirv-as", "--target-env", "vulkan1.2", sa, "-o", lit])
        _run(["spirv-val", "--target-env", "vulkan1.2", "--allow-offset-texture-operand", lit])
        os.replace(lit, spv)
    return True


def _succ(term):
    p = term.split()
    if p[0] == "OpBranch":
        return [p[1]]
    if p[0] == "OpBranchConditional":
        return p[2:4]
    if p[0] == "OpSwitch":
        return [p[2]] + p[4::2]
    return []


class Module:
    def __init__(self, text):
        self.lines = [l.strip() for l in text.splitlines() if l.strip() and not l.lstrip().startswith(";")]
        L = self.lines
        ep = next(l for l in L if l.startswith("OpEntryPoint"))
        if ep.split()[1] != "MeshEXT":
            raise Refused("not a mesh shader")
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


def transform(text):
    M = Module(text)
    uint = M.types.get("OpTypeInt 32 0")
    boolt = M.types.get("OpTypeBool")
    v4u = M.types.get("OpTypeVector %s 4" % uint)
    if not (uint and boolt and v4u and M.glsl):
        raise Refused("missing uint/bool/uvec4 type or GLSL.std.450")
    lane_vars = {v: k for v, k in M.builtin.items() if k in ("LocalInvocationIndex", "SubgroupLocalInvocationId")}
    if any(k in ("LocalInvocationId", "GlobalInvocationId", "SubgroupId", "NumSubgroups", "SubgroupSize")
           for k in M.builtin.values()):
        raise Refused("another invocation builtin is used")
    blocks, order = M.blocks, M.order
    inputs = [l.split()[0] for l in M.lines[:M.first_fn] if re.match(r"^%[\w.]+ = OpVariable %[\w.]+ Input$", l)]
    known = ("LocalInvocationIndex", "SubgroupLocalInvocationId", "WorkgroupId", "NumWorkgroups")
    loaded = {_ID.findall(l)[2] for b in order for l in blocks[b] if " = OpLoad " in l and len(_ID.findall(l)) > 2}
    for v in inputs:
        if v in loaded and M.builtin.get(v) not in known:
            raise Refused("input %s (%s) is read" % (v, M.builtin.get(v, "not a builtin")))
    for i, l in enumerate(M.lines[M.first_fn:M.a] + M.lines[M.z + 1:]):
        if " = OpLoad " in l and len(_ID.findall(l)) > 2 and _ID.findall(l)[2] in lane_vars:
            raise Refused("a helper function reads the invocation index")
    defs = {}
    for b in order:
        for l in blocks[b]:
            m = _RES.match(l)
            if m:
                defs[m.group(1)] = b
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
                                "OpGroupNonUniformBallotFindLSB", "OpGroupNonUniformBroadcastFirst"):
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
        # headers that ended up inside another varying region are handled by that region's copies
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
                                                                "OpSetMeshOutputsEXT", "OpEmitMeshTasksEXT",
                                                                "OpUnreachable"):
                    raise Refused("%s under lane-varying control in %s" % (op, x))
                if op in ("OpAtomicStore", "OpStore") and l.split()[1] not in V and \
                        base.get(l.split()[1], l.split()[1]) not in fvars:
                    raise Refused("memory store under lane-varying control in %s" % x)
        preds = [y for y in order if mrg in _succ(blocks[y][-1])]
        if any(y != h and y not in rs for y in preds):
            raise Refused("merge %s of %s has a predecessor outside the construct" % (mrg, h))
    # workgroup memory: only the mesh-count word, stored anywhere, read after the last barrier
    barriers = [(b, i) for b in order for i, l in enumerate(blocks[b]) if l.startswith("OpControlBarrier")]
    if not barriers:
        raise Refused("no workgroup barrier before the mesh outputs")
    lb, li = barriers[-1]
    if lb in region or not any(l.startswith("OpSetMeshOutputsEXT") for l in blocks[lb][li:]):
        raise Refused("the last barrier is not the one before the mesh outputs")
    seen, work = set(), [order[0]]
    while work:
        x = work.pop()
        if x in seen or x == lb:
            continue
        seen.add(x)
        if blocks[x][-1].split()[0] in ("OpReturn", "OpReturnValue", "OpKill", "OpTerminateInvocation", "OpUnreachable"):
            raise Refused("a path reaches the end without the barrier before the mesh outputs")
        work += _succ(blocks[x][-1])
    seen, work = set(), list(_succ(blocks[lb][-1]))
    while work:
        x = work.pop()
        if x == lb:
            raise Refused("the barrier before the mesh outputs is inside a loop")
        if x in seen:
            continue
        seen.add(x)
        work += _succ(blocks[x][-1])
    if len(M.workgroup_vars) > 1:
        raise Refused("workgroup variables %s" % M.workgroup_vars)
    wg = set(M.workgroup_vars)
    after = False
    for b in order:
        for i, l in enumerate(blocks[b]):
            if b == lb and i == li:
                after = True
            toks = _ID.findall(l)
            if not wg.intersection(toks):
                continue
            op = (_RES.match(l).group(2) if _RES.match(l) else l.split()[0])
            if op == "OpAtomicStore" and b not in region:
                continue
            if op in ("OpLoad", "OpAtomicLoad") and after:
                continue
            raise Refused("workgroup access %s" % l[:80])
    threads = None
    for l in M.lines[:M.first_fn]:
        m = re.match(r"^OpExecutionMode %s LocalSize (\d+) (\d+) (\d+)$" % re.escape(M.main), l)
        if m:
            threads = int(m.group(1)) * int(m.group(2)) * int(m.group(3))
    if not threads or threads % 64:
        raise Refused("workgroup of %s invocations (whole waves only)" % threads)
    return _emit(M, V, region, outer, vmerge, fvars, base, lane_vars, (lb, li), threads,
                 {"uint": uint, "bool": boolt, "v4u": v4u})


def _emit(M, V, region, outer, vmerge, fvars, base, lane_vars, last_barrier, threads, T):
    blocks, order = M.blocks, M.order
    uint, boolt, v4u, glsl = T["uint"], T["bool"], T["v4u"], M.glsl
    P1 = set(V) | region
    for b in region:
        for l in blocks[b]:
            m = _RES.match(l)
            if m:
                P1.add(m.group(1))
    consts = {}

    def cu(n):
        if n not in consts:
            consts[n] = "%%lit_c%d" % n
        return consts[n]

    fresh = [0]

    def tmp():
        fresh[0] += 1
        return "%%lit_t%d" % fresh[0]

    def m1(tok, hmap=None):
        if hmap and tok in hmap:
            return hmap[tok]
        return tok + SUFFIX if tok in P1 else tok

    def map1(line, hmap=None):
        return _ID.sub(lambda m: m1(m.group(0), hmap), line)

    def ver(tok, k):
        return m1(tok) if k else tok

    out = []
    li0, li1, ln0, ln1 = "%lit_li0", "%lit_li1", "%lit_ln0", "%lit_ln1"
    lane_src = {}
    for v, kind in lane_vars.items():
        lane_src[v] = (li0, li1) if kind == "LocalInvocationIndex" else (ln0, ln1)

    def lane_load(l, k, hmap=None):
        m = _RES.match(l)
        if m and m.group(2) == "OpLoad":
            toks = _ID.findall(m.group(3))
            if toks[1] in lane_src:
                r = m.group(1) if not k else m1(m.group(1), hmap)
                return "%s = OpCopyObject %s %s" % (r, toks[0], lane_src[toks[1]][k])
        return None

    def group(l):
        """Lower one uniform-level subgroup operation; returns lines."""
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
        """Lines for one instruction at lane-uniform control."""
        if l.startswith("OpControlBarrier"):
            return [l] if (b, i) == last_barrier else []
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
        """Block rb of the construct headed by h, for slot k."""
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

    merge_of = {mrg: h for h, (c, mrg, t, f, rg) in outer.items()}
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
        if b == order[0]:
            nvar = 0
            while nvar < len(lines) and re.match(r"^%[\w.]+ = OpVariable ", lines[nvar]):
                nvar += 1
            for l in lines[:nvar]:
                out += uniform_line(l, b, -1)
            out += lane_setup(threads, uint, boolt, cu, lane_vars)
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
    nulls = {}
    if KEEP_THREADS:
        out = _keep_threads(out, threads, cu, boolt, M, nulls)
    L = M.lines
    head = L[:M.first_fn]
    if not KEEP_THREADS:
        head = [re.sub(r"^(OpExecutionMode %s LocalSize) \d+ \d+ \d+$" % re.escape(M.main),
                       lambda m: "%s %d 1 1" % (m.group(1), threads // 2), l) for l in head]
    head += ["%s = OpConstant %s %d" % (cid, uint, n) for n, cid in sorted(consts.items())]
    head += ["%s = OpConstantNull %s" % (nid, ty) for ty, nid in sorted(nulls.items())]
    fn_head = L[M.a:M.a + 1] + M.params
    return "\n".join(head + L[M.first_fn:M.a] + fn_head + out + ["OpFunctionEnd"] + L[M.z + 1:]) + "\n"


def _keep_threads(out, threads, cu, boolt, M, nulls):
    """Invocations at or past threads / 2 skip everything before the barrier that precedes the mesh outputs: the
    entry block becomes a selection on `invocation < threads / 2` whose merge holds that barrier. Values the code after
    the barrier reads from before it get a phi (the value, or a null constant for the idle invocations; an idle
    invocation's console index is >= threads, so it writes no output)."""
    labels = [i for i, l in enumerate(out) if re.match(r"^%[\w.]+ = OpLabel$", l)]
    bar = [i for i, l in enumerate(out) if l.startswith("OpControlBarrier")]
    if len(bar) != 1:
        raise Refused("keep threads: %d barriers" % len(bar))
    bi = bar[0]
    bstart = max(i for i in labels if i < bi)
    entry_end = labels[1] if len(labels) > 1 else len(out)
    if bstart == 0:
        raise Refused("keep threads: the barrier is in the entry block")
    setup_end = next(i for i in range(entry_end) if out[i].startswith("%lit_ln1 = "))
    blocks, cur = {}, None
    order = []
    for i, l in enumerate(out):
        m = re.match(r"^(%[\w.]+) = OpLabel$", l)
        if m:
            cur = m.group(1)
            order.append(cur)
            blocks[cur] = []
        blocks[cur].append(i)
    entry = order[0]
    bl = out[bstart].split()[0]
    succ = {}
    for b in order:
        succ[b] = _succ(out[blocks[b][-1]])
    seen, work = set(), [entry]
    while work:
        x = work.pop()
        if x in seen or x == bl:
            continue
        seen.add(x)
        work += succ[x]
    if any(order.index(x) > order.index(bl) for x in seen):
        raise Refused("keep threads: code before the barrier is placed after it")
    after = set(order[order.index(bl):])
    for x in after:
        if any(s in seen for s in succ[x]):
            raise Refused("keep threads: the code after the barrier branches back before it")
    defs = {}
    for b in seen:
        for i in blocks[b]:
            if i <= setup_end:
                continue
            m = _RES.match(out[i])
            if m and m.group(2) not in ("OpLabel", "OpVariable"):
                defs[m.group(1)] = re.findall(r"%[\w.]+", m.group(3))[0] if m.group(3).strip() else None
    pre = [i for i in blocks[bl] if i < bi]
    for i in pre:
        m = _RES.match(out[i])
        if m and m.group(2) != "OpLabel":
            defs[m.group(1)] = re.findall(r"%[\w.]+", m.group(3))[0]
    used = set()
    for b in after:
        for i in blocks[b]:
            if b == bl and i < bi:
                continue
            used.update(_ID.findall(out[i]))
    cross = sorted(x for x in used if x in defs)
    types = {}
    for l in M.lines[:M.first_fn]:
        m = re.match(r"^(%[\w.]+) = (OpType\w+)", l)
        if m:
            types[m.group(1)] = m.group(2)
    phis, ren = [], {}
    for x in cross:
        ty = defs[x]
        if types.get(ty) not in ("OpTypeInt", "OpTypeFloat", "OpTypeBool", "OpTypeVector"):
            raise Refused("keep threads: a %s value crosses the barrier" % types.get(ty))
        nulls.setdefault(ty, "%%lit_null%d" % len(nulls))
        ren[x] = x + "_kj"
        phis.append("%s = OpPhi %s %s %%lit_pre %s %s" % (ren[x], ty, x, nulls[ty], entry))
    o = out[:setup_end + 1]
    o += ["%%lit_on = OpULessThan %s %%lit_t %s" % (boolt, cu(threads // 2)),
          "OpSelectionMerge %lit_join None", "OpBranchConditional %lit_on %lit_body %lit_join", "%lit_body = OpLabel"]
    o += out[setup_end + 1:bi]
    o += ["OpBranch %lit_pre", "%lit_pre = OpLabel", "OpBranch %lit_join", "%lit_join = OpLabel"] + phis
    tail = out[bi:]
    o += [_ID.sub(lambda m: ren.get(m.group(0), m.group(0)), l) for l in tail]
    return o


def lane_setup(threads, uint, boolt, cu, lane_vars):
    """Console index and lane of each slot from the invocation index (a wave of 64 lanes per 32 invocations)."""
    li = next((v for v, k in lane_vars.items() if k == "LocalInvocationIndex"), None)
    if li is None:
        raise Refused("no LocalInvocationIndex input to derive the lanes from")
    return ["%%lit_t = OpLoad %s %s" % (uint, li),
            "%%lit_w = OpShiftRightLogical %s %%lit_t %s" % (uint, cu(5)),
            "%%lit_ln0 = OpBitwiseAnd %s %%lit_t %s" % (uint, cu(31)),
            "%%lit_wb = OpShiftLeftLogical %s %%lit_w %s" % (uint, cu(6)),
            "%%lit_li0 = OpIAdd %s %%lit_wb %%lit_ln0" % uint,
            "%%lit_li1 = OpIAdd %s %%lit_li0 %s" % (uint, cu(32)),
            "%%lit_ln1 = OpIAdd %s %%lit_ln0 %s" % (uint, cu(32))]


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        raise SystemExit("lanes_in_thread.py IN.spv OUT.spv")
    import shutil
    shutil.copyfile(sys.argv[1], sys.argv[2])
    rewrite_file(sys.argv[2])
    print("ok")
