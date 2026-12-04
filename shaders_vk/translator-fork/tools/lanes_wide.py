import os
import re

import lanes_in_thread as LIT
from lanes_in_thread import Refused, _succ, _RES, _ID, SUFFIX

MARK = "; lanes-wide"
GROUP_U = ("OpGroupNonUniformAny", "OpGroupNonUniformAll", "OpGroupNonUniformBallot",
           "OpGroupNonUniformBallotFindLSB", "OpGroupNonUniformBroadcastFirst", "OpGroupNonUniformBitwiseOr")
GROUP_I = ("OpGroupNonUniformShuffle", "OpGroupNonUniformBallotBitExtract")
QUAD = "OpGroupNonUniformQuadSwap"
ENDS = ("OpReturn", "OpUnreachable")
LANE_KINDS = ("LocalInvocationIndex", "SubgroupLocalInvocationId", "LocalInvocationId")
OPAQUE = ("OpTypePointer", "OpTypeImage", "OpTypeSampler", "OpTypeSampledImage")
SCALAR = ("OpTypeInt", "OpTypeFloat", "OpTypeBool")
NULLABLE = SCALAR + ("OpTypeVector", "OpTypeMatrix", "OpTypeStruct", "OpTypeArray")
PURE_IMAGE = ("OpImage", "OpImageTexelPointer", "OpImageQuerySize", "OpImageQuerySizeLod", "OpImageQueryLevels",
              "OpImageQuerySamples", "OpImageQueryFormat", "OpImageQueryOrder")
UNI = ("U", "U6")
M32 = 0xFFFFFFFF
Q = "?"
ZERO = (0,) * 32
TOP = ((Q,) * 32, 0)


def kbits(v):
    return tuple(v >> i & 1 for i in range(32))


def known(f):
    return all(b in (0, 1) for b in f[0])


def number(f):
    return (sum(b << i for i, b in enumerate(f[0])) + f[1]) & M32


def most(bits):
    return sum(1 << i for i, b in enumerate(bits) if b != 0)


def norm(bits, c):
    if c and all(b in (0, 1) for b in bits):
        return kbits(number((bits, c))), 0
    return bits, c


def bjoin(f, g):
    if f is None:
        return g
    if f[1] != g[1]:
        return TOP
    return tuple(a if a == b else Q for a, b in zip(f[0], g[0])), f[1]


def badd(f, g):
    if known(f):
        f, g = g, f
    if known(g):
        return norm(f[0], (f[1] + number(g)) & M32)
    if all(a == 0 or b == 0 for a, b in zip(f[0], g[0])):
        return tuple(b if a == 0 else a for a, b in zip(f[0], g[0])), (f[1] + g[1]) & M32
    return TOP


def bshl(f, k):
    if not 0 <= k < 32:
        return TOP
    return norm(ZERO[:k] + f[0][:32 - k], (f[1] << k) & M32)


def bshr(f, k):
    if not 0 <= k < 32:
        return TOP
    if f[1] == 0:
        return f[0][k:] + ZERO[:k], 0
    if f[1] % (1 << k) == 0 and most(f[0]) + f[1] <= M32:
        return f[0][k:] + ZERO[:k], f[1] >> k
    return TOP


def band2(f, g):
    if f[1] == 0 and g[1] == 0:
        return tuple(0 if 0 in (a, b) else b if a == 1 else a if b == 1 or a == b else Q for a, b in zip(f[0], g[0])), 0
    for p, q in ((f, g), (g, f)):
        if known(q):
            m = number(q)
            if m & (m + 1) == 0 and most(p[0]) + p[1] <= m:
                return p
    return tuple(0 if (f[1] == 0 and a == 0) or (g[1] == 0 and b == 0) else Q for a, b in zip(f[0], g[0])), 0


def bor2(f, g, xor=False):
    if f[1] or g[1]:
        return TOP
    out = []
    for a, b in zip(f[0], g[0]):
        if a == 0 or b == 0:
            out.append(b if a == 0 else a)
        elif xor:
            out.append(0 if a == 1 and b == 1 else Q)
        else:
            out.append(1 if 1 in (a, b) else a if a == b else Q)
    return tuple(out), 0


def enabled():
    return os.environ.get("RDNA_LANES_WIDE") == "1"


def join(a, b):
    if a is None:
        return b
    if b is None or a == b:
        return a
    if a in UNI and b in UNI:
        return "U"
    return "V"


def san(x):
    return re.sub(r"\W", "_", x[1:])


class Region:
    def __init__(self, kind, head, blocks, merge):
        self.kind, self.head, self.blocks, self.merge = kind, head, blocks, merge
        self.synced = False


class Wide:
    def __init__(self, M):
        self.M = M
        self.blocks, self.order = M.blocks, M.order
        L = M.lines
        self.kind, self.cval = {}, {}
        for l in L[:M.first_fn]:
            m = _RES.match(l)
            if not m:
                continue
            r, op, rest = m.groups()
            if op.startswith("OpType"):
                self.kind[r] = op
            elif op == "OpConstant":
                p = rest.split()
                if self.kind.get(p[0]) == "OpTypeInt":
                    try:
                        self.cval[r] = int(p[1], 0)
                    except ValueError:
                        pass
            elif op == "OpConstantNull" and self.kind.get(rest.split()[0]) == "OpTypeInt":
                self.cval[r] = 0
        self.uint = M.types.get("OpTypeInt 32 0")
        self.boolt = M.types.get("OpTypeBool")
        if not self.uint:
            raise Refused("no 32-bit unsigned type")
        self.v3u = M.types.get("OpTypeVector %s 3" % self.uint)
        self.v4u = M.types.get("OpTypeVector %s 4" % self.uint)
        self.new_types, self.new_consts, self.caps = {}, {}, set()
        self.glsl = M.glsl
        if self.boolt is None:
            self.boolt = "%lw_bool"
            self.new_types[self.boolt] = "OpTypeBool"
        self.true = next((l.split()[0] for l in L[:M.first_fn] if re.match(r"^%[\w.]+ = OpConstantTrue ", l)), None)
        self.false = next((l.split()[0] for l in L[:M.first_fn] if re.match(r"^%[\w.]+ = OpConstantFalse ", l)), None)
        if self.true is None:
            self.true = "%lw_true"
            self.new_consts[self.true] = "OpConstantTrue %s" % self.boolt
        if self.false is None:
            self.false = "%lw_false"
            self.new_consts[self.false] = "OpConstantFalse %s" % self.boolt
        self.lane_vars = {v: k for v, k in M.builtin.items() if k in LANE_KINDS}
        self.pessimist = os.environ.get("RDNA_LANES_PESSIMIST") == "1"
        self.ty, self.defb, self.defl, self.phis, self.fvars, self.base = {}, {}, {}, {}, set(), {}
        self.fvar_lines = []
        for b in self.order:
            self.phis[b] = []
            for l in self.blocks[b]:
                m = _RES.match(l)
                if not m:
                    continue
                r, op, rest = m.groups()
                toks = _ID.findall(rest)
                self.ty[r] = toks[0] if toks else None
                self.defb[r] = b
                self.defl[r] = (op, rest)
                if op == "OpVariable":
                    if b != self.order[0] or " Function" not in rest:
                        raise Refused("variable %s outside the entry block" % r)
                    self.fvars.add(r)
                    self.fvar_lines.append(l)
                elif op == "OpPhi":
                    self.phis[b].append((r, toks[0], list(zip(toks[1::2], toks[2::2]))))
                elif op in ("OpAccessChain", "OpInBoundsAccessChain", "OpPtrAccessChain", "OpCopyObject"):
                    self.base[r] = self.base.get(toks[1], toks[1])
        self.remat = {r for r, t in self.ty.items() if self.kind.get(t) in OPAQUE and r not in self.fvars}
        for r in self.remat:
            if self.defl[r][0] in ("OpPhi", "OpFunctionCall"):
                raise Refused("pointer or opaque value %s from %s" % (r, self.defl[r][0]))
        self.size = None
        for l in L[:M.first_fn]:
            m = re.match(r"^OpExecutionMode %s LocalSize (\d+) (\d+) (\d+)$" % re.escape(M.main), l)
            if m:
                self.size = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        if not self.size or not self.size[0] * self.size[1] * self.size[2]:
            raise Refused("no constant workgroup size")
        self.threads = self.size[0] * self.size[1] * self.size[2]
        self.partial = self.threads % 64 != 0
        X, Y, Z = self.size
        self.rows = X % 64 == 0
        self.flat = ("F", 1, X if Y * Z > 1 else 0, X * Y if Z > 1 else 0)
        self.waves = -(-self.threads // 64)

    def check(self):
        M = self.M
        blocks, order = self.blocks, self.order
        if any(k in ("GlobalInvocationId", "SubgroupId", "NumSubgroups", "SubgroupSize") for k in M.builtin.values()):
            raise Refused("another invocation builtin is used")
        inputs = [l.split()[0] for l in M.lines[:M.first_fn] if re.match(r"^%[\w.]+ = OpVariable %[\w.]+ Input$", l)]
        known = LANE_KINDS + ("WorkgroupId", "NumWorkgroups")
        loaded = {_ID.findall(l)[2] for b in order for l in blocks[b] if " = OpLoad " in l and len(_ID.findall(l)) > 2}
        for v in inputs:
            if v in loaded and M.builtin.get(v) not in known:
                raise Refused("input %s (%s) is read" % (v, M.builtin.get(v, "not a builtin")))
        for l in M.lines[M.first_fn:M.a] + M.lines[M.z + 1:]:
            if " = OpLoad " in l and len(_ID.findall(l)) > 2 and _ID.findall(l)[2] in self.lane_vars:
                raise Refused("a helper function reads the invocation index")
            op = (_RES.match(l).group(2) if _RES.match(l) else l.split()[0])
            if op.startswith("OpGroupNonUniform") or op == "OpControlBarrier":
                raise Refused("a helper function has %s" % op)
        for b in order:
            for l in blocks[b]:
                op = (_RES.match(l).group(2) if _RES.match(l) else l.split()[0])
                if op.startswith("OpGroupNonUniform"):
                    if re.search(r" (InclusiveScan|ExclusiveScan|ClusteredReduce|PartitionedReduceNV)", l):
                        raise Refused("subgroup scan: " + l[:60])
                    if op not in GROUP_U + GROUP_I + (QUAD,):
                        raise Refused("subgroup operation " + op)
                    if op == "OpGroupNonUniformBitwiseOr" and "Reduce" not in l.split():
                        raise Refused("BitwiseOr group operation " + l[:60])
                if op in ("OpReturnValue", "OpKill", "OpTerminateInvocation", "OpEmitMeshTasksEXT",
                          "OpSetMeshOutputsEXT"):
                    raise Refused("%s in a compute kernel" % op)
                if op == "OpStore" and l.split()[1] in self.lane_vars:
                    raise Refused("store to an invocation builtin")
        if self.v3u is None and any(k == "LocalInvocationId" for k in self.lane_vars.values()):
            raise Refused("no uvec3 type")
        if not any(k in ("LocalInvocationIndex", "LocalInvocationId") for k in self.lane_vars.values()):
            raise Refused("no invocation index input to derive the lanes from")

    def cfg(self):
        blocks, order = self.blocks, self.order
        self.succ, self.pred = {}, {b: [] for b in order}
        self.lmerge, self.lcont, self.smerge = {}, {}, {}
        for b in order:
            self.succ[b] = _succ(blocks[b][-1])
            for s in self.succ[b]:
                if s not in blocks:
                    raise Refused("branch to %s outside the function" % s)
            for l in blocks[b][-2:]:
                p = l.split()
                if p[0] == "OpLoopMerge":
                    self.lmerge[b], self.lcont[b] = p[1], p[2]
                elif p[0] == "OpSelectionMerge":
                    self.smerge[b] = p[1]
            op = blocks[b][-1].split()[0]
            if op not in ("OpBranch", "OpBranchConditional", "OpSwitch") + ENDS:
                raise Refused("terminator %s" % op)
        for b in order:
            for s in dict.fromkeys(self.succ[b]):
                self.pred[s].append(b)
        self.body = {}
        for h in self.lmerge:
            seen, work = set(), [h]
            while work:
                x = work.pop()
                if x in seen or x == self.lmerge[h]:
                    continue
                seen.add(x)
                work += self.succ[x]
            for x in seen:
                if x != h and any(p not in seen for p in self.pred[x]):
                    raise Refused("irreducible control flow: %s is entered from outside loop %s" % (x, h))
            self.body[h] = seen
        self.inner = {}
        for b in order:
            best = None
            for h, s in self.body.items():
                if b in s and (best is None or len(s) < len(self.body[best])):
                    best = h
            self.inner[b] = best
        self.useb = {}

        def note(x, b, depth=0):
            if x not in self.defb or x in self.fvars:
                return
            if x in self.remat:
                if depth > 64:
                    raise Refused("pointer chain too deep at %s" % x)
                for y in _ID.findall(self.defl[x][1])[1:]:
                    note(y, b, depth + 1)
                return
            self.useb.setdefault(x, set()).add(b)

        for b in order:
            for l in blocks[b]:
                m = _RES.match(l)
                if m and m.group(2) == "OpPhi":
                    continue
                toks = _ID.findall(m.group(3))[1:] if m else _ID.findall(l)
                if not m and l.split()[0] in ("OpBranch", "OpSelectionMerge", "OpLoopMerge"):
                    continue
                if not m and l.split()[0] in ("OpBranchConditional", "OpSwitch"):
                    toks = toks[:1]
                for x in toks:
                    note(x, b)
            for r, ty, pairs in self.phis[b]:
                for v, p in pairs:
                    if p not in blocks:
                        raise Refused("phi %s names %s" % (r, p))
                    note(v, p)
        self.needvar = {r for r, bs in self.useb.items() if bs - {self.defb[r]}}

    def sel_region(self, h):
        mrg, L = self.smerge[h], self.inner[h]
        seen, order, work, esc = set(), [], list(self.succ[h]), set()
        while work:
            x = work.pop()
            if x == mrg or x in seen:
                continue
            if L is not None and x in (self.lmerge[L], self.lcont[L], L):
                esc.add(L)
                continue
            seen.add(x)
            order.append(x)
            if self.blocks[x][-1].split()[0] == "OpReturn":
                esc.add("func")
            work += self.succ[x]
        if h in seen or any(p not in seen and p != h for x in seen for p in self.pred[x]):
            esc.add("func")
        return [x for x in self.order if x in seen], esc

    def simple(self, h, blocks):
        if len(blocks) != 1:
            return False
        t, mrg = blocks[0], self.smerge[h]
        p = self.blocks[h][-1].split()
        if p[0] != "OpBranchConditional" or sorted(p[2:4]) != sorted([t, mrg]) or t == mrg:
            return False
        if self.blocks[t][-1] != "OpBranch " + mrg or self.phis[t] or self.pred[t] != [h]:
            return False
        mem = 0
        for l in self.blocks[t][:-1]:
            m = _RES.match(l)
            op = m.group(2) if m else l.split()[0]
            if op.startswith("OpGroupNonUniform") or op in ("OpControlBarrier", "OpMemoryBarrier", "OpFunctionCall",
                                                              "OpSelectionMerge", "OpLoopMerge"):
                return False
            if self.touches(op, l):
                mem += 1
        return mem <= 1

    def touches(self, op, l):
        if op in ("OpLoad", "OpAtomicLoad"):
            p = _ID.findall(l)[2]
            return self.base.get(p, p) not in self.fvars and p not in self.lane_vars
        if op in ("OpStore", "OpAtomicStore"):
            p = l.split()[1]
            return self.base.get(p, p) not in self.fvars
        return op.startswith("OpAtomic") or op in ("OpFunctionCall", "OpCopyMemory", "OpCopyMemorySized") or \
            (op.startswith("OpImage") and op not in PURE_IMAGE)

    def find_regions(self, V):
        func = False
        loops, sels = set(), {}
        for b in self.order:
            p = self.blocks[b][-1].split()
            if p[0] not in ("OpBranchConditional", "OpSwitch") or p[1] not in V:
                continue
            if p[0] == "OpBranchConditional" and p[2] == p[3]:
                continue
            if b in self.smerge:
                blocks, esc = self.sel_region(b)
                if "func" in esc:
                    func = True
                loops |= {x for x in esc if x != "func"}
                sels[b] = blocks
            elif b in self.lmerge:
                loops.add(b)
            elif self.inner[b] is not None:
                loops.add(self.inner[b])
            else:
                func = True
        for h in loops:
            if any(self.blocks[x][-1].split()[0] == "OpReturn" for x in self.body[h]):
                func = True
        if func:
            return True, {}
        cand = [("loop", h, self.body[h]) for h in loops] + [("sel", h, set(bs)) for h, bs in sels.items()]
        regions = {}
        for kind, h, bs in cand:
            if any(h in bs2 and (kind2, h2) != (kind, h) for kind2, h2, bs2 in cand):
                continue
            if kind == "loop":
                regions[h] = Region("loop", h, [x for x in self.order if x in bs], self.lmerge[h])
            else:
                regions[h] = Region("guard" if self.simple(h, sels[h]) else "sel", h, sels[h], self.smerge[h])
        return False, regions

    def classes(self):
        cls = {}
        changed = True
        while changed:
            changed = False
            for b in self.order:
                for l in self.blocks[b]:
                    m = _RES.match(l)
                    if not m:
                        continue
                    r, op, rest = m.groups()
                    new = join(cls.get(r), self.transfer(b, r, op, rest, cls))
                    if new != cls.get(r):
                        cls[r] = new
                        changed = True
        return cls

    def transfer(self, b, r, op, rest, cls):
        if r in self.forced:
            return "V"
        toks = _ID.findall(rest)
        args = toks[1:]
        cv = self.cval.get

        def oc(x):
            if x in self.cval:
                return "U6" if self.cval[x] % 64 == 0 else "U"
            if x not in self.defb or x in self.fvars:
                return "U"
            return cls.get(x)

        if op == "OpVariable":
            return "U"
        if op == "OpPhi":
            if self.func or b in self.masked or b in self.rmerge:
                return "V"
            c = None
            for x in args[0::2]:
                c = join(c, oc(x))
            return c
        if op in ("OpLoad", "OpAtomicLoad"):
            p = args[0]
            if p in self.lane_vars:
                if self.pessimist:
                    return "V"
                return "L" if self.lane_vars[p] == "LocalInvocationId" else "A"
            if self.base.get(p, p) in self.fvars:
                return "V"
            c = oc(p)
            return c if c is None else ("U" if c in UNI else "V")
        if op in GROUP_U:
            return "U"
        if op in GROUP_I or op == QUAD:
            c = oc(args[1] if op == QUAD else args[-1])
            return c if c is None else ("U" if c in UNI else "V")
        if op.startswith("OpAtomic") or op == "OpFunctionCall":
            return "V"
        cs = [oc(x) for x in args]
        if any(c is None for c in cs):
            return None
        if op == "OpCompositeExtract" and cs and cs[0] == "L":
            i = int(rest.split()[-1])
            if self.rows:
                return "U" if i else "A"
            if self.size[i] == 1:
                return "U6"
            return self.lin(tuple(int(j == i) for j in range(3)))
        if "L" in cs:
            return "V"
        F = [c for c in cs if isinstance(c, tuple)]
        if F:
            if len(cs) != 2:
                return F[0] if op == "OpCopyObject" else "V"
            k = cv(args[0]) if isinstance(cs[1], tuple) else cv(args[1])
            if op == "OpIAdd" and len(F) == 2:
                return self.lin(tuple(a + b for a, b in zip(F[0][1:], F[1][1:])))
            if op == "OpIAdd" and "U6" in cs:
                return F[0]
            if op == "OpIMul" and len(F) == 1 and k is not None and 0 < k < 1 << 16:
                return self.lin(tuple(a * k for a in F[0][1:]))
            if op == "OpShiftLeftLogical" and isinstance(cs[0], tuple) and k is not None and k < 16:
                return self.lin(tuple(a << k for a in F[0][1:]))
            return "V"
        allu = all(c in UNI for c in cs)
        if op == "OpIAdd":
            if cs == ["U6", "U6"]:
                return "U6"
            if sorted(cs) == ["A", "U6"]:
                return "A"
        elif op == "OpISub":
            if cs == ["U6", "U6"]:
                return "U6"
            if cs == ["A", "U6"]:
                return "A"
        elif op == "OpIMul":
            if allu and "U6" in cs:
                return "U6"
        elif op == "OpShiftLeftLogical":
            if allu and (cs[0] == "U6" or (cv(args[1]) is not None and 6 <= cv(args[1]) < 32)):
                return "U6"
        elif op == "OpShiftRightLogical":
            if cs[0] == "A" and cv(args[1]) is not None and 6 <= cv(args[1]) < 32:
                return "U"
        elif op == "OpBitwiseAnd":
            if allu and "U6" in cs:
                return "U6"
            if sorted(cs) == ["A", "U6"]:
                return "U6"
            for i in (0, 1):
                if cs[i] == "A" and cv(args[1 - i]) is not None:
                    if cv(args[1 - i]) & 63 == 0:
                        return "U6"
                    if cv(args[1 - i]) & 63 == 63:
                        return "A"
        elif op in ("OpBitwiseOr", "OpBitwiseXor"):
            if cs == ["U6", "U6"]:
                return "U6"
            if sorted(cs) == ["A", "U6"]:
                return "A"
        elif op == "OpBitFieldUExtract":
            if cs[0] == "A" and cv(args[1]) is not None and 6 <= cv(args[1]) < 32 and cs[2] in UNI:
                return "U"
        elif op == "OpUDiv":
            if cs[0] == "A" and cv(args[1]) and cv(args[1]) % 64 == 0:
                return "U"
        elif op == "OpUMod":
            if cs[0] == "A" and cv(args[1]) and cv(args[1]) % 64 == 0:
                return "A"
        elif op in ("OpCopyObject", "OpUConvert"):
            if cs[0] in ("A", "U6"):
                return cs[0]
        elif op == "OpSelect":
            if cs[0] in UNI and cs[1] == cs[2] and cs[1] in ("A", "U6"):
                return cs[1]
        return "U" if allu else "V"

    def lin(self, co):
        if max(co) >= 1 << 24:
            return "V"
        f = ("F",) + co
        return "A" if f == self.flat else f

    def analyse(self):
        self.func, self.regions = False, {}
        self.forced, self.masked, self.rmerge = set(), set(), set()
        while True:
            cls = self.classes()
            V = {r for r, c in cls.items() if c not in UNI} | self.fvars
            func, regions = self.find_regions(V)
            func = func or self.func
            masked, rmerge, guard = set(), set(), set()
            if func:
                masked = set(self.order)
                regions = {}
            for r in regions.values():
                rmerge.add(r.merge)
                if r.kind == "guard":
                    guard |= set(r.blocks)
                else:
                    masked |= set(r.blocks)
            mloops = {h for h in self.lmerge if h in masked}
            forced = set(self.forced)
            for r, b in self.defb.items():
                if b in guard and r not in self.fvars:
                    forced.add(r)
            sticky = set()
            for h in mloops:
                for r, b in self.defb.items():
                    if b not in self.body[h] or r in self.fvars:
                        continue
                    if any(u not in self.body[h] for u in self.useb.get(r, ())):
                        sticky.add(r)
            forced |= sticky
            same = (func == self.func and forced == self.forced and masked == self.masked and rmerge == self.rmerge
                    and {h: r.kind for h, r in regions.items()} == {h: r.kind for h, r in self.regions.items()})
            self.func, self.regions, self.forced = func, regions, forced
            self.masked, self.rmerge, self.sticky = masked, rmerge, sticky
            if same:
                break
        self.cls = cls
        self.V = V
        self.fsync = self.func and self.has_group(self.order)
        for r in self.regions.values():
            r.synced = r.kind != "guard" and self.has_group(r.blocks)
        self.workgroup()

    def has_group(self, bs):
        return any("OpGroupNonUniform" in l for b in bs for l in self.blocks[b])

    def workgroup(self):
        wg = set(self.M.workgroup_vars)
        if not wg:
            return
        loose = set()
        if self.func and not self.fsync:
            loose = {b for h in self.lmerge for b in self.body[h]}
        for r in self.regions.values():
            if r.kind != "guard" and not r.synced:
                loose |= {b for h in self.lmerge if h in r.blocks or h == r.head for b in self.body[h] if b in r.blocks}
        uses = []
        for b in self.order:
            for l in self.blocks[b]:
                m = _RES.match(l)
                ids = _ID.findall(m.group(3))[1:] if m else _ID.findall(l)
                if m and m.group(2) in ("OpAccessChain", "OpInBoundsAccessChain", "OpCopyObject"):
                    if ids[0] in wg and (m.group(2) == "OpCopyObject" or len(ids) != 2):
                        raise Refused("workgroup access %s" % l[:80])
                    continue
                hit = [x for x in ids if self.base.get(x, x) in wg]
                if not hit:
                    continue
                if b in loose:
                    raise Refused("workgroup memory in a lane-varying loop at %s" % b)
                op = m.group(2) if m else l.split()[0]
                if op not in ("OpLoad", "OpStore") and not op.startswith("OpAtomic"):
                    raise Refused("workgroup access %s" % l[:80])
                uses += [(b, x) for x in hit]
        if self.waves == 1:
            return
        self.doms()
        self.rings = {}
        cells = []
        for b, ptr in uses:
            op, rest = self.defl.get(ptr, ("", ""))
            at = _ID.findall(rest)
            if op not in ("OpAccessChain", "OpInBoundsAccessChain") or len(at) != 3 or at[1] not in wg:
                raise Refused("workgroup access chain %s" % ptr)
            self.bmemo = {}
            self.busy = set()
            f = self.bits(at[2], frozenset(self.facts(b)), 0)
            if not self.own(f):
                raise Refused("workgroup memory: the index of %s is not proven to stay in the lane's wave" % ptr)
            cells.append((at[1], f[1]))
        for var, c in cells:
            for var2, c2 in cells:
                if var == var2 and 0 < abs(c - c2) < 64 * self.waves:
                    raise Refused("workgroup memory: cells at %d and %d of %s can meet across waves" % (c, c2, var))

    def own(self, f):
        nb = (self.waves - 1).bit_length()
        bits, c = f
        return all(bits[6 + i] == ("w", i) for i in range(nb)) and not any(bits[6 + nb:]) and \
            c + 64 * self.waves <= M32

    def doms(self):
        order = self.order
        self.bidx = {b: i for i, b in enumerate(order)}
        full = (1 << len(order)) - 1
        dom = {b: full for b in order}
        dom[order[0]] = 1
        changed = True
        while changed:
            changed = False
            for b in order[1:]:
                new = full if self.pred[b] else 0
                for p in self.pred[b]:
                    new &= dom[p]
                new |= 1 << self.bidx[b]
                if new != dom[b]:
                    dom[b] = new
                    changed = True
        self.dom = dom

    def before(self, c, b):
        if c not in self.defb:
            return True
        at = self.defb[c]
        return at != b and bool(self.dom[b] >> self.bidx[at] & 1)

    def facts(self, b):
        out = {self.true}
        for t in self.order:
            if len(self.pred[t]) != 1 or not self.dom[b] >> self.bidx[t] & 1:
                continue
            p = self.blocks[self.pred[t][0]][-1].split()
            if p[0] == "OpBranchConditional" and p[2] == t and p[3] != t:
                out.add(p[1])
        work = list(out)
        while work:
            d = self.defl.get(work.pop())
            if d and d[0] == "OpLogicalAnd":
                for y in _ID.findall(d[1])[1:]:
                    if y not in out:
                        out.add(y)
                        work.append(y)
        return out

    def index_bits(self, lo):
        nb = (self.waves - 1).bit_length()
        return tuple(Q if j < 6 else ("w", j - 6) if j < 6 + nb else 0 for j in range(lo, lo + 32))

    def id_bits(self, i):
        X, Y, Z = self.size
        if self.size[i] == 1:
            return ZERO
        lo, ok = 0, True
        for n in self.size[:i]:
            ok = ok and n & (n - 1) == 0
            lo += n.bit_length() - 1
        if not ok:
            n = (self.size[i] - 1).bit_length()
            return (Q,) * n + ZERO[n:]
        if all(n == 1 for n in self.size[i + 1:]):
            return self.index_bits(lo)
        if self.size[i] & (self.size[i] - 1):
            n = (self.size[i] - 1).bit_length()
            return (Q,) * n + ZERO[n:]
        n = self.size[i].bit_length() - 1
        return self.index_bits(lo)[:n] + ZERO[n:]

    def bits(self, x, facts, depth):
        if x in self.cval:
            return kbits(self.cval[x] & M32), 0
        if x not in self.defl or self.ty.get(x) != self.uint or depth > 150 or x in self.busy:
            return TOP
        key = (x, facts)
        if key not in self.bmemo:
            self.busy.add(x)
            self.bmemo[key] = self.bits_of(x, facts, depth)
            self.busy.discard(x)
        return self.bmemo[key]

    def bits_of(self, x, facts, depth):
        op, rest = self.defl[x]
        a = _ID.findall(rest)[1:]
        g = lambda i: self.bits(a[i], facts, depth + 1)
        cv = self.cval.get
        if op == "OpLoad":
            return (self.index_bits(0), 0) if self.lane_vars.get(a[0]) == "LocalInvocationIndex" else TOP
        if op == "OpCompositeExtract":
            src = self.defl.get(a[0], ("", ""))
            if src[0] == "OpLoad" and self.lane_vars.get(_ID.findall(src[1])[1]) == "LocalInvocationId":
                return self.id_bits(int(rest.split()[-1])), 0
            return TOP
        if op == "OpCopyObject":
            return g(0)
        if op == "OpIAdd":
            return badd(g(0), g(1))
        if op == "OpISub":
            h = g(1)
            return badd(g(0), (kbits(-number(h) & M32), 0)) if known(h) else TOP
        if op == "OpIMul":
            f, h = g(0), g(1)
            if known(f):
                f, h = h, f
            if not known(h):
                return TOP
            k = number(h)
            if known(f):
                return kbits(number(f) * k & M32), 0
            return bshl(f, k.bit_length() - 1) if k and k & (k - 1) == 0 else (ZERO, 0) if k == 0 else TOP
        if op == "OpShiftLeftLogical":
            return bshl(g(0), cv(a[1])) if cv(a[1]) is not None else TOP
        if op == "OpShiftRightLogical":
            return bshr(g(0), cv(a[1])) if cv(a[1]) is not None else TOP
        if op == "OpUDiv":
            k = cv(a[1])
            return bshr(g(0), k.bit_length() - 1) if k and k & (k - 1) == 0 else TOP
        if op == "OpUMod":
            k = cv(a[1])
            return band2(g(0), (kbits(k - 1), 0)) if k and k & (k - 1) == 0 else TOP
        if op == "OpBitwiseAnd":
            return band2(g(0), g(1))
        if op == "OpBitwiseOr":
            return bor2(g(0), g(1))
        if op == "OpBitwiseXor":
            return bor2(g(0), g(1), True)
        if op == "OpBitFieldUExtract":
            off, n = cv(a[1]), cv(a[2])
            if off is None or n is None or not 0 < n < 32:
                return TOP
            return band2(bshr(g(0), off), (kbits((1 << n) - 1), 0))
        if op == "OpSelect":
            if a[0] in facts:
                return g(1)
            return bjoin(g(1), g(2))
        if op == "OpPhi":
            one = self.ring(x)
            if one is not None:
                return self.bits(one, facts, depth + 1)
            b = self.defb[x]
            below = frozenset(c for c in facts if self.before(c, b))
            f = None
            for v, p in zip(a[0::2], a[1::2]):
                if v == x or self.dead(p, b, facts):
                    continue
                f = bjoin(f, self.bits(v, below, depth + 1))
            return f if f is not None else TOP
        return TOP

    def ring(self, x):
        if x not in self.rings:
            phi = lambda y: self.defl.get(y, ("",))[0] == "OpPhi"
            ins = lambda y: _ID.findall(self.defl[y][1])[1::2]
            seen, work = {x}, [x]
            while work:
                for v in ins(work.pop()):
                    if phi(v) and v not in seen:
                        seen.add(v)
                        work.append(v)
            back, work = {x}, [x]
            while work:
                y = work.pop()
                for z in seen:
                    if z not in back and y in ins(z):
                        back.add(z)
                        work.append(z)
            ext = {v for y in back for v in ins(y) if v not in back}
            one = ext.pop() if len(back) > 1 and len(ext) == 1 else None
            for y in back:
                self.rings[y] = one
        return self.rings[x]

    def dead(self, p, b, facts):
        t = self.blocks[p][-1].split()
        if t[0] == "OpBranchConditional" and t[1] in facts and t[3] == b and t[2] != b:
            return self.before(t[1], b)
        if t[0] == "OpBranch" and len(self.pred[p]) == 1:
            q = self.blocks[self.pred[p][0]][-1].split()
            return q[0] == "OpBranchConditional" and q[1] in facts and q[3] == p and q[2] != p and self.before(q[1], b)
        return False

    def t(self):
        self.n += 1
        return "%%lw_t%d" % self.n

    def lab(self, what):
        self.n += 1
        return "%%lw_%s%d" % (what, self.n)

    def e(self, line):
        self.o.append(line)

    def label(self, x):
        self.o.append(x + " = OpLabel")
        self.cur = x

    def x(self, fmt, *a):
        r = self.t()
        self.o.append("%s = %s" % (r, fmt % a))
        return r

    def cu(self, n):
        k = "%%lw_c%d" % n
        self.new_consts[k] = "OpConstant %s %d" % (self.uint, n)
        return k

    def null(self, ty):
        if self.kind.get(ty) not in NULLABLE:
            raise Refused("no null value for type %s (%s)" % (ty, self.kind.get(ty)))
        k = "%lw_n_" + san(ty)
        self.new_consts[k] = "OpConstantNull %s" % ty
        return k

    def pfun(self, ty):
        k = self.M.types.get("OpTypePointer Function %s" % ty)
        if k is None:
            k = "%lw_pf_" + san(ty)
            self.new_types[k] = "OpTypePointer Function %s" % ty
        return k

    def var(self, name, ty, init=None):
        if name not in self.vars:
            self.vars[name] = "%s = OpVariable %s Function%s" % (name, self.pfun(ty), " " + init if init else "")
        return name

    def vv(self, r, k):
        return self.var("%lw_v_" + r[1:] + (SUFFIX if k and r in self.V else ""), self.ty[r])

    def pv(self, r, k):
        return self.var("%lw_p_" + r[1:] + (SUFFIX if k and r in self.V else ""), self.ty[r])

    def mv(self, b, k):
        return self.var("%lw_m_" + b[1:] + (SUFFIX if k else ""), self.boolt, self.false)

    def name(self, r, k):
        return r + SUFFIX if k and r in self.V else r

    def slots(self, r):
        return (0, 1) if r in self.V else (0,)

    def find(self, key):
        for s in reversed(self.scopes):
            if key in s:
                return s[key]
        return None

    def val(self, x, k):
        if x not in self.defb:
            return x
        if x in self.fvars:
            return x + SUFFIX if k else x
        if x not in self.V:
            k = 0
        hit = self.find((x, k))
        if hit is not None:
            return hit
        if x in self.remat:
            op, rest = self.defl[x]
            if op == "OpLoad" and _ID.findall(rest)[1] in self.lane_src:
                raise Refused("opaque load of an invocation builtin")
            line = "%s%s" % (op, self.sub(rest, k))
            r = self.t()
            self.e("%s = %s" % (r, line))
            if self.kind.get(self.ty[x]) != "OpTypeSampledImage":
                self.scopes[-1][(x, k)] = r
            return r
        r = self.t()
        self.e("%s = OpLoad %s %s" % (r, self.ty[x], self.vv(x, k)))
        self.scopes[-1][(x, k)] = r
        return r

    def sub(self, rest, k):
        ids = _ID.findall(rest)
        got = {x: self.val(x, k) for x in dict.fromkeys(ids)}
        return _ID.sub(lambda m: got[m.group(0)], rest)

    def band(self, a, b):
        if a == self.true:
            return b
        if b == self.true:
            return a
        return self.x("OpLogicalAnd %s %s %s", self.boolt, a, b)

    def bor(self, a, b):
        if a == self.false:
            return b
        if b == self.false:
            return a
        return self.x("OpLogicalOr %s %s %s", self.boolt, a, b)

    def bnot(self, a):
        return self.x("OpLogicalNot %s %s", self.boolt, a)

    def vote(self, a):
        self.caps.add("GroupNonUniformVote")
        return self.x("OpGroupNonUniformAny %s %s %s", self.boolt, self.cu(3), a)

    def gate(self, mk):
        pre, do, end = self.cur, self.lab("d"), self.lab("j")
        self.e("OpSelectionMerge %s None" % end)
        self.e("OpBranchConditional %s %s %s" % (mk, do, end))
        self.label(do)
        self.scopes.append({})
        return pre, do, end

    def ungate(self, end):
        self.scopes.pop()
        self.e("OpBranch " + end)
        self.label(end)

    def mstore(self, var, ty, mk, x):
        if mk == self.true:
            self.e("OpStore %s %s" % (var, x))
        elif self.kind.get(ty) in SCALAR:
            old = self.x("OpLoad %s %s", ty, var)
            self.e("OpStore %s %s" % (var, self.x("OpSelect %s %s %s %s", ty, mk, x, old)))
        else:
            pre, do, end = self.gate(mk)
            self.e("OpStore %s %s" % (var, x))
            self.ungate(end)

    def define(self, r, ks, masks):
        for k in ks:
            self.scopes[-1][(r, k if r in self.V else 0)] = self.name(r, k)
        if r not in self.needvar or r in self.remat:
            return
        for k in ks:
            if masks is not None and r in self.sticky:
                self.mstore(self.vv(r, k), self.ty[r], masks[k], self.name(r, k))
            else:
                self.e("OpStore %s %s" % (self.vv(r, k), self.name(r, k)))

    def edge_phis(self, p, s, e, slots=(0, 1)):
        moves = []
        for r, ty, pairs in self.phis[s]:
            v = next((v for v, q in pairs if q == p), None)
            if v is None:
                raise Refused("phi %s has no value from %s" % (r, p))
            for k in slots:
                if k and r not in self.V:
                    continue
                moves.append((r, ty, k, self.val(v, k)))
        for r, ty, k, x in moves:
            if e is None:
                self.e("OpStore %s %s" % (self.pv(r, k), x))
            elif r in self.V:
                self.mstore(self.pv(r, k), ty, e[k], x)
            else:
                self.mstore(self.pv(r, k), ty, self.bor(e[0], e[1]), x)

    def edge(self, p, s, e, rm):
        self.edge_phis(p, s, e)
        if s == rm:
            return
        if s not in self.inreg:
            raise Refused("edge %s -> %s leaves its masked region" % (p, s))
        for k in (0, 1):
            if len(self.pred[s]) == 1 and self.inner[p] == self.inner[s]:
                self.e("OpStore %s %s" % (self.mv(s, k), e[k]))
            else:
                old = self.x("OpLoad %s %s", self.boolt, self.mv(s, k))
                self.e("OpStore %s %s" % (self.mv(s, k), self.bor(old, e[k])))

    def leave(self, b, masks, rm):
        p = self.blocks[b][-1].split()
        if p[0] == "OpBranch":
            self.edge(b, p[1], masks, rm)
        elif p[0] == "OpBranchConditional":
            if p[2] == p[3]:
                self.edge(b, p[2], masks, rm)
                return
            c = [self.val(p[1], k) for k in (0, 1)]
            et = [self.band(masks[k], c[k]) for k in (0, 1)]
            ef = [self.band(masks[k], self.bnot(c[k])) for k in (0, 1)]
            self.edge(b, p[2], et, rm)
            self.edge(b, p[3], ef, rm)
        elif p[0] == "OpSwitch":
            sel, default = p[1], p[2]
            ty = self.ty.get(sel)
            if ty is None or self.kind.get(ty) != "OpTypeInt":
                raise Refused("switch selector %s" % sel)
            targets = {}
            for lit, labl in zip(p[3::2], p[4::2]):
                targets.setdefault(labl, []).append(lit)
            s = [self.val(sel, k) for k in (0, 1)]
            hit = [self.false, self.false]
            em = {}
            for labl, lits in targets.items():
                em[labl] = []
                for k in (0, 1):
                    c = self.false
                    for lit in lits:
                        kc = "%%lw_k_%s_%s" % (san(ty), lit.replace("-", "m"))
                        self.new_consts[kc] = "OpConstant %s %s" % (ty, lit)
                        c = self.bor(c, self.x("OpIEqual %s %s %s", self.boolt, s[k], kc))
                    hit[k] = self.bor(hit[k], c)
                    em[labl].append(self.band(masks[k], c))
            ed = [self.band(masks[k], self.bnot(hit[k])) for k in (0, 1)]
            if default in em:
                em[default] = [self.bor(em[default][k], ed[k]) for k in (0, 1)]
            else:
                em[default] = ed
            for labl, m in em.items():
                self.edge(b, labl, m, rm)
        elif p[0] not in ENDS:
            raise Refused("terminator %s" % p[0])

    def head_phis(self, b, masks):
        for r, ty, pairs in self.phis[b]:
            ks = self.slots(r)
            for k in ks:
                self.e("%s = OpLoad %s %s" % (self.name(r, k), ty, self.pv(r, k)))
            self.define(r, ks, masks)

    def body_lines(self, b):
        out = []
        for l in self.blocks[b][:-1]:
            m = _RES.match(l)
            if m and m.group(2) in ("OpPhi", "OpVariable"):
                continue
            if l.startswith(("OpSelectionMerge ", "OpLoopMerge ")):
                continue
            out.append(l)
        return out

    def block_body(self, b, masks, rm):
        self.scopes = [{}]
        self.head_phis(b, masks)
        for l in self.body_lines(b):
            self.ins(l, b, (0, 1), masks)
        self.leave(b, masks, rm)

    def guarded(self, op, rest):
        if op in ("OpLoad", "OpAtomicLoad"):
            p = _ID.findall(rest)[1]
            return self.base.get(p, p) not in self.fvars
        return op.startswith("OpAtomic") or op == "OpFunctionCall" or \
            (op.startswith("OpImage") and op not in PURE_IMAGE)

    def ins(self, l, b, slots, masks):
        m = _RES.match(l)
        if not m:
            return self.effect(l, b, slots, masks)
        r, op, rest = m.groups()
        toks = _ID.findall(rest)
        ty = toks[0]
        ks = slots if r in self.V else (0,)
        if op == "OpLoad" and toks[1] in self.lane_src:
            for k in ks:
                self.e("%s = OpCopyObject %s %s" % (self.name(r, k), ty, self.lane_src[toks[1]][k]))
        elif op.startswith("OpGroupNonUniform"):
            if slots != (0, 1):
                raise Refused("%s in a per-slot arm" % op)
            self.group(r, op, rest, masks)
            if r in self.V and op in GROUP_U:
                self.e("%s = OpCopyObject %s %s" % (r + SUFFIX, ty, r))
        else:
            if op == "OpFunctionCall" and any(self.kind.get(self.ty.get(x)) in OPAQUE or x in self.fvars
                                              for x in toks[2:]):
                raise Refused("call with a pointer argument: " + l[:60])
            gated = masks is not None and r in self.V and self.guarded(op, rest)
            for k in ks:
                if gated and masks[k] != self.true:
                    pre, do, end = self.gate(masks[k])
                    tin = self.t()
                    self.e("%s = %s%s" % (tin, op, self.sub(rest, k)))
                    self.ungate(end)
                    self.e("%s = OpPhi %s %s %s %s %s" % (self.name(r, k), ty, tin, do, self.null(ty), pre))
                else:
                    line = "%s%s" % (op, self.sub(rest, k))
                    self.e("%s = %s" % (self.name(r, k), line))
        self.define(r, ks, masks)

    def effect(self, l, b, slots, masks):
        p = l.split()
        op = p[0]
        if op == "OpControlBarrier":
            return
        if op in ("OpNop", "OpLine", "OpNoLine"):
            return
        ids = _ID.findall(l)
        if op in ("OpStore", "OpAtomicStore"):
            ptr = p[1]
            own = self.base.get(ptr, ptr) in self.fvars
            two = own or any(x in self.V for x in ids) or slots != (0, 1)
            if two and not own and ptr not in self.V and any(x in self.V for x in ids):
                raise Refused("store of a lane-varying value through a lane-uniform pointer in %s" % b)
        elif op in ("OpImageWrite", "OpCopyMemory", "OpCopyMemorySized", "OpMemoryBarrier"):
            two = any(x in self.V for x in ids) or slots != (0, 1)
        else:
            raise Refused("instruction %s" % op)
        if not two:
            self.e(op + self.sub(l[len(op):], 0))
            return
        for k in slots:
            if masks is not None and masks[k] != self.true:
                pre, do, end = self.gate(masks[k])
                self.e(op + self.sub(l[len(op):], k))
                self.ungate(end)
            else:
                self.e(op + self.sub(l[len(op):], k))

    def group(self, r, op, rest, masks):
        toks = _ID.findall(rest)
        ty, scope = toks[0], toks[1]
        V, uint, boolt = self.V, self.uint, self.boolt
        two = lambda x: (self.val(x, 0), self.val(x, 1))
        if masks is not None and masks[0] == self.true and masks[1] == self.true:
            masks = None
        lead = masks is None or masks[0] == self.true
        if op in ("OpGroupNonUniformAny", "OpGroupNonUniformAll"):
            b = toks[2]
            b0, b1 = two(b)
            if b not in V and lead:
                self.e("%s = OpCopyObject %s %s" % (r, ty, b0))
            elif masks is None:
                t = self.x("%s %s %s %s", "OpLogicalOr" if op.endswith("Any") else "OpLogicalAnd", boolt, b0, b1)
                self.e("%s = %s %s %s %s" % (r, op, ty, scope, t))
            elif op.endswith("Any"):
                t = self.bor(self.band(masks[0], b0), self.band(masks[1], b1))
                self.e("%s = %s %s %s %s" % (r, op, ty, scope, t))
            else:
                t = self.band(self.bor(self.bnot(masks[0]), b0), self.bor(self.bnot(masks[1]), b1))
                self.e("%s = %s %s %s %s" % (r, op, ty, scope, t))
        elif op == "OpGroupNonUniformBitwiseOr":
            b = toks[-1]
            b0, b1 = two(b)
            if b not in V and lead:
                self.e("%s = OpCopyObject %s %s" % (r, ty, b0))
            elif masks is None:
                t = self.x("OpBitwiseOr %s %s %s", ty, b0, b1)
                self.e("%s = OpGroupNonUniformBitwiseOr %s %s Reduce %s" % (r, ty, scope, t))
            else:
                z = self.null(ty)
                s0 = self.x("OpSelect %s %s %s %s", ty, masks[0], b0, z)
                s1 = self.x("OpSelect %s %s %s %s", ty, masks[1], b1, z)
                t = self.x("OpBitwiseOr %s %s %s", ty, s0, s1)
                self.e("%s = OpGroupNonUniformBitwiseOr %s %s Reduce %s" % (r, ty, scope, t))
        elif op == "OpGroupNonUniformBallot":
            b = toks[2]
            b0, b1 = two(b)
            if masks is None and b not in V:
                x = self.x("OpSelect %s %s %s %s", uint, b0, self.cu(0xFFFFFFFF), self.cu(0))
                self.e("%s = OpCompositeConstruct %s %s %s %s %s" % (r, ty, x, x, self.cu(0), self.cu(0)))
            else:
                if masks is not None:
                    b0, b1 = self.band(masks[0], b0), self.band(masks[1], b1)
                w0 = self.x("OpGroupNonUniformBallot %s %s %s", ty, scope, b0)
                w1 = self.x("OpGroupNonUniformBallot %s %s %s", ty, scope, b1)
                x0 = self.x("OpCompositeExtract %s %s 0", uint, w0)
                x1 = self.x("OpCompositeExtract %s %s 0", uint, w1)
                self.e("%s = OpCompositeConstruct %s %s %s %s %s" % (r, ty, x0, x1, self.cu(0), self.cu(0)))
        elif op == "OpGroupNonUniformBallotFindLSB":
            bal = toks[2]
            if bal in V:
                raise Refused("varying ballot in FindLSB")
            bv = self.val(bal, 0)
            x = self.x("OpCompositeExtract %s %s 0", uint, bv)
            y = self.x("OpCompositeExtract %s %s 1", uint, bv)
            lx = self.x("OpExtInst %s %s FindILsb %s", uint, self.ext(), x)
            ly = self.x("OpExtInst %s %s FindILsb %s", uint, self.ext(), y)
            hy = self.x("OpIAdd %s %s %s", uint, ly, self.cu(32))
            nz = self.x("OpINotEqual %s %s %s", boolt, x, self.cu(0))
            self.e("%s = OpSelect %s %s %s %s" % (r, ty, nz, lx, hy))
        elif op == "OpGroupNonUniformBallotBitExtract":
            bal, idx = toks[2], toks[3]
            if bal in V:
                raise Refused("varying ballot in BallotBitExtract")
            bv = self.val(bal, 0)
            x = self.x("OpCompositeExtract %s %s 0", uint, bv)
            y = self.x("OpCompositeExtract %s %s 1", uint, bv)
            for k in self.slots(r):
                ik = self.val(idx, k)
                lo = self.x("OpULessThan %s %s %s", boolt, ik, self.cu(32))
                w = self.x("OpSelect %s %s %s %s", uint, lo, x, y)
                i5 = self.x("OpBitwiseAnd %s %s %s", uint, ik, self.cu(31))
                sh = self.x("OpShiftRightLogical %s %s %s", uint, w, i5)
                bit = self.x("OpBitwiseAnd %s %s %s", uint, sh, self.cu(1))
                self.e("%s = OpINotEqual %s %s %s" % (self.name(r, k), ty, bit, self.cu(0)))
        elif op == "OpGroupNonUniformBroadcastFirst":
            v = toks[2]
            v0, v1 = two(v)
            if v not in V:
                self.e("%s = OpCopyObject %s %s" % (r, ty, v0))
            elif lead:
                self.e("%s = OpGroupNonUniformBroadcastFirst %s %s %s" % (r, ty, scope, v0))
            else:
                self.caps |= {"GroupNonUniformBallot", "GroupNonUniformShuffle"}
                v4 = self.v4()
                on = [self.x("OpGroupNonUniformBallot %s %s %s", v4, scope, masks[k]) for k in (0, 1)]
                w0 = self.x("OpCompositeExtract %s %s 0", uint, on[0])
                w1 = self.x("OpCompositeExtract %s %s 0", uint, on[1])
                l0 = self.x("OpExtInst %s %s FindILsb %s", uint, self.ext(), w0)
                l1 = self.x("OpExtInst %s %s FindILsb %s", uint, self.ext(), w1)
                nz = self.x("OpINotEqual %s %s %s", boolt, w0, self.cu(0))
                first = self.x("OpSelect %s %s %s %s", uint, nz, l0, l1)
                i5 = self.x("OpBitwiseAnd %s %s %s", uint, first, self.cu(31))
                s0 = self.x("OpGroupNonUniformShuffle %s %s %s %s", ty, scope, v0, i5)
                s1 = self.x("OpGroupNonUniformShuffle %s %s %s %s", ty, scope, v1, i5)
                self.e("%s = OpSelect %s %s %s %s" % (r, ty, nz, s0, s1))
        elif op == "OpGroupNonUniformShuffle":
            v, idx = toks[2], toks[3]
            v0, v1 = two(v)
            if v not in V:
                for k in self.slots(r):
                    self.e("%s = OpCopyObject %s %s" % (self.name(r, k), ty, v0))
                return
            for k in self.slots(r):
                ik = self.val(idx, k)
                lo = self.x("OpULessThan %s %s %s", boolt, ik, self.cu(32))
                i5 = self.x("OpBitwiseAnd %s %s %s", uint, ik, self.cu(31))
                s0 = self.x("OpGroupNonUniformShuffle %s %s %s %s", ty, scope, v0, i5)
                s1 = self.x("OpGroupNonUniformShuffle %s %s %s %s", ty, scope, v1, i5)
                self.e("%s = OpSelect %s %s %s %s" % (self.name(r, k), ty, lo, s0, s1))
        elif op == QUAD:
            for k in self.slots(r):
                v, d = self.val(toks[2], k), self.val(toks[3], 0)
                self.e("%s = %s %s %s %s %s" % (self.name(r, k), op, ty, scope, v, d))
        else:
            raise Refused("subgroup operation " + op)

    def ext(self):
        if self.glsl is None:
            self.glsl = "%lw_glsl"
        return self.glsl

    def v4(self):
        if self.v4u is None:
            self.v4u = "%lw_v4u"
            self.new_types[self.v4u] = "OpTypeVector %s 4" % self.uint
        return self.v4u

    def linear(self, nodes, inside):
        order = [b for b in self.order if b in nodes]
        heads = [h for h in order if h in self.lmerge and h != inside]
        outer = [h for h in heads if not any(g != h and h in self.body[g] for g in heads)]
        item = {}
        for h in outer:
            for b in self.body[h]:
                if b not in nodes:
                    raise Refused("loop %s leaves its region at %s" % (h, b))
                item[b] = h
        for b in order:
            item.setdefault(b, b)
        ids = list(dict.fromkeys(item[b] for b in order))
        deps = {i: set() for i in ids}
        for b in order:
            for s in self.succ[b]:
                if s not in nodes or s == inside:
                    continue
                a, z = item[b], item[s]
                if a == z:
                    if a in outer:
                        continue
                    raise Refused("irreducible control flow: %s branches to itself" % b)
                deps[z].add(a)
        done, res, left = set(), [], list(ids)
        while left:
            nxt = next((i for i in left if deps[i] <= done), None)
            if nxt is None:
                raise Refused("irreducible control flow near %s" % left[0])
            left.remove(nxt)
            done.add(nxt)
            res.append(("loop", nxt) if nxt in outer else ("blk", nxt))
        return res

    def item(self, it, rm, synced):
        if it[0] == "loop":
            return self.loop_item(it[1], rm, synced)
        b = it[1]
        m = [self.x("OpLoad %s %s", self.boolt, self.mv(b, k)) for k in (0, 1)]
        go = self.bor(m[0], m[1])
        if synced:
            go = self.vote(go)
        do, end = self.lab("b"), self.lab("e")
        self.e("OpSelectionMerge %s None" % end)
        self.e("OpBranchConditional %s %s %s" % (go, do, end))
        self.label(do)
        for k in (0, 1):
            self.e("OpStore %s %s" % (self.mv(b, k), self.false))
        self.block_body(b, m, rm)
        self.e("OpBranch " + end)
        self.label(end)

    def loop_item(self, h, rm, synced):
        top, bd, c, mg = self.lab("h"), self.lab("o"), self.lab("c"), self.lab("x")
        self.e("OpBranch " + top)
        self.label(top)
        m = [self.x("OpLoad %s %s", self.boolt, self.mv(h, k)) for k in (0, 1)]
        go = self.bor(m[0], m[1])
        if synced:
            go = self.vote(go)
        self.e("OpLoopMerge %s %s None" % (mg, c))
        self.e("OpBranchConditional %s %s %s" % (go, bd, mg))
        self.label(bd)
        for k in (0, 1):
            self.e("OpStore %s %s" % (self.mv(h, k), self.false))
        self.block_body(h, m, rm)
        for it in self.linear(self.body[h], h):
            if it != ("blk", h):
                self.item(it, rm, synced)
        self.e("OpBranch " + c)
        self.label(c)
        self.e("OpBranch " + top)
        self.label(mg)

    def region(self, blocks, rm, synced):
        for it in self.linear(set(blocks), None):
            self.item(it, rm, synced)

    def guard(self, b, R):
        t, mrg = R.blocks[0], R.merge
        p = self.blocks[b][-1].split()
        c = [self.val(p[1], k) for k in (0, 1)]
        if p[2] == mrg:
            c = [self.bnot(c[k]) for k in (0, 1)]
        if self.live:
            c[1] = self.band(self.live[1], c[1])
        self.edge_phis(b, mrg, None)
        outer = self.scopes
        for k in (0, 1):
            do, end = self.lab("g"), self.lab("q")
            self.e("OpSelectionMerge %s None" % end)
            self.e("OpBranchConditional %s %s %s" % (c[k], do, end))
            self.label(do)
            self.scopes = outer + [{}]
            for l in self.body_lines(t):
                self.ins(l, t, (k,), None)
            self.edge_phis(t, mrg, None, (k,))
            self.e("OpBranch " + end)
            self.label(end)
        self.scopes = outer
        self.e("OpBranch " + mrg)

    def ublock(self, b, first):
        if not first:
            self.label(b)
            self.scopes = [{}]
        R = self.regions.get(b)
        if R is not None and R.kind == "loop":
            for k in (0, 1):
                self.e("OpStore %s %s" % (self.mv(b, k), (self.live or (self.true, self.true))[k]))
            self.inreg = set(R.blocks)
            self.loop_item(b, R.merge, R.synced)
            self.e("OpBranch " + R.merge)
            return
        self.head_phis(b, None)
        for l in self.body_lines(b):
            self.ins(l, b, (0, 1), self.live)
        if R is not None and R.kind == "sel":
            self.inreg = set(R.blocks)
            self.leave(b, self.live or (self.true, self.true), R.merge)
            self.region(R.blocks, R.merge, R.synced)
            self.e("OpBranch " + R.merge)
            return
        if R is not None:
            return self.guard(b, R)
        for s in dict.fromkeys(self.succ[b]):
            self.edge_phis(b, s, None)
        p = self.blocks[b][-1].split()
        if p[0] in ("OpBranchConditional", "OpSwitch"):
            p[1] = self.val(p[1], 0)
        for l in self.blocks[b][-2:-1]:
            if l.startswith(("OpSelectionMerge ", "OpLoopMerge ")):
                self.e(l)
        self.e(" ".join(p))

    def setup(self):
        X, Y, Z = self.size
        uint, boolt, v3u = self.uint, self.boolt, self.v3u
        src = next((v for v, k in self.lane_vars.items() if k == "LocalInvocationId"), None)
        lidx = next((v for v, k in self.lane_vars.items() if k == "LocalInvocationIndex"), None)
        cu = self.cu
        o = []
        if lidx is not None:
            o.append("%%lw_t = OpLoad %s %s" % (uint, lidx))
        else:
            o += ["%%lw_id = OpLoad %s %s" % (v3u, src),
                  "%%lw_ix = OpCompositeExtract %s %%lw_id 0" % uint,
                  "%%lw_iy = OpCompositeExtract %s %%lw_id 1" % uint,
                  "%%lw_iz = OpCompositeExtract %s %%lw_id 2" % uint,
                  "%%lw_zy = OpIMul %s %%lw_iz %s" % (uint, cu(Y)),
                  "%%lw_yy = OpIAdd %s %%lw_zy %%lw_iy" % uint,
                  "%%lw_yx = OpIMul %s %%lw_yy %s" % (uint, cu(X)),
                  "%%lw_t = OpIAdd %s %%lw_yx %%lw_ix" % uint]
        o += ["%%lw_w = OpShiftRightLogical %s %%lw_t %s" % (uint, cu(5)),
              "%%lw_ln0 = OpBitwiseAnd %s %%lw_t %s" % (uint, cu(31)),
              "%%lw_wb = OpShiftLeftLogical %s %%lw_w %s" % (uint, cu(6)),
              "%%lw_li0 = OpIAdd %s %%lw_wb %%lw_ln0" % uint,
              "%%lw_li1 = OpIAdd %s %%lw_li0 %s" % (uint, cu(32)),
              "%%lw_ln1 = OpIAdd %s %%lw_ln0 %s" % (uint, cu(32)),
              "%%lw_on = OpULessThan %s %%lw_li0 %s" % (boolt, cu(self.threads)),
              "%%lw_on1 = OpULessThan %s %%lw_li1 %s" % (boolt, cu(self.threads))]
        if src is not None:
            for k in (0, 1):
                o += ["%%lw_x%d = OpUMod %s %%lw_li%d %s" % (k, uint, k, cu(X)),
                      "%%lw_q%d = OpUDiv %s %%lw_li%d %s" % (k, uint, k, cu(X)),
                      "%%lw_y%d = OpUMod %s %%lw_q%d %s" % (k, uint, k, cu(Y)),
                      "%%lw_z%d = OpUDiv %s %%lw_q%d %s" % (k, uint, k, cu(Y)),
                      "%%lw_id%d = OpCompositeConstruct %s %%lw_x%d %%lw_y%d %%lw_z%d" % (k, v3u, k, k, k)]
        o += ["OpSelectionMerge %lw_go None", "OpBranchConditional %lw_on %lw_go %lw_idle",
              "%lw_idle = OpLabel", "OpReturn", "%lw_go = OpLabel"]
        self.lane_src = {}
        for v, kind in self.lane_vars.items():
            self.lane_src[v] = {"LocalInvocationIndex": ("%lw_li0", "%lw_li1"),
                                "SubgroupLocalInvocationId": ("%lw_ln0", "%lw_ln1"),
                                "LocalInvocationId": ("%lw_id0", "%lw_id1")}[kind]
        return o

    def emit(self):
        M = self.M
        self.o, self.vars, self.n, self.scopes, self.inreg = [], {}, 0, [{}], set()
        entry = self.order[0]
        self.o += self.setup()
        self.cur = "%lw_go"
        self.live = (self.true, "%lw_on1") if self.partial and not self.func else None
        if self.func:
            self.e("OpStore %s %s" % (self.mv(entry, 0), self.true))
            self.e("OpStore %s %s" % (self.mv(entry, 1), "%lw_on1" if self.partial else self.true))
            self.inreg = set(self.order)
            self.region(self.order, None, self.fsync)
            self.e("OpReturn")
        else:
            arms = {x for r in self.regions.values() if r.kind == "guard" for x in r.blocks}
            for b in self.order:
                if b in arms or (b in self.masked and b not in self.regions):
                    continue
                self.ublock(b, b == entry)
        decl = []
        for l in self.fvar_lines:
            decl.append(l)
            r = l.split()[0]
            decl.append(l.replace(r + " = ", r + SUFFIX + " = ", 1))
        decl += list(self.vars.values())
        L = M.lines
        head = list(L[:M.first_fn])
        need = [c for c in sorted(self.caps) if "OpCapability " + c not in head]
        if need:
            at = max(i for i, l in enumerate(head) if l.startswith("OpCapability ")) + 1
            head[at:at] = ["OpCapability " + c for c in need]
        if self.glsl != M.glsl:
            at = next(i for i, l in enumerate(head) if l.startswith("OpMemoryModel "))
            head.insert(at, '%s = OpExtInstImport "GLSL.std.450"' % self.glsl)
        head += ["%s = %s" % kv for kv in self.new_types.items()]
        head += ["%s = %s" % kv for kv in self.new_consts.items()]
        fn = L[M.a:M.a + 1] + M.params + [entry + " = OpLabel"] + decl + self.o + ["OpFunctionEnd"]
        return MARK + "\n" + "\n".join(head + L[M.first_fn:M.a] + fn + L[M.z + 1:]) + "\n"


def transform(M):
    W = Wide(M)
    W.check()
    W.cfg()
    W.analyse()
    return W.emit()


def finish(tmp, lit):
    out = os.path.join(tmp, "wide.spv")
    LIT._run(["spirv-opt", "--target-env=vulkan1.2", "--skip-validation", "--preserve-interface", "--preserve-bindings",
              "--ssa-rewrite", "--eliminate-dead-code-aggressive", lit, "-o", out])
    return out
