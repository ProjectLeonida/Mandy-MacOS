import argparse
import collections
import os
import random
import shutil
import struct
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e2e"))

import run as R  # noqa: E402
import chain as C  # noqa: E402
import prog as P  # noqa: E402

sys.path.insert(0, C.TOOLS)

import lanes_cs  # noqa: E402
import lanes_in_thread as LIT  # noqa: E402

M32 = P.M32
LOOP = C.LOOP
SCOPE = 3
WORK = os.path.join(C.BUILD, "diverge")

HEAD = """OpCapability Shader
OpCapability Int64
OpCapability PhysicalStorageBufferAddresses
OpCapability GroupNonUniform
OpCapability GroupNonUniformVote
OpCapability GroupNonUniformBallot
OpCapability GroupNonUniformArithmetic
OpCapability GroupNonUniformQuad
OpExtension "SPV_KHR_physical_storage_buffer"
%glsl = OpExtInstImport "GLSL.std.450"
OpMemoryModel PhysicalStorageBuffer64 GLSL450
OpEntryPoint GLCompute %main "main" %wgid %lid %pc
OpExecutionMode %main LocalSize {X} {Y} {Z}
OpDecorate %wgid BuiltIn WorkgroupId
OpDecorate %lid BuiltIn LocalInvocationId
OpDecorate %arr ArrayStride 4
OpDecorate %regs ArrayStride 4
OpDecorate %pcs Block
OpMemberDecorate %pcs 0 Offset 0
OpMemberDecorate %pcs 1 Offset 128
OpMemberDecorate %pcs 2 Offset 132
OpMemberDecorate %pcs 3 Offset 136
OpMemberDecorate %pcs 4 Offset 140
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%ulong = OpTypeInt 64 0
%v3 = OpTypeVector %uint 3
%v4 = OpTypeVector %uint 4
%arr = OpTypeRuntimeArray %uint
%p_arr = OpTypePointer PhysicalStorageBuffer %arr
%p_u = OpTypePointer PhysicalStorageBuffer %uint
%p_fn = OpTypePointer Function %uint
%true = OpConstantTrue %bool
%l32 = OpConstant %ulong 32
{consts}
%regs = OpTypeArray %uint %u32
%pcs = OpTypeStruct %regs %uint %uint %uint %uint
%p_pcs = OpTypePointer PushConstant %pcs
%p_pc_u = OpTypePointer PushConstant %uint
%p_in3 = OpTypePointer Input %v3
%pc = OpVariable %p_pcs PushConstant
%wgid = OpVariable %p_in3 Input
%lid = OpVariable %p_in3 Input
%main = OpFunction %void None %fn
%entry = OpLabel
{vars}
{body}
OpReturn
OpFunctionEnd
"""


class K:
    def __init__(self, size, wpg):
        self.size, self.wpg = size, wpg
        self.o, self.n, self.consts, self.vars = [], 0, {}, []
        X, Y, Z = size
        self.c(32)
        self.o += ["%lidv = OpLoad %v3 %lid", "%wgv = OpLoad %v3 %wgid",
                   "%lx = OpCompositeExtract %uint %lidv 0", "%ly = OpCompositeExtract %uint %lidv 1",
                   "%lz = OpCompositeExtract %uint %lidv 2", "%wg = OpCompositeExtract %uint %wgv 0"]
        self.flat = self.add(self.add("%lx", self.mul("%ly", X)), self.mul("%lz", X * Y))
        self.wave = self.shr(self.flat, 6)
        self.base = self.shl(self.add(self.mul("%wg", wpg), self.wave), 6)
        self.lane = self.add(self.base, self.band(self.flat, 63))
        lo = self.op("OpUConvert", self.push(None, 1), ty="%ulong")
        hi = self.op("OpShiftLeftLogical", self.op("OpUConvert", self.push(None, 2), ty="%ulong"), "%l32", ty="%ulong")
        delta = self.op("OpBitwiseOr", hi, lo, ty="%ulong")
        va = [self.op("OpUConvert", self.push(r), ty="%ulong") for r in (12, 16)]
        self.ins, self.outs = (self.op("OpConvertUToPtr", self.op("OpIAdd", delta, x, ty="%ulong"), ty="%p_arr") for x in va)

    def t(self, p="t"):
        self.n += 1
        return "%%%s%d" % (p, self.n)

    def c(self, v):
        v &= M32
        self.consts[v] = "%%u%d" % v
        return self.consts[v]

    def u(self, x):
        return self.c(x) if isinstance(x, int) else x

    def e(self, line):
        self.o.append(line)

    def op(self, name, *a, ty="%uint"):
        r = self.t()
        self.e("%s = %s %s %s" % (r, name, ty, " ".join(self.u(x) for x in a)))
        return r

    def push(self, reg, member=0):
        p = self.t()
        at = self.c(member) if reg is None else "%s %s" % (self.c(0), self.c(reg))
        self.e("%s = OpAccessChain %%p_pc_u %%pc %s" % (p, at))
        return self.op("OpLoad", p)

    def add(self, a, b):
        return self.op("OpIAdd", a, b)

    def mul(self, a, b):
        return self.op("OpIMul", a, b)

    def xor(self, a, b):
        return self.op("OpBitwiseXor", a, b)

    def band(self, a, b):
        return self.op("OpBitwiseAnd", a, b)

    def bor(self, a, b):
        return self.op("OpBitwiseOr", a, b)

    def shl(self, a, b):
        return self.op("OpShiftLeftLogical", a, b)

    def shr(self, a, b):
        return self.op("OpShiftRightLogical", a, b)

    def eq(self, a, b):
        return self.op("OpIEqual", a, b, ty="%bool")

    def ne(self, a, b):
        return self.op("OpINotEqual", a, b, ty="%bool")

    def ult(self, a, b):
        return self.op("OpULessThan", a, b, ty="%bool")

    def ule(self, a, b):
        return self.op("OpULessThanEqual", a, b, ty="%bool")

    def ugt(self, a, b):
        return self.op("OpUGreaterThan", a, b, ty="%bool")

    def land(self, a, b):
        return self.op("OpLogicalAnd", a, b, ty="%bool")

    def sel(self, c, a, b):
        return self.op("OpSelect", c, a, b)

    def odd(self, a):
        return self.ne(self.band(a, 1), 0)

    def var(self, init):
        v = self.t("v")
        self.vars.append("%s = OpVariable %%p_fn Function" % v)
        self.set(v, init)
        return v

    def get(self, v):
        return self.op("OpLoad", v)

    def set(self, v, x):
        self.e("OpStore %s %s" % (v, self.u(x)))

    def cell(self, row, slot, src=None):
        return self.op("OpAccessChain", src or self.outs, self.add(self.mul(row, P.ROW), slot), ty="%p_u")

    def load(self, k):
        p = self.op("OpAccessChain", self.ins, self.add(self.mul(self.lane, 8), k), ty="%p_u")
        r = self.t()
        self.e("%s = OpLoad %%uint %s Aligned 4" % (r, p))
        return r

    def out(self, slot, x):
        self.e("OpStore %s %s Aligned 4" % (self.cell(self.lane, slot), self.u(x)))

    def atomic(self, name, ptr, *a):
        return self.op(name, ptr, 1, 0, *a)

    def group(self, name, *a, ty="%uint"):
        return self.op("OpGroupNonUniform" + name, SCOPE, *a, ty=ty)

    def ballot(self, b):
        bal = self.group("Ballot", b, ty="%v4")
        return [self.op("OpCompositeExtract", bal, str(i)) for i in (0, 1)]

    def label(self, l):
        self.e("%s = OpLabel" % l)

    def br(self, l):
        self.e("OpBranch " + l)

    def if_(self, c, then, els=None):
        t, m = self.t("L"), self.t("L")
        f = self.t("L") if els else m
        self.e("OpSelectionMerge %s None" % m)
        self.e("OpBranchConditional %s %s %s" % (c, t, f))
        for l, arm in ((t, then), (f, els)):
            if arm:
                self.label(l)
                if not arm():
                    self.br(m)
        self.label(m)

    def loop(self, cond, body, step):
        h, q, b, ct, m = (self.t("L") for _ in range(5))
        self.br(h)
        self.label(h)
        self.e("OpLoopMerge %s %s None" % (m, ct))
        self.br(q)
        self.label(q)
        self.e("OpBranchConditional %s %s %s" % (cond(), b, m))
        self.label(b)
        if not body(m, ct):
            self.br(ct)
        self.label(ct)
        step()
        self.br(h)
        self.label(m)

    def count(self, i, n):
        def cond():
            iv = self.get(i)
            return self.land(self.ult(iv, n), self.ult(iv, LOOP))
        return cond

    def step(self, i):
        return lambda: self.set(i, self.add(self.get(i), 1))

    def switch(self, sel, default, cases):
        m, d = self.t("L"), self.t("L")
        labels = [self.t("L") for _ in cases]
        self.e("OpSelectionMerge %s None" % m)
        arms = " ".join("%d %s" % (v, l) for (vs, _), l in zip(cases, labels) for v in vs)
        self.e("OpSwitch %s %s %s" % (sel, d, arms))
        for l, arm in [(d, default)] + [(l, arm) for (_, arm), l in zip(cases, labels)]:
            self.label(l)
            if not arm():
                self.br(m)
        self.label(m)

    def text(self):
        X, Y, Z = self.size
        consts = "\n".join("%s = OpConstant %%uint %d" % (n, v) for v, n in sorted(self.consts.items()))
        return HEAD.format(X=X, Y=Y, Z=Z, consts=consts, vars="\n".join(self.vars), body="\n".join(self.o))


def k_loop(k):
    n, salt = k.load(2), k.load(6)
    acc, i = k.var(k.load(3)), k.var(0)

    def body(brk, cont):
        iv = k.get(i)
        a = k.add(k.mul(k.get(acc), 33), k.xor(iv, salt))
        k.set(acc, a)
        k.if_(k.odd(a), lambda: k.out(k.add(k.band(iv, 7), 24), a))

    k.loop(k.count(i, n), body, k.step(i))
    k.out(0, k.get(acc))
    k.out(1, k.get(i))


def k_brk(k):
    n = k.band(k.load(4), 31)
    acc, i = k.var(k.load(3)), k.var(0)

    def body(brk, cont):
        iv = k.get(i)
        x = k.xor(k.get(acc), k.mul(iv, 0x9E3779B1))

        def leave():
            k.out(2, x)
            k.br(brk)
            return True

        def skip():
            k.set(acc, k.add(k.get(acc), 1))
            k.br(cont)
            return True

        k.if_(k.eq(k.band(x, 15), 0), leave)
        k.if_(k.odd(x), skip)
        a = k.add(k.mul(k.get(acc), 5), x)
        k.set(acc, a)
        k.out(k.add(k.band(iv, 7), 32), a)

    k.loop(k.count(i, n), body, k.step(i))
    k.out(0, k.get(acc))
    k.out(1, k.get(i))


def k_ret(k):
    def early():
        k.out(0, k.add(k.load(0), 111))
        k.e("OpReturn")
        return True

    k.if_(k.odd(k.load(1)), early)
    n = k.band(k.load(2), 7)
    acc, i = k.var(k.load(3)), k.var(0)

    def body(brk, cont):
        a = k.add(k.mul(k.get(acc), 3), k.get(i))
        k.set(acc, a)

        def out():
            k.out(1, a)
            k.e("OpReturn")
            return True

        k.if_(k.eq(k.band(a, 0x30), 0x30), out)

    k.loop(k.count(i, n), body, k.step(i))
    k.out(0, k.get(acc))
    k.out(2, k.get(i))


def k_sw(k):
    sel = k.load(5)
    r = k.var(0)

    def c3():
        i = k.var(0)
        k.loop(k.count(i, k.load(0)), lambda brk, cont: k.set(r, k.add(k.get(r), k.mul(k.get(i), k.get(i)))), k.step(i))

    def c5():
        k.out(3, k.load(3))
        k.set(r, 9)

    k.switch(sel, lambda: k.set(r, k.mul(sel, 100)),
             [((0,), lambda: k.set(r, k.add(k.load(3), 1))), ((1, 2), lambda: k.set(r, k.xor(k.load(6), 5))),
              ((3,), c3), ((5,), c5)])
    k.out(0, k.get(r))


def k_atom(k):
    a0, a4 = k.load(0), k.load(4)
    total, least, trips = k.cell(k.base, 60), k.cell(k.base, 61), k.cell(k.base, 63)
    pair = k.cell(k.shl(k.shr(k.lane, 1), 1), 62)
    k.if_(k.odd(k.load(1)), lambda: k.atomic("OpAtomicIAdd", total, k.add(a0, 1)) and None)
    k.atomic("OpAtomicIAdd", pair, k.add(a4, 3))
    i = k.var(0)

    def body(brk, cont):
        k.atomic("OpAtomicUMin", least, k.add(a4, k.get(i)))
        k.atomic("OpAtomicIAdd", trips, 1)

    k.loop(k.count(i, a0), body, k.step(i))
    k.out(0, a4)


def k_grp(k):
    a0, a1, a2, a3, a4 = (k.load(j) for j in range(5))

    def then():
        lo, hi = k.ballot(k.eq(a0, 2))
        k.out(4, lo)
        k.out(5, hi)
        some = k.group("Any", k.ugt(a2, 12), ty="%bool")
        every = k.group("All", k.ugt(a2, 0), ty="%bool")
        k.out(6, k.bor(k.sel(some, 1, 0), k.sel(every, 2, 0)))
        k.out(7, k.group("BitwiseOr", "Reduce", a4))
        k.out(8, k.group("BroadcastFirst", a3))

    def els():
        lo, hi = k.ballot("%true")
        k.out(4, lo)
        k.out(5, hi)

    k.if_(k.odd(a1), then, els)
    acc, i = k.var(a3), k.var(0)

    def body(brk, cont):
        lo, hi = k.ballot("%true")
        k.set(acc, k.add(k.add(k.mul(k.xor(k.get(acc), lo), 31), hi), k.get(i)))

    k.loop(k.count(i, a0), body, k.step(i))
    k.out(9, k.get(acc))
    k.out(1, k.get(i))


def k_grp2(k):
    a0, a1, a3 = k.load(0), k.load(1), k.load(3)

    def early():
        k.out(0, 77)
        k.e("OpReturn")
        return True

    k.if_(k.odd(a1), early)
    lo, hi = k.ballot("%true")
    k.out(4, lo)
    k.out(5, hi)
    k.out(8, k.group("BroadcastFirst", a3))
    k.out(6, k.sel(k.group("Any", k.eq(a0, 3), ty="%bool"), 1, 0))


def k_grid(k):
    a0, a2 = k.load(0), k.load(2)
    k.out(11, k.add(k.mul("%lx", 1000), "%ly"))
    lo, hi = k.ballot(k.eq(a0, 1))
    k.out(12, lo)
    k.out(13, hi)
    r = k.var(1)
    k.if_(k.odd(k.add(k.wave, "%wg")), lambda: k.set(r, k.sel(k.group("Any", k.ugt(a2, 12), ty="%bool"), 7, 3)))
    k.out(10, k.get(r))


def k_quad(k):
    a3, a6 = k.load(3), k.load(6)
    for d in (0, 1, 2):
        k.out(14 + d, k.group("QuadSwap", a3, d))
    k.if_(k.odd(k.load(1)), lambda: k.out(17, k.group("QuadSwap", a6, 0)))


def waves(lay, threads):
    for g in range(lay.groups):
        for w in range(lay.wpg):
            yield (g * lay.wpg + w) * 64, g, w, list(range(min(64, threads - 64 * w)))


def bits(ls):
    b = sum(1 << l for l in ls)
    return b & M32, b >> 32


def m_grp(inp, put, lay, size):
    for base, g, w, ls in waves(lay, lay.threads):
        a = lambda l, k: inp(base + l, k)
        T = [l for l in ls if a(l, 1) & 1]
        E = [l for l in ls if l not in T]
        lo, hi = bits([l for l in T if a(l, 0) == 2])
        for l in T:
            put(base + l, 4, lo)
            put(base + l, 5, hi)
            put(base + l, 6, int(any(a(m, 2) > 12 for m in T)) | int(all(a(m, 2) > 0 for m in T)) << 1)
            orr = 0
            for m in T:
                orr |= a(m, 4)
            put(base + l, 7, orr)
            put(base + l, 8, a(T[0], 3))
        for l in E:
            put(base + l, 4, bits(E)[0])
            put(base + l, 5, bits(E)[1])
        acc, i = {l: a(l, 3) for l in ls}, 0
        while True:
            act = [l for l in ls if a(l, 0) > i]
            if not act:
                break
            lo, hi = bits(act)
            for l in act:
                acc[l] = ((acc[l] ^ lo) * 31 + hi + i) & M32
            i += 1
        for l in ls:
            put(base + l, 9, acc[l])
            put(base + l, 1, a(l, 0))


def m_grp2(inp, put, lay, size):
    for base, g, w, ls in waves(lay, lay.threads):
        a = lambda l, k: inp(base + l, k)
        E = [l for l in ls if not a(l, 1) & 1]
        for l in ls:
            if l not in E:
                put(base + l, 0, 77)
        for l in E:
            put(base + l, 4, bits(E)[0])
            put(base + l, 5, bits(E)[1])
            put(base + l, 8, a(E[0], 3))
            put(base + l, 6, int(any(a(m, 0) == 3 for m in E)))


def m_grid(inp, put, lay, size):
    X, Y, Z = size
    for base, g, w, ls in waves(lay, lay.threads):
        a = lambda l, k: inp(base + l, k)
        lo, hi = bits([l for l in ls if a(l, 0) == 1])
        r = 1
        if (w + g) & 1:
            r = 7 if any(a(l, 2) > 12 for l in ls) else 3
        for l in ls:
            flat = 64 * w + l
            put(base + l, 11, (flat % X) * 1000 + flat // X % Y)
            put(base + l, 12, lo)
            put(base + l, 13, hi)
            put(base + l, 10, r)


def m_quad(inp, put, lay, size):
    for base, g, w, ls in waves(lay, lay.threads):
        for l in ls:
            for d in (0, 1, 2):
                put(base + l, 14 + d, inp(base + (l ^ (d + 1)), 3))
            if inp(base + l, 1) & 1:
                put(base + l, 17, inp(base + (l ^ 1), 6))


LINE = [(64, 1, 1), (128, 1, 1), (40, 1, 1), (100, 1, 1)]
KERNELS = collections.OrderedDict([
    ("loop", (k_loop, None, LINE + [(8, 8, 1)])),
    ("brk", (k_brk, None, LINE + [(8, 8, 1)])),
    ("ret", (k_ret, None, LINE)),
    ("sw", (k_sw, None, LINE)),
    ("atom", (k_atom, None, LINE)),
    ("grp", (k_grp, m_grp, LINE + [(8, 8, 1)])),
    ("grp2", (k_grp2, m_grp2, LINE + [(8, 8, 1)])),
    ("quad", (k_quad, m_quad, [(64, 1, 1), (128, 1, 1), (8, 8, 1)])),
    ("grid", (k_grid, m_grid, [(8, 8, 1), (16, 8, 1), (4, 4, 1), (64, 1, 1), (64, 2, 1), (16, 16, 1), (10, 10, 1)])),
])


def build(name, size, seed):
    fn, model, _ = KERNELS[name]
    X, Y, Z = size
    lay = P.Layout(2, X * Y * Z)
    k = K(size, lay.wpg)
    fn(k)
    ident = "%s_%dx%dx%d" % (name, X, Y, Z)
    src = os.path.join(WORK, ident + ".spvasm")
    with open(src, "w") as f:
        f.write(k.text())
    native = os.path.join(WORK, ident + "-native.spv")
    LIT._run(["spirv-as", "--target-env", "vulkan1.2", src, "-o", native])
    lanes = os.path.join(WORK, ident + ".spv")
    shutil.copyfile(native, lanes)
    c = dict(id=ident, name=name, size=size, lay=lay, seed=seed, model=model, sets={}, why="", path="")
    try:
        lanes_cs.rewrite_file(lanes)
    except LIT.Refused as e:
        c["why"] = "refused: " + str(e)[:200]
        return c
    with open(os.path.join(WORK, "ssa", ident + ".ssa.spvasm")) as f:
        ssa = f.read()
    try:
        lanes_cs.narrow(ssa)
        c["path"] = "narrow"
    except LIT.Refused:
        c["path"] = "wide"
    c["sets"]["lanes"] = lanes
    if model is None:
        c["sets"]["native"] = native
    return c


def expect(c):
    lay = c["lay"]
    init = lay.init(c["seed"])
    words = struct.unpack("<%dI" % (len(init) // 4), init)
    want = [P.FILL] * (lay.out_bytes // 4)

    def put(lane, slot, v):
        want[lane * P.ROW + slot] = v & M32

    c["model"](lambda lane, k: words[lane * 8 + k], put, lay, c["size"])
    return want


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--show", default="")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    C.ready()
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(os.path.join(WORK, "out"))
    os.environ["RDNA_LANES_DUMP"] = os.path.join(WORK, "ssa")
    cases = [build(name, size, a.seed) for name, (_, _, sizes) in KERNELS.items() for size in sizes
             if not a.only or name in a.only.split(",")]
    jobs, recs = [], []
    for c in cases:
        lay = c["lay"]
        heap, _ = C.heap_file(lay, c["seed"], WORK)
        push = lay.push(random.Random(c["id"]))
        for tag, spv in c["sets"].items():
            rec = C.metal(spv, keep=True)
            if rec.get("status") != "ok":
                c["why"] = "%s metal: %s" % (tag, str(rec.get("error", rec))[:200])
                continue
            recs.append(rec)
            text = C.msl(rec)
            if a.show == c["id"] and tag == "lanes":
                print(text)
            bad = R.safe(text, dict(groups=lay.groups, threads=lay.threads), LOOP)
            if bad:
                c["why"] = "%s unsafe: %s" % (tag, bad)
                continue
            out = os.path.join(WORK, "out", "%s-%s.bin" % (c["id"], tag))
            j = C.job(c["id"] + "/" + tag, rec["lib"], lay, heap, push, out, rec["plan"].get("push", 0))
            j["threads"] = list(c["size"])
            jobs.append(j)
    got = {}
    if jobs and not a.dry:
        for j, g in zip(jobs, C.gpu(jobs, 20 + 2 * len(jobs), "diverge")):
            if g.get("result") == "OK":
                got[j["id"]] = C.read_out(j["out_file"])
            else:
                got[j["id"]] = str(g)[:200]
    total = collections.Counter()
    for c in cases:
        verdict = c["why"]
        if not verdict and not a.dry:
            mine = got.get(c["id"] + "/lanes")
            ref = expect(c) if c["model"] else got.get(c["id"] + "/native")
            if not isinstance(mine, list) or not isinstance(ref, list):
                verdict = "gpu: %s" % (mine if not isinstance(mine, list) else ref)
            else:
                n, first = C.diff(ref, mine)
                live = sum(1 for x in mine if x != P.FILL)
                verdict = "pass (%d words written)" % live if not n and live else "MISMATCH %d %s" % (n, first[:4])
        total[verdict.split()[0] if verdict else "built"] += 1
        against = "model" if c["model"] else "native"
        print("%-16s %-6s vs %-6s %s" % (c["id"], c["path"], against, verdict or "built"), flush=True)
    for rec in recs:
        C.drop(rec)
    shutil.rmtree(WORK, ignore_errors=True)
    print(" ".join("%s=%d" % kv for kv in sorted(total.items())))
    return int(any(k not in ("pass", "built") for k in total))


if __name__ == "__main__":
    sys.exit(main())
