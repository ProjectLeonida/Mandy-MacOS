import random

HEAD = """#include <metal_stdlib>

using namespace metal;

template<typename T>
[[clang::optnone]] T spvFMul(T l, T r)
{
    return fma(l, r, T(0));
}

struct _9
{
    uint _m0[1];
};

static inline __attribute__((always_inline))
uint _90(uint _91, uint _92, uint _93, uint _94, uint _95, uint _96, uint _97, uint _98, const device _9& _99)
{
    uint _80 = 2166136261u;
    _80 = (_80 ^ _91) * 16777619u;
    _80 = (_80 ^ _92) * 16777619u;
    _80 = (_80 ^ _93) * 16777619u;
    _80 = (_80 ^ _94) * 16777619u;
    _80 = (_80 ^ _95) * 16777619u;
    _80 = (_80 ^ _96) * 16777619u;
    _80 = (_80 ^ _97) * 16777619u;
    _80 = (_80 ^ _98) * 16777619u;
    for (uint _81 = 0u; _81 < 8u; _81++)
    {
        uint _82 = _99._m0[(_80 + _81) & 255u];
        if ((_82 & 7u) == (_91 & 7u))
        {
            return _82;
        }
    }
    return _80;
}

static inline __attribute__((always_inline))
void _100(threadgroup spvUnsafeArray<uint, 400>& _20, thread spvUnsafeArray<uint, 16>& _40, thread spvUnsafeArray<uint, 16>& _44, const device _9& _10, uint gl_LocalInvocationIndex)
{
    uint _30 = 0u;
    bool _31 = false;
    bool _32 = false;
    bool _33 = false;
    uint _34 = 0u;
    uint _63 = 0u;
    uint _64 = gl_LocalInvocationIndex >> 6u;
    uint _65 = _64 * 64u;
    bool _66 = (gl_LocalInvocationIndex % 3u) != 0u;
    for (uint _36 = 0u; _36 < 16u; _36++)
    {
        _40[_36] = (gl_LocalInvocationIndex * 2654435761u) ^ (_36 * 40503u);
        _44[_36] = (_64 * 97u) + (_36 * 13u) + _10._m0[_36];
    }
    for (;;)
    {
        for (;;)
        {
            switch (_30)
            {
"""

TAIL = """                default:
                {
                    _32 = true;
                    break;
                }
            }
            bool _35 = _31;
            _31 = false;
            if (_35 && (_34 < 65536u))
            {
                _34++;
                continue;
            }
            break;
        }
        bool _67 = (gl_LocalInvocationIndex & 63u) == 0u;
        atomic_store_explicit((threadgroup atomic_uint*)&_20[_67 ? (((((((_63 + 1u) % 3u) * 2u) + _64) * 2u) + 256u) + 0u) : 399u], 0u, memory_order_relaxed);
        atomic_store_explicit((threadgroup atomic_uint*)&_20[_67 ? (((((((_63 + 1u) % 3u) * 2u) + _64) * 2u) + 256u) + 1u) : 399u], 0u, memory_order_relaxed);
        uint _68 = 320u + _63;
        uint _69 = 398u;
        uint _50 = atomic_fetch_add_explicit((threadgroup atomic_uint*)&_20[_68], _32 ? 0u : 1u, memory_order_relaxed);
        uint _53 = atomic_fetch_add_explicit((threadgroup atomic_uint*)&_20[_69], 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup | mem_flags::mem_texture);
        if (_20[_68] == 0u)
        {
            break;
        }
        _63++;
    }
}

[[mesh]] void main0(Mesh_t spvMesh, const device _9& _10 [[buffer(0)]], uint gl_LocalInvocationIndex [[thread_index_in_threadgroup]])
{
    threadgroup spvUnsafeArray<uint, 400> _20;
    spvUnsafeArray<uint, 16> _40 = spvUnsafeArray<uint, 16>({ 0u });
    spvUnsafeArray<uint, 16> _44 = spvUnsafeArray<uint, 16>({ 0u });
    _100(_20, _40, _44, _10, gl_LocalInvocationIndex);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint _70 = 0u; _70 < 16u; _70++)
    {
        spvMesh.set_index(_70, _40[_70]);
        spvMesh.set_index(16u + _70, _44[_70]);
    }
    if (gl_LocalInvocationIndex == 0u)
    {
        for (uint _71 = 0u; _71 < 400u; _71++)
        {
            spvMesh.set_index(1000u + _71, _20[_71]);
        }
    }
}
"""

IND = " " * 20


class Gen:
    def __init__(self, seed, cases=18, kinds=None):
        self.r = random.Random(seed)
        self.n = cases
        self.id = 1000
        self.kinds = kinds or ["v", "s", "hash", "hash8", "loop", "fp", "load", "flag", "wait", "pre", "x", "x", "xx", "branch"]

    def new(self):
        self.id += 1
        return "_%d" % self.id

    def v(self):
        return "_40[%du]" % self.r.randrange(16)

    def s(self):
        return "_44[%du]" % self.r.randrange(16)

    def local(self, kind):
        r = self.r
        if kind == "v":
            return ["%s = (%s * 3u) + (gl_LocalInvocationIndex ^ %du);" % (self.v(), self.v(), r.randrange(1 << 20))]
        if kind == "s":
            return ["%s = %s + %du;" % (self.s(), self.s(), r.randrange(1 << 16))]
        if kind == "hash":
            t = self.new()
            return ["uint %s = _90(%s, %s, %s, %s, 4294967295u, 4294967295u, 4294967295u, 4294967295u, _10);"
                    % (t, self.s(), self.s(), self.s(), self.s()), "%s = %s ^ %s;" % (self.v(), self.v(), t)]
        if kind == "hash8":
            t = self.new()
            return ["uint %s = _90(%s, %s, %s, %s, %s, %s, 0u, %du, _10);"
                    % (t, self.s(), self.s(), self.s(), self.s(), self.s(), self.s(), r.randrange(4)),
                    "%s = %s + %s;" % (self.v(), self.v(), t)]
        if kind == "loop":
            i, a = self.new(), self.v()
            return ["for (uint %s = 0u; %s < 3u; %s++)" % (i, i, i), "{", "    if (%s > 2147483648u)" % a, "    {",
                    "        break;", "    }", "    %s += 1000000007u;" % a, "}"]
        if kind == "fp":
            return ["%s = as_type<uint>(spvFMul(as_type<float>(%s & 1073741823u), 1.5f));" % (self.v(), self.v())]
        if kind == "load":
            return ["%s = _10._m0[%s & 255u] + %s;" % (self.v(), self.s(), self.v())]
        if kind == "flag":
            return ["_33 = false;", "%s = %s ^ 5u;" % (self.s(), self.s())]
        if kind == "pre":
            return ["%s = %s + 7u;" % (self.s(), self.s()), "_31 = true;"]
        if kind == "end":
            return ["%s = %s + 3u;" % (self.s(), self.s()), "_32 = true;"]
        if kind == "nsw":
            f, a = self.new(), self.s()
            return ["bool %s = false;" % f, "switch (%s & 1u)" % a, "{", "    case 0u:", "    {", "        %s = %s + 9u;" % (a, a),
                    "        break;", "    }", "    default:", "    {", "        %s = true;" % f, "        break;", "    }", "}"]
        if kind == "addr":
            va, a, b = self.new(), self.s(), self.s()
            return ["ulong %s = (ulong(long(int((%s & 255u) * 4u) - 512)) & 281474976710655ul) | (ulong(%s) << 48ul);" % (va, a, b),
                    "%s = %s ^ (*(reinterpret_cast<const device uint*>((spvBase(_10) + 512ul) + ulong(long(%s << ulong(16u)) >> long(16u)))));"
                    % (self.v(), self.v(), va)]
        if kind == "wait":
            return ["_33 = _33 && (!(_20[_65] == 0u));"]
        raise ValueError(kind)

    def tail(self, to):
        ln, lo, bit, sl, a0, a1 = [self.new() for _ in range(6)]
        return ["uint %s = gl_LocalInvocationIndex & 63u;" % ln,
                "bool %s = %s < 32u;" % (lo, ln),
                "uint %s = _66 ? (1u << (%s & 31u)) : 0u;" % (bit, ln),
                "_20[((_63 & 1u) * 128u) + gl_LocalInvocationIndex] = %s;" % self.v(),
                "uint %s = ((((_63 %% 3u) * 2u) + _64) * 2u) + 256u;" % sl,
                "uint %s = atomic_fetch_or_explicit((threadgroup atomic_uint*)&_20[%s + 0u], %s ? %s : 0u, memory_order_relaxed);" % (a0, sl, lo, bit),
                "uint %s = atomic_fetch_or_explicit((threadgroup atomic_uint*)&_20[%s + 1u], %s ? 0u : %s, memory_order_relaxed);" % (a1, sl, lo, bit),
                "_30 = %du;" % to, "break;"]

    def head(self):
        g, h, h1 = self.new(), self.new(), self.new()
        return ["uint %s = _63 - 1u;" % g,
                "uint %s = ((((%s %% 3u) * 2u) + _64) * 2u) + 256u;" % (h, g),
                "uint %s = %s + 1u;" % (h1, h),
                "%s = _20[(((%s & 1u) * 128u) + _65) + ((_20[%s] != 0u) ? spvFindLSB(_20[%s]) : ((_20[%s] != 0u) ? (spvFindLSB(_20[%s]) + 32u) : 0u))];"
                % (self.s(), g, h, h, h1, h1)]

    def plan(self):
        r = self.r
        out = []
        while len(out) < self.n:
            k = r.choice(self.kinds)
            if k == "x":
                out += ["X", "R"]
            elif k == "xx":
                out += ["X"] + ["RX"] * r.randrange(1, 4) + ["R"]
            elif k == "branch":
                out.append("B")
            elif k == "ptr":
                out += ["PX", "PR"]
            else:
                out.append(k)
        return out

    def msl(self):
        r = self.r
        plan = self.plan()
        n = len(plan)
        entry = [i for i, k in enumerate(plan) if k not in ("R", "RX", "PR")] + [n]
        cases = []
        for i, k in enumerate(plan):
            body = []
            if k in ("R", "RX"):
                body += self.head()
            if k in ("X", "RX"):
                if k == "X" and r.random() < 0.5:
                    body += self.local(r.choice(["v", "s"]))
                body += self.tail(i + 1)
            else:
                if k == "R":
                    for _ in range(r.randrange(0, 2)):
                        body += self.local(r.choice(["v", "s"]))
                elif k == "PX":
                    body.append("_21[gl_LocalInvocationIndex] = %s;" % self.v())
                elif k == "PR":
                    body.append("%s = _21[_65 + 1u];" % self.s())
                elif k != "B":
                    body += self.local(k)
                    if r.random() < 0.3:
                        body += self.local(r.choice(["v", "s", "hash"]))
                later = [e for e in entry if e > i] if k != "PX" else [i + 1]
                if k == "B" and len(later) > 1:
                    a, b = r.sample(later[:4], 2)
                    body.append("_30 = (%s > %du) ? %du : %du;" % (self.s(), r.randrange(1 << 12), a, b))
                else:
                    body.append("_30 = %du;" % later[0])
                body.append("break;")
            cases.append("%scase %du:\n%s{\n%s\n%s}\n" % (IND[:-4], i, IND[:-4], "\n".join(IND + l for l in body), IND[:-4]))
        return HEAD + "".join(cases) + TAIL


def program(seed, cases=18, kinds=None, table="struct"):
    msl = Gen(seed, cases, kinds).msl()
    if "ptr" in (kinds or []):
        msl = msl.replace(", uint gl_LocalInvocationIndex)\n{\n    uint _30", ", uint gl_LocalInvocationIndex, threadgroup uint* _21)\n{\n    uint _30")
        msl = msl.replace("    threadgroup spvUnsafeArray<uint, 400> _20;\n", "    threadgroup spvUnsafeArray<uint, 400> _20;\n    threadgroup uint _21[128];\n")
        msl = msl.replace("_100(_20, _40, _44, _10, gl_LocalInvocationIndex);", "_100(_20, _40, _44, _10, gl_LocalInvocationIndex, _21);")
    if table == "array":
        msl = msl.replace("const device _9& ", "const device spvUnsafeArray<uint, 1>& ").replace("._m0[", "[")
    return msl


LANE = "(((gl_LocalInvocationID.x + (gl_LocalInvocationID.y * 128u)) + (gl_LocalInvocationID.z * 128u)) & 63u)"
CS_KINDS = ["bounds", "bounds", "dead", "fwd", "lane", "fold", "v", "s", "hash", "loop", "x", "branch"]
SIM_PRELUDE = """
struct uint3
{
    uint x, y, z;
    uint3(uint a, uint b, uint c) : x(a), y(b), z(c) {}
};
inline uint extract_bits(uint x, uint o, uint b) { return b >= 32u ? (x >> o) : ((x >> o) & ((1u << b) - 1u)); }
"""


def sim_text(msl):
    return msl.replace("using namespace metal;\n", "using namespace metal;\n" + SIM_PRELUDE, 1)


class CsGen(Gen):
    def v(self):
        return "_121[%du]" % self.r.randrange(24)

    def s(self):
        return "_122[%du]" % self.r.randrange(16)

    def local(self, kind):
        r = self.r
        if kind == "bounds":
            off, dst = self.v(), self.v()
            out = []
            for j in range(r.randrange(2, 5)):
                a, b, c, d, e, f, g, h, x = [self.new() for _ in range(9)]
                out += ["uint %s = extract_bits(_122[13u], 16u, 14u);" % a,
                        "uint %s = extract_bits(_122[15u], 23u, 1u);" % b,
                        "uint %s = %s * %s;" % (c, LANE, b),
                        "uint %s = %s + %du;" % (d, off, r.choice([0, 4, 4, 8])),
                        "bool %s = %s < _122[14u];" % (e, c),
                        "ulong %s = ulong(%s) + 4ul;" % (f, d),
                        "bool %s = %s && (%s <= ulong(%s));" % (g, e, f, a),
                        "uint %s;" % h,
                        "if (_66 && ((%s == 0u) ? %s : (_122[14u] != 0u)))" % (b, g),
                        "{", "    uint %s = _10._m0[(%s + %s) & 255u];" % (x, d, c), "    %s = %s;" % (h, x), "}",
                        "else", "{", "    %s = 0u;" % h, "}",
                        "%s = _66 ? %s : %s;" % (dst, h, dst)]
                if r.random() < 0.25:
                    out.append("%s = %s + 1u;" % (r.choice([off, "_122[14u]", "_122[13u]"]), self.s()))
            return out
        if kind == "dead":
            a, b = self.new(), self.new()
            p = 2 * r.randrange(8, 12)
            k1, k2 = "_122[%du]" % p, "_122[%du]" % (p + 1)
            out = ["uint %s = %s + %du;" % (a, self.s(), r.randrange(1 << 16)), "%s = %s;" % (k1, a), "%s = %s;" % (k2, a),
                   "_60 = uint(%s != 0u);" % a, "uint %s = %s ^ (~%s);" % (b, self.v(), a), "%s = %s;" % (k1, b), "%s = %s;" % (k2, b),
                   "_60 = uint(%s > %s);" % (b, a)]
            if r.random() < 0.5:
                out.append("%s = %s + %s;" % (self.v(), k1, k2))
            return out
        if kind == "fwd":
            a, u, w = self.new(), self.new(), self.new()
            k = "_122[%du]" % r.randrange(24, 30)
            return ["uint %s = %s << 6u;" % (a, self.s()), "%s = %s;" % (k, a), "_60 = uint(%s != 0u);" % a,
                    "uint %s = %s;" % (u, k), "uint %s = %s & 63u;" % (w, u), "%s = %s;" % (k, w), "_60 = uint(%s != 0u);" % w,
                    "%s = %s + %s;" % (self.v(), k, self.v())]
        if kind == "lane":
            a = self.new()
            dst = self.v()
            return ["uint %s = %s;" % (a, LANE[1:-1]),
                    "%s = (%s == (%du & 63u)) ? %s : %s;" % (dst, a, r.randrange(64), self.s(), dst),
                    "%s = ((%s >= 32u) ? %s : %s) ^ %s;" % (self.v(), LANE, self.s(), self.s(), dst)]
        if kind == "fold":
            a = self.new()
            x = self.v()
            return ["%s = _66 ? %s : %s;" % (self.v(), x, x),
                    "uint %s = ((%s != %s) && _66) ? 4294967295u : 0u;" % (a, x, x),
                    "%s = %s + (%du & 63u);" % (self.v(), a, r.randrange(256))]
        return Gen.local(self, kind)


def cs_program(seed, cases=16, kinds=None):
    msl = CsGen(seed, cases, kinds or CS_KINDS).msl()
    zeros = ", ".join(["0u"] * 32)
    head = ["    spvUnsafeArray<uint, 32> _121 = spvUnsafeArray<uint, 32>({ %s });" % zeros,
            "    spvUnsafeArray<uint, 32> _122 = spvUnsafeArray<uint, 32>({ %s });" % zeros, "    uint _60 = 0u;"]
    head += ["    _121[%du] = _40[%du];" % (k, k) for k in range(16)] + ["    _122[%du] = _44[%du];" % (k, k) for k in range(16)]
    tail = ["    _40[%du] = _121[%du] ^ _121[%du];" % (k, k, k + 16) for k in range(16)]
    tail += ["    _44[%du] = _122[%du] ^ _122[%du];" % (k, k, k + 16) for k in range(16)] + ["    _44[0u] = _44[0u] + _60;"]
    at = msl.index("    for (;;)\n    {\n        for (;;)")
    msl = msl[:at] + "\n".join(head) + "\n" + msl[at:]
    end = msl.index("\n}\n\n[[mesh]] void main0")
    msl = msl[:end] + "\n" + "\n".join(tail) + msl[end:]
    msl = msl.replace(", uint gl_LocalInvocationIndex)\n{\n    uint _30", ", uint gl_LocalInvocationIndex, uint3 gl_LocalInvocationID)\n{\n    uint _30")
    return msl.replace("_100(_20, _40, _44, _10, gl_LocalInvocationIndex);", "_100(_20, _40, _44, _10, gl_LocalInvocationIndex, uint3(gl_LocalInvocationIndex, 0u, 0u));")


def corpus2(n=6):
    return [("cs%d" % s, cs_program(s, cases=14 + 2 * s)) for s in range(n)] + [("synth%d" % s, program(s)) for s in range(2)]


def _regs(out):
    return [l for l in out.splitlines() if int(l.split()[1]) < 1000]


def sim_equal(case, fn, progs=None, rounds=False):
    import sim
    hits = 0
    for i, (name, msl) in enumerate(progs or corpus2()):
        new = fn(msl)
        if new == msl:
            continue
        hits += 1
        for zero in (False, True):
            a, _ = sim.run(sim_text(msl), i + 1, zero)
            b, _ = sim.run(sim_text(new), i + 1, zero)
            case.assertEqual(_regs(b) if rounds else b, _regs(a) if rounds else a, "%s zero=%s" % (name, zero))
    return hits


def gpu_equal(case, fn, progs=None, rounds=False):
    import mtl
    libs, names = [], []
    for name, msl in progs or corpus2():
        new = fn(msl)
        if new == msl:
            continue
        for t in (msl, new):
            lib, err, dt, size = mtl.compile_msl(t)
            case.assertIsNotNone(lib, "%s: %s" % (name, err[:800]))
            libs.append(lib)
        names.append(name)
    bad = []
    for j, name in enumerate(names):
        diffs, _ = mtl.gpu(libs[2 * j:2 * j + 2], [j + 1, "z"], regs=4096)
        for (s, v), (a, r) in diffs.items():
            if (r if rounds else a):
                bad.append("%s seed %s: %d words differ, %d in registers" % (name, s, a, r))
    case.assertEqual(bad, [], "\n".join(bad[:10]))
    return len(names)
