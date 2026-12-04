import random

import synth

LOOKUP = synth.HEAD[:synth.HEAD.index("static inline __attribute__((always_inline))\nvoid _100(")]

HELPERS = """static inline __attribute__((always_inline))
void _95(thread spvUnsafeArray<uint, 16>& _1, uint _2)
{
    _1[_2 & 3u] = _1[_2 & 3u] + 1u;
}

static inline __attribute__((always_inline))
void _96(thread uint& _1)
{
    _1 = (_1 * 5u) + 1u;
}

static inline __attribute__((always_inline))
uint _97(uint _1, uint _2)
{
    return _1 ^ (_2 * 3u);
}

"""

DUMP = """    for (uint _70 = 0u; _70 < 16u; _70++)
    {
        spvMesh.set_index(_70, _40[_70]);
        spvMesh.set_index(16u + _70, _44[_70]);
    }
}
"""


class Gen:
    def __init__(self, seed, size=40):
        self.r = random.Random(seed)
        self.size = size
        self.id = 2000

    def new(self):
        self.id += 1
        return "_%d" % self.id

    def key(self, sc):
        r = self.r
        pool = ["%s[%du]" % (a, r.randrange(3)) for a in sc["arrays"]] * 2 + sc["temps"][-4:] + sc["muts"][-3:] + ["7u"]
        return r.choice(pool)

    def tuple(self, sc):
        if sc["tuples"] and self.r.random() < 0.75:
            return self.r.choice(sc["tuples"])
        t = [self.key(sc) for _ in range(4)]
        sc["tuples"].append(t)
        return t

    def stmt(self, sc, depth):
        r = self.r
        k = r.choice(["hash", "hash", "hash", "load", "load", "temp", "mut", "write", "write", "bump", "ref", "ref2", "user",
                      "if", "for", "switch", "call", "light", "light"])
        A = sc["arrays"]
        if k == "hash":
            n, t = self.new(), self.tuple(sc)
            return ["uint %s = _90(%s, 4294967295u, 4294967295u, 4294967295u, 4294967295u, _10);" % (n, ", ".join(t)),
                    "_60 = (_60 * 31u) + %s;" % n]
        if k == "load" and sc["base"]:
            n = self.new()
            return ["uint %s = *(reinterpret_cast<const device uint*>(%s + (ulong(%s & 255u) * 4ul)));" % (n, sc["base"], self.tuple(sc)[0]),
                    "_60 = (_60 * 31u) + %s;" % n]
        if k == "light":
            n, k = self.new(), self.tuple(sc)[0]
            sc["temps"].append(n)
            return ["uint %s = %s + 3u;" % (n, k)]
        if k == "temp":
            n, k, j = self.new(), self.key(sc), self.key(sc)
            sc["temps"].append(n)
            return ["uint %s = %s ^ %s;" % (n, k, j)]
        if k == "mut":
            n, k = self.new(), self.key(sc)
            sc["muts"].append(n)
            return ["uint %s = %s;" % (n, k)]
        if k == "write":
            return ["%s[%du] = %s ^ %du;" % (r.choice(A), r.randrange(3), self.key(sc), r.randrange(99))]
        if k == "bump" and sc["muts"]:
            m = r.choice(sc["muts"])
            return [r.choice(["%s = %s + 1u;", "%s += %s;", "%s++;"]).replace("%s", m)]
        if k == "ref":
            return ["_95(%s, %du);" % (r.choice(A), r.randrange(8))]
        if k == "ref2":
            if sc["muts"] and r.random() < 0.5:
                return ["_96(%s);" % r.choice(sc["muts"])]
            return ["_96(%s[%du]);" % (r.choice(A), r.randrange(3))]
        if k == "user":
            n = self.new()
            return ["uint %s = _97(%s, %s);" % (n, self.key(sc), self.key(sc)), "_60 = (_60 * 31u) + %s;" % n]
        if k == "call" and sc["main"]:
            a, b = r.choice([("_44", "_44"), ("_40", "_44"), ("_44", "_40"), ("_40", "_40")])
            return ["_60 = _60 + _98(%s, %s, _10, gl_LocalInvocationIndex);" % (a, b)]
        if k in ("if", "for", "switch") and depth < 2:
            inner = dict(sc, temps=list(sc["temps"]), muts=list(sc["muts"]), tuples=list(sc["tuples"]))
            body = []
            for _ in range(r.randrange(2, 6)):
                body += self.stmt(inner, depth + 1)
            body = ["    " + l for l in body]
            if k == "if":
                return ["if ((%s & 1u) != 0u)" % self.key(sc), "{"] + body + ["}"]
            if k == "for":
                i = self.new()
                return ["for (uint %s = 0u; %s < 2u; %s++)" % (i, i, i), "{"] + body + ["}"]
            other = []
            for _ in range(r.randrange(1, 4)):
                other += self.stmt(dict(sc, temps=list(sc["temps"]), muts=list(sc["muts"]), tuples=list(sc["tuples"])), depth + 1)
            return (["switch (%s & 1u)" % self.key(sc), "{", "    case 0u:", "    {"] + ["    " + l for l in body] +
                    ["        break;", "    }", "    default:", "    {"] + ["        " + l for l in other] + ["        break;", "    }", "}"])
        return self.stmt(sc, depth)

    def block(self, sc, n):
        out = []
        for _ in range(n):
            out += self.stmt(sc, 0)
        return "".join("    %s\n" % l for l in out)

    def msl(self):
        helper = dict(arrays=["_1", "_2"], temps=[], muts=[], tuples=[], base=None, main=False)
        main = dict(arrays=["_40", "_44"], temps=[], muts=[], tuples=[], base="_11", main=True)
        return (LOOKUP + HELPERS +
                "static inline __attribute__((always_inline))\n"
                "uint _98(thread spvUnsafeArray<uint, 16>& _1, thread spvUnsafeArray<uint, 16>& _2, const device _9& _10, uint gl_LocalInvocationIndex)\n"
                "{\n    uint _60 = gl_LocalInvocationIndex;\n" + self.block(helper, self.size // 2) + "    return _60;\n}\n\n"
                "[[mesh]] void main0(Mesh_t spvMesh, const device _9& _10 [[buffer(0)]], uint gl_LocalInvocationIndex [[thread_index_in_threadgroup]])\n"
                "{\n    spvUnsafeArray<uint, 16> _40 = spvUnsafeArray<uint, 16>({ 0u });\n"
                "    spvUnsafeArray<uint, 16> _44 = spvUnsafeArray<uint, 16>({ 0u });\n"
                "    for (uint _36 = 0u; _36 < 16u; _36++)\n    {\n"
                "        _40[_36] = (gl_LocalInvocationIndex * 2654435761u) ^ (_36 * 40503u);\n"
                "        _44[_36] = ((gl_LocalInvocationIndex >> 4u) * 97u) + (_36 * 13u) + _10._m0[_36];\n    }\n"
                "    ulong _11 = spvBase(_10);\n    uint _60 = 0u;\n" + self.block(main, self.size) + "    _40[15u] = _60;\n" + DUMP)


def program(seed, size=40):
    return Gen(seed, size).msl()
