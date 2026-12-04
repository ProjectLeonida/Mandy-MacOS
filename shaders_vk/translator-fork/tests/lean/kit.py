import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tools"))

import lean_emit  # noqa: E402

FLAGS = ("DESC_MEMO", "LANE_ONCE", "STORE_MERGE", "REG_FORWARD", "DEAD_WRITES", "SELECT_FOLD", "CONST_FOLD",
         "EXPR_MEMO", "REG_ONCE")
BITS = {"%uint": 32, "%ulong": 64}
TWO = {
    "OpIAdd": lambda x, y: x + y, "OpISub": lambda x, y: x - y, "OpIMul": lambda x, y: x * y,
    "OpBitwiseAnd": lambda x, y: x & y, "OpBitwiseOr": lambda x, y: x | y, "OpBitwiseXor": lambda x, y: x ^ y,
    "OpShiftLeftLogical": lambda x, y: x << y, "OpShiftRightLogical": lambda x, y: x >> y,
    "OpIEqual": lambda x, y: x == y, "OpINotEqual": lambda x, y: x != y,
    "OpULessThan": lambda x, y: x < y, "OpULessThanEqual": lambda x, y: x <= y,
    "OpUGreaterThan": lambda x, y: x > y, "OpUGreaterThanEqual": lambda x, y: x >= y,
    "OpLogicalAnd": lambda x, y: x and y, "OpLogicalOr": lambda x, y: x or y,
    "OpUMod": lambda x, y: x % y if y else 0,
}


class Stub:
    def __init__(self):
        self.body, self.n, self.consts, self.lconsts, self.x_marks = [], 0, {}, {}, []
        self.stage, self.wave64 = "cs", True

    def tmp(self):
        self.n += 1
        return f"%t{self.n}"

    def cu(self, v):
        v &= 0xFFFFFFFF
        return self.consts.setdefault(v, f"%c{v:x}")

    def cl(self, v):
        v &= 0xFFFFFFFFFFFFFFFF
        return self.lconsts.setdefault(v, f"%cl{v:x}")

    def emit(self, s):
        self.body.append("         " + s)

    def put(self, op, typ, *ops):
        r = self.tmp()
        self.emit(f"{r} = {op} {typ} " + " ".join(ops))
        return r

    def load(self, p, typ="%uint"):
        return self.put("OpLoad", typ, p)

    def local_index(self):
        lid = self.load("%local_id", "%v3uint")
        x, y = (self.put("OpCompositeExtract", "%uint", lid, str(i)) for i in range(2))
        return self.put("OpIAdd", "%uint", x, self.put("OpIMul", "%uint", y, self.cu(8)))

    def wave_lane(self):
        return self.put("OpBitwiseAnd", "%uint", self.local_index(), self.cu(63))

    def buffer_address(self, make):
        return make()

    def host_addr(self, make):
        return make()

    def x_split(self):
        self.emit("OpStore %pc %c0")
        self.x_marks.append((len(self.body), len(self.x_marks)))


def build(prog, **on):
    for name in FLAGS:
        setattr(lean_emit, name, bool(on.get(name.lower())))
    g = Stub()
    lean_emit.install(g)
    lean_emit.begin(g)
    prog(g)
    lean_emit.finish(g)
    return g


def text(g):
    return lean_emit.entry(g) + [l.strip() for l in g.body]


def count(g, part=""):
    return sum(part in l for l in text(g))


def run(g, mem, lid=(0, 0, 0)):
    lines = [l.split() for l in text(g)]
    at = {t[0]: i for i, t in enumerate(lines) if t[-1] == "OpLabel"}
    consts = {v: k for k, v in g.consts.items()}
    consts.update({v: k for k, v in g.lconsts.items()})
    consts.update({"%true": True, "%false": False})
    vals, mem, pc, prev, here, steps = {}, dict(mem), 0, None, None, 0

    def val(x):
        return consts[x] if x in consts else vals[x]

    while pc < len(lines):
        t = lines[pc]
        pc += 1
        steps += 1
        assert steps < 100000
        if t[0] == "OpStore":
            mem[vals.get(t[1], t[1])] = val(t[2])
        elif t[0] == "OpBranch":
            prev, pc = here, at[t[1]]
        elif t[0] == "OpBranchConditional":
            prev, pc = here, at[t[2] if val(t[1]) else t[3]]
        elif len(t) > 2 and t[1] == "=":
            op, typ, a = t[2], t[3] if len(t) > 3 else None, t[4:]
            if op == "OpLabel":
                here = t[0]
                continue
            if op == "OpAccessChain":
                vals[t[0]] = "%reg_" + a[0][1] + str(val(a[1]) & 15)
                continue
            if op == "OpLoad":
                r = lid if a[0] == "%local_id" else mem.get(vals.get(a[0], a[0]), False if typ == "%bool" else 0)
            elif op == "OpCompositeExtract":
                r = val(a[0])[int(a[1])]
            elif op == "OpPhi":
                r = val(a[a.index(prev) - 1])
            elif op == "OpSelect":
                r = val(a[1]) if val(a[0]) else val(a[2])
            elif op == "OpLogicalNot":
                r = not val(a[0])
            elif op == "OpUConvert":
                r = val(a[0])
            elif op == "OpBitFieldUExtract":
                r = val(a[0]) >> val(a[1]) & ((1 << val(a[2])) - 1)
            else:
                r = TWO[op](val(a[0]), val(a[1]))
            vals[t[0]] = r & ((1 << BITS[typ]) - 1) if typ in BITS else r
    return mem


def same(prog, cases, lids=((0, 0, 0),), **on):
    plain, lean = build(prog), build(prog, **on)
    for mem in cases:
        for lid in lids:
            want, got = run(plain, mem, lid), run(lean, mem, lid)
            assert want == got, (mem, lid, {k: (want.get(k), got.get(k)) for k in want if want.get(k) != got.get(k)})
    return plain, lean


def cases(names, n=200, seed=1, small=()):
    rnd = random.Random(seed)
    out = []
    for _ in range(n):
        mem = {}
        for p in names:
            mem[p] = rnd.randrange(8) if p in small or rnd.random() < 0.3 else rnd.getrandbits(32)
        out.append(mem)
    return out
