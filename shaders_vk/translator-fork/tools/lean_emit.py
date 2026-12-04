import re

import lanes_cs
import lanes_in_thread

DESC_MEMO = False
LANE_ONCE = False
STORE_MERGE = False
REG_FORWARD = False
DEAD_WRITES = False
SELECT_FOLD = False
CONST_FOLD = False
EXPR_MEMO = False
REG_ONCE = False

WRITTEN = None
SEEN = None

ARRAYS = ("%sgpr", "%vgpr")
NAMED = frozenset(("%scc", "%vcc", "%vcc_hi", "%m0", "%active", "%x_it"))
CHAINS = ("OpAccessChain", "OpInBoundsAccessChain")
MERGES = ("OpSelectionMerge", "OpLoopMerge")
ENDS = frozenset(("OpReturn", "OpReturnValue", "OpKill", "OpUnreachable", "OpTerminateInvocation"))
DIVS = frozenset(("OpUDiv", "OpUMod", "OpSDiv", "OpSMod", "OpSRem"))
INPUTS = ("%local_id", "%local_index")
PURE = frozenset((
    "OpIAdd", "OpISub", "OpIMul", "OpUDiv", "OpUMod", "OpSDiv", "OpSMod", "OpSRem", "OpSNegate", "OpNot",
    "OpShiftLeftLogical", "OpShiftRightLogical", "OpShiftRightArithmetic",
    "OpBitwiseAnd", "OpBitwiseOr", "OpBitwiseXor", "OpBitFieldUExtract", "OpBitFieldSExtract", "OpBitFieldInsert",
    "OpBitCount", "OpBitReverse",
    "OpIEqual", "OpINotEqual", "OpULessThan", "OpULessThanEqual", "OpUGreaterThan", "OpUGreaterThanEqual",
    "OpSLessThan", "OpSLessThanEqual", "OpSGreaterThan", "OpSGreaterThanEqual",
    "OpLogicalAnd", "OpLogicalOr", "OpLogicalNot", "OpLogicalEqual", "OpLogicalNotEqual",
    "OpSelect", "OpUConvert", "OpSConvert", "OpBitcast", "OpCompositeExtract", "OpCompositeConstruct",
))
BIN = {
    "OpIAdd": lambda x, y: x + y,
    "OpISub": lambda x, y: x - y,
    "OpIMul": lambda x, y: x * y,
    "OpBitwiseAnd": lambda x, y: x & y,
    "OpBitwiseOr": lambda x, y: x | y,
    "OpBitwiseXor": lambda x, y: x ^ y,
    "OpShiftLeftLogical": lambda x, y: x << y if y < 32 else None,
    "OpShiftRightLogical": lambda x, y: x >> y if y < 32 else None,
    "OpUDiv": lambda x, y: x // y if y else None,
    "OpUMod": lambda x, y: x % y if y else None,
}
CMP = {
    "OpIEqual": lambda x, y: x == y,
    "OpINotEqual": lambda x, y: x != y,
    "OpULessThan": lambda x, y: x < y,
    "OpULessThanEqual": lambda x, y: x <= y,
    "OpUGreaterThan": lambda x, y: x > y,
    "OpUGreaterThanEqual": lambda x, y: x >= y,
}
BOOLS = {"%true": True, "%false": False}
FULL = 0xFFFFFFFF
WINDOW = 600

_REG = re.compile(r"%reg_([sv])(\d+)$")
_CU = re.compile(r"%c([0-9a-f]+)$")


def add_arguments(ap):
    ap.add_argument("--desc-memo", action="store_true",
                    help="translator-fork (tools/lean_emit.py): a buffer descriptor is decoded once per run of code "
                         "that leaves its SGPRs alone; later loads and stores through it reuse the decoded fields "
                         "and the bounds-check pieces")
    ap.add_argument("--lane-once", action="store_true",
                    help="translator-fork (tools/lean_emit.py): the lane index of a compute or mesh invocation and "
                         "everything computed from it alone are emitted once, in the entry block")
    ap.add_argument("--store-merge", action="store_true",
                    help="translator-fork (tools/lean_emit.py): accesses through one run-time V# share one gate and "
                         "one limit, so each dword costs one compare, and swizzled addresses share the index part; "
                         "includes the --desc-memo reuse")
    ap.add_argument("--reg-forward", action="store_true",
                    help="translator-fork (tools/lean_emit.py): a register read takes the value the same straight "
                         "run of code last wrote or read instead of loading it again")
    ap.add_argument("--dead-writes", action="store_true",
                    help="translator-fork (tools/lean_emit.py): a register write that is overwritten before any "
                         "read is dropped, with the values only it used")
    ap.add_argument("--select-fold", action="store_true",
                    help="translator-fork (tools/lean_emit.py): nested selects on one condition, selects of equal "
                         "values and bool-to-mask round trips collapse")
    ap.add_argument("--const-fold", action="store_true",
                    help="translator-fork (tools/lean_emit.py): integer and bool instructions on constants become "
                         "constants; additions of 0, shifts by 0 and masks of all ones disappear")
    ap.add_argument("--expr-memo", action="store_true",
                    help="translator-fork (tools/lean_emit.py): an integer or bool instruction repeated with the "
                         "same operands where the first still dominates is emitted once")
    ap.add_argument("--reg-once", action="store_true",
                    help="translator-fork (tools/lean_emit.py): a register that nothing writes after the prologue "
                         "is read once, in the entry block, with everything computed from such registers alone; "
                         "translates each shader twice")


def configure(a):
    global DESC_MEMO, LANE_ONCE, STORE_MERGE, REG_FORWARD, DEAD_WRITES, SELECT_FOLD, CONST_FOLD, EXPR_MEMO
    global REG_ONCE
    DESC_MEMO = bool(getattr(a, "desc_memo", False))
    LANE_ONCE = bool(getattr(a, "lane_once", False))
    STORE_MERGE = bool(getattr(a, "store_merge", False))
    REG_FORWARD = bool(getattr(a, "reg_forward", False))
    DEAD_WRITES = bool(getattr(a, "dead_writes", False))
    SELECT_FOLD = bool(getattr(a, "select_fold", False))
    CONST_FOLD = bool(getattr(a, "const_fold", False))
    EXPR_MEMO = bool(getattr(a, "expr_memo", False))
    REG_ONCE = bool(getattr(a, "reg_once", False))


def enabled():
    return (DESC_MEMO or LANE_ONCE or STORE_MERGE or REG_FORWARD or DEAD_WRITES or SELECT_FOLD or CONST_FOLD
            or EXPR_MEMO or REG_ONCE)


class Stale(Exception):
    pass


class Scope:
    __slots__ = ("merge", "loop", "mark", "snap", "stored", "targets")

    def __init__(self, merge, loop, mark, snap):
        self.merge, self.loop, self.mark, self.snap = merge, loop, mark, snap
        self.stored, self.targets = set(), ()


class Lean:
    def __init__(self, g, raw):
        self.g, self.raw = g, raw
        self.ren, self.defs, self.ty, self.pk, self.wildp = {}, {}, {}, {}, {}
        self.entry, self.fixed, self.hoisted, self.frozen, self.first = [], set(), {}, {}, None
        self.lane = self.index = self.native = None
        self.home, self.desc, self.count = None, 0, 0
        self.reset()

    def reset(self):
        self.memo, self.journal, self.mem, self.scopes = {}, [], {}, []
        self.lost, self.wait, self.last, self.snapped = False, None, None, False

    def live(self):
        if self.native is None:
            g = self.g
            self.native = bool(lanes_in_thread.wants_native(g.stage, g.wave64) or
                               lanes_cs.wants_native(g.stage, g.wave64))
        return not self.native

    def lanes(self):
        return LANE_ONCE and self.g.stage in ("cs", "ms") and self.live()

    def open(self):
        self.reset()
        self.home = self.g.body if self.live() else None
        self.count = len(self.g.body)

    def lose(self):
        self.reset()
        self.lost = True

    def split(self):
        if self.scopes:
            self.lose()
            return
        lost = self.lost
        self.reset()
        self.lost = lost
        self.count = len(self.g.body)

    def const(self, x):
        m = _CU.match(x)
        if m is None:
            return None
        v = int(m.group(1), 16)
        return v if self.g.consts.get(v) == x else None

    def settled(self, x):
        if x[0] != "%" or x in self.fixed or x in BOOLS:
            return True
        if self.const(x) is not None:
            return True
        return x.startswith("%cl") and x in self.g.lconsts.values()

    def slot(self, p):
        k = self.pk.get(p, 0)
        if k == 0:
            m = _REG.match(p)
            if p in NAMED:
                k = p
            elif m is not None:
                k = ("%vgpr" if m.group(1) == "v" else "%sgpr", int(m.group(2)))
            else:
                k = None
            self.pk[p] = k
        return k

    def op(self, x, name, typ=None):
        d = self.defs.get(x)
        if d is None or d[0] != name or (typ is not None and d[1] != typ):
            return None
        return d[2]

    def mark(self, k):
        if self.scopes:
            self.scopes[-1].stored.add(k)

    def forget(self, arr):
        for k in [k for k in self.mem if type(k) is tuple and k[0] == arr]:
            del self.mem[k]
        self.mark(arr)

    def escape(self, ops):
        for x in ops:
            if x in ARRAYS:
                self.forget(x)
            elif x in self.wildp:
                self.forget(self.wildp[x])
            elif x[0] == "%":
                k = self.slot(x)
                if k is not None:
                    self.mem.pop(k, None)
                    self.mark(k)

    def undo(self, n):
        journal, memo = self.journal, self.memo
        while len(journal) > n:
            memo.pop(journal.pop(), None)

    def label(self, name):
        sc = self.scopes
        at = next((i for i in range(len(sc) - 1, -1, -1) if sc[i].merge == name), None)
        self.snapped = False
        if at is not None:
            s = sc[at]
            stored = set().union(*(x.stored for x in sc[at:]))
            clean = at == len(sc) - 1 and not s.loop
            del sc[at:]
            self.undo(s.mark)
            if clean:
                self.mem = {k: v for k, v in s.snap.items()
                            if k not in stored and not (type(k) is tuple and k[0] in stored)}
            else:
                self.mem = {}
            if sc:
                sc[-1].stored |= stored
        elif sc:
            s = sc[-1]
            self.undo(s.mark)
            if name in s.targets:
                self.mem = dict(s.snap)
                self.snapped = True
            else:
                self.mem = {}
        else:
            last = self.last
            if not (last and last[0] == "OpBranch" and last[1] == name):
                self.undo(0)
            self.mem = {}

    def line(self, s):
        g = self.g
        t = s.split()
        same = True
        ren = self.ren
        if ren:
            for i, x in enumerate(t):
                r = ren.get(x)
                if r is not None:
                    t[i] = r
                    same = False
        if g.body is not self.home:
            self.raw(s if same else " ".join(t))
            return
        if len(g.body) != self.count:
            self.lose()
        if not self.lost:
            if len(t) > 2 and t[1] == "=":
                u = self.define(t)
                self.wait = None
                if u is None:
                    return
                if u is not t:
                    t, same = u, False
            else:
                self.effect(t)
            self.last = t
        self.raw(s if same else " ".join(t))
        self.count = len(g.body)

    def put(self, op, typ, *ops):
        r = self.g.tmp()
        t = self.define([r, "=", op, typ, *ops])
        if t is not None:
            self.raw(" ".join(t))
            self.count = len(self.g.body)
        return self.ren.get(r, r)

    def effect(self, t):
        op = t[0]
        if op in MERGES:
            loop = op == "OpLoopMerge"
            if loop and self.snapped:
                raise RuntimeError("lean_emit: a loop header that is a branch target of a selection")
            s = Scope(t[1], loop, len(self.journal), dict(self.mem))
            self.scopes.append(s)
            self.wait = None if loop else s
            return
        if op == "OpStore":
            p = t[1]
            k = self.slot(p)
            if k is not None:
                self.mem[k] = t[2]
                self.mark(k)
            elif p in self.wildp:
                self.forget(self.wildp[p])
            elif p in ARRAYS:
                self.forget(p)
            self.escape(t[2:3])
        elif op == "OpBranchConditional":
            if self.wait is not None and len(t) > 3:
                self.wait.targets = tuple(x for x in t[2:4] if x != self.wait.merge)
        elif op not in ("OpBranch", "OpSwitch"):
            self.escape(t[1:])
        self.wait = None

    def define(self, t):
        res, op = t[0], t[2]
        if op == "OpLabel":
            self.label(res)
            return t
        if len(t) < 4:
            return t
        typ = t[3]
        self.ty[res] = typ
        if op == "OpLoad":
            return self.load(t)
        if op in CHAINS and len(t) > 4 and t[4] in ARRAYS:
            n = self.const(t[5]) if len(t) == 6 else None
            if n is None:
                self.wildp[res] = t[4]
            else:
                self.pk[res] = (t[4], n)
            return t
        if op in PURE and not typ.startswith("%_ptr"):
            return self.pure(t)
        if op != "OpPhi":
            self.escape(t[4:])
        return t

    def load(self, t):
        if len(t) != 5:
            return t
        k = self.slot(t[4])
        if k is None:
            return t
        if WRITTEN is not None and type(k) is tuple and k not in WRITTEN and k[0] not in WRITTEN \
                and _REG.match(t[4]):
            r = self.frozen.get(k)
            if r is None:
                self.frozen[k] = t[0]
                self.fixed.add(t[0])
                self.entry.append(" ".join(t))
                if self.first is None:
                    self.first = self.entry[-1]
            else:
                self.ren[t[0]] = r
            return None
        v = self.mem.get(k)
        if v is None:
            self.mem[k] = t[0]
        elif REG_FORWARD or (self.desc and (DESC_MEMO or STORE_MERGE)):
            self.ren[t[0]] = v
            return None
        return t

    def pure(self, t):
        res = t[0]
        if CONST_FOLD or SELECT_FOLD or (STORE_MERGE and self.desc):
            r = self.fold(t)
            if isinstance(r, str):
                self.ren[res] = r
                return None
            if r is not None:
                t = r
        op, typ, ops = t[2], t[3], t[4:]
        self.defs[res] = (op, typ, ops)
        key = (op, typ, *ops)
        if ops and op not in DIVS and self.fixed and all(self.settled(x) for x in ops) \
                and any(x in self.fixed for x in ops):
            r = self.hoisted.get(key)
            if r is None:
                self.hoisted[key] = res
                self.fixed.add(res)
                self.entry.append(" ".join(t))
            else:
                self.ren[res] = r
            return None
        if EXPR_MEMO or (self.desc and (DESC_MEMO or STORE_MERGE)):
            r = self.memo.get(key)
            if r is not None:
                self.ren[res] = r
                return None
            self.memo[key] = res
            self.journal.append(key)
        return t

    def fold(self, t):
        r = None
        if CONST_FOLD:
            r = self.constant(t[2], t[3], t[4:])
        if r is None and SELECT_FOLD:
            r = self.select(t)
        if r is None and STORE_MERGE and self.desc:
            r = self.bounds(t)
            if r is None:
                r = self.spread(t)
        return r

    def constant(self, op, typ, a):
        g = self.g
        if op == "OpSelect":
            c = BOOLS.get(a[0])
            return None if c is None else a[1] if c else a[2]
        if typ == "%uint":
            v = [self.const(x) for x in a]
            f = BIN.get(op)
            if f is not None and len(a) == 2:
                x, y = v
                if x is not None and y is not None:
                    r = f(x, y)
                    return None if r is None else g.cu(r)
                return self.neutral(op, a, x, y)
            if op == "OpNot" and v[0] is not None:
                return g.cu(~v[0])
            if op == "OpBitFieldUExtract" and None not in v and v[1] + v[2] <= 32:
                return g.cu(v[0] >> v[1] & ((1 << v[2]) - 1))
            return None
        if typ != "%bool":
            return None
        f = CMP.get(op)
        if f is not None:
            x, y = self.const(a[0]), self.const(a[1])
            if x is None or y is None:
                return None
            return "%true" if f(x, y) else "%false"
        if op == "OpLogicalNot":
            c = BOOLS.get(a[0])
            return None if c is None else "%false" if c else "%true"
        if op in ("OpLogicalAnd", "OpLogicalOr"):
            both = op == "OpLogicalAnd"
            for x, y in ((a[0], a[1]), (a[1], a[0])):
                c = BOOLS.get(y)
                if c is not None:
                    return x if c == both else y
        return None

    def neutral(self, op, a, x, y):
        own = [self.ty.get(p) == "%uint" for p in a]
        if op in ("OpIAdd", "OpBitwiseOr", "OpBitwiseXor"):
            if y == 0 and own[0]:
                return a[0]
            if x == 0 and own[1]:
                return a[1]
        elif op in ("OpISub", "OpShiftLeftLogical", "OpShiftRightLogical"):
            if y == 0 and own[0]:
                return a[0]
            if x == 0 and op != "OpISub":
                return self.g.cu(0)
        elif op == "OpIMul":
            if 0 in (x, y):
                return self.g.cu(0)
            if y == 1 and own[0]:
                return a[0]
            if x == 1 and own[1]:
                return a[1]
        elif op == "OpBitwiseAnd":
            if 0 in (x, y):
                return self.g.cu(0)
            if y == FULL and own[0]:
                return a[0]
            if x == FULL and own[1]:
                return a[1]
        return None

    def select(self, t):
        op, typ, a = t[2], t[3], t[4:]
        if op == "OpSelect":
            c, x, y = a
            if x == y:
                return x
            flip = self.op(c, "OpLogicalNot")
            if flip is not None:
                c, x, y = flip[0], y, x
            dx, dy = self.op(x, "OpSelect", typ), self.op(y, "OpSelect", typ)
            nx = dx[1] if dx is not None and dx[0] == c else x
            ny = dy[2] if dy is not None and dy[0] == c else y
            if nx == ny:
                return nx
            if flip is None and nx == x and ny == y:
                return None
            return t[:4] + [c, nx, ny]
        if op in ("OpINotEqual", "OpIEqual") and typ == "%bool":
            if self.const(a[1]) != 0:
                return None
            d = self.op(a[0], "OpSelect", "%uint")
            if d is None:
                return None
            c, p, q = d[0], self.const(d[1]), self.const(d[2])
            if p is None or q is None or (p == 0) == (q == 0):
                return None
            if (p != 0) == (op == "OpINotEqual"):
                return c
            return t[:2] + ["OpLogicalNot", "%bool", c]
        if op == "OpLogicalNot":
            d = self.op(a[0], "OpLogicalNot")
            if d is not None:
                return d[0]
        return None

    def bounds(self, t):
        if t[2] != "OpSelect" or t[3] != "%bool":
            return None
        m3, e3, s3 = t[4:]
        d = self.op(s3, "OpSelect", "%bool")
        if d is None:
            return None
        m2, p2, s12 = d
        d = self.op(s12, "OpSelect", "%bool")
        if d is None:
            return None
        m1, p1, e0 = d
        md = None
        for m, n in ((m1, 1), (m2, 2), (m3, 3)):
            d = self.op(m, "OpIEqual")
            if d is None or self.const(d[1]) != n or (md is not None and d[0] != md):
                return None
            md = d[0]
        d = self.op(e0, "OpLogicalAnd")
        if d is None or d[0] != p1:
            return None
        ok0 = d[1]
        d = self.op(ok0, "OpULessThanEqual")
        if d is None:
            return None
        end0, st64 = d
        d = self.op(end0, "OpIAdd", "%ulong")
        if d is None:
            return None
        off64, size = d

        def swizzled(x):
            if x == e0:
                return p1
            q = self.op(x, "OpLogicalAnd")
            return q[0] if q is not None and q[1] == ok0 else None

        def linear(x):
            q = self.op(x, "OpULessThanEqual")
            if q is None:
                return None
            end, limit = q
            q = self.op(end, "OpIAdd", "%ulong")
            if q is None or q[1] != size:
                return None
            if q[0] == off64:
                return limit, None
            q = self.op(q[0], "OpIAdd", "%ulong")
            if q is None or q[0] != off64:
                return None
            return limit, q[1]

        sw3 = p3 = raw = None
        d = self.op(e3, "OpSelect", "%bool")
        if d is not None:
            sw3, p3, raw = d[0], swizzled(d[1]), linear(d[2])
            if p3 is None or raw is None:
                return None
        else:
            p3 = swizzled(e3)
            if p3 is None:
                raw = linear(e3)
                if raw is None:
                    return None
        key = ("bounds", md, p1, p2, st64, sw3, p3, raw)
        if key not in self.memo:
            self.memo[key] = True
            self.journal.append(key)
            return None
        g = self.g
        inner = self.put("OpSelect", "%bool", m2, p2, p1)
        if raw is None:
            gate3 = p3
        elif p3 is None:
            gate3 = "%true"
        else:
            gate3 = self.put("OpSelect", "%bool", sw3, p3, "%true")
        gate = self.put("OpSelect", "%bool", m3, gate3, inner)
        limit, start = st64, off64
        if raw is not None:
            if p3 is None:
                pick = m3
            else:
                pick = self.put("OpLogicalAnd", "%bool", m3, self.put("OpLogicalNot", "%bool", sw3))
            limit = self.put("OpSelect", "%ulong", pick, raw[0], st64)
            if raw[1] is not None:
                start = self.put("OpIAdd", "%ulong", off64, self.put("OpSelect", "%ulong", pick, raw[1], g.cl(0)))
        free = self.put("OpLogicalOr", "%bool", m1, m2)
        limit = self.put("OpSelect", "%ulong", free, g.cl(0xFFFFFFFFFFFFFFFF), limit)
        end = self.put("OpIAdd", "%ulong", start, size)
        ok = self.put("OpULessThanEqual", "%bool", end, limit)
        return t[:2] + ["OpLogicalAnd", "%bool", gate, ok]

    def spread(self, t):
        if t[2] != "OpIAdd" or t[3] != "%uint":
            return None
        im, low = t[4:]
        d = self.op(im, "OpIAdd", "%uint")
        if d is None:
            return None
        sh, l4 = d
        d = self.op(sh, "OpShiftLeftLogical", "%uint")
        if d is None:
            return None
        inner, by = d
        d = self.op(inner, "OpIAdd", "%uint")
        if d is None:
            return None
        ms, high = d
        if self.op(ms, "OpIMul", "%uint") is None or self.op(l4, "OpShiftLeftLogical", "%uint") is None:
            return None
        key = ("spread", ms, by, l4)
        if key not in self.memo:
            self.memo[key] = True
            self.journal.append(key)
            return None
        index = self.put("OpIAdd", "%uint", self.put("OpShiftLeftLogical", "%uint", ms, by), l4)
        offset = self.put("OpIAdd", "%uint", self.put("OpShiftLeftLogical", "%uint", high, by), low)
        return t[:4] + [index, offset]

    def writes(self, text, marker):
        out, name, labels, armed = set(), None, 0, False
        chains, wild = {}, {}

        def held(x):
            if x in ARRAYS:
                return x
            if x in wild:
                return wild[x]
            k = chains.get(x) or self.slot(x)
            return k if type(k) is tuple else None

        for l in text.split("\n"):
            t = l.split()
            if not t:
                continue
            if len(t) > 2 and t[2] == "OpFunction":
                name, labels, armed = t[0], 0, False
                continue
            if name is None:
                continue
            if t[0] == "OpFunctionEnd":
                name = None
                continue
            if name != "%main":
                if any(held(x) is not None for x in t if x[0] == "%"):
                    return None
                continue
            if len(t) > 2 and t[1] == "=":
                if t[2] == "OpLabel":
                    labels += 1
                    armed = armed or labels > 1
                    continue
                if t[2] in CHAINS and len(t) > 4 and t[4] in ARRAYS:
                    n = self.const(t[5]) if len(t) == 6 else None
                    if n is None:
                        wild[t[0]] = t[4]
                    else:
                        chains[t[0]] = (t[4], n)
                    continue
                if t[2] == "OpLoad":
                    if marker is not None and not armed and l.strip() == marker:
                        armed = True
                    continue
                ops = t[4:]
            else:
                ops = t[1:]
            if armed:
                out.update(k for k in map(held, (x for x in ops if x[0] == "%")) if k is not None)
        return out if armed else None

    def close(self):
        g = self.g
        body, ren = g.body, self.ren
        if ren:
            for i, l in enumerate(body):
                t = l.split()
                u = [ren.get(x, x) for x in t]
                if u != t:
                    body[i] = l[:len(l) - len(l.lstrip())] + " ".join(u)
        sweep = DEAD_WRITES or SELECT_FOLD or CONST_FOLD or STORE_MERGE
        if not sweep:
            return
        lines = [l.split() for l in body]
        keep = [True] * len(lines)
        if DEAD_WRITES:
            self.dead_stores(lines, keep)
        self.dead_values(lines, keep)
        if all(keep):
            return
        marks = getattr(g, "x_marks", None)
        if marks:
            before = [0]
            for k in keep:
                before.append(before[-1] + k)
            g.x_marks[:] = [(before[i], seg) for i, seg in marks]
        body[:] = [l for l, k in zip(body, keep) if k]

    def reads(self, ops, k, arr):
        for x in ops:
            if x[0] != "%":
                continue
            if x == arr or self.slot(x) == k or (arr is not None and self.wildp.get(x) == arr):
                return True
        return False

    def dead_stores(self, lines, keep):
        for t in lines:
            if len(t) > 5 and t[1] == "=" and t[2] in CHAINS and t[4] in ARRAYS \
                    and not self.pk.get(t[0]) and t[0] not in self.wildp:
                n = self.const(t[5]) if len(t) == 6 else None
                if n is None:
                    self.wildp[t[0]] = t[4]
                else:
                    self.pk[t[0]] = (t[4], n)
        cuts = [0] + [i for i, _ in getattr(self.g, "x_marks", None) or ()] + [len(lines)]
        for a, b in zip(cuts, cuts[1:]):
            where, heads, cur = {}, set(), None
            for i in range(a, b):
                t = lines[i]
                if len(t) == 3 and t[2] == "OpLabel":
                    cur = t[0]
                    where[cur] = i
                elif t and t[0] == "OpLoopMerge" and cur is not None:
                    heads.add(cur)
            for i in range(a, b):
                t = lines[i]
                if len(t) == 3 and t[0] == "OpStore":
                    k = self.slot(t[1])
                    if k is not None and self.overwritten(lines, i, b, k, where, heads):
                        keep[i] = False

    def overwritten(self, lines, i, b, k, where, heads):
        arr = k[0] if type(k) is tuple else None
        stack, far = [], i
        for j in range(i + 1, min(b, i + WINDOW)):
            t = lines[j]
            if not t:
                continue
            if len(t) > 2 and t[1] == "=":
                op = t[2]
                if op == "OpLabel":
                    if stack:
                        if stack[-1] == t[0]:
                            stack.pop()
                    elif t[0] not in heads:
                        return False
                elif not (op in CHAINS and len(t) > 4 and t[4] in ARRAYS) and self.reads(t[4:], k, arr):
                    return False
                continue
            op = t[0]
            if op == "OpStore":
                if not stack and len(t) == 3 and self.slot(t[1]) == k:
                    return far < j
                if self.reads(t[2:], k, arr):
                    return False
            elif op in MERGES:
                stack.append(t[1])
            elif op in ("OpBranch", "OpBranchConditional", "OpSwitch"):
                to = t[1:2] if op == "OpBranch" else t[2:4] if op == "OpBranchConditional" else t[2:3] + t[4::2]
                for x in to:
                    p = where.get(x)
                    if p is None or p <= i:
                        return False
                    far = max(far, p)
            elif op in ENDS or self.reads(t[1:], k, arr):
                return False
        return False

    def idle(self, t):
        op = t[2]
        if op in PURE:
            return not t[3].startswith("%_ptr")
        if op == "OpLoad":
            return len(t) == 5 and (t[4] in INPUTS or self.slot(t[4]) is not None)
        return op in CHAINS

    def dead_values(self, lines, keep):
        uses = {}
        for t, k in zip(lines, keep):
            if k:
                for x in (t[3:] if len(t) > 2 and t[1] == "=" else t[1:]):
                    if x[0] == "%":
                        uses[x] = uses.get(x, 0) + 1
        for i in range(len(lines) - 1, -1, -1):
            t = lines[i]
            if keep[i] and len(t) > 3 and t[1] == "=" and not uses.get(t[0]) and self.idle(t):
                keep[i] = False
                for x in t[3:]:
                    if x[0] == "%":
                        uses[x] -= 1

    def capture(self, make):
        g = self.g
        saved, g.body = g.body, []
        try:
            r = make()
        finally:
            lines, g.body = g.body, saved
        for l in lines:
            t = l.split()
            if len(t) > 3 and t[1] == "=":
                self.fixed.add(t[0])
                self.ty[t[0]] = t[3]
                if t[2] in PURE:
                    self.defs[t[0]] = (t[2], t[3], t[4:])
                    self.hoisted.setdefault((t[2], t[3], *t[4:]), t[0])
            self.entry.append(l.strip())
        return r


def install(g):
    g.lean = None
    if not enabled():
        return
    st = g.lean = Lean(g, g.emit)
    g.emit = st.line
    address, host, lane, index, split = g.buffer_address, g.host_addr, g.wave_lane, g.local_index, g.x_split

    def buffer_address(*a, **kw):
        st.desc += 1
        try:
            return address(*a, **kw)
        finally:
            st.desc -= 1

    def host_addr(*a, **kw):
        st.desc += 1
        try:
            return host(*a, **kw)
        finally:
            st.desc -= 1

    def wave_lane():
        if not st.lanes():
            return lane()
        if st.lane is None:
            st.lane = st.capture(lane)
        return st.lane

    def local_index():
        if not st.lanes():
            return index()
        if st.index is None:
            st.index = st.capture(index)
        return st.index

    def x_split():
        split()
        if g.body is st.home:
            st.split()

    g.buffer_address, g.host_addr, g.wave_lane, g.local_index, g.x_split = \
        buffer_address, host_addr, wave_lane, local_index, x_split


def begin(g):
    st = getattr(g, "lean", None)
    if st is not None:
        st.open()


def finish(g):
    st = getattr(g, "lean", None)
    if st is not None and st.home is not None and g.body is st.home:
        st.close()
        st.home = None


def entry(g):
    st = getattr(g, "lean", None)
    return list(st.entry) if st is not None else []


def survey(g, text):
    global SEEN
    st = getattr(g, "lean", None)
    if st is None or not REG_ONCE:
        return
    if WRITTEN is None:
        SEEN = st.writes(text, None)
    elif st.frozen:
        out = st.writes(text, st.first)
        if out is None or any(k in out or k[0] in out for k in st.frozen):
            raise Stale(text)


def twice(translate, path):
    global WRITTEN, SEEN
    WRITTEN = SEEN = None
    text = translate(path)
    if not REG_ONCE or SEEN is None:
        return text
    WRITTEN = SEEN
    try:
        return translate(path)
    except Stale:
        return text
    finally:
        WRITTEN = None
