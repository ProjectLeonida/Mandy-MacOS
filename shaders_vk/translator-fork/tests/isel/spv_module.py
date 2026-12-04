import struct

from spv_interp import Interp, Undefined, TYPES


class Ptr:
    __slots__ = ("cell", "path")

    def __init__(self, cell, path):
        self.cell = cell
        self.path = path

    def get(self):
        x = self.cell[0]
        for i in self.path:
            x = x[i]
        return x

    def set(self, val):
        x = self.cell
        p = [0] + list(self.path)
        for i in p[:-1]:
            x = x[i]
        x[p[-1]] = val


class Module:
    def __init__(self, text):
        self.types = {}
        self.consts = {}
        self.gvars = {}
        self.funcs = {}
        self.ctype = {}
        cur = None
        for line in text.splitlines():
            t = line.split()
            if not t or t[0].startswith(";"):
                continue
            if cur is not None:
                cur.append(t)
                if t[0] == "OpFunctionEnd":
                    cur = None
                continue
            if len(t) > 2 and t[2] == "OpFunction":
                cur = [t]
                self.funcs[t[0]] = cur
                continue
            if len(t) < 3 or t[1] != "=":
                continue
            res, op, a = t[0], t[2], t[3:]
            if op.startswith("OpType"):
                self.types[res] = (op, a)
            elif op == "OpConstant":
                self.ctype[res] = a[0]
                self.consts[res] = self.lit(a[0], a[1:])
            elif op == "OpConstantTrue":
                self.consts[res] = True
            elif op == "OpConstantFalse":
                self.consts[res] = False
            elif op == "OpConstantNull":
                self.consts[res] = self.null(a[0])
            elif op == "OpConstantComposite":
                self.consts[res] = [self.consts[x] for x in a[1:]]
            elif op == "OpVariable":
                self.gvars[res] = (a[0], a[1])

    def lit(self, ty, words):
        op, a = self.types[ty]
        if op == "OpTypeFloat":
            w = float(words[0]) if not words[0].startswith("0x") else float.fromhex(words[0])
            if a[0] == "64":
                return struct.unpack("<Q", struct.pack("<d", w))[0]
            return struct.unpack("<I", struct.pack("<f", w))[0]
        v = int(words[0], 0)
        return v & ((1 << int(a[0])) - 1)

    def null(self, ty):
        op, a = self.types[ty]
        if op in ("OpTypeInt", "OpTypeFloat"):
            return 0
        if op == "OpTypeBool":
            return False
        if op == "OpTypeArray":
            return [self.null(a[0]) for _ in range(self.consts[a[1]])]
        if op in ("OpTypeVector",):
            return [self.null(a[0]) for _ in range(int(a[1]))]
        if op == "OpTypeStruct":
            return [self.null(x) for x in a]
        raise NotImplementedError(op)

    def pointee(self, pty):
        op, a = self.types[pty]
        return a[1]


class Runner(Interp):
    def __init__(self, mod, inputs, push, lds=None):
        self.mod = mod
        super().__init__({}, None, None, strict_nan=False)
        self.c = dict(mod.consts)
        self.cells = {}
        for name, (pty, sc) in mod.gvars.items():
            ty = mod.pointee(pty)
            if sc == "Input":
                self.cells[name] = [inputs[name]]
            elif sc == "PushConstant":
                self.cells[name] = [push]
            elif sc == "Workgroup":
                self.cells[name] = [lds if lds is not None else mod.null(ty)]
            else:
                self.cells[name] = [mod.null(ty)]
        self.types = {}
        self.vals = {}

    def scalar_type(self, ty):
        op, a = self.mod.types.get(ty, (None, None))
        if op == "OpTypeInt":
            return ("s" if a[1] == "1" else "u", int(a[0]))
        if op == "OpTypeFloat":
            return ("f", int(a[0]))
        if op == "OpTypeBool":
            return ("b", 1)
        return None

    def call(self, fname, args):
        f = self.mod.funcs[fname]
        vals = dict(self.c)
        for k, cell in self.cells.items():
            vals[k] = Ptr(cell, ())
        params = [t[0] for t in f if len(t) > 2 and t[2] == "OpFunctionParameter"]
        for p, v in zip(params, args):
            vals[p] = v
        body = [t for t in f if not (len(t) > 2 and t[2] in ("OpFunction", "OpFunctionParameter"))
                and t[0] != "OpFunctionEnd"]
        labels = {}
        for i, t in enumerate(body):
            if len(t) > 2 and t[2] == "OpLabel":
                labels[t[0]] = i
        saved = self.vals
        self.vals = vals
        pc, prev, cur, steps = 0, None, None, 0
        ret = None
        while True:
            steps += 1
            if steps > 2_000_000:
                raise Undefined("too many steps")
            t = body[pc]
            pc += 1
            o = t[0]
            if o == "OpStore":
                self.vals[t[1]].set(self.vals[t[2]])
                continue
            if o == "OpBranch":
                prev, pc = cur, labels[t[1]]
                continue
            if o == "OpBranchConditional":
                prev, pc = cur, labels[t[2] if self.vals[t[1]] else t[3]]
                continue
            if o in ("OpSelectionMerge", "OpLoopMerge", "OpControlBarrier", "OpMemoryBarrier"):
                continue
            if o == "OpSwitch":
                sel = self.vals[t[1]]
                tgt = t[2]
                for i in range(3, len(t), 2):
                    if int(t[i], 0) == sel:
                        tgt = t[i + 1]
                        break
                prev, pc = cur, labels[tgt]
                continue
            if o == "OpReturn":
                break
            if o == "OpReturnValue":
                ret = self.vals[t[1]]
                break
            if o == "OpUnreachable":
                raise Undefined("unreachable")
            res, op, ty, a = t[0], t[2], t[3] if len(t) > 3 else None, t[4:]
            if op == "OpLabel":
                prev, cur = cur, res
                continue
            if op == "OpPhi":
                pending = {}
                j = pc - 1
                while True:
                    tt = body[j]
                    if not (len(tt) > 2 and tt[2] == "OpPhi"):
                        break
                    for i in range(4, len(tt), 2):
                        if tt[i + 1] == prev:
                            pending[tt[0]] = self.vals[tt[i]]
                    self.types[tt[0]] = tt[3]
                    j += 1
                self.vals.update(pending)
                pc = j
                continue
            if op == "OpVariable":
                cell = [self.vals[a[1]] if len(a) > 1 else self.mod.null(self.mod.pointee(ty))]
                cell[0] = self.copy(cell[0])
                self.vals[res] = Ptr(cell, ())
                continue
            if op == "OpAccessChain":
                base = self.vals[a[0]]
                self.vals[res] = Ptr(base.cell, base.path + tuple(self.vals[x] for x in a[1:]))
                continue
            if op == "OpLoad":
                self.vals[res] = self.copy(self.vals[a[0]].get())
                self.types[res] = ty
                continue
            if op == "OpFunctionCall":
                r = self.call(a[0], [self.vals[x] for x in a[1:]])
                self.vals = vals
                self.vals[res] = r
                self.types[res] = ty
                continue
            if op.startswith("OpAtomic"):
                self.vals[res] = self.atomic(op, ty, a)
                continue
            if op == "OpCompositeExtract" and isinstance(self.vals[a[0]], list):
                x = self.vals[a[0]]
                for i in a[1:]:
                    x = x[int(i)]
                self.vals[res] = x
                self.types[res] = ty
                continue
            self.vals[res] = self.op(op, self.norm(ty), a)
            self.types[res] = self.norm(ty)
        self.vals = saved
        return ret

    def atomic(self, op, ty, a):
        p = self.vals[a[0]]
        old = p.get()
        if op == "OpAtomicLoad":
            return old
        if op == "OpAtomicStore":
            p.set(self.vals[a[3]])
            return None
        if op == "OpAtomicCompareExchange":
            val, cmp = self.vals[a[4]], self.vals[a[5]]
            if old == cmp:
                p.set(val)
            return old
        v = self.vals[a[3]]
        new = {"OpAtomicIAdd": lambda: (old + v) & 0xFFFFFFFF, "OpAtomicISub": lambda: (old - v) & 0xFFFFFFFF,
               "OpAtomicOr": lambda: old | v, "OpAtomicAnd": lambda: old & v, "OpAtomicXor": lambda: old ^ v,
               "OpAtomicExchange": lambda: v, "OpAtomicUMax": lambda: max(old, v),
               "OpAtomicUMin": lambda: min(old, v)}[op]()
        p.set(new)
        return old

    def copy(self, x):
        if isinstance(x, list):
            return [self.copy(y) for y in x]
        return x

    def norm(self, ty):
        st = self.scalar_type(ty)
        if st is None:
            return ty
        for k, v in TYPES.items():
            if v == st:
                return k
        return ty


def run_main(text, inputs, push, lds):
    mod = Module(text)
    r = Runner(mod, inputs, push, lds)
    r.call("%main", [])
    return r.cells
