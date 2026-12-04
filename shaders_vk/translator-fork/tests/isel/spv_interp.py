import math
import struct
from fractions import Fraction


class Undefined(Exception):
    pass


TYPES = {
    "%uint": ("u", 32), "%int": ("s", 32), "%float": ("f", 32), "%bool": ("b", 1),
    "%ulong": ("u", 64), "%long": ("s", 64), "%double": ("f", 64), "%ushort": ("u", 16),
    "%short": ("s", 16), "%half": ("f", 16),
}
VEC = {"%v2uint": ("%uint", 2), "%v2uint_d": ("%uint", 2), "%v3uint": ("%uint", 3), "%v4uint": ("%uint", 4),
       "%v2int": ("%int", 2), "%v2float": ("%float", 2), "%v3float": ("%float", 3), "%v4float": ("%float", 4),
       "%umul": ("%uint", 2), "%smul": ("%int", 2), "%v4uint_bal": ("%uint", 4)}

NAMED = {"%true": True, "%false": False, "%f0": 0, "%f1": 0x3F800000, "%fhalf_g": 0x3F000000,
         "%c64_32": 32}


def f2b(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def b2f(u):
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def d2b(x):
    return struct.unpack("<Q", struct.pack("<d", x))[0]


def b2d(u):
    return struct.unpack("<d", struct.pack("<Q", u & 0xFFFFFFFFFFFFFFFF))[0]


def is_nan32(u):
    return (u >> 23) & 0xFF == 0xFF and u & 0x7FFFFF


def to_f32_bits(x):
    if isinstance(x, Fraction):
        return round_frac32(x)
    if math.isnan(x):
        return 0x7FC00000
    try:
        return f2b(x)
    except OverflowError:
        return 0x7F800000 if x > 0 else 0xFF800000


def round_frac32(q, sign_zero=0):
    if q == 0:
        return sign_zero
    s = 0x80000000 if q < 0 else 0
    q = abs(q)
    e = q.numerator.bit_length() - q.denominator.bit_length()
    if Fraction(2) ** e > q:
        e -= 1
    e = max(e, -126)
    m = q / Fraction(2) ** (e - 23)
    n = math.floor(m)
    r = m - n
    if r > Fraction(1, 2) or (r == Fraction(1, 2) and n & 1):
        n += 1
    if n >= 1 << 24:
        n >>= 1
        e += 1
    if e > 127:
        return s | 0x7F800000
    if n < 1 << 23:
        return s | n
    return s | ((e + 127) << 23) | (n & 0x7FFFFF)


def frac_of(u):
    e = (u >> 23) & 0xFF
    m = u & 0x7FFFFF
    if e == 0:
        v = Fraction(m, 1 << 149)
    else:
        v = Fraction(m | 0x800000) * Fraction(2) ** (e - 150)
    return -v if u >> 31 else v


class Interp:
    def __init__(self, consts, lconsts=None, extra=None, strict_nan=True):
        self.c = {}
        for v, n in consts.items():
            self.c[n] = v
        for v, n in (lconsts or {}).items():
            self.c[n] = v
        self.c.update(NAMED)
        self.c.update(extra or {})
        self.strict_nan = strict_nan

    def run(self, lines, regs):
        self.regs = regs
        self.vals = dict(self.c)
        self.types = {}
        ins = []
        labels = {}
        for l in lines:
            t = l.split()
            if not t:
                continue
            if len(t) >= 3 and t[1] == "=" and t[2] == "OpLabel":
                labels[t[0]] = len(ins)
            ins.append(t)
        pc = 0
        prev = cur = "%entry"
        steps = 0
        while pc < len(ins):
            steps += 1
            if steps > 100000:
                raise Undefined("loop")
            t = ins[pc]
            pc += 1
            if t[0] == "OpStore":
                self.store(t[1], self.v(t[2]))
                continue
            if t[0] == "OpBranch":
                prev, pc = cur, labels[t[1]]
                continue
            if t[0] == "OpBranchConditional":
                prev, pc = cur, labels[t[2] if self.v(t[1]) else t[3]]
                continue
            if t[0] in ("OpSelectionMerge", "OpLoopMerge"):
                continue
            if t[0] in ("OpReturn",):
                break
            if t[0] == "OpSwitch":
                sel = self.v(t[1])
                tgt = t[2]
                for i in range(3, len(t), 2):
                    if int(t[i]) == sel:
                        tgt = t[i + 1]
                prev, pc = cur, labels[tgt]
                continue
            res, op, ty, args = t[0], t[2], t[3] if len(t) > 3 else None, t[4:]
            if op == "OpLabel":
                prev, cur = cur, res
                continue
            if op == "OpPhi":
                for i in range(0, len(args), 2):
                    if args[i + 1] == prev:
                        self.vals[res] = self.v(args[i])
                        break
                else:
                    raise Undefined(f"phi without {prev}")
                self.types[res] = ty
                continue
            self.vals[res] = self.op(op, ty, args)
            self.types[res] = ty
        return self.regs

    def v(self, n):
        if n not in self.vals:
            raise KeyError(f"no value for {n}")
        return self.vals[n]

    def ptr(self, p):
        if p.startswith("%reg_v"):
            return ("v", int(p[6:]))
        if p.startswith("%reg_s"):
            return ("s", int(p[6:]))
        return ("n", p)

    def load(self, p):
        k = self.ptr(p)
        return self.regs.get(k, 0)

    def store(self, p, val):
        self.regs[self.ptr(p)] = val

    def op(self, op, ty, a):
        V = self.v
        kind, w = TYPES.get(ty, (None, None))
        m = (1 << w) - 1 if w else None
        if op == "OpLoad":
            return self.load(a[0])
        if op == "OpCopyObject":
            return V(a[0])
        if op == "OpBitcast":
            return V(a[0])
        if op == "OpSelect":
            return V(a[1]) if V(a[0]) else V(a[2])
        if op in ("OpIAdd", "OpISub", "OpIMul", "OpBitwiseAnd", "OpBitwiseOr", "OpBitwiseXor"):
            x, y = V(a[0]), V(a[1])
            r = {"OpIAdd": x + y, "OpISub": x - y, "OpIMul": x * y, "OpBitwiseAnd": x & y,
                 "OpBitwiseOr": x | y, "OpBitwiseXor": x ^ y}[op]
            return r & m
        if op == "OpNot":
            return ~V(a[0]) & m
        if op == "OpSNegate":
            return -V(a[0]) & m
        if op in ("OpShiftLeftLogical", "OpShiftRightLogical", "OpShiftRightArithmetic"):
            x, s = V(a[0]), V(a[1])
            if s >= w:
                raise Undefined(f"{op} by {s}")
            if op == "OpShiftLeftLogical":
                return (x << s) & m
            if op == "OpShiftRightLogical":
                return x >> s
            return (sx(x, w) >> s) & m
        if op in ("OpBitFieldUExtract", "OpBitFieldSExtract"):
            x, o, c = V(a[0]), V(a[1]), V(a[2])
            if o + c > w:
                raise Undefined(f"{op} {o} {c}")
            r = (x >> o) & ((1 << c) - 1)
            if op == "OpBitFieldSExtract" and c:
                r = sx(r, c) & m
            return r
        if op == "OpBitFieldInsert":
            b, ins, o, c = V(a[0]), V(a[1]), V(a[2]), V(a[3])
            if o + c > w:
                raise Undefined(f"{op} {o} {c}")
            fm = ((1 << c) - 1) << o
            return (b & ~fm | (ins << o) & fm) & m
        if op == "OpBitCount":
            return bin(V(a[0])).count("1")
        if op == "OpBitReverse":
            return int(format(V(a[0]), f"0{w}b")[::-1], 2)
        if op in ("OpUDiv", "OpUMod", "OpSDiv", "OpSRem", "OpSMod"):
            x, y = V(a[0]), V(a[1])
            if y == 0:
                raise Undefined(f"{op} by 0")
            if op == "OpUDiv":
                return x // y
            if op == "OpUMod":
                return x % y
            xs, ys = sx(x, w), sx(y, w)
            if op == "OpSDiv":
                if xs == -(1 << (w - 1)) and ys == -1:
                    raise Undefined("sdiv overflow")
                q = abs(xs) // abs(ys)
                return (q if (xs < 0) == (ys < 0) else -q) & m
            r = abs(xs) % abs(ys)
            if op == "OpSRem":
                return (-r if xs < 0 else r) & m
            r = xs - ys * math.floor(Fraction(xs, ys))
            return r & m
        if op in ("OpIEqual", "OpINotEqual", "OpULessThan", "OpULessThanEqual", "OpUGreaterThan",
                  "OpUGreaterThanEqual"):
            x, y = V(a[0]), V(a[1])
            return {"OpIEqual": x == y, "OpINotEqual": x != y, "OpULessThan": x < y, "OpULessThanEqual": x <= y,
                    "OpUGreaterThan": x > y, "OpUGreaterThanEqual": x >= y}[op]
        if op in ("OpSLessThan", "OpSLessThanEqual", "OpSGreaterThan", "OpSGreaterThanEqual"):
            wa = TYPES[self.types.get(a[0], "%int")][1] if a[0] in self.types else 32
            x, y = sx(V(a[0]), wa), sx(V(a[1]), wa)
            return {"OpSLessThan": x < y, "OpSLessThanEqual": x <= y, "OpSGreaterThan": x > y,
                    "OpSGreaterThanEqual": x >= y}[op]
        if op in ("OpLogicalAnd", "OpLogicalOr", "OpLogicalEqual", "OpLogicalNotEqual"):
            x, y = V(a[0]), V(a[1])
            return {"OpLogicalAnd": x and y, "OpLogicalOr": x or y, "OpLogicalEqual": x == y,
                    "OpLogicalNotEqual": x != y}[op]
        if op == "OpLogicalNot":
            return not V(a[0])
        if op in ("OpUConvert", "OpSConvert"):
            x = V(a[0])
            wa = self.width(a[0])
            if op == "OpSConvert":
                x = sx(x, wa)
            return x & m
        if op in ("OpIAddCarry", "OpISubBorrow", "OpUMulExtended", "OpSMulExtended"):
            x, y = V(a[0]), V(a[1])
            if op == "OpIAddCarry":
                s = x + y
                return (s & 0xFFFFFFFF, s >> 32)
            if op == "OpISubBorrow":
                return ((x - y) & 0xFFFFFFFF, 1 if y > x else 0)
            if op == "OpUMulExtended":
                p = x * y
            else:
                p = (sx(x, 32) * sx(y, 32)) & 0xFFFFFFFFFFFFFFFF
            return (p & 0xFFFFFFFF, p >> 32)
        if op == "OpCompositeExtract":
            return V(a[0])[int(a[1])]
        if op == "OpCompositeConstruct":
            return tuple(V(x) for x in a)
        if op == "OpCompositeInsert":
            c = list(V(a[1]))
            c[int(a[2])] = V(a[0])
            return tuple(c)
        if op == "OpVectorShuffle":
            s = list(V(a[0])) + list(V(a[1]))
            return tuple(s[int(i)] for i in a[2:])
        if op == "OpIsNan":
            return self.isnan(a[0])
        if op == "OpIsInf":
            x = V(a[0])
            if self.width(a[0]) == 64:
                return x & 0x7FFFFFFFFFFFFFFF == 0x7FF0000000000000
            return x & 0x7FFFFFFF == 0x7F800000
        if op in ("OpFOrdEqual", "OpFOrdNotEqual", "OpFOrdLessThan", "OpFOrdLessThanEqual", "OpFOrdGreaterThan",
                  "OpFOrdGreaterThanEqual", "OpFUnordEqual", "OpFUnordNotEqual", "OpFUnordLessThan",
                  "OpFUnordLessThanEqual", "OpFUnordGreaterThan", "OpFUnordGreaterThanEqual"):
            x, y = self.fv(a[0]), self.fv(a[1])
            if math.isnan(x) or math.isnan(y):
                return "Unord" in op
            base = op.replace("OpFOrd", "").replace("OpFUnord", "")
            return {"Equal": x == y, "NotEqual": x != y, "LessThan": x < y, "LessThanEqual": x <= y,
                    "GreaterThan": x > y, "GreaterThanEqual": x >= y}[base]
        if op in ("OpFAdd", "OpFSub", "OpFMul", "OpFDiv"):
            return self.farith(op, ty, a)
        if op == "OpFNegate":
            return V(a[0]) ^ (1 << (w - 1))
        if op in ("OpConvertFToS", "OpConvertFToU"):
            x = self.fv(a[0])
            if math.isnan(x) or math.isinf(x):
                raise Undefined(f"{op} of {x}")
            t = math.trunc(x)
            lo, hi = (-(1 << (w - 1)), (1 << (w - 1)) - 1) if op == "OpConvertFToS" else (0, m)
            if not lo <= t <= hi:
                raise Undefined(f"{op} of {x}")
            return t & m
        if op in ("OpConvertSToF", "OpConvertUToF"):
            x = V(a[0])
            if op == "OpConvertSToF":
                x = sx(x, self.width(a[0]))
            return round_frac32(Fraction(x)) if w == 32 else d2b(float(x))
        if op == "OpFConvert":
            x = V(a[0])
            if w == 64:
                return d2b(b2f(x))
            return to_f32_bits(b2d(x)) if not math.isnan(b2d(x)) else 0x7FC00000
        if op == "OpQuantizeToF16":
            x = b2f(V(a[0]))
            if math.isnan(x):
                return 0x7FC00000
            try:
                h = struct.unpack("<e", struct.pack("<e", x))[0]
            except OverflowError:
                h = math.inf if x > 0 else -math.inf
            hb = struct.unpack("<H", struct.pack("<e", h))[0] if not math.isinf(h) else None
            if hb is not None and (hb & 0x7C00) == 0:
                return 0x80000000 if hb & 0x8000 else 0
            return f2b(h)
        if op == "OpExtInst":
            return self.ext(ty, a[1], a[2:])
        raise NotImplementedError(op)

    def width(self, n):
        t = self.types.get(n)
        if t in TYPES:
            return TYPES[t][1]
        return 32

    def isnan(self, n):
        x = self.v(n)
        if self.width(n) == 64:
            return (x >> 52) & 0x7FF == 0x7FF and x & 0xFFFFFFFFFFFFF
        return bool(is_nan32(x))

    def fv(self, n):
        x = self.v(n)
        if self.width(n) == 64:
            return b2d(x)
        return b2f(x)

    def farith(self, op, ty, a):
        if TYPES[ty][1] == 64:
            x, y = self.fv(a[0]), self.fv(a[1])
            if op == "OpFDiv" and y == 0:
                r = math.nan if x == 0 or math.isnan(x) else math.copysign(math.inf, x) * math.copysign(1, y)
            else:
                r = {"OpFAdd": lambda: x + y, "OpFSub": lambda: x - y, "OpFMul": lambda: x * y,
                     "OpFDiv": lambda: x / y}[op]()
            return d2b(r)
        xb, yb = self.v(a[0]), self.v(a[1])
        if is_nan32(xb) or is_nan32(yb):
            return 0x7FC00000
        x, y = b2f(xb), b2f(yb)
        if math.isinf(x) or math.isinf(y):
            try:
                r = {"OpFAdd": lambda: x + y, "OpFSub": lambda: x - y, "OpFMul": lambda: x * y,
                     "OpFDiv": lambda: x / y if y else math.copysign(math.inf, x) * math.copysign(1, y)}[op]()
            except ZeroDivisionError:
                r = math.nan
            return to_f32_bits(r)
        if op == "OpFDiv" and y == 0:
            if x == 0:
                return 0x7FC00000
            return (0x7F800000 | ((xb ^ yb) & 0x80000000))
        fx, fy = frac_of(xb), frac_of(yb)
        if op == "OpFAdd":
            q = fx + fy
            z = (xb & yb) & 0x80000000
        elif op == "OpFSub":
            q = fx - fy
            z = (xb & ~yb) & 0x80000000
        elif op == "OpFMul":
            q = fx * fy
            z = (xb ^ yb) & 0x80000000
        else:
            q = fx / fy
            z = (xb ^ yb) & 0x80000000
        return round_frac32(q, z)

    def fma32(self, xb, yb, zb):
        if is_nan32(xb) or is_nan32(yb) or is_nan32(zb):
            return 0x7FC00000
        x, y, z = b2f(xb), b2f(yb), b2f(zb)
        if math.isinf(x) or math.isinf(y) or math.isinf(z):
            p = x * y if not ((x == 0 and math.isinf(y)) or (y == 0 and math.isinf(x))) else math.nan
            return to_f32_bits(p + z)
        q = frac_of(xb) * frac_of(yb) + frac_of(zb)
        ps = (xb ^ yb) & 0x80000000
        zs = ps & zb
        return round_frac32(q, zs)

    def ext(self, ty, name, a):
        V = self.v
        kind, w = TYPES.get(ty, (None, 32))
        if name in ("NMax", "NMin", "FMax", "FMin"):
            xb, yb = V(a[0]), V(a[1])
            xn, yn = is_nan32(xb), is_nan32(yb)
            if name[0] == "F" and (xn or yn):
                raise Undefined(f"{name} with NaN")
            if xn and yn:
                return 0x7FC00000
            if xn:
                return yb
            if yn:
                return xb
            x, y = b2f(xb), b2f(yb)
            if x == y and xb != yb:
                if self.strict_nan:
                    raise Undefined(f"{name} of +0/-0")
                return xb
            return xb if (x > y) == (name.endswith("Max")) else yb
        if name == "FAbs":
            return V(a[0]) & ((1 << (w - 1)) - 1)
        if name == "Fma":
            return self.fma32(V(a[0]), V(a[1]), V(a[2]))
        if name in ("UMin", "UMax", "SMin", "SMax"):
            x, y = V(a[0]), V(a[1])
            if name[0] == "S":
                xs, ys = sx(x, w), sx(y, w)
                return x if (xs < ys) == (name == "SMin") else y
            return min(x, y) if name == "UMin" else max(x, y)
        if name in ("UClamp", "SClamp"):
            x, lo, hi = V(a[0]), V(a[1]), V(a[2])
            if name == "SClamp":
                xs, ls, hs = sx(x, w), sx(lo, w), sx(hi, w)
                return (min(max(xs, ls), hs)) & ((1 << w) - 1)
            return min(max(x, lo), hi)
        if name == "SAbs":
            return abs(sx(V(a[0]), w)) & ((1 << w) - 1)
        if name == "FClamp":
            xb, lo, hi = V(a[0]), V(a[1]), V(a[2])
            if is_nan32(xb) or is_nan32(lo) or is_nan32(hi):
                raise Undefined("FClamp with NaN")
            x = b2f(xb)
            if x < b2f(lo):
                return lo
            if x > b2f(hi):
                return hi
            return xb
        if name in ("Floor", "Trunc", "RoundEven"):
            xb = V(a[0])
            if is_nan32(xb):
                return 0x7FC00000
            x = b2f(xb)
            if math.isinf(x):
                return xb
            r = {"Floor": math.floor, "Trunc": math.trunc, "RoundEven": round}[name](x)
            if r == 0:
                return xb & 0x80000000
            return f2b(float(r))
        if name in ("Sqrt", "InverseSqrt", "Exp2", "Log2", "Ceil", "Fract"):
            xb = V(a[0])
            x = b2f(xb)
            if is_nan32(xb):
                return 0x7FC00000
            try:
                r = {"Sqrt": lambda: math.sqrt(x) if x >= 0 else math.nan,
                     "InverseSqrt": lambda: (1 / math.sqrt(x) if x > 0 else math.inf if x == 0 else math.nan),
                     "Exp2": lambda: 2.0 ** x, "Log2": lambda: math.log2(x) if x > 0 else
                     (-math.inf if x == 0 else math.nan),
                     "Ceil": lambda: math.ceil(x) if not math.isinf(x) else x,
                     "Fract": lambda: x - math.floor(x) if not math.isinf(x) else math.nan}[name]()
            except OverflowError:
                r = math.inf
            return to_f32_bits(float(r))
        if name == "FindUMsb":
            x = V(a[0])
            return (x.bit_length() - 1) & 0xFFFFFFFF
        if name == "FindILsb":
            x = V(a[0])
            return ((x & -x).bit_length() - 1) & 0xFFFFFFFF if x else 0xFFFFFFFF
        if name == "FindSMsb":
            x = sx(V(a[0]), 32)
            if x < 0:
                x = ~x
            return (x.bit_length() - 1) & 0xFFFFFFFF
        if name == "UnpackHalf2x16":
            x = V(a[0])
            return tuple(to_f32_bits(struct.unpack("<e", struct.pack("<H", (x >> s) & 0xFFFF))[0])
                         if (x >> s) & 0x7C00 != 0x7C00 or not (x >> s) & 0x3FF
                         else 0x7FC00000 | (((x >> s) & 0x8000) << 16) | (((x >> s) & 0x3FF) << 13)
                         for s in (0, 16))
        raise NotImplementedError(name)


def sx(x, w):
    x &= (1 << w) - 1
    return x - (1 << w) if x >> (w - 1) else x
