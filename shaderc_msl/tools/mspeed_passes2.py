import collections
import re

import mspeed_passes as MP
from mspeed import match_paren
from mspeed_passes import _split, device_writes, functions, match_brace, program_function

_SCAL = r"(?:u?int|u?long|u?short|u?char|float|half|bool)"
_VAL = _SCAL + r"[234]?"
_INTT = re.compile(r"(?:u?int|u?long|u?short|u?char|bool)")
_TOK = re.compile(r"[A-Za-z_]\w*")
_DECL = re.compile(r"^(\s*)(?:const )?(" + _VAL + r") (_\w+) = (.+);$")
_ANY = re.compile(r"^\s*(?:const )?([\w:]+(?:<[^;=()]*>)?[&*]?) (\w+)(?:\[\d+\])?(?: = .*)?;$")
_ADECL = re.compile(r"^(\s*)spvUnsafeArray<(" + _SCAL + r"), (\d+)> (_\w+) = spvUnsafeArray<\2, \3>\(\{ (.*) \}\);$")
_STORE = re.compile(r"^(\s*)(_\w+(?:\[\d+u\])?) = (.+);$")
_IF = re.compile(r"^(\s*)if \((.+)\)$")
_ASSIGN = re.compile(r"(?<![=!<>])=(?!=)|\+\+|--")
_INC = re.compile(r"(?:\+\+|--)\s*(\w+)(?:\[(\d+)u?\])?|(\w+)(?:\[(\d+)u?\])?\s*(?:\+\+|--)")
_ADDR = re.compile(r"(?<!&)&(\w+)")
_HDR = re.compile(r"^(?:template<[^>\n]*>\n)?(?:\[\[[^\]\n]*\]\] )?(?:static inline __attribute__\(\(always_inline\)\)\n)?"
                  r"(?:inline )?[\w:<>, ]*? (\w+)\(([^()\n]*(?:\([^()\n]*\)[^()\n]*)*)\)\n\{", re.M)
_BUILTIN = frozenset(MP._PURE | {"extract_bits", "insert_bits", "reverse_bits", "mulhi", "rotate", "fma", "mad", "precise", "spvFindUMSB",
                                 "spvFindSMSB", "abs_diff", "add_sat", "sub_sat", "mul24", "mad24", "isnan", "isinf", "sign", "floor",
                                 "ceil", "trunc", "round", "rint", "fract", "sqrt", "rsqrt", "exp2", "log2", "fmin", "fmax", "step",
                                 "all", "any"})
_WORDS = MP._WORDS | {"metal"}
_STOPS = ("break;", "continue;", "return", "discard_fragment", "goto ")


def _lit_type(v):
    if re.fullmatch(r"\d+u", v):
        return "uint"
    if re.fullmatch(r"\d+ul", v):
        return "ulong"
    if re.fullmatch(r"\d+", v):
        return "int"
    if v in ("true", "false"):
        return "bool"
    return None


def _helpers(msl):
    pure, nowrite = set(), set()
    found = {}
    for m in _HDR.finditer(msl):
        bo = m.end() - 1
        try:
            be = match_brace(msl, bo)
        except ValueError:
            continue
        found[m.group(1)] = (m.group(2), msl[bo:be])
    for name, (sig, body) in found.items():
        refs = [t for t, n in MP._refs(sig)]
        thread = [t for t in refs if ("&" in t or "*" in t) and (re.search(r"\bthread\b", t) or not re.search(r"\b(?:device|constant|threadgroup)\b", t))]
        if not thread:
            nowrite.add(name)
        if any("&" in t or "*" in t or "threadgroup" in t for t in refs):
            continue
        if re.search(r"atomic_|barrier|simd_|quad_|reinterpret_cast|\bdevice\b|\bthreadgroup\b|\bthread\b", body):
            continue
        if all(c in _BUILTIN or c == name or c in ("if", "for", "while", "switch", "return") for c in re.findall(r"(?<![\w.])(\w+)\(", body)):
            pure.add(name)
    return pure, nowrite


def _hit(deps, keys):
    for k in keys:
        if k in deps:
            return True
        b = k.split("[")[0]
        if "[" in k:
            if b in deps:
                return True
        elif any(d.startswith(b + "[") for d in deps):
            return True
    return False


class _Ctx:
    def __init__(self, msl):
        self.msl = msl
        self.f = functions(msl)
        self.pure, self.nowrite = _helpers(msl)
        self.dw = "main0" not in self.f or device_writes(msl)

    def callee_ok(self, c):
        return c in _BUILTIN or c in self.nowrite or c.startswith(("atomic_", "simd_", "quad_")) or c in ("if", "for", "while", "switch", "return")

    def side_free(self, e):
        if _ASSIGN.search(e) or re.search(r"\.\w+\(", e):
            return False
        for c in re.findall(r"(?<![\w.])(\w+)\(", e):
            if c.startswith(("atomic_", "simd_", "quad_")) or "barrier" in c:
                return False
            if not (c in _BUILTIN or c in self.pure or c in self.nowrite):
                return False
        return True


class _Fn:
    def __init__(self, ctx, name):
        self.ctx = ctx
        s, lp, rp, bs, be = ctx.f[name]
        self.bs, self.be = bs, be
        self.lines = ctx.msl[bs:be].split("\n")
        self.kind, self.type = {}, {}
        self.decls = collections.Counter()
        for t, n in MP._refs(ctx.msl[lp + 1:rp - 1]):
            self.add(n, t)
            self.decls[n] += 1
        for line in self.lines:
            st = line.strip()
            m = _ANY.match(line)
            if m and m.group(1) not in ("return", "else", "case", "goto"):
                self.decls[m.group(2)] += 1
                self.add(m.group(2), ("threadgroup " if st.startswith("threadgroup") else "") + m.group(1))
            for m in re.finditer(r"\bfor \((" + _VAL + r") (\w+) = ", st):
                self.decls[m.group(2)] += 1
                self.add(m.group(2), m.group(1))
        body = "\n".join(self.lines)
        self.goto = "goto " in body
        for m in _ADDR.finditer(body):
            self.kind[m.group(1)] = "bad"
        self.writes = collections.Counter()
        for line in self.lines:
            k = self.wkeys(line, True)
            for x in k:
                self.writes[x.split("[")[0]] += 1

    def add(self, n, t):
        t = t.strip()
        if "threadgroup" in t:
            k, ty = "bad", None
        elif "&" in t or "*" in t:
            k, ty = ("ro" if MP._const_ref(t) and (re.search(r"\bconstant\b", t) or not self.ctx.dw) else "bad"), None
        else:
            m = re.fullmatch(r"spvUnsafeArray<(" + _VAL + r"), \d+>", t)
            if m:
                k, ty = "arr", m.group(1)
            elif re.fullmatch(r"(?:const )?" + _VAL, t):
                k, ty = "val", re.sub(r"^const ", "", t)
            elif re.fullmatch(r"_\w+", t):
                k, ty = "val", t
            else:
                k, ty = "other", None
        if n in self.kind and (self.kind[n], self.type.get(n)) != (k, ty):
            k = "bad"
        self.kind[n] = k
        self.type[n] = ty

    def tracked(self, n):
        return self.kind.get(n) in ("val", "arr")

    def ssa(self, n):
        return self.kind.get(n) == "val" and self.decls[n] == 1 and self.writes[n] <= 1

    def key(self, t, rest):
        if self.kind.get(t) == "arr":
            m = re.match(r"\[(\d+)u?\]", rest)
            return "%s[%s]" % (t, m.group(1)) if m else t
        return t

    def etype(self, x):
        x = x.strip()
        t = _lit_type(x)
        if t:
            return t
        m = re.fullmatch(r"(_\w+)(?:\[(\d+)u\])?", x)
        if not m or not self.tracked(m.group(1)):
            return None
        if (self.kind[m.group(1)] == "arr") != bool(m.group(2)):
            return None
        return self.type.get(m.group(1))

    def atoms(self, e):
        if _ASSIGN.search(e) or "reinterpret_cast" in e or re.search(r"\bdevice\b", e):
            return None
        out = set()
        for m in _TOK.finditer(e):
            t, a, b = m.group(), m.start(), m.end()
            nxt = e[b:b + 1]
            if a and (e[a - 1].isdigit() or e[a - 1] == "."):
                if e[a - 1] == "." and nxt == "(":
                    return None
                continue
            if nxt == "(":
                if t in _BUILTIN or t in self.ctx.pure:
                    continue
                return None
            if nxt == "<":
                if t == "as_type":
                    continue
                return None
            if t in _WORDS or (a and e[a - 1] == ":") or nxt == ":":
                continue
            k = self.kind.get(t)
            if k in ("val", "arr"):
                out.add(self.key(t, e[b:]))
            elif k != "ro":
                return None
        return out

    def wkeys(self, line, scan=False):
        st = line.strip()
        out = set()
        if not scan and ("{" in st or "}" in st) and st not in ("{", "}"):
            return None
        for callee, args in MP._calls(st):
            if callee in ("if", "for", "while", "switch", "return"):
                continue
            if "barrier" in callee:
                if scan:
                    continue
                return None
            if self.ctx.callee_ok(callee):
                continue
            if scan:
                f = self.ctx.f.get(callee)
                kinds = [t for t, n in MP._refs(self.ctx.msl[f[1] + 1:f[2] - 1])] if f else []
                for i, a in enumerate(args or []):
                    if f and i < len(kinds) and not ("&" in kinds[i] or "*" in kinds[i]):
                        continue
                    for t in _TOK.findall(a):
                        out.add(t)
                continue
            return None
        for m in re.finditer(r"(?<![\w.])(\w+)\.\w+\(", st):
            out.add(m.group(1))
        for m in _INC.finditer(st):
            n = m.group(1) or m.group(3)
            k = m.group(2) or m.group(4)
            out.add("%s[%s]" % (n, k) if k and self.kind.get(n) == "arr" else n)
        if st.startswith(("for (", "while (", "} while (")):
            if scan:
                out.update(_TOK.findall(st))
                return out
            return None
        if st.startswith(("if (", "else", "switch (", "return", "case ", "default:")):
            return out
        lhs = MP._lvalue(st)
        if lhs is None:
            return out
        lhs = lhs.strip()
        d = re.fullmatch(r"(?:const )?[\w:]+(?:<[^;=()]*>)?[&*]? (\w+)(?:\[\d+\])?", lhs)
        if d:
            out.add(d.group(1))
            return out
        m = re.match(r"(\w+)", lhs)
        if m:
            n = m.group(1)
            mm = re.fullmatch(r"(\w+)\[(\d+)u?\]", lhs)
            out.add("%s[%s]" % (n, mm.group(2)) if mm and self.kind.get(n) == "arr" else n)
        return out


class _Facts:
    def __init__(self):
        self.d = {}

    def clear(self):
        self.d.clear()

    def leave(self, depth):
        for k in [k for k, v in self.d.items() if v[2] > depth]:
            del self.d[k]

    def kill(self, keys):
        if keys is None:
            self.d.clear()
            return
        if keys:
            for k in [k for k, v in self.d.items() if _hit(v[1], keys)]:
                del self.d[k]


def _scan(lines):
    depth, stack, prev = 0, [], ""
    for i, line in enumerate(lines):
        st = line.strip()
        if st == "{":
            kind = "loop" if prev.startswith(("for (", "while (", "do")) or prev == "do" else "switch" if prev.startswith("switch (") else "block"
            stack.append(kind)
            depth += 1
            yield i, "open", kind, depth
        elif st == "}" or st.startswith("} while ("):
            kind = stack.pop() if stack else "block"
            depth -= 1
            yield i, "close", "loop" if st != "}" else kind, depth
        elif st.startswith(("case ", "default:")):
            yield i, "label", None, depth
        else:
            yield i, "stmt", None, depth
        if st:
            prev = st


def _structure(facts, ev, kind, depth):
    if ev == "open" and kind == "loop":
        facts.clear()
    elif ev == "close":
        facts.leave(depth)
        if kind == "loop":
            facts.clear()
    elif ev == "label":
        facts.clear()


def _rename(line, ren):
    return re.sub(r"(?<![\w.])(_\w+)\b", lambda m: ren.get(m.group(1), m.group(1)), line)


def _bodies(msl, fn_edit):
    ctx = _Ctx(msl)
    edits, info = [], collections.Counter()
    for name in ctx.f:
        if name in ctx.pure:
            continue
        fn = _Fn(ctx, name)
        if fn.goto:
            info["goto"] += 1
            continue
        lines = fn_edit(fn, info)
        if lines is not None:
            edits.append((fn.bs, fn.be, "\n".join(lines)))
    for bs, be, text in sorted(edits, reverse=True):
        msl = msl[:bs] + text + msl[be:]
    return msl, info


def scalar_regs(msl):
    out = dict(arrays=0, elements=0, refused={})
    taken = set(re.findall(r"\b_\w+\b", msl))

    def edit(fn, info):
        lines = fn.lines
        body = "\n".join(lines)
        changed = False
        for i, line in enumerate(list(lines)):
            m = _ADECL.match(line)
            if not m:
                continue
            ind, t, n, name, init = m.groups()
            n = int(n)
            if fn.decls[name] != 1:
                out["refused"][name] = "declared %d times" % fn.decls[name]
                continue
            occ = [x for x in re.finditer(r"(?<![\w.])" + re.escape(name) + r"\b", body)]
            idx, bad = set(), None
            for x in occ:
                rest = body[x.end():]
                if body[max(0, x.start() - 1):x.start()] == "&":
                    bad = "address taken"
                    break
                if rest.startswith(" = spvUnsafeArray<"):
                    continue
                k = re.match(r"\[(\d+)u?\]", rest)
                if not k:
                    bad = "not a constant index"
                    break
                if int(k.group(1)) >= n:
                    bad = "index %s out of range" % k.group(1)
                    break
                idx.add(int(k.group(1)))
            if bad:
                out["refused"][name] = bad
                continue
            items = [x.strip() for x in _split(init)]
            if len(items) > n or any(not re.fullmatch(r"[\w.+-]+", x) for x in items):
                out["refused"][name] = "initializer"
                continue
            names = {k: "%s_r%d" % (name, k) for k in idx}
            if any(v in taken for v in names.values()):
                out["refused"][name] = "name clash"
                continue
            decl = ["%s%s %s = %s;" % (ind, t, names[k], items[k] if k < len(items) else "%s(0)" % t) for k in sorted(idx)]
            pat = re.compile(r"(?<![\w.])" + re.escape(name) + r"\[(\d+)u?\]")
            for j, l in enumerate(lines):
                if name in l and j != i:
                    lines[j] = pat.sub(lambda q: names[int(q.group(1))], l)
            lines[i] = "\n".join(decl)
            out["arrays"] += 1
            out["elements"] += len(idx)
            changed = True
        return "\n".join(lines).split("\n") if changed else None

    msl2, info = _bodies(msl, edit)
    if not out["arrays"]:
        out["why"] = "no local register array with constant indices only" if not out["refused"] else "every array refused"
    return msl2, out


_LANE = re.compile(r"\(gl_LocalInvocationID\.x \+ \(gl_LocalInvocationID\.y \* (\d+)u\)\) \+ \(gl_LocalInvocationID\.z \* (\d+)u\)")


def lane_hoist(msl):
    out = dict(functions=0, replaced=0)
    if "_mspeed_li" in msl:
        out["why"] = "already applied"
        return msl, out
    f = functions(msl)
    edits, why = [], []
    for name, (s, lp, rp, bs, be) in f.items():
        sig = msl[lp:rp]
        if not re.search(r"\buint3 gl_LocalInvocationID\b", sig):
            continue
        body = msl[bs:be]
        cores = sorted(set(m.group(0) for m in _LANE.finditer(body)))
        if not cores:
            continue
        if re.search(r"gl_LocalInvocationID(?:\.\w+)?\s*(?:[-+*/%&|^]|<<|>>)?=(?!=)|(?:\+\+|--)\s*gl_LocalInvocationID|gl_LocalInvocationID(?:\.\w+)?\s*(?:\+\+|--)|&gl_LocalInvocationID", body):
            why.append("%s writes gl_LocalInvocationID" % name)
            continue
        new, decls, n = body, [], 0
        for j, c in enumerate(cores):
            li, lane, wave = "_mspeed_li%d" % j, "_mspeed_lane%d" % j, "_mspeed_wave%d" % j
            k = new.count("(" + c + ")") + new.count("= " + c + ";")
            t = new.replace("(" + c + ")", li).replace("= " + c + ";", "= " + li + ";")
            if c in t:
                why.append("%s: lane index in an unrecognised context" % name)
                continue
            t = t.replace("(%s & 63u)" % li, lane).replace("= %s & 63u;" % li, "= %s;" % lane)
            t = t.replace("(%s >> 6u)" % li, wave).replace("= %s >> 6u;" % li, "= %s;" % wave)
            new, n = t, n + k
            decls.append("    const uint %s = %s;" % (li, c))
            if lane in new:
                decls.append("    const uint %s = %s & 63u;" % (lane, li))
            if wave in new:
                decls.append("    const uint %s = %s >> 6u;" % (wave, li))
        if not decls:
            continue
        first = new.index("{") + 1
        new = new[:first] + "\n" + "\n".join(decls) + new[first:]
        edits.append((bs, be, new))
        out["functions"] += 1
        out["replaced"] += n
    for bs, be, text in sorted(edits, reverse=True):
        msl = msl[:bs] + text + msl[be:]
    if not edits:
        out["why"] = "; ".join(why) or "no lane index expression of a uint3 gl_LocalInvocationID parameter"
    return msl, out


def _top(e, ops):
    depth, i, out, at = 0, 0, [], 0
    while i < len(e):
        c = e[i]
        if c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
        elif depth == 0:
            for op in ops:
                if e.startswith(op, i) and not (op in "&|" and e[i + 1:i + 2] == op) and not (len(op) == 1 and e[i - 1:i] == op):
                    out.append((at, i, op))
                    at = i + len(op)
                    i += len(op) - 1
                    break
        i += 1
    return out


def _ternary(e):
    depth, q, n = 0, -1, 0
    for i, c in enumerate(e):
        if c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
        elif depth == 0 and c == "?":
            if q < 0:
                q = i
            n += 1
        elif depth == 0 and c == ":" and q >= 0 and e[i - 1:i] != ":" and e[i + 1:i + 2] != ":":
            n -= 1
            if n == 0:
                return e[:q].strip(), e[q + 1:i].strip(), e[i + 1:].strip()
    return None


_ATOM = re.compile(r"(?:_\w+(?:\[\d+u\])?|\d+u?l?|true|false)$")
_BINLIT = re.compile(r"(\d+)u (&|\||\^|\+|-|\*|<<|>>) (\d+)u")


def _fold(e, fn, ctx):
    if not e:
        return None
    t = _ternary(e)
    if t:
        c, a, b = t
        if c in ("true", "false"):
            return a if c == "true" else b
        if a == b and ctx.side_free(c):
            return a
        return None
    m = _BINLIT.fullmatch(e)
    if m:
        x, op, y = int(m.group(1)), m.group(2), int(m.group(3))
        if op in ("<<", ">>") and y >= 32:
            return None
        v = {"&": x & y, "|": x | y, "^": x ^ y, "+": x + y, "-": x - y, "*": x * y, "<<": x << y, ">>": x >> y}[op]
        return "%du" % (v & 0xFFFFFFFF)
    m = re.fullmatch(r"(\S+) (!=|==) (\S+)", e)
    if m and m.group(1) == m.group(3):
        ty = fn.etype(m.group(1))
        if ty and _INTT.fullmatch(ty):
            return "false" if m.group(2) == "!=" else "true"
        return None
    if _top(e, ("?",)):
        return None
    ors = _top(e, ("||",))
    if ors:
        parts = [e[a:b].strip() for a, b in zip([0] + [x[1] + 2 for x in ors], [x[1] for x in ors] + [len(e)])]
        if "true" in parts and all(ctx.side_free(p) for p in parts):
            return "true"
        return None
    ands = _top(e, ("&&",))
    if ands:
        parts = [e[a:b].strip() for a, b in zip([0] + [x[1] + 2 for x in ands], [x[1] for x in ands] + [len(e)])]
        if "false" in parts and all(ctx.side_free(p) for p in parts):
            return "false"
    return None


def _fold_line(line, fn, ctx):
    n = 0
    i = len(line)
    while True:
        i = line.rfind("(", 0, i)
        if i < 0:
            break
        if i and (line[i - 1].isalnum() or line[i - 1] in "_>"):
            continue
        try:
            rp = match_paren(line, i)
        except ValueError:
            return line, n
        r = _fold(line[i + 1:rp - 1].strip(), fn, ctx)
        if r is None:
            continue
        kw = re.search(r"\b(?:if|while|switch|for|return)$", line[:i].rstrip()) is not None
        if not _ATOM.match(r) or kw:
            r = "(" + r + ")" if not (r.startswith("(") and match_paren(r, 0) == len(r)) else r
        line = line[:i] + r + line[rp:]
        n += 1
        i = len(line)
    m = re.match(r"^(\s*(?:(?:const )?" + _VAL + r" )?[\w\[\]]+ = )(.+);$", line)
    if m:
        r = _fold(m.group(2).strip(), fn, ctx)
        if r is not None:
            line = m.group(1) + r + ";"
            n += 1
    return line, n


def select_fold(msl):
    out = dict(folded=0)

    def edit(fn, info):
        lines, n = fn.lines, 0
        for i, line in enumerate(lines):
            if "(" not in line and "?" not in line and " = " not in line:
                continue
            new, k = line, 1
            while k:
                new, k = _fold_line(new, fn, fn.ctx)
                n += k
            lines[i] = new
        out["folded"] += n
        return lines if n else None

    msl2, info = _bodies(msl, edit)
    if not out["folded"]:
        out["why"] = "nothing to fold"
    return msl2, out


def seg_cse(msl):
    out = dict(cse=0, copies=0)

    def edit(fn, info):
        facts, ren, lines, n = _Facts(), {}, fn.lines, 0
        for i, ev, kind, depth in _scan(lines):
            if ev != "stmt":
                _structure(facts, ev, kind, depth)
                continue
            line = _rename(lines[i], ren) if ren else lines[i]
            lines[i] = line
            m = _DECL.match(line)
            if m and depth > 0 and fn.ssa(m.group(3)) and not line.lstrip().startswith("const "):
                ind, t, v, e = m.groups()
                e = e.strip()
                if re.fullmatch(r"_\w+", e) and fn.ssa(e) and fn.type.get(e) == t:
                    ren[v] = e
                    lines[i] = None
                    out["copies"] += 1
                    n += 1
                    continue
                deps = fn.atoms(e)
                if deps is not None and not _ATOM.match(e):
                    key = (t, e)
                    if key in facts.d:
                        ren[v] = facts.d[key][0]
                        lines[i] = None
                        out["cse"] += 1
                        n += 1
                        continue
                    facts.kill({v})
                    facts.d[key] = (v, deps | {v}, depth)
                    continue
            facts.kill(fn.wkeys(line))
        if not n:
            return None
        return [l for l in lines if l is not None]

    msl2, info = _bodies(msl, edit)
    if not out["cse"] and not out["copies"]:
        out["why"] = "no repeated pure declaration or SSA copy"
    return msl2, out


def bounds_share(msl):
    out = dict(shared=0, conditions=0)
    if "_mspeed_bc" in msl:
        out["why"] = "already applied"
        return msl, out
    counter = [0]

    def edit(fn, info):
        facts, lines, uses = _Facts(), fn.lines, {}
        for i, ev, kind, depth in _scan(lines):
            if ev != "stmt":
                _structure(facts, ev, kind, depth)
                continue
            line = lines[i]
            m = _IF.match(line)
            if m and match_paren(line, line.index("(")) == len(line):
                c = m.group(2)
                deps = fn.atoms(c)
                if deps is not None and not _ATOM.match(c):
                    if c in facts.d:
                        uses.setdefault(facts.d[c][0], []).append(i)
                    else:
                        facts.d[c] = (i, deps, depth)
                    continue
            facts.kill(fn.wkeys(line))
        if not uses:
            return None
        for first, more in uses.items():
            m = _IF.match(lines[first])
            v = "_mspeed_bc%d" % counter[0]
            counter[0] += 1
            for j in more:
                mm = _IF.match(lines[j])
                lines[j] = "%sif (%s)" % (mm.group(1), v)
            lines[first] = "%sbool %s = %s;\n%sif (%s)" % (m.group(1), v, m.group(2), m.group(1), v)
            out["conditions"] += 1
            out["shared"] += len(more)
        return "\n".join(lines).split("\n")

    msl2, info = _bodies(msl, edit)
    if not out["shared"]:
        out["why"] = "no repeated condition with unchanged operands"
    return msl2, out


def _reads(text, key):
    b = key.split("[")[0]
    if "[" in key:
        for m in re.finditer(r"(?<![\w.])" + re.escape(b) + r"\b", text):
            k = re.match(r"\[(\d+)u?\]", text[m.end():])
            if not k or k.group(1) == key[len(b) + 1:-1]:
                return True
        return False
    return re.search(r"(?<![\w.])" + re.escape(key) + r"\b", text) is not None


def dead_stores(msl):
    out = dict(removed=0)

    def edit(fn, info):
        lines = fn.lines
        n = 0
        for i in range(len(lines) - 1, -1, -1):
            line = lines[i]
            if line is None:
                continue
            m = _STORE.match(line)
            if not m:
                continue
            ind, k, e = m.groups()
            b = k.split("[")[0]
            if not fn.tracked(b) or ("[" in k) != (fn.kind[b] == "arr") or not fn.ctx.side_free(e):
                continue
            if "[" in k:
                k = "%s[%s]" % (b, re.search(r"\[(\d+)", k).group(1))
            depth, dead = 0, False
            for j in range(i + 1, len(lines)):
                l = lines[j]
                if l is None:
                    continue
                st = l.strip()
                if st == "{":
                    depth += 1
                    continue
                if st == "}":
                    depth -= 1
                    if depth < 0:
                        break
                    continue
                if st.startswith(("for (", "while (", "do", "} while", "switch (", "case ", "default:")) or st.startswith(_STOPS) or "}" in st or "{" in st:
                    break
                if any(c for c, a in MP._calls(st) if c not in _BUILTIN and c not in fn.ctx.pure and c not in ("if", "while", "switch", "for", "return")):
                    break
                mm = _STORE.match(l)
                if mm and depth == 0:
                    kk = mm.group(2)
                    if "[" in kk:
                        kk = "%s[%s]" % (kk.split("[")[0], re.search(r"\[(\d+)", kk).group(1))
                    if kk == k:
                        dead = not _reads(mm.group(3), k)
                        break
                if _reads(st, k):
                    break
            if dead:
                lines[i] = None
                n += 1
        out["removed"] += n
        return [l for l in lines if l is not None] if n else None

    msl2, info = _bodies(msl, edit)
    if not out["removed"]:
        out["why"] = "no register store overwritten before a read"
    return msl2, out


def store_forward(msl):
    out = dict(forwarded=0)

    def edit(fn, info):
        facts, lines, n = _Facts(), fn.lines, 0
        for i, ev, kind, depth in _scan(lines):
            if ev != "stmt":
                _structure(facts, ev, kind, depth)
                continue
            line = lines[i]
            st = line.strip()
            m = _DECL.match(line) or _STORE.match(line)
            mi = _IF.match(line)
            if facts.d and (m or mi) and not re.search(r"\+\+|--|(?<![=!<>])=(?!=).*(?<![=!<>])=(?!=)", st):
                if m:
                    a = m.start(4) if m.re is _DECL else m.start(3)
                else:
                    a = mi.start(2)
                head, rhs = line[:a], line[a:]
                for key, (v, deps, d) in list(facts.d.items()):
                    if "[" in key:
                        b, x = key[:-1].split("[")
                        pat = r"(?<![\w.])" + re.escape(b) + r"\[" + x + r"u?\]"
                    else:
                        pat = r"(?<![\w.])" + re.escape(key) + r"\b(?!\s*\[)"
                    rhs, c = re.subn(pat, v, rhs)
                    n += c
                line = head + rhs
                lines[i] = line
            facts.kill(fn.wkeys(line))
            ms = _STORE.match(line)
            if ms and not _DECL.match(line):
                k, v = ms.group(2), ms.group(3).strip()
                b = k.split("[")[0]
                if fn.tracked(b) and ("[" in k) == (fn.kind[b] == "arr") and _ATOM.match(v) and v != k:
                    if "[" in k:
                        k = "%s[%s]" % (b, re.search(r"\[(\d+)", k).group(1))
                    vt = fn.etype(v)
                    if vt and vt == fn.type.get(b):
                        deps = fn.atoms(v)
                        if deps is not None:
                            facts.d[k] = (v, deps | {k}, depth)
        out["forwarded"] += n
        return lines if n else None

    msl2, info = _bodies(msl, edit)
    if not out["forwarded"]:
        out["why"] = "no register read after a store of a plain value"
    return msl2, out


def _chain_flag(body):
    m = re.search(r"bool (_\d+) = (_\d+);\n\s*\2 = false;\n\s*if \(\1 && \(", body)
    return m.group(2) if m else None


def _pc_targets(e):
    e = e.strip()
    while e.startswith("(") and match_paren(e, 0) == len(e):
        e = e[1:-1].strip()
    if re.fullmatch(r"\d+u", e):
        return [int(e[:-1])]
    t = _ternary(e)
    if not t:
        return None
    a, b = _pc_targets(t[1]), _pc_targets(t[2])
    return None if a is None or b is None else a + b


def seg_merge(msl):
    out = dict(merged=0, cases_removed=0)
    if device_writes(msl):
        out["why"] = "device or texture writes"
        return msl, out
    try:
        prog, pc = program_function(msl)
    except ValueError:
        out["why"] = "no dispatch switch"
        return msl, out
    s, lp, rp, bs, be = functions(msl)[prog]
    body = msl[bs:be]
    chain = _chain_flag(body)
    if not chain:
        out["why"] = "no chain flag"
        return msl, out
    done = list(dict.fromkeys(re.findall(r"default:\n\s*\{\n\s*(_\d+) = true;", body)))
    wait = list(dict.fromkeys(re.findall(r"\n\s*(_\d+) = \1 && \(!\(_\d+\[_\d+\] == 0u\)\);", body)))
    tg = set(re.findall(r"threadgroup [\w<>, :]+[&*]\s*(\w+)", msl[lp:rp]))
    tg |= set(re.findall(r"\n\s*threadgroup [\w<>, :]+ (\w+)(?:\[\d+\])?;", body))
    banned = [re.compile(r"(?<![\w.])" + re.escape(n) + r"\b") for n in tg]
    preds = collections.Counter()
    for m in re.finditer(r"(?<![\w.])" + pc + r"\b", body):
        rest = body[m.end():]
        pre = body[max(0, m.start() - 8):m.start()]
        if pre.endswith("switch ("):
            continue
        a = re.match(r" = ([^;]+);", rest)
        if not a or (pre.endswith("uint ") and not re.fullmatch(r"\d+u", a.group(1))):
            out["why"] = "the PC is used other than set and switched on"
            return msl, out
        t = _pc_targets(a.group(1))
        if t is None:
            out["why"] = "the PC is set to a computed value"
            return msl, out
        preds.update(t)
    switches = [m for m in re.finditer(r"\n(\s*)switch \(" + pc + r"\)\n", body)]
    if len(switches) != 1:
        out["why"] = "%d switches on the PC" % len(switches)
        return msl, out
    sw_open = body.index("{", switches[0].end())
    sw_close = match_brace(body, sw_open)
    cases = {}
    for n, ob, cb in MP._cases(body, sw_open, sw_close):
        lab = body.rfind("\n", 0, body.rfind("case %du:" % n, 0, ob))
        cases[n] = [lab, ob, cb, body[ob:cb]]
    flags = done + wait
    tail = re.compile(r"\n(\s*)" + pc + r" = (\d+)u;\n(\s*)break;\n\s*\}$")
    removed = set()

    def ok(text):
        if re.search(r"(?<![\w.])" + chain + r" = ", text):
            return False
        if ("atomic_" in text or "threadgroup_barrier" in text or "simdgroup_barrier" in text or "simd_" in text
                or "quad_" in text or any(b.search(text) for b in banned)):
            return False
        if any(re.search(r"(?<![\w.])" + f + r" = ", text) for f in flags):
            return False
        return text.count("break;") == 1 and "return" not in text and "continue;" not in text

    def names(text):
        return set(m.group(2) for m in (_ANY.match(l) for l in text.split("\n")) if m)

    changed = True
    while changed:
        changed = False
        for n in sorted(cases):
            if n in removed:
                continue
            text = cases[n][3]
            m = tail.search(text)
            if not m or not ok(text):
                continue
            b = int(m.group(2))
            if b == n or b not in cases or b in removed or preds[b] != 1:
                continue
            btext = cases[b][3]
            inner = btext[btext.index("{") + 1:btext.rindex("}")].rstrip()
            if names(text) & names(inner):
                continue
            cases[n][3] = text[:m.start()] + inner + text[m.end() - 1:]
            removed.add(b)
            out["merged"] += 1
            changed = True
    if not removed:
        out["why"] = "no memory-free segment that is the only way into its successor"
        return msl, out
    for n in sorted(cases, key=lambda k: cases[k][0], reverse=True):
        lab, ob, cb, text = cases[n]
        if n in removed:
            body = body[:lab] + body[cb:]
            out["cases_removed"] += 1
        else:
            body = body[:ob] + text + body[cb:]
    return msl[:bs] + body + msl[be:], out


PASSES = {"scalar_regs": scalar_regs, "lane_hoist": lane_hoist, "select_fold": select_fold, "seg_cse": seg_cse,
          "bounds_share": bounds_share, "dead_stores": dead_stores, "store_forward": store_forward, "seg_merge": seg_merge}
MP.PASSES.update(PASSES)


def apply(msl, names):
    return MP.apply(msl, names)
