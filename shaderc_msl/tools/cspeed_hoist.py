#!/usr/bin/env python3
"""lookup_once: bindless lookups whose key is the same at every execution of their call site run once a thread.

The lookup (FNV-1a of an 8-word T#/S# key, then up to 8 probes of the table) is a pure function of the key and of the
table, which no work changes while a dispatch can read it (the adapter writes a slot in place only when no submitted
work can read it; hash_memo relies on the same). Inside a top-level loop of main0, a call site whose 8 key words are
proven loop-invariant gets a per-thread cache: the first execution calls the lookup, later ones reuse its result.

Invariance (refused unless proven, per site): every key word is a literal, or an SGPR-array element (the translator's
scalar register file) whose reaching definition in the same iteration lies in the same or an enclosing block before
the call (no conditional or later redefinition in between, none in an inner loop the call sits in), or that the loop
never assigns; a definition's expression may use literals, push-constant / descriptor-set reads, the heap base, the
work-group / thread ids, SSA temps whose (single) definition is invariant in turn, and reads of memory through
`const device` pointers, and only when the program stores to no device memory at all. A read of the vector register
array, a non-SSA variable, an unknown call or a dynamic SGPR index refuses the site.

  cspeed_hoist.py IN.metal OUT.metal      prints the info as JSON
"""
import json
import re
import sys

_ID = re.compile(r"\b_\d+\b")
_ALLOWED_CALLS = {"ulong", "long", "uint", "int", "float", "as_type", "reinterpret_cast", "extract_bits", "select",
                  "uint2", "uint3", "uint4", "int2", "int3", "int4", "float2", "float3", "float4", "spvUnsafeArray"}


def _functions(msl):
    import mspeed
    return mspeed.functions(msl)


def _hash_fn(msl, f):
    hs = [nm for nm, (s, lp, rp, bs, be) in f.items() if "2166136261u" in msl[bs:be] and nm != "main0"]
    return hs[0] if len(hs) == 1 else None


def _split_args(s):
    out, d, cur = [], 0, ""
    for ch in s:
        if ch == "(" or ch == "[" or ch == "<":
            d += 1
        elif ch == ")" or ch == "]" or ch == ">":
            d -= 1
        if ch == "," and d == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out


def _match_paren(s, i):
    d = 0
    for j in range(i, len(s)):
        if s[j] == "(":
            d += 1
        elif s[j] == ")":
            d -= 1
            if d == 0:
                return j
    return -1


class Refuse(Exception):
    pass


def lookup_once(msl):
    f = _functions(msl)
    h = _hash_fn(msl, f)
    if not h or "main0" not in f:
        return msl, {"sites": 0, "why": "no single hash function"}
    if re.search(r"reinterpret_cast<device |device atomic|atomic_fetch|atomic_store|atomic_exchange", msl):
        return msl, {"sites": 0, "why": "the program writes device memory"}
    s0, lp, rp, bs, be = f["main0"]
    body = msl[bs:be]
    lines = body.split("\n")
    depth, d = [], 0
    for l in lines:
        depth.append(d)
        d += l.count("{") - l.count("}")
    m = re.search(r"^\s*spvUnsafeArray<uint, \d+> (_\d+) = ", body, re.M)
    calls = [(i, l) for i, l in enumerate(lines) if re.search(r"(?<![\w.])" + h + r"\(", l)]
    sgpr = None
    for i, l in calls:
        a = re.search(h + r"\((_\d+)\[\d+u\]", l)
        if a:
            sgpr = a.group(1)
            break
    if not sgpr:
        return msl, {"sites": 0, "why": "no SGPR-array keys"}
    arrays = set(re.findall(r"^\s*spvUnsafeArray<uint, \d+> (_\d+) = ", body, re.M))
    if sgpr not in arrays:
        return msl, {"sites": 0, "why": "key array %s is not a register array" % sgpr}
    loops = []
    for i, l in enumerate(lines):
        if l.strip() == "for (;;)" and i + 1 < len(lines) and lines[i + 1].strip() == "{":
            dd = depth[i + 1]
            j = i + 2
            while j < len(lines) and not (depth[j] == dd + 1 and lines[j].strip() == "}" and depth[j] + lines[j].count("{") - lines[j].count("}") == dd):
                j += 1
            loops.append((i, i + 1, j, depth[i]))
    top = [lp_ for lp_ in loops if lp_[3] == 1]
    defs, multi = {}, set()
    for i, l in enumerate(lines):
        dm = re.match(r"^\s*(?:const )?[A-Za-z][\w<>:, ]*? (_\d+) = (.*);$", l)
        if dm and not re.match(r"^\s*(?:return|_\d+\[)", l):
            if dm.group(1) in defs:
                multi.add(dm.group(1))
            defs[dm.group(1)] = (i, dm.group(2))
    assigned_anywhere = set()
    for i, l in enumerate(lines):
        for am in re.finditer(r"^\s*(_\d+)(?:\.\w+)? = ", l):
            assigned_anywhere.add((am.group(1), i))
    reassigned = {}
    for v, i in assigned_anywhere:
        reassigned.setdefault(v, []).append(i)
    sg_assign = re.compile(r"^\s*" + sgpr + r"\[(\d+)u\] = (.*);$")
    if re.search(r"(?<![\w.])" + sgpr + r"\[(?!\d+u\])[^\]]*\] = ", body):
        return msl, {"sites": 0, "why": "dynamic SGPR index store"}
    vgpr_arrays = arrays - {sgpr}
    const_arrays = set(re.findall(r"^constant spvUnsafeArray<\w+, \d+> (_\d+) = ", msl, re.M))
    push = re.search(r"constant \w+& (_\d+) \[\[buffer", msl[lp:rp])
    push = push.group(1) if push else None
    heap_bases = {v for v, (i, e) in defs.items() if push and re.fullmatch(r"\(ulong\(%s\._m\d+\) << 32ul\) \| ulong\(%s\._m\d+\)" % (push, push), e)}

    def loops_containing(i):
        return [L for L in loops if L[1] < i < L[2]]

    def sg_assigned_in(k, L):
        for j in range(L[1], L[2] + 1):
            mm = sg_assign.match(lines[j])
            if mm and int(mm.group(1)) == k:
                return True
        return False

    memo = {}

    def reaching(k, c, outer):
        key = (k, c)
        if key in memo:
            return memo[key]
        cur = depth[c]
        inner = [L for L in loops_containing(c) if L != outer and outer[1] < L[1]]
        for L in inner:
            if sg_assigned_in(k, L):
                raise Refuse("s%d assigned in an inner loop" % k)
        j = c - 1
        while j > outer[1]:
            l = lines[j]
            if depth[j] > cur:
                mm = sg_assign.match(l)
                if mm and int(mm.group(1)) == k:
                    raise Refuse("s%d conditionally assigned" % k)
            elif depth[j] == cur:
                mm = sg_assign.match(l)
                if mm and int(mm.group(1)) == k:
                    r = ("def", j, mm.group(2))
                    memo[key] = r
                    return r
            if l.strip() == "{" and depth[j] == cur - 1:
                cur -= 1
            j -= 1
        if sg_assigned_in(k, outer):
            raise Refuse("s%d reaches the call around the back edge" % k)
        r = ("entry", None, None)
        memo[key] = r
        return r

    def canon(expr, at, outer, seen):
        expr = expr.strip()
        if re.search(r"(?<![\w.])(%s)\[" % "|".join(re.escape(v) for v in vgpr_arrays), expr) if vgpr_arrays else False:
            raise Refuse("vector register read")
        for cm in re.finditer(r"([A-Za-z_][\w:]*)\s*(?:<[^()]*>)?\(", expr):
            nm = cm.group(1)
            if nm.startswith("_") and re.fullmatch(r"_\d+", nm):
                raise Refuse("call of %s" % nm)
            if nm not in _ALLOWED_CALLS:
                raise Refuse("call of %s" % nm)
        if re.search(r"reinterpret_cast<(?!const device )", expr):
            raise Refuse("non-const pointer")
        for am in re.finditer(r"(?<![\w.])(_\d+)\[", expr):
            if am.group(1) != sgpr and am.group(1) not in const_arrays:
                raise Refuse("array read %s" % am.group(1))
        out = []
        pos = 0
        for sm in re.finditer(r"(?<![\w.])" + sgpr + r"\[(\d+)u\]", expr):
            out.append(expr[pos:sm.start()])
            out.append(sgpr_value(int(sm.group(1)), at, outer, seen))
            pos = sm.end()
        out.append(expr[pos:])
        expr = "".join(out)
        res, pos = [], 0
        for im in re.finditer(r"(?<![\w.\[])(_\d+)\b(?!\[)", expr):
            v = im.group(1)
            res.append(expr[pos:im.start()])
            pos = im.end()
            if v == push or v in heap_bases:
                res.append(v)
                continue
            if v in multi or v not in defs or len(reassigned.get(v, [])) > 0:
                raise Refuse("%s is not an SSA temp" % v)
            di, de = defs[v]
            if di < outer[0] and depth[di] == 1:
                res.append(v)
                continue
            if not (outer[1] < di < outer[2]):
                raise Refuse("%s defined outside the loop body below top level" % v)
            if v in seen:
                raise Refuse("cycle")
            res.append("(" + canon(de, di, outer, seen | {v}) + ")")
        res.append(expr[pos:])
        return "".join(res)

    def sgpr_value(k, at, outer, seen):
        kind, j, e = reaching(k, at, outer)
        if kind == "entry":
            return "%s[%du]@entry" % (sgpr, k)
        return canon(e, j, outer, seen)

    sites, refused, cache = [], {}, {}
    for i, l in calls:
        if l.strip().startswith(("else", "}", "case", "for", "default")):
            refused["call in a header line"] = refused.get("call in a header line", 0) + 1
            continue
        Ls = loops_containing(i)
        outer = [L for L in Ls if L in top]
        if not outer:
            continue
        outer = outer[0]
        for cm in re.finditer(r"(?<![\w.])" + h + r"\(", l):
            a0 = cm.end() - 1
            a1 = _match_paren(l, a0)
            args = _split_args(l[a0 + 1:a1])
            try:
                if len(args) != 9:
                    raise Refuse("signature")
                key = tuple(canon(x, i, outer, frozenset()) for x in args[:8]) + (args[8],)
            except Refuse as e:
                refused[str(e)] = refused.get(str(e), 0) + 1
                continue
            slot = cache.setdefault(key, len(cache))
            if __import__("os").environ.get("CSPEED_HOIST_DEBUG"):
                sys.stderr.write("site line %d slot %d key %s\n" % (i, slot, " | ".join(key[:8])))
            sites.append((i, cm.start(), a1 + 1, slot))
    if not sites:
        return msl, {"sites": 0, "refused": refused}
    by_line = {}
    for i, a, b, slot in sites:
        by_line.setdefault(i, []).append((a, b, slot))
    for i in sorted(by_line, reverse=True):
        l = lines[i]
        ind = re.match(r"^(\s*)", l).group(1)
        pre = []
        for a, b, slot in sorted(by_line[i], reverse=True):
            call = l[a:b]
            pre.insert(0, "%sif (!_lo_v%d)\n%s{\n%s    _lo_r%d = %s;\n%s    _lo_v%d = true;\n%s}" % (
                ind, slot, ind, ind, slot, call, ind, slot, ind))
            l = l[:a] + "_lo_r%d" % slot + l[b:]
        lines[i] = "\n".join(pre + [l])
    first = next(i for i, l in enumerate(lines) if l.strip() == "{")
    decl = ["    uint _lo_r%d = 0u;\n    bool _lo_v%d = false;" % (k, k) for k in range(len(cache))]
    lines[first] = lines[first] + "\n" + "\n".join(decl)
    msl = msl[:bs] + "\n".join(lines) + msl[be:]
    return msl, {"sites": len(sites), "caches": len(cache), "refused": refused, "calls_in_main0": len(calls),
                 "top_loops": len(top)}


def main():
    sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
    src, dst = sys.argv[1:3]
    out, info = lookup_once(open(src).read())
    open(dst, "w").write(out)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
