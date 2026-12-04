import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import spv  # noqa: E402

VERSION = 1
OP_EXT_IMPORT, OP_EXT_INST, OP_BIT_COUNT = 11, 12, 205
FIND_SMSB, FIND_UMSB = 74, 75
MARK = "using namespace metal;\n"
CALL = re.compile(r"(?<![\w.])(popcount|clz)\(")
NAMES = {"popcount": "spvPopcount", "clz": "spvClz"}
INLINE = "static inline __attribute__((always_inline))"
SIZES = ("", "2", "3", "4")


def uses(words):
    glsl = set()
    for i, op, n in spv.insts(words):
        if op == OP_EXT_IMPORT and spv.lit_str(words, i + 2) == "GLSL.std.450":
            glsl.add(words[i + 1])
        elif op == OP_BIT_COUNT:
            return True
        elif op == OP_EXT_INST and n >= 5 and words[i + 3] in glsl and words[i + 4] in (FIND_SMSB, FIND_UMSB):
            return True
    return False


def fn(ret, name, arg, body):
    return "%s %s %s(%s x)\n{\n%s}\n" % (INLINE, ret, name, arg, "".join("    " + l + "\n" for l in body))


def helpers():
    out = ["template<typename T>\n" + fn("T", "spvPopcount", "T", ["return popcount(x);"]),
           "template<typename T>\n" + fn("T", "spvClz", "T", ["return clz(x);"])]
    for n in SIZES:
        u, s = "uint" + n, "int" + n
        out.append(fn(u, "spvPopcount", u, ["return popcount(x & %s(65535u)) + popcount(x >> %s(16u));" % (u, u)]))
        out.append(fn(u, "spvClz", u, ["%s h = x >> %s(16u);" % (u, u),
                                       "return select(clz(x & %s(65535u)), clz(h) - %s(16u), h != %s(0u));" % (u, u, u)]))
        out.append(fn(s, "spvPopcount", s, ["return %s(spvPopcount(%s(x)));" % (s, u)]))
        out.append(fn(s, "spvClz", s, ["return %s(spvClz(%s(x)));" % (s, u)]))
    out.append(fn("ulong", "spvPopcount", "ulong", ["return ulong(spvPopcount(uint(x)) + spvPopcount(uint(x >> 32ul)));"]))
    out.append(fn("ulong", "spvClz", "ulong", ["uint h = uint(x >> 32ul);",
                                               "return ulong(select(spvClz(uint(x)) + 32u, spvClz(h), h != 0u));"]))
    out.append(fn("long", "spvPopcount", "long", ["return long(spvPopcount(ulong(x)));"]))
    out.append(fn("long", "spvClz", "long", ["return long(spvClz(ulong(x)));"]))
    return "\n" + "\n".join(out)


def rewrite(text):
    if "spvPopcount(" in text or "spvClz(" in text:
        return text, 0
    t, n = CALL.subn(lambda m: NAMES[m.group(1)] + "(", text)
    if not n:
        return text, 0
    if MARK not in t:
        raise RuntimeError("wide_bit_ops: no 'using namespace metal;' line to put the helpers after")
    return t.replace(MARK, MARK + helpers(), 1), n
