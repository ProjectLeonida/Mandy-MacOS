#!/usr/bin/env python3
"""desc_slots: the descriptor-table lookups of a translated library read the slot table of GTA6RT_METAL_TABLE_KIND=slots
(d3d12_metal/src/metal_bindless.h bindless::SlotTable) instead of probing the FNV-1a / fmix32 hash table.

Every lookup function (8 key words and the table in, the bindless index out: the FNV-1a loop over 8 probes, plain,
`_mspeed`, lanes-row and fmix32-wrapped shapes) keeps its signature and gets a new body: a multilinear hash of the 8
words (independent multiplies), the header (mask, shift, magic) in one 16-byte load, the home slot and the next one
(48-byte slots, 16-byte aligned: two key loads and one index/flags load each) read at once, and a probe of slots 2..7
only when the home's flags say a key of that home lies there. A table whose magic is not the slot kind's answers 0.

Before a function is rewritten its old body is run (translated statement by statement into Python) against FNV-1a and
fmix32 tables of known keys: a function this pass does not recognise as a lookup, or an FNV basis outside one, fails
the library loudly.

  desc_slots.py rewrite IN.metal OUT.metal [--window 1|2]
  desc_slots.py probetest OUTDIR [--keys N] [--real KEYS_FILE] MSL...   rewritten lookups (compiled as C++) against
                                                                       the CPU SlotTable, random and real keys
  desc_slots.py gputest OUTDIR [--keys N] [--real KEYS_FILE] MSL...     the same lookups as Metal kernels on the GPU
                                                                       (desc_slots_gputest, through tmem_slot.sh)

Stamp option (`rewrite(..., stamp=...)`, off by default; GTA6RT_METAL_DESC_STAMP=1 with GTA6RT_METAL_TABLE_KIND=slots):
a hit whose slot word 10 reads 0 stores 1 there (the word is already in the 16-byte load of index and flags, so the
stamp adds no load; a stamped slot is not written again until the CPU clears it). The table reference loses its const.
A store in a fragment function costs Apple GPUs early depth testing and hidden-surface removal (desc_stamp_ez_probe),
so by default ("nonpixel") fragment libraries are left unstamped (vertex libraries too: a vertex function that
writes device memory was never tried at pipeline creation; world draws use mesh rows); "eft" stamps fragment libraries that neither discard
nor write depth / stencil / sample mask and adds [[early_fragment_tests]] (early-Z kept, HSR lost); "all" stamps every
stage (measurement only).
"""
import os
import random
import re
import subprocess
import sys

FNV_BASIS = "2166136261u"
MAGIC = 0x32544C53
MUL = (0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F, 0x165667B1, 0xD3A2646D, 0xFD7046C5, 0xB55A4F09)
VERSION = 2
STAMP_VERSION = 1
STAMP_MODES = ("nonpixel", "eft", "all")
STAMP_WORD = 10
M32 = 0xFFFFFFFF

_SIG = re.compile(r"^uint (\w+)\(((?:uint \w+, ){7}uint \w+), ((?:const )?device \w+& (\w+))\)$")


def _hit(slot, w2, indent, stamp):
    """The return of a hit at slot expression `slot` whose third 16-byte word is `w2`; with the stamp, word 10 of the
    slot is set when it reads 0."""
    if not stamp:
        return [indent + "return %s.x;" % w2]
    return [indent + "if (%s.z == 0u)" % w2,
            indent + "{",
            indent + "    _sw[12u * %s + %du] = 1u;" % (slot, 16 + STAMP_WORD),
            indent + "}",
            indent + "return %s.x;" % w2]


def body_text(a, t, window, stamp=False, keep_const=False):
    terms = ["%s * 0x%08Xu" % (x, m) for x, m in zip(a, MUL)]
    h = "((%s + %s) + (%s + %s)) + ((%s + %s) + (%s + %s))" % tuple(terms)
    lines = [
        "{",
        "    const device uint4* _sq = reinterpret_cast<const device uint4*>(&%s._m0[0u]);" % t,
    ]
    if stamp and keep_const:
        lines.append("    device uint* _sw = const_cast<device uint*>(reinterpret_cast<const device uint*>(&%s._m0[0u]));" % t)
    elif stamp:
        lines.append("    device uint* _sw = reinterpret_cast<device uint*>(&%s._m0[0u]);" % t)
    lines += [
        "    uint4 _sh = _sq[0u];",
        "    uint4 _sk0 = uint4(%s);" % ", ".join(a[:4]),
        "    uint4 _sk1 = uint4(%s);" % ", ".join(a[4:]),
        "    uint _sx = %s;" % h,
        "    if (_sh.z != 0x%08Xu)" % MAGIC,
        "    {",
        "        return 0u;",
        "    }",
        "    uint _ss = (_sx >> _sh.y) & _sh.x;",
        "    uint4 _sa0 = _sq[3u * _ss + 4u];",
        "    uint4 _sa1 = _sq[3u * _ss + 5u];",
        "    uint4 _sa2 = _sq[3u * _ss + 6u];",
    ]
    if window == 2:
        lines += [
            "    uint _st = (_ss + 1u) & _sh.x;",
            "    uint4 _sb0 = _sq[3u * _st + 4u];",
            "    uint4 _sb1 = _sq[3u * _st + 5u];",
            "    uint4 _sb2 = _sq[3u * _st + 6u];",
        ]
    lines += ["    if (all(_sa0 == _sk0) && all(_sa1 == _sk1))", "    {"]
    lines += _hit("_ss", "_sa2", "        ", stamp) + ["    }"]
    if window == 2:
        lines += ["    if (all(_sb0 == _sk0) && all(_sb1 == _sk1))", "    {"]
        lines += _hit("_st", "_sb2", "        ", stamp) + ["    }"]
    lines += [
        "    if ((_sa2.y & %du) == 0u)" % window,
        "    {",
        "        return 0u;",
        "    }",
        "    for (uint _sd = %du; _sd < 8u; _sd++)" % window,
        "    {",
        "        uint _su = (_ss + _sd) & _sh.x;",
        "        if (all(_sq[3u * _su + 4u] == _sk0) && all(_sq[3u * _su + 5u] == _sk1))",
        "        {",
    ]
    if stamp:
        lines += ["            uint4 _sc2 = _sq[3u * _su + 6u];"] + _hit("_su", "_sc2", "            ", True)
    else:
        lines += ["            return _sq[3u * _su + 6u].x;"]
    lines += [
        "        }",
        "    }",
        "    return 0u;",
        "}",
    ]
    return "\n".join(lines)


# ---- the old body as Python (the semantic check) ----

class U32(int):
    def __new__(cls, v):
        return int.__new__(cls, int(v) & M32)

    def _op(f):
        return lambda a, b: U32(f(int(a), int(b)))
    __add__ = __radd__ = _op(lambda a, b: a + b)
    __sub__ = _op(lambda a, b: a - b)
    __rsub__ = _op(lambda a, b: b - a)
    __mul__ = __rmul__ = _op(lambda a, b: a * b)
    __xor__ = __rxor__ = _op(lambda a, b: a ^ b)
    __and__ = __rand__ = _op(lambda a, b: a & b)
    __or__ = __ror__ = _op(lambda a, b: a | b)
    __rshift__ = _op(lambda a, b: a >> (b & 31))
    __lshift__ = _op(lambda a, b: a << (b & 31))


class _Table:
    def __init__(self, words):
        self._m0 = [U32(w) for w in words]


def _fmix(h):
    h = int(h) & M32
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & M32
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & M32
    h ^= h >> 16
    return U32(h)


def _fnv(k):
    h = 2166136261
    for w in k:
        h = ((h ^ w) * 16777619) & M32
    return h


def to_python(fn_text):
    """The old lookup function as a Python function of (8 words, table). Raises on any statement or expression form
    other than those SPIRV-Cross writes for the lookup (the shape changed: the pass must not guess)."""
    lines = fn_text.strip("\n").split("\n")
    m = _SIG.match(lines[0])
    if not m or lines[1] != "{" or lines[-1] != "}":
        raise ValueError("not a lookup function: " + lines[0][:120])
    args = re.findall(r"uint (\w+)", m.group(2)) + [m.group(4)]
    # tmem's loop cap (a trip counter and "if (++trip > N) { break; }") is far above any probe length: not part of
    # the lookup's answer, so it is left out of the model.
    kept, i = lines[:2], 2
    while i < len(lines) - 1:
        t = lines[i].strip()
        if re.match(r"uint spvLoopTrip\d+ = 0u;$", t):
            i += 1
            continue
        if (re.match(r"if \(\+\+spvLoopTrip\d+ > \d+u\)$", t)
                and [x.strip() for x in lines[i + 1:i + 4]] == ["{", "break;", "}"]):
            i += 4
            continue
        kept.append(lines[i])
        i += 1
    lines = kept + [lines[-1]]

    def expr(e):
        e = re.sub(r"\b(\d+)u\b", r"U32(\1)", e)
        e = e.replace("&&", " and ").replace("||", " or ").replace("true", "True").replace("false", "False")
        if re.search(r"[?:!]|\+\+|--|\bulong\b|\bint\b|/|\._m0\[[^\]]*\]\s*=[^=]", e.replace("!=", "").replace("==", "")):
            raise ValueError("expression form not modelled: " + e[:120])
        return e

    out, depth, pending = ["def f(%s):" % ", ".join(args)], 1, None
    for raw in lines[2:-1]:
        t = raw.strip()
        if t == "{":
            if pending is None:
                raise ValueError("a block with no head")
            out.append("    " * depth + pending)
            depth, pending = depth + 1, None
            continue
        if pending is not None:
            raise ValueError("a head with no block: " + pending)
        if t == "}":
            depth -= 1
            continue
        if t == "for (;;)":
            pending = "while True:"
        elif t.startswith("if (") and t.endswith(")"):
            pending = "if %s:" % expr(t[3:])
        elif t == "else":
            pending = "else:"
        elif t in ("break;", "continue;"):
            out.append("    " * depth + t[:-1])
        elif re.match(r"(\w+)\+\+;$", t):
            v = t[:-3]
            out.append("    " * depth + "%s = %s + U32(1)" % (v, v))
        elif re.match(r"return \w+;$", t):
            out.append("    " * depth + t[:-1])
        elif re.match(r"uint \w+;$", t):
            out.append("    " * depth + "%s = U32(0)" % t[5:-1])
        else:
            a = re.match(r"(?:uint )?(\w+) = (.*);$", t)
            if not a:
                raise ValueError("statement form not modelled: " + t[:120])
            out.append("    " * depth + "%s = U32(%s)" % (a.group(1), expr(a.group(2))))
    if depth != 1:
        raise ValueError("unbalanced blocks")
    env = {"U32": U32, "spvDescriptorFmix32": _fmix}
    exec("\n".join(out), env)  # noqa: S102 - our own translation of a translator-written function
    return env["f"]


def _hash_table(keys, fmix, cap=64):
    t = [0] * (1 + 10 * cap)
    t[0] = cap - 1
    want = {}
    for n, k in enumerate(keys):
        h = _fnv(k)
        h = int(_fmix(h)) if fmix else h
        for p in range(8):
            s = (h + p) & (cap - 1)
            if t[1 + 10 * s + 9]:
                continue
            t[1 + 10 * s:1 + 10 * s + 8] = list(k)
            t[1 + 10 * s + 8] = n + 1
            t[1 + 10 * s + 9] = 0xA11CA7ED
            want[k] = n + 1
            break
    return t, want


_CHECKED = {}


def is_lookup(fn_text):
    """True when the function answers like descriptor_table.h's lookup() for FNV-1a or for fmix32 on every test key."""
    norm = re.sub(r"\b_\d+(_mspeed)?\b", "_", fn_text)
    if norm in _CHECKED:
        return _CHECKED[norm]
    f = to_python(fn_text)
    rng = random.Random(17)
    keys = []
    for i in range(24):
        k = tuple(rng.getrandbits(32) for _ in range(8))
        if i % 3 == 1:
            k = k[:4] + (M32,) * 4
        if i % 3 == 2:
            k = (keys[0][0] ^ (i << 28),) + keys[0][1:]
        keys.append(k)
    absent = [tuple(rng.getrandbits(32) for _ in range(8)) for _ in range(8)]
    ok = False
    for fmix in (False, True):
        words, want = _hash_table(keys, fmix)
        table = _Table(words)
        if all(int(f(*[U32(w) for w in k], table)) == want.get(k, 0) for k in keys + absent):
            ok = True
    _CHECKED[norm] = ok
    return ok


def lookup_spans(text):
    """(start, body start, end, signature match) of every function holding an FNV basis; raises for a basis that is
    not inside such a function."""
    spans = []
    at = 0
    while True:
        i = text.find(FNV_BASIS, at)
        if i < 0:
            break
        head = text.rfind("\n{\n", 0, i)
        start = text.rfind("\n", 0, head) + 1
        end = text.find("\n}\n", i)
        if head < 0 or end < 0:
            raise RuntimeError("desc_slots: an FNV basis at %d outside a function" % i)
        sig = text[start:head]
        m = _SIG.match(sig)
        if not m:
            raise RuntimeError("desc_slots: an FNV basis in a function that is not a lookup: %s" % sig[:160])
        spans.append((start, head + 1, end + 2, m))
        at = end + 2
    return spans


def is_fragment(text):
    return re.search(r"^(?:\[\[\w+\]\]\s*)?fragment ", text, re.M) is not None


def is_vertex(text):
    return re.search(r"^(?:\[\[\w+\]\]\s*)?vertex ", text, re.M) is not None


def eft_safe(text):
    """A fragment library whose results [[early_fragment_tests]] cannot change: no discard, no depth, stencil or
    sample-mask output, no early_fragment_tests already."""
    return not re.search(r"discard_fragment|\[\[depth\(|\[\[stencil\]\]|\[\[sample_mask\]\]|early_fragment_tests", text)


def stamp_plan(text, stamp):
    """(stamp the lookups?, add [[early_fragment_tests]]?) for stamp mode `stamp` (None: no stamp)."""
    if stamp is None:
        return False, False
    if stamp not in STAMP_MODES:
        raise ValueError("stamp %r: one of %s" % (stamp, ", ".join(STAMP_MODES)))
    if stamp == "all" or not (is_fragment(text) or is_vertex(text)):
        return True, False
    if is_vertex(text):
        return False, False
    if stamp == "eft" and eft_safe(text):
        return True, True
    return False, False


def _unconst_table(text, tables):
    for name in sorted(tables):
        if not (text.count("device " + name + "&") + text.count("device " + name + "*")):
            raise RuntimeError("desc_slots stamp: the table type %s vanished" % name)
        text = text.replace("const device " + name + "&", "device " + name + "&")
        text = text.replace("const device " + name + "*", "device " + name + "*")
    return text


def rewrite(text, window=2, noinline=None, stamp=None, report=None, keep_const=False):
    """Returns (text, sites). Raises when a module holds an FNV basis this pass cannot rewrite. `noinline` (None: only
    in a mesh library) turns an always_inline lookup into a called one: on the four lanes-form mesh rows that was 6-24%
    faster on the hit path than inlining it at every one of ~130 call sites; on a compute gather it was slower.
    `stamp` (None: off): see the module notes; `report` (a dict) gets stamped / eft. `keep_const` (measurement only):
    the table keeps its `const device` declarations and the stamp stores through a const_cast."""
    if window not in (1, 2):
        raise ValueError("window 1 or 2")
    stamped, eft = stamp_plan(text, stamp)
    if noinline is None:
        noinline = "[[mesh]]" in text
    spans = lookup_spans(text)
    out, at, tables = [], 0, set()
    for start, body, end, m in spans:
        fn = text[start:end]
        if text[start:end].count(FNV_BASIS) != 1:
            raise RuntimeError("desc_slots: %s holds %d FNV bases" % (m.group(1), text[start:end].count(FNV_BASIS)))
        if not is_lookup(fn):
            raise RuntimeError("desc_slots: %s does not answer as a table lookup" % m.group(1))
        a = re.findall(r"uint (\w+)", m.group(2))
        head = text[at:body]
        if noinline:
            pre = "static inline __attribute__((always_inline))\n"
            if head[: start - at].endswith(pre):
                head = head[: start - at - len(pre)] + "static __attribute__((noinline))\n" + head[start - at:]
        out.append(head)
        out.append(body_text(a, m.group(4), window, stamped, keep_const) + "\n")
        if stamped:
            tables.add(re.match(r"(?:const )?device (\w+)&", m.group(3)).group(1))
        at = end
    out.append(text[at:])
    t = "".join(out)
    if FNV_BASIS in t:
        raise RuntimeError("desc_slots: an FNV basis left after the rewrite")
    if stamped and spans and not keep_const:
        t = _unconst_table(t, tables)
        if eft:
            t, n = re.subn(r"^fragment ", "[[early_fragment_tests]] fragment ", t, flags=re.M)
            if not n:
                raise RuntimeError("desc_slots stamp: no fragment entry for [[early_fragment_tests]]")
    if report is not None:
        report["stamped"] = bool(stamped and spans)
        report["eft"] = bool(eft and stamped and spans)
    return t, len(spans)


# ---- model test: rewritten lookups compiled as C++ against bindless::SlotTable ----

SHIM = r"""
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
typedef std::uint32_t uint;
#define device
#define thread
#define constant
struct bool4 { bool v[4]; };
struct uint4 {
    uint x, y, z, w;
    uint4() : x(0), y(0), z(0), w(0) {}
    uint4(uint a, uint b, uint c, uint d) : x(a), y(b), z(c), w(d) {}
};
static inline bool4 operator==(const uint4& a, const uint4& b) { return {{a.x == b.x, a.y == b.y, a.z == b.z, a.w == b.w}}; }
static inline bool all(const bool4& b) { return b.v[0] && b.v[1] && b.v[2] && b.v[3]; }
static_assert(sizeof(uint4) == 16, "uint4");
struct TableBlock { uint _m0[1]; };
"""

DRIVER = r"""
int main(int argc, char** argv) {
    FILE* f = std::fopen(argv[1], "rb");
    uint nk = 0, nw = 0;
    std::fread(&nk, 4, 1, f);
    std::fread(&nw, 4, 1, f);
    std::vector<uint> rec(std::size_t(nk) * 9);
    std::fread(rec.data(), 4, rec.size(), f);
    std::vector<uint4> buf((nw + 3) / 4);
    std::fread(buf.data(), 4, nw, f);
    std::fclose(f);
    const TableBlock& t = *reinterpret_cast<const TableBlock*>(buf.data());
    unsigned long bad = 0, present = 0;
    for (uint i = 0; i < nk; ++i) {
        const uint* k = &rec[std::size_t(i) * 9];
        const uint got = LOOKUP(k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], t);
        present += k[8] != 0;
        if (got != k[8]) {
            if (++bad <= 4) std::printf("DIFF key %08x.. want %u got %u\n", k[0], k[8], got);
        }
    }
    std::printf("RESULT %u lookups, %lu present, %lu differ\n", nk, present, bad);
    return bad ? 1 : 0;
}
"""

PORT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _cxx_flags():
    import json
    cc = os.path.join(PORT, "build", "metal-play-x86_64", "compile_commands.json")
    for e in json.load(open(cc)):
        if e["file"].endswith("metal_bindless.cpp"):
            import shlex
            args = shlex.split(e["command"])[1:]
            keep, i = [], 0
            while i < len(args):
                if args[i] in ("-o", "-c"):
                    i += 2
                    continue
                keep.append(args[i])
                i += 1
            return keep
    raise RuntimeError("no compile command for metal_bindless.cpp")


def lookup_functions(text):
    """Every rewritten lookup function's text (the slot magic marks them)."""
    fns = []
    for m in re.finditer(r"!= 0x%08Xu\)" % MAGIC, text):
        head = text.rfind("\n{\n", 0, m.start())
        start = text.rfind("\n", 0, head) + 1
        end = text.find("\n}\n", m.start())
        fns.append(text[start:end + 2])
    return fns


def probetest(outdir, msl_paths, keys_n, real, gen_bin=None):
    """Runs every distinct rewritten lookup shape of the MSL files (compiled as C++ with a shim for uint4 / all /
    address spaces) on tables the CPU SlotTable wrote; 0 lookups may differ from SlotTable::lookup()."""
    import gzip
    os.makedirs(outdir, exist_ok=True)
    shapes = {}
    for p in msl_paths:
        text = gzip.open(p, "rt").read() if p.endswith(".gz") else open(p).read()
        for fn in lookup_functions(text):
            shapes.setdefault(re.sub(r"\b_\d+(_mspeed)?\b", "_", fn), fn)
    if not shapes:
        raise SystemExit("no rewritten lookup in the MSL given")
    gen = gen_bin or os.path.join(outdir, "slots_gen")
    if not gen_bin:
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "desc_slots_gen.cpp")
        subprocess.run(["clang++", *_cxx_flags(), "-O1", src, "-o", gen], check=True)
    dumps = []
    for seed in (1, 2, 3):
        d = os.path.join(outdir, "dump%d" % seed)
        cmd = [gen, str(keys_n), str(seed), d] + ([real] if real else [])
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        print(r.stdout.strip(), flush=True)
        dumps.append(d)
    bad = 0
    for n, fn in enumerate(shapes.values()):
        name = re.match(r"uint (\w+)\(", fn.split("\n")[0])
        src = os.path.join(outdir, "shape%d.cpp" % n)
        body = re.sub(r"(?:const )?device \w+& ", "const TableBlock& ", fn, count=1)
        open(src, "w").write(SHIM + "static " + body + "\n#define LOOKUP " + name.group(1) + "\n" + DRIVER)
        exe = src[:-4]
        subprocess.run(["clang++", "-std=c++17", "-O1", src, "-o", exe], check=True)
        for d in dumps:
            r = subprocess.run([exe, d], capture_output=True, text=True)
            print("shape %d %s: %s" % (n, os.path.basename(d), r.stdout.strip().splitlines()[-1]), flush=True)
            bad += r.returncode != 0
    print("probetest: %d shapes x %d tables, %s" % (len(shapes), len(dumps), "0 failed" if not bad else "%d FAILED" % bad))
    return 1 if bad else 0


GPU_KERNEL = """
kernel void k%(n)d(const device uint* keys [[buffer(0)]], const device TableBlock& t [[buffer(1)]],
                  device uint* out [[buffer(2)]], constant uint& nk [[buffer(3)]], uint i [[thread_position_in_grid]])
{
    if (i >= nk)
    {
        return;
    }
    const device uint* k = keys + 9u * i;
    out[i] = %(fn)s(k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], t);
}
"""


def gputest(outdir, msl_paths, keys_n, real, gen_bin, probe_bin):
    """Every distinct rewritten lookup (both windows) compiled by Metal and run on the GPU over the generator's tables."""
    import gzip
    os.makedirs(outdir, exist_ok=True)
    shapes = {}
    for p in msl_paths:
        text = gzip.open(p, "rt").read() if p.endswith(".gz") else open(p).read()
        for window in (1, 2):
            t = rewrite(text, window)[0] if FNV_BASIS in text else text
            for fn in lookup_functions(t):
                shapes.setdefault(re.sub(r"\b_\d+(_mspeed)?\b", "_", fn), fn)
    src = ["#include <metal_stdlib>", "using namespace metal;", "struct TableBlock", "{", "    uint _m0[1];", "};"]
    names = []
    for n, fn in enumerate(shapes.values()):
        name = re.match(r"uint (\w+)\(", fn).group(1)
        body = re.sub(r"(?:const )?device \w+& ", "const device TableBlock& ", fn, count=1)
        body = body.replace("uint " + name + "(", "static uint lk%d(" % n, 1)
        src.append(body)
        src.append(GPU_KERNEL % {"n": n, "fn": "lk%d" % n})
        names.append("k%d" % n)
    sp = os.path.join(outdir, "gputest.metal")
    open(sp, "w").write("\n".join(src) + "\n")
    slot = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tmem_slot.sh")
    bad = 0
    for seed in (1, 2, 3):
        d = os.path.join(outdir, "gdump%d" % seed)
        r = subprocess.run([gen_bin, str(keys_n), str(seed), d] + ([real] if real else []), capture_output=True, text=True)
        print(r.stdout.strip(), flush=True)
        bad += r.returncode != 0
        r = subprocess.run([slot, probe_bin, sp, d] + names, capture_output=True, text=True)
        print(r.stdout.strip(), flush=True)
        bad += r.returncode != 0
        os.remove(d)
    print("gputest: %d shapes x 3 tables on the GPU, %s" % (len(shapes), "0 failed" if not bad else "%d FAILED" % bad))
    return 1 if bad else 0


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["rewrite", "probetest", "gputest"])
    ap.add_argument("args", nargs="+")
    ap.add_argument("--window", type=int, default=2)
    ap.add_argument("--keys", type=int, default=50000)
    ap.add_argument("--real", default=None)
    ap.add_argument("--gen", default=None)
    ap.add_argument("--probe", default=None)
    a = ap.parse_args()
    if a.cmd == "rewrite":
        text, n = rewrite(open(a.args[0]).read(), a.window)
        open(a.args[1], "w").write(text)
        print("desc_slots: %d lookup functions rewritten" % n)
        return 0
    if a.cmd == "gputest":
        return gputest(a.args[0], a.args[1:], a.keys, a.real, a.gen, a.probe)
    return probetest(a.args[0], a.args[1:], a.keys, a.real, a.gen)


if __name__ == "__main__":
    sys.exit(main())
