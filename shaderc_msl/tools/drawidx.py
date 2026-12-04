#!/usr/bin/env python3
"""Per-draw descriptor resolution (translator-fork --draw-index, round 26): the offline side.

A library translated with --draw-index reads, at each converted T#/S# operand, push word 36 (its layout hash) and push
word 37 + slot (the bindless index) instead of hashing the descriptor's words; the translator exports each slot as the
programs of its words (index.json "draw_index"). This module evaluates those programs as the runtime does
(d3d12_metal/src/metal_draw_index.h) against an input's user data and memory, resolves the words in a descriptor hash
table as the GPU lookup does, and writes the push words.

  drawidx.py words META.json PUSH.json HEAP TABLE [--va0 V] [--code-base C]   print the draw-index words
  drawidx.py table OUT.tsv INDEX.json...                                       the runtime table of the indexes' shaders
"""
import json
import mmap
import struct
import sys

M32 = 0xFFFFFFFF
FNV0, FNVP = 2166136261, 16777619
OP = {1: "c", 2: "ud", 3: "add", 4: "sub", 5: "and", 6: "or", 7: "xor", 8: "andn2", 9: "orn2", 10: "shl",
      11: "shr", 12: "ashr", 13: "mul", 14: "bfe", 15: "bfm", 16: "minu", 17: "maxu", 18: "carry", 19: "borrow",
      20: "addc", 21: "subb", 22: "ld", 23: "bld", 24: "cb"}


class Unreadable(Exception):
    pass


def sext48(v):
    v &= (1 << 48) - 1
    return v - (1 << 48) if v & (1 << 47) else v


def bin_op(k, a, b):
    if k == "add":
        return (a + b) & M32
    if k == "sub":
        return (a - b) & M32
    if k == "and":
        return a & b
    if k == "or":
        return a | b
    if k == "xor":
        return a ^ b
    if k == "andn2":
        return a & ~b & M32
    if k == "orn2":
        return (a | ~b) & M32
    if k == "shl":
        return (a << (b & 31)) & M32
    if k == "shr":
        return a >> (b & 31)
    if k == "ashr":
        return ((a - (1 << 32) if a & 0x80000000 else a) >> (b & 31)) & M32
    if k == "mul":
        return (a * b) & M32
    if k == "bfe":
        off, width = b & 31, min((b >> 16) & 0x7F, 32 - (b & 31))
        return (a >> off) & ((1 << width) - 1)
    if k == "bfm":
        return (((1 << (a & 31)) - 1) << (b & 31)) & M32
    if k == "minu":
        return min(a, b)
    if k == "maxu":
        return max(a, b)
    if k == "carry":
        return (a + b) >> 32
    if k == "borrow":
        return 1 if a < b else 0
    raise KeyError(k)


def address(lo, hi, off, imm):
    return sext48((((hi << 32) | (lo & ~3 & M32)) + (off & ~3 & M32) + imm) & ((1 << 64) - 1))


def run(prog, ud, code_base, read32):
    st, i = [], 0
    while i < len(prog):
        k = OP[prog[i]]
        if k == "c":
            st.append(prog[i + 1])
            i += 2
        elif k == "ud":
            st.append(ud[prog[i + 1]] if prog[i + 1] < len(ud) else 0)
            i += 2
        elif k == "cb":
            v = (code_base + prog[i + 1]) & ((1 << 64) - 1)
            st.append(v & M32 if prog[i + 2] == 0 else v >> 32)
            i += 3
        elif k == "ld":
            imm = prog[i + 1] | (prog[i + 2] << 32)
            off, hi, lo = st.pop(), st.pop(), st.pop()
            st.append(read32(address(lo, hi, off, imm)))
            i += 3
        elif k == "bld":
            imm = prog[i + 1] | (prog[i + 2] << 32)
            off, w2, w1, w0 = st.pop(), st.pop(), st.pop(), st.pop()
            stride = (w1 >> 16) & 0x3FFF
            limit = w2 if stride == 0 else w2 * stride
            o = (off & ~3 & M32) + imm
            if o + 4 > limit:
                st.append(0)
            else:
                st.append(read32(address(w0, w1 & 0xFFFF, off, imm)))
            i += 3
        elif k in ("addc", "subb"):
            c, b, a = st.pop(), st.pop(), st.pop()
            st.append((a + b + c) & M32 if k == "addc" else (a - b - c) & M32)
            i += 1
        else:
            b, a = st.pop(), st.pop()
            st.append(bin_op(k, a, b))
            i += 1
    if len(st) != 1:
        raise ValueError("bad program")
    return st[0]


def parse_slot(text):
    head, _, rest = text.partition(" ")
    n = int(head)
    kind, _, body = rest.partition(" ")
    if kind == "B":
        imm, lo, hi, off = ([int(t) for t in p.split()] for p in body.split("|"))
        return {"n": n, "block": (lo, hi, off, imm[0] | (imm[1] << 32))}
    return {"n": n, "words": [[int(t) for t in p.split()] for p in body.split("|")]}


def slot_words(slot, ud, code_base, read32):
    n = slot["n"]
    if "block" in slot:
        lo, hi, off, imm = slot["block"]
        a = address(run(lo, ud, code_base, read32), run(hi, ud, code_base, read32), run(off, ud, code_base, read32), imm)
        w = [read32(a + 4 * i) for i in range(n)]
    else:
        w = [run(p, ud, code_base, read32) for p in slot["words"]]
    return w + [M32] * (8 - n)


def fnv(words):
    h = FNV0
    for w in words:
        h = ((h ^ w) * FNVP) & M32
    return h


class Table:
    """The FNV-1a descriptor table as binding 2 holds it: word 0 the mask, then 10-word slots (key[8], index, pad)."""

    def __init__(self, path):
        raw = open(path, "rb").read()
        self.w = struct.unpack("<%dI" % (len(raw) // 4), raw)

    def lookup(self, key):
        h = fnv(key)
        mask = self.w[0]
        for k in range(8):
            s = ((h + k) & mask) * 10
            if tuple(self.w[s + 1:s + 9]) == tuple(key):
                return self.w[s + 9]
        return 0


class Heap:
    """A probe's heap: flat (cspeed_capcfg: file offset = VA - va0) or a segment image (mcap_input / w64c probes:
    u64 offset, u32 count, bytes; zeros elsewhere below heap_bytes)."""

    def __init__(self, path, va0=0, heap_bytes=None):
        self.f = open(path, "rb")
        self.m = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        self.va0 = va0
        self.size = heap_bytes
        self.segs = None
        if heap_bytes is not None:
            self.segs, p = [], 0
            while p + 12 <= len(self.m):
                off, n = struct.unpack_from("<QI", self.m, p)
                self.segs.append((off, n, p + 12))
                p += 12 + n
            self.segs.sort()
            self.starts = [x[0] for x in self.segs]

    def read32(self, va):
        o = va - self.va0
        if self.segs is None:
            if va < 0 or o < 0 or o + 4 > len(self.m):
                raise Unreadable(hex(va))
            return struct.unpack_from("<I", self.m, o)[0]
        if o < 0 or o + 4 > self.size:
            raise Unreadable(hex(va))
        import bisect
        k = bisect.bisect_right(self.starts, o) - 1
        out = bytearray(4)
        for b in range(4):
            for kk in (k, k + 1):
                if 0 <= kk < len(self.segs):
                    off, n, at = self.segs[kk]
                    if off <= o + b < off + n:
                        out[b] = self.m[at + o + b - off]
                        break
        return struct.unpack("<I", bytes(out))[0]


def draw_words(meta_di, ud, read32, table, code_base=0, log=None):
    """[hash] + one bindless index a slot (0 = the table has no such key; 0xFFFFFFFF = unreadable: hash path)."""
    out = [meta_di["hash"]]
    for k, text in enumerate(meta_di["slots"]):
        slot = parse_slot(text)
        try:
            key = slot_words(slot, ud, code_base, read32)
            idx = table.lookup(key)
        except Unreadable as e:
            key, idx = None, M32
        if log is not None:
            log.append({"slot": k, "key": key, "index": idx})
        out.append(idx)
    return out


def row_msl(spv_path, name, stage, store_row, msl_passes, tmp, variants=None, sig_path=None, post=None, meta=None):
    """The MSL of a non-mesh row rebuilt from spv_path with the store row's recipe (the prepare options its CAS record
    lists) and then the row's MSL passes (mspeed_passes.PASSES), as cspeed_overlay / the psni rows build them.
    variants: {output variant code: None} of a pixel row that carries them; filled with each variant's compile result
    ("air", "text"), its MSL taken through the same passes and then post(text) (the caller applies its own to the base MSL); sig_path: the corpus SPIR-V (the DXBC
    output signature sits beside it); meta: the CAS record of the row the layer uses (its prepare options), else the
    store row's. Returns (msl, applied passes, prepare passes)."""
    import hashlib
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "d3d12_metal", "tools"))
    import msl_instrument as MI
    import mspeed_passes as MP
    import rehash_world as RW
    import shaderc_msl as R
    import spv
    meta = meta or MI.cas_meta(store_row, stage)
    if not meta:
        raise RuntimeError("no CAS record for the store row")
    opts = RW.opts_of(meta)
    opts.pop("declared_output_variants", None)
    if variants:
        import out_types
        opts["output_variants"] = sorted(variants)
        opts["output_signature"] = out_types.dxbc_targets(R.dxbc_of(sig_path or spv_path))
    elif opts.get("output_variants"):
        raise RuntimeError("output variants are not rebuilt here")
    raw = open(spv_path, "rb").read()
    words = list(struct.unpack("<%dI" % (len(raw) // 4), raw))
    w, rpasses, extra = R.prepare(words, stage, opts)
    os.makedirs(tmp, exist_ok=True)
    base = os.path.join(tmp, hashlib.sha256((name + spv_path).encode()).hexdigest()[:16])
    open(base + ".spv", "wb").write(spv.to_bytes(w))
    rc, o, e, dt = R.run([R.SPIRV_CROSS, base + ".spv", *R.RECIPE["cross"], "--msl-version", str(R.RECIPE["msl_version"]),
                          *extra, "--output", base + ".metal"], R.RECIPE["cross_timeout"])
    if rc != 0:
        raise RuntimeError("spirv-cross failed: " + (e or b"").decode("utf-8", "replace")[-300:])
    text = open(base + ".metal", encoding="utf-8", errors="replace").read()
    fixed, _ = R.msl_fixups(text, rpasses)
    msl = fixed if fixed is not None else text

    def run_passes(msl):
        applied = []
        for p in msl_passes:
            if p not in MP.PASSES:
                continue
            try:
                new, info = MP.PASSES[p](msl)
            except (ValueError, AttributeError, KeyError, IndexError):
                continue
            if new != msl:
                msl = new
                applied.append(p)
        return msl, applied

    msl, applied = run_passes(msl)
    if variants:
        orig = R.msl_fixups

        def fixups(t, ps):
            f, i = orig(t, ps)
            t = run_passes(f if f is not None else t)[0]
            return (post(t) if post else t), i

        plan = R.msl_plan(msl)
        codes = next((p["codes"] for p in rpasses if p["pass"] == "output_variants"), [])
        for code in set(variants) - set(codes):
            del variants[code]
        R.msl_fixups = fixups
        try:
            for code in codes:
                vr = R.output_variant_air(w, code, base, rpasses, extra, plan)
                if vr["status"] != "ok":
                    raise RuntimeError("output variant %s: %s %s" % (code, vr["status"], vr.get("error", "")))
                vr["text"] = open(base + "_o" + code + ".metal", encoding="utf-8", errors="replace").read()
                variants[code] = vr
        finally:
            R.msl_fixups = orig
        for code in codes:
            for ext in (".spv", ".metal"):
                try:
                    os.remove(base + "_o" + code + ext)
                except OSError:
                    pass
    for ext in (".spv", ".metal"):
        try:
            os.remove(base + ext)
        except OSError:
            pass
    return msl, applied, [p["pass"] for p in rpasses]


def table_line(name, di):
    """One line of the runtime's table (GTA6RT_METAL_DRAW_INDEX_TABLE): name, layout hash, the slots."""
    return "%s\t%d\t%s\n" % (name, di["hash"], ";".join(di["slots"]))


def main():
    a = sys.argv[1:]
    if a[0] == "table":
        import os
        with open(a[1], "w") as f:
            for path in a[2:]:
                idx = json.load(open(path))
                part = os.path.basename(os.path.dirname(os.path.abspath(path)))
                for base, m in sorted(idx.items()):
                    di = (m or {}).get("draw_index") if isinstance(m, dict) else None
                    if di and di.get("hash") is not None and di["slots"]:
                        f.write(table_line(("library/" + base) if part == "library" else base, di))
        return
    if a[0] == "words":
        meta = json.load(open(a[1]))
        di = meta.get("draw_index", meta)
        push = json.load(open(a[2]))
        push = push["words"] if isinstance(push, dict) else push
        va0 = int(a[a.index("--va0") + 1], 0) if "--va0" in a else 0
        cb = int(a[a.index("--code-base") + 1], 0) if "--code-base" in a else 0
        heap, table = Heap(a[3], va0), Table(a[4])
        log = []
        w = draw_words(di, push[:32], heap.read32, table, cb, log)
        for x in log:
            print(json.dumps(x))
        print(json.dumps(w))


if __name__ == "__main__":
    main()
