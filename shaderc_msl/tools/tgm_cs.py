#!/usr/bin/env python3
"""Compute kernels over Metal's 32 KiB of threadgroup memory whose LDS allocation is the full 32 KiB (round 21): the
wave64 emulation's exchange buffer (2L + 6W + 7 words, L threads, W = L / 64 waves) moves to a per-dispatch scratch
buffer in device memory, one slice per workgroup at the linear workgroup id, its address in user-data dwords 30-31.

MSL pass `x_buf_push` on the store recipe's MSL (the corpus translation, split_bindings, the recipe's shrink_lds at
the RSRC2 allocation, which cuts nothing here): the threadgroup array becomes `device uint*` (subscripts, atomic
casts and helper parameters follow), every threadgroup barrier already orders device memory (checked). The layer
contract (route x_buf_push), per dispatch of x * y * z groups:
  scratch: words * 4 * x * y * z bytes, device memory, contents need not be initialised (as threadgroup memory)
  user data dword 30 / 31: the scratch's GPU address (low / high), 28: x * y * z, 29: CHECK ^ d30 ^ d31 ^ words
  (dwords 28-31: the kernel's program writes s28-s31 before it reads them; verified on the ISA per kernel)
A workgroup whose check word or group bound does not hold returns at once (no scratch: the kernel does nothing).
Options for the probe only: --arrays lds|both moves the 32 KiB LDS array too (same layout rule, regions in array
order): differential variants for the self-check.

  tgm_cs.py rows OUT NAME... [--arrays xbuf|lds|both]
                                       OUT/overlay.tsv, OUT/tgm_cs.jsonl, OUT/cas (metallib + .metal.gz)
  tgm_cs.py selfcheck OUT NAME [--fill lattice|uniform:WORD|rand[:SEED]] [--heap-mb N] [--runs R] [--negative]
                                       the three placements (and with --negative two broken ones) on one synthetic heap
                                       (NOT a title capture) through tgm_cs_probe, loop cap and guarded accesses compiled
                                       in; OUT/selfcheck.jsonl. Needs the probe slot (tmem_slot.sh, or TGM_SLOT_HELD=1
                                       under slot_lib's slot_take).
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PORT, "d3d12_metal", "tools"))
import mesh_tg_pack as P  # noqa: E402
import mspeed  # noqa: E402
import shaderc_msl as R  # noqa: E402
import spv  # noqa: E402
import port_defaults  # noqa: E402

VERSION = "tgm_cs 1"
PASS = "x_buf_push"
ROUTE = "x_buf_push"
CHECK = 0x7467A11F
SPIRV = port_defaults.spirv_dir()
FSPX = os.path.join(os.path.dirname(SPIRV), "library", "fspx")
DISASM = os.path.join(os.path.dirname(SPIRV), "library", "disasm")


class Refused(Exception):
    pass


def fspx(name):
    return json.load(open(os.path.join(FSPX, os.path.basename(name) + ".json")))


SREG = re.compile(r"\bs(\d+)\b|\bs\[(\d+):(\d+)\]")


def dead_sgprs(name, regs=(28, 29, 30, 31)):
    """Each of `regs` is written before it can be read: walking the straight-line prologue in address order, the first
    instruction that names it is a scalar load or move with it as the destination, and every branch met before that
    instruction is a forward branch whose target is at or before it (byte addresses from the encodings). Anything
    else refuses."""
    insts, addr = [], 0
    for l in open(os.path.join(DISASM, os.path.basename(name) + ".s")):
        if not l.startswith("\t"):
            continue
        text, _, enc = l.partition("; encoding: [")
        n = enc.count("0x")
        insts.append((addr, text.strip()))
        addr += n
    todo = set(regs)
    branches = []
    for at, ln in insts:
        op, _, args = ln.partition(" ")
        if op.startswith("s_cbranch") or op == "s_branch":
            m = re.match(r"(\d+)$", args.strip())
            if not m:
                return False, "branch operand: " + ln
            off = int(m.group(1))
            off = off - 65536 if off >= 32768 else off
            branches.append(at + 4 + 4 * off)
            if off < 0:
                return False, "backward branch before the writes of %s" % sorted(todo)
            continue
        ops = [x.strip() for x in args.split(",")] if args else []
        for k, x in enumerate(ops):
            for m in SREG.finditer(x):
                lo, hi = (int(m.group(1)), int(m.group(1))) if m.group(1) else (int(m.group(2)), int(m.group(3)))
                hit = set(range(lo, hi + 1)) & todo
                if not hit:
                    continue
                if k != 0 or not op.startswith("s_") or not ("load" in op or op.startswith("s_mov")):
                    return False, "s%d first named by: %s" % (sorted(hit)[0], ln)
                if any(t > at for t in branches):
                    return False, "a branch before %s jumps past it" % ln
                todo -= hit
        if not todo:
            return True, None
    return False, "never written: %s" % sorted(todo)


def main0_parts(msl):
    s, lp, rp, bs, be = mspeed.functions(msl)["main0"]
    return s, lp, rp, bs, be


def x_buf_push(msl, sizes):
    """sizes: the element counts of the threadgroup uint arrays to move, in region order."""
    s, lp, rp, bs, be = main0_parts(msl)
    sig, body = msl[lp:rp], msl[bs:be]
    pm = re.search(r"constant (\w+)& (\w+) \[\[buffer\((\d+)\)\]\]", sig)
    if not pm or not re.search(r"struct %s\n\{\n    uint _m0\[32\];" % re.escape(pm.group(1)), msl):
        raise Refused("no push block with 32 user dwords in main0")
    push = pm.group(2)
    if re.search(r"\bsimdgroup_barrier\b|\bsimd_\w+\(|\bquad_\w+\(", msl):
        raise Refused("SIMD-group operations")
    bars = re.findall(r"threadgroup_barrier\(([^)]*)\)", msl)
    if not bars or any("mem_device" not in b for b in bars):
        raise Refused("a threadgroup barrier that does not order device memory")
    names = []
    for n in sizes:
        found = re.findall(r"^    threadgroup spvUnsafeArray<uint, %d> (\w+);$" % n, body, re.M)
        if len(found) != 1:
            raise Refused("%d threadgroup uint[%d] arrays in main0" % (len(found), n))
        names.append(found[0])
    out = msl
    for name, n in zip(names, sizes):
        e = re.escape(name)
        decl = "    threadgroup spvUnsafeArray<uint, %d> %s;" % (n, name)
        param = "threadgroup spvUnsafeArray<uint, %d>& %s" % (n, name)
        uses = len(re.findall(r"(?<![.\w])" + e + r"\b", out))
        n_decl = out.count(decl)
        n_param = len(re.findall(re.escape(param) + r"(?=[,)])", out))
        n_sub = len(re.findall(r"(?<![.\w])" + e + r"\[", out))
        n_arg = len(re.findall(r"(?<=[(,] )" + e + r"(?=[,)])|(?<=\()" + e + r"(?=[,)])", out))
        if n_decl != 1 or n_decl + n_param + n_sub + n_arg != uses:
            raise Refused("%s: %d uses, %d explained" % (name, uses, n_decl + n_param + n_sub + n_arg))
        bad = re.findall(r"\(threadgroup (?!atomic_u?int\*\)&" + e + r"\[)[^)]*\)&" + e + r"\[", out)
        if bad:
            raise Refused("%s: cast %s" % (name, bad[0]))
        out = re.sub(re.escape(param) + r"(?=[,)])", "device uint* %s" % name, out)
        out = out.replace("(threadgroup atomic_uint*)&%s[" % name, "(device atomic_uint*)&%s[" % name)
        out = out.replace("(threadgroup atomic_int*)&%s[" % name, "(device atomic_int*)&%s[" % name)
    s, lp, rp, bs, be = main0_parts(out)
    sig, body = out[lp:rp], out[bs:be]
    extra = []
    wg = re.search(r"uint3 (\w+) \[\[threadgroup_position_in_grid\]\]", sig)
    ng = re.search(r"uint3 (\w+) \[\[threadgroups_per_grid\]\]", sig)
    wgn = wg.group(1) if wg else "tgm_wg"
    ngn = ng.group(1) if ng else "tgm_ng"
    if not wg:
        extra.append("uint3 tgm_wg [[threadgroup_position_in_grid]]")
    if not ng:
        extra.append("uint3 tgm_ng [[threadgroups_per_grid]]")
    total = sum(sizes)
    u = push + "._m0"
    head = ["    const ulong tgm_xa = as_type<ulong>(uint2(%s[30], %s[31]));" % (u, u),
            "    const uint tgm_gi = (%s.z * %s.y + %s.y) * %s.x + %s.x;" % (wgn, ngn, wgn, ngn, wgn),
            "    if (tgm_xa == 0ul || %s[29] != (0x%08xu ^ %s[30] ^ %s[31] ^ %du) || tgm_gi >= %s[28])" % (u, CHECK, u, u, total, u),
            "    {", "        return;", "    }"]
    off = 0
    for name, n in zip(names, sizes):
        decl = "    threadgroup spvUnsafeArray<uint, %d> %s;" % (n, name)
        body = body.replace(decl, "    device uint* %s = reinterpret_cast<device uint*>(tgm_xa) + (ulong(%s[28]) * %du + ulong(tgm_gi) * %du);"
                            % (name, u, off, n), 1)
        off += n
    if not body.startswith("{\n"):
        raise Refused("main0 body")
    body = "{\n" + "\n".join(head) + "\n" + body[2:]
    sig2 = sig if not extra else sig[:-1] + ", " + ", ".join(extra) + sig[-1:]
    out = out[:lp] + sig2 + out[rp:bs] + body + out[be:]
    for name in names:
        if re.search(r"threadgroup[^;\n]*\b%s\b" % re.escape(name), out):
            raise Refused("%s still named in threadgroup memory" % name)
    return out, {"arrays": dict(zip(names, sizes)), "words": total, "push": push}


def store_row(name):
    head, rows = P.manifest_rows()
    if name not in rows:
        raise Refused("no store row")
    return head, rows[name]


def build(out_dir, name, arrays):
    head, row = store_row(name)
    meta = fspx(name)
    L = meta["threads"][0] * meta["threads"][1] * meta["threads"][2]
    xw = 2 * L + 6 * (-(-L // 64)) + 7
    lds_words = meta["lds_bytes"] // 4
    r = {"name": name, "threads": L, "x_buf_words": xw, "lds_words": lds_words, "wave32": meta["wave32"]}
    if meta["wave32"]:
        raise Refused("wave32 kernel: no exchange buffer")
    ok, why = dead_sgprs(name)
    r["sgprs_28_31_dead"] = ok
    if not ok:
        raise Refused("user data dwords 28-31 may be read: " + why)
    raw = open(os.path.join(SPIRV, name + ".spv"), "rb").read()
    words = list(spv.struct.unpack("<%dI" % (len(raw) // 4), raw))
    w0, passes0, extra0 = R.prepare(words, "cs", {})
    key0 = R.cache_key(raw, R.translator_id(SPIRV), passes0, extra0)
    r["store_key_equal"] = key0 == os.path.basename(row[4])[: -len(".metallib")]
    if not r["store_key_equal"]:
        raise Refused("store recipe key %s is not the row's library %s" % (key0, row[4]))
    w, passes, extra = R.prepare(words, "cs", {"shrink_lds": lds_words})
    if w != w0:
        raise Refused("shrink_lds at the RSRC2 allocation changed the module")
    tmp = os.path.join(out_dir, "tmp", str(os.getpid()))
    os.makedirs(tmp, exist_ok=True)
    base = os.path.join(tmp, hashlib.sha256(name.encode()).hexdigest()[:16])
    open(base + ".spv", "wb").write(spv.to_bytes(w))
    rc, o, e, dt = R.run([R.SPIRV_CROSS, base + ".spv", *R.RECIPE["cross"], "--msl-version", str(R.RECIPE["msl_version"]),
                          *extra, "--output", base + ".metal"], R.RECIPE["cross_timeout"])
    if rc != 0:
        raise Refused("spirv-cross: " + (e or b"").decode("utf-8", "replace")[-300:])
    msl = open(base + ".metal", encoding="utf-8", errors="replace").read()
    for x in (".spv", ".metal"):
        os.remove(base + x)
    fixed, _ = R.msl_fixups(msl, passes)
    msl = fixed if fixed is not None else msl
    sizes = {"xbuf": [xw], "lds": [lds_words], "both": [xw, lds_words]}[arrays]
    new, info = x_buf_push(msl, sizes)
    r.update(info)
    plan = R.msl_plan(new)
    if plan.get("sets") or plan.get("other_buffers") or plan.get("textures") or plan.get("samplers"):
        raise Refused("binding plan beyond the push block: %s" % json.dumps(plan)[:300])
    r["push_index"] = plan.get("push")
    key = hashlib.sha256((VERSION + "\n" + arrays + "\n" + new).encode()).hexdigest()
    d = os.path.join(out_dir, "cas", key[:2])
    os.makedirs(d, exist_ok=True)
    lib = os.path.join(d, key + ".metallib")
    if not os.path.exists(lib):
        src = os.path.join(tmp, key[:16] + ".metal")
        open(src, "w").write(new)
        air = src[: -len(".metal")] + ".air"
        rc, o, e, dt = R.run([R.tool("metal"), "-std=" + R.RECIPE["std"], *R.RECIPE["metal"], src, "-o", air],
                             R.RECIPE["metal_timeout"])
        if rc != 0:
            raise Refused("metal: " + (e or b"").decode("utf-8", "replace")[-600:])
        part = "%s.%d.part" % (lib, os.getpid())
        rc, o, e, dt = R.run([R.tool("metallib"), air, "-o", part], R.RECIPE["metal_timeout"])
        if rc != 0:
            raise Refused("metallib failed")
        with gzip.open(os.path.join(d, key + ".metal.gz"), "wb", compresslevel=1) as g:
            g.write(new.encode())
        os.replace(part, lib)
        for x in (src, air):
            if os.path.exists(x):
                os.remove(x)
    r.update(status="ok", key=key, metallib=lib, passes=[p["pass"] for p in passes] + [PASS])
    return r


def overlay_row(row, r):
    f = list(row) + ["-"] * max(0, 29 - len(row))
    f[1] = r["key"]
    f[4] = os.path.relpath(r["metallib"], P.STORE_ROOT)
    f[5] = str(r["push_index"])
    f[8] = ",".join(r["passes"])
    f[26], f[27], f[28] = ROUTE, str(r["words"]), "-1"
    return f


def rows(out_dir, names, arrays):
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    head, store = P.manifest_rows()
    res = []
    for n in names:
        try:
            res.append(build(out_dir, n, arrays))
        except (Refused, RuntimeError, ValueError, OSError) as e:
            res.append({"name": n, "status": "refused", "error": str(e)[:400]})
        print(json.dumps({k: v for k, v in res[-1].items() if k != "metallib"}), flush=True)
    with open(os.path.join(out_dir, "tgm_cs.jsonl"), "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    ok = [r for r in res if r["status"] == "ok"]
    rel_root = os.path.relpath(P.STORE_ROOT, out_dir)
    with open(os.path.join(out_dir, "overlay.tsv.part"), "w") as f:
        for h in head:
            f.write(re.sub(r"root=\S+", "root=" + rel_root, h) if "root=" in h else h)
        for r in ok:
            f.write("\t".join(overlay_row(store[r["name"]], r)) + "\n")
    os.replace(os.path.join(out_dir, "overlay.tsv.part"), os.path.join(out_dir, "overlay.tsv"))
    print("# %d of %d rows -> %s" % (len(ok), len(names), os.path.join(out_dir, "overlay.tsv")), file=sys.stderr)
    return 0 if len(ok) == len(names) else 1


SAFE = r"""
static inline ulong tgm_safe(ulong a, device atomic_uint* t)
{
    const device uint* w = reinterpret_cast<const device uint*>(t);
    const ulong lo = (ulong(w[1]) << 32) | ulong(w[0]);
    const ulong hi = (ulong(w[3]) << 32) | ulong(w[2]);
    if (a >= lo && a + 64ul <= hi && (a & 3ul) == 0ul)
    {
        return a;
    }
    const uint i = atomic_fetch_add_explicit(&t[6], 1u, memory_order_relaxed);
    if (i < 8u)
    {
        atomic_store_explicit(&t[8u + 2u * i], uint(a - lo), memory_order_relaxed);
        atomic_store_explicit(&t[9u + 2u * i], uint((a - lo) >> 32), memory_order_relaxed);
    }
    return (ulong(w[5]) << 32) | ulong(w[4]);
}
"""
CASTS = ("reinterpret_cast<device spvUnsafeArray<uint, 1>*>(", "reinterpret_cast<device uint*>(")


def safe_cs(msl):
    """Probe only: every raw memory access of the translation (the two pointer casts it prints) goes through
    tgm_safe: inside the probe heap as is, anywhere else to a sink (counted). Buffer 29 holds the range."""
    out, i, n = [], 0, 0
    while True:
        hits = [(msl.find(c, i), c) for c in CASTS]
        hits = [(p, c) for p, c in hits if p >= 0]
        if not hits:
            out.append(msl[i:])
            break
        p, c = min(hits)
        lp = p + len(c) - 1
        rp = mspeed.match_paren(msl, lp)
        out.append(msl[i:lp + 1])
        out.append("tgm_safe(%s, _tgm))" % msl[lp + 1:rp - 1])
        i = rp
        n += 1
    msl = "".join(out)
    others = re.findall(r"reinterpret_cast<(?:const )?device [^>]*>\((?!tgm_safe\()", msl)
    if [o for o in others if "const device uint*" not in o]:
        raise Refused("unguarded pointer cast: " + others[0])
    msl = msl.replace("using namespace metal;\n", "using namespace metal;\n" + SAFE, 1)
    f = mspeed.functions(msl)
    users = [nm for nm, (s, lp, rp, bs, be) in f.items() if nm != "main0" and "tgm_safe(" in msl[bs:be] and nm != "tgm_safe"]
    msl = mspeed.add_param(msl, sorted(mspeed.callers_closure(msl, set(users))), "device atomic_uint* _tgm", "_tgm")
    s, lp, rp, bs, be = mspeed.functions(msl)["main0"]
    return msl[:rp - 1] + ", device atomic_uint* _tgm [[buffer(29)]]" + msl[rp - 1:], n


def store_msl(name):
    meta = fspx(name)
    raw = open(os.path.join(SPIRV, name + ".spv"), "rb").read()
    words = list(spv.struct.unpack("<%dI" % (len(raw) // 4), raw))
    w, passes, extra = R.prepare(words, "cs", {"shrink_lds": meta["lds_bytes"] // 4})
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "m.spv"), "wb").write(spv.to_bytes(w))
        rc, o, e, dt = R.run([R.SPIRV_CROSS, os.path.join(d, "m.spv"), *R.RECIPE["cross"], "--msl-version",
                              str(R.RECIPE["msl_version"]), *extra, "--output", os.path.join(d, "m.metal")], 300)
        if rc != 0:
            raise Refused("spirv-cross failed")
        msl = open(os.path.join(d, "m.metal")).read()
    fixed, _ = R.msl_fixups(msl, passes)
    return fixed if fixed is not None else msl


VA0 = 0x100000
W3 = 0x11014FAC


def lattice_heap(path, nbytes, seed):
    """Every 16-byte slot is a buffer V# (stride 16, 256 records) of a window inside the heap; windows spread by a
    multiplicative step so tables, data and nested tables all decode to in-heap descriptors."""
    import struct
    slots = nbytes // 16
    span = (nbytes - 0x10000) // 16
    out = bytearray(nbytes)
    for k in range(slots):
        base = VA0 + 0x8000 + ((k * 4099 + seed) % span) * 16
        struct.pack_into("<IIII", out, 16 * k, base & 0xFFFFFFFF, ((base >> 32) & 0xFFFF) | (16 << 16), 256, W3)
    open(path, "wb").write(out)


SHAPES = {
    "library/lib_cs_03098": {"ptr": [4, 5, 8], "small": {6: 1, 7: 2}, "groups": [4, 1, 1]},
    "library/lib_cs_03100": {"ptr": [4, 5, 8], "small": {6: 1, 7: 2}, "groups": [4, 1, 1]},
    "library/lib_cs_03148": {"ptr": [4, 5, 7], "small": {6: 1}, "groups": [2, 1, 2]},
    "library/lib_cs_03149": {"ptr": [4, 5, 7], "small": {6: 1}, "groups": [2, 1, 2]},
}


def uniform_heap(path, nbytes, word):
    """Every word the same: as a pointer (va0 0) it names a word inside the heap, as a V# a window inside it (low
    16 bits of the second word 0), as a count it bounds every loop at word / threads trips."""
    import struct
    open(path, "wb").write(struct.pack("<I", word) * (nbytes // 4))


def rand_heap(path, nbytes, seed):
    """Every word 0x00800000 + (k << 16), k random in 0..127: as a pointer (va0 0) inside a heap of 16 MiB or more, as
    a V# a window inside it (low 16 bits of every word 0), as a float a distinct normal value (non-degenerate
    geometry); counts are 8-16 M (loops end at the compiled-in cap)."""
    import random
    import struct
    if nbytes < (16 << 20) + (1 << 20):
        raise Refused("rand heap needs more than 16 MiB")
    rng = random.Random(seed)
    open(path, "wb").write(b"".join(struct.pack("<I", 0x00800000 + (rng.randrange(128) << 16)) for _ in range(nbytes // 4)))


def selfcheck(out_dir, name, heap_mb=4, runs=2, fill="lattice", negative=False):
    """Differential self-check on a synthetic input (NOT a title capture): the kernel with its exchange buffer in
    device memory (the row), with its LDS array in device memory instead (exchange buffer in threadgroup memory, the
    original placement) and with both in device memory, each twice on identical copies of one synthetic heap; the
    heap after every run is compared word for word."""
    import subprocess
    out_dir = os.path.abspath(out_dir)
    meta = fspx(name)
    L = meta["threads"][0] * meta["threads"][1] * meta["threads"][2]
    xw, lw = 2 * L + 6 * (-(-L // 64)) + 7, meta["lds_bytes"] // 4
    ok, why = dead_sgprs(name)
    if not ok:
        raise Refused(why)
    base = store_msl(name)
    import tmem
    capped, ncap = tmem.loop_cap(base)
    guarded, nsafe = safe_cs(capped)
    libs, words = [], []
    d = os.path.join(out_dir, "lib")
    os.makedirs(d, exist_ok=True)
    tag = os.path.basename(name)
    variants = [("xbuf", [xw]), ("lds", [lw]), ("both", [xw, lw])] + ([("negative", [xw]), ("halfshift", [xw])] if negative else [])
    for arrays, sizes in variants:
        msl, info = x_buf_push(guarded, sizes)
        if arrays == "negative":
            k = msl.count("ulong(tgm_gi) * %du)" % xw)
            if k != 1:
                raise Refused("negative control: %d slice expressions" % k)
            msl = msl.replace("ulong(tgm_gi) * %du)" % xw, "ulong(0u) * %du)" % xw)
        if arrays == "halfshift":
            lid = re.search(r"uint3 (\w+) \[\[thread_position_in_threadgroup\]\]", msl)
            if not lid or msl.count("ulong(tgm_gi) * %du)" % xw) != 1:
                raise Refused("halfshift control: no thread position or slice expression")
            msl = msl.replace("ulong(tgm_gi) * %du)" % xw, "ulong(tgm_gi) * %du + ulong((%s.x >> 5u) & 1u))" % (xw, lid.group(1)))
        src = os.path.join(d, "%s.%s.metal" % (tag, arrays))
        with open(src, "w") as f:
            f.write(msl)
        mspeed.build_lib(src, src[: -len(".metal")] + ".metallib")
        os.remove(src)
        libs.append(src[: -len(".metal")] + ".metallib")
        words.append(sum(sizes))
    shape = SHAPES[name]
    heap = os.path.join(out_dir, "%s.heap" % tag)
    va0 = VA0
    if fill == "lattice":
        lattice_heap(heap, heap_mb << 20, 7)
    elif fill.startswith("rand"):
        va0 = 0
        rand_heap(heap, heap_mb << 20, int(fill.split(":")[1]) if ":" in fill else 7)
    else:
        va0 = 0
        uniform_heap(heap, heap_mb << 20, int(fill.split(":")[1], 0))
    user = [0] * 32
    for i, k in enumerate(shape["ptr"]):
        user[k] = va0 + 0x1000 * (i + 1)
    for k, v in shape["small"].items():
        user[k] = v
    job = {"libs": libs, "words": words, "heap": heap, "va0": va0, "user": user, "push_index": 0,
           "groups": shape["groups"], "threads": meta["threads"], "runs": runs, "max_ms": 2000}
    jp = os.path.join(out_dir, "%s.job.json" % tag)
    json.dump(job, open(jp, "w"), indent=1)
    import tgm_split
    r = subprocess.run(tgm_split.slot_prefix() + [os.path.join(PORT, "build", "r21-tgmem-x86_64", "probe", "gta6rt_tgm_cs_probe"), jp],
                       capture_output=True, text=True)
    res = {"name": name, "fill": fill, "loop_caps": ncap, "guarded_accesses": nsafe, "groups": shape["groups"], "user": user,
           "heap_mb": heap_mb, "rc": r.returncode, "lines": r.stdout.splitlines(), "stderr": r.stderr[-600:]}
    os.remove(heap)
    with open(os.path.join(out_dir, "selfcheck.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    print(r.stdout + r.stderr[-600:])
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("rows")
    a.add_argument("out")
    a.add_argument("names", nargs="+")
    a.add_argument("--arrays", choices=("xbuf", "lds", "both"), default="xbuf")
    b = sub.add_parser("selfcheck", help="differential self-check on a synthetic lattice heap (not a title capture)")
    b.add_argument("out")
    b.add_argument("name")
    b.add_argument("--heap-mb", type=int, default=4)
    b.add_argument("--runs", type=int, default=2)
    b.add_argument("--fill", default="lattice", help="lattice | uniform:WORD | rand[:SEED] (heap at VA 0)")
    b.add_argument("--negative", action="store_true", help="also a broken variant: every workgroup on slice 0")
    args = ap.parse_args()
    if args.cmd == "rows":
        return rows(args.out, args.names, args.arrays)
    if args.cmd == "selfcheck":
        return selfcheck(args.out, args.name, args.heap_mb, args.runs, args.fill, args.negative)


if __name__ == "__main__":
    sys.exit(main())
