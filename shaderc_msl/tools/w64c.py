#!/usr/bin/env python3
"""MSL helpers for mesh A/B runs on a captured draw (w64v.py capab), applied identically to every variant after
mspeed.safe + the output capture:

wrap_grid(msl, grid): the program sees the captured draw's grid (1D only): gl_WorkGroupID.x is taken modulo the
  captured group count and gl_NumWorkGroups is the captured grid, so a probe draw of any size runs only the groups the
  title ran (each the same number of times when the probe size is a multiple), every write of the output capture
  repeating the same values.
census(msl): the same program that also records, in the probe's buffer 29 (the trace buffer; words 0-2 = heap range):
  [16] heap loads, [17] loads outside the heap (read 0; their console VAs at [64..127], up to 32), [18] loads in the
  converter's zero range (uncaptured V#s), [19] loads below it (never captured), [20] lookups made; words 1024-65535
  one 9-word entry per bindless lookup (8 key words, the index found; the first 7,168), from word 65536 one bit per
  heap word read. Diagnostic only (its time means nothing).
read_census(path, heap_words): that buffer as a dict ("read_words": the heap word indices read).
"""
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import mspeed  # noqa: E402

VA0 = 0x100000
PAD = 64 << 10
LOG0 = 1024
BITMAP0 = 65536

CENSUS_LDS = r"""
static inline uint mspeed_lds(ulong a, device uint* t)
{
    device atomic_uint* c = reinterpret_cast<device atomic_uint*>(t);
    atomic_fetch_add_explicit(&c[16], 1u, memory_order_relaxed);
    ulong base = (ulong(t[1]) << 32) | ulong(t[0]);
    ulong off = a - base;
    if (a < base || (off >> 2) >= ulong(t[2]) || (a & 3ul) != 0ul)
    {
        uint i = atomic_fetch_add_explicit(&c[17], 1u, memory_order_relaxed);
        if (i < 32u)
        {
            t[64u + 2u * i] = uint(off);
            t[65u + 2u * i] = uint(off >> 32);
        }
        return 0u;
    }
    atomic_fetch_or_explicit(&c[%(bm0)du + uint(off >> 7)], 1u << uint((off >> 2) & 31ul), memory_order_relaxed);
    if (off >= %(va0)dul && off < %(va1)dul)
    {
        atomic_fetch_add_explicit(&c[18], 1u, memory_order_relaxed);
    }
    else if (off < %(va0)dul)
    {
        atomic_fetch_add_explicit(&c[19], 1u, memory_order_relaxed);
    }
    return *(reinterpret_cast<const device uint*>(a));
}

static inline void w64c_lookup(uint k0, uint k1, uint k2, uint k3, uint k4, uint k5, uint k6, uint k7, uint r, device uint* t)
{
    device atomic_uint* c = reinterpret_cast<device atomic_uint*>(t);
    uint i = atomic_fetch_add_explicit(&c[20], 1u, memory_order_relaxed);
    if (i < %(logn)du)
    {
        device uint* e = t + %(log0)du + i * 9u;
        e[0] = k0; e[1] = k1; e[2] = k2; e[3] = k3; e[4] = k4; e[5] = k5; e[6] = k6; e[7] = k7; e[8] = r;
    }
}
""" % {"va0": VA0, "va1": VA0 + PAD, "log0": LOG0, "bm0": BITMAP0, "logn": (BITMAP0 - LOG0) // 9}


def wrap_grid(msl, grid):
    gx, gy, gz = grid
    if gy != 1 or gz != 1:
        raise ValueError("wrap_grid: only 1D captured grids (got %s)" % (grid,))
    s, lp, rp, bs, be = mspeed.functions(msl)["main0"]
    sig = msl[lp:rp]
    wid = "uint3 gl_WorkGroupID [[threadgroup_position_in_grid]]"
    nwg = "uint3 gl_NumWorkGroups [[threadgroups_per_grid]]"
    if sig.count(wid) != 1:
        raise ValueError("wrap_grid: main0 has no %s" % wid)
    if "thread_position_in_grid" in sig or ("threadgroups_per_grid" in sig and nwg not in sig):
        raise ValueError("wrap_grid: main0 reads another grid builtin")
    sig2 = sig.replace(wid, "uint3 gl_WorkGroupID_w64c [[threadgroup_position_in_grid]]")
    decl = "\n    uint3 gl_WorkGroupID = uint3(gl_WorkGroupID_w64c.x %% %du, 0u, 0u);" % gx
    if nwg in sig:
        sig2 = sig2.replace(nwg, "uint3 gl_NumWorkGroups_w64c [[threadgroups_per_grid]]")
        decl += "\n    uint3 gl_NumWorkGroups = uint3(%du, 1u, 1u);" % gx
    if msl[bs:bs + 2] != "{\n":
        raise ValueError("wrap_grid: unexpected main0 body")
    return msl[:lp] + sig2 + msl[rp:bs + 1] + decl + msl[bs + 1:]


def census(msl):
    if msl.count(mspeed.SAFE_HELPER) != 1:
        raise ValueError("census: not an mspeed.safe program")
    msl = msl.replace(mspeed.SAFE_HELPER, CENSUS_LDS, 1)
    msl = msl.replace("const device uint* _mtr", "device uint* _mtr")
    f = mspeed.functions(msl)
    hs = [nm for nm, (s, lp, rp, bs, be) in f.items() if "2166136261u" in msl[bs:be] and nm != "main0"]
    if not hs:
        return msl, 0
    if len(hs) != 1:
        raise ValueError("census: %d hash functions" % len(hs))
    h = hs[0]
    s, lp, rp, bs, be = f[h]
    params = msl[lp + 1:rp - 1]
    names = [p.strip().split()[-1].lstrip("&*") for p in params.split(",")]
    ks = names[:8]
    if not all(re.fullmatch(r"_\d+", k) for k in ks) or not re.match(r"uint\s", msl[s:lp].split("\n")[-1]):
        raise ValueError("census: unexpected hash function signature")
    raw = h + "_w64craw"
    has_mtr = "_mtr" in names
    sig_head = msl[s:lp]
    wrapper = "%s(%s%s)\n{\n    uint r = %s(%s);\n    w64c_lookup(%s, r, _mtr);\n    return r;\n}\n\n" % (
        sig_head, params, "" if has_mtr else ", device uint* _mtr", raw, ", ".join(names), ", ".join(ks))
    msl = msl[:s] + sig_head[:-len(h)] + raw + msl[lp:be] + "\n\n" + wrapper + msl[be:]
    if not has_mtr:
        need = mspeed.callers_closure(msl, {h})
        have = {nm for nm, (s2, lp2, rp2, bs2, be2) in mspeed.functions(msl).items() if "_mtr" in msl[lp2:rp2]}
        add = sorted((need - have - {raw}) | {h})
        msl = _add_arg_only(msl, h)
        add = [n for n in add if n != h]
        msl = mspeed.add_param(msl, add, "device uint* _mtr", "_mtr")
    return msl, 1


def _add_arg_only(msl, name):
    """Calls of `name` (whose definition already takes _mtr last) get the _mtr argument."""
    defs = {mspeed.functions(msl)[name][1]}
    out, i = [], 0
    for m in re.finditer(r"(?<![\w.])" + re.escape(name) + r"\(", msl):
        lp = m.end() - 1
        if lp in defs or lp < i:
            continue
        rp = mspeed.match_paren(msl, lp)
        out.append(msl[i:rp - 1])
        out.append(", _mtr)")
        i = rp
    out.append(msl[i:])
    return "".join(out)


def read_census(path, heap_words):
    raw = open(path, "rb").read()
    t = struct.unpack("<%dI" % (len(raw) // 4), raw)
    n = t[20]
    cap = (BITMAP0 - LOG0) // 9
    look = []
    for i in range(min(n, cap)):
        e = t[LOG0 + 9 * i: LOG0 + 9 * i + 9]
        look.append((tuple(e[:8]), e[8]))
    oor = [t[64 + 2 * i] | (t[65 + 2 * i] << 32) for i in range(min(t[17], 32))]
    read = []
    for i in range(BITMAP0, min(len(t), BITMAP0 + (heap_words + 31) // 32)):
        v = t[i]
        while v:
            b = (v & -v).bit_length() - 1
            read.append((i - BITMAP0) * 32 + b)
            v &= v - 1
    return {"loads": t[16], "loads_out_of_heap": t[17], "loads_zero_range": t[18], "loads_below_va0": t[19],
            "lookups": n, "lookups_kept": len(look), "lookup_log": look, "oor_vas": oor, "read_words": read}


def read_stats(read_words, heap_path, regions):
    """Per captured region (heap segments in capture order, `regions` = the capture's regions in the same order): how
    much of it the program read. Returns totals and, for per-range caps, how many ranges were read past each cap."""
    segs = []
    with open(heap_path, "rb") as f:
        while True:
            h = f.read(12)
            if len(h) < 12:
                break
            off, n = struct.unpack("<QI", h)
            segs.append((off, n))
            f.seek(n, 1)
    if len(segs) != len(regions):
        raise ValueError("heap segments %d != regions %d" % (len(segs), len(regions)))
    import bisect
    starts = [o for o, n in segs]
    per = {}
    zero = 0
    for w in read_words:
        a = w * 4
        i = bisect.bisect_right(starts, a) - 1
        if i < 0 or a >= segs[i][0] + segs[i][1]:
            zero += 1
            continue
        d = per.setdefault(i, [0, 0])
        d[0] += 1
        d[1] = max(d[1], a - segs[i][0] + 4)
    tot = sum(n for o, n in segs)
    out = {"regions": len(segs), "captured_mib": round(tot / 2**20, 2), "regions_read": len(per),
           "tables_read": sum(1 for i in per if regions[i]["kind"] == 0),
           "ranges_read": sum(1 for i in per if regions[i]["kind"] == 1),
           "words_read": sum(d[0] for d in per.values()), "words_read_outside_regions": zero,
           "mib_of_regions_read": round(sum(segs[i][1] for i in per) / 2**20, 2),
           "mib_prefix_needed": round(sum(d[1] for d in per.values()) / 2**20, 3),
           "largest_read_prefix_kib": round(max([d[1] for d in per.values()] or [0]) / 1024.0, 1)}
    for cap_kib in (64, 256, 1024, 4096):
        out["ranges_read_past_%dk" % cap_kib] = sum(1 for i, d in per.items() if regions[i]["kind"] == 1 and d[1] > cap_kib * 1024)
    return out
