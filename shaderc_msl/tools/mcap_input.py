#!/usr/bin/env python3
"""A mesh draw captured in the title (MSCAP001 + .tex, GTA6RT_METAL_MS_CAPTURE) as an input of the mesh probes, in the
fol_* format the mesh-speed tools read (sstruct.mesh_job: NAME.push.json, NAME.heap, NAME.hash) plus NAME.meta.json.

The captured regions are laid out again in one heap (console VA = heap offset from 0x100000; a 64 KiB zero range at
0x100000 stands in for every V# whose range was not captured), the user-data words that named a captured table and the
V#s in the tables are rebased onto it, and the bindless table gets: every T# of the tables the layer had bound (an
index each; a captured texture is named for that index in NAME.meta.json "cap_textures", a bound one that was not captured
keeps the probe's synthetic texture), no entry for a T# the layer had not bound (it read the fallback, index 0), and
every 16-byte window as an S# key (as cspeed_capcfg.py). The table doubles until every T# key sits within the
lookup's 8 probes; 16-byte windows that FNV-1a clusters (words differing only in high bits) may stay unplaced and are
counted ("sharp16_windows_unplaced": every sampler slot of the probes is the same sampler, so a miss there changes no
output); "at_first_size" reports the losses of the first size.

  mcap_input.py CAPTURE.mscap OUT_PREFIX [--hash fnv1a|fnv1a_fmix32] [--all-tsharps]
  mcap_input.py --check OUT_PREFIX     every V# of the rebased tables names heap bytes equal to the capture's range, every
                                       indexed T# is found by the hash, every user-data pointer lands on its table
--hash: the bindless hash the probed libraries use (default: the one the title's table used at the capture).

NAME.meta.json: heap_bytes, grid (the draw's groups; an indirect draw's first record), textures (K for the probe's
argument arrays), owner (the mesh stage the input belongs to: only that shader may run it), split, generation,
cap_textures, and what was rebased. --all-tsharps: every T#-looking window gets an index (no .tex: always).

Version-2 captures (MSCAP002) name each table's user-data word: a table a word pair named (a 48-bit pointer) gets
both words rebased, the high word's low 16 bits as the program reads them ("user_data_pairs_rebased"). A V# range
kept in part (its "full" length past the captured bytes) is laid out with zeros after the captured prefix up to 16
MiB; a V# longer than that gets its record count cut to what is laid out ("vsharps_clamped"). Blobs are read from
<capture dir>/blobs (capfile.py; GTA6RT_CAPTURE_BLOBS when they moved).
"""
import argparse
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import capfile  # noqa: E402

FNV0, FNVP = 2166136261, 16777619
VA0 = 0x100000
PAD = 64 << 10
M32 = 0xFFFFFFFF


def fnv(words, fmix):
    h = FNV0
    for w in words:
        h = ((h ^ w) * FNVP) & M32
    if fmix:
        h ^= h >> 16
        h = (h * 0x85EBCA6B) & M32
        h ^= h >> 13
        h = (h * 0xC2B2AE35) & M32
        h ^= h >> 16
    return h


def valid_swizzle(w3):
    return all(((w3 >> (3 * i)) & 7) not in (2, 3) for i in range(4))


def vsharp(words):
    w0, w1, w2, w3 = words
    if (w3 >> 30) & 3 or not valid_swizzle(w3) or not w2:
        return None
    addr = ((w1 & 0xFFFF) << 32) | w0
    if addr & (1 << 47):
        addr -= 1 << 48
    stride = (w1 >> 16) & 0x3FFF
    return addr, (stride * w2 if stride else w2)


ROOM_MAX = 16 << 20


def room(r):
    """Heap bytes a region is laid out with: its bytes, or for a range kept in part its full length up to 16 MiB."""
    return max(len(r["data"]), min(r.get("full", 0), ROOM_MAX))


def build(cap, tex, hash_kind, all_tsharps):
    regions = cap["regions"]
    layout, at = {}, VA0 + PAD
    for r in regions:
        layout[r["va"]] = at
        at += (room(r) + PAD + 4095) & ~4095
    heap_bytes = at
    patched = uncaptured = clamped = 0
    for r in regions:
        if r["kind"] != 0:
            continue
        d = r["data"]
        for o in range(0, len(d) - 15, 16):
            w = list(struct.unpack_from("<4I", d, o))
            v = vsharp(w)
            if not v or v[0] < 0x10000:
                continue
            new = None
            stride = (w[1] >> 16) & 0x3FFF
            for q in regions:
                if q["kind"] != 1 or q["va"] != v[0]:
                    continue
                if room(q) >= ((v[1] + 3) & ~3):
                    new = layout[q["va"]]
                elif q.get("full", 0) > len(q["data"]):
                    new = layout[q["va"]]
                    w[2] = min(w[2], (room(q) // stride) if stride else room(q))
                    clamped += 1
                break
            if new is None:
                if v[1] > (1 << 32):
                    continue
                new = VA0
                w[2] = min(w[2], (PAD // stride) if stride else PAD)
                uncaptured += 1
            else:
                patched += 1
            w[0] = new & M32
            w[1] = (w[1] & 0xFFFF0000) | ((new >> 32) & 0xFFFF)
            struct.pack_into("<4I", d, o, *w)
    ud = list(cap["user_data"])
    tables = {r["va"]: r for r in regions if r["kind"] == 0}
    rebased_ud = []
    pairs_rebased = []
    hi_pairs = []
    for r in tables.values():
        if not r.get("pair"):
            continue
        i = r["word"]
        new = layout[r["va"]]
        ud[i] = (new & M32 & ~3) | (ud[i] & 3)
        ud[i + 1] = (ud[i + 1] & 0xFFFF0000) | ((new >> 32) & 0xFFFF)
        pairs_rebased.append([i, i + 1])
    paired = {w for p in pairs_rebased for w in p}
    for i in range(32):
        t = ud[i] & ~3
        if i not in paired and t in tables and not tables[t].get("pair"):
            ud[i] = layout[t] | (ud[i] & 3)
            rebased_ud.append(i)
            if i < 31 and 0 < cap["user_data"][i + 1] <= 0xFFFF:
                hi_pairs.append(i)
    by_key = {}
    if tex:
        for n, e in enumerate(tex["entries"]):
            by_key[tuple(e["key"])] = (n, e)
    keys, slots, synthetic, fallback = [], {}, 0, 0
    index_of = {}
    for r in tables.values():
        d = r["data"]
        orig = None
        for o in range(0, len(d) - 31, 16):
            w = list(struct.unpack_from("<8I", d, o))
            if not (((w[3] >> 28) & 0xF) >= 8 and valid_swizzle(w[3])):
                continue
            if orig is None:
                orig = next(q for q in cap["_orig"] if q["va"] == r["va"])["data"]
            k0 = tuple(struct.unpack_from("<8I", orig, o))
            hit = by_key.get(k0)
            if not all_tsharps and tex is not None and (hit is None or hit[1]["status"] == "unbound"):
                fallback += 1
                continue
            key = tuple(w)
            if key in index_of:
                continue
            index_of[key] = len(index_of) + 1
            keys.append((list(key), index_of[key]))
            if hit and hit[1]["status"] == "captured":
                slots[str(index_of[key])] = hit[0]
            else:
                synthetic += 1
    ntex = len(index_of) + 1
    for r in tables.values():
        d = r["data"]
        for o in range(0, len(d) - 15, 16):
            w = list(struct.unpack_from("<4I", d, o)) + [M32] * 4
            keys.append((w, 1 + (o // 16) % max(1, min(15, ntex - 1))))
    fmix = hash_kind == "fnv1a_fmix32"
    nslots = 1 << (2 * max(1, len(keys))).bit_length()
    first_lost = None
    while True:
        table = [0] * (1 + nslots * 10 + 10)
        table[0] = nslots - 1
        used, lost, lost_t, lost_s = set(), 0, set(), set()
        for key, val in keys:
            h = fnv(key, fmix)
            for p in range(8):
                s = (h + p) & (nslots - 1)
                if s in used and table[s * 10 + 1:s * 10 + 9] == key:
                    break
                if s not in used:
                    used.add(s)
                    table[s * 10 + 1:s * 10 + 9] = key
                    table[s * 10 + 9] = val
                    break
            else:
                lost += 1
                (lost_s if key[4:] == [M32] * 4 else lost_t).add(tuple(key))
        if first_lost is None:
            first_lost = {"keys_lost": lost, "tsharps_lost": len(lost_t), "sharp16_windows_lost": len(lost_s),
                          "nslots": nslots}
        if not lost_t:
            break
        if nslots >= 1 << 22:
            raise SystemExit("bindless table: %d T# keys still lost at %d slots" % (len(lost_t), nslots))
        nslots *= 2
    heap = bytearray()
    for r in regions:
        heap += struct.pack("<QI", layout[r["va"]], len(r["data"])) + bytes(r["data"])
    return {"heap": heap, "heap_bytes": heap_bytes, "user_data": ud, "table": table, "slots": slots, "ntex": ntex,
            "stats": {"vsharps_rebased": patched, "vsharps_uncaptured": uncaptured, "vsharps_clamped": clamped,
                      "user_data_rebased": rebased_ud, "user_data_pairs_rebased": pairs_rebased,
                      "ranges_in_part": sum(1 for r in regions if r["kind"] == 1 and r.get("full", 0) > len(r["data"])),
                      "tsharps_indexed": len(index_of), "tsharps_captured": len(slots),
                      "tsharps_synthetic": synthetic, "tsharps_fallback": fallback, "keys": len(keys),
                      "keys_lost": lost, "tsharps_lost": len(lost_t), "sharp16_windows_unplaced": len(lost_s),
                      "sharp16_unplaced_sample": [[hex(x) for x in k[:4]] for k in sorted(lost_s)[:4]],
                      "nslots": nslots, "at_first_size": first_lost,
                      "user_data_hi_pairs": hi_pairs}}


def lookup(table, key, fmix):
    mask = table[0]
    h = fnv(key, fmix)
    for p in range(8):
        s = (h + p) & mask
        if table[s * 10 + 1:s * 10 + 9] == list(key):
            return table[s * 10 + 9]
    return 0


def check(prefix):
    meta = json.load(open(prefix + ".meta.json"))
    cap = capfile.read_ms(meta["source"])
    raw = open(prefix + ".heap", "rb").read()
    heap = bytearray(meta["heap_bytes"])
    at = 0
    while at < len(raw):
        off, n = struct.unpack_from("<QI", raw, at)
        heap[off:off + n] = raw[at + 12:at + 12 + n]
        at += 12 + n
    table = list(struct.unpack("<%dI" % (len(open(prefix + ".hash", "rb").read()) // 4), open(prefix + ".hash", "rb").read()))
    push = json.load(open(prefix + ".push.json"))
    fmix = meta["hash"] == "fnv1a_fmix32"
    ranges = {r["va"]: bytes(r["data"]) for r in cap["regions"] if r["kind"] == 1}
    tables = [r for r in cap["regions"] if r["kind"] == 0]
    bad, vs, ts = [], 0, 0
    named = [(i, False) for i in meta["user_data_rebased"]] + [(p[0], True) for p in meta.get("user_data_pairs_rebased", [])]
    for i, pair in named:
        if pair:
            t = next(r for r in tables if r.get("pair") and r["word"] == i)
            new = (push[i] & ~3) | ((push[i + 1] & 0xFFFF) << 32)
        else:
            t = next(r for r in tables if r["va"] == cap["user_data"][i] & ~3)
            new = push[i] & ~3
        if heap[new:new + 64] != bytes(t["data"][:64]) and not any(
                vsharp(struct.unpack_from("<4I", t["data"], o)) for o in range(0, 64, 16)):
            bad.append("s%d%s: table not at its rebased address" % (i, " (pair)" if pair else ""))
        for o in range(0, len(t["data"]) - 15, 16):
            v0 = vsharp(struct.unpack_from("<4I", t["data"], o))
            if not v0 or v0[0] < 0x10000 or v0[0] not in ranges:
                continue
            n = min(len(ranges[v0[0]]), v0[1])
            v1 = vsharp(struct.unpack_from("<4I", heap, new + o))
            vs += 1
            if not v1 or heap[v1[0]:v1[0] + n] != ranges[v0[0]][:n]:
                bad.append("s%d+0x%x: V# does not name the captured range" % (i, o))
    for idx in meta.get("cap_textures", {}).get("slots", {}):
        ts += 1
        found = any(table[s * 10 + 9] == int(idx) and lookup(table, table[s * 10 + 1:s * 10 + 9], fmix) == int(idx)
                    for s in range(table[0] + 1))
        if not found:
            bad.append("texture index %s not found by the hash" % idx)
    print(json.dumps({"vsharps_checked": vs, "texture_indices_checked": ts, "problems": bad[:10]}))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cap")
    ap.add_argument("out")
    ap.add_argument("--hash", choices=["fnv1a", "fnv1a_fmix32"])
    ap.add_argument("--all-tsharps", action="store_true")
    if len(sys.argv) == 3 and sys.argv[1] == "--check":
        return check(sys.argv[2])
    a = ap.parse_args()
    cap = capfile.read_ms(a.cap)
    if not a.hash:
        a.hash = ["fnv1a", "fnv1a_fmix32"][cap["hash_kind"]] if cap["hash_kind"] < 2 else "fnv1a"
    cap["_orig"] = [{"va": r["va"], "data": bytes(r["data"])} for r in cap["regions"]]
    tp = capfile.tex_beside(a.cap)
    tex = capfile.read_tex(tp) if tp else None
    b = build(cap, tex, a.hash, a.all_tsharps)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    open(a.out + ".heap", "wb").write(b["heap"])
    open(a.out + ".hash", "wb").write(struct.pack("<%dI" % len(b["table"]), *b["table"]))
    json.dump(b["user_data"] + [0, 0, 0, 0], open(a.out + ".push.json", "w"))
    captured_kind = ["fnv1a", "fnv1a_fmix32"][cap["hash_kind"]] if cap["hash_kind"] < 2 else "?"
    meta = {"label": cap["label"], "owner": cap["label"].split(",")[0], "heap_bytes": b["heap_bytes"],
            "grid": cap["groups"], "grid_1d": cap["groups"][1] == 1 and cap["groups"][2] == 1,
            "indirect": cap["indirect"], "split": cap["split"], "textures": b["ntex"],
            "generation": cap["generation"], "hash": a.hash, "hash_in_title": captured_kind,
            "table_kind_in_title": ["hash", "slots"][cap["table_kind"]] if cap["table_kind"] < 2 else "?",
            "stride": cap["stride"], "max_count": cap["max_count"], "count_value": cap["count_value"],
            "args_words": list(struct.unpack("<%dI" % (len(cap["args"]) // 4), cap["args"])),
            "source": os.path.abspath(a.cap), "capture_version": cap["version"]}
    for k in ("words", "flags", "pairs", "unproven", "partial"):
        if k in cap:
            meta["capture_" + k] = cap[k]
    if tex:
        meta["cap_textures"] = {"file": os.path.abspath(tp), "slots": b["slots"]}
    meta.update(b["stats"])
    json.dump(meta, open(a.out + ".meta.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("cap_textures", "args_words")}))
    for i in meta["user_data_hi_pairs"]:
        print("WARNING: s%d named a captured table but s%d = %#x looks like its high half: if the program forms a 48-bit "
              "pointer from the pair, the capture read the table at the wrong address and every read through it is "
              "outside the heap offline (reads 0)%s" % (i, i + 1, cap["user_data"][i + 1],
                                                       " (a version-2 capture found no memory at the pair's address)"
                                                       if cap["version"] >= 2 else ""))
    print("owners line (input_owners.tsv): %s\t%s" % (os.path.basename(a.out), meta["owner"]))


if __name__ == "__main__":
    sys.exit(main())
