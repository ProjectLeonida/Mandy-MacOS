#!/usr/bin/env python3
"""Readers (and test writers) for the layer's capture files (d3d12_metal/src/metal_capture.h, metal_replay.cpp):
CSCAP00n (a compute dispatch, GTA6RT_METAL_CS_CAPTURE), MSCAP00n (a mesh draw, GTA6RT_METAL_MS_CAPTURE) and TXCAP00n
(the textures a capture's tables name, the .tex beside either), versions 1 and 2.

Version 2: each region also says which user-data word (or word pair: a 48-bit pointer, "pair") named it, or for a V#
range which table and offset ("table", "offset"), and the bytes the V# names ("full": more than len(data) for a range
kept in part); region and texture bytes of 4 KiB or more may sit in BLOBS = <the file's directory>/blobs (one file
per content hash, shared by the captures of a run; another directory with --blobs or the GTA6RT_CAPTURE_BLOBS
environment variable). Readers return the bytes either way.

  capfile.py show FILE [FILE ...]     one JSON summary line each
  capfile.py inline IN OUT            a version-2 file (with its blobs) as a self-contained version-1 file, for tools
                                      that read version 1 only (the word / pair naming is dropped)
  capfile.py selftest                 write files with the test writers, read them back, compare
"""
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile

TEX_STATUS = ["captured", "too_big", "unbound", "multisampled", "stencil_view", "budget", "no_buffer",
              "unsupported_format", "no_layout", "capture_cap"]
MTL_TYPE = {0: "1d", 1: "1d_array", 2: "2d", 3: "2d_array", 4: "2d_ms", 5: "cube", 6: "cube_array", 7: "3d",
            8: "2d_ms_array", 9: "buffer"}


class Cursor:
    def __init__(self, b):
        self.b, self.at = b, 0

    def take(self, n):
        if self.at + n > len(self.b):
            raise ValueError("truncated at %d (+%d of %d)" % (self.at, n, len(self.b)))
        v = self.b[self.at:self.at + n]
        self.at += n
        return v

    def u32(self, n=None):
        if n is None:
            return struct.unpack("<I", self.take(4))[0]
        return list(struct.unpack("<%dI" % n, self.take(4 * n)))

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]


NAMED_PAIR = 0x100
BLOB_MIN = 4096


def blob_dir(path):
    return os.environ.get("GTA6RT_CAPTURE_BLOBS") or os.path.join(os.path.dirname(os.path.abspath(path)), "blobs")


def _blob(bdir, key, n):
    p = os.path.join(bdir, key.hex() + ".blob")
    try:
        b = open(p, "rb").read()
    except OSError:
        raise ValueError("blob %s missing (pass --blobs / GTA6RT_CAPTURE_BLOBS when the files moved)" % p) from None
    if len(b) != n:
        raise ValueError("blob %s holds %d bytes, the record says %d" % (p, len(b), n))
    return b


def _head(c, family, bdir):
    m = c.take(8)
    if m[:5] != family or m[5:7] != b"00" or m[7:8] not in (b"1", b"2"):
        raise ValueError("not %s001/002: %r" % (family.decode(), m))
    version = int(m[7:8])
    label = c.take(c.u32()).decode()
    x, y, z, ind = c.u32(4)
    ud = c.u32(32)
    regions = []
    for _ in range(c.u32()):
        va, size, kind = c.u64(), c.u64(), c.u32()
        r = {"va": va, "kind": kind, "full": size}
        if version >= 2:
            named, full, storage = c.u32(), c.u64(), c.u32()
            r["full"] = full
            if kind == 0:
                r["word"], r["pair"] = named & 0xFF, bool(named & NAMED_PAIR)
            else:
                r["table"], r["offset"] = named & 0xFFFF, (named >> 16) * 16
            if storage == 1:
                r["data"] = bytearray(_blob(bdir, bytes(c.take(16)), size))
                r["blob"] = True
            elif storage == 0:
                r["data"] = bytearray(c.take(size))
            else:
                raise ValueError("region storage %d" % storage)
        else:
            r["data"] = bytearray(c.take(size))
        regions.append(r)
    return {"version": version, "label": label, "groups": [x, y, z], "indirect": ind, "user_data": ud,
            "regions": regions}


def _tail_v2(c, d):
    d["words"], d["flags"], d["pairs"], d["unproven"], d["partial"] = c.u32(5)


def read_cs(path, blobs=None):
    """As cspeed_capcfg.read_cap; version 1 or 2."""
    c = Cursor(open(path, "rb").read())
    d = _head(c, b"CSCAP", blobs or blob_dir(path))
    if d["version"] >= 2:
        _tail_v2(c, d)
    if c.at != len(c.b):
        raise ValueError("%d trailing bytes" % (len(c.b) - c.at))
    return d


def read_ms(path, blobs=None):
    c = Cursor(open(path, "rb").read())
    d = _head(c, b"MSCAP", blobs or blob_dir(path))
    d["split"] = c.u32()
    d["code_base"] = c.u64()
    d["stride"], d["max_count"], d["has_count"], d["count_value"] = c.u32(4)
    d["args"] = bytes(c.take(c.u32()))
    d["generation"] = c.u64()
    d["table_kind"], d["hash_kind"] = c.u32(2)
    d["tables"] = c.u32()
    d["staged_regions"] = c.u32()
    if d["version"] >= 2:
        _tail_v2(c, d)
    if c.at != len(c.b):
        raise ValueError("%d trailing bytes" % (len(c.b) - c.at))
    return d


def table_pointer(cap, r):
    """The user-data word(s) that named table region r: (word, pair) from a version-2 file; for version 1 the first
    word whose value is the table's address (pair False), or None."""
    if "word" in r:
        return r["word"], r["pair"]
    for i, w in enumerate(cap["user_data"]):
        if (w & ~3) == r["va"]:
            return i, False
    return None


def read_tex(path, blobs=None):
    c = Cursor(open(path, "rb").read())
    m = c.take(8)
    if m not in (b"TXCAP001", b"TXCAP002"):
        raise ValueError("not TXCAP001/002")
    v2 = m == b"TXCAP002"
    bdir = blobs or blob_dir(path)
    out = {"generation": c.u64(), "table_kind": c.u32(), "hash_kind": c.u32(), "entries": []}
    for _ in range(c.u32()):
        e = {"key": c.u32(8)}
        e["status"] = TEX_STATUS[c.u32()]
        e["index"], e["dimension"], e["sampled_class"], e["storage_pixel_format"] = c.u32(4)
        e["address"] = c.u64()
        (e["pixel_format"], e["texture_type"], e["width"], e["height"], e["depth"], e["mips"], e["slices"],
         e["sample_count"]) = c.u32(8)
        e["swizzle"] = list(c.take(4))
        e["block_bytes"], e["block_dim"], dp = c.u32(3)
        e["depth_plane"] = bool(dp)
        subs = []
        for _ in range(c.u32()):
            mip, sl, w, h, pitch, rows = c.u32(6)
            n = c.u64()
            if n != pitch * rows:
                raise ValueError("subresource bytes %d != %d x %d" % (n, pitch, rows))
            s = {"mip": mip, "slice": sl, "width": w, "height": h, "row_pitch": pitch, "rows": rows}
            if v2:
                storage = c.u32()
                if storage == 1:
                    s["data"] = bytes(_blob(bdir, bytes(c.take(16)), n))
                elif storage != 0:
                    raise ValueError("subresource storage %d" % storage)
            subs.append(s)
        for s in subs:
            if "data" not in s:
                s["data"] = bytes(c.take(s["row_pitch"] * s["rows"]))
        e["subs"] = subs
        out["entries"].append(e)
    if c.at != len(c.b):
        raise ValueError("%d trailing bytes" % (len(c.b) - c.at))
    return out


def tex_beside(path):
    base = path[:-len(".mscap")] if path.endswith(".mscap") else path[:-len(".cap")] if path.endswith(".cap") else path
    t = base + ".tex"
    return t if os.path.exists(t) else None


def summary(path):
    if path.endswith(".tex"):
        t = read_tex(path)
        st = {}
        for e in t["entries"]:
            st[e["status"]] = st.get(e["status"], 0) + 1
        return {"file": os.path.basename(path), "generation": t["generation"], "status": st,
                "mib": round(sum(len(s["data"]) for e in t["entries"] for s in e["subs"]) / 2**20, 2),
                "types": sorted({MTL_TYPE.get(e["texture_type"], "?") for e in t["entries"] if e["status"] == "captured"})}
    head = open(path, "rb").read(8)
    d = read_ms(path) if head[:5] == b"MSCAP" else read_cs(path)
    out = {"file": os.path.basename(path), "version": d["version"], "label": d["label"], "groups": d["groups"],
           "indirect": d["indirect"],
           "tables": sum(1 for r in d["regions"] if r["kind"] == 0),
           "ranges": sum(1 for r in d["regions"] if r["kind"] == 1),
           "mib": round(sum(len(r["data"]) for r in d["regions"]) / 2**20, 2),
           "file_mib": round(os.path.getsize(path) / 2**20, 2)}
    if d["version"] >= 2:
        out["pair_tables"] = ["s%d:s%d" % (r["word"], r["word"] + 1) for r in d["regions"]
                              if r["kind"] == 0 and r["pair"]]
        out["ranges_in_part"] = sum(1 for r in d["regions"] if r["kind"] == 1 and r["full"] > len(r["data"]))
        out["words"] = "%08x" % d["words"]
    for k in ("split", "stride", "max_count", "has_count", "count_value", "generation", "table_kind", "hash_kind",
              "staged_regions", "flags", "pairs", "unproven", "partial"):
        if k in d:
            out[k] = d[k]
    if tex_beside(path):
        out["tex"] = os.path.basename(tex_beside(path))
    return out


# ---- test writers (the C++ writers in metal_capture.h are the real ones) ----

def write_head(f, magic, d):
    f.write(magic)
    lb = d["label"].encode()
    f.write(struct.pack("<I", len(lb)) + lb)
    f.write(struct.pack("<4I", *d["groups"], d["indirect"]))
    f.write(struct.pack("<32I", *d["user_data"]))
    f.write(struct.pack("<I", len(d["regions"])))
    for r in d["regions"]:
        f.write(struct.pack("<QQI", r["va"], len(r["data"]), r["kind"]))
        f.write(bytes(r["data"]))


def write_head2(f, magic, d, bdir=None):
    """Version-2 head; regions of BLOB_MIN or more go to bdir when it is given (as the layer's store)."""
    f.write(magic)
    lb = d["label"].encode()
    f.write(struct.pack("<I", len(lb)) + lb)
    f.write(struct.pack("<4I", *d["groups"], d["indirect"]))
    f.write(struct.pack("<32I", *d["user_data"]))
    f.write(struct.pack("<I", len(d["regions"])))
    for r in d["regions"]:
        if r["kind"] == 0:
            named = r.get("word", 0) | (NAMED_PAIR if r.get("pair") else 0)
        else:
            named = r.get("table", 0) | (r.get("offset", 0) // 16) << 16
        f.write(struct.pack("<QQIIQ", r["va"], len(r["data"]), r["kind"], named, max(r.get("full", 0), len(r["data"]))))
        if bdir and len(r["data"]) >= BLOB_MIN:
            key = hashlib.blake2b(bytes(r["data"]), digest_size=16).digest()
            os.makedirs(bdir, exist_ok=True)
            open(os.path.join(bdir, key.hex() + ".blob"), "wb").write(bytes(r["data"]))
            f.write(struct.pack("<I", 1) + key)
        else:
            f.write(struct.pack("<I", 0) + bytes(r["data"]))


def write_tail2(f, d):
    f.write(struct.pack("<5I", d.get("words", 0xFFFFFFFF), d.get("flags", 0), d.get("pairs", 0), d.get("unproven", 0),
                        d.get("partial", 0)))


def write_ms2(path, d, bdir=None):
    with open(path, "wb") as f:
        write_head2(f, b"MSCAP002", d, bdir)
        f.write(struct.pack("<IQ4I", d["split"], d["code_base"], d["stride"], d["max_count"], d["has_count"],
                            d["count_value"]))
        f.write(struct.pack("<I", len(d["args"])) + d["args"])
        f.write(struct.pack("<QIIII", d["generation"], d["table_kind"], d["hash_kind"], d["tables"],
                            d["staged_regions"]))
        write_tail2(f, d)


def write_cs2(path, d, bdir=None):
    with open(path, "wb") as f:
        write_head2(f, b"CSCAP002", d, bdir)
        write_tail2(f, d)


def write_ms(path, d):
    with open(path, "wb") as f:
        write_head(f, b"MSCAP001", d)
        f.write(struct.pack("<IQ4I", d["split"], d["code_base"], d["stride"], d["max_count"], d["has_count"],
                            d["count_value"]))
        f.write(struct.pack("<I", len(d["args"])) + d["args"])
        f.write(struct.pack("<QIIII", d["generation"], d["table_kind"], d["hash_kind"], d["tables"],
                            d["staged_regions"]))


def write_tex(path, t):
    with open(path, "wb") as f:
        f.write(b"TXCAP001" + struct.pack("<QIII", t["generation"], t["table_kind"], t["hash_kind"], len(t["entries"])))
        for e in t["entries"]:
            f.write(struct.pack("<8I", *e["key"]))
            f.write(struct.pack("<5IQ", TEX_STATUS.index(e["status"]), e["index"], e["dimension"], e["sampled_class"],
                                e["storage_pixel_format"], e["address"]))
            f.write(struct.pack("<8I", e["pixel_format"], e["texture_type"], e["width"], e["height"], e["depth"],
                                e["mips"], e["slices"], e["sample_count"]))
            f.write(bytes(e["swizzle"]) + struct.pack("<3I", e["block_bytes"], e["block_dim"], int(e["depth_plane"])))
            f.write(struct.pack("<I", len(e["subs"])))
            for s in e["subs"]:
                f.write(struct.pack("<6IQ", s["mip"], s["slice"], s["width"], s["height"], s["row_pitch"], s["rows"],
                                    s["row_pitch"] * s["rows"]))
            for s in e["subs"]:
                f.write(s["data"])


def selftest():
    d = tempfile.mkdtemp(prefix="capfile-")
    ms = {"label": "+MS_test~1,PS_test", "groups": [7, 2, 1], "indirect": 1, "user_data": list(range(32)),
          "regions": [{"va": 0x100000, "data": bytearray(range(256)) * 4, "kind": 0},
                      {"va": 0x200000, "data": bytearray(b"\x05" * 100), "kind": 1}],
          "split": 1, "code_base": 0x123456789, "stride": 12, "max_count": 4, "has_count": 1, "count_value": 3,
          "args": struct.pack("<3I", 7, 2, 1), "generation": 42, "table_kind": 0, "hash_kind": 1, "tables": 1,
          "staged_regions": 2}
    p = os.path.join(d, "t_0.mscap")
    write_ms(p, ms)
    back = read_ms(p)
    for k, v in ms.items():
        if k == "regions":
            assert [(r["va"], r["data"], r["kind"]) for r in back[k]] == [(r["va"], r["data"], r["kind"]) for r in v]
        else:
            assert back[k] == v, (k, back[k], v)
    tex = {"generation": 42, "table_kind": 0, "hash_kind": 1, "entries": [
        {"key": [1, 2, 3, 0x80000000, 5, 6, 7, 8], "status": "captured", "index": 9, "dimension": 0, "sampled_class": 0,
         "storage_pixel_format": 0, "address": 0x4000000, "pixel_format": 70, "texture_type": 2, "width": 4,
         "height": 2, "depth": 1, "mips": 1, "slices": 1, "sample_count": 1, "swizzle": [2, 3, 4, 5], "block_bytes": 4,
         "block_dim": 1, "depth_plane": False,
         "subs": [{"mip": 0, "slice": 0, "width": 4, "height": 2, "row_pitch": 16, "rows": 2, "data": bytes(range(32))}]},
        {"key": [9] * 8, "status": "too_big", "index": 3, "dimension": 0, "sampled_class": 0,
         "storage_pixel_format": 0, "address": 0, "pixel_format": 70, "texture_type": 2, "width": 8192,
         "height": 8192, "depth": 1, "mips": 1, "slices": 1, "sample_count": 1, "swizzle": [2, 3, 4, 5],
         "block_bytes": 4, "block_dim": 1, "depth_plane": False, "subs": []}]}
    pt = os.path.join(d, "t_0.tex")
    write_tex(pt, tex)
    tb = read_tex(pt)
    assert tb == tex, "tex round trip"
    s = summary(p)
    assert s["tex"] == "t_0.tex" and s["tables"] == 1 and s["ranges"] == 1 and s["version"] == 1
    # version 2: a table named by the pair s10:s11 (48-bit), a range kept in part, blobs; inline back to version 1
    ms2 = dict(ms)
    ms2["regions"] = [{"va": 0x5_00100000, "data": bytearray(range(256)) * 32, "kind": 0, "word": 10, "pair": True,
                       "full": 8192},
                      {"va": 0x200000, "data": bytearray(b"\x05" * 100), "kind": 1, "table": 0, "offset": 48,
                       "full": 100},
                      {"va": 0x7_00000000, "data": bytearray(b"\x07" * 8192), "kind": 1, "table": 0, "offset": 64,
                       "full": 1 << 20}]
    ms2.update({"words": 0x0000FF00, "flags": 9, "pairs": 1, "unproven": 2, "partial": 1})
    p2 = os.path.join(d, "t_1.mscap")
    bdir = os.path.join(d, "blobs")
    write_ms2(p2, ms2, bdir)
    back2 = read_ms(p2)
    assert back2["version"] == 2 and len(os.listdir(bdir)) == 2
    for k, v in ms2.items():
        if k != "regions":
            assert back2[k] == v, (k, back2[k], v)
    for a, b in zip(ms2["regions"], back2["regions"]):
        for k, v in a.items():
            assert b[k] == v, (k, b[k], v)
    assert table_pointer(back2, back2["regions"][0]) == (10, True)
    s2 = summary(p2)
    assert s2["pair_tables"] == ["s10:s11"] and s2["ranges_in_part"] == 1 and s2["pairs"] == 1
    p1 = os.path.join(d, "t_1v1.mscap")
    inline(p2, p1)
    back1 = read_ms(p1)
    assert back1["version"] == 1 and [bytes(r["data"]) for r in back1["regions"]] == \
        [bytes(r["data"]) for r in ms2["regions"]]
    cs2 = {k: ms2[k] for k in ("label", "groups", "indirect", "user_data", "regions", "words", "flags", "pairs",
                               "unproven", "partial")}
    pc = os.path.join(d, "t_2.cap")
    write_cs2(pc, cs2, bdir)
    bc = read_cs(pc)
    assert bc["version"] == 2 and [bytes(r["data"]) for r in bc["regions"]] == [bytes(r["data"]) for r in cs2["regions"]]
    assert len(os.listdir(bdir)) == 2, "the same bytes are one blob"
    tex2 = dict(tex)
    pt2 = os.path.join(d, "t_1.tex")
    write_tex2(pt2, tex2, bdir)
    assert read_tex(pt2) == tex, "TXCAP002 round trip"
    pt1 = os.path.join(d, "t_1v1.tex")
    inline(pt2, pt1)
    assert open(pt1, "rb").read() == open(pt, "rb").read(), "inlined TXCAP002 = the TXCAP001 writer's bytes"
    shutil.rmtree(d)
    print("capfile selftest ok")


def write_tex2(path, t, bdir=None):
    with open(path, "wb") as f:
        f.write(b"TXCAP002" + struct.pack("<QIII", t["generation"], t["table_kind"], t["hash_kind"], len(t["entries"])))
        for e in t["entries"]:
            f.write(struct.pack("<8I", *e["key"]))
            f.write(struct.pack("<5IQ", TEX_STATUS.index(e["status"]), e["index"], e["dimension"], e["sampled_class"],
                                e["storage_pixel_format"], e["address"]))
            f.write(struct.pack("<8I", e["pixel_format"], e["texture_type"], e["width"], e["height"], e["depth"],
                                e["mips"], e["slices"], e["sample_count"]))
            f.write(bytes(e["swizzle"]) + struct.pack("<3I", e["block_bytes"], e["block_dim"], int(e["depth_plane"])))
            f.write(struct.pack("<I", len(e["subs"])))
            inline_data = []
            for s in e["subs"]:
                f.write(struct.pack("<6IQ", s["mip"], s["slice"], s["width"], s["height"], s["row_pitch"], s["rows"],
                                    s["row_pitch"] * s["rows"]))
                if bdir and len(s["data"]) >= BLOB_MIN:
                    key = hashlib.blake2b(s["data"], digest_size=16).digest()
                    os.makedirs(bdir, exist_ok=True)
                    open(os.path.join(bdir, key.hex() + ".blob"), "wb").write(s["data"])
                    f.write(struct.pack("<I", 1) + key)
                else:
                    f.write(struct.pack("<I", 0))
                    inline_data.append(s["data"])
            for b in inline_data:
                f.write(b)


def inline(src, dst, blobs=None):
    head = open(src, "rb").read(8)
    if head[:5] == b"TXCAP":
        write_tex(dst, read_tex(src, blobs))
    elif head[:5] == b"MSCAP":
        write_ms(dst, read_ms(src, blobs))
    elif head[:5] == b"CSCAP":
        d = read_cs(src, blobs)
        with open(dst, "wb") as f:
            write_head(f, b"CSCAP001", d)
    else:
        raise SystemExit("%s: not a capture file" % src)


def main():
    args = sys.argv[1:]
    if "--blobs" in args:
        i = args.index("--blobs")
        os.environ["GTA6RT_CAPTURE_BLOBS"] = args[i + 1]
        del args[i:i + 2]
    sys.argv[1:] = args
    if len(sys.argv) >= 2 and sys.argv[1] == "selftest":
        return selftest()
    if len(sys.argv) == 4 and sys.argv[1] == "inline":
        return inline(sys.argv[2], sys.argv[3])
    if len(sys.argv) >= 3 and sys.argv[1] == "show":
        for p in sys.argv[2:]:
            print(json.dumps(summary(p)))
        return
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
