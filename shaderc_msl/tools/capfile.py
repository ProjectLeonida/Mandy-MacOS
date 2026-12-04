#!/usr/bin/env python3
"""Readers (and test writers) for the layer's capture files (d3d12_metal/src/metal_capture.h, metal_replay.cpp):
CSCAP001 (a compute dispatch, GTA6RT_METAL_CS_CAPTURE), MSCAP001 (a mesh draw, GTA6RT_METAL_MS_CAPTURE) and TXCAP001
(the textures a capture's tables name, the .tex beside either).

  capfile.py show FILE [FILE ...]     one JSON summary line each
  capfile.py selftest                 write files with the test writers, read them back, compare
"""
import json
import os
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


def _head(c, magic):
    m = c.take(8)
    if m != magic:
        raise ValueError("not %s: %r" % (magic.decode(), m))
    label = c.take(c.u32()).decode()
    x, y, z, ind = c.u32(4)
    ud = c.u32(32)
    regions = []
    for _ in range(c.u32()):
        va, size, kind = c.u64(), c.u64(), c.u32()
        regions.append({"va": va, "data": bytearray(c.take(size)), "kind": kind})
    return {"label": label, "groups": [x, y, z], "indirect": ind, "user_data": ud, "regions": regions}


def read_cs(path):
    """As cspeed_capcfg.read_cap."""
    c = Cursor(open(path, "rb").read())
    d = _head(c, b"CSCAP001")
    if c.at != len(c.b):
        raise ValueError("%d trailing bytes" % (len(c.b) - c.at))
    return d


def read_ms(path):
    c = Cursor(open(path, "rb").read())
    d = _head(c, b"MSCAP001")
    d["split"] = c.u32()
    d["code_base"] = c.u64()
    d["stride"], d["max_count"], d["has_count"], d["count_value"] = c.u32(4)
    d["args"] = bytes(c.take(c.u32()))
    d["generation"] = c.u64()
    d["table_kind"], d["hash_kind"] = c.u32(2)
    d["tables"] = c.u32()
    d["staged_regions"] = c.u32()
    if c.at != len(c.b):
        raise ValueError("%d trailing bytes" % (len(c.b) - c.at))
    return d


def read_tex(path):
    c = Cursor(open(path, "rb").read())
    if c.take(8) != b"TXCAP001":
        raise ValueError("not TXCAP001")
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
            subs.append({"mip": mip, "slice": sl, "width": w, "height": h, "row_pitch": pitch, "rows": rows})
        for s in subs:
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
    d = read_ms(path) if head == b"MSCAP001" else read_cs(path)
    out = {"file": os.path.basename(path), "label": d["label"], "groups": d["groups"], "indirect": d["indirect"],
           "tables": sum(1 for r in d["regions"] if r["kind"] == 0),
           "ranges": sum(1 for r in d["regions"] if r["kind"] == 1),
           "mib": round(sum(len(r["data"]) for r in d["regions"]) / 2**20, 2)}
    for k in ("split", "stride", "max_count", "has_count", "count_value", "generation", "table_kind", "hash_kind",
              "staged_regions"):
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
    assert s["tex"] == "t_0.tex" and s["tables"] == 1 and s["ranges"] == 1
    for f in os.listdir(d):
        os.remove(os.path.join(d, f))
    os.rmdir(d)
    print("capfile selftest ok")


def main():
    if len(sys.argv) >= 2 and sys.argv[1] == "selftest":
        return selftest()
    if len(sys.argv) >= 3 and sys.argv[1] == "show":
        for p in sys.argv[2:]:
            print(json.dumps(summary(p)))
        return
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
