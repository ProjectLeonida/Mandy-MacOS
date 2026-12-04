#!/usr/bin/env python3
"""Captured textures for a cspeed_ab config: names, for each texture slot cspeed_capcfg.py gave a T# of the capture's
tables, the texture the layer had bound for that T# in the capture's .tex (GTA6RT_METAL_CS_CAPTURE_TEX=1), so
cspeed_ab binds it there instead of a synthetic one (cap_textures.h; read bindings only).

  cspeed_captex.py CFG.json CAPTURE.cap [--tex CAPTURE.tex] [--unbound-to-fallback]

Adds "cap_textures": {"file", "slots"} and "cap_textures_stats" to CFG.json (in place). Slots are numbered as
cspeed_capcfg.py numbers them (every T#-looking 8-word window of the tables at a 16-byte step, tables in capture order;
its V# rebasing never changes word 3, which the test reads, so the numbering is that of the raw capture).
--unbound-to-fallback: a T# the layer had NOT bound read the fallback (index 0) in the title; its hash-table entries
in CFG's .table are set to index 0 too.
"""
import argparse
import json
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import capfile  # noqa: E402


def valid_swizzle(w3):
    return all(((w3 >> (3 * i)) & 7) not in (2, 3) for i in range(4))


def slot_keys(cap):
    tables = {r["va"]: r for r in cap["regions"] if r["kind"] == 0}
    out = [None]
    for r in tables.values():
        d = r["data"]
        for o in range(0, len(d) - 31, 16):
            w = struct.unpack_from("<8I", d, o)
            if ((w[3] >> 28) & 0xF) >= 8 and valid_swizzle(w[3]):
                out.append(tuple(w))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg")
    ap.add_argument("cap")
    ap.add_argument("--tex")
    ap.add_argument("--unbound-to-fallback", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(a.cfg))
    cap = capfile.read_cs(a.cap)
    if cap["label"] != cfg["label"]:
        raise SystemExit("config is for %s, capture is %s" % (cfg["label"], cap["label"]))
    tp = a.tex or capfile.tex_beside(a.cap)
    if not tp:
        raise SystemExit("no .tex beside %s (captured without GTA6RT_METAL_CS_CAPTURE_TEX=1?)" % a.cap)
    tex = capfile.read_tex(tp)
    keys = slot_keys(cap)
    if len(keys) != len(cfg["slot_class"]):
        raise SystemExit("slot numbering differs from the config's (%d vs %d): config made from another capture or "
                         "another cspeed_capcfg" % (len(keys), len(cfg["slot_class"])))
    by_key = {tuple(e["key"]): (n, e) for n, e in enumerate(tex["entries"])}
    slots, st = {}, {}
    unbound = set()
    for s, k in enumerate(keys):
        if k is None:
            continue
        hit = by_key.get(k)
        status = hit[1]["status"] if hit else "not_in_tex"
        st[status] = st.get(status, 0) + 1
        if status == "captured":
            slots[str(s)] = hit[0]
        elif status == "unbound":
            unbound.add(s)
    zeroed = 0
    if a.unbound_to_fallback and unbound:
        tf = cfg["table"]["file"]
        raw = open(tf, "rb").read()
        t = list(struct.unpack("<%dI" % (len(raw) // 4), raw))
        for i in range(1, len(t) - 9, 10):
            if any(t[i:i + 8]) and t[i + 8] in unbound and t[i + 7] != 0xFFFFFFFF:
                t[i + 8] = 0
                zeroed += 1
        open(tf, "wb").write(struct.pack("<%dI" % len(t), *t))
    cfg["cap_textures"] = {"file": os.path.abspath(tp), "slots": slots}
    cfg["cap_textures_stats"] = {"slots": len(keys) - 1, "by_status": st, "unbound_zeroed": zeroed,
                                 "generation": tex["generation"]}
    json.dump(cfg, open(a.cfg, "w"))
    print(json.dumps(cfg["cap_textures_stats"]))


if __name__ == "__main__":
    main()
