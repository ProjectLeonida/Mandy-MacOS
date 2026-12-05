#!/usr/bin/env python3
"""Overlay that gives chosen shaders the row a defaults list without some overlays would give them (round 33: the
draw-index rows of the shaders that set the driver's scratch pools, back to their hash-lookup rows).

  scratch_overlay.py --names NAMES.txt --skip r28-drawidx --out OUT_DIR [--defaults FILE]

NAMES.txt: one shader name a line (decoded, as the layer prints them). Each name is resolved over the defaults list's
overlay lines (first wins) without the lines that contain a --skip word, then the store manifest; the winning row is
copied as is (every overlay shares the store's root, so its paths stay valid). Writes OUT_DIR/overlay.tsv and
OUT_DIR/defaults.txt (overlay OUT_DIR/overlay.tsv, then every line of the defaults list).
"""
import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = os.path.dirname(os.path.dirname(HERE))


def dec(t):
    return re.sub(r"~([0-9a-f]{2})", lambda m: chr(int(m.group(1), 16)), t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", required=True)
    ap.add_argument("--skip", action="append", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--defaults", default=os.path.join(PORT, "d3d12_metal", "tools", "default_overlays.txt"))
    ap.add_argument("--port", default=PORT, help="root the defaults list's relative paths are against")
    a = ap.parse_args()
    lines = open(a.defaults).read().splitlines()
    overlays = []
    for l in lines:
        f = l.split()
        if len(f) == 2 and f[0] == "overlay" and not any(s in f[1] for s in a.skip):
            overlays.append(f[1])
    overlays.append("build/shaderc_msl/runs/main/manifest.tsv")
    want = {n.strip() for n in open(a.names) if n.strip() and not n.startswith("#")}
    head, won = None, {}
    for ov in overlays:
        p = ov if os.path.isabs(ov) else os.path.join(a.port, ov)
        if not os.path.exists(p):
            continue
        for l in open(p):
            if l.startswith("#"):
                if head is None and "\t" not in l:
                    head = []
                if isinstance(head, list) and len(head) < 2:
                    head.append(l)
                continue
            t = l.rstrip("\n").split("\t")
            if len(t) < 5:
                continue
            n = t[0] if t[0] in want else dec(t[0])
            if n in want and n not in won:
                won[n] = (ov, l if l.endswith("\n") else l + "\n")
    os.makedirs(a.out, exist_ok=True)
    out_tsv = os.path.join(os.path.abspath(a.out), "overlay.tsv")
    root = os.path.relpath(os.path.join(a.port, "build", "shaderc_msl"), os.path.dirname(out_tsv))
    with open(out_tsv, "w") as o:
        o.write("# shaderc_msl manifest v3 root=%s\n" % root)
        o.write(head[1] if head and len(head) > 1 else "#\n")
        for n in sorted(won):
            o.write(won[n][1])
    rel = os.path.relpath(out_tsv, a.port)
    with open(os.path.join(a.out, "defaults.txt"), "w") as o:
        o.write("overlay %s\n" % rel)
        for l in lines:
            o.write(l + "\n")
    by = {}
    for n, (ov, _) in won.items():
        by[ov] = by.get(ov, 0) + 1
    for k, v in sorted(by.items(), key=lambda kv: -kv[1]):
        print("%5d %s" % (v, k), file=sys.stderr)
    missing = sorted(want - set(won))
    print("%d rows, %d names without a row%s" % (len(won), len(missing), (": " + ", ".join(missing[:10])) if missing else ""),
          file=sys.stderr)


if __name__ == "__main__":
    main()
