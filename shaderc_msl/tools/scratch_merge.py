#!/usr/bin/env python3
"""Rebuild overlay rows with merge_typed_reads (tmem.py) applied to the row's kept MSL (round 33: the compute kernels
that set the driver's compute scratch pool).

  scratch_merge.py --rows ROWS.tsv --out OUT_DIR [--count-only]

ROWS.tsv: overlay rows (manifest format, store root build/shaderc_msl) whose metallib has its MSL beside it
(<key>.metal.gz). Each MSL gets merge_typed_reads, is compiled as the recipe compiles (metal -std=metal3.1 -c -w,
metallib) into OUT_DIR/cas/<key[:2]>/<key>.metallib (key = sha256 of the new MSL), and the row is written to
OUT_DIR/rows.tsv with the new key, metallib (relative to the store root) and "merge_typed_reads" added to its passes.
A row whose MSL has no diamond to merge is left out. Prints one line a row: name, diamonds merged, bytes.
"""
import argparse
import gzip
import hashlib
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tmem  # noqa: E402

PORT = os.path.dirname(os.path.dirname(HERE))
STORE_ROOT = os.path.join(PORT, "build", "shaderc_msl")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--store-root", default=STORE_ROOT)
    ap.add_argument("--count-only", action="store_true")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    rows = []
    for line in open(a.rows):
        if line.startswith("#") or not line.strip():
            continue
        t = line.rstrip("\n").split("\t")
        lib = os.path.normpath(os.path.join(a.store_root, t[4]))
        src = lib[: -len(".metallib")] + ".metal.gz"
        if not os.path.exists(src):
            print("%s\tno kept MSL" % t[0])
            continue
        msl = gzip.open(src, "rt").read()
        text, n = tmem.merge_typed_reads(msl)
        if not n:
            print("%s\t0 merged" % t[0])
            continue
        key = hashlib.sha256(text.encode()).hexdigest()
        if a.count_only:
            print("%s\t%d merged" % (t[0], n))
            continue
        d = os.path.join(out, "cas", key[:2])
        os.makedirs(d, exist_ok=True)
        base = os.path.join(d, key)
        with open(base + ".metal", "w") as f:
            f.write(text)
        subprocess.run(["xcrun", "metal", "-std=metal3.1", "-c", "-w", base + ".metal", "-o", base + ".air"], check=True)
        subprocess.run(["xcrun", "metallib", base + ".air", "-o", base + ".metallib"], check=True)
        os.unlink(base + ".air")
        with open(base + ".metal", "rb") as f, gzip.open(base + ".metal.gz", "wb") as g:
            g.write(f.read())
        os.unlink(base + ".metal")
        t[1] = key
        t[4] = os.path.relpath(base + ".metallib", a.store_root)
        passes = t[8].split(",") if t[8] not in ("", "-") else []
        if "merge_typed_reads" not in passes:
            passes.insert(1 if passes[:1] == ["split_bindings"] else 0, "merge_typed_reads")
        t[8] = ",".join(passes)
        rows.append("\t".join(t) + "\n")
        print("%s\t%d merged\t%d bytes" % (t[0], n, os.path.getsize(base + ".metallib")))
    if not a.count_only:
        with open(os.path.join(out, "rows.tsv"), "w") as f:
            f.writelines(rows)


if __name__ == "__main__":
    main()
