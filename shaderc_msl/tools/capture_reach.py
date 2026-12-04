#!/usr/bin/env python3
"""The user-data words a translated stage reads, for GTA6RT_METAL_CAPTURE_REACH (d3d12_metal/src/metal_capture.h
reach_words): one line "<stage>\t<hex mask>\t# words" per stage, from the translator's metadata (shader_meta.py
user_sgpr_reads: every user SGPR read before it is written, whatever kind it was given; a pointer the program forms in
VGPRs from two words is classified const32 there, so the kind is not used).

User-data word k is SGPR k + BASE: BASE 8 for mesh stages (index stage "ms": the words 8.. of the layer's user data
are s16.. in the programs: the four r20 captures' non-zero words start at 8 and their stages' first read SGPR is 16),
0 for compute kernels (lib_cs_*, the words cspeed_capcfg.py rebases).

  capture_reach.py [--index SPIRV/index.json] [--library-index SPIRV/library/index.json] [--ms-base 8] NAME|@LIST...
LIST: a file of names, one a line (text after a TAB and '#' lines ignored), as GTA6RT_METAL_MS_CAPTURE_LIST.
A name the index does not have is reported on stderr and left out (its capture follows every word).
"""
import argparse
import json
import os
import sys

SPIRV = os.environ.get("GTA6RT_METAL_SPIRV") or os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "spike", "s2-make-game", "work",
                 "shaders", "spirv"))


def names_of(args):
    out = []
    for a in args:
        if a.startswith("@"):
            for line in open(a[1:]):
                line = line.rstrip("\r\n").split("\t")[0].rstrip()
                if line and not line.startswith("#"):
                    out.append(line)
        else:
            out.append(a)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--index", default=os.path.join(SPIRV, "index.json"))
    ap.add_argument("--library-index", default=os.path.join(SPIRV, "library", "index.json"))
    ap.add_argument("--ms-base", type=int, default=8)
    a = ap.parse_args()
    names = names_of(a.names)
    index = json.load(open(a.index)) if any(not n.startswith("lib_cs_") for n in names) else {}
    library = json.load(open(a.library_index)) if any(n.startswith("lib_cs_") for n in names) else {}
    missing = 0
    print("# stage\tuser-data words read (bit k = word k)\t# words; from %s" % ", ".join(
        os.path.basename(os.path.dirname(p)) + "/" + os.path.basename(p) for p in (a.index, a.library_index)))
    for n in names:
        meta = (library if n.startswith("lib_cs_") else index).get(n)
        if meta is None:
            print("capture_reach: %s: not in the index (its capture follows every word)" % n, file=sys.stderr)
            missing += 1
            continue
        stage = meta.get("stage")
        base = 0 if stage == "cs" else a.ms_base if stage == "ms" else None
        if base is None:
            print("capture_reach: %s: stage %s has no known user-data base; left out" % (n, stage), file=sys.stderr)
            missing += 1
            continue
        words = sorted({r["sgpr"] - base for r in meta.get("user_sgpr_reads", [])})
        bad = [w for w in words if not 0 <= w < 32]
        if bad:
            print("capture_reach: %s: SGPRs outside the 32 user-data words (base %d): %s; left out" % (n, base, bad),
                  file=sys.stderr)
            missing += 1
            continue
        mask = sum(1 << w for w in words)
        print("%s\t%08x\t# %s" % (n, mask, " ".join(str(w) for w in words) or "none"))
    if missing:
        print("capture_reach: %d of %d names left out" % (missing, len(names)), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
