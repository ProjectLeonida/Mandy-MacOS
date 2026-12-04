#!/usr/bin/env python3
"""desc_slots_world.py with the stamped slot lookup (desc_slots stamp "nonpixel": compute, mesh and object libraries
mark the slot of every hit; fragment and vertex libraries are the plain slot rebuild). Same commands and WORK layout;
use a WORK of its own (its own cas: the pass entry does not name the stamp until shaderc_msl.py registers it, so a
shared cas would mix stamped and plain libraries under one key). Overlay keys of rows whose stage stamps (not ps / vs)
get a "stamp:" prefix on top of "slots:", so no pipeline key is shared with a plain slot row; ps / vs rows keep the
plain slot key (their libraries are byte-identical to the plain slot rebuild, so its tier serves them). Writes
WORK/defaults-slots-stamp.txt.
  desc_slots_stamp_world.py plan|build|overlay|manifest|coverage WORK ...   (as desc_slots_world.py)
"""
import hashlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import desc_slots as D  # noqa: E402
import desc_slots_world as W  # noqa: E402

MODE = "nonpixel"
UNSTAMPED_STAGES = ("ps", "vs")
_rewrite = D.rewrite


def _stamped(text, window=2, noinline=None, stamp=MODE, report=None):
    return _rewrite(text, window, noinline, stamp, report)


D.rewrite = _stamped
_overlay = W.overlay


def overlay(work):
    rep = _overlay(work)
    path = os.path.join(work, "overlay.tsv")
    out = []
    for line in open(path).read().split("\n"):
        if line and not line.startswith("#"):
            f = line.split("\t")
            if f[2] not in UNSTAMPED_STAGES:
                f[1] = hashlib.sha256(("stamp:" + f[1]).encode()).hexdigest()
            line = "\t".join(f)
        out.append(line)
    open(path, "w").write("\n".join(out))
    src = os.path.join(work, "defaults-slots.txt")
    with open(os.path.join(work, "defaults-slots-stamp.txt"), "w") as o:
        o.write("# the stamped slot rebuild (GTA6RT_METAL_TABLE_KIND=slots GTA6RT_METAL_DESC_STAMP=1 runs only)\n")
        o.write(open(src).read())
    return rep


W.overlay = overlay

if __name__ == "__main__":
    sys.exit(W.main())
