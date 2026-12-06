#!/usr/bin/env python3
"""Pcache manifest lines for mesh rows moved from the split64 route to the hw route, from the lines the old rows ran as.

A split64 pipeline line carries the object stage's payload size (pl=), its thread count (ot=) and a split content
suffix (sp=). The hw route has none of them, and the mesh and pixel libraries are new, so their 16-digit content keys
change; the pipeline key is the FNV-1a text hash of the whole line (cache/src/codec.cpp key_of). Lines of pipelines that
ran in the night runs become lines of the new rows without a game run; the conversion reproduces the lines a run with
the new rows wrote (checked on the half-output rows).

  hw_tier_lines.py PREBUILD.manifest MESH_OVERLAY PS_OVERLAY OUT.manifest
      PREBUILD.manifest: wired2_rebuild.py prebuild output for MESH_OVERLAY; PS_OVERLAY: the pixel rows (fmix32 copy)
"""
import re
import sys


def key_of(text):
    h = 1469598103934665603
    for b in text.encode():
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return "%016x" % h


def dec(t):
    return re.sub(r"~([0-9a-f]{2})", lambda m: chr(int(m.group(1), 16)), t)


def content_keys(path):
    out = {}
    for line in open(path):
        if not line.startswith("#"):
            f = line.split("\t")
            out[f[0]] = f[1]
    return out


def convert(text, meshes, pixels):
    for kind, keys in (("ms", meshes), ("ps", pixels)):
        m = re.search(r"\b%s=(\S+?)@(\S+)" % kind, text)
        name = dec(m.group(1))
        if name not in keys:
            return None
        text = text.replace("%s=%s@%s" % (kind, m.group(1), m.group(2)), "%s=%s@%s" % (kind, m.group(1), keys[name][:16]), 1)
    text = text.replace(" ot=1.1.1 ", " ot=0.0.0 ", 1).replace(" pl=24 ", " pl=0 ", 1)
    return re.sub(r" sp=\S+$", "", text)


def main():
    pre, mesh_ov, ps_ov, out = sys.argv[1:5]
    meshes, pixels = content_keys(mesh_ov), content_keys(ps_ov)
    lines, seen = [], set()
    for line in open(pre):
        if line.startswith("#"):
            lines.append(line)
            continue
        f = line.rstrip("\n").split("\t")
        if len(f) < 5 or " sp=" not in f[4]:
            continue
        text = convert(f[4], meshes, pixels)
        if text is None:
            continue
        key = key_of(text)
        if key not in seen:
            seen.add(key)
            lines.append("\t".join([key] + f[1:4] + [text]) + "\n")
    with open(out, "w") as fo:
        fo.writelines(lines)
    print("%d pipelines -> %s" % (len(seen), out))


if __name__ == "__main__":
    main()
