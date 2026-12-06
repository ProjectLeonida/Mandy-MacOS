#!/usr/bin/env python3
"""Mesh rows with the outputs no paired pixel shader reads removed, as rows of a copy of the fmix32 overlay.

The shipped hw row's kept MSL (first default overlay with a row for the name, before the fmix32 pass) loses every
user output whose location no paired pixel shader reads (pairs.json with digest aliases; a pixel shader without kept
MSL is regenerated from the store), then takes the fmix32 pass and is compiled. A pixel shader needs no change: it
reads none of the removed locations.

  dead_rows.py OUT NAME... [--fmix32-overlay FILE]
      OUT/overlay.tsv                 the new rows (same libraries as in the copy)
      OUT/half-ps/fmix32-overlay.tsv  FILE (default: the first fmix32-overlay line of the defaults list) with them
      OUT/cas                         libraries and kept MSL
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "d3d12_metal", "tools"))
import mesh_tg_pack as P  # noqa: E402
import msl_instrument as MI  # noqa: E402
import port_defaults as PD  # noqa: E402
import rehash_world as RW  # noqa: E402
import shaderc_msl as R  # noqa: E402

VERSION = "dead_rows 1"
PASS = "drop_dead_outputs"
PV = r"struct spvPerVertex\n\{\n(.*?)\n\};"


def read_rows(path):
    head, rows, root = [], {}, None
    for line in open(path):
        if line.startswith("#") and "\t" not in line:
            head.append(line)
            m = re.search(r"root=(\S+)", line)
            if m:
                root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(path)), m.group(1)))
        elif line.strip():
            f = line.rstrip("\n").split("\t")
            rows[f[0]] = f
    return head, rows, root


def kept_msl(name):
    for o in PD.overlays(existing=True):
        head, rows, root = read_rows(o)
        if name in rows:
            lib = os.path.normpath(os.path.join(root, rows[name][4]))
            return gzip.open(lib[: -len(".metallib")] + ".metal.gz", "rt").read()
    raise RuntimeError("%s: no overlay row" % name)


def pair_groups():
    pairs = json.load(open(os.path.join(P.STORE_ROOT, "pipelines", "pairs.json")))
    group = {}
    for first, rest in pairs.get("digest_aliases", {}).items():
        for n in [first] + rest:
            group[n] = [first] + rest
    return pairs, group


def paired_pixel_shaders(name, pairs, group):
    ms = set(group.get(name, [name]))
    out = set()
    for g in pairs["graphics"]:
        if g.get("ms") in ms and g.get("ps"):
            out.update(group.get(g["ps"], [g["ps"]]))
    return sorted(out)


def read_locations(ps, store, tmp):
    try:
        msl = kept_msl(ps)
    except RuntimeError:
        msl, err = MI.regenerate(ps, store[ps], "ps", tmp)
        if msl is None:
            raise RuntimeError("%s: %s" % (ps, err))
    st = re.search(r"struct main0_in\n\{\n(.*?)\n\};", msl, re.S)
    return {int(l) for l in re.findall(r"\[\[user\(locn(\d+)\)", st.group(1))} if st else set()


def drop(msl, dead):
    body = re.search(PV, msl, re.S).group(1)
    for t, member, loc in re.findall(r"^\s*(\w+) (m_\d+) \[\[user\(locn(\d+)\)\]\];", body, re.M):
        if int(loc) in dead:
            msl, a = re.subn(r"\n\s*%s %s \[\[user\(locn%s\)\]\];" % (t, member, loc), "", msl, count=1)
            msl, b = re.subn(r"\n\s*spvV\.%s = [^;]+;" % member, "", msl, count=1)
            if a != 1 or b != 1:
                raise RuntimeError("%s: output %s not removable (%d, %d)" % (member, loc, a, b))
    return msl


def outputs(msl):
    body = re.search(PV, msl, re.S).group(1)
    return [int(l) for l in re.findall(r"\[\[user\(locn(\d+)\)\]\];", body)]


def build(out, name, pairs, group, store, tmp):
    msl = kept_msl(name)
    pss = paired_pixel_shaders(name, pairs, group)
    if not pss:
        raise RuntimeError("no paired pixel shader")
    used = set()
    for ps in pss:
        used |= read_locations(ps, store, tmp)
    dead = {l for l in outputs(msl) if l not in used}
    if not dead:
        raise RuntimeError("no dead outputs")
    new, sites = R.hash_fmix32(drop(msl, dead))
    key = hashlib.sha256((VERSION + "\n" + new).encode()).hexdigest()
    d = os.path.join(out, "cas", key[:2])
    os.makedirs(d, exist_ok=True)
    lib = os.path.join(d, key + ".metallib")
    if not os.path.exists(lib):
        os.makedirs(tmp, exist_ok=True)
        RW.compile_msl(new, lib, tmp)
        with gzip.open(os.path.join(d, key + ".metal.gz"), "wb", compresslevel=1) as g:
            g.write(new.encode())
    return {"name": name, "key": key, "lib": lib, "dead": sorted(dead), "pixel_shaders": len(pss), "sites": sites}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("names", nargs="+")
    ap.add_argument("--fmix32-overlay")
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    src = a.fmix32_overlay or os.path.join(P.PORT, PD.read_defaults()["fmix32-overlay"][0])
    head, rows, root = read_rows(src)
    pairs, group = pair_groups()
    _, store = P.manifest_rows()
    tmp = os.path.join(out, "tmp")
    store_root = os.path.realpath(P.STORE_ROOT)
    res = []
    for n in a.names:
        r = build(out, n, pairs, group, store, tmp)
        f = list(rows[n])
        f[1] = r["key"]
        f[4] = os.path.relpath(os.path.realpath(r["lib"]), store_root)
        f[8] = f[8] + "," + PASS
        rows[n] = f
        res.append((r, f))
        print(json.dumps({k: v for k, v in r.items() if k != "lib"}), flush=True)

    def write(path, hd, body):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        d = os.path.realpath(os.path.dirname(path))
        with open(path, "w") as fo:
            for h in hd:
                fo.write(re.sub(r"root=\S+", "root=" + os.path.relpath(store_root, d), h) if "root=" in h else h)
            for f in body:
                fo.write("\t".join(f) + "\n")

    write(os.path.join(out, "overlay.tsv"), head, [f for _, f in res])
    write(os.path.join(out, "half-ps", "fmix32-overlay.tsv"), head, list(rows.values()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
