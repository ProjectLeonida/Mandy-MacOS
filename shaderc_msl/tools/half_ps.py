#!/usr/bin/env python3
"""Pixel shaders whose inputs at the given locations are declared half, to match a mesh shader that declares those
outputs half (mesh_half_outputs.py): Metal does not convert between a half mesh output and a float fragment input (the
fragment reads garbage), (measured on a probe fragment). The stage_in members change type to half4, the mesh outputs' type;
main0 copies each into a float4 local and every use reads the copy, so the shader's arithmetic stays float. The store recipe's MSL is regenerated (byte count checked), with
the fmix32 hash pass when the library has FNV lookups.

  half_ps.py OUT MESH_NAME... --mesh-overlay OVERLAY
                                  every pixel shader paired with these mesh shaders (pairs.json); OUT/overlay.tsv
                                  is empty (every library has FNV lookups), OUT/fmix32-overlay.tsv a copy of the
                                  fmix32 overlay with these rows replaced or added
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
import shaderc_msl as R  # noqa: E402

VERSION = "half_ps 1"
PASS = "half_ps_inputs"
FNV = "2166136261u"


def half_types(overlay, names):
    out = {}
    for n in names:
        f, root = None, None
        for l in open(overlay):
            if l.startswith("#"):
                m = re.search(r"root=(\S+)", l)
                if m:
                    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(overlay)), m.group(1)))
            elif l.startswith(n + "\t"):
                f = l.rstrip("\n").split("\t")
        lib = os.path.normpath(os.path.join(root, f[4]))
        text = gzip.open(lib[: -len(".metallib")] + ".metal.gz", "rt").read()
        body = re.search(r"struct spvPerVertex\n\{\n(.*?)\n\};", text, re.S).group(1)
        t = {int(loc): ty for ty, loc in re.findall(r"^\s*(half[234]?) \w+ \[\[user\(locn(\d+)\)\]\];", body, re.M)}
        if out and t != out:
            raise RuntimeError("the mesh shaders' half outputs differ")
        out = t
    return out


def half_inputs(msl, types):
    st = re.search(r"struct main0_in\n\{\n(.*?)\n\};", msl, re.S)
    if not st:
        raise RuntimeError("no main0_in")
    body = st.group(1)
    done = []
    for t, member, attr in re.findall(r"^\s*(float[234]?) (m_\d+) (\[\[user\(locn(?:\d+)\)\]\]);", body, re.M):
        loc = int(re.search(r"\d+", attr).group(0))
        if loc not in types:
            continue
        body = body.replace("%s %s %s;" % (t, member, attr), "%s %s %s;" % (types[loc], member, attr), 1)
        done.append((member, types[loc]))
    msl = msl.replace(st.group(1), body, 1)
    m = re.search(r"\nfragment [^\n]*main0\(.*?\)\n\{\n", msl, re.S)
    if not m:
        raise RuntimeError("no fragment main0")
    head, rest = msl[: m.end()], msl[m.end():]
    decl = ""
    for member, t in done:
        if re.search(r"\bin\." + member + r"\b", head):
            raise RuntimeError("%s used outside main0" % member)
        rest, n = re.subn(r"\bin\." + member + r"\b", "gta6rt_in_" + member, rest)
        if n:
            w = int(t[4:] or 1)
            pad = ", 0.0" * (4 - w)
            decl += "    float4 gta6rt_in_%s = float4(float%s(in.%s)%s);\n" % (member, "" if w == 1 else str(w), member, pad)
    return head + decl + rest, done


def build(out, name, row, types, fmix_rows):
    r = {"name": name}
    tmp = os.path.join(out, "tmp", str(os.getpid()))
    msl, err = MI.regenerate(name, row, "ps", tmp)
    if msl is None:
        raise RuntimeError(err)
    if FNV in msl:
        msl, sites = R.hash_fmix32(msl)
        r["fmix32_sites"] = sites
    msl, done = half_inputs(msl, types)
    r["half_members"] = len(done)
    new = msl
    key = hashlib.sha256((VERSION + "\n" + ",".join("%d%s" % kv for kv in sorted(types.items())) + "\n" + new).encode()).hexdigest()
    d = os.path.join(out, "cas", key[:2])
    os.makedirs(d, exist_ok=True)
    lib = os.path.join(d, key + ".metallib")
    if not os.path.exists(lib):
        os.makedirs(tmp, exist_ok=True)
        src = os.path.join(tmp, key[:16] + ".metal")
        open(src, "w").write(new)
        with gzip.open(os.path.join(d, key + ".metal.gz"), "wb", compresslevel=1) as g:
            g.write(new.encode())
        air = src[:-6] + ".air"
        rc, o, e, dt = R.run([R.tool("metal"), "-std=" + R.RECIPE["std"], *R.RECIPE["metal"], src, "-o", air], R.RECIPE["metal_timeout"])
        if rc != 0:
            raise RuntimeError("metal: " + (e or b"").decode("utf-8", "replace")[-500:])
        rc, o, e, dt = R.run([R.tool("metallib"), air, "-o", lib + ".part"], R.RECIPE["metal_timeout"])
        if rc != 0:
            raise RuntimeError("metallib")
        os.replace(lib + ".part", lib)
        r["metal_s"] = round(dt, 1)
        for x in (src, air):
            os.remove(x)
    r.update(status="ok", key=key, metallib=lib)
    return r


def read_rows(path):
    head, rows = [], {}
    for l in open(path):
        if l.startswith("#"):
            head.append(l)
        else:
            f = l.rstrip("\n").split("\t")
            rows[f[0]] = f
    return head, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("names", nargs="+")
    ap.add_argument("--mesh-overlay", required=True)
    ap.add_argument("--fmix32-overlay", default=os.path.join(P.STORE_ROOT, "..", "r40-fmix32-x86_64", "fmix32", "overlay.tsv"))
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    types = half_types(a.mesh_overlay, a.names)
    pairs = json.load(open(os.path.join(P.STORE_ROOT, "pipelines", "pairs.json")))
    alias = pairs.get("digest_aliases", {})
    group = {}
    for first, rest in alias.items():
        for n in [first] + rest:
            group[n] = [first] + rest
    pss = set()
    for g in pairs["graphics"]:
        if g.get("ms") and g.get("ps") and any(m in group.get(g["ms"], [g["ms"]]) for m in a.names):
            pss.update(group.get(g["ps"], [g["ps"]]))
    others = {}
    for g in pairs["graphics"]:
        if g.get("ms") and g.get("ps") and any(p in pss for p in group.get(g["ps"], [g["ps"]])):
            for m in group.get(g["ms"], [g["ms"]]):
                if m not in a.names:
                    others.setdefault(m, set()).add(g["ps"])
    if others:
        print("WARNING: these pixel shaders are also paired with other mesh shaders: %s" % sorted(others)[:5], file=sys.stderr)
    fhead, frows = read_rows(a.fmix32_overlay)
    head, store = P.manifest_rows()
    res = []
    for n in sorted(pss):
        try:
            res.append(build(out, n, store[n], types, frows))
        except (RuntimeError, ValueError) as e:
            res.append({"name": n, "status": "error", "error": str(e)[:300]})
        print(json.dumps({k: v for k, v in res[-1].items() if k != "metallib"}), flush=True)
    store_root = os.path.realpath(P.STORE_ROOT)
    fm_root = os.path.dirname(os.path.realpath(a.fmix32_overlay))
    plain, fm = {}, dict(frows)
    for r in res:
        if r["status"] != "ok":
            continue
        n = r["name"]
        f = list(frows.get(n) or store[n])
        f[1] = r["key"]
        f[4] = os.path.relpath(os.path.realpath(r["metallib"]), store_root)
        f[8] = f[8] + "," + PASS
        fm[n] = f
    with open(os.path.join(out, "overlay.tsv"), "w") as f:
        for h in head:
            f.write(re.sub(r"root=\S+", "root=" + os.path.relpath(store_root, os.path.realpath(out)), h) if "root=" in h else h)
        for f_ in plain.values():
            f.write("\t".join(f_) + "\n")
    with open(os.path.join(out, "fmix32-overlay.tsv"), "w") as f:
        for h in fhead:
            f.write(re.sub(r"root=\S+", "root=" + os.path.relpath(store_root, os.path.realpath(out)), h) if "root=" in h else h)
        for n, f_ in fm.items():
            f.write("\t".join(f_) + "\n")
    with open(os.path.join(out, "half_ps.jsonl"), "w") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    return 0 if all(r["status"] == "ok" for r in res) else 1


if __name__ == "__main__":
    sys.exit(main())
