#!/usr/bin/env python3
"""The default shader set's pixel-shader input links: rows of the pairs whose pixel shader reads its producer's
outputs under another numbering than the producer exports them (shaderc_msl.ps_input_links), rebuilt with the link
fix, as one overlay (build/r26-pslink-x86_64 in d3d12_metal/tools/default_overlays.txt) and, with the tier stage of
tools/setup.sh, a pipeline tier.

  pslink_world.py ship    WORK [--sources MANIFEST...]  world pairs (pcache manifests; default: the tier manifests of
                                                        the defaults file) -> WORK/enum.json, WORK/ship.json
  pslink_world.py fit     WORK     mesh_fit of the mesh shaders those pixel shaders read, with the links on, against
                                   the store's mesh_fit.jsonl -> WORK/fit_on, WORK/fit_changed.json
  pslink_world.py plan    WORK     the rows to rebuild and the recipe chain of each -> WORK/plan.json
  pslink_world.py prove   WORK     every target with the fix off: its MSL (or key) must equal the row the layer uses
  pslink_world.py build   WORK     the fix on: MSL -> metallib in WORK/cas, results in WORK/build.jsonl
  pslink_world.py overlay WORK     WORK/overlay.tsv (the rebuilt rows, store root)

WORK is build/<name> beside build/shaderc_msl. Only 32-bit-input pixel shaders are linked: a producer of a 16-bit-input
pixel shader exports fewer params than registers, so the numbering shift is not real there. Pixel shaders whose
producers export fewer params than registers (compiled for their pixel shader) are held. A pixel shader with no row in
any overlay or the store is built on demand by the layer and gets no row here. Overlays named *pslink* in the defaults
file are not read (their own rows are what this tool makes).
PSLINK_SKIP_CHAINS=a,b skips recipe chains in prove and build (default ps_new)."""
import argparse
import collections
import concurrent.futures as cf
import gzip
import hashlib
import json
import multiprocessing
import os
import re
import struct
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PORT, "d3d12_metal", "tools"))
os.environ["SHADERC_PS_LINK"] = "1"
import port_defaults as PD  # noqa: E402
import shaderc_msl as S  # noqa: E402
import spv  # noqa: E402
import mesh_tg_pack as P  # noqa: E402
import mesh_out_private as MOP  # noqa: E402
import mspeed_passes as MP  # noqa: E402
import msl_instrument as MI  # noqa: E402
import mspeed_overlay as MO  # noqa: E402
import wired2_passes as W  # noqa: E402
import rehash_world as RW  # noqa: E402
import sstruct_passes as SP  # noqa: E402
MP.PASSES.setdefault("chain_segments_all", SP.chain_segments_all)
STORE_ROOT = P.STORE_ROOT
SSTRUCT_PASSES = ["chain_segments_all" if p == "chain_segments" else p for p in MO.DEFAULT_PASSES]

SPIRV = PD.spirv_dir()
DXBC = os.path.join(os.path.dirname(SPIRV), "dxbc")
BUILD = os.path.join(PORT, "build")
STORE = os.path.join(BUILD, "shaderc_msl", "runs", "main", "manifest.tsv")
PAIRS = os.path.join(BUILD, "shaderc_msl", "pipelines", "pairs.json")
STORE_FIT = os.path.join(BUILD, "shaderc_msl", "mesh", "mesh_fit.jsonl")
SELF = "pslink"
VERSION = "r26-pslink 1"
WIRED2 = ["hash_noinline"]
PS_PASSES = os.environ.get("R26_PS_PASSES", "fp_inline,hash_memo").split(",")


def decode(n):
    return re.sub(r"~([0-9a-f]{2})", lambda m: chr(int(m.group(1), 16)), n)


def load_manifest(p):
    rows = {}
    for line in open(p):
        if line.startswith("#"):
            continue
        r = line.rstrip("\n").split("\t")
        rows.setdefault(r[0], r)
    return rows


def absolute(p):
    return p if os.path.isabs(p) else os.path.join(PORT, p)


def default_overlays():
    return [p for p in PD.read_defaults()["overlay"] if SELF not in p and os.path.exists(absolute(p))]


def default_tier_manifests():
    out = []
    for t in PD.read_defaults()["tier"]:
        f = os.path.join(absolute(t), "pcache-tier.txt")
        if SELF not in t and os.path.exists(f):
            out.append(f)
    return out


def spv_path(name):
    p = os.path.join(SPIRV, name + ".spv")
    if os.path.exists(p):
        return p
    for d in ("library", "exe", "fspx", "bvh"):
        q = os.path.join(SPIRV, d, name + ".spv")
        if os.path.exists(q):
            return q
    return None


def sig(name, tags):
    b = open(os.path.join(DXBC, name + ".dxbc"), "rb").read()
    i = b.find(b"DXBC")
    for o in struct.unpack_from("<%dI" % struct.unpack_from("<I", b, i + 28)[0], b, i + 32):
        tag, size = b[i + o:i + o + 4], struct.unpack_from("<I", b, i + o + 4)[0]
        if tag not in tags:
            continue
        d = b[i + o + 8:i + o + 8 + size]
        es, skip = {b"ISGN": (24, 0), b"OSGN": (24, 0), b"ISG1": (32, 4), b"OSG1": (32, 4), b"OSG5": (28, 4)}[tag]
        els = []
        for k in range(struct.unpack_from("<I", d, 0)[0]):
            no, si, sv, ct, reg = struct.unpack_from("<5I", d, 8 + k * es + skip)
            nm = d[no:d.index(b"\0", no)].decode().upper()
            els.append({"sem": (nm, si), "sv": sv, "reg": reg})
        return els
    return None


def fssm_table(ps):
    blob = open(os.path.join(DXBC, "fssm", ps + ".fssm"), "rb").read()
    t, o = [], 0x138
    while o + 8 <= len(blob) and blob[o] == 6:
        t.append((blob[o + 1], blob[o + 7]))
        o += 8
    return t


def producer_links(prod, ps):
    pin = sig(ps, (b"ISGN", b"ISG1"))
    pout = sig(prod, (b"OSGN", b"OSG1", b"OSG5"))
    if pin is None or pout is None:
        return None, "no signature"
    order = sorted({e["reg"] for e in pout if e["sv"] != 1})
    by_sem = {e["sem"]: e["reg"] for e in pout}
    out = {}
    for k, (r, _f) in enumerate(fssm_table(ps)):
        sems = [e["sem"] for e in pin if e["reg"] == r and e["sv"] == 0]
        regs = {by_sem.get(s) for s in sems}
        if not sems or None in regs:
            return None, "semantic %s not exported" % (sems,)
        if len(regs) != 1:
            return None, "split register"
        out[k] = order.index(regs.pop())
    return out, None


def world_pipes(sources):
    pipes = []
    for f in sources:
        for line in open(f):
            if line.startswith("#"):
                continue
            c = line.rstrip("\n").split("\t")
            if len(c) < 5:
                continue
            body = c[4]
            if body[0] not in "RM":
                continue
            ps = re.search(r"\bps=(\S+)", body)
            prod = re.search(r"\b(?:ms|vs)=(\S+)", body)
            if not ps or ps.group(1) == "-" or not prod:
                continue
            ps = ps.group(1)
            pipes.append({"key": c[0], "kind": body[0], "prod": decode(prod.group(1).split("@")[0]),
                          "ps": decode(ps.split("@")[0])})
    return pipes


def cmd_ship(work, sources):
    os.makedirs(work, exist_ok=True)
    sources = sources or default_tier_manifests()
    if not sources:
        sys.exit("pslink_world: no pcache manifests to take the world pairs from")
    mans = [(p, load_manifest(absolute(p))) for p in default_overlays()]
    store = load_manifest(STORE)

    def resolve(name):
        for p, m in mans:
            if name in m:
                return p, m[name]
        return "store", store.get(name)

    pipes = []
    seen = set()
    for p in world_pipes(sources):
        if p["key"] not in seen:
            seen.add(p["key"])
            pipes.append(p)
    ps_names = sorted({p["ps"] for p in pipes})
    links = {}
    for n in ps_names:
        sp = spv_path(n)
        links[n] = S.ps_input_links(sp) if sp else None
    aff = [p for p in pipes if links[p["ps"]]]
    rows = {}
    for p in aff:
        for side, n in (("ps", p["ps"]), ("prod", p["prod"])):
            src, row = resolve(n)
            rows[n] = {"source": src, "row": row, "side": side}
    enum = {"pipelines": len(pipes), "ps_unique": len(ps_names),
            "ps_linked": sorted(n for n in ps_names if links[n]),
            "ps_missing_spv": sorted(n for n in ps_names if links[n] is None),
            "affected": aff, "rows": rows}
    json.dump(enum, open(os.path.join(work, "enum.json"), "w"), indent=0)
    print("pipelines", len(pipes), "ps", len(ps_names), "linked ps", len(enum["ps_linked"]), "affected pipes", len(aff),
          "missing spv", len(enum["ps_missing_spv"]))

    idx = json.load(open(os.path.join(SPIRV, "index.json")))
    pairs = json.load(open(PAIRS))
    group = {}
    for first, rest in pairs.get("digest_aliases", {}).items():
        for n in [first] + rest:
            group[n] = [first] + rest
    prods = collections.defaultdict(set)
    for g in pairs["graphics"]:
        pr = g.get("ms") or g.get("vs")
        if pr and g.get("ps"):
            for p in group.get(g["ps"], [g["ps"]]):
                for q in group.get(pr, [pr]):
                    prods[p].add(q)
    for p in aff:
        prods[p["ps"]].add(p["prod"])

    full_cache = {}

    def full(pr):
        if pr in full_cache:
            return full_cache[pr]
        try:
            out = sig(pr, (b"OSGN", b"OSG1", b"OSG5"))
        except OSError:
            out = None
        e = idx.get(pr)
        if out is None or e is None:
            full_cache[pr] = None
            return None
        regs = len({x["reg"] for x in out if x["sv"] != 1})
        if e.get("params") is not None:
            n = len(e["params"])
        else:
            halves = {l for v in (e.get("f16_halves") or {}).values() for l in v}
            m = spv.Module(spv.load(spv_path(pr)))
            n = len({d["location"] for d in m.interface() if d["sc"] == "out" and d["location"] is not None
                     and d["location"] not in halves})
        full_cache[pr] = n == regs
        return full_cache[pr]

    ship, held, census = {}, {}, collections.Counter()
    for n in enum["ps_linked"]:
        lk = links[n]
        st = [full(p) for p in sorted(prods[n])]
        agree = True
        for p in sorted(prods[n]):
            if not full(p):
                continue
            pl = producer_links(p, n)[0]
            if pl is None or {k: v for k, v in pl.items() if k != v} != lk:
                agree = False
        if all(s is True for s in st) and agree:
            ship[n] = {str(k): v for k, v in lk.items()}
            census["ship"] += 1
        else:
            why = "producer exports fewer params than registers" if any(s is False for s in st) else \
                ("producer unresolved" if any(s is None for s in st) else "semantic disagreement")
            census[why] += 1
            held[n] = {"why": why, "producers": {p: full(p) for p in sorted(prods[n])}}
    json.dump({"ship": ship, "held": held}, open(os.path.join(work, "ship.json"), "w"), indent=0)
    print(dict(census))


def cmd_fit(work):
    import mesh_fit
    shipf = os.path.join(work, "ship.json")
    sj = json.load(open(shipf))
    ship, held = sj["ship"], sj["held"]

    def links(path, words=None):
        n = os.path.basename(path)[:-4]
        return {int(k): v for k, v in ship[n].items()} if n in ship else {}

    S.ps_input_links = links
    pairs = json.load(open(PAIRS))
    group = {}
    for first, rest in pairs.get("digest_aliases", {}).items():
        for n in [first] + rest:
            group[n] = [first] + rest
    ms_of_ps = collections.defaultdict(set)
    for g in pairs["graphics"]:
        if g.get("ms") and g.get("ps"):
            for p in group.get(g["ps"], [g["ps"]]):
                ms_of_ps[p].update(group.get(g["ms"], [g["ms"]]))
    store = {json.loads(l)["stem"]: json.loads(l) for l in open(STORE_FIT)}
    out = os.path.join(work, "fit_on")
    sf = os.path.join(work, "fit_stems.txt")
    while True:
        stems = set()
        for p in ship:
            stems |= ms_of_ps.get(p, set())
        open(sf, "w").write("".join(s + "\n" for s in sorted(stems)))
        sys.argv = ["mesh_fit.py", "--spirv-dir", SPIRV, "--pairs", PAIRS, "--out", out, "--jobs", "2", "--stems", sf]
        mesh_fit.main()
        on = {json.loads(l)["stem"]: json.loads(l) for l in open(os.path.join(out, "mesh_fit.jsonl"))}
        changed = sorted(k for k in on if k in store and on[k] != store[k])
        bad = {k for k in changed if on[k].get("step") != 1}
        if not bad:
            break
        for p in [p for p in ship if ms_of_ps.get(p, set()) & bad]:
            held[p] = {"why": "a producer would need the split or mesh-as-compute route with the link-aware drop list",
                       "producers": sorted(ms_of_ps[p] & bad)}
            del ship[p]
        json.dump({"ship": ship, "held": held}, open(shipf, "w"), indent=0)
        print("held for their producers:", sorted(held))
    json.dump(changed, open(os.path.join(work, "fit_changed.json"), "w"))
    print("mesh shaders checked", len(on), "changed by the links", len(changed), "linked pixel shaders", len(ship))


_STORE = None


def store_rows():
    global _STORE
    if _STORE is None:
        _STORE = P.manifest_rows()[1]
    return _STORE


def ab(p):
    return os.path.normpath(p if os.path.isabs(p) else os.path.join(STORE_ROOT, p))


def gz(lib):
    with gzip.open(lib[:-9] + ".metal.gz", "rt") as f:
        return f.read()


def cmd_plan(work):
    enum = json.load(open(os.path.join(work, "enum.json")))
    fit = {json.loads(l)["stem"]: json.loads(l) for l in open(os.path.join(work, "fit_on", "mesh_fit.jsonl"))}
    changed = set(json.load(open(os.path.join(work, "fit_changed.json"))))
    psdir = os.path.join(BUILD, "wired2-x86_64", "psni")
    psplan = json.load(open(os.path.join(psdir, "plan.json")))["rows"]
    bj = {}
    for l in open(os.path.join(psdir, "build.jsonl")):
        r = json.loads(l)
        bj[os.path.normpath(r["lib"])] = r
    msp = {}
    msdir = os.path.join(BUILD, "mspeed-x86_64")
    for d in sorted(os.listdir(msdir)):
        f = os.path.join(msdir, d, "mspeed.jsonl")
        if os.path.exists(f):
            for l in open(f):
                r = json.loads(l)
                if r.get("status") == "ok":
                    msp[os.path.normpath(r["metallib"])] = r
    targets = []
    ps = {n: {int(k): x for k, x in v.items()} for n, v in json.load(open(os.path.join(work, "ship.json")))["ship"].items()}
    for n, links in sorted(ps.items()):
        src, row = enum["rows"][n]["source"], enum["rows"][n]["row"]
        t = {"name": n, "stage": "ps", "links": links, "source": src, "row": row, "bits": 32}
        if src.startswith("build/wired2"):
            w = psplan[n]
            base = os.path.normpath(os.path.join(w["root"], w["row"][4]))
            rec = bj[base]
            t["layer_lib"] = ab(row[4])
            if rec["source"] == "metal.gz" and base in msp:
                t.update(chain="ps_mspeed+wired2", base_lib=base, mspeed_passes=PS_PASSES)
            elif rec["source"] == "spirv":
                t.update(chain="ps_spirv+wired2", base_lib=base, base_manifest=w["manifest"])
            else:
                t["chain"] = "unknown"
        elif src.startswith("build/mspeed"):
            t.update(chain="ps_mspeed", layer_lib=ab(row[4]), base_lib=ab(row[4]), mspeed_passes=PS_PASSES)
        elif row is None:
            t.update(chain="ps_new")
        else:
            t["chain"] = "unknown"
        targets.append(t)
    prods = {p["prod"] for p in enum["affected"] if p["ps"] in ps}
    mans = [(p, load_manifest(absolute(p))) for p in default_overlays()]

    def resolve(n):
        for p, m in mans:
            if n in m:
                return p, m[n]
        return "store", store_rows().get(n)

    for n in sorted(prods | changed):
        src, row = resolve(n)
        if row is None or row[2] != "ms" or n not in changed:
            continue
        old_opts = P.opts_of(store_rows()[n]) if n in store_rows() else {}
        f = fit.get(n, {})
        new_drop = f.get("drop") if f.get("step", 0) >= 1 else None
        t = {"name": n, "stage": "ms", "source": src, "row": row, "old_opts": old_opts, "new_drop": new_drop,
             "new_widths": f.get("widths"), "step": f.get("step"), "layer_lib": ab(row[4])}
        if f.get("step") != 1:
            t["chain"] = "unsupported step %s" % f.get("step")
        elif src.startswith("build/mspeed"):
            t.update(chain="ms_mspeed", spv_dir=SPIRV, passes=MO.DEFAULT_PASSES)
        elif src.startswith("build/sstruct"):
            t.update(chain="ms_mspeed", spv_dir=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(t["layer_lib"]))), "spv"),
                     passes=SSTRUCT_PASSES)
        elif src == "store" and (len(row) <= 10 or row[10] in ("hw", "-")):
            t.update(chain="ms_store")
        else:
            t["chain"] = "unknown"
        targets.append(t)
    json.dump({"targets": targets}, open(os.path.join(work, "plan.json"), "w"), indent=0)
    print(collections.Counter((t["stage"], t["chain"]) for t in targets))


def cross(spv_file, stage, opts, tmp):
    raw = open(spv_file, "rb").read()
    words = list(S.spv.struct.unpack("<%dI" % (len(raw) // 4), raw))
    w, passes, extra = S.prepare(words, stage, opts)
    os.makedirs(tmp, exist_ok=True)
    base = os.path.join(tmp, hashlib.sha256(spv_file.encode()).hexdigest()[:16])
    open(base + ".spv", "wb").write(S.spv.to_bytes(w))
    rc, out, err, dt = S.run([S.SPIRV_CROSS, base + ".spv", *S.RECIPE["cross"], "--msl-version",
                              str(S.RECIPE["msl_version"]), *extra, "--output", base + ".metal"], S.RECIPE["cross_timeout"])
    if rc != 0:
        raise RuntimeError("spirv-cross failed: " + (err or b"").decode("utf-8", "replace")[-300:])
    text = open(base + ".metal", encoding="utf-8", errors="replace").read()
    for ext in (".spv", ".metal"):
        try:
            os.remove(base + ext)
        except OSError:
            pass
    raw_bytes = len(text.encode())
    fixed, _ = S.msl_fixups(text, passes)
    return (fixed if fixed is not None else text), passes, raw_bytes


def msl_of(t, on, tmp):
    n = t["name"]
    if t["chain"].startswith("ps_mspeed"):
        srow = store_rows()[n]
        meta = MI.cas_meta(srow, "ps")
        opts = MI.opts_from(meta)
        if on:
            opts["link_inputs"] = t["links"]
        msl, passes, raw_bytes = cross(spv_path(n), "ps", opts, tmp)
        if not on and meta.get("msl_bytes") and raw_bytes != meta["msl_bytes"]:
            raise RuntimeError("store recipe mismatch %d != %d" % (raw_bytes, meta["msl_bytes"]))
        out, info = MP.apply(msl, t["mspeed_passes"])
        key = hashlib.sha256((MO.VERSION + "\n" + ",".join(t["mspeed_passes"]) + "\n" + out).encode()).hexdigest()
        if t["chain"] == "ps_mspeed+wired2":
            base = out
            for p in WIRED2:
                out, _ = W.PASSES[p](out)
            return out, hashlib.sha256(out.encode()).hexdigest(), key
        return out, key, None
    if t["chain"] == "ms_mspeed":
        srow = store_rows()[n]
        if len(srow) > 10 and srow[10] == "split64":
            raise RuntimeError("split64 store row")
        opts = dict(t["old_opts"])
        if on:
            if t["new_drop"]:
                opts["drop_outputs"] = t["new_drop"]
            else:
                opts.pop("drop_outputs", None)
        sp = os.path.join(t["spv_dir"], n + ".spv")
        msl, passes, _ = cross(sp, "ms", opts, tmp)
        new, arrays, why = MOP.privatize(msl)
        if new is not None:
            msl = new
        out, info = MP.apply(msl, t["passes"])
        key = hashlib.sha256((MO.VERSION + "\n" + ",".join(t["passes"]) + "\n" + out).encode()).hexdigest()
        return out, key, None
    raise RuntimeError("chain %s has no MSL replay here" % t["chain"])


def spirv_chain(t, on, cas, tmp):
    import out_types
    n = t["name"]
    sp = spv_path(n)
    if t["chain"] == "ps_new":
        opts = {}
    else:
        meta = json.load(open(t["base_lib"][:-9] + ".json"))
        opts = RW.opts_of(meta)
        if "output_variants" in opts:
            opts["output_signature"] = out_types.dxbc_targets(S.dxbc_of(sp))
    opts["link_inputs"] = t["links"] if on else {}
    orig = S.msl_fixups
    if t["chain"] == "ps_spirv+wired2":
        def fixups(text, passes):
            tx, info = orig(text, passes)
            cur = tx if tx is not None else text
            changed = tx is not None
            for p in WIRED2:
                new, i = W.PASSES[p](cur)
                if new != cur:
                    cur, changed = new, True
            return (cur if changed else None), info
        S.msl_fixups = fixups
    try:
        r = S.compile_one(sp, "ps", cas, S.translator_id(SPIRV), opts, tmp=tmp, keep_msl=True)
    finally:
        S.msl_fixups = orig
    return r


def prove_one(work, t):
    tmp = os.path.join(work, "tmp", str(os.getpid()))
    r = {"name": t["name"], "stage": t["stage"], "chain": t["chain"]}
    try:
        if t["chain"] == "ps_spirv+wired2":
            res = spirv_chain(t, False, os.path.join(work, "prove_cas"), tmp)
            lib = os.path.join(work, "prove_cas", res["key"][:2], res["key"] + ".metallib")
            mine = gz(lib)
            r["key_equal"] = os.path.basename(t["layer_lib"]) == os.path.basename(lib)
            r["variants"] = sorted((res.get("output_variants") or {}).keys())
            lm = json.load(open(t["layer_lib"][:-9] + ".json")) if os.path.exists(t["layer_lib"][:-9] + ".json") else {}
            r["layer_variants"] = sorted((lm.get("output_variants") or {}).keys())
        elif t["chain"] == "ms_store":
            meta = json.load(open(t["layer_lib"][:-9] + ".json"))
            opts = RW.opts_of(meta)
            sp = spv_path(t["name"])
            raw = open(sp, "rb").read()
            words = list(S.spv.struct.unpack("<%dI" % (len(raw) // 4), raw))
            _, rpasses, rextra = S.prepare(words, "ms", opts)
            r["key_equal"] = S.cache_key(raw, S.translator_id(SPIRV), rpasses, rextra) == meta["key"]
            _, _, raw_bytes = cross(sp, "ms", opts, tmp)
            r["msl_equal"] = raw_bytes == meta["msl_bytes"]
            r["status"] = "ok"
            return r
        elif t["chain"] == "ps_new":
            r["msl_equal"] = None
            r["status"] = "no layer row (built on demand by the layer)"
            return r
        else:
            mine, key, base_key = msl_of(t, False, tmp)
            r["key_equal"] = os.path.basename(t["layer_lib"])[:-9] == key
            if base_key:
                r["base_key_equal"] = os.path.basename(t["base_lib"])[:-9] == base_key
        layer = gz(t["layer_lib"])
        r["msl_equal"] = mine == layer
        r["msl_bytes"] = len(layer.encode())
        r["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        r["status"] = "fail"
        r["error"] = str(e)[:400]
    return r


def compile_msl(text, lib, tmp):
    os.makedirs(os.path.dirname(lib), exist_ok=True)
    if not os.path.exists(lib):
        RW.compile_msl(text, lib, tmp)
    with gzip.open(lib[:-9] + ".metal.gz", "wt", compresslevel=1) as g:
        g.write(text)


def build_one(work, t):
    tmp = os.path.join(work, "tmp", str(os.getpid()))
    os.makedirs(tmp, exist_ok=True)
    t0 = time.monotonic()
    r = {"name": t["name"], "stage": t["stage"], "chain": t["chain"]}
    try:
        if t["chain"] == "ms_store":
            meta = json.load(open(t["layer_lib"][:-9] + ".json"))
            opts = RW.opts_of(meta)
            if t["new_drop"]:
                opts["drop_outputs"] = t["new_drop"]
            else:
                opts.pop("drop_outputs", None)
            res = S.compile_one(spv_path(t["name"]), "ms", os.path.join(work, "cas"), S.translator_id(SPIRV), opts,
                                tmp=tmp, keep_msl=True)
            if res.get("status") != "ok":
                raise RuntimeError("compile_one %s %s" % (res.get("status"), res.get("error", "")[:300]))
            r["lib"] = os.path.join(work, "cas", res["key"][:2], res["key"] + ".metallib")
            r["key"] = res["key"]
            new = gz(r["lib"])
        elif t["chain"] in ("ps_spirv+wired2", "ps_new"):
            res = spirv_chain(t, True, os.path.join(work, "cas"), tmp)
            if res.get("status") != "ok":
                raise RuntimeError("compile_one %s %s" % (res.get("status"), res.get("error", "")[:300]))
            r["lib"] = os.path.join(work, "cas", res["key"][:2], res["key"] + ".metallib")
            r["key"] = res["key"]
            r["variants"] = sorted((res.get("output_variants") or {}).keys())
            r["plan_push"] = res["plan"]["push"]
            new = gz(r["lib"])
        else:
            new, key, _ = msl_of(t, True, tmp)
            k = hashlib.sha256((VERSION + "\n" + new).encode()).hexdigest()
            r["lib"] = os.path.join(work, "cas", k[:2], k + ".metallib")
            r["key"] = k
            compile_msl(new, r["lib"], tmp)
        if t.get("layer_lib") and os.path.exists(t["layer_lib"][:-9] + ".metal.gz"):
            old = gz(t["layer_lib"]).splitlines()
            nl = new.splitlines()
            r["lines_changed"] = sum(1 for a, b in zip(old, nl) if a != b) + abs(len(old) - len(nl))
            r["only_locn"] = len(old) == len(nl) and all(a == b or ("[[user(locn" in a and "[[user(locn" in b)
                                                         for a, b in zip(old, nl))
        r["status"] = "ok"
    except Exception as e:  # noqa: BLE001
        r["status"] = "fail"
        r["error"] = str(e)[:600]
    r["s"] = round(time.monotonic() - t0, 1)
    return r


def run_all(work, fn, out, only, jobs):
    targets = json.load(open(os.path.join(work, "plan.json")))["targets"]
    targets = [t for t in targets if not t["chain"].startswith(("unknown", "unsupported"))]
    if only:
        targets = [t for t in targets if t["name"] in only]
    skip = [c for c in os.environ.get("PSLINK_SKIP_CHAINS", "ps_new").split(",") if c]
    targets = [t for t in targets if t["chain"] not in skip]
    res = []
    with cf.ProcessPoolExecutor(jobs) as ex:
        futs = [ex.submit(fn, work, t) for t in targets]
        for f in cf.as_completed(futs):
            r = f.result()
            res.append(r)
            print(json.dumps(r), flush=True)
    with open(out, "w") as f:
        for r in sorted(res, key=lambda r: r["name"]):
            f.write(json.dumps(r) + "\n")
    return res


def cmd_overlay(work):
    targets = {t["name"]: t for t in json.load(open(os.path.join(work, "plan.json")))["targets"]}
    built = {json.loads(l)["name"]: json.loads(l) for l in open(os.path.join(work, "build.jsonl"))}
    head, _ = P.manifest_rows()
    rel = os.path.relpath(STORE_ROOT, work)
    lines = []
    for n, r in sorted(built.items()):
        if r["status"] != "ok":
            continue
        t = targets[n]
        if t["row"] is None:
            continue
        f = list(t["row"])
        f[1] = hashlib.sha256(("r26-pslink:" + f[1] + ":" + r["key"]).encode()).hexdigest()
        f[4] = os.path.relpath(r["lib"], STORE_ROOT)
        lines.append("\t".join(f) + "\n")
    with open(os.path.join(work, "overlay.tsv"), "w") as o:
        for h in head:
            o.write(re.sub(r"root=\S+", "root=" + rel, h) if "root=" in h else h)
        o.writelines(lines)
    print("overlay rows", len(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["ship", "fit", "plan", "prove", "build", "overlay"])
    ap.add_argument("work")
    ap.add_argument("names", nargs="*", help="prove, build: only these shaders")
    ap.add_argument("--sources", nargs="+", help="ship: pcache manifests (default: the defaults file's tier manifests)")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    only = set(a.names) or None
    if a.cmd == "ship":
        cmd_ship(work, a.sources)
    elif a.cmd == "fit":
        cmd_fit(work)
    elif a.cmd == "plan":
        cmd_plan(work)
    elif a.cmd == "prove":
        rs = run_all(work, prove_one, os.path.join(work, "prove.jsonl"), only, a.jobs)
        print(collections.Counter((r["stage"], r["chain"], r["status"], r.get("msl_equal"), r.get("key_equal")) for r in rs))
        bad = [r["name"] for r in rs if r["status"] != "ok" or r.get("msl_equal") is False or r.get("key_equal") is False]
        if bad:
            sys.exit("pslink_world: the recipe does not reproduce the layer's row for %d shaders (first: %s)" % (len(bad), bad[0]))
    elif a.cmd == "build":
        rs = run_all(work, build_one, os.path.join(work, "build.jsonl"), only, a.jobs)
        print(collections.Counter((r["stage"], r["status"], r.get("only_locn")) for r in rs))
        bad = [r["name"] for r in rs if r["status"] != "ok"]
        if bad:
            sys.exit("pslink_world: %d rows failed to build (first: %s)" % (len(bad), bad[0]))
    elif a.cmd == "overlay":
        cmd_overlay(work)


if __name__ == "__main__":
    multiprocessing.set_start_method("fork")
    main()
