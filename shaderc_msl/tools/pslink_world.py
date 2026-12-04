#!/usr/bin/env python3
"""The default shader set's pixel-shader input links: rows of the pairs whose pixel shader reads its producer's
outputs under another numbering than the producer exports them (shaderc_msl.ps_input_links), rebuilt with the link
fix, as one overlay (build/r26-pslink-x86_64 in d3d12_metal/tools/default_overlays.txt) and, with the tier stage of
tools/setup.sh, a pipeline tier.

  pslink_world.py ship    WORK [--sources MANIFEST...]  world pairs (pcache manifests; default: the tier manifests of
                                                        the defaults file) -> WORK/enum.json, WORK/ship.json
  pslink_world.py ship16  WORK [--sources ...] [--base WORK32]  the same for pixel shaders with 16-bit inputs (slot
                                   rule, see slots()); WORK32 (default: the defaults file's pslink tree) gives the
                                   32-bit links the mesh fit keeps
  pslink_world.py fit     WORK     mesh_fit of the mesh shaders those pixel shaders read, with the links on, against
                                   the drop lists the layer uses -> WORK/fit_on, WORK/fit_changed.json
  pslink_world.py plan    WORK     the rows to rebuild and the recipe chain of each -> WORK/plan.json
  pslink_world.py prove   WORK     every target with the fix off: its MSL (or key) must equal the row the layer uses
  pslink_world.py build   WORK     the fix on: MSL -> metallib in WORK/cas, results in WORK/build.jsonl
  pslink_world.py overlay WORK     WORK/overlay.tsv (the rebuilt rows, store root); after ship16 also WORK/defaults.txt
                                   (that overlay in front of the defaults file)
  pslink_world.py linkcheck WORK [--defaults FILE]  under FILE (default WORK/defaults.txt) every world pair's pixel
                                   inputs are written by its producer row, WORK's pixel rows read their links, WORK's
                                   mesh rows fit

WORK is build/<name> beside build/shaderc_msl. ship links 32-bit-input pixel shaders by register order; ship16 links
those with 16-bit inputs by the console's slots, where two interpolated 16-bit registers share one param (low and high
halves), and moves their decoded halves (index f16_halves) to the canonical locations of the param. Pixel shaders whose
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
VERSION16 = "r30-pslink16 1"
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


def dxbc_part(name, tag):
    b = open(os.path.join(DXBC, name + ".dxbc"), "rb").read()
    i = b.find(b"DXBC")
    for o in struct.unpack_from("<%dI" % struct.unpack_from("<I", b, i + 28)[0], b, i + 32):
        if b[i + o:i + o + 4] == tag:
            return b[i + o + 8:i + o + 8 + struct.unpack_from("<I", b, i + o + 4)[0]]
    return None


def psv_signature(name, which):
    """One signature ("in", "out" or "pc") of the shader's PSV0 part, one entry per register an element covers:
    {"sem": (kind, NAME, index), "reg", "col", "ct" (component type), "interp"}; None without PSV0."""
    d = dxbc_part(name, b"PSV0")
    if d is None or struct.unpack_from("<I", d, 0)[0] < 36:
        return None
    o = 4 + struct.unpack_from("<I", d, 0)[0]
    counts = dict(zip(("in", "out", "pc"), d[4 + 28:4 + 31]))
    nres = struct.unpack_from("<I", d, o)[0]
    o += 4
    if nres:
        o += 4 + struct.unpack_from("<I", d, o)[0] * nres
    ssz = struct.unpack_from("<I", d, o)[0]
    strings = d[o + 4:o + 4 + ssz]
    o += 4 + ssz
    n = struct.unpack_from("<I", d, o)[0]
    itab = struct.unpack_from("<%dI" % n, d, o + 4)
    o += 4 + 4 * n
    out = []
    if not any(counts.values()):
        return out
    esz = struct.unpack_from("<I", d, o)[0]
    o += 4
    for kind in ("in", "out", "pc"):
        for _ in range(counts[kind]):
            sn, si, rows, row, cs, sk, ct, im = struct.unpack_from("<IIBBBBBB", d, o)
            o += esz
            if kind != which:
                continue
            nm = strings[sn:strings.index(b"\0", sn)].decode().upper()
            for r in range(rows):
                out.append({"sem": (sk, nm, itab[si + r]), "reg": row + r, "col": (cs >> 4) & 3, "ct": ct,
                            "interp": im})
    return out


F16_TYPES = (4, 5, 6)
KIND_POSITION = 3


def slots(els):
    """register -> (slot, half): the console's attribute slots of one signature. Registers take slots in register
    order (SV_Position's too); a 16-bit register (every element an interpolated 16-bit one) takes the high half of
    the slot an earlier 16-bit register opened, if one is open, else opens one. Matches the slot byte of every FSSM
    input record of the corpus but 6 (a register split by component type)."""
    regs = collections.defaultdict(list)
    for e in els:
        regs[e["reg"]].append(e)
    out, n, open_lo = {}, 0, None
    for r in sorted(regs):
        if all(e["ct"] in F16_TYPES and e["sem"][0] == 0 and e["interp"] >= 2 for e in regs[r]):
            if open_lo is not None:
                out[r], open_lo = (open_lo, 1), None
                continue
            out[r], open_lo = (n, 0), n
        else:
            out[r] = (n, None)
        n += 1
    return out


def slot_params(els, so):
    """slot -> param: producers export no param for SV_Position."""
    pos = {so[e["reg"]][0] for e in els if e["sem"][0] == KIND_POSITION}
    return {s: s - sum(1 for p in pos if p < s) for s, _ in so.values() if s not in pos}


def fssm_records(ps):
    """[(register, slot, flags)] per attribute; flags & 0x10: read by 16-bit interpolation (packed halves)."""
    blob = open(os.path.join(DXBC, "fssm", ps + ".fssm"), "rb").read()
    t, o = [], 0x138
    while o + 8 <= len(blob) and blob[o] == 6:
        t.append((blob[o + 1], blob[o + 6], blob[o + 7]))
        o += 8
    return t


def f16_half_location(n, half):
    return 28 - 2 * n + half


def ps_links16(ps, sp, entry):
    """(links, params, f16, why) for a pixel shader: params {attribute: producer param} from the slots of its input
    signature, f16 the attributes read as 16-bit halves; links {location: location}: raw attribute k -> params[k], the
    decoded halves of a 16-bit attribute k (index f16_halves) -> params[k]'s canonical half locations."""
    try:
        recs = fssm_records(ps)
        els = psv_signature(ps, "in")
    except OSError:
        return None, None, None, "no fssm/dxbc"
    if not recs or not els:
        return None, None, None, "no table"
    so = slots(els)
    sp_of = slot_params(els, so)
    params, f16 = {}, set()
    for k, (reg, slot, flags) in enumerate(recs):
        if reg not in so or so[reg][0] != slot or so[reg][1] == 1 or slot not in sp_of:
            return None, None, None, "slot byte disagrees with the signature"
        params[k] = sp_of[slot]
        if flags & 0x10:
            f16.add(k)
    fh = {int(k): v for k, v in (entry.get("f16_halves") or {}).items()}
    if set(fh) != f16:
        return None, None, None, "16-bit attributes disagree with the index"
    halves = {loc: (k, h) for k, pair in fh.items() for h, loc in enumerate(pair)}
    m = spv.Module(spv.load(sp))
    links = {}
    for d in m.interface():
        if d["sc"] != "in" or d["builtin"] is not None:
            continue
        loc = d["location"]
        if loc in halves:
            k, h = halves[loc]
            links[loc] = f16_half_location(params[k], h)
        elif loc is not None and loc < len(recs):
            links[loc] = params[loc]
        else:
            return None, None, None, "input past the table"
    if len(set(links.values())) != len(links) or max(links.values(), default=0) > 29:
        return None, None, None, "linked locations collide"
    return {k: v for k, v in links.items() if k != v}, params, f16, None


PS_ONLY_KINDS = (12, 13, 14, 15)


def producer_check16(prod, ps, params, f16, exported, prod_halves):
    """None when the producer exports one param per slot of its output signature but SV_Position (exported: its
    param count) and, for every attribute, the param its semantics land in is params[k], in the same half and
    component, with the decoded halves of a 16-bit attribute at the canonical locations (prod_halves: its index
    f16_halves); else why."""
    try:
        pout = psv_signature(prod, "out")
        pin = psv_signature(ps, "in")
    except OSError:
        return "no dxbc"
    if pout is None or pin is None or exported is None:
        return "producer unresolved"
    pr_so, ps_so = slots(pout), slots(pin)
    pr_sp = slot_params(pout, pr_so)
    if exported != len(pr_sp):
        return "producer exports %s params than slots" % ("fewer" if exported < len(pr_sp) else "more")
    by_sem = {e["sem"]: e for e in pout}
    for k, (reg, _slot, _flags) in enumerate(fssm_records(ps)):
        s = ps_so[reg][0]
        for r in [x for x, v in ps_so.items() if v[0] == s]:
            for e in (x for x in pin if x["reg"] == r and x["sem"][0] not in PS_ONLY_KINDS):
                q = by_sem.get(e["sem"])
                if q is None:
                    return "semantic not exported"
                pslot, h = pr_so[q["reg"]]
                if q["col"] != e["col"] or pr_sp.get(pslot) != params[k] or h != ps_so[r][1]:
                    return "semantic in another param, half or component"
    for k in f16:
        L = params[k]
        if (prod_halves or {}).get(str(L)) != [f16_half_location(L, 0), f16_half_location(L, 1)]:
            return "producer exports no decoded halves for the param"
    return None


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


def world_set(work, sources, linked):
    """World pipelines (deduplicated), their pixel shaders, the pipelines whose pixel shader linked(name) is true and
    the rows the layer uses for both sides -> WORK/enum.json (with extra fields from the caller)."""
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
    aff = [p for p in pipes if linked(p["ps"])]
    rows = {}
    for p in aff:
        for side, n in (("ps", p["ps"]), ("prod", p["prod"])):
            src, row = resolve(n)
            rows[n] = {"source": src, "row": row, "side": side}
    return pipes, ps_names, aff, rows


def producers_of(aff):
    """pixel shader -> its producers in the title's pipeline library (pairs.json, digest aliases) and the world set."""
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
    return prods


def exported_params(idx, pr):
    """How many params the translated producer exports (index params, else its output locations but the decoded
    f16 halves); None when it is not in the corpus."""
    e = idx.get(pr)
    if e is None:
        return None
    if e.get("params") is not None:
        return len(e["params"])
    sp = spv_path(pr)
    if sp is None:
        return None
    halves = {l for v in (e.get("f16_halves") or {}).values() for l in v}
    m = spv.Module(spv.load(sp))
    return len({d["location"] for d in m.interface() if d["sc"] == "out" and d["location"] is not None
                and d["location"] not in halves})


def cmd_ship(work, sources):
    links = {}

    def linked(n):
        if n not in links:
            sp = spv_path(n)
            links[n] = S.ps_input_links(sp) if sp else None
        return links[n]

    pipes, ps_names, aff, rows = world_set(work, sources, linked)
    enum = {"pipelines": len(pipes), "ps_unique": len(ps_names),
            "ps_linked": sorted(n for n in ps_names if links[n]),
            "ps_missing_spv": sorted(n for n in ps_names if links[n] is None),
            "affected": aff, "rows": rows}
    json.dump(enum, open(os.path.join(work, "enum.json"), "w"), indent=0)
    print("pipelines", len(pipes), "ps", len(ps_names), "linked ps", len(enum["ps_linked"]), "affected pipes", len(aff),
          "missing spv", len(enum["ps_missing_spv"]))

    idx = json.load(open(os.path.join(SPIRV, "index.json")))
    prods = producers_of(aff)
    full_cache = {}

    def full(pr):
        if pr in full_cache:
            return full_cache[pr]
        try:
            out = sig(pr, (b"OSGN", b"OSG1", b"OSG5"))
        except OSError:
            out = None
        n = exported_params(idx, pr)
        full_cache[pr] = None if out is None or n is None else n == len({x["reg"] for x in out if x["sv"] != 1})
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


def cmd_ship16(work, sources, base):
    """The pixel shaders with 16-bit inputs whose attributes the console numbers differently from their producers'
    params, under the slot rule (slots): ship those all of whose producers pass producer_check16. BASE is the 32-bit
    tree (its ship.json): its links join the mesh fit, and the slot rule must give them too."""
    idx = json.load(open(os.path.join(SPIRV, "index.json")))
    res, unlinkable, sixteen = {}, {}, set()

    def linked(n):
        if n not in res:
            res[n] = None
            sp, e = spv_path(n), idx.get(n)
            try:
                recs = fssm_records(n) if sp and e else []
            except OSError:
                recs = []
            if any(f & 0x10 for _, _, f in recs):
                sixteen.add(n)
                lk, params, f16, why = ps_links16(n, sp, e)
                if why:
                    unlinkable[n] = why
                elif lk:
                    res[n] = (lk, params, f16)
        return res[n] is not None

    pipes, ps_names, aff, rows = world_set(work, sources, linked)
    cand = {n: v for n, v in res.items() if v}
    enum = {"pipelines": len(pipes), "ps_unique": len(ps_names), "bits": 16,
            "ps_16bit": sorted(sixteen),
            "ps_linked": sorted(cand), "ps_unlinkable": unlinkable, "affected": aff, "rows": rows}
    json.dump(enum, open(os.path.join(work, "enum.json"), "w"), indent=0)
    print("pipelines", len(pipes), "ps", len(ps_names), "16-bit ps", len(sixteen), "shifted", len(cand),
          "unlinkable", len(unlinkable),
          "affected pipes", len(aff))

    prods = producers_of(aff)
    ship, held, census = {}, {}, collections.Counter()
    for n, (lk, params, f16) in sorted(cand.items()):
        why = {}
        for p in sorted(prods[n]):
            w = producer_check16(p, n, params, f16, exported_params(idx, p), (idx.get(p) or {}).get("f16_halves"))
            if w:
                why[p] = w
        if why:
            w = sorted(set(why.values()))[0]
            census[w] += 1
            held[n] = {"why": w, "producers": why, "links": {str(k): v for k, v in lk.items()}}
        else:
            ship[n] = {str(k): v for k, v in lk.items()}
            census["ship"] += 1
    base_ship = json.load(open(os.path.join(base, "ship.json")))["ship"] if base else {}
    disagree = []
    for n, lk in sorted(base_ship.items()):
        sp, e = spv_path(n), idx.get(n)
        mine = ps_links16(n, sp, e)[0] if sp and e else None
        if mine is None or {str(k): v for k, v in mine.items()} != lk:
            disagree.append(n)
    json.dump({"bits": 16, "ship": ship, "held": held, "base": base_ship, "base_work": base,
               "base_disagree": disagree}, open(os.path.join(work, "ship.json"), "w"), indent=0)
    print(dict(census), "base links", len(base_ship), "the slot rule disagrees with", len(disagree))


def cmd_fit(work):
    import mesh_fit
    shipf = os.path.join(work, "ship.json")
    sj = json.load(open(shipf))
    ship, held, base = sj["ship"], sj["held"], sj.get("base", {})

    def links(path, words=None):
        n = os.path.basename(path)[:-4]
        lk = ship.get(n, base.get(n))
        return {int(k): v for k, v in lk.items()} if lk else {}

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
    if sj.get("base_work"):
        bw = sj["base_work"]
        bon = {json.loads(l)["stem"]: json.loads(l) for l in open(os.path.join(bw, "fit_on", "mesh_fit.jsonl"))}
        store.update({k: bon[k] for k in json.load(open(os.path.join(bw, "fit_changed.json")))})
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
        if not [p for p in ship if ms_of_ps.get(p, set()) & bad]:
            sys.exit("pslink_world: mesh shaders off step 1 that no linked pixel shader reads: %s" % sorted(bad)[:3])
        for p in [p for p in ship if ms_of_ps.get(p, set()) & bad]:
            held[p] = {"why": "a producer would need the split or mesh-as-compute route with the link-aware drop list",
                       "producers": sorted(ms_of_ps[p] & bad)}
            del ship[p]
        json.dump(dict(sj, ship=ship, held=held), open(shipf, "w"), indent=0)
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
    sj = json.load(open(os.path.join(work, "ship.json")))
    bits = sj.get("bits", 32)
    version = VERSION16 if bits == 16 else VERSION
    ps = {n: {int(k): x for k, x in v.items()} for n, v in sj["ship"].items()}
    for n, links in sorted(ps.items()):
        src, row = enum["rows"][n]["source"], enum["rows"][n]["row"]
        t = {"name": n, "stage": "ps", "links": links, "source": src, "row": row, "bits": bits}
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
        elif src.startswith("build/mcc") and row[10] == "hw":
            t.update(chain="ms_mcc")
        else:
            t["chain"] = "unknown"
        targets.append(t)
    for t in targets:
        t["version"] = version
    json.dump({"targets": targets, "version": version}, open(os.path.join(work, "plan.json"), "w"), indent=0)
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
    if t["chain"] == "ms_mcc":
        opts = dict(t["old_opts"])
        if on:
            if t["new_drop"]:
                opts["drop_outputs"] = t["new_drop"]
            else:
                opts.pop("drop_outputs", None)
        msl, passes, _ = cross(spv_path(n), "ms", opts, tmp)
        out, arrays, why = MOP.privatize(msl)
        if out is None:
            raise RuntimeError("mesh outputs not private: %s" % why)
        return out, hashlib.sha256((MOP.VERSION + "\n" + out).encode()).hexdigest(), None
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
            k = hashlib.sha256((t.get("version", VERSION) + "\n" + new).encode()).hexdigest()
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
    plan = json.load(open(os.path.join(work, "plan.json")))
    targets = {t["name"]: t for t in plan["targets"]}
    tag = plan.get("version", VERSION).split()[0] + ":"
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
        f[1] = hashlib.sha256((tag + f[1] + ":" + r["key"]).encode()).hexdigest()
        f[4] = os.path.relpath(r["lib"], STORE_ROOT)
        lines.append("\t".join(f) + "\n")
    with open(os.path.join(work, "overlay.tsv"), "w") as o:
        for h in head:
            o.write(re.sub(r"root=\S+", "root=" + rel, h) if "root=" in h else h)
        o.writelines(lines)
    print("overlay rows", len(lines))
    if json.load(open(os.path.join(work, "ship.json"))).get("bits") == 16:
        d = PD.read_defaults()
        with open(os.path.join(work, "defaults.txt"), "w") as o:
            o.write("# pixel shaders with 16-bit inputs linked to their producers' params (pslink_world.py ship16)\n"
                    "# and the mesh rows whose drop lists change with them, in front of the defaults (%s)\n"
                    % os.path.relpath(PD.defaults_path(), PORT))
            o.write("overlay %s\n" % os.path.relpath(os.path.join(work, "overlay.tsv"), PORT))
            for kind in PD.KINDS:
                for p in d[kind]:
                    o.write("%s %s\n" % (kind, p))
        print("defaults", os.path.join(work, "defaults.txt"))


LOCN = re.compile(r"\[\[user\(locn(\d+)\)\]\]")


def cmd_linkcheck(work, defaults):
    """Every world pair under DEFAULTS (default WORK/defaults.txt): the user(locnN) inputs of the pixel row the layer
    would use must all be written by the producer row it would use (else Metal refuses the pipeline); each pixel row
    of WORK must read exactly the inputs of the row it replaces moved by its links; each mesh row of WORK must stay under the
    threadgroup + mesh size limits. Fails when a pair or row of WORK does not."""
    defaults = defaults or os.path.join(work, "defaults.txt")
    d = PD.read_defaults(defaults)
    mans = []
    for p in d["overlay"]:
        f = absolute(p)
        if not os.path.exists(f):
            continue
        root, rows = None, {}
        for line in open(f):
            if line.startswith("#"):
                m = re.search(r"root=(\S+)", line)
                if m:
                    root = os.path.normpath(os.path.join(os.path.dirname(f), m.group(1)))
                continue
            r = line.rstrip("\n").split("\t")
            rows.setdefault(r[0], r)
        mans.append((f, root, rows))
    mine = os.path.join(work, "overlay.tsv")

    def resolve(n):
        for f, root, rows in mans:
            if n in rows:
                return f, root, rows[n]
        return "store", STORE_ROOT, store_rows().get(n)

    def msl(root, lib):
        p = os.path.join(root, lib)[:-9]
        if os.path.exists(p + ".metal.gz"):
            with gzip.open(p + ".metal.gz", "rt") as f:
                return f.read()
        if os.path.exists(p + ".msl"):
            return open(p + ".msl").read()
        return None

    def spv_locs(n, sc):
        sp = spv_path(n)
        if not sp:
            return None
        return {x["location"] for x in spv.Module(spv.load(sp)).interface()
                if x["sc"] == sc and x["builtin"] is None and x["location"] is not None and not x.get("per_prim")}

    cache = {}

    def inputs(t):
        i = t.find("struct main0_in")
        return {int(x) for x in LOCN.findall(t[i:t.find("};", i)])} if i >= 0 else set()

    def ps_in(n):
        if ("ps", n) not in cache:
            f, root, row = resolve(n)
            out = None
            t = msl(root, row[4]) if row else None
            meta = os.path.join(root, row[4])[:-9] + ".json" if row else None
            if t is not None:
                out = inputs(t)
            elif meta and os.path.exists(meta):
                plan = json.load(open(meta)).get("plan")
                if plan is not None:
                    out = {int(x) for x in LOCN.findall(plan.get("features", {}).get("main0_in", ""))}
            elif row is None:
                out = spv_locs(n, "in")
            cache[("ps", n)] = (out, f)
        return cache[("ps", n)]

    def prod_out(n):
        if ("prod", n) not in cache:
            f, root, row = resolve(n)
            out, size = None, None
            if row is not None:
                lib = row[11] if len(row) > 11 and row[10] == "split64" and row[11] != "-" else row[4]
                t = msl(root, lib)
                if t is not None:
                    out = {int(x) for x in LOCN.findall(t)}
                    if row[2] == "ms":
                        size = (P.tg_bytes(t)[0], P.mesh_bytes(t))
                else:
                    meta = os.path.join(root, lib)[:-9] + ".json"
                    locs = spv_locs(n, "out")
                    if locs is not None and os.path.exists(meta):
                        drop = set()
                        for p in json.load(open(meta)).get("passes", []):
                            if p["pass"] == "drop_outputs":
                                drop |= set(p["locations"])
                        out = locs - drop
            cache[("prod", n)] = (out, f, size)
        return cache[("prod", n)]

    pairs = {(p["prod"], p["ps"]) for p in world_pipes([os.path.join(absolute(t), "pcache-tier.txt") for t in d["tier"]
                                                      if os.path.exists(os.path.join(absolute(t), "pcache-tier.txt"))])}
    enum = json.load(open(os.path.join(work, "enum.json")))
    pairs |= {(p["prod"], p["ps"]) for p in enum["affected"]}
    c, bad = collections.Counter(), []
    for pr, ps in sorted(pairs):
        pin, psrc = ps_in(ps)
        pout, prsrc, _ = prod_out(pr)
        ours = mine in (psrc, prsrc)
        if pin is None or pout is None:
            c[("unknown", ours)] += 1
            continue
        miss = sorted(pin - pout)
        c[("missing" if miss else "ok", ours)] += 1
        if miss:
            bad.append({"prod": pr, "ps": ps, "missing": miss, "ours": ours})
    plan = json.load(open(os.path.join(work, "plan.json")))["targets"]
    rows = {}
    for t in plan:
        f, root, row = resolve(t["name"])
        if f != mine:
            rows[t["name"]] = "not the layer's row"
        elif t["stage"] == "ps":
            want = {int(k): v for k, v in t["links"].items()}
            got = ps_in(t["name"])[0]
            exp = {want.get(l, l) for l in inputs(gz(t["layer_lib"]))}
            rows[t["name"]] = "ok" if got == exp else "inputs %s, links give %s" % (sorted(got or ()), sorted(exp))
        else:
            size = prod_out(t["name"])[2]
            fits = size and size[0] is not None and not P.over(*size)
            rows[t["name"]] = "ok" if fits else "over the limits %s" % (size,)
    json.dump({"counts": {"%s %s" % k: v for k, v in c.items()}, "bad": bad, "rows": rows},
              open(os.path.join(work, "linkcheck.json"), "w"), indent=0)
    print("pairs", len(pairs), dict(c))
    print("rows", collections.Counter(v if v in ("ok", "not the layer's row") else v.split()[0] for v in rows.values()))
    ours_bad = [b for b in bad if b["ours"]]
    if ours_bad or any(v != "ok" for v in rows.values()):
        sys.exit("pslink_world: %d pairs of WORK's rows read inputs their producer does not write, %d rows not ok"
                 % (len(ours_bad), sum(1 for v in rows.values() if v != "ok")))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["ship", "ship16", "fit", "plan", "prove", "build", "overlay", "linkcheck"])
    ap.add_argument("work")
    ap.add_argument("names", nargs="*", help="prove, build: only these shaders")
    ap.add_argument("--sources", nargs="+", help="ship: pcache manifests (default: the defaults file's tier manifests)")
    ap.add_argument("--base", help="ship16: the 32-bit tree (default: the defaults file's pslink overlay's folder)")
    ap.add_argument("--defaults", help="linkcheck: the defaults file (default: WORK/defaults.txt)")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    work = os.path.abspath(a.work)
    only = set(a.names) or None
    if a.cmd == "ship":
        cmd_ship(work, a.sources)
    elif a.cmd == "ship16":
        trees = [os.path.dirname(absolute(p)) for p in PD.read_defaults()["overlay"] if SELF in p]
        base = a.base or next((t for t in trees if os.path.exists(os.path.join(t, "ship.json"))), None)
        cmd_ship16(work, a.sources, os.path.abspath(base) if base else None)
    elif a.cmd == "linkcheck":
        cmd_linkcheck(work, a.defaults)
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
