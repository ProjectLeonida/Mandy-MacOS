#!/usr/bin/env python3
"""GPU-side miss ring for pixel shaders whose T# words live in GPU-written constant data the CPU cannot read.

Each named pixel shader is rebuilt from the MSL of its CURRENT default row (the first of the defaults manifest's
fmix32-overlay, overlays and the store that names it) with two changes: main0 gets "device atomic_uint* _mdbg
[[buffer(30)]]", and every 8-word bindless image lookup (the descriptor-table hash probe; index 0 is the miss, the
RGBA8_UNORM fallback) is followed by a check that, on a miss, records the 8 T# words. Nothing else changes, so the
row keeps its recipe (passes, draw-index, hash memo) and only gains the token r92_missring in its passes column.

  missring.py build OUT --shader ID:REGEX... [--defaults FILE] [--pipelines PCACHE_MANIFEST...] [--names FILE]
                        [--rehash-done DIR...] [--jobs N] [--limit N]
  missring.py build OUT --prod [--all-ps | --shader ID:REGEX...] [--ring-index N] [--min-free-gib G] ...  production mode
  missring.py verify OUT                recompile every patched MSL with xcrun metal -c and the store recipe flags
  missring.py sites OUT                 one line per shader: id, variant, lookup function, instrumented / skipped sites

build writes OUT/overlay.tsv (only the patched rows), OUT/fmix32-overlay.tsv (those rows first, then the defaults'
fmix32-overlay: the layer puts the fmix32 overlay ahead of every overlay line, so the rows only win from there),
OUT/defaults-r92.txt (the defaults manifest with that fmix32-overlay line and, first, OUT/tier), OUT/catalog.tsv,
OUT/prebuild.manifest.txt (the pipelines that use a patched name; build OUT/tier with prepare_shaders, see the
printed command) and OUT/variants.tsv. Names come from the pipelines of the defaults' tiers (or --pipelines / --names).

Debug buffer words (Metal buffer index 30, GpuDebug, 64 KiB; the other writers stop below word 12288), base W = 12288:
  W+0 ring counter (records claimed; the reader resets it), W+1 records dropped (ring full), W+2 0x92 magic
  W+16..31 miss totals per shader id (lane lookups with a non-zero T#), W+32..47 the same for an all-zero T#
  W+64..575 dedupe table (512 words, the hash of the T# words: a record is made once per word set until reset)
  W+576.. 384 records of 9 words: T# words 0-7, then meta = shader id | site << 8 | variant << 16 (written last; 0 =
  not committed). Only the first active lane of a simd group writes, only on the miss path.

PRODUCTION MODE (--prod, GTA6RT_METAL_MISS_FEED=1): every selected pixel shader row (--all-ps: every pixel shader of the
pipelines that has an fmix32 row with 8-word lookups; the rest are skipped) gets main0 an "device atomic_uint* _mring
[[buffer(N)]]" (N = --ring-index, default 30), which the layer's reflection recognises by name and binds to MissRing (a 16 KiB
buffer of its own, independent of GPU_DEBUG; a pipeline with the binding and no ring gets a scratch buffer). The row index
(1-based, in name order, OUT/variants.tsv) replaces shader id and variant: meta = row | site << 16, so up to 65535 rows and
255 sites each. Words of MissRing (W = 0): 0 records claimed, 1 dropped, 2 magic 0x105, 3 sampled lane lookups (x16),
4 the same for an all-zero T#, 16..2063 dedupe table (2048 words, cleared by the reader at most once a second),
2064.. 225 records of 9 words. The per-shader totals are gone. Output is OUT/defaults-r105.txt, token r105_missfeed.
Without --prod the rows are the r92 ones below.

SAFETY: the patched rows write buffer index 30, which the layer binds only with GTA6RT_METAL_GPU_DEBUG=1. Without it
the write goes through a null buffer. They are reachable ONLY through OUT/defaults-r92.txt (GTA6RT_METAL_DEFAULTS=...
together with GTA6RT_METAL_GPU_DEBUG=1); never add them to d3d12_metal/tools/default_overlays.txt. The rows are
rebuilt from the fmix32 rows, so they are listed only in the fmix32 overlay (with the FNV table they would miss
everything).
"""
import argparse
import concurrent.futures as cf
import glob
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(PORT, "d3d12_metal", "tools"))
import rehash_world as RW  # noqa: E402
import shaderc_msl as R  # noqa: E402

VERSION = "missring 1"
TOKEN = "r92_missring"
W = 12288
CAP = 384
REC = 9
OFF_COUNT, OFF_DROP, OFF_MAGIC, OFF_TOTAL, OFF_NULL, OFF_DEDUP, OFF_REC = 0, 1, 2, 16, 32, 64, 576
assert OFF_REC + CAP * REC <= 4096
STORE_ROOT = os.path.join(PORT, "build", "shaderc_msl")

HELPERS = """
static __attribute__((noinline))
void _r92_rec(device atomic_uint* _d, uint _meta, uint _n, uint _a0, uint _a1, uint _a2, uint _a3, uint _a4, uint _a5, uint _a6, uint _a7)
{
    atomic_fetch_add_explicit(&_d[%(tot)du + (_meta & 15u)], _n, memory_order_relaxed);
    uint _h = 2166136261u;
    _h = (_h ^ _a0) * 16777619u; _h = (_h ^ _a1) * 16777619u; _h = (_h ^ _a2) * 16777619u; _h = (_h ^ _a3) * 16777619u;
    _h = (_h ^ _a4) * 16777619u; _h = (_h ^ _a5) * 16777619u; _h = (_h ^ _a6) * 16777619u; _h = (_h ^ _a7) * 16777619u;
    uint _key = (_h ^ (_h >> 15u)) | 1u;
    uint _slot = %(dedup)du + ((_key >> 1u) & 511u);
    if (atomic_load_explicit(&_d[_slot], memory_order_relaxed) == _key) return;
    atomic_store_explicit(&_d[_slot], _key, memory_order_relaxed);
    uint _s = atomic_fetch_add_explicit(&_d[%(count)du], 1u, memory_order_relaxed);
    if (_s >= %(cap)du) { atomic_fetch_add_explicit(&_d[%(drop)du], 1u, memory_order_relaxed); return; }
    device atomic_uint* _o = _d + %(rec)du + _s * %(recw)du;
    atomic_store_explicit(&_o[0], _a0, memory_order_relaxed); atomic_store_explicit(&_o[1], _a1, memory_order_relaxed);
    atomic_store_explicit(&_o[2], _a2, memory_order_relaxed); atomic_store_explicit(&_o[3], _a3, memory_order_relaxed);
    atomic_store_explicit(&_o[4], _a4, memory_order_relaxed); atomic_store_explicit(&_o[5], _a5, memory_order_relaxed);
    atomic_store_explicit(&_o[6], _a6, memory_order_relaxed); atomic_store_explicit(&_o[7], _a7, memory_order_relaxed);
    atomic_store_explicit(&_o[8], _meta, memory_order_relaxed);
}
static inline __attribute__((always_inline))
uint _r92_chk(uint _r, uint _meta, device atomic_uint* _d, uint _a0, uint _a1, uint _a2, uint _a3, uint _a4, uint _a5, uint _a6, uint _a7)
{
    if (_r == 0u)
    {
        uint _n = simd_sum(1u);
        if (simd_is_first())
        {
            if ((_a0 | _a1 | _a2 | _a3 | _a4 | _a5 | _a6 | _a7) == 0u) atomic_fetch_add_explicit(&_d[%(nul)du + (_meta & 15u)], _n, memory_order_relaxed);
            else _r92_rec(_d, _meta, _n, _a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7);
        }
    }
    return _r;
}
""" % {"tot": W + OFF_TOTAL, "nul": W + OFF_NULL, "dedup": W + OFF_DEDUP, "count": W + OFF_COUNT, "drop": W + OFF_DROP,
       "rec": W + OFF_REC, "recw": REC, "cap": CAP}


PROD_OFF_TOTAL, PROD_OFF_NULL, PROD_OFF_DEDUP, PROD_DEDUP_WORDS, PROD_OFF_REC, PROD_CAP = 3, 4, 16, 2048, 2064, 225
assert PROD_OFF_REC + PROD_CAP * REC <= 4096
assert PROD_OFF_DEDUP + PROD_DEDUP_WORDS <= PROD_OFF_REC
PROD_TOKEN = "r105_missfeed"
PROD_VERSION = "missring 2 prod"

HELPERS_PROD = """
static __attribute__((noinline))
void _r105_rec(device atomic_uint* _d, uint _meta, uint _a0, uint _a1, uint _a2, uint _a3, uint _a4, uint _a5, uint _a6, uint _a7)
{
    uint _h = 2166136261u;
    _h = (_h ^ _a0) * 16777619u; _h = (_h ^ _a1) * 16777619u; _h = (_h ^ _a2) * 16777619u; _h = (_h ^ _a3) * 16777619u;
    _h = (_h ^ _a4) * 16777619u; _h = (_h ^ _a5) * 16777619u; _h = (_h ^ _a6) * 16777619u; _h = (_h ^ _a7) * 16777619u;
    uint _key = (_h ^ (_h >> 15u)) | 1u;
    uint _slot = %(dedup)du + ((_key >> 1u) & %(dmask)du);
    if (atomic_load_explicit(&_d[_slot], memory_order_relaxed) == _key) return;
    atomic_store_explicit(&_d[_slot], _key, memory_order_relaxed);
    uint _s = atomic_fetch_add_explicit(&_d[0], 1u, memory_order_relaxed);
    if (_s >= %(cap)du) { atomic_fetch_add_explicit(&_d[1], 1u, memory_order_relaxed); return; }
    device atomic_uint* _o = _d + %(rec)du + _s * %(recw)du;
    atomic_store_explicit(&_o[0], _a0, memory_order_relaxed); atomic_store_explicit(&_o[1], _a1, memory_order_relaxed);
    atomic_store_explicit(&_o[2], _a2, memory_order_relaxed); atomic_store_explicit(&_o[3], _a3, memory_order_relaxed);
    atomic_store_explicit(&_o[4], _a4, memory_order_relaxed); atomic_store_explicit(&_o[5], _a5, memory_order_relaxed);
    atomic_store_explicit(&_o[6], _a6, memory_order_relaxed); atomic_store_explicit(&_o[7], _a7, memory_order_relaxed);
    atomic_store_explicit(&_o[8], _meta, memory_order_relaxed);
}
static inline __attribute__((always_inline))
uint _r105_chk(uint _r, uint _meta, device atomic_uint* _d, uint _a0, uint _a1, uint _a2, uint _a3, uint _a4, uint _a5, uint _a6, uint _a7)
{
    if (_r == 0u)
    {
        uint _n = simd_sum(1u);
        if (simd_is_first())
        {
            uint _z = _a0 | _a1 | _a2 | _a3 | _a4 | _a5 | _a6 | _a7;
            uint _x = (_meta * 2654435761u) ^ (_n * 40503u) ^ _a0 ^ _a1 ^ _a2 ^ _a3 ^ _a4 ^ _a5 ^ _a6 ^ _a7;
            if (((_x >> 11u) & 15u) == 0u) atomic_fetch_add_explicit(&_d[_z == 0u ? %(nul)du : %(tot)du], _n * 16u, memory_order_relaxed);
            if (_z != 0u) _r105_rec(_d, _meta, _a0, _a1, _a2, _a3, _a4, _a5, _a6, _a7);
        }
    }
    return _r;
}
""" % {"tot": PROD_OFF_TOTAL, "nul": PROD_OFF_NULL, "dedup": PROD_OFF_DEDUP, "dmask": PROD_DEDUP_WORDS - 1, "rec": PROD_OFF_REC,
       "recw": REC, "cap": PROD_CAP}


def match_paren(s, i):
    depth = 0
    for k in range(i, len(s)):
        c = s[k]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return k
    raise ValueError("unbalanced parenthesis")


def match_brace(s, i):
    depth = 0
    for k in range(i, len(s)):
        c = s[k]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return k
    raise ValueError("unbalanced brace")


def split_args(s):
    out, depth, cur = [], 0, []
    for c in s:
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if c == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(c)
    out.append("".join(cur).strip())
    return out


LOOKUP_DEF = re.compile(r"^uint (\w+)\(((?:uint \w+, ){8}[^)]*)\)\n\{", re.M)


def lookup_function(msl):
    """(public name, its parameter list): the function the shader calls for a table probe. A hash-memo shader calls a
    wrapper around the noinline probe named <wrapper>_mspeed; the probe is the one that holds the fmix call."""
    names = {m.group(1): m for m in LOOKUP_DEF.finditer(msl)}
    probe = None
    for n, m in names.items():
        end = match_brace(msl, m.end() - 1)
        if "spvDescriptorFmix32(" in msl[m.end():end]:
            probe = n
            break
    if probe is None:
        raise ValueError("no descriptor-table probe (this row's lookups are not fmix32)")
    pub = probe[: -len("_mspeed")] if probe.endswith("_mspeed") and probe[: -len("_mspeed")] in names else probe
    return pub, names[pub]


def instrument(msl, shader_id, variant, prod=None):
    """prod: None for the r92 mode, else the ring's buffer index (the row index is passed as shader_id)."""
    sfx = "_r92" if prod is None else "_r105"
    ring = "_mdbg" if prod is None else "_mring"
    index = 30 if prod is None else prod
    pub, m = lookup_function(msl)
    params = [p.strip() for p in m.group(2).split(",")]
    rest = params[8:]
    rest_names = [re.search(r"(\w+)$", p).group(1) for p in rest]
    mm = re.search(r"^(?:\[\[[^\]]*\]\] )?fragment \w+ main0\(", msl, re.M)
    if not mm:
        raise ValueError("no fragment entry main0")
    body_open = msl.index("\n{\n", mm.end())
    sig_close = match_paren(msl, mm.end() - 1)
    body_end = match_brace(msl, body_open + 1)
    if any(x.start() > mm.start() for x in re.finditer(r"\b" + pub + r"_r(?:92|105)\(", msl)):
        raise ValueError("already instrumented")
    if re.search(r"\[\[buffer\(%d\)\]\]" % index, msl[mm.start():sig_close + 1]):
        raise ValueError("main0 already uses buffer(%d)" % index)
    outside = [x.start() for x in re.finditer(r"\b" + pub + r"\(", msl) if not (mm.start() < x.start() < body_end)]
    if len(outside) != 1:
        raise ValueError("%s is called outside main0 (%d uses beside its definition)" % (pub, len(outside) - 1))

    body = msl[body_open:body_end]
    out, at, sites, skipped = [], 0, 0, 0
    for x in re.finditer(r"\b" + pub + r"\(", body):
        if x.start() < at:
            continue
        close = match_paren(body, x.end() - 1)
        args = split_args(body[x.end():close])
        if len(args) != 8 + len(rest):
            raise ValueError("a call of %s has %d arguments, expected %d" % (pub, len(args), 8 + len(rest)))
        if all(a == "4294967295u" for a in args[4:8]):
            skipped += 1
            continue
        meta = shader_id | (sites << 8) | (variant << 16) if prod is None else shader_id | (sites << 16)
        out.append(body[at:x.start()])
        out.append("%s%s(%s, %s, %du)" % (pub, sfx, ", ".join(args), ring, meta))
        at = close + 1
        sites += 1
    if sites > 255:
        raise ValueError("%d sites do not fit the meta word" % sites)
    if prod is not None and not 1 <= shader_id <= 0xffff:
        raise ValueError("row index %d does not fit 16 bits" % shader_id)
    out.append(body[at:])
    body = "".join(out)
    if not sites:
        raise ValueError("no 8-word lookup call in main0")

    wrapper = ("static inline __attribute__((always_inline))\nuint %s%s(%s, device atomic_uint* %s, uint _mmeta)\n{\n"
               "    return %s_chk(%s(%s), _mmeta, %s, %s);\n}\n") % (
                   pub, sfx, ", ".join(params), ring, sfx, pub, ", ".join([p.split()[-1] for p in params[:8]] + rest_names),
                   ring, ", ".join(p.split()[-1] for p in params[:8]))
    head = msl[:mm.start()]
    sig = msl[mm.start():sig_close] + ", device atomic_uint* %s [[buffer(%d)]]" % (ring, index) + msl[sig_close:body_open]
    new = head + (HELPERS if prod is None else HELPERS_PROD) + wrapper + sig + body + msl[body_end:]
    return new, {"function": pub, "sites": sites, "skipped": skipped}


def defaults_order(defaults):
    d = RW.read_defaults(defaults)
    order = []
    for kind in ("fmix32-overlay", "overlay"):
        for p in d[kind]:
            full = p if os.path.isabs(p) else os.path.join(PORT, p)
            if os.path.exists(full):
                order.append((kind, full))
    order.append(("store", RW.MAIN))
    return d, order


def read_rows(path):
    root = RW.manifest_root(path)
    rows = {}
    for line in open(path):
        if (line.startswith("#") and "\t" not in line) or not line.strip():
            continue
        f = line.rstrip("\n").split("\t")
        rows.setdefault(f[0], f)
    return root, rows


_DONE = {}


def done_index(dirs):
    if not _DONE:
        for d in dirs:
            for f in glob.glob(os.path.join(d, "*.json")):
                try:
                    r = json.load(open(f))
                except ValueError:
                    continue
                if r.get("new_lib"):
                    _DONE.setdefault(os.path.realpath(r["new_lib"]), []).append(r)
        _DONE["_loaded"] = []
    return _DONE


def current_msl(row, root, kind, done_dirs):
    """The MSL the row's library was compiled from (verified by its key where the library has none beside it)."""
    lib = os.path.realpath(os.path.normpath(os.path.join(root, row[4])))
    if not os.path.exists(lib):
        raise ValueError("library missing: " + lib)
    for ext in (".metal.gz", ".msl"):
        sib = RW.sibling(lib, ext)
        if sib:
            return (gzip.open(sib, "rt") if sib.endswith(".gz") else open(sib)).read(), lib
    idx = done_index(done_dirs)
    stem = os.path.basename(lib)[:-9]
    for r in idx.get(lib, []):
        src = r["lib"]
        k = RW.source_kind(src)
        if k not in ("msl", "metal.gz"):
            continue
        if RW.entry_codes(src):
            raise ValueError("the source library has output-type entries (not rebuilt by this tool)")
        text = R.hash_fmix32(RW.read_text(src, k))[0]
        if hashlib.sha256(text.encode()).hexdigest() == stem:
            return text, lib
    raise ValueError("no MSL for %s: no sibling text and no fmix32 build record that reproduces its key" % os.path.relpath(lib, PORT))


def compile_lib(msl, out_dir, tmp, version=VERSION):
    key = hashlib.sha256((version + "\n" + msl).encode()).hexdigest()
    d = os.path.join(out_dir, "cas", key[:2])
    os.makedirs(d, exist_ok=True)
    lib = os.path.join(d, key + ".metallib")
    if os.path.exists(lib):
        return key, lib, 0.0
    os.makedirs(tmp, exist_ok=True)
    b = os.path.join(tmp, key[:16])
    open(b + ".metal", "w").write(msl)
    rc, o, e, dt = R.run([R.tool("metal"), "-std=" + R.RECIPE["std"], *R.RECIPE["metal"], b + ".metal", "-o", b + ".air"],
                         R.RECIPE["metal_timeout"])
    if rc != 0:
        raise ValueError("metal: " + (e or b"").decode("utf-8", "replace")[-700:])
    rc, o, e, dt2 = R.run([R.tool("metallib"), b + ".air", "-o", lib + ".part"], R.RECIPE["metal_timeout"])
    if rc != 0:
        raise ValueError("metallib failed")
    os.replace(lib + ".part", lib)
    with gzip.open(os.path.join(d, key + ".metal.gz"), "wb", compresslevel=1) as g:
        g.write(msl.encode())
    for ext in (".metal", ".air"):
        try:
            os.remove(b + ext)
        except OSError:
            pass
    return key, lib, dt + dt2


def build_one(job):
    name, row, root, kind, sid, variant, out_dir, done_dirs, prod, min_free = job
    r = {"name": name, "id": sid, "variant": variant, "from": kind}
    try:
        msl, lib = current_msl(row, root, kind, done_dirs)
        new, info = instrument(msl, sid, variant, prod)
        free = shutil.disk_usage(out_dir).free
        if free < min_free:
            r.update(status="disk", error="%.2f GiB free, under %.2f GiB" % (free / 2**30, min_free / 2**30))
            return r
        key, newlib, secs = compile_lib(new, out_dir, os.path.join(out_dir, "tmp", str(os.getpid())),
                                        VERSION if prod is None else PROD_VERSION)
        r.update(status="ok", key=key, lib=newlib, compile_s=round(secs, 2), **info)
    except Exception as e:  # reported per shader
        r.update(status="skipped", error=str(e)[:700])
    return r


def names_of_pipelines(manifests):
    out = set()
    for src in manifests:
        for line in open(src):
            if line.startswith("#"):
                continue
            for m in re.finditer(r"\bps=([^ @\t]+)@", line):
                out.add(RW.dec(m.group(1)))
    return out


def fix_catalog_root(path, out_dir):
    """catalog_merge writes the root header from real paths; the rows are relative to the store root, so say that."""
    lines = open(path).read().split("\n")
    lines[0] = "# shaderc_msl manifest v3 root=%s" % os.path.relpath(STORE_ROOT, out_dir)
    open(path, "w").write("\n".join(lines))


def dry_run(jobs, pipelines):
    """Instrument every job's MSL in memory (nothing compiled or written) and count what a build would make."""
    ok, bad, sites, msl_bytes = set(), {}, 0, 0
    for name, row, root, kind, sid, variant, out_dir, done_dirs, prod, min_free in jobs:
        try:
            msl, lib = current_msl(row, root, kind, done_dirs)
            new, info = instrument(msl, sid, variant, prod)
            ok.add(name)
            sites += info["sites"]
            msl_bytes += len(new)
        except Exception as e:
            why = str(e)[:60]
            bad[why] = bad.get(why, 0) + 1
    pipes = set()
    for src in pipelines:
        for line in open(src):
            f = line.rstrip("\n").split("\t")
            if line.startswith("#") or len(f) < 5:
                continue
            if {RW.dec(x.split("=", 1)[1].rsplit("@", 1)[0]) for x in f[4].split() if re.match(r"(ms|ps|vs|cs|os)=", x)} & ok:
                pipes.add(f[0])
    print("dry run: %d rows patchable, %d patchable lookup sites, %d patched MSL bytes, %d pipelines in the prebuild manifest" %
          (len(ok), sites, msl_bytes, len(pipes)))
    for why, n in sorted(bad.items(), key=lambda x: -x[1]):
        print("  skipped %d: %s" % (n, why))
    return 0


def cmd_build(a):
    out_dir = os.path.abspath(a.out)
    if not a.dry_run:
        os.makedirs(out_dir, exist_ok=True)
    defaults = a.defaults or RW.DEFAULTS
    d, order = defaults_order(defaults)
    if not d["fmix32-overlay"]:
        sys.exit("the defaults manifest has no fmix32-overlay line: these rows are rebuilt from fmix32 rows")
    pipelines = a.pipelines or RW.tier_manifests()
    prod = a.ring_index if a.prod else None
    floor = a.min_free_gib if a.min_free_gib is not None else (10.0 if a.prod else 0.0)
    min_free = int(floor * 2**30)
    free = shutil.disk_usage(out_dir if os.path.isdir(out_dir) else os.path.dirname(out_dir)).free
    if free < min_free and not a.dry_run:
        sys.exit("%.2f GiB free under %s, under the %.2f GiB floor: nothing built" % (free / 2**30, out_dir, floor))
    shaders = []
    if prod is not None:
        if not a.all_ps and not a.shader:
            sys.exit("--prod needs --all-ps or --shader REGEX")
        for k, rx in enumerate([""] if a.all_ps else [x.split(":", 1)[-1] for x in a.shader]):
            shaders.append((k + 1, re.compile(rx)))
    else:
        for s in a.shader:
            sid, rx = s.split(":", 1)
            shaders.append((int(sid), re.compile(rx)))
        if len({s[0] for s in shaders}) != len(shaders) or any(not 1 <= s[0] <= 15 for s in shaders):
            sys.exit("shader ids: distinct, 1..15")
    names = {l.strip() for l in open(a.names)} if a.names else names_of_pipelines(pipelines)
    names = sorted(n for n in names if any(rx.search(n) for _, rx in shaders))
    if a.limit:
        names = names[:a.limit]
    tables = [(kind, path) + read_rows(path) for kind, path in order]
    done_dirs = a.rehash_done or sorted(glob.glob(os.path.join(PORT, "build", "*", "fmix32", "done")) +
                                        glob.glob(os.path.join(PORT, "build", "*", "rehash*", "done")))
    jobs, unresolved = [], []
    if prod is not None and len(names) > 0xffff:
        sys.exit("%d names do not fit the 16-bit row index" % len(names))
    for variant, n in enumerate(names, 1):
        sid = variant if prod is not None else next(i for i, rx in shaders if rx.search(n))
        hit = next(((kind, path, root, rows[n]) for kind, path, root, rows in tables if n in rows), None)
        if not hit or hit[0] != "fmix32-overlay":
            unresolved.append((n, hit[1] if hit else "none"))
            continue
        if hit[3][2] != "ps":
            unresolved.append((n, "not a pixel shader"))
            continue
        jobs.append((n, hit[3], hit[2], hit[0], sid, variant, out_dir, done_dirs, prod, min_free))
    if prod is None and len(names) > 255:
        sys.exit("%d names do not fit the variant byte" % len(names))
    if a.dry_run:
        return dry_run(jobs, pipelines)
    results = []
    with cf.ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for r in ex.map(build_one, jobs):
            results.append(r)
            if r["status"] != "ok":
                print("%s %s: %s" % (r["status"], r["name"], r["error"]), flush=True)
    for n, why in unresolved:
        print("not a current fmix32 row, left alone: %s (%s)" % (n, os.path.relpath(why, PORT) if os.path.isabs(why) else why))
    ok = [r for r in results if r["status"] == "ok"]
    stopped = [r for r in results if r["status"] == "disk"]
    if stopped:
        by = {}
        for r in results:
            by[r["status"]] = by.get(r["status"], 0) + 1
        json.dump(results, open(os.path.join(out_dir, "build.json"), "w"), indent=1)
        print("missring: STOPPED, %s (%d rows built, none written to the overlay)" % (stopped[0]["error"], len(ok)))
        return 2
    rows_by_name = {j[0]: j for j in jobs}
    store = STORE_ROOT
    lines = []
    for r in sorted(ok, key=lambda r: r["name"]):
        _, row, root, kind, *_ = rows_by_name[r["name"]]
        f = list(row)
        for c in RW.LIB_COLS:
            if c < len(f) and f[c] not in ("-", "") and c != 4:
                f[c] = os.path.relpath(os.path.normpath(os.path.join(root, f[c])), store)
        f[1] = r["key"]
        f[4] = os.path.relpath(r["lib"], store)
        f[8] = (f[8] + "," if f[8] not in ("", "-") else "") + (TOKEN if prod is None else PROD_TOKEN)
        lines.append("\t".join(f) + "\n")
    with open(RW.MAIN) as fh:
        fh.readline()
        cols = fh.readline()
    ov = os.path.join(out_dir, "overlay.tsv")
    with open(ov + ".part", "w") as fo:
        fo.write("# shaderc_msl manifest v3 root=%s\n" % os.path.relpath(store, out_dir))
        fo.write(cols)
        fo.writelines(lines)
    os.replace(ov + ".part", ov)
    with open(os.path.join(out_dir, "variants.tsv"), "w") as fo:
        fo.write("# name\t%s\tvariant\tlookup function\tsites\tskipped 4-word calls\tkey\n" % ("id" if prod is None else "row"))
        for r in sorted(ok, key=lambda r: (r["id"], r["variant"])):
            fo.write("%s\t%d\t%d\t%s\t%d\t%d\t%s\n" % (r["name"], r["id"], r["variant"], r["function"], r["sites"], r["skipped"], r["key"]))
    default_fmix = [p if os.path.isabs(p) else os.path.join(PORT, p) for p in d["fmix32-overlay"]]
    import overlay_names as ON
    ON.merge(os.path.join(out_dir, "fmix32-overlay.tsv"), [ov] + [p for p in default_fmix if os.path.exists(p)])
    rel = os.path.relpath(out_dir, PORT)
    text = open(defaults).read() if defaults != "off" else ""
    head = ("# r105 miss ring (production): %s. The rows listed in %s/overlay.tsv declare a _mring buffer at Metal fragment buffer\n"
            "# index %d, which the layer binds to its own miss ring only with GTA6RT_METAL_MISS_FEED=1. Use ONLY as\n"
            "# GTA6RT_METAL_DEFAULTS=<this file> with GTA6RT_METAL_MISS_FEED=1. Never merge into d3d12_metal/tools/default_overlays.txt.\n"
            "# The rows are fmix32 rows: they sit in the fmix32-overlay below and the tier holds their pipelines.\n" % (PROD_VERSION, rel, prod)
            if prod is not None else "# r92 miss ring: %s. The rows listed in %s/overlay.tsv write the GPU debug buffer (Metal buffer index 30, bound only\n"
            "# with GTA6RT_METAL_GPU_DEBUG=1). Use ONLY as GTA6RT_METAL_DEFAULTS=<this file> with GTA6RT_METAL_GPU_DEBUG=1\n"
            "# (and GTA6RT_METAL_MISS_RING=1 to read it). Never merge into d3d12_metal/tools/default_overlays.txt.\n"
            "# The rows are fmix32 rows: they sit in the fmix32-overlay below (the layer puts that file ahead of every overlay\n"
            "# line) and the tier holds their pipelines.\n" % (VERSION, rel))
    new_lines, tier_done = [], False
    for line in text.splitlines():
        t = line.split()
        if t and t[0] == "fmix32-overlay":
            line = "fmix32-overlay %s/fmix32-overlay.tsv" % rel
        if t and t[0] == "tier" and not tier_done:
            new_lines.append("tier %s/tier" % rel)
            tier_done = True
        new_lines.append(line)
    with open(os.path.join(out_dir, "defaults-r92.txt" if prod is None else "defaults-r105.txt"), "w") as fo:
        fo.write(head + "\n".join(new_lines) + "\n")
    n, rows = RW.prebuild_manifest(os.path.join(out_dir, "prebuild.manifest.txt"), ov, pipelines)
    cat = [sys.executable, "-I", os.path.join(PORT, "d3d12_metal", "cache", "tools", "catalog_merge.py"), "--base", RW.MAIN]
    for k, p in reversed([(k, p) for k, p in order if k == "overlay"]):
        cat += ["--overlay", p]
    subprocess.run(cat + ["--overlay", os.path.join(out_dir, "fmix32-overlay.tsv"), "--out", os.path.join(out_dir, "catalog.tsv")], check=True)
    fix_catalog_root(os.path.join(out_dir, "catalog.tsv"), out_dir)
    by = {}
    for r in results:
        by[r["status"]] = by.get(r["status"], 0) + 1
    json.dump(results, open(os.path.join(out_dir, "build.json"), "w"), indent=1)
    print("missring: %s; %d overlay rows, %d pipelines in the prebuild manifest" % (json.dumps(by), len(lines), n))
    print("tier: nice -n 15 caffeinate -i %s --manifest %s/prebuild.manifest.txt --catalog %s/catalog.tsv --archive-dir %s/tier --jobs 2 --title-jobs 1"
          % (os.path.join(PORT, "build", "r40-fmix32-x86_64", "cache", "prepare_shaders"), rel, rel, rel))
    return 1 if by.get("skipped") and prod is None else 0


def cmd_verify(a):
    out_dir = os.path.abspath(a.out)
    bad = 0
    files = sorted(glob.glob(os.path.join(out_dir, "cas", "*", "*.metal.gz")))
    for f in files:
        b = os.path.join(out_dir, "tmp", "verify")
        os.makedirs(b, exist_ok=True)
        src = os.path.join(b, "v.metal")
        open(src, "w").write(gzip.open(f, "rt").read())
        rc, o, e, dt = R.run([R.tool("metal"), "-std=" + R.RECIPE["std"], *R.RECIPE["metal"], src, "-o", os.path.join(b, "v.air")],
                             R.RECIPE["metal_timeout"])
        if rc != 0:
            bad += 1
            print("FAIL %s: %s" % (os.path.basename(f), (e or b"").decode("utf-8", "replace")[-300:]))
    print("verify: %d patched libraries recompiled, %d failed" % (len(files), bad))
    return 1 if bad else 0


def cmd_sites(a):
    for line in open(os.path.join(a.out, "variants.tsv")):
        if not line.startswith("#"):
            f = line.rstrip("\n").split("\t")
            print("id %s variant %s %s lookup %s sites %s skipped %s" % (f[1], f[2], f[0], f[3], f[4], f[5]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("out")
    b.add_argument("--shader", action="append", help="ID:REGEX, ID 1..15 (with --prod: REGEX)")
    b.add_argument("--prod", action="store_true", help="production mode: the _mring buffer of GTA6RT_METAL_MISS_FEED=1, row index")
    b.add_argument("--all-ps", action="store_true", help="with --prod: every pixel shader of the pipelines")
    b.add_argument("--ring-index", type=int, default=30, help="with --prod: the fragment buffer index of _mring (default 30)")
    b.add_argument("--min-free-gib", type=float, help="stop under this much free disk (default 10 with --prod, 0 without)")
    b.add_argument("--defaults")
    b.add_argument("--pipelines", nargs="*")
    b.add_argument("--names")
    b.add_argument("--rehash-done", nargs="*")
    b.add_argument("--jobs", type=int, default=2)
    b.add_argument("--limit", type=int)
    b.add_argument("--dry-run", action="store_true", help="instrument in memory and count; compile and write nothing")
    v = sp.add_parser("verify")
    v.add_argument("out")
    s = sp.add_parser("sites")
    s.add_argument("out")
    a = ap.parse_args()
    return {"build": cmd_build, "verify": cmd_verify, "sites": cmd_sites}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main() or 0)
