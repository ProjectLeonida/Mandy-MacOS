#!/usr/bin/env python3
"""GPU-side miss ring for pixel shaders whose T# words live in GPU-written constant data the CPU cannot read.

Each named pixel shader is rebuilt from the MSL of its CURRENT default row (the first of the defaults manifest's
fmix32-overlay, overlays and the store that names it) with two changes: main0 gets "device atomic_uint* _mdbg
[[buffer(30)]]", and every 8-word bindless image lookup (the descriptor-table hash probe; index 0 is the miss, the
RGBA8_UNORM fallback) is followed by a check that, on a miss, records the 8 T# words. Nothing else changes, so the
row keeps its recipe (passes, draw-index, hash memo) and only gains the token r92_missring in its passes column.

  missring.py build OUT --shader ID:REGEX... [--defaults FILE] [--pipelines PCACHE_MANIFEST...] [--names FILE]
                        [--rehash-done DIR...] [--jobs N] [--limit N]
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


def instrument(msl, shader_id, variant):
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
    if any(x.start() > mm.start() for x in re.finditer(r"\b" + pub + r"_r92\(", msl)):
        raise ValueError("already instrumented")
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
        meta = shader_id | (sites << 8) | (variant << 16)
        out.append(body[at:x.start()])
        out.append("%s_r92(%s, _mdbg, %du)" % (pub, ", ".join(args), meta))
        at = close + 1
        sites += 1
    if sites > 255:
        raise ValueError("%d sites do not fit the meta word" % sites)
    out.append(body[at:])
    body = "".join(out)
    if not sites:
        raise ValueError("no 8-word lookup call in main0")

    wrapper = ("static inline __attribute__((always_inline))\nuint %s_r92(%s, device atomic_uint* _mdbg, uint _mmeta)\n{\n"
               "    return _r92_chk(%s(%s), _mmeta, _mdbg, %s);\n}\n") % (
                   pub, ", ".join(params), pub, ", ".join([p.split()[-1] for p in params[:8]] + rest_names),
                   ", ".join(p.split()[-1] for p in params[:8]))
    head = msl[:mm.start()]
    sig = msl[mm.start():sig_close] + ", device atomic_uint* _mdbg [[buffer(30)]]" + msl[sig_close:body_open]
    new = head + HELPERS + wrapper + sig + body + msl[body_end:]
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


def compile_lib(msl, out_dir, tmp):
    key = hashlib.sha256((VERSION + "\n" + msl).encode()).hexdigest()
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
    name, row, root, kind, sid, variant, out_dir, done_dirs = job
    r = {"name": name, "id": sid, "variant": variant, "from": kind}
    try:
        msl, lib = current_msl(row, root, kind, done_dirs)
        new, info = instrument(msl, sid, variant)
        key, newlib, secs = compile_lib(new, out_dir, os.path.join(out_dir, "tmp", str(os.getpid())))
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


def cmd_build(a):
    out_dir = os.path.abspath(a.out)
    os.makedirs(out_dir, exist_ok=True)
    defaults = a.defaults or RW.DEFAULTS
    d, order = defaults_order(defaults)
    if not d["fmix32-overlay"]:
        sys.exit("the defaults manifest has no fmix32-overlay line: these rows are rebuilt from fmix32 rows")
    pipelines = a.pipelines or RW.tier_manifests()
    shaders = []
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
    for variant, n in enumerate(names, 1):
        sid = next(i for i, rx in shaders if rx.search(n))
        hit = next(((kind, path, root, rows[n]) for kind, path, root, rows in tables if n in rows), None)
        if not hit or hit[0] != "fmix32-overlay":
            unresolved.append((n, hit[1] if hit else "none"))
            continue
        if hit[3][2] != "ps":
            unresolved.append((n, "not a pixel shader"))
            continue
        jobs.append((n, hit[3], hit[2], hit[0], sid, variant, out_dir, done_dirs))
    if len(names) > 255:
        sys.exit("%d names do not fit the variant byte" % len(names))
    results = []
    with cf.ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for r in ex.map(build_one, jobs):
            results.append(r)
            if r["status"] != "ok":
                print("skipped %s: %s" % (r["name"], r["error"]), flush=True)
    for n, why in unresolved:
        print("not a current fmix32 row, left alone: %s (%s)" % (n, os.path.relpath(why, PORT) if os.path.isabs(why) else why))
    ok = [r for r in results if r["status"] == "ok"]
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
        f[8] = (f[8] + "," if f[8] not in ("", "-") else "") + TOKEN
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
        fo.write("# name\tid\tvariant\tlookup function\tsites\tskipped 4-word calls\tkey\n")
        for r in sorted(ok, key=lambda r: (r["id"], r["variant"])):
            fo.write("%s\t%d\t%d\t%s\t%d\t%d\t%s\n" % (r["name"], r["id"], r["variant"], r["function"], r["sites"], r["skipped"], r["key"]))
    default_fmix = [p if os.path.isabs(p) else os.path.join(PORT, p) for p in d["fmix32-overlay"]]
    import overlay_names as ON
    ON.merge(os.path.join(out_dir, "fmix32-overlay.tsv"), [ov] + [p for p in default_fmix if os.path.exists(p)])
    rel = os.path.relpath(out_dir, PORT)
    text = open(defaults).read() if defaults != "off" else ""
    head = ("# r92 miss ring: %s. The rows listed in %s/overlay.tsv write the GPU debug buffer (Metal buffer index 30, bound only\n"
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
    with open(os.path.join(out_dir, "defaults-r92.txt"), "w") as fo:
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
    return 1 if by.get("skipped") else 0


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
    b.add_argument("--shader", action="append", required=True, help="ID:REGEX, ID 1..15")
    b.add_argument("--defaults")
    b.add_argument("--pipelines", nargs="*")
    b.add_argument("--names")
    b.add_argument("--rehash-done", nargs="*")
    b.add_argument("--jobs", type=int, default=2)
    b.add_argument("--limit", type=int)
    v = sp.add_parser("verify")
    v.add_argument("out")
    s = sp.add_parser("sites")
    s.add_argument("out")
    a = ap.parse_args()
    return {"build": cmd_build, "verify": cmd_verify, "sites": cmd_sites}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main() or 0)
