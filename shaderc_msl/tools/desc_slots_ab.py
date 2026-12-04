#!/usr/bin/env python3
"""desc_slots A/B on the offline probes: the same library with its lookups as shipped (FNV-1a), wrapped in fmix32
(shaderc_msl hash_fmix32) and rewritten by desc_slots, each reading a table of its own kind holding the same keys and
indices (desc_slots_tables), in one probe job (desc_slots_probe: one table per library), every output word compared
with the first variant.

  desc_slots_ab.py mesh WORK NAME [--vars lit,litf,lits,...] [--inputs zero,fol_a,fol_a+hit] [--groups G] [--reps R]
  desc_slots_ab.py ps WORK NAME OVERLAY [--vars ...] [--inputs zero,fol_c,fol_c+hit] [--draws D] [--reps R]
Variants: lit (the row as it is), litf (fmix32), lits (desc_slots), lits1 (desc_slots, one-slot window), litsnm
(desc_slots, hash_memo wrapper calls the lookup directly), litsni / litsin (desc_slots with the lookup called /
inlined; lits: the pass's choice, called in mesh libraries). NAME+hit inputs: the table holds the keys the shipped row
looked up on that heap (a trace run) on top of a real world table's keys (build/ten-x86_64/ten-c.keys), indices 1..15.
Results: WORK/ab.jsonl.
"""
import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sstruct as SS  # noqa: E402
import mspeed  # noqa: E402
import mspeed_cmp  # noqa: E402
import mspeed_trace as MT  # noqa: E402
import mspeed_overlay as MO  # noqa: E402
import shaderc_msl as R  # noqa: E402
import desc_slots as D  # noqa: E402

TREE = os.path.join(SS.PORT, "build", "r17-slots-x86_64")
SS.TREE = TREE
SS.PROBE = os.path.join(TREE, "probe", "gta6rt_slots_probe")
SS.MY_INPUTS = os.path.join(TREE, "inputs")
LANES = os.path.join(SS.PORT, "build", "r15-wave64-x86_64", "final", "overlay.tsv")
BACKGROUND = os.path.join(SS.PORT, "build", "ten-x86_64", "ten-c.keys")
TABLES_BIN = os.path.join(TREE, "mt", "slots_tables")
KIND = {"lit": "fnv1a", "litf": "fmix32", "lits": "slots", "lits1": "slots", "litsnm": "slots", "litsni": "slots",
        "litsin": "slots"}


def never_pairs():
    """Shader/input pairs no probe may run: the wave64 tree's list and this tree's. A missing list refuses every job."""
    out = set()
    for path in (os.path.join(SS.PORT, "build", "r15-wave64-x86_64", "never_pairs.tsv"), os.path.join(TREE, "never_pairs.tsv")):
        if not os.path.exists(path):
            raise RuntimeError("no %s: refusing to probe without the lockup list" % path)
        out |= {tuple(l.rstrip("\n").split("\t")[:2]) for l in open(path) if l.strip() and not l.startswith("#")}
    return out


def nomemo(msl):
    """The hash_memo wrapper calls the lookup it wraps and keeps nothing (the _mm array stays, unused)."""
    m = re.search(r"\nuint (\w+)\(((?:uint \w+, ){8})((?:const )?device \w+& (\w+)), thread uint\* _mm\)\n\{\n", msl)
    if not m:
        raise ValueError("no hash_memo wrapper")
    args = re.findall(r"uint (\w+)", m.group(2))
    end = msl.index("\n}\n", m.end())
    body = "    return %s_mspeed(%s, %s);" % (m.group(1), ", ".join(args), m.group(4))
    return msl[:m.end()] + body + msl[end:]


def variant(msl, key):
    if key == "lit":
        return msl
    if key == "litf":
        return R.hash_fmix32(msl)[0]
    if key in ("lits", "litsnm"):
        t = D.rewrite(msl, 2)[0]
        return nomemo(t) if key == "litsnm" else t
    if key == "lits1":
        return D.rewrite(msl, 1)[0]
    if key == "litsni":
        return D.rewrite(msl, 2, noinline=True)[0]
    if key == "litsin":
        return D.rewrite(msl, 2, noinline=False)[0]
    raise ValueError(key)


def overlay_row(overlay, name):
    for line in open(overlay):
        f = line.rstrip("\n").split("\t")
        if f[0] == name:
            root = re.search(r"root=(\S+)", open(overlay).readline())
            base = os.path.join(os.path.dirname(overlay), root.group(1)) if root else SS.P.STORE_ROOT
            lib = os.path.normpath(os.path.join(base, f[4]))
            with gzip.open(lib[: -len(".metallib")] + ".metal.gz", "rt") as g:
                return g.read(), f
    raise KeyError("%s not in %s" % (name, overlay))


def tables(work, tag, keys):
    """Table files of the three kinds for `keys` (list of 8-word tuples): the background keys first, then these."""
    os.makedirs(os.path.join(work, "tbl"), exist_ok=True)
    prefix = os.path.join(work, "tbl", tag)
    if os.path.exists(prefix + ".slots.tbl"):
        return prefix
    kp = prefix + ".keys"
    seen = set()
    with open(kp, "wb") as f:
        if keys is not None:
            raw = open(BACKGROUND, "rb").read()
            for i in range(len(raw) // 36):
                k = struct.unpack_from("<8I", raw, 36 * i)
                if k in seen:
                    continue
                seen.add(k)
                f.write(struct.pack("<9I", *k, 1 + i % 15))
            for n, k in enumerate(keys):
                if k in seen or not any(k):
                    continue
                seen.add(k)
                f.write(struct.pack("<9I", *k, 1 + n % 15))
    r = subprocess.run([TABLES_BIN, kp, prefix, "1024", "4194304" if keys is not None else "1024"],
                       capture_output=True, text=True, check=True)
    open(prefix + ".txt", "w").write(r.stdout)
    os.remove(kp)
    return prefix


KEY_LOG = """
    {
        device atomic_uint* _kl = (device atomic_uint*)_mtr;
        uint _kn = atomic_fetch_add_explicit(&_kl[32], 1u, memory_order_relaxed);
        if (_kn < 4096u)
        {
%s
        }
    }"""


def key_trace(msl):
    """The library with heap loads bounded (mspeed.safe, buffer 29) and every lookup's 8 key words appended to buffer 29
    from word 64 (count at word 32; the probe keeps words 0..2 = the heap range)."""
    safe, _ = mspeed.safe(msl)
    f = mspeed.functions(safe)
    hs = [n for n, (s, lp, rp, bs, be) in f.items() if D.FNV_BASIS in safe[bs:be] and n != "main0"]
    if len(hs) != 1:
        raise ValueError("%d lookup functions" % len(hs))
    h = hs[0]
    need = mspeed.callers_closure(safe, {h})
    lacking = sorted(n for n in need if n != "main0" and "_mtr" not in safe[f[n][1]:f[n][2]])
    safe = mspeed.add_param(safe, lacking, "const device uint* _mtr", "_mtr")
    s, lp, rp, bs, be = mspeed.functions(safe)[h]
    params = re.findall(r"uint (_\d+)", safe[lp:rp])[:8]
    stores = "\n".join("            atomic_store_explicit(&_kl[64u + 8u * _kn + %du], %s, memory_order_relaxed);" % (i, p)
                       for i, p in enumerate(params))
    out = safe[:bs + 1] + KEY_LOG % stores + safe[bs + 1:]
    return out.replace("const device uint* _mtr", "device uint* _mtr")


def trace_keys(work, name, msl, inp, threads, mode="ms", psjob=None):
    """The distinct keys the library looks up on input `inp` (a key-logging run of its own MSL, the table empty)."""
    tag = hashlib.sha256((name + inp + mode).encode()).hexdigest()[:10]
    cache = os.path.join(work, "keys-%s.json" % tag)
    if os.path.exists(cache):
        return [tuple(k) for k in json.load(open(cache))]
    tr = key_trace(msl)
    path = os.path.join(work, "trace-%s.metal" % tag)
    SS.compile_msl(tr, path)
    lib = path[: -len(".metal")] + ".metallib"
    prefix = os.path.join(work, "trace-%s" % tag)
    if mode == "ms":
        job = SS.mesh_job(msl, [lib], inp, 2, 1, prefix, 8)
        job.pop("out_index")
        job["out_bytes"] = 0
        job["mesh_threads"] = [threads]
    else:
        job = dict(psjob)
        job.update({"libs": [lib], "reps": 1, "draws": 1, "out_prefix": prefix, "trace_index": 29})
    job["lib_tables"] = [tables(work, "empty", None) + ".fnv1a.tbl"]
    jp = prefix + ".job.json"
    json.dump(job, open(jp, "w"))
    g0 = gpu_events()
    r = subprocess.run([SS.SLOT, SS.PROBE, jp], capture_output=True, text=True)
    if r.returncode != 0 or "FAIL" in r.stdout or gpu_events() != g0:
        raise RuntimeError("trace probe: " + (r.stdout + r.stderr)[-600:])
    tp = "%s.%s.trace" % (prefix, os.path.basename(lib))
    raw = open(tp, "rb").read()
    n = min(struct.unpack_from("<I", raw, 4 * 32)[0], 4096)
    keys, seen = [], set()
    for i in range(n):
        k = struct.unpack_from("<8I", raw, 4 * (64 + 8 * i))
        if k not in seen:
            seen.add(k)
            keys.append(k)
    for f in os.listdir(work):
        if f.startswith("trace-%s" % tag) and not f.endswith(".job.json"):
            os.remove(os.path.join(work, f))
    json.dump({"calls": n, "keys": [list(k) for k in keys]}, open(cache + ".info", "w"))
    json.dump([list(k) for k in keys], open(cache, "w"))
    return keys


SALTS = (0x5A17C0DE, 0x0B5E55ED, 0x7E57AB1E, 0x1D0C5EED, 0x3C0FFEE5, 0x600DCAFE, 0x2BADF00D, 0x4A11BEEF,
         0x0DDBA115, 0x5EEDF00D, 0x71CEB00C, 0x13371337, 0x6B0B5A1D)


def lookup_entry(msl):
    """The function the program calls for a lookup: the hash_memo wrapper when there is one, else the lookup."""
    f = mspeed.functions(msl)
    hs = [n for n, (s, lp, rp, bs, be) in f.items() if (D.FNV_BASIS in msl[bs:be] or "0x%08Xu" % D.MAGIC in msl[bs:be])
          and n != "main0"]
    if len(hs) != 1:
        raise ValueError("%d lookup functions" % len(hs))
    h = hs[0]
    if h.endswith("_mspeed") and h[: -len("_mspeed")] in f:
        return h[: -len("_mspeed")]
    return h


def salt_calls(msl):
    """Every call of the lookup entry XORs a constant into key word 0 (call site i: SALTS[i % 13]), so a probe heap
    whose descriptor words are all zero still looks up many distinct keys (the same in every variant)."""
    e = lookup_entry(msl)
    f = mspeed.functions(msl)
    own = f[e][1]
    out, i, n = [], 0, 0
    for m in re.finditer(r"(?<![\w.])" + re.escape(e) + r"\(", msl):
        lp = m.end() - 1
        if lp == own or lp < i:
            continue
        rp = mspeed.match_paren(msl, lp)
        args = msl[lp + 1:rp - 1]
        depth, cut = 0, None
        for j, c in enumerate(args):
            if c in "([":
                depth += 1
            elif c in ")]":
                depth -= 1
            elif c == "," and depth == 0:
                cut = j
                break
        out.append(msl[i:lp + 1])
        out.append("(%s ^ 0x%08Xu)" % (args[:cut], SALTS[n % len(SALTS)]))
        i = lp + 1 + cut
        n += 1
    out.append(msl[i:])
    if not n:
        raise ValueError("no lookup call to salt")
    return "".join(out)


def salted(keys):
    out = []
    for k in keys:
        for s in SALTS:
            out.append((k[0] ^ s,) + tuple(k[1:]))
    return out


def build_variants(work, name, msl, keys, capture, tag):
    built = []
    for key in keys:
        v = variant(msl, key)
        safe, _ = mspeed.safe(v)
        import tmem
        safe, _ = tmem.loop_cap(safe)
        cap, cinfo = capture(safe) if capture else (safe, {})
        path = os.path.join(work, "%s.%s.cap.metal" % (tag, key))
        SS.compile_msl(cap, path)
        os.remove(path)
        built.append((key, path[: -len(".metal")] + ".metallib", cinfo))
    return built


def run_job(job, prefix, mode):
    jp = prefix + ".job.json"
    json.dump(job, open(jp, "w"))
    g0 = gpu_events()
    r = subprocess.run([SS.SLOT, SS.PROBE, jp], capture_output=True, text=True)
    g1 = gpu_events()
    times, mem = {}, {}
    for line in r.stdout.splitlines():
        f = line.split("\t")
        if f[0] == "TIME":
            if mode == "ms":
                m = re.search(r"([\d.]+) us a group \(best\)\t([\d.]+) \(median\)", line)
            else:
                m = re.search(r"best ([\d.]+) ms\tmedian ([\d.]+) ms", line)
            times[f[1]] = (float(m.group(1)), float(m.group(2)))
        elif f[0] == "MEM":
            mem[f[1]] = f[2:]
        elif f[0] in ("FAIL", "SLOW"):
            raise RuntimeError("probe: " + line)
    if r.returncode != 0 or g1 != g0:
        raise RuntimeError("probe rc %d, gpuEvent %d -> %d: %s" % (r.returncode, g0, g1, (r.stdout + r.stderr)[-800:]))
    return times, mem


def gpu_events():
    try:
        return sum(1 for f in os.listdir("/Library/Logs/DiagnosticReports") if f.startswith("gpuEvent-gta6rt"))
    except OSError:
        return -1


PS_INPUTS = os.path.join(SS.PORT, "build", "mspeed-x86_64", "inputs")


def ps_job(msl, libs, inp, reps, draws, prefix):
    import mspeed_psjob as PJ
    args, push, ins, outs = PJ.plan(msl)
    vs = prefix + ".vs.metal"
    open(vs, "w").write(PJ.vertex_source(ins))
    j = {"mode": "ps", "libs": libs, "entry": "main0", "push_index": push, "heap_bytes": 67108864, "argbufs": args,
         "textures": 16, "vertex_src": vs, "colors": [PJ.FMT.get(t, 125) for t, i in sorted(outs, key=lambda x: int(x[1]))],
         "width": 256, "height": 256, "reps": reps, "draws": draws, "out_prefix": prefix, "trace_index": 29}
    if inp == "zero":
        j["push"] = [0] * 36
    else:
        pre = os.path.join(PS_INPUTS, inp)
        j["push"] = json.load(open(pre + ".push.json"))
        j["heap_image"] = pre + ".heap"
        if inp == "fol_s":
            j["special_textures"] = True
    return j


def ab(work, mode, name, overlay, keys, inputs, groups, reps, max_ms, draws, twice=False):
    os.makedirs(work, exist_ok=True)
    msl, row = overlay_row(overlay, name)
    tag = hashlib.sha256((name + overlay).encode()).hexdigest()[:10]
    threads = 0
    capture = None
    if mode == "ms":
        m = re.search(r"constant uint3 gl_WorkGroupSize \[\[maybe_unused\]\] = uint3\((\d+)u?, (\d+)u?, (\d+)u?\);", msl)
        threads = int(m.group(1)) * int(m.group(2)) * int(m.group(3))
        import w64p_msl as W
        capture = W.capture_pairs if "private_mesh_outputs_pairs" in row[8] else mspeed.capture
    res = {"name": name, "mode": mode, "overlay": overlay, "vars": keys, "groups": groups, "threads": threads,
           "inputs": {}}
    pairs = never_pairs()
    builds = {}
    for inp in inputs:
        base = inp.split("+")[0]
        if (name, base) in pairs:
            res["inputs"][inp] = {"skipped": "never_pairs"}
            continue
        salt = inp.endswith("+salt")
        if salt not in builds:
            src = salt_calls(msl) if salt else msl
            b = build_variants(work, name, src, keys, capture, tag + (".salt" if salt else ""))
            warm = b[0][1][: -len(".metallib")] + ".warm.metallib"
            late = b[0][1][: -len(".metallib")] + ".late.metallib"
            shutil.copyfile(b[0][1], warm)
            shutil.copyfile(b[0][1], late)
            builds[salt] = (b, warm, late)
        built, warm, late = builds[salt]
        again = []
        if twice:
            for key, lib, cinfo in reversed(built):
                b2 = lib[: -len(".metallib")] + ".again.metallib"
                if not os.path.exists(b2):
                    shutil.copyfile(lib, b2)
                again.append((key, b2, cinfo))
        libs = [warm] + [b[1] for b in built] + [b[1] for b in again] + [late]
        kinds = [KIND[built[0][0]]] + [KIND[b[0]] for b in built] + [KIND[b[0]] for b in again] + [KIND[built[0][0]]]
        prefix = os.path.join(work, "%s.%s" % (tag, inp.replace("+", "_")))
        if mode == "ms":
            rec = built[0][2]["record_words"]
            job = SS.mesh_job(msl, libs, base, groups, reps, prefix, rec)
            job["mesh_threads"] = [threads] * len(libs)
        else:
            job = ps_job(msl, libs, base, reps, draws, prefix)
        if salt:
            ks = trace_keys(work, name, msl, base, threads, mode, None if mode == "ms" else ps_job(msl, [], base, 1, 1, prefix))
            tp = tables(work, "%s.%s" % (tag, base), salted(ks))
            ri = {"base_keys": len(ks), "keys": len(salted(ks)), "tables": open(tp + ".txt").read().strip()}
        else:
            tp = tables(work, "empty", None)
            ri = {}
        job["lib_tables"] = ["%s.%s.tbl" % (tp, k) for k in kinds]
        if max_ms and mode == "ms":
            job["max_ms"] = max_ms
        times, mem = run_job(job, prefix, mode)
        ri["t_warm"] = times[os.path.basename(warm)]
        ri["t_late"] = times[os.path.basename(late)]
        fa = "%s.%s.out" % (prefix, os.path.basename(built[0][1]))
        for key, lib, _ in built:
            b = os.path.basename(lib)
            ri["t_" + key] = times[b]
            ri["mem_" + key] = mem.get(b)
            for k2, lib2, _ in again:
                if k2 == key:
                    t2 = times[os.path.basename(lib2)]
                    ri["t2_" + key] = t2
                    ri["t_" + key] = [min(times[b][0], t2[0]), min(times[b][1], t2[1])]
                    st2, _ = (mspeed_cmp.compare(built[0][2]["record_words"], fa, "%s.%s.out" % (prefix, os.path.basename(lib2)))
                              if mode == "ms" else ({"differ": 0}, None))
                    if st2.get("differ") or st2.get("size_differ"):
                        ri["cmp2_" + key] = st2
            if key != built[0][0]:
                fb = "%s.%s.out" % (prefix, b)
                if mode == "ms":
                    st, first = mspeed_cmp.compare(built[0][2]["record_words"], fa, fb)
                else:
                    da, db = open(fa, "rb").read(), open(fb, "rb").read()
                    wa, wb = struct.unpack("<%dI" % (len(da) // 4), da), struct.unpack("<%dI" % (len(db) // 4), db)
                    st = {"words": len(wa), "differ": sum(1 for x, y in zip(wa, wb) if x != y) + abs(len(wa) - len(wb)),
                          "nonzero": sum(1 for x in wa if x)}
                ri["cmp_" + key] = st
        for f in os.listdir(work):
            if f.startswith(os.path.basename(prefix)) and f.endswith((".out", ".trace")):
                os.remove(os.path.join(work, f))
        res["inputs"][inp] = ri
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["mesh", "ps"])
    ap.add_argument("work")
    ap.add_argument("name")
    ap.add_argument("--overlay", default=None)
    ap.add_argument("--vars", default="lit,litf,lits")
    ap.add_argument("--inputs", default=None)
    ap.add_argument("--groups", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--max-ms", type=float, default=2000)
    ap.add_argument("--twice", action="store_true", help="every variant a second time, in reverse order; best of both")
    a = ap.parse_args()
    mode = "ms" if a.mode == "mesh" else "ps"
    overlay = a.overlay or (LANES if mode == "ms" else os.path.join(SS.PORT, "build", "wired2-x86_64", "psni", "overlay.tsv"))
    inputs = (a.inputs or ("zero,fol_a,fol_a+salt" if mode == "ms" else "zero,fol_c,fol_c+salt")).split(",")
    res = ab(a.work, mode, a.name, overlay, a.vars.split(","), inputs, a.groups, a.reps, a.max_ms, a.draws, a.twice)
    res["twice"] = a.twice
    with open(os.path.join(a.work, "ab.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
