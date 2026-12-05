#!/usr/bin/env python3
"""Rebuild store rows whose metallib is gone from the store's CAS (round 33: build/shaderc_msl/cas was removed while
the store manifest still names it, so the world ran without ~350 shaders). Each named shader whose winning row is the
store's is rebuilt from the corpus with the recipe options that reproduce the row's key (the key hashes the SPIR-V,
the translator and the passes, so an equal key is the same library); rows no option set reproduces are reported and
left out. Writes OUT/cas and OUT/overlay.tsv (the store rows, metallib pointing at OUT/cas).

  store_restore.py --names NAMES.txt --out OUT_DIR [--jobs 4]      (GTA6RT_SOURCE_ROOT: the port tree, else this one)
"""
import argparse
import concurrent.futures as cf
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import shaderc_msl as S  # noqa: E402
import spv  # noqa: E402
import tmem_rank  # noqa: E402

PORT = os.environ.get("GTA6RT_SOURCE_ROOT") or os.path.dirname(os.path.dirname(HERE))
STORE = os.path.join(PORT, "build", "shaderc_msl", "runs", "main", "manifest.tsv")
STORE_ROOT = os.path.join(PORT, "build", "shaderc_msl")


def dec(t):
    return re.sub(r"~([0-9a-f]{2})", lambda m: chr(int(m.group(1), 16)), t)


def candidates(row):
    names = [p for p in row[8].split(",") if p and p != "-"]
    base = {}
    for p in names:
        if p == "x_buf_device":
            base["x_buf_device"] = True
        elif p == "dual_source":
            base["dual_source"] = True
    yield dict(base)
    yield dict(base, declared_output_variants=False)
    yield dict(base, declared_output_variants=False, link_inputs={})
    yield dict(base, link_inputs={})


def key_of(spv_path, stage, tr, opts):
    if stage == "ps" and opts.get("declared_output_variants", True):
        opts = S.declared_output_variants(spv_path, opts)
    if stage == "ps" and "link_inputs" not in opts:
        opts = dict(opts, link_inputs=S.ps_input_links(spv_path))
    raw = open(spv_path, "rb").read()
    words = list(spv.struct.unpack("<%dI" % (len(raw) // 4), raw))
    w, passes, extra = S.prepare(words, stage, opts)
    w, task_w = S.apply_split(w, passes, opts)
    return S.cache_key(raw, tr, passes, extra)


def one(name, row, corpus, tr, cas):
    spv_path = os.path.join(corpus, name + ".spv")
    if not os.path.exists(spv_path):
        return name, None, "no SPIR-V"
    for opts in candidates(row):
        try:
            k = key_of(spv_path, row[2], tr, dict(opts))
        except Exception as e:  # noqa: BLE001
            return name, None, "prepare: %s" % e
        if k == row[1]:
            r = S.compile_one(spv_path, row[2], cas, tr, dict(opts))
            if r.get("key") != row[1] or r.get("status") != "ok":
                return name, None, "compile: %s %s" % (r.get("status"), r.get("error", "")[:120])
            return name, r, "ok"
    return name, None, "no option set reproduces key %s" % row[1][:12]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--corpus", default=tmem_rank.CORPUS)
    a = ap.parse_args()
    want = {n.rstrip("\n") for n in open(a.names) if n.strip()}
    rows = {}
    for l in open(STORE):
        if l.startswith("#"):
            continue
        t = l.rstrip("\n").split("\t")
        n = t[0] if t[0] in want else dec(t[0])
        if n in want and n not in rows:
            rows[n] = t
    out = os.path.abspath(a.out)
    cas = os.path.join(out, "cas")
    os.makedirs(cas, exist_ok=True)
    tr = S.translator_id(a.corpus)
    done, notes = {}, []
    with cf.ProcessPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(one, n, rows[n], a.corpus, tr, cas) for n in sorted(rows)]
        for f in cf.as_completed(futs):
            name, r, why = f.result()
            if r:
                done[name] = r
            notes.append("%s\t%s" % (name, why))
            print("%s\t%s" % (name, why), flush=True)
    with open(os.path.join(out, "overlay.tsv"), "w") as o:
        o.write("# shaderc_msl manifest v3 root=%s\n" % os.path.relpath(STORE_ROOT, out))
        o.write("# rows of %s rebuilt into %s (store_restore.py)\n" % (os.path.relpath(STORE, PORT), os.path.relpath(cas, PORT)))
        for n in sorted(done):
            t = list(rows[n])
            lib = os.path.join(cas, t[1][:2], t[1] + ".metallib")
            t[4] = os.path.relpath(lib, STORE_ROOT)
            o.write("\t".join(t) + "\n")
    print("%d of %d rows rebuilt; %d names without a store row" % (len(done), len(rows), len(want - set(rows))),
          file=sys.stderr)


if __name__ == "__main__":
    main()
