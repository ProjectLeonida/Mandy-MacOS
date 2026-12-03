#!/usr/bin/env python3
"""Split64-route mesh shaders (round 17): the program body of a split64 shader, unsplit, on the mesh probe.

A split64 row cannot be probed (the probe has no object stage) and its unsplit library is over Metal's mesh output
size. This tool compares the unsplit program of the shipped recipe (emulated wave64, the mesh-speed passes, private
outputs) with the unsplit lanes-in-thread program (two-slot private outputs), both captured to buffer 30 as w64p does,
with the per-vertex attributes removed from the mesh object only (the capture still records them from the program's
variables), so the pipeline fits. It checks and times the program body; the split epilogue is not involved.

  w64s.py ab WORK NAME [--inputs zero] [--groups G] [--reps R] [--max-ms MS] [--owners OWNERS.tsv]
Results: WORK/ab.jsonl (w64p layout; variants ship = emulated unsplit, lit = lanes unsplit).
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w64p  # noqa: E402
import w64v  # noqa: E402
import w64l  # noqa: E402

SS = w64p.SS
P = SS.P
MO = w64p.MO

_rows = P.manifest_rows


def unsplit_rows():
    head, rows = _rows()
    out = {}
    for n, r in rows.items():
        if len(r) > 10 and r[10] == "split64":
            r = list(r)
            r[10] = "hw"
        out[n] = r
    return head, out


def strip_attributes(msl):
    """Per-vertex user attributes leave the mesh object (struct members and their copies); position, clip distance and
    the primitive outputs stay."""
    st = re.search(r"struct spvPerVertex\n\{\n(.*?)\n\};", msl, re.S)
    if not st:
        return msl
    members = re.findall(r"\w+ (m_\d+) \[\[user\(locn\d+\)\]\];", st.group(1))
    body = re.sub(r"\n\s*\w+ m_\d+ \[\[user\(locn\d+\)\]\];", "", st.group(1))
    msl = msl[:st.start(1)] + body + msl[st.end(1):]
    for m in members:
        msl = re.sub(r"\n\s*spvV\.%s = [^;]+;" % m, "", msl)
    return msl


def variant_msl(work, name, spec):
    if spec == "ship-unsplit":
        head, rows = unsplit_rows()
        P.SPIRV = SS.CORPUS
        r = MO.build(work, name, rows[name], MO.DEFAULT_PASSES)
        if r.get("status") != "ok":
            raise RuntimeError("ship-unsplit build %s: %s" % (r.get("status"), r.get("error", "")))
        return SS.msl_of(r), {"lib": r["metallib"], "passes": r.get("passes")}
    if spec == "lit-unsplit":
        spv = os.path.join(work, "spv-lit")
        meta = w64l.translate(spv, [name], ["--lanes-keep-threads"])[name] or {}
        r = w64l.build(work, spv, name, None, outputs="private")
        if r.get("status") != "ok":
            raise RuntimeError("lit-unsplit build %s: %s" % (r.get("status"), r.get("error", "")))
        return SS.msl_of(r), {"lib": r["metallib"], "passes": r.get("passes"), "lit": True,
                              "threads": (meta.get("local_size") or [64])[0]}
    raise ValueError("unknown variant " + spec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("work")
    ap.add_argument("name")
    ap.add_argument("--inputs", default="zero")
    ap.add_argument("--groups", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-ms", type=float, default=0)
    ap.add_argument("--owners", default=os.path.join(SS.PORT, "build", "r17-meshrows-x86_64", "input_owners.tsv"))
    a = ap.parse_args()
    if a.cmd != "ab":
        ap.error("unknown command")
    own = w64v.owners(a.owners)
    inputs = a.inputs.split(",")
    for inp in inputs:
        if inp != "zero" and (inp, a.name) not in own:
            sys.exit("refused: input %s was not built for %s (%s)" % (inp, a.name, a.owners))
    P.manifest_rows = unsplit_rows
    w64p.variant_msl = w64v.capped_variants(variant_msl)
    compile_msl = SS.compile_msl
    SS.compile_msl = lambda msl, path: compile_msl(strip_attributes(msl), path)
    mesh_job = SS.mesh_job
    SS.mesh_job = lambda msl, *rest: mesh_job(strip_attributes(msl), *rest)
    res = w64p.ab(a.work, a.name, [("ship", "ship-unsplit"), ("lit", "lit-unsplit")], inputs, a.groups, a.reps,
                  a.max_ms)
    with open(os.path.join(a.work, "ab.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
