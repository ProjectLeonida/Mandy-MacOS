#!/usr/bin/env python3
"""Row verification for lanes-in-thread mesh rows (round 17): w64p.py's A/B with two safety rules on top.

  w64v.py ab WORK NAME --var KEY=SPEC [--var ...] [--inputs zero] [--groups G] [--reps R] [--max-ms MS]
         [--owners OWNERS.tsv]

- Every variant, the shipped row included, has the loop cap compiled into each loop (tmem.loop_cap), not only the
  lanes variants: every probed kernel is bounded.
- An input other than `zero` runs only for a shader it was built for: OWNERS.tsv lines `INPUT TAB NAME` (the build
  tree's input_owners.tsv by default); a missing owner line refuses the input. `zero` (all push words 0, empty heap)
  is built for no shader and runs everywhere. never_pairs.tsv still applies.
Results: WORK/ab.jsonl, one line per call, as w64p.py.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import w64p  # noqa: E402
import tmem  # noqa: E402

SS = w64p.SS


def owners(path):
    if not os.path.exists(path):
        return set()
    return {tuple(l.rstrip("\n").split("\t")[:2]) for l in open(path) if l.strip() and not l.startswith("#")}


def capped_variants(orig):
    def variant_msl(work, name, spec):
        msl, info = orig(work, name, spec)
        if info.get("lit"):
            return msl, info
        capped, n = tmem.loop_cap(msl)
        info = dict(info, loop_caps_pre=n)
        return capped, info
    return variant_msl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("work")
    ap.add_argument("name")
    ap.add_argument("--var", action="append", default=[])
    ap.add_argument("--inputs", default="zero")
    ap.add_argument("--groups", type=int, default=2048)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-ms", type=float, default=0)
    ap.add_argument("--owners", default=os.path.join(SS.PORT, "build", "r17-meshrows-x86_64", "input_owners.tsv"))
    a = ap.parse_args()
    if a.cmd != "ab":
        ap.error("unknown command")
    own = owners(a.owners)
    inputs = a.inputs.split(",")
    for inp in inputs:
        if inp != "zero" and (inp, a.name) not in own:
            sys.exit("refused: input %s was not built for %s (%s)" % (inp, a.name, a.owners))
    w64p.variant_msl = capped_variants(w64p.variant_msl)
    variants = [tuple(v.split("=", 1)) for v in a.var]
    res = w64p.ab(a.work, a.name, variants, inputs, a.groups, a.reps, a.max_ms)
    with open(os.path.join(a.work, "ab.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
