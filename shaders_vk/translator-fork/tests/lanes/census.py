import argparse
import collections
import json
import os
import re
import shutil
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
E2E = os.path.join(os.path.dirname(HERE), "e2e")
sys.path.insert(0, E2E)
sys.path.insert(0, HERE)

import run as R  # noqa: E402
import chain as C  # noqa: E402
import shapes  # noqa: E402

sys.path.insert(0, C.TOOLS)

import lanes_cs  # noqa: E402
import lanes_in_thread  # noqa: E402


def norm(why):
    why = re.sub(r"%[\w.]+", "%", why)
    why = re.sub(r"\[[^\]]*\]", "[]", why)
    why = re.sub(r"\d+", "N", why)
    return why.strip()[:90]


def reason(dump, name, root):
    path = os.path.join(dump, name + ".ssa.spvasm")
    if not os.path.exists(path):
        return "not translated to the native form"
    with open(path) as f:
        text = f.read()
    try:
        out = lanes_cs.transform(text)
    except lanes_in_thread.Refused as e:
        return str(e)
    sa = os.path.join(root, name + ".lit.spvasm")
    with open(sa, "w") as f:
        f.write(out)
    try:
        lanes_in_thread._run(["spirv-as", "--target-env", "vulkan1.2", sa, "-o", sa + ".spv"])
        lanes_in_thread._run(["spirv-val", "--target-env", "vulkan1.2", "--allow-offset-texture-operand", sa + ".spv"])
    except lanes_in_thread.Refused as e:
        return "invalid output: " + str(e)
    return "accepted in process, refused in the translator"


def specs_of(profile, lo, hi):
    if profile in R.PROFILES:
        return [R.spec(profile, seed) for seed in range(lo, hi)]
    return [shapes.spec(profile, seed) for seed in range(lo, hi)]


def census(profiles, lo, hi, root, flags=("--lanes-in-thread-cs",), batch=20, keep=None, dump=None):
    rows = []
    dump = dump or os.path.join(root, "..", "census-ssa")
    os.environ["RDNA_LANES_DUMP"] = dump
    for profile in profiles:
        specs = specs_of(profile, lo, hi)
        for at in range(0, len(specs), batch):
            part = specs[at:at + batch]
            shutil.rmtree(root, ignore_errors=True)
            os.makedirs(root)
            live = []
            for s in part:
                want, why = R.expect(s)
                if why:
                    rows.append(dict(name=s["name"], profile=profile, status="skip", why=why))
                    continue
                C.listing(root, s["name"], s["text"], s["threads"], s["lds"])
                live.append(s)
            if not live:
                continue
            out, index, text = C.translate(root, "lanes", list(flags))
            for s in live:
                spv = os.path.join(out, s["name"] + ".spv")
                if os.path.exists(spv):
                    rows.append(dict(name=s["name"], profile=profile, status="ok", sha=C.digest(spv)))
                    if keep:
                        os.makedirs(keep, exist_ok=True)
                        shutil.copyfile(spv, os.path.join(keep, s["name"] + ".spv"))
                else:
                    why = reason(dump, s["name"], root)
                    rows.append(dict(name=s["name"], profile=profile, status="refused", why=norm(why), full=why[:200]))
    shutil.rmtree(root, ignore_errors=True)
    return rows


def show(rows):
    n = collections.Counter(r["status"] for r in rows)
    print("programs %d: accepted %d, refused %d, skipped %d" % (len(rows), n["ok"], n["refused"], n["skip"]))
    by = collections.Counter(r["why"] for r in rows if r["status"] == "refused")
    for why, k in by.most_common():
        print("  %4d  %s" % (k, why))
    prof = collections.OrderedDict()
    for r in rows:
        prof.setdefault(r["profile"], collections.Counter())[r["status"]] += 1
    for p, c in prof.items():
        print("  %-8s ok=%d refused=%d skip=%d" % (p, c["ok"], c["refused"], c["skip"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="flat,loop,lane,lds,exec,uni,burst,water,brk")
    ap.add_argument("--seeds", default="0:20")
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--keep", default="")
    ap.add_argument("--dump", default="")
    a = ap.parse_args()
    lo, hi = (int(x) for x in a.seeds.split(":"))
    rows = census(a.profile.split(","), lo, hi, a.root, keep=a.keep or None, dump=a.dump or None)
    if a.out:
        with open(a.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    show(rows)


if __name__ == "__main__":
    main()
