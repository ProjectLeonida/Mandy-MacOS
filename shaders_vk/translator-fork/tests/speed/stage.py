import argparse
import hashlib
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, HERE)

import digest as DG  # noqa: E402


def capture(a):
    tools = os.path.abspath(a.tools)
    sys.path.insert(0, tools)
    import rdna2spirv as R
    import spirv_asm
    import spirv_opt
    dst = os.path.abspath(a.dir)
    for sub in ("opt", "asm"):
        os.makedirs(os.path.join(dst, sub), exist_ok=True)
    disasm = os.path.join(os.path.abspath(a.set), "disasm")
    work = os.path.join(dst, "work")
    cur = [None]
    real_opt, real_asm = spirv_opt.optimize, spirv_asm.assemble

    def save(sub, text):
        with open(os.path.join(dst, sub, cur[0] + ".spvasm"), "w", encoding="utf-8", newline="") as f:
            f.write(text)

    def opt(text, *args, **kw):
        save("opt", text)
        return real_opt(text, *args, **kw)

    def asm(text, *args, **kw):
        save("asm", text)
        return real_asm(text, *args, **kw)

    spirv_opt.optimize, spirv_asm.assemble = opt, asm
    names = sorted(f[:-2] for f in os.listdir(disasm) if f.endswith(".s"))
    for tag, flags in DG.SETS:
        for n in names:
            cur[0] = "%s-%s" % (tag, n)
            DG.run_each(R, os.path.join(disasm, n + ".s"), os.path.join(work, tag, n), flags + DG.LOCAL)
    shutil.rmtree(work, ignore_errors=True)
    print("captured %d opt inputs, %d asm inputs" % (len(os.listdir(os.path.join(dst, "opt"))),
                                                    len(os.listdir(os.path.join(dst, "asm")))))


def run(a):
    sys.path.insert(0, os.path.abspath(a.tools))
    if a.stage == "opt":
        import spirv_opt
        fn = spirv_opt.optimize
    else:
        import spirv_asm

        def fn(text):
            return spirv_asm.assemble(text, target_env="vulkan1.2")
    src = os.path.join(os.path.abspath(a.dir), a.stage)
    names = sorted(f for f in os.listdir(src) if f.endswith(".spvasm") and a.only in f)
    texts = []
    for n in names:
        with open(os.path.join(src, n), encoding="utf-8", newline="") as f:
            texts.append(f.read())
    prof = None
    if a.profile:
        import cProfile
        prof = cProfile.Profile()
    rows = {}
    best = None
    for rep in range(a.repeat):
        total = 0.0
        for n, text in zip(names, texts):
            if prof:
                prof.enable()
            t0 = time.perf_counter()
            out = fn(text)
            dt = time.perf_counter() - t0
            if prof:
                prof.disable()
            total += dt
            if isinstance(out, str):
                out = out.encode("utf-8")
            rows[(n[:-7], a.stage)] = ("ok", hashlib.sha256(out).hexdigest())
        best = total if best is None else min(best, total)
        print("%s run %d: %.2f s, load %s" % (a.stage, rep + 1, total, " ".join("%.2f" % x for x in os.getloadavg())))
        sys.stdout.flush()
    if prof:
        prof.dump_stats(a.profile)
    print("%s: %d inputs, best of %d %.2f s" % (a.stage, len(names), a.repeat, best))
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            for key in sorted(rows):
                f.write("%s %s %s %s 0\n" % (key[0], key[1], rows[key][0], rows[key][1]))
    if a.check:
        want = dict((k, v) for k, v in DG.load(a.check).items() if k[1] == a.stage and a.only in k[0])
        bad = DG.compare(want, rows)
        for line in bad[:40]:
            print("DIFF " + line)
        print("check %s: %s" % (a.check, "%d differences" % len(bad) if bad else "identical"))
        return 1 if bad else 0
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("set")
    c.add_argument("dir")
    c.add_argument("--tools", default=DG.TOOLS)
    r = sub.add_parser("run")
    r.add_argument("stage", choices=("opt", "asm"))
    r.add_argument("dir")
    r.add_argument("--tools", default=DG.TOOLS)
    r.add_argument("--out")
    r.add_argument("--check")
    r.add_argument("--only", default="")
    r.add_argument("--repeat", type=int, default=1)
    r.add_argument("--profile")
    a = ap.parse_args()
    return capture(a) if a.cmd == "capture" else run(a)


if __name__ == "__main__":
    sys.exit(main())
