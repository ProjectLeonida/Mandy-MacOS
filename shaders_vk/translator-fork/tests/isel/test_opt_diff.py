import os
import random
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["RDNA_OPT_FOLDS"] = "1"
import synth
import rdna2spirv as R
import spirv_opt
from spv_interp import Undefined
from spv_module import Module, run_main


def translate(words, root, name):
    p = synth.write(name, words, root, threads=(32, 1, 1), wave32=True)
    R._STAGES = None
    return R.translate(p)


def inputs_for(text, lane):
    mod = Module(text)
    out = {}
    for name, (pty, sc) in mod.gvars.items():
        if sc == "Input":
            out[name] = [lane, 0, 0] if "local" in name else [0, 0, 0]
    return out


def push_for(text, rng):
    mod = Module(text)
    for name, (pty, sc) in mod.gvars.items():
        if sc == "PushConstant":
            v = mod.null(mod.pointee(pty))
            v[0] = [rng.getrandbits(32) for _ in v[0]]
            return v
    return None


def lds_init(text, rng):
    mod = Module(text)
    for name, (pty, sc) in mod.gvars.items():
        if sc == "Workgroup":
            v = mod.null(mod.pointee(pty))
            return [rng.getrandbits(32) for _ in v]
    return None


def run(text, lane, push, lds):
    cells = run_main(text, inputs_for(text, lane), push, list(lds))
    return {k: c[0] for k, c in cells.items() if k == "%lds"}


def main(programs, n, seed0=0, perturb=False):
    bad = 0
    stats = [0, 0]
    with tempfile.TemporaryDirectory() as root:
        for s in range(seed0, seed0 + programs):
            words = synth.program(n, seed=s, dump=True)
            text = translate(words, root, f"cs_d{s}")
            opt = spirv_opt.optimize(text)
            if perturb:
                opt = opt.replace("OpIAdd %uint", "OpISub %uint", 1)
            stats[0] += sum(1 for l in text.splitlines() if l.strip())
            stats[1] += sum(1 for l in opt.splitlines() if l.strip())
            rng = random.Random(s)
            push, lds = push_for(text, rng), lds_init(text, rng)
            for lane in (0, 5):
                try:
                    a = run(text, lane, push, lds)
                except Undefined as e:
                    print("seed", s, "undefined in the translation:", e)
                    continue
                try:
                    b = run(opt, lane, push, lds)
                except Undefined as e:
                    print("seed", s, "undefined after --opt:", e)
                    bad += 1
                    continue
                if a != b:
                    diff = [i for i, (x, y) in enumerate(zip(a["%lds"], b["%lds"])) if x != y]
                    print("seed", s, "lane", lane, "LDS differs at dwords", diff[:10])
                    bad += 1
    print(programs, "programs", stats[0], "->", stats[1], "lines", bad, "mismatches")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main(int(sys.argv[1]) if len(sys.argv) > 1 else 8, int(sys.argv[2]) if len(sys.argv) > 2 else 300,
                       perturb="--perturb" in sys.argv)
             else 0)
