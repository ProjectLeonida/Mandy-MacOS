import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["RDNA_OPT_FOLDS"] = "1"
import synth
import rdna2spirv as R
import spirv_asm
import spirv_opt
from spv_check import check


def main(programs, n):
    bad = 0
    with tempfile.TemporaryDirectory() as root:
        for s in range(programs):
            for wave32 in (True, False):
                p = synth.write(f"cs_k{s}{int(wave32)}", synth.program(n, seed=s, wave64=not wave32), root,
                                threads=(64, 1, 1), wave32=wave32)
                R._STAGES = None
                R.WAVE64_EMULATE = True
                text = R.translate(p)
                opt = spirv_opt.optimize(text)
                for kind, t in (("translation", text), ("--opt", opt)):
                    errs = check(t)
                    try:
                        spirv_asm.assemble(t)
                    except Exception as e:
                        errs.append(f"assembler: {e}")
                    if errs:
                        bad += 1
                        print("seed", s, "wave32" if wave32 else "wave64", kind, len(errs), "errors:", errs[:4])
    print(programs * 2, "modules", bad, "with errors")
    return bad


if __name__ == "__main__":
    sys.exit(1 if main(int(sys.argv[1]) if len(sys.argv) > 1 else 6, int(sys.argv[2]) if len(sys.argv) > 2 else 400)
             else 0)
