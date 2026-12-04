import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["RDNA_OPT_FOLDS"] = "1"
import harness
import spirv_opt
from spv_check import check
from spv_module import run_main

HEAD = """OpCapability Shader
%glsl = OpExtInstImport "GLSL.std.450"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %pcv %outv
OpExecutionMode %main LocalSize 1 1 1
%void = OpTypeVoid
%fn = OpTypeFunction %void
%bool = OpTypeBool
%uint = OpTypeInt 32 0
%umul = OpTypeStruct %uint %uint
%c0 = OpConstant %uint 0
%c1 = OpConstant %uint 1
%c2 = OpConstant %uint 2
%n4 = OpConstant %uint 4
%true = OpConstantTrue %bool
%false = OpConstantFalse %bool
%arr = OpTypeArray %uint %n4
%pc_s = OpTypeStruct %arr
%_ptr_PC = OpTypePointer PushConstant %pc_s
%_ptr_PC_uint = OpTypePointer PushConstant %uint
%_ptr_WG = OpTypePointer Workgroup %arr
%_ptr_WG_uint = OpTypePointer Workgroup %uint
%pcv = OpVariable %_ptr_PC PushConstant
%outv = OpVariable %_ptr_WG Workgroup
%main = OpFunction %void None %fn
%entry = OpLabel
%p0 = OpAccessChain %_ptr_PC_uint %pcv %c0 %c0
%a = OpLoad %uint %p0
%p1 = OpAccessChain %_ptr_PC_uint %pcv %c0 %c1
%b = OpLoad %uint %p1
"""

BODY = """%s1 = OpIAddCarry %umul %a %b
%r1 = OpCompositeExtract %uint %s1 0
%s2 = OpISubBorrow %umul %a %b
%r2 = OpCompositeExtract %uint %s2 0
%s3 = OpIAddCarry %umul %a %b
%r3 = OpCompositeExtract %uint %s3 0
%k3 = OpCompositeExtract %uint %s3 1
%o0 = OpAccessChain %_ptr_WG_uint %outv %c0
%o1 = OpAccessChain %_ptr_WG_uint %outv %c1
%o2 = OpAccessChain %_ptr_WG_uint %outv %c2
OpStore %o0 %r1
OpStore %o1 %r2
OpSelectionMerge %m1 None
OpBranchConditional %true %d1 %m1
%d1 = OpLabel
OpStore %o2 %k3
OpBranch %m1
%m1 = OpLabel
OpSelectionMerge %m2 None
OpBranchConditional %false %m2 %d2
%d2 = OpLabel
OpBranch %m2
%m2 = OpLabel
%ph = OpPhi %uint %r3 %m1 %r2 %d2
OpSelectionMerge %m3 None
OpBranchConditional %true %d3 %m3
%d3 = OpLabel
OpBranch %m3
%m3 = OpLabel
%ph2 = OpPhi %uint %ph %m2 %r1 %d3
%o3 = OpAccessChain %_ptr_WG_uint %outv %n4
OpStore %o0 %ph2
OpReturn
OpFunctionEnd
"""


def run(text, a, b):
    cells = run_main(text, {}, [[a, b, 0, 0]], [0, 0, 0, 0])
    return cells["%outv"][0]


def main():
    text = HEAD + BODY
    opt = spirv_opt.optimize(text)
    fails = []
    if opt.count("OpIAddCarry") != 1 or "OpISubBorrow" in opt:
        fails.append("carry ops: " + str([l for l in opt.splitlines() if "Carry" in l or "Borrow" in l]))
    if opt.count("OpBranchConditional %true") + opt.count("OpBranchConditional %false") != 2:
        fails.append("constant branches left: " + str(opt.count("OpBranchConditional")))
    errs = check(opt)
    if errs:
        fails.append("structure: " + str(errs[:3]))
    for a, b in ((5, 7), (0xFFFFFFFF, 1), (1, 0xFFFFFFFF), (0x80000000, 0x80000000)):
        if run(text, a, b) != run(opt, a, b):
            fails.append(f"value differs for {a:#x}, {b:#x}")
    for f in fails:
        print("FAIL", f)
    print("ok" if not fails else f"{len(fails)} failures")
    return len(fails)


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
