import kit


def prog(g):
    a = g.put("OpIAdd", "%uint", g.load("%reg_v0"), g.load("%reg_v0"))
    g.emit(f"OpStore %reg_v1 {a}")
    g.emit(f"OpStore %reg_v2 {g.put('OpIAdd', '%uint', g.load('%reg_v1'), g.load('%reg_v0'))}")
    c = g.put("OpINotEqual", "%bool", g.load("%reg_v3"), g.cu(0))
    g.emit("OpSelectionMerge %m None")
    g.emit(f"OpBranchConditional {c} %a %b")
    g.emit("%a = OpLabel")
    g.emit(f"OpStore %reg_v1 {g.load('%reg_v2')}")
    g.emit("OpBranch %m")
    g.emit("%b = OpLabel")
    g.emit(f"OpStore %reg_v4 {g.load('%reg_v1')}")
    g.emit("OpBranch %m")
    g.emit("%m = OpLabel")
    g.emit(f"OpStore %reg_v5 {g.put('OpIAdd', '%uint', g.load('%reg_v1'), g.load('%reg_v0'))}")
    g.emit(f"OpStore %reg_v6 {g.cu(0)}")
    g.emit("OpBranch %h")
    g.emit("%h = OpLabel")
    n = g.put("OpIAdd", "%uint", g.load("%reg_v6"), g.cu(1))
    g.emit(f"OpStore %reg_v6 {n}")
    g.emit(f"OpStore %reg_v7 {g.put('OpIAdd', '%uint', g.load('%reg_v7'), g.load('%reg_v6'))}")
    g.emit("OpLoopMerge %x %k None")
    g.emit(f"OpBranchConditional {g.put('OpULessThan', '%bool', g.load('%reg_v6'), g.cu(5))} %k %x")
    g.emit("%k = OpLabel")
    g.emit("OpBranch %h")
    g.emit("%x = OpLabel")
    p = g.tmp()
    g.emit(f"{p} = OpAccessChain %_ptr_Function_uint %vgpr {g.load('%reg_v0')}")
    w = g.load("%reg_v7")
    g.emit(f"OpStore {p} {w}")
    g.emit(f"OpStore %reg_v8 {g.put('OpIAdd', '%uint', g.load('%reg_v7'), g.load('%scc'))}")
    g.emit(f"OpStore %scc {g.load('%scc')}")


def main():
    plain, lean = kit.same(prog, kit.cases(["%reg_v0", "%reg_v3", "%reg_v7", "%scc"]), reg_forward=True)
    assert kit.count(plain, "OpLoad") == 18, kit.count(plain, "OpLoad")
    assert kit.count(lean, "OpLoad") == 9, kit.count(lean, "OpLoad")
    assert kit.count(lean, "OpLoad %uint %reg_v6") == 1 and kit.count(lean, "OpLoad %uint %reg_v7") == 3
    assert kit.count(lean, "OpLoad %uint %reg_v0") == 2 and kit.count(lean, "OpLoad %uint %reg_v1") == 1
    print("reg-forward ok")


main()
