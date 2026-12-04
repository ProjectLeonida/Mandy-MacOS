import kit


def decode(g, reg, vreg):
    def go():
        d1 = g.load(f"%reg_s{reg}")
        stride = g.put("OpBitFieldUExtract", "%uint", d1, g.cu(16), g.cu(14))
        return g.put("OpIMul", "%uint", g.load(f"%reg_v{vreg}"), stride)
    return g.buffer_address(go)


def prog(g):
    g.emit(f"OpStore %reg_v1 {decode(g, 5, 0)}")
    g.emit(f"OpStore %reg_v2 {decode(g, 5, 0)}")
    g.emit(f"OpStore %reg_s5 {g.load('%reg_v9')}")
    g.emit(f"OpStore %reg_v3 {decode(g, 5, 0)}")
    c = g.put("OpINotEqual", "%bool", g.load("%reg_v8"), g.cu(0))
    g.emit("OpSelectionMerge %m None")
    g.emit(f"OpBranchConditional {c} %a %m")
    g.emit("%a = OpLabel")
    g.emit(f"OpStore %reg_v0 {decode(g, 5, 0)}")
    g.emit("OpBranch %m")
    g.emit("%m = OpLabel")
    g.emit(f"OpStore %reg_v4 {decode(g, 5, 0)}")
    g.emit("OpBranch %h")
    g.emit("%h = OpLabel")
    g.emit(f"OpStore %reg_v6 {decode(g, 5, 0)}")


def main():
    names = ["%reg_s5", "%reg_v0", "%reg_v8", "%reg_v9"]
    plain, lean = kit.same(prog, kit.cases(names), desc_memo=True)
    assert kit.count(plain, "OpLoad %uint %reg_s5") == 6 and kit.count(lean, "OpLoad %uint %reg_s5") == 2
    assert kit.count(plain, "OpBitFieldUExtract") == 6 and kit.count(lean, "OpBitFieldUExtract") == 3
    assert kit.count(plain, "OpIMul") == 6 and kit.count(lean, "OpIMul") == 4
    assert kit.count(lean, "OpLoad %uint %reg_v8") == 1 and kit.count(lean, "OpLoad %uint %reg_v9") == 1
    print("desc-memo ok")


main()
