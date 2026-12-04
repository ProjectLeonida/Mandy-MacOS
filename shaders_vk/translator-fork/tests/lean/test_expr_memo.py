import kit


def prog(g):
    a, b = g.load("%reg_v0"), g.load("%reg_v1")

    def work():
        return g.put("OpBitwiseAnd", "%uint", g.put("OpIAdd", "%uint", a, b), g.cu(0xFF))

    g.emit(f"OpStore %reg_v2 {work()}")
    g.emit(f"OpStore %reg_v3 {work()}")
    c = g.put("OpINotEqual", "%bool", a, g.cu(0))
    g.emit("OpSelectionMerge %m None")
    g.emit(f"OpBranchConditional {c} %a %b")
    g.emit("%a = OpLabel")
    g.emit(f"OpStore %reg_v4 {g.put('OpIMul', '%uint', work(), b)}")
    g.emit("OpBranch %m")
    g.emit("%b = OpLabel")
    g.emit(f"OpStore %reg_v5 {g.put('OpIMul', '%uint', work(), b)}")
    g.emit("OpBranch %m")
    g.emit("%m = OpLabel")
    g.emit(f"OpStore %reg_v6 {g.put('OpIMul', '%uint', work(), b)}")
    g.emit(f"OpStore %reg_v7 {g.put('OpUMod', '%uint', a, g.put('OpBitwiseOr', '%uint', b, g.cu(1)))}")
    g.emit(f"OpStore %reg_v8 {g.put('OpUMod', '%uint', a, g.put('OpBitwiseOr', '%uint', b, g.cu(1)))}")


def main():
    plain, lean = kit.same(prog, kit.cases(["%reg_v0", "%reg_v1"]), expr_memo=True)
    assert kit.count(plain, "OpIAdd") == 5 and kit.count(lean, "OpIAdd") == 1
    assert kit.count(plain, "OpIMul") == 3 and kit.count(lean, "OpIMul") == 3
    assert kit.count(lean, "OpUMod") == 1 and kit.count(lean, "OpBitwiseOr") == 1
    print("expr-memo ok")


main()
