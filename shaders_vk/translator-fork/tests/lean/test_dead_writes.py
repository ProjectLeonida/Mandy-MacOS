import kit


def prog(g):
    a, b = g.load("%reg_v0"), g.load("%reg_v1")
    g.emit(f"OpStore %scc {g.put('OpIAdd', '%uint', a, b)}")
    g.emit(f"OpStore %scc {g.put('OpISub', '%uint', a, b)}")
    g.emit(f"OpStore %reg_v2 {g.load('%scc')}")
    g.emit(f"OpStore %scc {g.put('OpIMul', '%uint', a, b)}")
    c = g.put("OpINotEqual", "%bool", a, g.cu(0))
    g.emit("OpSelectionMerge %m None")
    g.emit(f"OpBranchConditional {c} %a %m")
    g.emit("%a = OpLabel")
    g.emit(f"OpStore %reg_v3 {b}")
    g.emit("OpBranch %m")
    g.emit("%m = OpLabel")
    g.emit(f"OpStore %scc {g.put('OpBitwiseXor', '%uint', a, b)}")
    g.emit(f"OpStore %vcc {a}")
    g.emit("OpSelectionMerge %n None")
    g.emit(f"OpBranchConditional {c} %n %b")
    g.emit("%b = OpLabel")
    g.emit(f"OpStore %reg_v4 {g.load('%vcc')}")
    g.emit("OpBranch %n")
    g.emit("%n = OpLabel")
    g.emit(f"OpStore %vcc {b}")
    g.emit(f"OpStore %reg_v5 {a}")
    g.emit("OpSelectionMerge %o None")
    g.emit(f"OpBranchConditional {c} %d %o")
    g.emit("%d = OpLabel")
    g.emit(f"OpStore %reg_v5 {b}")
    g.emit("OpBranch %o")
    g.emit("%o = OpLabel")
    g.emit(f"OpStore %reg_v6 {a}")
    g.x_split()
    g.emit(f"OpStore %reg_v6 {b}")


def main():
    plain, lean = kit.same(prog, kit.cases(["%reg_v0", "%reg_v1"]), dead_writes=True)
    assert kit.count(plain, "OpStore %scc") == 4 and kit.count(lean, "OpStore %scc") == 2
    assert kit.count(lean, "OpIAdd") == 0 and kit.count(lean, "OpIMul") == 0 and kit.count(lean, "OpISub") == 1
    assert kit.count(lean, "OpStore %vcc") == 2 and kit.count(lean, "OpStore %reg_v5") == 2
    assert kit.count(lean, "OpStore %reg_v6") == 2
    assert lean.x_marks == [(len(lean.body) - 1, 0)], lean.x_marks
    print("dead-writes ok")


main()
