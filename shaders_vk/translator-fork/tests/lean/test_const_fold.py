import kit


def prog(g):
    a = g.load("%reg_v0")
    off = g.cu(0x1236)
    hi = g.put("OpBitwiseAnd", "%uint", off, g.cu(0xFFFFFFFC))
    lo = g.put("OpBitwiseAnd", "%uint", off, g.cu(3))
    g.emit(f"OpStore %reg_v1 {g.put('OpIAdd', '%uint', g.put('OpIAdd', '%uint', a, hi), lo)}")
    zero = g.put("OpISub", "%uint", g.cu(7), g.cu(7))
    g.emit(f"OpStore %reg_v2 {g.put('OpIAdd', '%uint', a, zero)}")
    g.emit(f"OpStore %reg_v3 {g.put('OpShiftLeftLogical', '%uint', a, zero)}")
    g.emit(f"OpStore %reg_v4 {g.put('OpBitwiseAnd', '%uint', g.cu(0xFFFFFFFF), a)}")
    g.emit(f"OpStore %reg_v5 {g.put('OpIMul', '%uint', a, zero)}")
    yes = g.put("OpULessThan", "%bool", g.cu(3), g.cu(4))
    g.emit(f"OpStore %reg_v6 {g.put('OpSelect', '%uint', yes, a, g.cu(9))}")
    some = g.put("OpINotEqual", "%bool", a, g.cu(0))
    both = g.put("OpLogicalAnd", "%bool", some, yes)
    g.emit(f"OpStore %reg_v7 {g.put('OpSelect', '%uint', both, g.cu(1), g.cu(2))}")
    g.emit(f"OpStore %reg_v8 {g.put('OpBitFieldUExtract', '%uint', g.cu(0xABCD1234), g.cu(12), g.cu(8))}")
    g.emit(f"OpStore %reg_v9 {g.put('OpUMod', '%uint', a, g.cu(3))}")


def main():
    plain, lean = kit.same(prog, kit.cases(["%reg_v0"]), const_fold=True)
    assert kit.count(plain, "= Op") == 17, kit.count(plain, "= Op")
    assert kit.count(lean, "= Op") == 6, kit.text(lean)
    assert kit.count(lean, "OpStore %reg_v5 %c0") == 1 and kit.count(lean, "OpStore %reg_v8 %cd1") == 1
    print("const-fold ok")


main()
