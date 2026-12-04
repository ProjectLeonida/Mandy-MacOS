import kit


def prog(g):
    a, b, d = g.load("%reg_v0"), g.load("%reg_v1"), g.load("%reg_v2")
    c = g.put("OpINotEqual", "%bool", g.load("%reg_v3"), g.cu(0))
    inner = g.put("OpSelect", "%uint", c, b, d)
    g.emit(f"OpStore %reg_v4 {g.put('OpSelect', '%uint', c, a, inner)}")
    g.emit(f"OpStore %reg_v5 {g.put('OpSelect', '%uint', c, inner, a)}")
    g.emit(f"OpStore %reg_v6 {g.put('OpSelect', '%uint', c, a, a)}")
    mask = g.put("OpSelect", "%uint", c, g.cu(0xFFFFFFFF), g.cu(0))
    back = g.put("OpINotEqual", "%bool", mask, g.cu(0))
    g.emit(f"OpStore %reg_v7 {g.put('OpSelect', '%uint', back, a, b)}")
    none = g.put("OpIEqual", "%bool", mask, g.cu(0))
    g.emit(f"OpStore %reg_v8 {g.put('OpSelect', '%uint', none, a, b)}")
    twice = g.put("OpLogicalNot", "%bool", g.put("OpLogicalNot", "%bool", c))
    g.emit(f"OpStore %reg_v9 {g.put('OpSelect', '%uint', twice, d, b)}")


def main():
    names = ["%reg_v0", "%reg_v1", "%reg_v2", "%reg_v3"]
    plain, lean = kit.same(prog, kit.cases(names), select_fold=True)
    assert kit.count(plain, "OpSelect") == 8 and kit.count(lean, "OpSelect") == 5, kit.count(lean, "OpSelect")
    assert kit.count(lean, "OpLogicalNot") == 0 and kit.count(lean, "OpINotEqual") == 1
    assert kit.count(lean, "OpIEqual") == 0
    print("select-fold ok")


main()
