import kit


def prog(g):
    for n, label in enumerate(("%a", "%b", "%c")):
        lane = g.wave_lane()
        high = g.put("OpUGreaterThanEqual", "%bool", lane, g.cu(32))
        bit = g.put("OpShiftLeftLogical", "%uint", g.cu(1), g.put("OpBitwiseAnd", "%uint", lane, g.cu(31)))
        word = g.put("OpSelect", "%uint", high, g.load("%vcc_hi"), g.load("%vcc"))
        g.emit(f"OpStore %reg_v{n} {g.put('OpBitwiseAnd', '%uint', word, bit)}")
        g.emit(f"OpStore %reg_v{n + 4} {g.put('OpUMod', '%uint', lane, g.cu(3))}")
        g.emit(f"OpBranch {label}")
        g.emit(f"{label} = OpLabel")


def main():
    lids = [(x, y, 0) for x in (0, 1, 7) for y in (0, 3, 4, 7)]
    plain, lean = kit.same(prog, kit.cases(["%vcc", "%vcc_hi"], 40), lids, lane_once=True)
    assert kit.count(plain, "%local_id") == 3 and kit.count(lean, "%local_id") == 1
    assert kit.count(lean, "OpUGreaterThanEqual") == 1 and kit.count(lean, "OpShiftLeftLogical") == 1
    assert kit.count(lean, "OpUMod") == 3
    body = [l for l in lean.body if "= Op" in l and "OpLabel" not in l]
    assert len(body) == 15, len(body)
    assert len(kit.lean_emit.entry(lean)) == 9
    print("lane-once ok")


main()
