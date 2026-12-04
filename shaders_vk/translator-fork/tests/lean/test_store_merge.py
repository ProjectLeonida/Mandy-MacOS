import kit


def check(g, soff, dwords, swizzle):
    def go():
        d1, d2, d3 = (g.load(f"%reg_s{13 + i}") for i in range(3))
        stride = g.put("OpBitFieldUExtract", "%uint", d1, g.cu(16), g.cu(14))
        idx, off = g.load("%reg_v0"), g.load("%reg_v1")
        p1 = g.put("OpULessThan", "%bool", idx, d2)
        p2 = g.put("OpINotEqual", "%bool", d2, g.cu(0))
        off64, d2_64 = g.put("OpUConvert", "%ulong", off), g.put("OpUConvert", "%ulong", d2)
        p3, offs64 = p1, off64
        if soff:
            soff64 = g.put("OpUConvert", "%ulong", g.load("%reg_s20"))
            total = g.put("OpIAdd", "%ulong", g.put("OpUConvert", "%ulong", idx), soff64)
            p3 = g.put("OpULessThan", "%bool", total, d2_64)
        st64 = g.put("OpUConvert", "%ulong", stride)
        if soff:
            offs64 = g.put("OpIAdd", "%ulong", off64, soff64)
        md = g.put("OpBitFieldUExtract", "%uint", d3, g.cu(28), g.cu(2))
        m1, m2, m3 = (g.put("OpIEqual", "%bool", md, g.cu(n)) for n in (1, 2, 3))
        sw3 = g.put("OpINotEqual", "%bool", stride, g.cu(0))
        out = []
        for k in range(dwords):
            size = g.cl(4 * k + 4)
            end0 = g.put("OpIAdd", "%ulong", off64, size)
            ok0 = g.put("OpULessThanEqual", "%bool", end0, st64)
            e0 = g.put("OpLogicalAnd", "%bool", p1, ok0)
            e3 = e0 if p3 == p1 else g.put("OpLogicalAnd", "%bool", p3, ok0)
            if swizzle != "on":
                end3 = end0 if not soff else g.put("OpIAdd", "%ulong", offs64, size)
                raw = g.put("OpULessThanEqual", "%bool", end3, d2_64)
                e3 = raw if swizzle == "off" else g.put("OpSelect", "%bool", sw3, e3, raw)
            s12 = g.put("OpSelect", "%bool", m1, p1, e0)
            s3 = g.put("OpSelect", "%bool", m2, p2, s12)
            out.append(g.put("OpSelect", "%bool", m3, e3, s3))
        return out
    return g.buffer_address(go)


def address(g, slot):
    def go():
        d1, idx, off = g.load("%reg_s13"), g.load("%reg_v0"), g.load(f"%reg_v{slot}")
        stride = g.put("OpBitFieldUExtract", "%uint", d1, g.cu(16), g.cu(14))
        by = g.put("OpIAdd", "%uint", g.put("OpBitFieldUExtract", "%uint", d1, g.cu(2), g.cu(2)), g.cu(3))
        om4, ol = g.put("OpBitwiseAnd", "%uint", off, g.cu(0xFFFFFFFC)), g.put("OpBitwiseAnd", "%uint", off, g.cu(3))
        msb = g.put("OpShiftRightLogical", "%uint", idx, by)
        inner = g.put("OpIAdd", "%uint", g.put("OpIMul", "%uint", msb, stride), om4)
        sh = g.put("OpShiftLeftLogical", "%uint", inner, by)
        lsb = g.put("OpISub", "%uint", idx, g.put("OpShiftLeftLogical", "%uint", msb, by))
        im = g.put("OpIAdd", "%uint", sh, g.put("OpShiftLeftLogical", "%uint", lsb, g.cu(2)))
        return g.put("OpIAdd", "%uint", im, ol)
    return g.buffer_address(go)


def prog(soff, swizzle):
    def go(g):
        n = 0
        for dwords in (1, 4, 2):
            for ok in check(g, soff, dwords, swizzle):
                g.emit(f"OpStore %reg_v{20 + n} {g.put('OpSelect', '%uint', ok, g.cu(1), g.cu(0))}")
                n += 1
        for slot in (1, 2, 3):
            g.emit(f"OpStore %reg_v{30 + slot} {address(g, slot)}")
    return go


def main():
    names = ["%reg_s13", "%reg_s14", "%reg_s15", "%reg_s20", "%reg_v0", "%reg_v1", "%reg_v2", "%reg_v3"]
    tests = kit.cases(names, 300, 3, small=("%reg_v1",))
    for mem in tests:
        mem["%reg_s15"] = mem["%reg_s15"] & 0xCFFFFFFF | (mem["%reg_v0"] & 3) << 28
        if mem["%reg_v2"] & 1:
            mem["%reg_s13"] = (mem["%reg_s13"] & 0x3F) << 16 | mem["%reg_s13"] & 0xFFFF
            mem["%reg_s14"] &= 0x3F
            mem["%reg_v0"] &= 0x1F
    for soff in (False, True):
        for swizzle in ("on", "off", "mixed"):
            plain, lean = kit.same(prog(soff, swizzle), tests, store_merge=True)
            assert 5 * kit.count(lean) < 3 * kit.count(plain), (soff, swizzle, kit.count(plain), kit.count(lean))
            assert kit.count(plain, "OpULessThanEqual") >= 7 and kit.count(lean, "OpULessThanEqual") <= 6
            assert kit.count(plain, "OpSelect %bool") >= 21 and kit.count(lean, "OpSelect %bool") <= 7
    print("store-merge ok")


main()
