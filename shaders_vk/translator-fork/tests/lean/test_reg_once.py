import kit

lean_emit = kit.lean_emit


def prog(wild):
    def go(g):
        for n, label in enumerate(("%a", "%b", "%c")):
            stride = g.put("OpBitFieldUExtract", "%uint", g.load("%reg_s5"), g.cu(16), g.cu(14))
            g.emit(f"OpStore %reg_v{n} {g.put('OpIMul', '%uint', stride, g.load('%reg_s6'))}")
            g.emit(f"OpStore %reg_s6 {g.put('OpIAdd', '%uint', g.load('%reg_s6'), g.load('%reg_v9'))}")
            if wild and n == 1:
                p = g.tmp()
                g.emit(f"{p} = OpAccessChain %_ptr_Function_uint %sgpr {g.load('%reg_v9')}")
                g.emit(f"OpStore {p} {stride}")
            g.emit(f"OpBranch {label}")
            g.emit(f"{label} = OpLabel")
    return go


def module(make, made):
    def translate(path):
        g = kit.Stub()
        lean_emit.install(g)
        lean_emit.begin(g)
        make(g)
        lean_emit.finish(g)
        text = "\n".join(["%main = OpFunction %void None %fn", "%entry = OpLabel", f"OpStore %reg_s5 {g.cu(7)}"] +
                         lean_emit.entry(g) + ["OpBranch %go", "%go = OpLabel"] + [l.strip() for l in g.body] +
                         ["OpReturn", "OpFunctionEnd"])
        lean_emit.survey(g, text)
        made.append(g)
        return text
    return translate


def main():
    tests = kit.cases(["%reg_s5", "%reg_s6", "%reg_v9"], small=("%reg_v9",))
    for wild in (False, True):
        plain = kit.build(prog(wild))
        kit.build(prog(wild), reg_once=True)
        made = []
        lean_emit.twice(module(prog(wild), made), "")
        lean = made[-1]
        for mem in tests:
            assert kit.run(plain, mem) == kit.run(lean, mem), (wild, mem)
        assert len(made) == 2
        entry = lean_emit.entry(lean)
        if wild:
            assert kit.count(lean, "OpLoad %uint %reg_s5") == 3 and kit.count(lean, "OpBitFieldUExtract") == 3
            assert len(entry) == 1 and entry[0].endswith("= OpLoad %uint %reg_v9"), entry
        else:
            assert entry == ["%t1 = OpLoad %uint %reg_s5", "%t2 = OpBitFieldUExtract %uint %t1 %c10 %ce",
                             "%t6 = OpLoad %uint %reg_v9"], entry
            assert kit.count(lean, "OpLoad %uint %reg_s5") == 1 and kit.count(lean, "OpBitFieldUExtract") == 1
        assert kit.count(lean, "OpLoad %uint %reg_s6") == 6 and kit.count(lean, "OpLoad %uint %reg_v9") == 1
    print("reg-once ok")


main()
