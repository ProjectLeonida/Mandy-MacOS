DATA = list(range(2, 10))
MASKS = [20, 22, 24, 26]
SAVES = [30, 32, 34, 36, 38, 40]
VREGS = list(range(6))
CMPS = ("eq", "gt", "lt", "ne")


class Gen:
    def __init__(self, rng, weights=None, depth=3):
        self.rng = rng
        self.lines = []
        self.labels = 0
        self.max_depth = depth
        self.w = dict(valu=8, cmp=4, salu=4, maskop=4, rfl=3, mem=2, if_exec=4, if_else=2, if_scc=2, if_vcc=3,
                      short_if=2, cmpx=0, half=0, loop=0, rlane=0, wide=0, gates=0, uni=0, execop=0)
        self.w.update(weights or {})

    def pick(self, xs):
        return xs[self.rng.randrange(len(xs))]

    def s(self):
        return "s%d" % self.pick(DATA)

    def v(self):
        return "v%d" % self.pick(VREGS)

    def m(self):
        r = self.pick(MASKS)
        return "s[%d:%d]" % (r, r + 1)

    def anymask(self):
        return self.pick([self.m(), self.m(), "vcc", "exec"])

    def sv(self):
        return self.s() if self.rng.random() < 0.5 else self.v()

    def emit(self, line):
        self.lines.append("    " + line)

    def label(self):
        self.labels += 1
        return "L%d" % self.labels

    def place(self, name):
        self.lines.append(name + ":")

    def save(self, depth):
        r = SAVES[depth]
        return "s[%d:%d]" % (r, r + 1)

    def body(self, depth, n=None):
        for _ in range(n if n is not None else self.rng.randint(1, 4)):
            self.stmt(depth)

    def stmt(self, depth):
        kinds = [k for k, w in self.w.items() if w and (depth < self.max_depth or not k.startswith(("if_", "loop", "gates")))]
        k = self.rng.choices(kinds, [self.w[x] for x in kinds])[0]
        getattr(self, "g_" + k)(depth)

    def g_valu(self, depth):
        r = self.rng.random()
        if r < 0.3:
            self.emit("v_mov_b32_e32 %s, %s" % (self.v(), self.pick([self.s(), self.v(), "0", "1.0"])))
        elif r < 0.6:
            self.emit("v_add_nc_u32_e32 %s, %s, %s" % (self.v(), self.sv(), self.v()))
        elif r < 0.75:
            self.emit("v_fmac_f32_e32 %s, %s, %s" % (self.v(), self.v(), self.v()))
        elif r < 0.9:
            self.emit("v_cndmask_b32_e64 %s, %s, %s, %s" % (self.v(), self.sv(), self.sv(), self.m()))
        else:
            self.emit("v_cndmask_b32_e32 %s, %s, %s, vcc" % (self.v(), self.sv(), self.v()))

    def g_cmp(self, depth):
        c = self.pick(CMPS)
        if self.rng.random() < 0.6:
            self.emit("v_cmp_%s_u32_e64 %s, %s, %s" % (c, self.m(), self.sv(), self.sv()))
        else:
            self.emit("v_cmp_%s_u32_e32 vcc, %s, %s" % (c, self.sv(), self.v()))

    def g_salu(self, depth):
        r = self.rng.random()
        if r < 0.25:
            self.emit("s_mov_b32 %s, %s" % (self.s(), self.pick([self.s(), "0", "7"])))
        elif r < 0.5:
            self.emit("s_add_u32 %s, %s, %s" % (self.s(), self.s(), self.s()))
        elif r < 0.7:
            self.emit("s_cmp_gt_u32 %s, %s" % (self.s(), self.s()))
            self.emit("s_cselect_b32 %s, %s, %s" % (self.s(), self.s(), self.s()))
        elif r < 0.9:
            self.emit("s_cmp_lt_u32 %s, %s" % (self.s(), self.s()))
            self.emit("s_cselect_b64 %s, %s, %s" % (self.m(), self.pick(["exec", "-1", "0"]), self.pick(["0", "exec", "-1"])))
        else:
            self.emit("s_addk_i32 %s, 3" % self.s())

    def g_maskop(self, depth):
        r = self.rng.random()
        d = self.pick([self.m(), self.m(), "vcc"])
        if r < 0.7:
            op = self.pick(["and", "and", "or", "xor", "andn2", "orn2", "nand", "nor", "xnor"])
            self.emit("s_%s_b64 %s, %s, %s" % (op, d, self.anymask(), self.anymask()))
        elif r < 0.85:
            self.emit("s_not_b64 %s, %s" % (d, self.anymask()))
        else:
            self.emit("s_mov_b64 %s, %s" % (d, self.pick([self.anymask(), "-1", "0"])))

    def g_rfl(self, depth):
        self.emit("v_readfirstlane_b32 %s, %s" % (self.s(), self.v()))

    def g_mem(self, depth):
        r = self.rng.random()
        if r < 0.4:
            self.emit("buffer_store_dword %s, %s, s[12:15], 0 offen" % (self.v(), self.v()))
        elif r < 0.7:
            self.emit("buffer_load_dword %s, %s, s[12:15], 0 offen" % (self.v(), self.v()))
        else:
            self.emit("s_load_dword %s, s[16:17], %s" % (self.s(), self.s()))

    def g_if_exec(self, depth):
        sv, end = self.save(depth), self.label()
        self.emit("s_and_saveexec_b64 %s, %s" % (sv, self.pick([self.m(), "vcc"])))
        self.emit("s_cbranch_execz " + end)
        self.body(depth + 1)
        self.place(end)
        self.emit("s_or_b64 exec, exec, " + sv)

    def g_short_if(self, depth):
        sv = self.save(depth)
        self.emit("s_and_saveexec_b64 %s, %s" % (sv, self.pick([self.m(), "vcc"])))
        saved, self.w = self.w, dict(self.w, if_exec=0, if_else=0, short_if=0, loop=0)
        self.body(depth + 1, self.rng.randint(1, 3))
        self.w = saved
        self.emit("s_or_b64 exec, exec, " + sv)

    def g_if_else(self, depth):
        sv, els, end = self.save(depth), self.label(), self.label()
        self.emit("s_and_saveexec_b64 %s, %s" % (sv, self.pick([self.m(), "vcc"])))
        self.emit("s_xor_b64 %s, exec, %s" % (sv, sv))
        self.emit("s_cbranch_execz " + els)
        self.body(depth + 1)
        self.place(els)
        self.emit("s_andn2_saveexec_b64 %s, %s" % (sv, sv))
        self.emit("s_cbranch_execz " + end)
        self.body(depth + 1)
        self.place(end)
        self.emit("s_or_b64 exec, exec, " + sv)

    def g_if_scc(self, depth):
        end = self.label()
        self.emit("s_cmp_gt_u32 %s, %s" % (self.s(), self.s()))
        self.emit("s_cbranch_scc%d %s" % (self.rng.randrange(2), end))
        self.body(depth + 1)
        self.place(end)

    def g_if_vcc(self, depth):
        end = self.label()
        r = self.rng.random()
        if r < 0.6:
            m = self.m()
            self.emit("s_cmp_gt_u32 %s, %s" % (self.s(), self.s()))
            self.emit("s_cselect_b64 %s, exec, 0" % m)
            if self.rng.random() < 0.3:
                self.stmt(self.max_depth)
            self.emit("s_%s_b64 vcc, exec, %s" % (self.pick(["and", "and", "andn2"]), m))
        elif r < 0.8:
            self.emit("v_cmp_%s_u32_e32 vcc, %s, %s" % (self.pick(CMPS), self.s(), self.v()))
        self.emit("s_cbranch_vcc%s %s" % (self.pick(["z", "nz"]), end))
        self.body(depth + 1)
        self.place(end)

    def g_gates(self, depth):
        end = self.label()
        pool = []
        for _ in range(self.rng.randint(1, 2)):
            m = self.m()
            self.emit("s_cmp_gt_u32 %s, %s" % (self.s(), self.s()))
            self.emit("s_cselect_b64 %s, %s, %s" % (m, self.pick(["exec", "exec", "-1", "0"]), self.pick(["0", "0", "exec", "-1"])))
            pool.append(m)
        for _ in range(self.rng.randint(0, 2)):
            d = self.m()
            if self.rng.random() < 0.3:
                self.emit("s_not_b64 %s, %s" % (d, self.pick(pool)))
            else:
                op = self.pick(["and", "or", "xor", "andn2", "orn2", "nand", "nor", "xnor"])
                self.emit("s_%s_b64 %s, %s, %s" % (op, d, self.pick(pool + ["exec"]), self.pick(pool + ["exec"])))
            pool = [x for x in pool if x != d] + [d]
        if self.rng.random() < 0.5:
            self.emit("s_mov_b64 vcc, %s" % self.pick(pool))
        else:
            self.emit("s_%s_b64 vcc, exec, %s" % (self.pick(["and", "andn2"]), self.pick(pool)))
        self.emit("s_cbranch_vcc%s %s" % (self.pick(["z", "nz"]), end))
        self.body(depth + 1)
        self.place(end)

    def g_uni(self, depth):
        v = self.v()
        r = self.rng.random()
        if r < 0.5:
            self.emit("v_mov_b32_e32 %s, %s" % (v, self.pick([self.s(), "0", "1.0"])))
        else:
            self.emit("v_mov_b32_e32 %s, %s" % (v, self.s()))
            self.emit("v_add_nc_u32_e32 %s, %s, %s" % (v, self.s(), v))
        if self.rng.random() < 0.5:
            self.stmt(self.max_depth)
        self.emit("v_readfirstlane_b32 %s, %s" % (self.s(), v))

    def g_execop(self, depth):
        if self.rng.random() < 0.5:
            m = self.m()
            self.emit("v_cmp_%s_u32_e64 %s, %s, %s" % (self.pick(CMPS), m, self.sv(), self.v()))
            self.emit("s_andn2_b64 exec, exec, %s" % m)
            self.stmt(self.max_depth)
            self.emit("s_or_b64 exec, exec, %s" % m)
        else:
            self.emit("s_%s_b64 exec, exec, %s" % (self.pick(["and", "andn2", "or"]), self.pick([self.m(), "vcc"])))

    def g_cmpx(self, depth):
        self.emit("v_cmpx_%s_u32_e32 %s, %s" % (self.pick(CMPS), self.sv(), self.v()))

    def g_half(self, depth):
        self.emit("s_mov_b32 %s, %s" % (self.pick(["exec_lo", "exec_hi", "vcc_lo", "vcc_hi"]), self.pick(["0", "-1"])))

    def g_wide(self, depth):
        self.emit("s_mov_b64 exec, %s" % self.pick([self.m(), "-1"]))

    def g_rlane(self, depth):
        if self.rng.random() < 0.5:
            self.emit("v_writelane_b32 v7, %s, %d" % (self.s(), self.rng.randrange(4)))
        else:
            self.emit("v_readlane_b32 %s, v7, %d" % (self.s(), self.rng.randrange(4)))

    def g_loop(self, depth):
        top, sv, brk = self.label(), self.save(depth), self.m()
        self.emit("s_mov_b64 %s, exec" % sv)
        self.place(top)
        self.body(depth + 1)
        self.emit("v_add_nc_u32_e32 v5, 1, v5")
        self.emit("v_cmpx_gt_u32_e32 4, v5")
        self.emit("s_cbranch_execnz " + top)
        self.emit("s_mov_b64 exec, " + sv)


def program(rng, weights=None, n=None, depth=3, init=False):
    g = Gen(rng, weights, depth)
    if init:
        for r in MASKS:
            g.emit("v_cmp_%s_u32_e64 s[%d:%d], %s, %s" % (g.pick(CMPS), r, r + 1, g.sv(), g.v()))
        g.emit("v_cmp_%s_u32_e32 vcc, %s, %s" % (g.pick(CMPS), g.s(), g.v()))
    g.body(0, n if n is not None else rng.randint(3, 8))
    g.emit("buffer_store_dword v0, v1, s[12:15], 0 offen")
    g.emit("buffer_store_dword v2, v3, s[12:15], 0 offen")
    g.emit("s_endpgm")
    return "\n".join(g.lines)


def waterfall(rng):
    g = Gen(rng, dict(if_exec=1, if_else=0, if_scc=1, if_vcc=1, short_if=1, rfl=1), depth=2)
    g.emit("v_and_b32_e32 v1, 3, v1")
    g.emit("v_and_b32_e32 v2, 1, v2")
    g.body(0, rng.randint(0, 3))
    for _ in range(rng.randint(1, 2)):
        top = g.label()
        two = rng.random() < 0.4
        cmpx = rng.random() < 0.35
        g.emit("s_mov_b64 s[30:31], exec")
        if cmpx:
            g.emit("s_mov_b64 s[24:25], exec")
        g.place(top)
        g.emit("v_readfirstlane_b32 s40, v1")
        if two:
            g.emit("v_readfirstlane_b32 s41, v2")
        if cmpx:
            g.emit("v_cmpx_eq_u32_e32 s40, v1")
            if two:
                g.emit("v_cmpx_eq_u32_e32 s41, v2")
        else:
            g.emit("v_cmp_eq_u32_e64 s[20:21], s40, v1")
            if two:
                g.emit("v_cmp_eq_u32_e64 s[22:23], s41, %s" % g.pick(["v2", "v2", "v3"]))
                g.emit("s_and_b64 s[20:21], s[20:21], s[22:23]")
            g.emit("s_and_saveexec_b64 s[24:25], s[20:21]")
        for _ in range(rng.randint(1, 5)):
            r = rng.random()
            if r < 0.2:
                g.emit("s_load_dword s42, s[16:17], s40")
            elif r < 0.35:
                g.emit("s_load_dwordx4 s[44:47], s[16:17], %s" % g.pick(["s40", "s42", "s3"]))
            elif r < 0.5:
                g.emit("buffer_load_dword %s, %s, s[44:47], 0 offen" % (g.pick(["v3", "v4", "v5"]), g.v()))
            elif r < 0.7:
                g.emit("v_add_nc_u32_e32 %s, %s, %s" % (g.pick(["v3", "v4", "v5"]), g.pick(["s40", "s42", "s43", "s3"]), g.v()))
            elif r < 0.8:
                g.emit("s_add_u32 s43, %s, %s" % (g.pick(["s40", "s42", "s3"]), g.s()))
            elif r < 0.86:
                g.emit("s_mov_b32 %s, %s" % (g.s(), g.pick(["s3", "7", "s40"])))
            elif r < 0.9:
                g.emit("s_add_u32 s5, s5, %s" % g.pick(["1", "s40"]))
            elif r < 0.93:
                g.emit("buffer_store_dword v3, v4, s[12:15], 0 offen")
            elif r < 0.96:
                g.emit("v_mov_b32_e32 %s, s40" % g.pick(["v1", "v2"]))
            else:
                g.emit("v_cmp_gt_u32_e32 vcc, s40, v3")
        if cmpx:
            g.emit("s_andn2_wrexec_b64 s[24:25], s[24:25]")
        else:
            g.emit("s_xor_b64 exec, exec, s[24:25]")
        g.emit("s_cbranch_execnz " + top)
        g.emit("s_mov_b64 exec, %s" % g.pick(["s[30:31]", "s[30:31]", "s[30:31]", "s[24:25]"]))
        if rng.random() < 0.3:
            g.emit("v_add_nc_u32_e32 v0, %s, v0" % g.pick(["s40", "s42", "s43", "s5", "s3"]))
        g.body(0, rng.randint(0, 2))
    for r in (0, 3, 4, 5):
        g.emit("buffer_store_dword v%d, v1, s[12:15], 0 offen" % r)
    g.emit("s_endpgm")
    return "\n".join(g.lines)
