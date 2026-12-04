import os
import struct
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "wave"))

import asm  # noqa: E402
import gen  # noqa: E402

VA0 = 0x40000000
ROW = 64
MISC = 4096
MISC_OK = 3072
USER = 10
FILL = 0xDEADBEEF
M32 = 0xFFFFFFFF
SITE0, SITES = 24, 32
SCRATCH0, SCRATCH = 56, 8
COUNTERS = (12, 13, 14, 14)
SPILL = 15
LDS_SLOTS = 4
DESCS = 4
VCOLS = (3, 1, 15, M32, 255, 7, M32, 3)
SCOLS = (7, 7, 3, 1, 255, 255, M32, M32)


def mix(x):
    x &= M32
    x ^= x >> 16
    x = x * 0x7FEB352D & M32
    x ^= x >> 15
    x = x * 0x846CA68B & M32
    x ^= x >> 16
    return x


class Layout:
    def __init__(self, groups, threads):
        self.groups, self.threads = groups, threads
        self.wpg = -(-threads // 64)
        self.waves = groups * self.wpg
        self.lanes = self.waves * 64
        self.sc = self.lanes * 32
        self.misc = self.sc + self.waves * 32
        self.desc = self.misc + MISC
        self.in_bytes = self.desc + 16 * DESCS
        self.in_ok = self.misc + MISC_OK
        self.out = (self.in_bytes + 4095) & ~4095
        self.out_bytes = self.lanes * ROW * 4
        self.heap = self.out + self.out_bytes

    def key(self):
        return "%dx%d" % (self.groups, self.threads)

    def init(self, seed):
        w = []
        for lane in range(self.lanes):
            wave = lane >> 6
            for k in range(8):
                src = wave * 977 + 5 if k == 7 else lane * 8 + k
                w.append(mix(src ^ seed * 0x9E3779B1) & VCOLS[k])
        for wave in range(self.waves):
            for k in range(8):
                w.append(mix(0x51000000 + wave * 8 + k ^ seed * 0x85EBCA6B) & SCOLS[k])
        for i in range(MISC // 4):
            h = mix(0x77000000 + i ^ seed)
            w.append(h & (255 if i & 1 else M32))
        for k in range(DESCS):
            w += [VA0 + self.misc + 64 * k, 0, MISC_OK - 256 * k, 3 << 28]
        return struct.pack("<%dI" % len(w), *w)

    def push(self, rng):
        p = [0] * 36
        p[0], p[1] = VA0 + self.sc, 0
        for r in range(2, 10):
            p[r] = rng.getrandbits(32) & SCOLS[r - 2]
        p[12:16] = [VA0, 0, self.in_ok, 3 << 28]
        p[16:20] = [VA0 + self.out, 0, self.out_bytes, 3 << 28]
        for r in range(20, 28):
            p[r] = rng.getrandbits(32)
        return p


class Gen(gen.Gen):
    def __init__(self, rng, weights=None, depth=3):
        super().__init__(rng, weights, depth)
        self.w.update(dict(lds=0, dpp=0, bar=0, count=0, water=0, burst=0, brk=0))
        self.w.update(weights or {})
        self.sites = 0
        self.uses_lds = False
        self.threads = 64
        self.desc = 0

    def site(self):
        n = SITE0 + self.sites % SITES
        self.sites += 1
        return n * 4

    def sv(self):
        if self.rng.random() < 0.06:
            return "v17"
        return super().sv()

    def g_valu(self, depth):
        r = self.rng.random()
        if r < 0.3:
            self.emit("v_mov_b32_e32 %s, %s" % (self.v(), self.pick([self.s(), self.v(), "0", "1.0"])))
        elif r < 0.6:
            self.emit("v_add_nc_u32_e32 %s, %s, %s" % (self.v(), self.sv(), self.v()))
        elif r < 0.75:
            self.emit("v_dot4c_i32_i8_e32 %s, %s, %s" % (self.v(), self.sv(), self.v()))
        elif r < 0.9:
            self.emit("v_cndmask_b32_e64 %s, %s, %s, %s" % (self.v(), self.sv(), self.sv(), self.m()))
        else:
            self.emit("v_cndmask_b32_e32 %s, %s, %s, vcc" % (self.v(), self.sv(), self.v()))

    def g_mem(self, depth):
        r = self.rng.random()
        if r < 0.3:
            self.emit("buffer_store_dword %s, v10, s[16:19], 0 offen offset:%d" % (self.v(), self.site()))
        elif r < 0.55:
            self.emit("v_and_b32_e32 v9, 0xffc, %s" % self.v())
            self.emit("buffer_load_dword %s, v9, s[12:15], s29 offen" % self.v())
        elif r < 0.75:
            self.emit("s_and_b32 s43, %s, 0x3fc" % self.s())
            self.emit("s_load_dword %s, s[0:1], s43" % self.s())
        elif r < 0.88:
            k = (SCRATCH0 + self.rng.randrange(SCRATCH)) * 4
            self.emit("buffer_store_dword %s, v10, s[16:19], 0 offen offset:%d" % (self.v(), k))
        else:
            k = (SCRATCH0 + self.rng.randrange(SCRATCH)) * 4
            self.emit("v_and_b32_e32 v9, 63, %s" % self.v())
            self.emit("v_add_nc_u32_e32 v9, s28, v9")
            self.emit("v_lshlrev_b32_e32 v9, 8, v9")
            self.emit("buffer_load_dword %s, v9, s[16:19], 0 offen offset:%d" % (self.v(), k))

    def g_loop(self, depth):
        top, sv, c = self.label(), self.save(depth), "v%d" % COUNTERS[depth]
        self.emit("s_mov_b64 %s, exec" % sv)
        if self.rng.random() < 0.6:
            self.emit("v_and_b32_e32 %s, 3, %s" % (c, self.v()))
        else:
            self.emit("v_mov_b32_e32 %s, %d" % (c, self.rng.randrange(1, 4)))
        self.place(top)
        saved, self.w = self.w, dict(self.w, wide=0, half=0, bar=0)
        self.body(depth + 1)
        self.w = saved
        self.emit("v_add_nc_u32_e32 %s, 1, %s" % (c, c))
        self.emit("v_cmpx_gt_u32_e32 4, %s" % c)
        self.emit("s_cbranch_execnz " + top)
        self.emit("s_mov_b64 exec, " + sv)

    def g_wide(self, depth):
        self.emit("s_mov_b64 exec, %s" % self.pick([self.m(), "s[48:49]"]))

    def g_rlane(self, depth):
        if self.rng.random() < 0.5:
            self.emit("v_writelane_b32 v%d, %s, %d" % (SPILL, self.s(), self.rng.randrange(4)))
        else:
            self.emit("v_readlane_b32 %s, v%d, %d" % (self.s(), SPILL, self.rng.randrange(4)))

    def g_brk(self, depth):
        sv, end = self.save(depth), self.label()
        self.emit("s_and_saveexec_b64 %s, %s" % (sv, self.pick([self.m(), "vcc"])))
        self.emit("s_cbranch_execz " + end)
        for _ in range(self.rng.randint(1, 3)):
            m = self.m()
            self.emit("v_cmp_%s_u32_e64 %s, %s, %s" % (self.pick(gen.CMPS), m, self.sv(), self.v()))
            self.emit("s_andn2_b64 exec, exec, %s" % m)
            self.g_valu(depth)
            self.emit("s_or_b64 exec, exec, %s" % m)
        self.place(end)
        self.emit("s_or_b64 exec, exec, " + sv)

    def g_burst(self, depth):
        r = self.pick(["v%d" % SPILL, self.v(), self.v()])
        for _ in range(self.rng.randint(2, 4)):
            self.emit("v_readlane_b32 %s, %s, %d" % (self.s(), r, self.rng.randrange(64)))

    def g_water(self, depth):
        top, sv = self.label(), self.save(depth)
        self.emit("v_and_b32_e32 v18, 3, %s" % self.v())
        self.emit("s_mov_b64 %s, exec" % sv)
        self.place(top)
        self.emit("v_readfirstlane_b32 s40, v18")
        self.emit("v_cmp_eq_u32_e64 s[38:39], s40, v18")
        self.emit("s_and_saveexec_b64 s[52:53], s[38:39]")
        self.emit("s_lshl_b32 s41, s40, 4")
        self.emit("s_add_u32 s41, s41, %d" % self.desc)
        self.emit("s_load_dwordx4 s[56:59], s[0:1], s41")
        for _ in range(self.rng.randint(1, 4)):
            r = self.rng.random()
            if r < 0.5:
                self.emit("v_and_b32_e32 v9, 0xffc, %s" % self.v())
                self.emit("buffer_load_dword %s, v9, s[56:59], 0 offen" % self.v())
            elif r < 0.75:
                self.emit("v_add_nc_u32_e32 %s, s40, %s" % (self.v(), self.v()))
            else:
                self.emit("s_load_dword s60, s[0:1], s41")
                self.emit("v_add_nc_u32_e32 %s, s60, %s" % (self.v(), self.v()))
        self.emit("s_xor_b64 exec, exec, s[52:53]")
        self.emit("s_cbranch_execnz " + top)
        self.emit("s_mov_b64 exec, " + sv)
        self.emit("s_cmp_gt_u32 %s, %s" % (self.s(), self.s()))

    def g_count(self, depth):
        r = self.rng.random()
        m = self.pick([self.m(), "vcc", "exec"])
        if r < 0.4:
            self.emit("s_bcnt1_i32_b64 %s, %s" % (self.s(), m))
        elif r < 0.6:
            self.emit("s_ff1_i32_b64 %s, %s" % (self.s(), m))
        else:
            d = self.v()
            self.emit("v_mbcnt_lo_u32_b32 %s, exec_lo, 0" % d)
            self.emit("v_mbcnt_hi_u32_b32 %s, exec_hi, %s" % (d, d))

    def g_lds(self, depth):
        self.uses_lds = True
        k = self.rng.randrange(LDS_SLOTS) * self.threads * 4
        r = self.rng.random()
        if r < 0.5:
            self.emit("ds_write_b32 v16, %s offset:%d" % (self.v(), k))
        else:
            self.emit("v_and_b32_e32 v9, 63, %s" % self.v())
            self.emit("v_add_nc_u32_e32 v9, s51, v9")
            self.emit("v_lshlrev_b32_e32 v9, 2, v9")
            self.emit("ds_read_b32 %s, v9 offset:%d" % (self.v(), k))

    def g_bar(self, depth):
        self.emit("s_barrier")

    def g_dpp(self, depth):
        r = self.rng.random()
        d, s = self.v(), self.v()
        tail = "row_mask:0xf bank_mask:0xf" + self.pick(["", " bound_ctrl:1", " bound_ctrl:1"])
        if r < 0.3:
            how = "row_%s:%d" % (self.pick(["shl", "shr", "ror"]), self.rng.randrange(1, 16))
            self.emit("v_mov_b32_dpp %s, %s %s %s" % (d, s, how, tail))
        elif r < 0.5:
            q = [self.rng.randrange(4) for _ in range(4)]
            self.emit("v_mov_b32_dpp %s, %s quad_perm:[%d,%d,%d,%d] %s" % (d, s, q[0], q[1], q[2], q[3], tail))
        elif r < 0.65:
            self.emit("v_mov_b32_dpp %s, %s %s %s" % (d, s, self.pick(["row_mirror", "row_half_mirror"]), tail))
        elif r < 0.8:
            how = "row_%s:%d" % (self.pick(["shl", "shr", "ror"]), self.rng.randrange(1, 16))
            self.emit("v_add_nc_u32_dpp %s, %s, %s %s %s" % (d, s, self.v(), how, tail))
        elif r < 0.9:
            self.emit("ds_swizzle_b32 %s, %s offset:0x%x" % (d, s, 0x8000 | self.rng.randrange(256)))
        else:
            self.emit("v_and_b32_e32 v9, 0xfc, %s" % self.v())
            self.emit("ds_bpermute_b32 %s, v9, %s" % (d, s))


def prologue(g, lay, init, spill):
    g.emit("s_mov_b64 s[48:49], exec")
    g.emit("s_lshr_b32 s28, s11, 6")
    g.emit("s_and_b32 s28, s28, 63")
    g.emit("s_lshl_b32 s51, s28, 6")
    g.emit("s_mul_i32 s29, s10, %d" % lay.wpg)
    g.emit("s_add_u32 s28, s28, s29")
    g.emit("s_lshl_b32 s29, s28, 5")
    g.emit("s_load_dwordx8 s[2:9], s[0:1], s29")
    g.emit("s_lshl_b32 s28, s28, 6")
    g.emit("v_lshlrev_b32_e32 v16, 2, v0")
    g.emit("v_and_b32_e32 v8, 63, v0")
    g.emit("v_add_nc_u32_e32 v8, s28, v8")
    g.emit("v_lshlrev_b32_e32 v9, 5, v8")
    for k, r in enumerate((0, 1, 2, 3, 4, 5, 7, 17)):
        g.emit("buffer_load_dword v%d, v9, s[12:15], 0 offen%s" % (r, " offset:%d" % (4 * k) if k else ""))
    g.emit("v_lshlrev_b32_e32 v10, 8, v8")
    g.emit("s_mov_b32 s29, 0x%x" % lay.misc)
    if init:
        for r in gen.MASKS:
            g.emit("v_cmp_%s_u32_e64 s[%d:%d], %s, %s" % (g.pick(gen.CMPS), r, r + 1, g.sv(), g.v()))
        g.emit("v_cmp_%s_u32_e32 vcc, %s, %s" % (g.pick(gen.CMPS), g.s(), g.v()))
    if spill:
        for lane in range(4):
            g.emit("v_writelane_b32 v%d, %s, %d" % (SPILL, g.s(), lane))
    if g.w["lds"]:
        g.uses_lds = True
        for k in range(LDS_SLOTS):
            g.emit("ds_write_b32 v16, v%d offset:%d" % (g.pick(gen.VREGS), k * lay.threads * 4))


def store(g, src, slot):
    g.emit("buffer_store_dword %s, v10, s[16:19], 0 offen%s" % (src, " offset:%d" % (4 * slot) if slot else ""))


def epilogue(g, dump):
    if dump == "light":
        for r in (0, 1, 2, 3):
            store(g, "v%d" % r, r)
        g.emit("s_endpgm")
        return
    g.emit("s_cselect_b32 s50, 1, 0")
    g.emit("s_mov_b64 s[46:47], exec")
    g.emit("s_mov_b64 exec, s[48:49]")
    if dump == "full":
        g.emit("v_mov_b32_e32 v11, s50")
        store(g, "v11", 22)
        for slot, m in ((8, "s[46:47]"), (9, "vcc"), (10, "s[20:21]"), (11, "s[22:23]"), (12, "s[24:25]"),
                        (13, "s[26:27]")):
            g.emit("v_cndmask_b32_e64 v11, 0, 1, %s" % m)
            store(g, "v11", slot)
    for k, r in enumerate(gen.DATA if dump == "full" else gen.DATA[:3]):
        g.emit("v_mov_b32_e32 v11, s%d" % r)
        store(g, "v11", 14 + k)
    for r in (0, 1, 2, 3, 4, 5, 7) if dump == "full" else (0, 1, 2, 3, 4, 5):
        store(g, "v%d" % r, r)
    g.emit("s_endpgm")


def build(rng, lay, weights=None, n=None, depth=3, init=True, dump="full", spill=False):
    g = Gen(rng, weights, depth)
    g.threads = lay.threads
    g.desc = lay.desc - lay.sc
    prologue(g, lay, init, spill)
    g.body(0, n if n is not None else rng.randint(3, 8))
    epilogue(g, dump)
    return "\n".join(g.lines), g


def wrap(body, lay, rng, dump="full"):
    g = Gen(rng)
    g.threads = lay.threads
    g.desc = lay.desc - lay.sc
    prologue(g, lay, True, False)
    for line in body:
        line = line.strip()
        if line:
            g.lines.append(line if line.endswith(":") else "    " + line)
    epilogue(g, dump)
    return "\n".join(g.lines)


def rsrc2(lds_bytes=0):
    return USER << 1 | 1 << 7 | 1 << 10 | ((lds_bytes + 511) // 512) << 15


def lds_bytes(g, lay):
    return LDS_SLOTS * lay.threads * 4 if g.uses_lds else 0


def words(text):
    code, _ = asm.assemble(text)
    return code
