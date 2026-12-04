import struct

import asm

M32 = 0xFFFFFFFF
FULL = (1 << 64) - 1
WO = asm.WO
MASK_PAIRS = range(20, 42, 2)


def f32(u):
    return struct.unpack("<f", struct.pack("<I", u & M32))[0]


def u32f(f):
    try:
        return struct.unpack("<I", struct.pack("<f", f))[0]
    except OverflowError:
        return 0x7F800000 if f > 0 else 0xFF800000


def s32(u):
    u &= M32
    return u - (1 << 32) if u >> 31 else u


def mix(*v):
    h = 0x9E3779B9
    for x in v:
        h = ((h ^ (x & M32)) * 0x85EBCA6B + 0xC2B2AE35) & M32
        h ^= h >> 13
    return h


SOP2_32 = {
    "s_add_u32": lambda a, b: (a + b, (a + b) >> 32),
    "s_sub_u32": lambda a, b: (a - b, int(b > a)),
    "s_add_i32": lambda a, b: (a + b, int(not -2 ** 31 <= s32(a) + s32(b) < 2 ** 31)),
    "s_sub_i32": lambda a, b: (a - b, int(not -2 ** 31 <= s32(a) - s32(b) < 2 ** 31)),
    "s_and_b32": lambda a, b: (a & b, None),
    "s_or_b32": lambda a, b: (a | b, None),
    "s_xor_b32": lambda a, b: (a ^ b, None),
    "s_andn2_b32": lambda a, b: (a & ~b, None),
    "s_orn2_b32": lambda a, b: (a | ~b, None),
    "s_lshl_b32": lambda a, b: (a << (b & 31), None),
    "s_lshr_b32": lambda a, b: (a >> (b & 31), None),
    "s_min_u32": lambda a, b: (min(a, b), int(a <= b)),
    "s_max_u32": lambda a, b: (max(a, b), int(a >= b)),
    "s_mul_i32": lambda a, b: (a * b, -1),
}
SOP2_64 = {
    "and": lambda a, b: a & b, "or": lambda a, b: a | b, "xor": lambda a, b: a ^ b,
    "andn2": lambda a, b: a & ~b, "orn2": lambda a, b: a | ~b, "nand": lambda a, b: ~(a & b),
    "nor": lambda a, b: ~(a | b), "xnor": lambda a, b: ~(a ^ b), "andn1": lambda a, b: ~a & b,
    "orn1": lambda a, b: ~a | b,
}
CMP = {"eq": lambda a, b: a == b, "lg": lambda a, b: a != b, "ne": lambda a, b: a != b, "gt": lambda a, b: a > b,
       "ge": lambda a, b: a >= b, "lt": lambda a, b: a < b, "le": lambda a, b: a <= b}
VOP = {
    "v_add_nc_u32": lambda a, b: a + b, "v_sub_nc_u32": lambda a, b: a - b, "v_subrev_nc_u32": lambda a, b: b - a,
    "v_mul_lo_u32": lambda a, b: a * b, "v_and_b32": lambda a, b: a & b, "v_or_b32": lambda a, b: a | b,
    "v_xor_b32": lambda a, b: a ^ b, "v_lshlrev_b32": lambda a, b: b << (a & 31),
    "v_lshrrev_b32": lambda a, b: b >> (a & 31), "v_min_u32": min, "v_max_u32": max,
    "v_add_f32": lambda a, b: u32f(f32(a) + f32(b)), "v_mul_f32": lambda a, b: u32f(f32(a) * f32(b)),
}


class Stop(Exception):
    pass


class Wave:
    def __init__(self, unit, rng, exec0=FULL, mask=FULL, vbase=0):
        self.u = unit
        self.mask = mask
        self.vbase = vbase
        self.s = [rng.getrandbits(32) for _ in range(128)]
        self.v = {}
        self.rng_seed = rng.getrandbits(32)
        self.vcc = rng.getrandbits(64) >> vbase & mask
        for r in MASK_PAIRS if vbase else ():
            v = (self.s[r] | self.s[r + 1] << 32) >> vbase & mask
            self.s[r], self.s[r + 1] = v & M32, v >> 32
        self.exec = exec0 & mask
        self.scc = rng.getrandbits(1)
        self.m0 = rng.getrandbits(32)
        self.out = []
        self.hook = None
        self.steps = 0
        self.lane = None
        self.own = None

    def clone(self):
        w = Wave.__new__(Wave)
        w.__dict__.update(self.__dict__)
        w.s = list(self.s)
        w.v = {r: list(x) for r, x in self.v.items()}
        w.out = list(self.out)
        w.hook = None
        w.steps = 0
        return w

    def vreg(self, r):
        if r not in self.v:
            self.v[r] = [mix(self.rng_seed, r, (lane + self.vbase) & 63) for lane in range(64)]
        return self.v[r]

    def r32(self, x):
        k = x["k"]
        if k == "sgpr":
            return self.s[x["r"]]
        if k == "imm":
            return x["v"] & M32
        if k == "fimm":
            return u32f(x["v"])
        t = x["t"]
        if t in ("vcc_lo", "vcc"):
            return self.vcc & M32
        if t == "vcc_hi":
            return self.vcc >> 32
        if t in ("exec_lo", "exec"):
            return self.exec & M32
        if t == "exec_hi":
            return self.exec >> 32
        if t == "m0":
            return self.m0
        if t in ("scc", "src_scc"):
            return self.scc
        if t == "null":
            return 0
        raise Stop("read " + t)

    def r64(self, x):
        k = x["k"]
        if k == "sgpr":
            return self.s[x["r"]] | self.s[x["r"] + 1] << 32
        if k == "imm":
            v = x["v"]
            return v & self.mask if v < 0 else v & M32
        t = x["t"]
        if t == "vcc":
            return self.vcc
        if t == "exec":
            return self.exec
        if t == "null":
            return 0
        raise Stop("read64 " + t)

    def w32(self, x, v):
        v &= M32
        k = x["k"]
        if k == "sgpr":
            self.s[x["r"]] = v
            return
        t = x["t"]
        if t == "vcc_lo":
            self.vcc = self.vcc & ~M32 | v
        elif t == "vcc_hi":
            self.vcc = self.vcc & M32 | v << 32
        elif t == "exec_lo":
            self.exec = self.exec & ~M32 & FULL | v
        elif t == "exec_hi":
            self.exec = self.exec & M32 | v << 32
        elif t == "m0":
            self.m0 = v
        elif t != "null":
            raise Stop("write " + t)

    def w64(self, x, v):
        v &= self.mask
        if x["k"] == "sgpr":
            self.s[x["r"]] = v & M32
            self.s[x["r"] + 1] = v >> 32
            return
        t = x["t"]
        if t == "vcc":
            self.vcc = v
        elif t == "exec":
            self.exec = v
        elif t != "null":
            raise Stop("write64 " + t)

    def vsrc(self, x, lane):
        if x["k"] == "vgpr":
            return self.vreg(x["r"])[lane]
        return self.r32(x)

    def vwrite(self, x, fn):
        reg = self.vreg(x["r"])
        for lane in range(64):
            if self.exec >> lane & 1:
                reg[lane] = fn(lane) & M32

    def first_lane(self):
        return (self.exec & -self.exec).bit_length() - 1 if self.exec else 0

    def step(self, ins):
        op = WO.base_op(ins["op"])
        a = ins["args"]
        if op in ("s_nop", "s_waitcnt", "s_barrier"):
            return
        if op == "s_mov_b32":
            self.w32(a[0], self.r32(a[1]))
        elif op == "s_movk_i32":
            self.w32(a[0], a[1]["v"])
        elif op == "s_addk_i32":
            r = s32(self.r32(a[0])) + a[1]["v"]
            self.scc = int(not -2 ** 31 <= r < 2 ** 31)
            self.w32(a[0], r)
        elif op == "s_not_b32":
            r = ~self.r32(a[1]) & M32
            self.w32(a[0], r)
            self.scc = int(r != 0)
        elif op in ("s_cmov_b32", "s_cmov_b64"):
            if self.scc:
                (self.w32 if op.endswith("32") else self.w64)(a[0], (self.r32 if op.endswith("32") else self.r64)(a[1]))
        elif op == "s_cselect_b32":
            self.w32(a[0], self.r32(a[1] if self.scc else a[2]))
        elif op == "s_cselect_b64":
            self.w64(a[0], self.r64(a[1] if self.scc else a[2]))
        elif op in SOP2_32:
            r, c = SOP2_32[op](self.r32(a[1]), self.r32(a[2]))
            if c != -1:
                self.scc = int(r & M32 != 0) if c is None else c
            self.w32(a[0], r)
        elif op.startswith("s_cmp_") and op.endswith(("_u32", "_i32")):
            x, y = self.r32(a[0]), self.r32(a[1])
            if op.endswith("_i32"):
                x, y = s32(x), s32(y)
            self.scc = int(CMP[op.split("_")[2]](x, y))
        elif op in ("s_cmp_eq_u64", "s_cmp_lg_u64"):
            self.scc = int(CMP[op.split("_")[2]](self.r64(a[0]), self.r64(a[1])))
        elif op == "s_mov_b64":
            self.w64(a[0], self.r64(a[1]))
        elif op == "s_not_b64":
            r = ~self.r64(a[1]) & self.mask
            self.w64(a[0], r)
            self.scc = int(r != 0)
        elif op.startswith("s_") and op.endswith("_saveexec_b64"):
            old = self.exec
            new = SOP2_64[op.split("_")[1]](self.r64(a[1]), old) & self.mask
            self.w64(a[0], old)
            self.exec = new
            self.scc = int(new != 0)
        elif op.startswith("s_") and op.endswith("_wrexec_b64"):
            new = SOP2_64[op.split("_")[1]](self.r64(a[1]), self.exec) & self.mask
            self.exec = new
            self.w64(a[0], new)
            self.scc = int(new != 0)
        elif op.startswith("s_") and op.endswith("_b64") and op.split("_")[1] in SOP2_64:
            r = SOP2_64[op.split("_")[1]](self.r64(a[1]), self.r64(a[2])) & self.mask
            self.w64(a[0], r)
            self.scc = int(r != 0)
        elif op == "s_bfm_b64":
            self.w64(a[0], ((1 << (self.r32(a[1]) & 63)) - 1) << (self.r32(a[2]) & 63))
        elif op == "s_bcnt1_i32_b64":
            r = bin(self.r64(a[1])).count("1")
            self.w32(a[0], r)
            self.scc = int(r != 0)
        elif op == "s_ff1_i32_b64":
            m = self.r64(a[1])
            self.w32(a[0], (m & -m).bit_length() - 1 if m else M32)
        elif op.startswith(("s_load_dword", "s_buffer_load_dword")):
            base = [self.s[a[1]["r"] + i] for i in range(a[1]["n"])]
            off = self.r32(a[2]) if len(a) > 2 else 0
            for i in range(a[0].get("n", 1)):
                self.s[a[0]["r"] + i] = mix(0x51, off + 4 * i, *base)
        elif op == "v_mov_b32":
            self.vwrite(a[0], lambda lane: self.vsrc(a[1], lane))
        elif op == "v_not_b32":
            self.vwrite(a[0], lambda lane: ~self.vsrc(a[1], lane))
        elif op in VOP:
            self.vwrite(a[0], lambda lane: VOP[op](self.vsrc(a[1], lane), self.vsrc(a[2], lane)))
        elif op in ("v_fmac_f32", "v_mac_f32"):
            self.vwrite(a[0], lambda lane: u32f(f32(self.vsrc(a[1], lane)) * f32(self.vsrc(a[2], lane))
                                                + f32(self.vsrc(a[0], lane))))
        elif op == "v_or3_b32":
            self.vwrite(a[0], lambda lane: self.vsrc(a[1], lane) | self.vsrc(a[2], lane) | self.vsrc(a[3], lane))
        elif op == "v_cndmask_b32":
            m = self.r64(a[3])
            self.vwrite(a[0], lambda lane: self.vsrc(a[2] if m >> lane & 1 else a[1], lane))
        elif op.startswith(("v_cmp_", "v_cmpx_")) and op.endswith(("_u32", "_i32")):
            cmpx = op.startswith("v_cmpx")
            x, y = a[-2], a[-1]
            signed = op.endswith("_i32")
            fn = CMP[op.split("_")[2]]
            r = 0
            for lane in range(64):
                p, q = self.vsrc(x, lane), self.vsrc(y, lane)
                if signed:
                    p, q = s32(p), s32(q)
                if self.exec >> lane & 1 and fn(p, q):
                    r |= 1 << lane
            if cmpx:
                self.exec = r
            else:
                self.w64(a[0], r)
        elif op == "v_readfirstlane_b32":
            own = self.own is not None and ins.get("own_lane")
            self.w32(a[0], self.vsrc(a[1], self.own if own else self.first_lane()))
        elif op == "v_readlane_b32":
            self.w32(a[0], self.vsrc(a[1], self.r32(a[2]) & 63))
        elif op == "v_writelane_b32":
            self.vreg(a[0]["r"])[self.r32(a[2]) & 63] = self.r32(a[1])
        elif op == "v_mbcnt_lo_u32_b32":
            m = self.r32(a[1])
            self.vwrite(a[0], lambda lane: bin(m & ((1 << min(lane, 32)) - 1)).count("1") + self.vsrc(a[2], lane))
        elif op == "v_mbcnt_hi_u32_b32":
            m = self.r32(a[1])
            self.vwrite(a[0], lambda lane: bin(m & ((1 << max(lane - 32, 0)) - 1)).count("1") + self.vsrc(a[2], lane))
        elif op.startswith("buffer_load_dword"):
            base = [self.s[a[2]["r"] + i] for i in range(4)]
            self.vwrite(a[0], lambda lane: mix(0xB1, self.vsrc(a[1], lane) if a[1]["k"] == "vgpr" else 0, *base))
        elif op.startswith("buffer_store_dword"):
            base = tuple(self.s[a[2]["r"] + i] for i in range(4))
            for lane in range(64):
                if self.exec >> lane & 1:
                    addr = self.vsrc(a[1], lane) if a[1]["k"] == "vgpr" else 0
                    self.out.append(("buf", lane, base, addr, self.vsrc(a[0], lane)))
        elif op == "ds_read_b32":
            self.vwrite(a[0], lambda lane: mix(0xD5, self.vsrc(a[1], lane)))
        elif op == "ds_write_b32":
            for lane in range(64):
                if self.exec >> lane & 1:
                    self.out.append(("lds", lane, self.vsrc(a[0], lane), self.vsrc(a[1], lane)))
        else:
            raise Stop("op " + op)

    def taken(self, op):
        if op == "s_branch":
            return True
        if op == "s_cbranch_scc0":
            return not self.scc
        if op == "s_cbranch_scc1":
            return bool(self.scc)
        if self.lane is not None:
            bit = (self.vcc if "vcc" in op else self.exec) >> self.lane & 1
            return bool(bit) == op.endswith("nz")
        if op == "s_cbranch_vccz":
            return self.vcc == 0
        if op == "s_cbranch_vccnz":
            return self.vcc != 0
        if op == "s_cbranch_execz":
            return self.exec == 0
        return self.exec != 0

    def run(self, start=0, stop=None, limit=4000):
        u = self.u
        b = start
        while True:
            if b == stop:
                return b
            nxt = None
            for ins in u.blocks[b]:
                self.steps += 1
                if self.steps > limit:
                    raise Stop("limit")
                op = WO.base_op(ins["op"])
                if self.hook:
                    self.hook(self, b, ins, op, False)
                if op == "s_endpgm":
                    return None
                if op in WO.BRANCHES:
                    edges = u.raw_edges[b]
                    if self.taken(op):
                        nxt = edges[0]
                    elif len(edges) > 1:
                        nxt = edges[1]
                    else:
                        return None
                    break
                self.step(ins)
                if self.hook:
                    self.hook(self, b, ins, op, True)
            else:
                if b + 1 >= len(u.blocks):
                    return None
                nxt = b + 1
            b = nxt
