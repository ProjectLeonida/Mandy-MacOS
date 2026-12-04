import struct

import prog as P
import asm
import sim

M32 = P.M32
WO = asm.WO
STEPS = 700


def s8(x):
    x &= 255
    return x - 256 if x & 128 else x


def mod(mods, key):
    for m in mods:
        if m.startswith(key + ":"):
            return int(m.split(":", 1)[1], 0)
    return 0


class Mem:
    def __init__(self, lay, init):
        self.lay = lay
        n = len(init) // 4
        self.w = list(struct.unpack("<%dI" % n, init)) + [P.FILL] * (lay.heap // 4 - n)

    def index(self, va, write):
        off = va - P.VA0
        if off & 3 or off < (self.lay.out if write else 0) or off + 4 > self.lay.heap:
            raise sim.Stop("address 0x%x" % va)
        return off >> 2

    def rd(self, va):
        return self.w[self.index(va, False)]

    def wr(self, va, v):
        self.w[self.index(va, True)] = v & M32

    def out(self):
        a = self.lay.out // 4
        return self.w[a:a + self.lay.out_bytes // 4]


class Wave(sim.Wave):
    def __init__(self, unit, mem, lds, push, group, wave, lay):
        self.u = unit
        self.mem, self.lds = mem, lds
        self.mask, self.vbase = sim.FULL, 0
        self.s = [0] * 128
        self.s[:32] = push[:32]
        self.s[P.USER] = group
        self.s[P.USER + 1] = wave << 6 | lay.wpg | wave << 20 | (0 if wave else 0x80000000)
        self.exec = (1 << min(64, lay.threads - 64 * wave)) - 1
        self.v = {0: [64 * wave + lane for lane in range(64)]}
        self.vcc = self.scc = self.m0 = 0
        self.out = []
        self.steps = 0
        self.lane = self.own = None
        self.loops, self.at, self.trips = {}, -1, 0
        self.hook = Wave.track

    def track(self, b, ins, op, done):
        if done or ins is not self.u.blocks[b][0]:
            return
        p, self.at = self.at, b
        for t in [t for t, (src, _) in self.loops.items() if b > src or b < t]:
            del self.loops[t]
        if b <= p:
            src, n = self.loops.get(b, (p, 0))
            self.loops[b] = (max(src, p), n + 1)
            self.trips = max(self.trips, n + 1)

    def vreg(self, r):
        if r not in self.v:
            self.v[r] = [0] * 64
        return self.v[r]

    def vsharp(self, a, mods):
        d = [self.s[a[2]["r"] + i] for i in range(4)]
        if d[3] >> 28 & 3 != 3 or d[1] >> 16 & 0x3FFF or d[3] >> 23 & 1 or "idxen" in mods:
            raise sim.Stop("V# form")
        return d[0] | (d[1] & 0xFFFF) << 32, d[2], self.r32(a[3]), mod(mods, "offset")

    def addr(self, a, mods, lane, v):
        base, n, soff, inst = v
        off = ((self.vsrc(a[1], lane) if "offen" in mods else 0) + inst) & M32
        if off + soff + 4 > n:
            return None
        return base + off + soff

    def step(self, ins):
        op = WO.base_op(ins["op"])
        a, mods = ins["args"], ins["mods"]
        if op.startswith("s_load_dword"):
            n = a[0].get("n", 1)
            base = (self.s[a[1]["r"]] | self.s[a[1]["r"] + 1] << 32) & ~3
            off = a[2] if len(a) > 2 else {"k": "imm", "v": 0}
            imm = mod(mods, "offset")
            if off["k"] == "imm":
                imm, reg = off["v"], 0
            else:
                reg = self.r32(off) & ~3
            imm = (((imm & 0x1FFFFF) ^ 0x100000) - 0x100000) & ~3
            vals = [self.mem.rd(base + reg + imm + 4 * i) for i in range(n)]
            for i, x in enumerate(vals):
                self.s[a[0]["r"] + i] = x
        elif op == "buffer_load_dword":
            v = self.vsharp(a, mods)
            vals = {}
            for lane in range(64):
                if self.exec >> lane & 1:
                    va = self.addr(a, mods, lane, v)
                    vals[lane] = 0 if va is None else self.mem.rd(va)
            self.vwrite(a[0], lambda lane: vals[lane])
        elif op == "buffer_store_dword":
            v = self.vsharp(a, mods)
            for lane in range(64):
                if self.exec >> lane & 1:
                    va = self.addr(a, mods, lane, v)
                    if va is not None:
                        self.mem.wr(va, self.vsrc(a[0], lane))
        elif op == "ds_write_b32":
            k = mod(mods, "offset")
            for lane in range(64):
                if self.exec >> lane & 1:
                    self.lds[(self.vsrc(a[0], lane) + k) & M32] = self.vsrc(a[1], lane)
        elif op == "ds_read_b32":
            k = mod(mods, "offset")
            vals = [self.lds.get((self.vsrc(a[1], lane) + k) & M32) for lane in range(64)]
            if any(x is None and self.exec >> lane & 1 for lane, x in enumerate(vals)):
                raise sim.Stop("lds read before write")
            self.vwrite(a[0], lambda lane: vals[lane])
        elif op == "v_dot4c_i32_i8":
            self.vwrite(a[0], lambda lane: self.vsrc(a[0], lane) + sum(
                s8(self.vsrc(a[1], lane) >> 8 * i) * s8(self.vsrc(a[2], lane) >> 8 * i) for i in range(4)))
        else:
            if ins.get("mods") and any(m.startswith(("row_", "quad_perm")) for m in mods):
                raise sim.Stop("dpp")
            super().step(ins)


def run(text, lay, init, push, steps=STEPS):
    u = asm.Unit(text)
    mem = Mem(lay, init)
    most = trips = 0
    for group in range(lay.groups):
        lds = {}
        for wave in range(lay.wpg):
            w = Wave(u, mem, lds, push, group, wave, lay)
            w.run(limit=steps)
            most, trips = max(most, w.steps), max(trips, w.trips)
    return mem.out(), most, trips
