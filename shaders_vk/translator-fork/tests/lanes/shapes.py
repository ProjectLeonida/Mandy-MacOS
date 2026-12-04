import os
import random
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "e2e"))

import prog as P  # noqa: E402
import gen  # noqa: E402

BASE = dict(valu=8, cmp=4, salu=4, maskop=4, rfl=3, mem=4, count=1)
PART = (16, 40, 96, 100, 160)
WIDENS = ("s_not_b64", "s_orn2_b64", "s_nand_b64", "s_nor_b64", "s_xnor_b64")
HALVES = dict(exec_lo="exec", exec_hi="exec", vcc_lo="vcc", vcc_hi="vcc")
COUNTERS = (61, 62, 63, 63)

PROFILES = {
    "part": dict(w=dict(BASE, cmpx=1, half=1, wide=1, uni=2, gates=2, execop=1, loop=1), threads=PART),
    "partx": dict(w=dict(BASE, execop=3, if_exec=6, if_else=3, brk=3, water=2, rlane=3, cmp=6), threads=PART,
                  spill=True, n=(5, 10)),
    "sloop": dict(w=dict(BASE, loop_s=4, if_leave=2, loop=1, uni=1, gates=1), threads=(64, 128, 40, 100)),
    "wlds": dict(w=dict(BASE, wlds=12, bar=3, loop=1, loop_s=1), threads=(64, 128, 192, 100, 160), n=(6, 12)),
}


class Gen(P.Gen):
    def __init__(self, rng, weights=None, depth=3):
        super().__init__(rng, weights, depth)
        self.w.update(dict(loop_s=0, if_leave=0, wlds=0))
        self.w.update(weights or {})
        self.stride = 64
        self.clean = False
        self.low = 63

    def emit(self, line):
        super().emit(line)
        if not self.clean:
            return
        p = line.replace(",", " ").split()
        if p[0] in WIDENS or (p[0] in ("s_mov_b64", "s_cselect_b64", "s_mov_b32") and "-1" in p[2:]):
            d = HALVES.get(p[1], p[1])
            if d.startswith("s[") or d in ("exec", "vcc"):
                super().emit("s_and_b64 %s, %s, s[48:49]" % (d, d))

    def g_loop_s(self, depth):
        top, c = self.label(), "s%d" % COUNTERS[depth]
        self.emit("s_and_b32 %s, %s, 3" % (c, self.s()))
        self.place(top)
        saved, self.w = self.w, dict(self.w, wide=0, half=0, bar=0)
        self.body(depth + 1)
        self.w = saved
        self.emit("s_add_u32 %s, %s, 1" % (c, c))
        self.emit("s_cmp_lt_u32 %s, 4" % c)
        self.emit("s_cbranch_scc1 " + top)

    def g_if_leave(self, depth):
        skip = self.label()
        self.emit("s_cmp_gt_u32 %s, %s" % (self.s(), self.s()))
        self.emit("s_cbranch_scc%d %s" % (self.rng.randrange(2), skip))
        self.emit("s_mov_b64 exec, s[48:49]")
        for r in (0, 1, 2):
            P.store(self, "v%d" % r, r)
        self.emit("s_endpgm")
        self.place(skip)

    def g_wlds(self, depth):
        self.uses_lds = True
        k = self.rng.randrange(P.LDS_SLOTS) * self.stride * 4
        r = self.rng.random()
        if r < 0.4:
            self.emit("ds_write_b32 v16, %s offset:%d" % (self.v(), k))
        elif r < 0.75:
            self.emit("v_and_b32_e32 v9, %d, %s" % (self.low, self.v()))
            self.emit("v_add_nc_u32_e32 v9, s51, v9")
            self.emit("v_lshlrev_b32_e32 v9, 2, v9")
            self.emit("ds_read_b32 %s, v9 offset:%d" % (self.v(), k))
        else:
            self.emit("ds_read_b32 %s, v16 offset:%d" % (self.v(), k))


def build(rng, lay, p, dump="full"):
    g = Gen(rng, p["w"], p.get("depth", 3))
    g.threads = lay.threads
    g.desc = lay.desc - lay.sc
    g.stride = 64 * lay.wpg
    last = lay.threads % 64
    g.clean = last != 0
    g.low = (1 << (last.bit_length() - 1)) - 1 if last else 63
    P.prologue(g, lay, True, p.get("spill", False))
    if g.w["wlds"]:
        g.uses_lds = True
        for k in range(P.LDS_SLOTS):
            g.emit("ds_write_b32 v16, v%d offset:%d" % (g.pick(gen.VREGS), k * g.stride * 4))
    g.body(0, rng.randint(*p.get("n", (3, 8))))
    P.epilogue(g, dump)
    return "\n".join(g.lines), g


def spec(profile, seed, groups=2, dump="full"):
    p = PROFILES[profile]
    rng = random.Random("%s/%d" % (profile, seed))
    lay = P.Layout(groups, rng.choice(p.get("threads", (64, 64, 128, 192))))
    text, g = build(rng, lay, p, dump)
    return dict(name="cs_%s_%d" % (profile, seed), text=text, groups=lay.groups, threads=lay.threads, seed=seed,
                push=lay.push(rng), lds=P.LDS_SLOTS * g.stride * 4 if g.uses_lds else 0, ref=p.get("ref", True))
