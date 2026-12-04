import random

import asm
import sim

FULL = sim.FULL
WO = asm.WO


def flat(m):
    return m in (0, FULL)


def run_wave(w):
    try:
        w.run()
    except sim.Stop as e:
        if str(e) != "limit":
            raise
        return False
    return True


def uniform_claims(u, res, seeds=range(8), exec0=FULL):
    bad = []
    rfl, votes = res["rfl"], res["votes"]

    def hook(w, b, ins, op, post):
        i = id(ins)
        a = ins["args"]
        if not post and i in rfl:
            vals = set(w.vreg(a[1]["r"]))
            if len(vals) > 1:
                bad.append(("rfl", ins["pc"], op))
        if i not in votes:
            return
        masks = u.masks.get(i, {})
        if not post:
            if op in ("s_cbranch_execz", "s_cbranch_execnz") and not flat(w.exec):
                bad.append(("vote", ins["pc"], op))
            if op in ("s_cbranch_vccz", "s_cbranch_vccnz") and "vcc" in masks and not flat(w.vcc):
                bad.append(("vote", ins["pc"], op))
            if op.startswith(("s_bcnt", "s_ff", "s_cmp_eq_u64", "s_cmp_lg_u64")):
                for x in a[-2:] if op.startswith("s_cmp") else a[1:]:
                    if (x["k"] == "sgpr" and x["r"] in masks) or (x["k"] == "special" and x["t"] in ("exec", "vcc")):
                        if not flat(w.r64(x)):
                            bad.append(("vote", ins["pc"], op))
            return
        if "saveexec" in op or "wrexec" in op:
            if not flat(w.exec):
                bad.append(("vote", ins["pc"], op))
        elif op.endswith("_b64") and a and (a[0]["k"] == "sgpr" or a[0].get("t") in ("exec", "vcc")):
            if not flat(w.r64(a[0])):
                bad.append(("vote", ins["pc"], op))

    for seed in seeds:
        w = sim.Wave(u, random.Random(seed), exec0)
        w.hook = hook
        run_wave(w)
    return sorted(set(bad))


class FakeGen:
    SGPRS = 128

    def __init__(self, u, lanes=64):
        self.emulate = self.wave64 = True
        self.cs = {"size": (lanes, 1, 1)}
        self.ms = None
        self.x_lanes = lanes
        self.lane_masks, self.mask_writes = u.masks, u.mask_writes
        self.wu_votes = self.wu_rfl = frozenset()
        self.eager_vars = []
        self.parked = {}
        self.w64_scalar_spills = set()
        self.insn = self.write_compare_result = None


def plan(u, wave_rounds=True, uniform_votes=False, lanes=64, cmp_empty=False):
    import wave_uniform as WU
    import wround_halves as WR
    g = FakeGen(u, lanes)
    uni = frozenset()
    if uniform_votes:
        wu = WU.analyse(u.blocks, u.succ, u.masks)
        g.wu_votes, g.wu_rfl = frozenset(wu["votes"]), frozenset(wu["rfl"])
        uni = g.wu_votes | g.wu_rfl
    saved = (WR.WAVE_ROUNDS, WO.E64_MASK_EXACT, WO.UNIFORM_IDS, WR.CMP_EMPTY)
    WR.WAVE_ROUNDS = WO.E64_MASK_EXACT = wave_rounds
    WR.CMP_EMPTY = cmp_empty
    try:
        uni |= WR.apply(g, u.blocks, u.succ, u.raw_edges)
        WO.UNIFORM_IDS = uni
        g.scc_live = WO.scc_live_outs(u.blocks, u.succ)
        g.folds = WO.find_local_exec_folds(u.blocks, u.raw_edges, u.succ, u.masks, g.scc_live, u.mask_writes)
        g.live_in = WO._scalar_liveness([WO._active_insns(b) for b in u.blocks], u.succ)
    finally:
        WR.WAVE_ROUNDS, WO.E64_MASK_EXACT, WO.UNIFORM_IDS, WR.CMP_EMPTY = saved
    return g


def lane_cmp(w, ins, op):
    x, y = (w.vsrc(q, 0) for q in ins["args"][-2:])
    if op.endswith("_i32"):
        x, y = sim.s32(x), sim.s32(y)
    return sim.CMP[op.split("_")[2]](x, y)


def gate_eval(w, how, x, y, gates):
    def val(k):
        return True if k == "T" else False if k == "F" else gates.get(k)
    if how == "cselect":
        return val(x) if w.scc else val(y)
    p = val(x)
    q = val(y) if y is not None else None
    if p is None or (y is not None and q is None):
        return None
    if how == "s_mov_b64":
        return p
    if how == "s_not_b64":
        return not p
    return bool(sim.SOP2_64[how.split("_")[1]](int(p), int(q)) & 1)


def state_diff(a, b):
    if a.out != b.out:
        return "stores"
    for r in sorted(set(a.v) | set(b.v)):
        if a.vreg(r) != b.vreg(r):
            return "v%d" % r
    return None


def wround_claims(u, g, seeds=range(6), exec0=FULL):
    bad = []
    r = g.wr or dict(rfl=set(), votes=set(), gate_defs=dict(), fallthrough=set())

    def fall(w, b, ins):
        edges = u.raw_edges[b]
        skip = edges[0]
        t, t2 = w.clone(), w.clone()
        t.forked = t2.forked = True
        t.gates, t2.gates = dict(w.gates), dict(w.gates)
        inside = [True]

        def watch(w2, b2, ins2, op2, post2):
            if b2 == skip:
                inside[0] = False
            if inside[0] and w2.exec:
                bad.append(("fallthrough-exec", ins["pc"], op2))
        t2.hook = watch
        try:
            t.run(start=skip)
        except sim.Stop as e:
            if str(e) != "limit":
                raise
            return
        try:
            t2.run(start=edges[1])
        except sim.Stop as e:
            if str(e) != "limit":
                raise
            bad.append(("fallthrough-hang", ins["pc"], ""))
            return
        if state_diff(t, t2):
            bad.append(("fallthrough", ins["pc"], state_diff(t, t2)))

    def hook(w, b, ins, op, post):
        i = id(ins)
        a = ins["args"]
        d = r["gate_defs"].get(i)
        if post:
            if d is not None:
                w.gates[d[0]] = w.pre_gate
            return
        if i in r["rfl"] and w.exec:
            vals = set(x for lane, x in enumerate(w.vreg(a[1]["r"])) if w.exec >> lane & 1)
            if len(vals) > 1:
                bad.append(("rfl", ins["pc"], op))
        if d is not None:
            how, x, y = d[1]
            w.pre_gate = lane_cmp(w, ins, op) if how == "cmp" else gate_eval(w, how, x, y, w.gates)
        if i in r["fallthrough"]:
            if w.exec == 0 and not w.forked:
                fall(w, b, ins)
        elif i in r["votes"]:
            gv = w.gates.get("vcc" if "vcc" in op else "exec")
            if gv is None or (gv == op.endswith("nz")) != w.taken(op):
                bad.append(("gate", ins["pc"], op))

    for seed in seeds:
        w = sim.Wave(u, random.Random(seed), exec0)
        w.gates, w.forked, w.hook = dict(), False, hook
        run_wave(w)
    return sorted(set(bad))


def lane_bit(masks, key, val, lane):
    kind = masks.get(key)
    if key == "vcc":
        return val >> lane & 1 if kind else None
    if kind == "mask_lo":
        return val >> lane & 1 if lane < 32 else -1
    if kind == "mask_hi":
        return val >> (lane - 32) & 1 if lane >= 32 else -1
    if kind == "mask":
        return val >> (lane & 31) & 1
    return None


def scalar_diff(u, live, skip, a, b, lane):
    masks = u.masks.get(id(u.blocks[skip][0]), dict())
    for r in range(128):
        if live >> r & 1:
            x, y = lane_bit(masks, r, a.s[r], lane), lane_bit(masks, r, b.s[r], lane)
            if x == -1:
                continue
            if (a.s[r] != b.s[r]) if x is None else (x != y):
                return "s%d" % r
    if live >> 128 & 1:
        x, y = lane_bit(masks, "vcc", a.vcc, lane), lane_bit(masks, "vcc", b.vcc, lane)
        if (a.vcc != b.vcc) if x is None else (x != y):
            return "vcc"
    if live >> 129 & 1 and a.scc != b.scc:
        return "scc"
    if live >> 130 & 1 and a.m0 != b.m0:
        return "m0"
    return None


def fold_claims(u, g, seeds=range(4), exec0=FULL, lanes=(0, 1, 5, 31, 32, 40, 63)):
    bad = []
    folds = g.folds[0]
    pending = dict()

    def lane_out(w, n0, lane):
        return [e for e in w.out[n0:] if e[1] == lane]

    def check(ref, head, snap):
        fd = folds[head]
        skip = fd["skip"]
        live = g.live_in[skip]
        for lane in lanes:
            t = snap
            if snap.exec >> lane & 1:
                t = snap.clone()
                t.lane = lane
                try:
                    t.run(start=fd["run"], stop=skip)
                except sim.Stop as e:
                    if str(e) != "limit":
                        raise
                    return
            why = None
            if (t.exec ^ ref.exec) >> lane & 1:
                why = "exec"
            elif lane_out(t, len(snap.out), lane) != lane_out(ref, len(snap.out), lane):
                why = "stores"
            else:
                for r in sorted(set(t.v) | set(ref.v)):
                    if t.vreg(r)[lane] != ref.vreg(r)[lane]:
                        why = "v%d" % r
                why = why or scalar_diff(u, live, skip, t, ref, lane)
            if why:
                bad.append(("fold", head, lane, why))

    def hook(w, b, ins, op, post):
        if post:
            return
        if ins is u.blocks[b][0]:
            for head in [h for h in pending if folds[h]["skip"] == b]:
                check(w, head, pending.pop(head))
        if b in folds and op in ("s_cbranch_execz", "s_cbranch_execnz"):
            pending[b] = w.clone()

    for seed in seeds:
        pending.clear()
        w = sim.Wave(u, random.Random(seed), exec0)
        w.hook = hook
        run_wave(w)
    return sorted(set(bad))


def waterfall_claims(u, folded, seeds=range(3), lanes=(0, 1, 2, 7, 31, 32, 45, 63)):
    bad = []
    u2 = asm.Unit(None, folded)
    for seed in seeds:
        ref = sim.Wave(u, random.Random(seed))
        if not run_wave(ref):
            continue
        for lane in lanes:
            t = sim.Wave(u2, random.Random(seed))
            t.own = lane
            if not run_wave(t):
                bad.append(("hang", seed, lane))
                continue
            if [e for e in t.out if e[1] == lane] != [e for e in ref.out if e[1] == lane]:
                bad.append(("stores", seed, lane))
            for r in sorted(set(t.v) | set(ref.v)):
                if t.vreg(r)[lane] != ref.vreg(r)[lane]:
                    bad.append(("v%d" % r, seed, lane))
    return bad


def halves_claims(u, seeds=range(4)):
    bad = []
    for seed in seeds:
        full = sim.Wave(u, random.Random(seed))
        if not run_wave(full):
            continue
        for h in (0, 1):
            half = sim.Wave(u, random.Random(seed), mask=0xFFFFFFFF, vbase=32 * h)
            if not run_wave(half):
                bad.append(("hang", seed, h))
                continue
            a = [(e[0],) + e[2:] for e in half.out]
            b = [(e[0],) + e[2:] for e in full.out if e[1] // 32 == h]
            if sorted(a) != sorted(b):
                bad.append(("stores", seed, h))
    return bad
