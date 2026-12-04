import hashlib
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import asm  # noqa: E402
import gen  # noqa: E402
import props  # noqa: E402
import test_fuzz  # noqa: E402

import wave_uniform as WU  # noqa: E402

WO = asm.WO


def canon(x, pcs):
    if isinstance(x, dict):
        return sorted((repr(canon(k, pcs)), canon(v, pcs)) for k, v in x.items())
    if isinstance(x, (set, frozenset)):
        return sorted(repr(canon(v, pcs)) for v in x)
    if isinstance(x, (list, tuple)):
        return [canon(v, pcs) for v in x]
    if isinstance(x, int) and x in pcs:
        return "@%d" % pcs[x]
    return x


def big(n, depth=1):
    lines = []
    for d in range(depth):
        lines.append("v_cmp_gt_u32_e64 s[20:21], s2, v%d" % d)
        lines.append("s_and_saveexec_b64 s[%d:%d], s[20:21]" % (30 + 2 * d, 31 + 2 * d))
        lines.append("s_cbranch_execz E%d" % d)
    for k in range(n):
        lines.append("s_cmp_gt_u32 s2, s%d" % (3 + k % 5))
        lines.append("s_cbranch_scc0 L%d" % k)
        lines.append("v_add_nc_u32_e32 v1, s2, v1")
        lines.append("L%d:" % k)
        if k % 7 == 3:
            lines.append("v_cmp_gt_u32_e64 s[22:23], s3, v2")
            lines.append("s_and_saveexec_b64 s[60:61], s[22:23]")
            lines.append("s_cbranch_execz M%d" % k)
            lines.append("v_mov_b32_e32 v3, s4")
            lines.append("M%d:" % k)
            lines.append("s_or_b64 exec, exec, s[60:61]")
    for d in reversed(range(depth)):
        lines.append("E%d:" % d)
        lines.append("s_or_b64 exec, exec, s[%d:%d]" % (30 + 2 * d, 31 + 2 * d))
    lines.append("buffer_store_dword v1, v2, s[12:15], 0 offen")
    lines.append("s_endpgm")
    return "\n".join(lines)


def one(u, h, times):
    pcs = dict((id(i), i["pc"]) for i in u.insns)
    t0 = time.perf_counter()
    wu = WU.analyse(u.blocks, u.succ, u.masks)
    times["wave_uniform"] += time.perf_counter() - t0
    h.update(repr(canon(wu, pcs)).encode())
    for wr in (False, True):
        t0 = time.perf_counter()
        g = props.plan(u, wave_rounds=wr)
        times["plan wr=%d" % wr] += time.perf_counter() - t0
        h.update(repr(canon(g.folds, pcs)).encode())
        if g.wr:
            h.update(repr(canon(g.wr, pcs)).encode())
        for lanes in (64, 128):
            for tail in (False, True):
                WO.BARRIER_TAIL = tail
                t0 = time.perf_counter()
                p = WO.plan_structured_emulation(u.blocks, u.raw_edges, u.succ, g.folds[0], g.folds[1], g.folds[2],
                                                 u.masks, g.scc_live, lanes)
                times["structured"] += time.perf_counter() - t0
                WO.BARRIER_TAIL = False
                h.update(repr(canon(p, pcs)).encode())
        for blk in u.blocks:
            for ins in blk:
                for k in ("own_lane", "exec_guard", "lane_local_ok", "fold_own_bit"):
                    ins.pop(k, None)


def main(n, sizes):
    h = hashlib.sha256()
    times = dict()
    for k in ("wave_uniform", "plan wr=0", "plan wr=1", "structured"):
        times[k] = 0.0
    for seed, text, u in test_fuzz.units(n):
        one(u, h, times)
    print("fuzz %d: %s" % (n, h.hexdigest()[:16]), " ".join("%s %.2fs" % kv for kv in sorted(times.items())))
    for size in sizes:
        for depth in (1, 3):
            h = hashlib.sha256()
            for k in times:
                times[k] = 0.0
            one(asm.Unit(big(size, depth)), h, times)
            print("big %d x%d: %s" % (size, depth, h.hexdigest()[:16]),
                  " ".join("%s %.2fs" % kv for kv in sorted(times.items())))
    h = hashlib.sha256()
    for k in times:
        times[k] = 0.0
    for seed in range(20):
        rng = random.Random(1000 + seed)
        one(asm.Unit(gen.program(rng, dict(loop=1, gates=2, uni=3), n=120, depth=5)), h, times)
    print("long 20: %s" % h.hexdigest()[:16], " ".join("%s %.2fs" % kv for kv in sorted(times.items())))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300, [int(x) for x in sys.argv[2:]] or [400, 1600])
