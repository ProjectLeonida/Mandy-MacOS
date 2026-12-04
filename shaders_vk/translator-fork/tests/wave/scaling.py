import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))

import asm  # noqa: E402
import props  # noqa: E402

import cfg_structure as CS  # noqa: E402
import lane_masks as LM  # noqa: E402
import waterfall_fold as WF  # noqa: E402
import wave_uniform as WU  # noqa: E402
import wround_halves as WR  # noqa: E402

WO = asm.WO


def straight(n):
    out = []
    for k in range(n):
        out += ["v_cmp_gt_u32_e64 s[20:21], s2, v0", "s_and_saveexec_b64 s[30:31], s[20:21]", "v_mov_b32_e32 v1, s3",
                "v_readfirstlane_b32 s4, v1", "v_mov_b32_e32 v2, s4", "s_or_b64 exec, exec, s[30:31]"]
    return out


def diamonds(n):
    out = []
    for k in range(n):
        out += ["v_cmp_gt_u32_e64 s[20:21], s2, v0", "s_and_saveexec_b64 s[30:31], s[20:21]", "s_cbranch_execz D%d" % k,
                "v_mov_b32_e32 v1, s3", "ds_write_b32 v1, v2", "D%d:" % k, "s_or_b64 exec, exec, s[30:31]"]
    return out


def nested(n):
    out = []
    for k in range(n):
        r = 30 + 2 * (k % 30)
        out += ["v_cmp_gt_u32_e64 s[20:21], s2, v%d" % (k % 8), "s_and_saveexec_b64 s[%d:%d], s[20:21]" % (r, r + 1),
                "s_cbranch_execz N%d" % k, "v_mov_b32_e32 v9, s3"]
    for k in reversed(range(n)):
        r = 30 + 2 * (k % 30)
        out += ["N%d:" % k, "s_or_b64 exec, exec, s[%d:%d]" % (r, r + 1)]
    return out


def loops(n):
    out = []
    for k in range(n):
        out += ["s_mov_b64 s[30:31], exec", "P%d:" % k, "v_add_nc_u32_e32 v5, 1, v5", "v_cmpx_gt_u32_e32 4, v5",
                "s_cbranch_execnz P%d" % k, "s_mov_b64 exec, s[30:31]"]
    return out


def nested_loops(n):
    out = []
    for k in range(n):
        out += ["Q%d:" % k, "s_add_u32 s%d, s%d, 1" % (2 + k % 8, 2 + k % 8)]
    for k in reversed(range(n)):
        out += ["s_cmp_lt_u32 s%d, s10" % (2 + k % 8), "s_cbranch_scc1 Q%d" % k]
    return out


def waterfalls(n):
    out = []
    for k in range(n):
        out += ["s_mov_b64 s[30:31], exec", "W%d:" % k, "v_readfirstlane_b32 s4, v1", "v_cmp_eq_u32_e64 s[20:21], s4, v1",
                "s_and_saveexec_b64 s[22:23], s[20:21]", "s_load_dwordx4 s[40:43], s[2:3], s4",
                "buffer_load_dword v3, v2, s[40:43], 0 offen", "s_xor_b64 exec, exec, s[22:23]",
                "s_cbranch_execnz W%d" % k, "s_mov_b64 exec, s[30:31]"]
    return out


SHAPES = (("straight", straight, 400), ("diamonds", diamonds, 400), ("nested", nested, 150), ("loops", loops, 400),
          ("nested_loops", nested_loops, 150), ("waterfalls", waterfalls, 300))


def passes(u):
    yield "lane_masks", lambda: LM.analyse(u.blocks, u.succ, include_either=True)
    yield "wave_uniform", lambda: WU.analyse(u.blocks, u.succ, u.masks)
    yield "scc_live", lambda: WO.scc_live_outs(u.blocks, u.succ)
    yield "wround", lambda: WR.analyse(u.blocks, u.succ, u.raw_edges, u.masks)
    yield "fallthrough", lambda: WR.fallthrough_heads(u.blocks, u.succ, u.raw_edges, u.masks, u.mask_writes)
    yield "waterfall", lambda: WF.fold(u.insns, asm.next_pc, asm.target)
    yield "structure", lambda: CS.structure(u.succ)
    yield "split", lambda: CS.split_irreducible(u.raw_edges)
    yield "plan64", lambda: props.plan(u, wave_rounds=False)
    scc = WO.scc_live_outs(u.blocks, u.succ)
    f = WO.find_local_exec_folds(u.blocks, u.raw_edges, u.succ, u.masks, scc, u.mask_writes)
    for lanes in (64, 128):
        yield "structured%d" % lanes, lambda: WO.plan_structured_emulation(
            u.blocks, u.raw_edges, u.succ, f[0], f[1], f[2], u.masks, scc, lanes)


def main(mult):
    for name, fn, base in SHAPES:
        rows = {}
        for scale in (1, 2, 4):
            u = asm.Unit("\n".join(fn(base * scale * mult) + ["s_endpgm"]))
            for pname, call in passes(u):
                t = time.perf_counter()
                call()
                rows.setdefault(pname, []).append(time.perf_counter() - t)
        for pname, ts in rows.items():
            ratio = ts[2] / ts[1] if ts[1] > 1e-4 else 0
            flag = " <<<" if ratio > 2.9 and ts[2] > 0.05 else ""
            print("%-13s %-14s %7.3f %7.3f %7.3f  x%.1f%s" % (name, pname, ts[0], ts[1], ts[2], ratio, flag))
        sys.stdout.flush()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
