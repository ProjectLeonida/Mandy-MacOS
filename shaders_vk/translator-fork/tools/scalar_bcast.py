"""--scalar-broadcast (translator-fork): s_load / s_buffer_load as one load plus a SIMD-group broadcast.

A scalar load reads the same words in every lane of the wave, so one invocation of the SIMD group can fetch them
(OpGroupNonUniformElect picks it) and OpGroupNonUniformBroadcastFirst hands the result to the others. That holds
only when every invocation of a SIMD group runs the instruction on the same operands, which this module and the
conditions in Gen.scalar_bcast_decide establish; anything not proven keeps the per-lane load.

    uniform_loads(blocks, succ, lane_masks, wave64) -> (ok, why)

ok: id(ins) of the scalar loads whose address operands are plain SGPRs or constants holding one value in all lanes of
the wave; why: id(ins) -> reason for the others. The dataflow is wave_uniform's: a scalar is one value per wave, as on
hardware, except the lane-local copies a folded waterfall or a read-alone v_readfirstlane makes (own_lane), the
results of a load that runs in lanes that are on only (exec_guard), and what is computed from those; a lane mask is
read as its own bit, so an operand that holds one is refused. Run after wround_halves.apply, which sets those marks.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import lane_masks as LM  # noqa: E402
import wave_uniform as WU  # noqa: E402

ON = False
LOADS = ("s_load_dword", "s_buffer_load_dword")


def add_arguments(ap):
    ap.add_argument("--scalar-broadcast", action="store_true",
                    help="translator-fork (tools/scalar_bcast.py): s_load / s_buffer_load run on one invocation of the "
                         "SIMD group (OpGroupNonUniformElect) and the words are broadcast to the others "
                         "(OpGroupNonUniformBroadcastFirst) instead of every invocation loading. For a 32-wide SIMD "
                         "group (Metal): compute and mesh shaders, native wave32 or emulated wave64 in whole waves "
                         "(console lane = 32 x SIMD group + SIMD lane); a load whose operands, control flow or stage "
                         "are not proven uniform keeps the per-lane load (counted in the index)")


def configure(a):
    global ON
    ON = bool(getattr(a, "scalar_broadcast", False))


class Analysis(WU.Analysis):
    """wave_uniform's dataflow, reading src_scc (the SCC operand of s_add_u32 s25, 0, src_scc) as SCC."""

    def val_u(self, st, ins, x):
        if x.get("k") == "special" and x.get("t") == "src_scc":
            return "scc" not in st.ns
        return super().val_u(st, ins, x)


def _solve(blocks, succ, lane_masks, wave64):
    _, _, either = LM.analyse(blocks, succ, include_either=True, wave64=wave64)
    an = Analysis(lane_masks, either)
    an._after = {}
    for blk in blocks:
        for k, ins in enumerate(blk):
            nxt = blk[k + 1] if k + 1 < len(blk) else None
            an._after[id(ins)] = set(lane_masks.get(id(nxt), {})) if nxt is not None else set()
    n = len(blocks)
    entry = [None] * n
    if n:
        entry[0] = WU.State(lu={"exec"} | set(range(128)) | {"vcc"}, full={"exec"})
    work = [0] if n else []
    while work:
        b = work.pop()
        st = entry[b].copy()
        for ins in blocks[b]:
            an.step(st, ins)
        for s in succ[b]:
            m = st if entry[s] is None else entry[s].meet(st)
            if entry[s] is None or m.key() != entry[s].key():
                entry[s] = m
                work.append(s)
    return an, entry


def uniform_loads(blocks, succ, lane_masks, wave64):
    an, entry = _solve(blocks, succ, lane_masks, wave64)
    ok, why = set(), {}
    for b, blk in enumerate(blocks):
        st = entry[b].copy() if entry[b] is not None else None
        for ins in blk:
            if WU.base_op(ins["op"]).startswith(LOADS):
                why_not = "unreachable" if st is None else _refuse(an, st, ins)
                if why_not is None:
                    ok.add(id(ins))
                else:
                    why[id(ins)] = why_not
            if st is not None:
                an.step(st, ins)
    return ok, why


def _refuse(an, st, ins):
    if ins.get("exec_guard"):
        return "exec-guard"
    for x in ins["args"][1:]:
        k = x.get("k")
        if k == "imm" or (k == "special" and x.get("t") == "null"):
            continue
        if k != "sgpr":
            return "operand-kind"
        if any(an.is_mask(ins, r) for r in WU._sregs(x)):
            return "mask-operand"
        if not an.val_u(st, ins, x):
            return "varying-operand"
    return None
