import sim  # noqa: F401
import synth
import synth_dup

import mspeed_passes as MP
import sstruct_passes as SP
import wired2_passes as W2

MESH = ["chain_segments", "round_counts_simd", "barrier_tg_only", "simd_votes", "fp_inline", "hash_memo"]
FORK = ["chain_segments_all" if p == "chain_segments" else p for p in MESH]
CS = ["merge_typed_reads", "simd_votes", "fp_inline", "hash_memo"]
LIT = ["fp_inline", "hash_memo"]
RFL = ["v", "s", "xx", "xx", "x", "branch"]
PTR = ["v", "s", "ptr", "ptr", "x", "branch"]
FLAGS = ["v", "s", "nsw", "end", "end", "wait", "flag", "x", "branch"]
HASH = ["hash", "hash", "hash8", "s", "v", "load", "x", "branch"]
ADDR = ["addr", "addr", "v", "s", "load", "x", "branch"]


def split_word(msl):
    return msl.replace("        uint _69 = 398u;\n", "        uint _69 = 390u + (gl_LocalInvocationIndex & 1u);\n")


def programs(n=1):
    out = []
    for seed in range(3 * n):
        out.append(("synth%d" % seed, synth.program(seed, cases=14 + seed * 3), "sched"))
    for tag, kinds in (("rfl", RFL), ("ptr", PTR), ("flags", FLAGS), ("hash", HASH), ("addr", ADDR)):
        for seed in range(n):
            out.append(("%s%d" % (tag, seed), synth.program(seed, kinds=kinds), "sched"))
    for seed in range(n):
        out.append(("array%d" % seed, synth.program(seed, table="array"), "sched"))
        out.append(("split%d" % seed, split_word(synth.program(seed)), "sched"))
    for seed in range(3 * n):
        out.append(("dup%d" % seed, synth_dup.program(seed), "dup"))
    return out


def lst(names):
    return lambda m: MP.apply(m, names)[0]


def variants():
    MP.PASSES.setdefault("chain_segments_all", SP.chain_segments_all)
    v = {n: (lambda m, n=n: MP.PASSES[n](m)[0]) for n in MP.PASSES}
    v["hash_noinline"] = lambda m: W2.hash_noinline(m)[0]
    v["int_helpers_noinline"] = lambda m: W2.int_helpers_noinline(m, 2, 100)[0]
    v["list_mesh"] = lst(MESH)
    v["list_fork"] = lst(FORK)
    v["list_cs"] = lst(CS)
    v["list_lit"] = lst(LIT)
    v["list_mesh_noinline"] = lambda m: W2.hash_noinline(lst(MESH)(m))[0]
    v["list_mesh_checked"] = lst([p if p != "round_counts_simd" else "round_counts_checked" for p in MESH])
    v["list_mesh_dup"] = lst(MESH + ["dup_reads"])
    v["list_dup_mesh"] = lst(["dup_reads"] + MESH)
    v["list_mesh_twice"] = lambda m: lst(MESH)(lst(MESH)(m))
    v["list_fork_twice"] = lambda m: lst(FORK)(lst(FORK)(m))
    return v


ROUNDS = {"chain_segments", "chain_segments_all", "rfl_batch", "list_mesh", "list_fork", "list_mesh_noinline", "list_mesh_checked",
          "list_mesh_dup", "list_dup_mesh", "list_mesh_twice", "list_fork_twice"}


def expect(prog, variant):
    if prog.startswith("split") and variant == "round_counts_simd":
        return "differs"
    return "regs" if variant in ROUNDS else "all"


def guarded(fn, msl):
    try:
        return fn(msl), None
    except Exception as e:
        return None, "%s: %s" % (type(e).__name__, e)
