import json
import os
import random
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import *
import ref

VOP2_OPS = [k for k in ref.VOP2 if k in OPS["VOP2"]] + ["v_add_f32", "v_mul_f32", "v_sub_f32", "v_max_f32",
                                                         "v_min_f32", "v_fmac_f32"]
VOP3_OPS = [k for k in ref.VOP3 if k in OPS["VOP3"]] + ["v_fma_f32", "v_med3_f32", "v_max3_f32"]
DS = {v[0]: k for k, v in T.DS.items()}
VOP1_OPS = ["v_not_b32", "v_bfrev_b32", "v_ffbh_u32", "v_cvt_f32_u32", "v_cvt_u32_f32", "v_floor_f32", "v_fract_f32",
            "v_rcp_f32", "v_sqrt_f32", "v_mov_b32"]
SOP2_OPS = [k for k in ref.SOP2 if k in OPS["SOP2"]]


def program(n, seed=1, wave64=False, branches=True, mem=True, dump=False):
    rng = random.Random(seed)
    w = []
    w += sop1("s_mov_b32", 20, LIT, 0x12345)
    w += vop1("v_mov_b32", 4, LIT, 0x3F800000)
    for r in range(5, 40):
        w += vop2("v_add_nc_u32", r, LIT, r - 1, lit=rng.getrandbits(32))
    for r in range(21, 40):
        w += sop2("s_add_u32", r, r - 1, LIT, lit=rng.getrandbits(32))
    pending = []
    pending_exec = []
    for i in range(n):
        k = rng.random()
        d = rng.randrange(1, 40)
        a, b, c = (rng.randrange(0, 40) for _ in range(3))
        if k < 0.35:
            w += vop2(rng.choice(VOP2_OPS), d, v(a), b)
        elif k < 0.55:
            w += vop3(rng.choice(VOP3_OPS), d, v(a), v(b), v(c))
        elif k < 0.65:
            w += vop1(rng.choice(VOP1_OPS), d, v(a))
        elif k < 0.8:
            w += sop2(rng.choice(SOP2_OPS), rng.randrange(20, 40), rng.randrange(20, 40), rng.randrange(20, 40))
        elif k < 0.88:
            w += vopc("v_cmp_lt_u32", v(a), b)
            w += vop2("v_cndmask_b32", d, v(c), a)
        elif k < 0.9 and wave64:
            if rng.random() < 0.5:
                w += vop1("v_readfirstlane_b32", rng.randrange(20, 40), v(a))
            else:
                w += vopc("v_cmp_gt_u32", v(a), b)
                w += sop1("s_and_saveexec_b64", 40, VCC_LO)
                pending_exec.append(len(w))
                w += [0]
        elif k < 0.93 and branches:
            w += sopc("s_cmp_lt_u32", rng.randrange(20, 40), rng.randrange(20, 40))
            pending.append(len(w))
            w += [0]
        elif mem:
            w += vop2("v_and_b32", d, LIT, a, lit=0xFFC)
            if rng.random() < 0.5:
                w += [(0b110110 << 26) | (DS["ds_read_b32"] << 18), (d << 24) | d]
            else:
                w += [(0b110110 << 26) | (DS["ds_write_b32"] << 18), (b << 8) | d]
        for j in list(pending):
            if rng.random() < 0.2:
                off = len(w) - j - 1
                w[j] = (0b101111111 << 23) | (0x05 << 16) | (off & 0xFFFF)
                pending.remove(j)
        if pending_exec and rng.random() < 0.15:
            j = pending_exec.pop()
            w += sop1("s_mov_b64", EXEC_LO, 40)
            off = len(w) - j - 1
            w[j] = (0b101111111 << 23) | (0x08 << 16) | (off & 0xFFFF)
    for j in pending:
        off = len(w) - j - 1
        w[j] = (0b101111111 << 23) | (0x05 << 16) | (off & 0xFFFF)
    while pending_exec:
        j = pending_exec.pop()
        w += sop1("s_mov_b64", EXEC_LO, 40)
        off = len(w) - j - 1
        w[j] = (0b101111111 << 23) | (0x08 << 16) | (off & 0xFFFF)
    if dump:
        for r in range(1, 40):
            w += vop1("v_mov_b32", 40, LIT, lit=0x1000 + 4 * r)
            w += [(0b110110 << 26) | (DS["ds_write_b32"] << 18), (r << 8) | 40]
        for r in range(20, 40):
            w += vop1("v_mov_b32", 40, LIT, lit=0x1100 + 4 * r)
            w += vop1("v_mov_b32", 41, r)
            w += [(0b110110 << 26) | (DS["ds_write_b32"] << 18), (41 << 8) | 40]
    w += [0xBF810000]
    return w


def write(name, words, root, threads=(64, 1, 1), wave32=True):
    os.makedirs(os.path.join(root, "disasm"), exist_ok=True)
    os.makedirs(os.path.join(root, "fspx"), exist_ok=True)
    code = struct.pack(f"<{len(words)}I", *words)
    txt, _ = D.disasm_bytes(code, name=name)
    p = os.path.join(root, "disasm", name + ".s")
    with open(p, "w") as f:
        f.write(f"; {name} code 0x0..0x0 (synthetic)\n" + txt)
    with open(os.path.join(root, "fspx", name + ".json"), "w") as f:
        json.dump({"rsrc2": 16 << 15, "threads": list(threads), "wave32": wave32}, f)
    return p
