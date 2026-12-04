import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.join(HERE, "..", "..", "tools")
for p in (HERE, TOOLS):
    if p not in sys.path:
        sys.path.insert(0, p)

import rdna2_decode as D
import rdna2_isa_tables as T
import rdna2spirv as R
from spv_interp import Interp


def rev(table):
    return {v[0]: k for k, v in table.items()}


OPS = {k: rev(getattr(T, k)) for k in ("SOP1", "SOP2", "SOPC", "SOPK", "VOP1", "VOP2", "VOP3", "VOP3B",
                                         "VOP3P", "VOPC")}

VCC_LO, M0, NULL, EXEC_LO, SCC, LIT = 106, 124, 125, 126, 253, 255


def v(n):
    return 256 + n


def sop2(name, d, s0, s1, lit=None):
    w = [(0b10 << 30) | (OPS["SOP2"][name] << 23) | (d << 16) | (s1 << 8) | s0]
    return w + ([lit] if lit is not None else [])


def sop1(name, d, s0, lit=None):
    w = [(0b101111101 << 23) | (d << 16) | (OPS["SOP1"][name] << 8) | s0]
    return w + ([lit] if lit is not None else [])


def sopc(name, s0, s1, lit=None):
    w = [(0b101111110 << 23) | (OPS["SOPC"][name] << 16) | (s1 << 8) | s0]
    return w + ([lit] if lit is not None else [])


def sopk(name, d, imm):
    return [(0b1011 << 28) | (OPS["SOPK"][name] << 23) | (d << 16) | (imm & 0xFFFF)]


def vop1(name, d, s0, lit=None):
    w = [(0b0111111 << 25) | (d << 17) | (OPS["VOP1"][name] << 9) | s0]
    return w + ([lit] if lit is not None else [])


def vop2(name, d, s0, vs1, lit=None):
    w = [(OPS["VOP2"][name] << 25) | (d << 17) | (vs1 << 9) | s0]
    return w + ([lit] if lit is not None else [])


def vopc(name, s0, vs1):
    return [(0b0111110 << 25) | (OPS["VOPC"][name] << 17) | (vs1 << 9) | s0]


def vop3(name, d, s0, s1=0x80, s2=0x80, clamp=0, op_sel=0, absm=0, neg=0, omod=0, sdst=None, lit=None):
    if name in OPS["VOP3B"]:
        opc = OPS["VOP3B"][name]
        mid = (sdst if sdst is not None else NULL) << 8
    else:
        opc = OPS["VOP3"][name]
        mid = (op_sel << 11) | (absm << 8)
    w0 = (0b110101 << 26) | (opc << 16) | (clamp << 15) | mid | d
    w1 = (neg << 29) | (omod << 27) | (s2 << 18) | (s1 << 9) | s0
    return [w0, w1] + ([lit] if lit is not None else [])


def vop3p(name, d, s0, s1=0x80, s2=0x80, clamp=0, op_sel=0, op_sel_hi=7, neg_lo=0, neg_hi=0, lit=None):
    w0 = (0b110011000 << 23) | (OPS["VOP3P"][name] << 16) | (clamp << 15) | (((op_sel_hi >> 2) & 1) << 14) | \
        (op_sel << 11) | (neg_hi << 8) | d
    w1 = (neg_lo << 29) | ((op_sel_hi & 3) << 27) | (s2 << 18) | (s1 << 9) | s0
    return [w0, w1] + ([lit] if lit is not None else [])


def decode(words, wave32=True):
    code = struct.pack(f"<{len(words)}I", *words)
    ins = D.decode_bytes(code, wave32=wave32)["insns"]
    return ins


def gen_body(words, stage="cs", wave64=False):
    ins = decode(words, wave32=not wave64)
    g = R.Gen(stage, hoist_reg_ptrs=True)
    g.exec_static_true = True
    g.wave64 = wave64
    for i in ins:
        g.insn(i)
    return g, [l.strip() for l in g.body], ins


def run(words, regs, stage="cs", wave64=False):
    g, body, ins = gen_body(words, stage, wave64)
    it = Interp(g.consts, g.lconsts)
    return it.run(body, dict(regs)), body, ins
