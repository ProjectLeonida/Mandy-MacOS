import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
TOOLS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools")
sys.path.insert(0, TOOLS)
os.environ["RDNA_ANALYSIS_FIXES"] = "1"

import rdna2_isa_tables as T  # noqa: E402
import rdna2_decode as D  # noqa: E402
import shader_ir as IR  # noqa: E402
import lane_masks as LM  # noqa: E402
import wave64_emulate_opt as WO  # noqa: E402

BRANCHES = WO.BRANCHES
FAMILIES = ("SOP1", "SOP2", "SOPC", "SOPK", "SOPP", "SMEM", "VOP1", "VOP2", "VOPC", "VOP3", "VOP3B", "DS", "MUBUF")
BY_NAME = {f: {v[0]: (k, v[1]) for k, v in getattr(T, f).items()} for f in FAMILIES}
SPECIAL = {"vcc": 106, "vcc_lo": 106, "vcc_hi": 107, "m0": 124, "null": 125, "exec": 126, "exec_lo": 126,
           "exec_hi": 127, "src_vccz": 251, "src_execz": 252, "src_scc": 253, "scc": 253}
FLOATS = {v: k for k, v in D._INLINE_FLOAT.items()}
LABEL = re.compile(r"^([A-Za-z_]\w*):$")


class Lit:
    def __init__(self):
        self.v = None

    def src(self, x):
        k = x["k"]
        if k == "sgpr":
            return x["r"]
        if k == "vgpr":
            return 256 + x["r"]
        if k == "special":
            return SPECIAL[x["t"]]
        if k == "fimm":
            return FLOATS[x["v"]]
        if k == "imm":
            v = x["v"]
            if 0 <= v <= 64:
                return 128 + v
            if -16 <= v < 0:
                return 192 - v
            self.v = v & 0xFFFFFFFF
            return 255
        raise ValueError(x)

    def tail(self):
        return [] if self.v is None else [self.v]


def reg(x):
    if x["k"] in ("sgpr", "vgpr"):
        return x["r"]
    return SPECIAL[x["t"]]


def find(name, fams):
    for f in fams:
        if name in BY_NAME[f]:
            return (f,) + BY_NAME[f][name]
    return None


def mod(mods, key, default=0):
    for m in mods:
        if m == key:
            return 1
        if m.startswith(key + ":"):
            return int(m.split(":", 1)[1], 0)
    return default


def dpp_ctrl(mods):
    for m in mods:
        if m.startswith("quad_perm:"):
            q = [int(v) for v in m[11:-1].split(",")]
            return q[0] | q[1] << 2 | q[2] << 4 | q[3] << 6
        for key, base in (("row_shl", 0x100), ("row_shr", 0x110), ("row_ror", 0x120)):
            if m.startswith(key + ":"):
                return base + int(m.split(":")[1])
        if m == "row_mirror":
            return 0x140
        if m == "row_half_mirror":
            return 0x141
    raise ValueError(mods)


def dpp_word(mods, src0, a1=None):
    w = src0 | dpp_ctrl(mods) << 8 | mod(mods, "fi") << 18 | mod(mods, "bound_ctrl") << 19
    return w | mod(mods, "bank_mask", 15) << 24 | mod(mods, "row_mask", 15) << 28


def encode(op, a, mods, rel):
    lit = Lit()
    name = op
    suffix = ""
    for s in ("_e32", "_e64", "_dpp"):
        if op.endswith(s):
            name, suffix = op[:-len(s)], s
    hit = find(name, ("SOP1", "SOP2", "SOPC", "SOPK", "SOPP", "SMEM", "DS", "MUBUF"))
    if hit:
        fam, opc, spec = hit
        if fam == "SOP1":
            w = 0x17D << 23 | reg(a[0]) << 16 | opc << 8 | lit.src(a[1])
            return [w] + lit.tail()
        if fam == "SOP2":
            w = 0x2 << 30 | opc << 23 | reg(a[0]) << 16 | lit.src(a[2]) << 8 | lit.src(a[1])
            return [w] + lit.tail()
        if fam == "SOPC":
            w = 0x17E << 23 | opc << 16 | lit.src(a[1]) << 8 | lit.src(a[0])
            return [w] + lit.tail()
        if fam == "SOPK":
            return [0xB << 28 | opc << 23 | reg(a[0]) << 16 | (a[1]["v"] & 0xFFFF)]
        if fam == "SOPP":
            imm = 0
            if name in BRANCHES:
                imm = rel & 0xFFFF
            elif a and a[0]["k"] == "imm":
                imm = a[0]["v"] & 0xFFFF
            return [0x17F << 23 | opc << 16 | imm]
        if fam == "SMEM":
            w0 = 0x3D << 26 | opc << 18 | mod(mods, "glc") << 16 | mod(mods, "dlc") << 14
            if not spec:
                return [w0, 0]
            w0 |= reg(a[0]) << 6
            if len(spec) == 1:
                return [w0, 0]
            w0 |= reg(a[1]) // 2
            off = a[2] if len(a) > 2 else {"k": "special", "t": "null"}
            if off["k"] == "sgpr":
                return [w0, off["r"] << 25 | (mod(mods, "offset") & 0x1FFFFF)]
            return [w0, 125 << 25 | (off.get("v", 0) & 0x1FFFFF)]
        if fam == "DS":
            f = dict(zip((s[0] for s in spec), a))
            off = mod(mods, "offset")
            w0 = 0x36 << 26 | opc << 18 | mod(mods, "gds") << 17 | (off & 0xFFFF)
            w1 = 0
            for key, sh in (("ADDR", 0), ("DATA0", 8), ("DATA1", 16), ("VDST", 24)):
                if key in f:
                    w1 |= f[key]["r"] << sh
            return [w0, w1]
        if fam == "MUBUF":
            vdata, vaddr, rsrc, soff = a
            offen, idxen = mod(mods, "offen"), mod(mods, "idxen")
            w0 = 0x38 << 26 | opc << 18 | mod(mods, "glc") << 14 | idxen << 13 | offen << 12 | mod(mods, "offset")
            va = vaddr["r"] if vaddr["k"] == "vgpr" else 0
            w1 = va | vdata["r"] << 8 | (rsrc["r"] // 4) << 16 | lit.src(soff) << 24
            return [w0, w1]
    fams = ("VOP3", "VOP3B") if suffix == "_e64" else ("VOP1", "VOP2", "VOPC", "VOP3B", "VOP3")
    fam, opc, spec = find(name, fams)
    dpp = suffix == "_dpp"
    if fam == "VOP1":
        if dpp:
            return [0x3F << 25 | a[0]["r"] << 17 | opc << 9 | 250, dpp_word(mods, a[1]["r"])]
        w = 0x3F << 25 | reg(a[0]) << 17 | opc << 9 | lit.src(a[1])
        return [w] + lit.tail()
    if fam == "VOPC":
        s = a[-2:]
        w = 0x3E << 25 | opc << 17 | s[1]["r"] << 9 | lit.src(s[0])
        return [w] + lit.tail()
    if fam == "VOP2":
        if dpp:
            return [opc << 25 | a[0]["r"] << 17 | a[2]["r"] << 9 | 250, dpp_word(mods, a[1]["r"])]
        w = opc << 25 | a[0]["r"] << 17 | a[2]["r"] << 9 | lit.src(a[1])
        return [w] + lit.tail()
    w0 = 0x35 << 26 | opc << 16 | mod(mods, "clamp") << 15
    w1 = 0
    rest = list(a)
    if fam == "VOP3B":
        w0 |= reg(rest[0]) | reg(rest[1]) << 8
        rest = rest[2:]
    elif opc < 0x100 and name.startswith("v_cmpx"):
        pass
    else:
        w0 |= reg(rest[0])
        rest = rest[1:]
    for i, x in enumerate(rest):
        w1 |= lit.src(x) << (9 * i)
        if x.get("neg"):
            w1 |= 1 << (29 + i)
        if x.get("abs"):
            w0 |= 1 << (8 + i)
    return [w0, w1] + lit.tail()


def assemble(text):
    lines = []
    for raw in text.strip().splitlines():
        line = raw.split(";")[0].strip()
        if line:
            lines.append(line)
    labels, items, pc = {}, [], 0
    for line in lines:
        m = LABEL.match(line)
        if m:
            labels[m.group(1)] = pc
            continue
        fields = line.split(maxsplit=1)
        op = fields[0]
        rest = fields[1] if len(fields) > 1 else ""
        base = WO.base_op(op)
        tgt = None
        if base in BRANCHES:
            tgt, rest = rest.strip(), ""
        p = IR.parse_line("\t" + op + " " + rest)
        size = len(encode(op, p["args"], p["mods"], 0)) * 4
        items.append((op, p["args"], p["mods"], tgt, pc, size))
        pc += size
    words = []
    for op, a, mods, tgt, at, size in items:
        rel = (labels[tgt] - (at + size)) // 4 if tgt is not None else 0
        words += encode(op, a, mods, rel)
    return struct.pack("<%dI" % len(words), *words), [it[0] for it in items]


def prog(text):
    code, ops = assemble(text)
    info = D.decode_bytes(code, wave32=False)
    insns = info["insns"]
    got = [WO.base_op(i["op"]) for i in insns]
    want = [WO.base_op(o) for o in ops]
    if info["invalid"] or got != want:
        raise AssertionError((got, want))
    return insns


def next_pc(ins):
    return ins["pc"] + len(ins["enc"]) // 2


def target(ins):
    return next_pc(ins) + 4 * next(x for x in ins["args"] if x["k"] == "imm")["v"]


def cfg(insns):
    leaders = {insns[0]["pc"]}
    for ins in insns:
        if WO.base_op(ins["op"]) in BRANCHES:
            leaders.add(target(ins))
            leaders.add(next_pc(ins))
    pcs = {i["pc"] for i in insns}
    starts = sorted(p for p in leaders if p in pcs)
    index = {p: n for n, p in enumerate(starts)}
    blocks = [[] for _ in starts]
    cur = -1
    for ins in insns:
        if ins["pc"] in index:
            cur = index[ins["pc"]]
        blocks[cur].append(ins)
    raw_edges = []
    for n, blk in enumerate(blocks):
        last = next((i for i in blk if WO.base_op(i["op"]) == "s_endpgm" or WO.base_op(i["op"]) in BRANCHES), None)
        fall = [n + 1] if n + 1 < len(blocks) else []
        if last is None:
            raw_edges.append(fall)
        elif WO.base_op(last["op"]) == "s_endpgm":
            raw_edges.append([])
        elif WO.base_op(last["op"]) == "s_branch":
            raw_edges.append([index[target(last)]])
        else:
            raw_edges.append([index[target(last)]] + fall)
    succ = [list(dict.fromkeys(e)) for e in raw_edges]
    return blocks, raw_edges, succ


class Unit:
    def __init__(self, text, insns=None):
        self.insns = prog(text) if insns is None else insns
        self.blocks, self.raw_edges, self.succ = cfg(self.insns)
        WO.mark_vcc_data_moves(self.blocks, self.succ)
        self.masks, self.mask_writes, self.either = LM.analyse(self.blocks, self.succ, include_either=True)

    def ins(self, op, nth=0):
        hits = [i for i in self.insns if WO.base_op(i["op"]) == op]
        return hits[nth]

    def block_of(self, ins):
        return next(n for n, b in enumerate(self.blocks) if any(x is ins for x in b))
