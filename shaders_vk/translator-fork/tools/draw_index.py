"""translator-fork: per-draw descriptor resolution (--draw-index, round 26).

Every image instruction reloads its T# (8 dwords) and S# (4 dwords) into SGPRs and the translation looks the words up
in the runtime's descriptor hash table. Where every word of the operand is the same for the whole draw (a function of
the user data, constants and memory read through them), the runtime can resolve the descriptor once per draw instead.

analyse(blocks, succ, stage, cs) runs a forward dataflow over the scalar registers: each SGPR (and vcc, m0, scc) holds
an expression of the draw's user data, or TOP. Joins keep a value only when every incoming path agrees, so loops and
lane-dependent values (v_readfirstlane, waterfall indices) end in TOP. sites(...) gives, per image instruction and
operand, the word expressions of its descriptor when none is TOP.

Expressions (hashable tuples):
  ("c", v)                      32-bit constant
  ("ud", k)                     push-constant user-data dword k
  ("cb", d, half)               half 0/1 of the 64-bit code base + d (s_getpc_b64)
  (op, a, b)                    32-bit add sub and or xor andn2 orn2 shl shr ashr mul bfe bfm minu maxu
  ("carry", a, b) / ("borrow", a, b)
  ("addc", a, b, c) / ("subb", a, b, c)
  ("ld", lo, hi, off, imm)      dword at console VA sext48(((hi << 32) | (lo & ~3)) + zext(off & ~3) + imm)
  ("bld", w0, w1, w2, off, imm) s_buffer_load dword: 0 when zext(off & ~3) + imm + 4 > limit, else the dword at
                                sext48(((w1 & 0xFFFF) << 32 | (w0 & ~3)) + zext(off & ~3) + imm)
program(expr) is the postfix form the runtime evaluates (d3d12_metal/src/metal_draw_index.h).
"""
import hashlib
import struct

ON = {"draw_index": False}
TOP = None
M32 = 0xFFFFFFFF
MAX_NODES = 96
MAX_SLOTS = 255
PAD = ("c", M32)

BIN = {"s_add_u32": "add", "s_add_i32": "add", "s_sub_u32": "sub", "s_sub_i32": "sub", "s_and_b32": "and",
       "s_or_b32": "or", "s_xor_b32": "xor", "s_andn2_b32": "andn2", "s_orn2_b32": "orn2", "s_lshl_b32": "shl",
       "s_lshr_b32": "shr", "s_ashr_i32": "ashr", "s_mul_i32": "mul", "s_bfe_u32": "bfe", "s_bfm_b32": "bfm",
       "s_min_u32": "minu", "s_max_u32": "maxu"}
LSHL_ADD = {"s_lshl1_add_u32": 1, "s_lshl2_add_u32": 2, "s_lshl3_add_u32": 3, "s_lshl4_add_u32": 4}
PAIR = {"s_and_b64": "and", "s_or_b64": "or", "s_xor_b64": "xor", "s_andn2_b64": "andn2", "s_orn2_b64": "orn2"}
SAMPLER_OPS = ("image_sample", "image_gather4", "image_get_lod")

OPC = {"c": 1, "ud": 2, "add": 3, "sub": 4, "and": 5, "or": 6, "xor": 7, "andn2": 8, "orn2": 9, "shl": 10, "shr": 11,
       "ashr": 12, "mul": 13, "bfe": 14, "bfm": 15, "minu": 16, "maxu": 17, "carry": 18, "borrow": 19, "addc": 20,
       "subb": 21, "ld": 22, "bld": 23, "cb": 24}


def add_arguments(ap):
    ap.add_argument("--draw-index", action="store_true",
                    help="translator-fork: descriptors whose words are draw-constant are read as a bindless index "
                         "from push words 36.. (the runtime resolves them per draw; 0xFFFFFFFF or a layout-hash "
                         "mismatch falls back to the hash lookup); see tools/draw_index.py")


def configure(a):
    ON["draw_index"] = bool(getattr(a, "draw_index", False))


def base_op(op):
    for suf in ("_e32", "_e64", "_sdwa", "_dpp"):
        if op.endswith(suf):
            return op[: -len(suf)]
    return op


def _nodes(e, cap=MAX_NODES):
    n, stack = 0, [e]
    while stack:
        x = stack.pop()
        n += 1
        if n > cap:
            return n
        if x[0] in ("c", "ud", "cb"):
            continue
        stack.extend(y for y in x[1:] if isinstance(y, tuple))
    return n


def _fold(op, a, b):
    if op == "add":
        return (a + b) & M32
    if op == "sub":
        return (a - b) & M32
    if op == "and":
        return a & b
    if op == "or":
        return a | b
    if op == "xor":
        return a ^ b
    if op == "andn2":
        return a & ~b & M32
    if op == "orn2":
        return (a | ~b) & M32
    if op == "shl":
        return (a << (b & 31)) & M32
    if op == "shr":
        return a >> (b & 31)
    if op == "ashr":
        return ((a - (1 << 32) if a & 0x80000000 else a) >> (b & 31)) & M32
    if op == "mul":
        return (a * b) & M32
    if op == "bfe":
        off, width = b & 31, min((b >> 16) & 0x7F, 32 - (b & 31))
        return (a >> off) & ((1 << width) - 1)
    if op == "bfm":
        return (((1 << (a & 31)) - 1) << (b & 31)) & M32
    if op == "minu":
        return min(a, b)
    if op == "maxu":
        return max(a, b)
    if op == "carry":
        return (a + b) >> 32
    if op == "borrow":
        return 1 if a < b else 0
    raise KeyError(op)


def mk(op, *xs):
    if any(x is TOP for x in xs):
        return TOP
    if op in OPC and op not in ("addc", "subb", "ld", "bld") and len(xs) == 2 and xs[0][0] == "c" and xs[1][0] == "c":
        return ("c", _fold(op, xs[0][1], xs[1][1]))
    if op == "add" and xs[1] == ("c", 0):
        return xs[0]
    if op == "add" and xs[0] == ("c", 0):
        return xs[1]
    if op in ("addc", "subb") and all(x[0] == "c" for x in xs):
        v = xs[0][1] + xs[2][1] + xs[1][1] if op == "addc" else xs[0][1] - xs[1][1] - xs[2][1]
        return ("c", v & M32)
    if op == "addc" and xs[2] == ("c", 0):
        return mk("add", xs[0], xs[1])
    e = (op,) + xs
    return e if _nodes(e) <= MAX_NODES else TOP


class Analysis:
    def __init__(self, stage, cs=None, user_dword=None, lane_masks=None, wave64=True):
        self.stage, self.cs = stage, cs
        self.lane_masks, self.wave64 = lane_masks or {}, wave64
        self.user_dword = user_dword or (lambda st, i: i)
        self.sites = {}
        self.image_ops = 0

    def entry(self):
        st = {}
        for i in range(32):
            src = self.user_dword(self.stage, i)
            st[i] = ("c", 0) if src is None else ("ud", src)
        if self.stage in ("ms", "gs"):
            st[3] = TOP
        if self.cs:
            u = self.cs["user"]
            for k in range(len(self.cs["tgid"]) + (1 if self.cs.get("tg_size") else 0)):
                st[u + k] = TOP
        for r in ("vcc_lo", "vcc_hi", "m0", "scc"):
            st[r] = TOP
        return st

    @staticmethod
    def get(st, r):
        if r in st:
            return st[r]
        return ("c", 0) if isinstance(r, int) and 32 <= r < 128 else TOP

    def val(self, st, x):
        if x.get("abs") or x.get("neg") or x.get("sext") or "sdwa_sel" in x:
            return TOP
        k = x.get("k")
        if k == "imm":
            return ("c", x["v"] & M32)
        if k == "fimm":
            try:
                return ("c", struct.unpack("<I", struct.pack("<f", x["v"]))[0])
            except OverflowError:
                return TOP
        if k == "sgpr" and x.get("n", 1) == 1:
            return self.get(st, x["r"])
        if k == "special":
            t = x.get("t")
            if t == "null":
                return ("c", 0)
            if t in ("vcc_lo", "vcc_hi", "m0"):
                return st.get(t, TOP)
        return TOP

    @staticmethod
    def slots(x, n):
        k = x.get("k")
        if k == "sgpr" and x.get("n", 1) >= n:
            return list(range(x["r"], x["r"] + n))
        if k == "slist" and len(x["r"]) >= n:
            return list(x["r"][:n])
        if k == "special" and x.get("t") == "vcc" and n == 2:
            return ["vcc_lo", "vcc_hi"]
        return None

    @staticmethod
    def kill_all(st):
        for r in list(st):
            st[r] = TOP
        for r in range(128):
            st[r] = TOP

    def writes(self, ins):
        import shader_meta
        _, w = shader_meta._split_operands(ins)
        a = ins["args"]
        out = list(w)
        if a:
            for x in a[:2]:
                if x.get("k") == "special" and x.get("t") in ("vcc", "vcc_lo", "vcc_hi", "m0"):
                    out += ["vcc_lo", "vcc_hi"] if x["t"] == "vcc" else [x["t"]]
                if x.get("k") == "slist":
                    out += [r for r in x["r"] if not isinstance(r, int)]
        return out

    def step(self, st, ins, record):
        op = base_op(ins["op"])
        a = ins["args"]
        if op.startswith("image_") and record:
            self.image_ops += 1
            for ai, n in ((2, 8), (3, 4)):
                if ai >= len(a) or (ai == 3 and not op.startswith(SAMPLER_OPS)):
                    continue
                sl = self.slots(a[ai], n)
                if sl is None:
                    continue
                words = [self.get(st, s) if isinstance(s, int) else st.get(s, TOP) for s in sl]
                masks = self.lane_masks.get(id(ins), ())
                if any(w is TOP for w in words) or any(s in masks for s in sl):
                    self.sites[(id(ins), ai)] = TOP
                else:
                    self.sites[(id(ins), ai)] = tuple(words) + (PAD,) * (8 - n)
        if op.startswith(("s_movrel", "s_setpc", "s_swappc", "s_call", "s_rfe")):
            self.kill_all(st)
            return
        if not a:
            return
        self.lane_spills(st, op, a)
        new = self.model(st, ins, op, a)
        if new is None:
            for r in self.writes(ins):
                st[r] = TOP
            if not op.startswith("s_"):
                st["vcc_lo"] = st["vcc_hi"] = TOP
            st["scc"] = TOP
            return
        for r in self.writes(ins):
            st[r] = TOP
        st["scc"] = TOP
        st.update(new)

    @staticmethod
    def lane_spills(st, op, a):
        """SGPR spills into VGPR lanes (v_writelane / v_readlane): ("vl", vgpr, lane) holds the spilled value until
        anything but a v_writelane of another lane writes that VGPR."""
        d = a[0]
        if op == "v_writelane_b32" and d.get("k") == "vgpr" and len(a) >= 3 and a[2].get("k") == "imm":
            return
        if op.startswith(("v_movreld", "v_movrelsd")) or d.get("k") == "vlist":
            regs = None
        elif d.get("k") == "vgpr":
            regs = set(range(d["r"], d["r"] + d.get("n", 1)))
            if op.startswith("v_swap") and len(a) > 1 and a[1].get("k") == "vgpr":
                regs |= set(range(a[1]["r"], a[1]["r"] + a[1].get("n", 1)))
        else:
            return
        dead = [k for k in st if isinstance(k, tuple) and (regs is None or k[1] in regs)]
        for k in dead:
            del st[k]

    def model(self, st, ins, op, a):
        d = a[0]
        if op == "v_writelane_b32" and d.get("k") == "vgpr" and len(a) >= 3 and a[2].get("k") == "imm":
            return {("vl", d["r"], a[2]["v"]): self.val(st, a[1])}
        if op == "v_readlane_b32" and d.get("k") == "sgpr" and d.get("n", 1) == 1 and a[1].get("k") == "vgpr" \
                and a[1].get("n", 1) == 1 and len(a) >= 3 and a[2].get("k") == "imm":
            return {d["r"]: st.get(("vl", a[1]["r"], a[2]["v"]), TOP)}
        dk = d.get("k")
        one = dk == "sgpr" and d.get("n", 1) == 1
        if op == "s_mov_b32" and one:
            return {d["r"]: self.val(st, a[1])}
        if op == "s_movk_i32" and one and a[1].get("k") == "imm":
            v = a[1]["v"] & 0xFFFF
            return {d["r"]: ("c", (v - 0x10000 if v & 0x8000 else v) & M32)}
        if op == "s_mov_b64" and dk == "sgpr" and d.get("n") == 2:
            s = a[1]
            if s.get("k") == "sgpr" and s.get("n") == 2:
                return {d["r"]: self.get(st, s["r"]), d["r"] + 1: self.get(st, s["r"] + 1)}
            if s.get("k") == "imm" and not s.get("neg") and not s.get("abs"):
                v = s["v"] & 0xFFFFFFFFFFFFFFFF
                return {d["r"]: ("c", v & M32), d["r"] + 1: ("c", v >> 32)}
            return None
        if op in BIN and one and len(a) >= 3:
            x, y = self.val(st, a[1]), self.val(st, a[2])
            out = {d["r"]: mk(BIN[op], x, y)}
            if op == "s_add_u32":
                out["scc"] = mk("carry", x, y)
            elif op == "s_sub_u32":
                out["scc"] = mk("borrow", x, y)
            return out
        if op in ("s_addc_u32", "s_subb_u32") and one and len(a) >= 3:
            x, y, c = self.val(st, a[1]), self.val(st, a[2]), st.get("scc", TOP)
            return {d["r"]: mk("addc" if op == "s_addc_u32" else "subb", x, y, c)}
        if op in LSHL_ADD and one and len(a) >= 3:
            x, y = self.val(st, a[1]), self.val(st, a[2])
            return {d["r"]: mk("add", mk("shl", x, ("c", LSHL_ADD[op])), y)}
        if op in ("s_addk_i32", "s_mulk_i32") and one and a[1].get("k") == "imm":
            v = a[1]["v"] & 0xFFFF
            v = ("c", (v - 0x10000 if v & 0x8000 else v) & M32)
            return {d["r"]: mk("add" if op == "s_addk_i32" else "mul", self.get(st, d["r"]), v)}
        if op in PAIR and dk == "sgpr" and d.get("n") == 2 and len(a) >= 3:
            halves = []
            for x in (a[1], a[2]):
                if x.get("k") == "sgpr" and x.get("n") == 2:
                    halves.append((self.get(st, x["r"]), self.get(st, x["r"] + 1)))
                elif x.get("k") == "imm" and not x.get("neg") and not x.get("abs") and -16 <= x["v"] <= 64:
                    v = x["v"] & 0xFFFFFFFFFFFFFFFF
                    halves.append((("c", v & M32), ("c", v >> 32)))
                else:
                    return None
            return {d["r"]: mk(PAIR[op], halves[0][0], halves[1][0]),
                    d["r"] + 1: mk(PAIR[op], halves[0][1], halves[1][1])}
        if op in ("s_brev_b32", "s_not_b32") and one:
            x = self.val(st, a[1])
            if op == "s_not_b32":
                return {d["r"]: mk("xor", x, ("c", M32))}
            return {d["r"]: ("c", int(f"{x[1]:032b}"[::-1], 2)) if x is not TOP and x[0] == "c" else TOP}
        if op == "s_bfm_b64" and not self.wave64 and dk == "sgpr" and d.get("n") == 2 and len(a) >= 3:
            x, y = self.val(st, a[1]), self.val(st, a[2])
            if x is TOP or y is TOP or x[0] != "c" or y[0] != "c":
                return None
            v = (((1 << (x[1] & 63)) - 1) << (y[1] & 63)) & 0xFFFFFFFFFFFFFFFF
            return {d["r"]: ("c", v & M32), d["r"] + 1: ("c", v >> 32)}
        if op == "s_cselect_b32" and one and len(a) >= 3:
            x, y = self.val(st, a[1]), self.val(st, a[2])
            return {d["r"]: x if x is not TOP and x == y else TOP}
        if op == "s_getpc_b64" and dk == "sgpr" and d.get("n") == 2 and ins.get("enc"):
            nxt = ins["pc"] + len(ins["enc"]) // 2
            return {d["r"]: ("cb", nxt, 0), d["r"] + 1: ("cb", nxt, 1)}
        if op.startswith(("s_load_dword", "s_buffer_load_dword")):
            return self.load(st, ins, op, a)
        return None

    def load(self, st, ins, op, a):
        n = 1 if op.endswith("dword") else int(op.rsplit("x", 1)[1])
        d = a[0]
        dst = self.slots(d, n) if n > 1 or d.get("k") == "sgpr" else None
        if dst is None or not all(isinstance(r, int) for r in dst):
            return None
        sbuf = op.startswith("s_buffer")
        base = self.slots(a[1], 4 if sbuf else 2)
        if base is None:
            return {r: TOP for r in dst}
        bw = [self.get(st, s) if isinstance(s, int) else st.get(s, TOP) for s in base]
        off = a[2] if len(a) > 2 else {"k": "imm", "v": 0}
        inst = [m.split(":", 1)[1] for m in ins.get("mods", ()) if m.startswith("offset:")]
        if len(a) > 3 or len(inst) > 1 or (inst and off.get("k") == "imm"):
            return {r: TOP for r in dst}
        imm = 0
        if inst:
            try:
                imm = int(inst[0], 0)
            except ValueError:
                return {r: TOP for r in dst}
        if off.get("k") == "imm":
            imm, offr = off["v"], ("c", 0)
        else:
            offr = self.val(st, off)
        if sbuf:
            imm &= M32
        else:
            imm = ((imm & 0x1FFFFF) ^ 0x100000) - 0x100000
        imm &= ~3
        out = {}
        for i, r in enumerate(dst):
            if sbuf:
                out[r] = mk("bld", bw[0], bw[1], bw[2], offr, ("c", (imm + 4 * i) & 0xFFFFFFFFFFFFFFFF))
            else:
                out[r] = mk("ld", bw[0], bw[1], offr, ("c", (imm + 4 * i) & 0xFFFFFFFFFFFFFFFF))
        return out

    def run(self, blocks, succ):
        from collections import deque
        nb = len(blocks)
        ins_state = [None] * nb
        ins_state[0] = self.entry()
        work, queued = deque([0]), {0}
        while work:
            b = work.popleft()
            queued.discard(b)
            st = dict(ins_state[b])
            for ins in blocks[b]:
                self.step(st, ins, False)
            for s in succ[b]:
                new = dict(st) if ins_state[s] is None else self.join(ins_state[s], st)
                if new != ins_state[s]:
                    ins_state[s] = new
                    if s not in queued:
                        work.append(s)
                        queued.add(s)
        for b in range(nb):
            if ins_state[b] is None:
                continue
            st = dict(ins_state[b])
            for ins in blocks[b]:
                self.step(st, ins, True)
        return self.sites

    @staticmethod
    def join(x, y):
        out = {}
        for r in set(x) | set(y):
            u, v = Analysis.get(x, r), Analysis.get(y, r)
            out[r] = u if u == v else TOP
        return out


def analyse(blocks, succ, stage, cs=None, user_dword=None, lane_masks=None, wave64=True):
    an = Analysis(stage, cs, user_dword, lane_masks, wave64)
    sites = an.run(blocks, succ)
    return {"sites": sites, "image_ops": an.image_ops}


def uses(e, kinds):
    stack = [e]
    while stack:
        x = stack.pop()
        if x[0] in kinds:
            return True
        if x[0] not in ("c", "ud", "cb"):
            stack.extend(y for y in x[1:] if isinstance(y, tuple))
    return False


def site_class(words):
    """cb: some word needs constant-buffer data (an s_buffer_load result); mem: a word's address went through memory
    (a table pointer read from memory); ud: addresses from user data and constants only; pc: code-relative."""
    addr_mem = False
    for w in words:
        if uses(w, ("bld",)):
            return "cb"
        if w[0] == "ld" and any(uses(x, ("ld",)) for x in w[1:]):
            addr_mem = True
    if addr_mem:
        return "mem"
    if any(uses(w, ("cb",)) for w in words):
        return "pc"
    return "ud"


def program(e, out=None):
    out = [] if out is None else out
    k = e[0]
    if k == "c":
        out += [OPC["c"], e[1] & M32]
    elif k == "ud":
        out += [OPC["ud"], e[1]]
    elif k == "cb":
        out += [OPC["cb"], e[1] & M32, e[2]]
    elif k in ("ld", "bld"):
        for x in e[1:-1]:
            program(x, out)
        v = e[-1][1]
        out += [OPC[k], v & M32, (v >> 32) & M32]
    else:
        for x in e[1:]:
            program(x, out)
        out.append(OPC[k])
    return out


def block_form(words, n):
    """(lo, hi, off, imm) when word i is the dword at one s_load address + 4*i for every i < n (one 32-byte read)."""
    w0 = words[0]
    if w0[0] != "ld":
        return None
    for i in range(1, n):
        w = words[i]
        if w[0] != "ld" or w[1:4] != w0[1:4] or w[4][1] != (w0[4][1] + 4 * i) & 0xFFFFFFFFFFFFFFFF:
            return None
    return w0[1], w0[2], w0[3], w0[4][1]


def slot_text(words):
    """Runtime form of one slot: `n` words, either `B lo|hi|off imm` (one contiguous read) or one program a word."""
    n = 4 if list(words[4:]) == [PAD] * 4 else 8
    bf = block_form(words, n)
    if bf is not None:
        lo, hi, off, imm = bf
        progs = [" ".join(str(t) for t in program(x)) for x in (lo, hi, off)]
        return "%d B %d %d|%s" % (n, imm & M32, (imm >> 32) & M32, "|".join(progs))
    return "%d W %s" % (n, "|".join(" ".join(str(t) for t in program(w)) for w in words[:n]))


def layout_hash(name, slot_texts):
    h = hashlib.sha256(("drawidx 1\n" + "\n".join(slot_texts)).encode()).digest()
    v = int.from_bytes(h[:4], "little")
    return v if v not in (0, M32) else 0x5EED0001
