import os
import random
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness
import rdna2_decode as D
import shader_ir

PREFIX = {
    "SOP2": (0b10, 30), "SOP1": (0b101111101, 23), "SOPC": (0b101111110, 23), "SOPK": (0b1011, 28),
    "VOP1": (0b0111111, 25), "VOP2": (0b0, 31), "VOPC": (0b0111110, 25), "VOP3": (0b110101, 26),
    "VOP3P": (0b110011000, 23),
}
OPF = {"SOP2": (23, 0x7F), "SOP1": (8, 0xFF), "SOPC": (16, 0x7F), "SOPK": (23, 0x1F), "VOP1": (9, 0xFF),
       "VOP2": (25, 0x3F), "VOPC": (17, 0xFF), "VOP3": (16, 0x3FF), "VOP3P": (16, 0x7F)}


def norm(a):
    out = []
    for x in a:
        x = {k: v for k, v in x.items()
             if v is not False and v is not None and k not in ("f64_literal", "literal_hex_digits")}
        if x.get("k") == "imm":
            x["v"] &= 0xFFFFFFFF
        out.append(x)
    return out


def word(rng, enc):
    table = getattr(harness.T, enc)
    opc = rng.choice(list(table))
    p, sh = PREFIX[enc]
    f, m = OPF[enc]
    w0 = rng.getrandbits(32) & ((1 << sh) - 1)
    w0 &= ~(m << f)
    w0 |= (p << sh) | ((opc & m) << f)
    if enc == "VOP3":
        w0 = (p << sh) | (opc << 16) | (rng.getrandbits(16))
    words = [w0, rng.getrandbits(32), rng.getrandbits(32)]
    return words, table[opc][0]


def main(n):
    rng = random.Random(9)
    diffs = {}
    total = 0
    for enc in PREFIX:
        for _ in range(n):
            words, name = word(rng, enc)
            code = struct.pack("<3I", *words)
            d = D.decode_bytes(code)["insns"]
            if not d or d[0]["pc"] != 0:
                continue
            ins = d[0]
            text = D.format_insn(ins)
            p = shader_ir.parse_line(text)
            total += 1
            if any(x.get("k") in ("raw", "ttmp", "slist") for x in ins["args"]) or \
                    any("dpp_ctrl:" in m for m in ins["mods"]) or \
                    any(x.get("k") == "interp" and x["t"] not in ("p0", "p10", "p20") for x in ins["args"]):
                continue
            a, b = norm(ins["args"]), norm(p["args"])
            if p["op"] != ins["op"] or a != b or sorted(p["mods"]) != sorted(ins["mods"]):
                key = (enc, ins["op"])
                diffs.setdefault(key, (text.split(";")[0].strip(), ins["args"], p["args"], ins["mods"], p["mods"]))
    return diffs, total


if __name__ == "__main__":
    diffs, total = main(int(sys.argv[1]) if len(sys.argv) > 1 else 400)
    for k, v in sorted(diffs.items())[:40]:
        print(k, v[0])
        print("   dict:", v[1], v[3])
        print("   text:", v[2], v[4])
    print(total, "decoded,", len(diffs), "ops whose dict and text forms differ")
    sys.exit(1 if diffs else 0)
