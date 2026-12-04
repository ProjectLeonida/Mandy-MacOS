M = 0xFFFFFFFF


def sx(x, w):
    x &= (1 << w) - 1
    return x - (1 << w) if x >> (w - 1) else x


def u(x):
    return x & M


def mask(b):
    return M if b else 0


def bfe_u(x, o, w):
    return (x >> o) & ((1 << w) - 1) if w else 0


def bfe_i(x, o, w):
    return u(sx(bfe_u(x, o, w), w)) if w else 0


def clz(x):
    return 32 - x.bit_length()


def ctz(x):
    return (x & -x).bit_length() - 1


def i24(x):
    return sx(x, 24)


def sat_i32(x):
    return u(max(-(1 << 31), min((1 << 31) - 1, x)))


def sat_u32(x):
    return max(0, min(M, x))


VOP2 = {
    "v_add_nc_u32": lambda a, b: {"d": u(a + b)},
    "v_sub_nc_u32": lambda a, b: {"d": u(a - b)},
    "v_subrev_nc_u32": lambda a, b: {"d": u(b - a)},
    "v_mul_i32_i24": lambda a, b: {"d": u(i24(a) * i24(b))},
    "v_mul_hi_i32_i24": lambda a, b: {"d": u((i24(a) * i24(b)) >> 32)},
    "v_mul_u32_u24": lambda a, b: {"d": u((a & 0xFFFFFF) * (b & 0xFFFFFF))},
    "v_mul_hi_u32_u24": lambda a, b: {"d": u(((a & 0xFFFFFF) * (b & 0xFFFFFF)) >> 32)},
    "v_min_i32": lambda a, b: {"d": a if sx(a, 32) < sx(b, 32) else b},
    "v_max_i32": lambda a, b: {"d": a if sx(a, 32) > sx(b, 32) else b},
    "v_min_u32": lambda a, b: {"d": min(a, b)},
    "v_max_u32": lambda a, b: {"d": max(a, b)},
    "v_lshrrev_b32": lambda a, b: {"d": b >> (a & 31)},
    "v_ashrrev_i32": lambda a, b: {"d": u(sx(b, 32) >> (a & 31))},
    "v_lshlrev_b32": lambda a, b: {"d": u(b << (a & 31))},
    "v_and_b32": lambda a, b: {"d": a & b},
    "v_or_b32": lambda a, b: {"d": a | b},
    "v_xor_b32": lambda a, b: {"d": a ^ b},
    "v_xnor_b32": lambda a, b: {"d": u(~(a ^ b))},
}

VOP2_CI = {
    "v_add_co_ci_u32": lambda a, b, c: (u(a + b + c), (a + b + c) >> 32),
    "v_sub_co_ci_u32": lambda a, b, c: (u(a - b - c), int(b + c > a)),
    "v_subrev_co_ci_u32": lambda a, b, c: (u(b - a - c), int(a + c > b)),
}

VOP3B = {
    "v_add_co_u32": lambda a, b: (u(a + b), (a + b) >> 32),
    "v_sub_co_u32": lambda a, b: (u(a - b), int(b > a)),
    "v_subrev_co_u32": lambda a, b: (u(b - a), int(a > b)),
}

VOP1 = {
    "v_not_b32": lambda a: {"d": u(~a)},
    "v_bfrev_b32": lambda a: {"d": int(format(a, "032b")[::-1], 2)},
    "v_ffbh_u32": lambda a: {"d": clz(a) if a else M},
    "v_ffbl_b32": lambda a: {"d": ctz(a) if a else M},
    "v_ffbh_i32": lambda a: {"d": clz(a if not a >> 31 else u(~a)) if a not in (0, M) else M},
    "v_cvt_f32_ubyte0": None,
}

VOP3 = {
    "v_bfe_u32": lambda a, b, c: {"d": bfe_u(a, b & 31, c & 31)},
    "v_bfe_i32": lambda a, b, c: {"d": bfe_i(a, b & 31, c & 31) if (b & 31) + (c & 31) <= 32 else "skip"},
    "v_bfi_b32": lambda a, b, c: {"d": (a & b) | (u(~a) & c)},
    "v_alignbit_b32": lambda a, b, c: {"d": u(((a << 32) | b) >> (c & 31))},
    "v_alignbyte_b32": lambda a, b, c: {"d": u(((a << 32) | b) >> (8 * (c & 3)))},
    "v_mad_u32_u24": lambda a, b, c: {"d": u((a & 0xFFFFFF) * (b & 0xFFFFFF) + c)},
    "v_mad_i32_i24": lambda a, b, c: {"d": u(i24(a) * i24(b) + sx(c, 32))},
    "v_mul_lo_u32": lambda a, b, c: {"d": u(a * b)},
    "v_mul_hi_u32": lambda a, b, c: {"d": (a * b) >> 32},
    "v_mul_hi_i32": lambda a, b, c: {"d": u((sx(a, 32) * sx(b, 32)) >> 32)},
    "v_lshl_add_u32": lambda a, b, c: {"d": u((a << (b & 31)) + c)},
    "v_add_lshl_u32": lambda a, b, c: {"d": u(u(a + b) << (c & 31))},
    "v_lshl_or_b32": lambda a, b, c: {"d": u(a << (b & 31)) | c},
    "v_and_or_b32": lambda a, b, c: {"d": (a & b) | c},
    "v_or3_b32": lambda a, b, c: {"d": a | b | c},
    "v_xor3_b32": lambda a, b, c: {"d": a ^ b ^ c},
    "v_xad_u32": lambda a, b, c: {"d": u((a ^ b) + c)},
    "v_add3_u32": lambda a, b, c: {"d": u(a + b + c)},
    "v_bcnt_u32_b32": lambda a, b, c: {"d": u(bin(a).count("1") + b)},
    "v_bfm_b32": lambda a, b, c: {"d": u(((1 << (a & 31)) - 1) << (b & 31))},
    "v_min3_i32": lambda a, b, c: {"d": u(min(sx(a, 32), sx(b, 32), sx(c, 32)))},
    "v_max3_i32": lambda a, b, c: {"d": u(max(sx(a, 32), sx(b, 32), sx(c, 32)))},
    "v_med3_i32": lambda a, b, c: {"d": u(sorted([sx(a, 32), sx(b, 32), sx(c, 32)])[1])},
    "v_min3_u32": lambda a, b, c: {"d": min(a, b, c)},
    "v_max3_u32": lambda a, b, c: {"d": max(a, b, c)},
    "v_med3_u32": lambda a, b, c: {"d": sorted([a, b, c])[1]},
    "v_sad_u32": lambda a, b, c: {"d": u(abs(a - b) + c)},
    "v_sad_u8": lambda a, b, c: {"d": u(sum(abs(((a >> s) & 255) - ((b >> s) & 255)) for s in (0, 8, 16, 24)) + c)},
    "v_sad_hi_u8": lambda a, b, c: {"d": u((sum(abs(((a >> s) & 255) - ((b >> s) & 255))
                                               for s in (0, 8, 16, 24)) << 16) + c)},
    "v_sad_u16": lambda a, b, c: {"d": u(sum(abs(((a >> s) & 0xFFFF) - ((b >> s) & 0xFFFF)) for s in (0, 16)) + c)},
    "v_msad_u8": lambda a, b, c: {"d": u(sum(abs(((a >> s) & 255) - ((b >> s) & 255)) for s in (0, 8, 16, 24)
                                             if (b >> s) & 255) + c)},
    "v_perm_b32": None,
    "v_cvt_pk_u16_u32": lambda a, b, c: {"d": min(a, 0xFFFF) | (min(b, 0xFFFF) << 16)},
    "v_cvt_pk_i16_i32": lambda a, b, c: {"d": (max(-32768, min(32767, sx(a, 32))) & 0xFFFF) |
                                         ((max(-32768, min(32767, sx(b, 32))) & 0xFFFF) << 16)},
    "v_add_nc_i32": lambda a, b, c: {"d": u(a + b)},
    "v_sub_nc_i32": lambda a, b, c: {"d": u(a - b)},
    "v_lshlrev_b64": None,
}

VOP3_CLAMP = {
    "v_add_nc_i32": lambda a, b: sat_i32(sx(a, 32) + sx(b, 32)),
    "v_sub_nc_i32": lambda a, b: sat_i32(sx(a, 32) - sx(b, 32)),
    "v_add_nc_u32": lambda a, b: sat_u32(a + b),
    "v_sub_nc_u32": lambda a, b: sat_u32(a - b),
    "v_subrev_nc_u32": lambda a, b: sat_u32(b - a),
}


def perm_byte(a, b, sel):
    data = (a << 32) | b
    if sel >= 13:
        return 0xFF
    if sel == 12:
        return 0
    if sel < 8:
        return (data >> (8 * sel)) & 255
    sign_src = {8: 15, 9: 31, 10: 47, 11: 63}[sel]
    return 0xFF if (data >> sign_src) & 1 else 0


def v_perm(a, b, c):
    r = 0
    for i in range(4):
        r |= perm_byte(a, b, (c >> (8 * i)) & 255) << (8 * i)
    return {"d": r}


VOP3["v_perm_b32"] = v_perm


def bitcount(x):
    return bin(x).count("1")


SOP2 = {
    "s_add_u32": lambda a, b, c: (u(a + b), int(a + b > M)),
    "s_sub_u32": lambda a, b, c: (u(a - b), int(b > a)),
    "s_add_i32": lambda a, b, c: (u(a + b), int(not -(1 << 31) <= sx(a, 32) + sx(b, 32) < 1 << 31)),
    "s_sub_i32": lambda a, b, c: (u(a - b), int(not -(1 << 31) <= sx(a, 32) - sx(b, 32) < 1 << 31)),
    "s_addc_u32": lambda a, b, c: (u(a + b + c), int(a + b + c > M)),
    "s_subb_u32": lambda a, b, c: (u(a - b - c), int(b + c > a)),
    "s_min_i32": lambda a, b, c: (a if sx(a, 32) < sx(b, 32) else b, int(sx(a, 32) < sx(b, 32))),
    "s_min_u32": lambda a, b, c: (min(a, b), int(a < b)),
    "s_max_i32": lambda a, b, c: (a if sx(a, 32) > sx(b, 32) else b, int(sx(a, 32) > sx(b, 32))),
    "s_max_u32": lambda a, b, c: (max(a, b), int(a > b)),
    "s_cselect_b32": lambda a, b, c: (a if c else b, c),
    "s_and_b32": lambda a, b, c: (a & b, int(a & b != 0)),
    "s_or_b32": lambda a, b, c: (a | b, int(a | b != 0)),
    "s_xor_b32": lambda a, b, c: (a ^ b, int(a ^ b != 0)),
    "s_andn2_b32": lambda a, b, c: (a & u(~b), int(a & u(~b) != 0)),
    "s_orn2_b32": lambda a, b, c: (a | u(~b), int(a | u(~b) != 0)),
    "s_nand_b32": lambda a, b, c: (u(~(a & b)), int(u(~(a & b)) != 0)),
    "s_nor_b32": lambda a, b, c: (u(~(a | b)), int(u(~(a | b)) != 0)),
    "s_xnor_b32": lambda a, b, c: (u(~(a ^ b)), int(u(~(a ^ b)) != 0)),
    "s_lshl_b32": lambda a, b, c: (u(a << (b & 31)), int(u(a << (b & 31)) != 0)),
    "s_lshr_b32": lambda a, b, c: (a >> (b & 31), int(a >> (b & 31) != 0)),
    "s_ashr_i32": lambda a, b, c: (u(sx(a, 32) >> (b & 31)), int(u(sx(a, 32) >> (b & 31)) != 0)),
    "s_bfm_b32": lambda a, b, c: (u(((1 << (a & 31)) - 1) << (b & 31)), None),
    "s_mul_i32": lambda a, b, c: (u(a * b), None),
    "s_mul_hi_u32": lambda a, b, c: ((a * b) >> 32, None),
    "s_mul_hi_i32": lambda a, b, c: (u((sx(a, 32) * sx(b, 32)) >> 32), None),
    "s_bfe_u32": lambda a, b, c: (bfe_u(a, b & 31, (b >> 16) & 127) if ((b >> 16) & 127) + (b & 31) <= 32 else "skip",
                                  "nz"),
    "s_bfe_i32": lambda a, b, c: (bfe_i(a, b & 31, (b >> 16) & 127) if ((b >> 16) & 127) + (b & 31) <= 32 else "skip",
                                  "nz"),
    "s_absdiff_i32": lambda a, b, c: (u(abs(sx(a - b, 32))), int(a != b)),
    "s_lshl1_add_u32": lambda a, b, c: (u((a << 1) + b), int(u(a << 1) + b > M) if not a >> 31 else "skip"),
    "s_lshl2_add_u32": lambda a, b, c: (u((a << 2) + b), int(u(a << 2) + b > M) if not a >> 30 else "skip"),
    "s_lshl3_add_u32": lambda a, b, c: (u((a << 3) + b), int(u(a << 3) + b > M) if not a >> 29 else "skip"),
    "s_lshl4_add_u32": lambda a, b, c: (u((a << 4) + b), int(u(a << 4) + b > M) if not a >> 28 else "skip"),
    "s_pack_ll_b32_b16": lambda a, b, c: ((a & 0xFFFF) | ((b & 0xFFFF) << 16), None),
    "s_pack_lh_b32_b16": lambda a, b, c: ((a & 0xFFFF) | (b & 0xFFFF0000), None),
    "s_pack_hh_b32_b16": lambda a, b, c: ((a >> 16) | (b & 0xFFFF0000), None),
}

SOP1 = {
    "s_mov_b32": lambda a, c: (a, None),
    "s_not_b32": lambda a, c: (u(~a), int(a != M)),
    "s_brev_b32": lambda a, c: (int(format(a, "032b")[::-1], 2), None),
    "s_bcnt0_i32_b32": lambda a, c: (32 - bitcount(a), int(a != M)),
    "s_bcnt1_i32_b32": lambda a, c: (bitcount(a), int(a != 0)),
    "s_ff0_i32_b32": lambda a, c: (ctz(u(~a)) if a != M else M, None),
    "s_ff1_i32_b32": lambda a, c: (ctz(a) if a else M, None),
    "s_flbit_i32_b32": lambda a, c: (clz(a) if a else M, None),
    "s_flbit_i32": lambda a, c: (clz(a if not a >> 31 else u(~a)) if a not in (0, M) else M, None),
    "s_sext_i32_i8": lambda a, c: (u(sx(a, 8)), None),
    "s_sext_i32_i16": lambda a, c: (u(sx(a, 16)), None),
    "s_abs_i32": lambda a, c: (u(abs(sx(a, 32))), int(a != 0)),
}

SOPC = {
    "s_cmp_eq_i32": lambda a, b: a == b,
    "s_cmp_lg_i32": lambda a, b: a != b,
    "s_cmp_gt_i32": lambda a, b: sx(a, 32) > sx(b, 32),
    "s_cmp_ge_i32": lambda a, b: sx(a, 32) >= sx(b, 32),
    "s_cmp_lt_i32": lambda a, b: sx(a, 32) < sx(b, 32),
    "s_cmp_le_i32": lambda a, b: sx(a, 32) <= sx(b, 32),
    "s_cmp_eq_u32": lambda a, b: a == b,
    "s_cmp_lg_u32": lambda a, b: a != b,
    "s_cmp_gt_u32": lambda a, b: a > b,
    "s_cmp_ge_u32": lambda a, b: a >= b,
    "s_cmp_lt_u32": lambda a, b: a < b,
    "s_cmp_le_u32": lambda a, b: a <= b,
    "s_bitcmp0_b32": lambda a, b: not (a >> (b & 31)) & 1,
    "s_bitcmp1_b32": lambda a, b: bool((a >> (b & 31)) & 1),
}

VOPC_I = {}
for t, cv in (("i32", lambda x: sx(x, 32)), ("u32", lambda x: x)):
    for nm, f in (("lt", lambda a, b: a < b), ("eq", lambda a, b: a == b), ("le", lambda a, b: a <= b),
                  ("gt", lambda a, b: a > b), ("ne", lambda a, b: a != b), ("ge", lambda a, b: a >= b),
                  ("f", lambda a, b: False), ("t", lambda a, b: True)):
        VOPC_I[f"v_cmp_{nm}_{t}"] = (lambda f, cv: lambda a, b: f(cv(a), cv(b)))(f, cv)
