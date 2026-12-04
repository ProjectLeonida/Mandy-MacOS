import unittest

import asm

LINES = """
s_mov_b64 s[4:5], exec
s_mov_b32 s6, 0x12345
s_and_b64 s[8:9], s[4:5], vcc
s_and_saveexec_b64 s[10:11], vcc
s_andn2_wrexec_b64 s[10:11], s[10:11]
s_cselect_b64 s[12:13], exec, 0
s_cmp_eq_u32 s3, 7
s_movk_i32 s20, -5
s_add_u32 s1, s2, s3
s_bcnt1_i32_b64 s7, s[4:5]
s_load_dwordx4 s[16:19], s[2:3], 0x40
s_load_dword s16, s[2:3], s7
s_buffer_load_dword s21, s[16:19], 0x8
v_mov_b32_e32 v1, s6
v_mov_b32_e32 v2, 1.0
v_readfirstlane_b32 s14, v1
v_add_nc_u32_e32 v3, s6, v1
v_cndmask_b32_e32 v4, v1, v2, vcc
v_cndmask_b32_e64 v4, v1, v2, s[8:9]
v_cmp_eq_u32_e32 vcc, s14, v1
v_cmp_eq_u32_e64 s[22:23], s14, v1
v_cmpx_eq_u32_e32 s14, v1
v_cmp_eq_u64_e64 s[22:23], s[14:15], v[1:2]
v_readlane_b32 s15, v9, 5
v_writelane_b32 v9, s15, 63
v_add_co_u32 v5, s[24:25], v1, v2
v_or3_b32 v6, v1, v2, v3
v_mbcnt_lo_u32_b32 v7, exec_lo, 0
ds_read_b32 v8, v1 offset:16
ds_write_b32 v1, v8
buffer_load_dword v10, v1, s[16:19], 0 offen offset:4
buffer_store_dword v10, v1, s[16:19], 0 offen
v_mov_b32_dpp v11, v1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf
s_barrier
s_nop 0
"""


def norm(x):
    return {k: v for k, v in x.items() if v not in (False, None) and not (k == "n" and v == 1)}


class AsmRoundTrip(unittest.TestCase):
    def test_lines(self):
        for line in LINES.strip().splitlines():
            got = asm.prog(line)[0]
            want = asm.IR.parse_line("\t" + line)
            self.assertEqual(got["op"], want["op"], line)
            self.assertEqual([norm(x) for x in got["args"]], [norm(x) for x in want["args"]], line)
            self.assertEqual(sorted(got["mods"]), sorted(want["mods"]), line)

    def test_branches(self):
        u = asm.Unit("""
            s_mov_b64 s[4:5], exec
          top:
            v_cmpx_eq_u32_e32 s14, v1
            s_cbranch_execz out
            v_mov_b32_e32 v2, 0
            s_branch top
          out:
            s_mov_b64 exec, s[4:5]
            s_endpgm
        """)
        self.assertEqual(u.raw_edges, [[1], [3, 2], [1], []])
        self.assertEqual([len(b) for b in u.blocks], [1, 2, 2, 2])


if __name__ == "__main__":
    unittest.main()
