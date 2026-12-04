import unittest

import asm
import props

import wave_uniform as WU


def analyse(text):
    u = asm.Unit(text)
    return u, WU.analyse(u.blocks, u.succ, u.masks)


class Uniform(unittest.TestCase):
    def claims(self, text):
        u, res = analyse(text)
        self.assertEqual(props.uniform_claims(u, res), [])
        return u, res

    def test_scalar_valu_is_uniform(self):
        u, res = self.claims("""
            v_mov_b32_e32 v1, s4
            v_add_nc_u32_e32 v2, s5, v1
            v_readfirstlane_b32 s6, v2
            v_cmp_eq_u32_e64 s[8:9], s6, v2
            s_and_saveexec_b64 s[10:11], s[8:9]
            s_cbranch_execz out
            v_mov_b32_e32 v3, 0
          out:
            s_endpgm
        """)
        self.assertIn(id(u.ins("v_readfirstlane_b32")), res["rfl"])
        self.assertIn(id(u.ins("s_cbranch_execz")), res["votes"])

    def test_lane_value_is_not_uniform(self):
        u, res = self.claims("""
            v_add_nc_u32_e32 v2, s5, v0
            v_readfirstlane_b32 s6, v2
            v_cmp_eq_u32_e64 s[8:9], s6, v2
            s_and_saveexec_b64 s[10:11], s[8:9]
            s_cbranch_execz out
            v_mov_b32_e32 v3, 0
          out:
            s_endpgm
        """)
        self.assertEqual(res["rfl"], set())
        self.assertEqual(res["votes"], set())

    def test_saveexec_into_its_own_source(self):
        self.claims("""
            v_cmp_gt_u32_e64 s[4:5], s2, v0
            s_and_saveexec_b64 s[4:5], s[4:5]
            v_mov_b32_e32 v2, 0
            v_readfirstlane_b32 s6, v2
            s_or_b64 exec, exec, s[4:5]
            s_endpgm
        """)

    def test_half_exec_write(self):
        u, res = self.claims("""
            s_mov_b32 exec_lo, 0
            s_cbranch_execz out
            v_mov_b32_e32 v2, 0
          out:
            s_endpgm
        """)
        self.assertNotIn(id(u.ins("s_cbranch_execz")), res["votes"])

    def test_accumulating_valu(self):
        u, res = self.claims("""
            v_mov_b32_e32 v1, 1.0
            v_mov_b32_e32 v3, 2.0
            v_fmac_f32_e32 v0, v1, v1
            v_fmac_f32_e32 v3, v1, v1
            v_readfirstlane_b32 s6, v0
            v_readfirstlane_b32 s7, v3
            s_endpgm
        """)
        self.assertEqual(res["rfl"], {id(u.ins("v_readfirstlane_b32", 1))})


class LaneLocalScalars(unittest.TestCase):
    def rfl(self, body):
        u = asm.Unit("v_readfirstlane_b32 s4, v0\n" + body + """
            v_mov_b32_e32 v1, s6
            v_readfirstlane_b32 s9, v1
            s_endpgm
        """)
        u.ins("v_readfirstlane_b32")["own_lane"] = True
        res = WU.analyse(u.blocks, u.succ, u.masks)
        return id(u.ins("v_readfirstlane_b32", 1)) in res["rfl"]

    def test_wave_scalar(self):
        self.assertTrue(self.rfl("s_add_u32 s6, s7, s8"))
        self.assertTrue(self.rfl("s_cmp_gt_u32 s7, s5\ns_cselect_b32 s6, s7, s8"))

    def test_lane_scalar(self):
        self.assertFalse(self.rfl("s_add_u32 s6, s4, s8"))

    def test_select_on_lane_scc(self):
        self.assertFalse(self.rfl("s_cmp_gt_u32 s4, s5\ns_cselect_b32 s6, s7, s8"))
        self.assertFalse(self.rfl("s_mov_b32 s6, s7\ns_cmp_gt_u32 s4, s5\ns_cmov_b32 s6, s8"))
        self.assertFalse(self.rfl("s_cmp_gt_u32 s4, s5\ns_addc_u32 s6, s7, s8"))

    def test_scc_kept_by_ops_that_do_not_write_it(self):
        self.assertFalse(self.rfl("s_cmp_gt_u32 s4, s5\ns_movk_i32 s10, 5\ns_cselect_b32 s6, s7, s8"))
        self.assertFalse(self.rfl("s_cmp_gt_u32 s4, s5\ns_mul_i32 s10, s7, s8\ns_cselect_b32 s6, s7, s8"))
        self.assertTrue(self.rfl("s_cmp_gt_u32 s4, s5\ns_add_u32 s10, s7, s8\ns_cselect_b32 s6, s7, s8"))

    def test_update_of_lane_scalar(self):
        self.assertFalse(self.rfl("s_mov_b32 s6, s4\ns_addk_i32 s6, 3"))


if __name__ == "__main__":
    unittest.main()
