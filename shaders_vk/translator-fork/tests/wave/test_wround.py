import unittest

import asm
import props


def plan(text, **kw):
    u = asm.Unit(text)
    return u, props.plan(u, **kw)


class Gates(unittest.TestCase):
    def claims(self, text):
        u, g = plan(text)
        self.assertEqual(props.wround_claims(u, g), [])
        return u, g

    def test_llvm_uniform_branch(self):
        u, g = self.claims("""
            v_cmp_gt_u32_e64 s[20:21], s2, v0
            s_and_saveexec_b64 s[30:31], s[20:21]
            s_cbranch_execz end
            s_cmp_gt_u32 s3, s4
            s_cselect_b64 s[22:23], exec, 0
            s_and_b64 vcc, exec, s[22:23]
            s_cbranch_vccz skip
            v_mov_b32_e32 v1, 0
          skip:
            s_andn2_b64 vcc, exec, s[22:23]
            s_cbranch_vccnz end
            v_mov_b32_e32 v2, 0
          end:
            s_or_b64 exec, exec, s[30:31]
            s_endpgm
        """)
        self.assertIn(id(u.ins("s_cbranch_vccz")), g.wr["votes"])
        self.assertIn(id(u.ins("s_cbranch_vccnz")), g.wr["votes"])

    def test_gate_of_inverted_mask(self):
        u, g = self.claims("""
            v_cmp_gt_u32_e64 s[20:21], s2, v0
            s_and_saveexec_b64 s[30:31], s[20:21]
            s_cbranch_execz end
            s_cmp_gt_u32 s3, s4
            s_cselect_b64 s[22:23], exec, 0
            s_not_b64 s[24:25], s[22:23]
            s_mov_b64 vcc, s[24:25]
            s_cbranch_vccz end
            v_mov_b32_e32 v1, 0
          end:
            s_or_b64 exec, exec, s[30:31]
            s_endpgm
        """)
        self.assertNotIn(id(u.ins("s_cbranch_vccz")), g.wr["votes"])

    def test_gate_of_constants(self):
        u, g = self.claims("""
            v_cmp_gt_u32_e64 s[20:21], s2, v0
            s_and_saveexec_b64 s[30:31], s[20:21]
            s_cbranch_execz end
            s_cmp_gt_u32 s3, s4
            s_cselect_b64 s[22:23], -1, 0
            s_not_b64 vcc, s[22:23]
            s_cbranch_vccz end
            v_mov_b32_e32 v1, 0
          end:
            s_or_b64 exec, exec, s[30:31]
            s_endpgm
        """)
        self.assertIn(id(u.ins("s_cbranch_vccz")), g.wr["votes"])


class ReadAlone(unittest.TestCase):
    def claims(self, text):
        u, g = plan(text)
        self.assertEqual(props.wround_claims(u, g), [])
        return u, g

    def test_scalar_valu_under_narrowed_exec(self):
        u, g = self.claims("""
            v_cmp_gt_u32_e64 s[20:21], s2, v0
            s_and_saveexec_b64 s[30:31], s[20:21]
            v_mov_b32_e32 v1, s3
            v_readfirstlane_b32 s4, v1
            v_mov_b32_e32 v2, s4
            s_or_b64 exec, exec, s[30:31]
            s_endpgm
        """)
        self.assertEqual(g.wr["rfl"], {id(u.ins("v_readfirstlane_b32"))})

    def test_accumulating_valu(self):
        u, g = self.claims("""
            v_cmp_gt_u32_e64 s[20:21], s2, v0
            s_and_saveexec_b64 s[30:31], s[20:21]
            v_mov_b32_e32 v1, 1.0
            v_fmac_f32_e32 v3, v1, v1
            v_readfirstlane_b32 s4, v3
            v_mov_b32_e32 v2, s4
            s_or_b64 exec, exec, s[30:31]
            s_endpgm
        """)
        self.assertEqual(g.wr["rfl"], set())

    COUNT = """
            v_cmp_gt_u32_e64 s[20:21], s2, v0
            s_and_saveexec_b64 s[30:31], s[20:21]
            v_mov_b32_e32 v1, s3
            v_readfirstlane_b32 s4, v1
            s_cmp_gt_u32 s4, s5
            s_cselect_b64 s[22:23], -1, 0
            v_cmp_gt_u32_e64 s[24:25], s6, v2
            %s
            v_mov_b32_e32 v3, s7
            s_or_b64 exec, exec, s[30:31]
            s_endpgm
        """

    def test_scalar_in_a_mask_that_is_counted(self):
        u, g = plan(self.COUNT % "s_and_b64 s[26:27], exec, s[24:25]\ns_bcnt1_i32_b64 s7, s[26:27]")
        self.assertEqual(len(g.wr["rfl"]), 1)
        u, g = plan(self.COUNT % "s_or_b64 s[26:27], s[22:23], s[24:25]\ns_bcnt1_i32_b64 s7, s[26:27]")
        self.assertEqual(g.wr["rfl"], set())
        self.assertEqual(g.wr["refused"]["mask-vote"], 1)
        u, g = plan(self.COUNT % "s_or_b64 s[26:27], s[22:23], s[24:25]\nv_mbcnt_lo_u32_b32 v4, s26, 0")
        self.assertEqual(g.wr["rfl"], set())


class OwnBit(unittest.TestCase):
    def test_branch_after_unguarded_narrowing(self):
        u, g = plan("""
            v_cmp_gt_u32_e64 s[20:21], s2, v0
            s_and_saveexec_b64 s[30:31], s[20:21]
            s_cbranch_execz end
            s_cmp_gt_u32 s3, s4
            s_cselect_b64 s[22:23], exec, 0
            v_cmp_gt_u32_e64 s[24:25], s5, v1
            s_and_saveexec_b64 s[32:33], s[24:25]
            s_and_b64 vcc, exec, s[22:23]
            s_cbranch_vccz join
            s_mov_b32 s9, 7
          join:
            s_or_b64 exec, exec, s[32:33]
            v_mov_b32_e32 v2, s9
          end:
            s_or_b64 exec, exec, s[30:31]
            buffer_store_dword v2, v1, s[12:15], 0 offen
            s_endpgm
        """)
        self.assertEqual(props.fold_claims(u, g, range(8), lanes=range(64)), [])

    def test_branch_after_closed_if(self):
        u, g = plan("""
            v_cmp_gt_u32_e64 s[20:21], s2, v0
            s_and_saveexec_b64 s[30:31], s[20:21]
            s_cbranch_execz end
            v_cmp_gt_u32_e64 s[24:25], s5, v1
            s_and_saveexec_b64 s[32:33], s[24:25]
            s_cbranch_execz inner
            v_mov_b32_e32 v3, s5
          inner:
            s_or_b64 exec, exec, s[32:33]
            s_cmp_gt_u32 s3, s4
            s_cselect_b64 s[22:23], exec, 0
            s_and_b64 vcc, exec, s[22:23]
            s_cbranch_vccz join
            v_mov_b32_e32 v2, s9
          join:
            v_mov_b32_e32 v4, s9
          end:
            s_or_b64 exec, exec, s[30:31]
            buffer_store_dword v2, v1, s[12:15], 0 offen
            s_endpgm
        """)
        self.assertEqual(props.fold_claims(u, g, range(8), lanes=range(64)), [])
        self.assertEqual(sorted(g.folds[0]), [0])
        self.assertEqual(len(g.folds[0][0]["region"]), 5)


class FallThrough(unittest.TestCase):
    def heads(self, text):
        u, g = plan(text)
        self.assertEqual(props.wround_claims(u, g), [])
        return u, g, len(g.wr["fallthrough"])

    def test_plain_region(self):
        self.assertEqual(self.heads("""
            v_cmp_gt_u32_e64 s[20:21], 0, v0
            s_and_saveexec_b64 s[30:31], s[20:21]
            s_cbranch_execz skip
            v_add_nc_u32_e32 v5, 1, v5
          skip:
            s_or_b64 exec, exec, s[30:31]
            buffer_store_dword v5, v1, s[12:15], 0 offen
            s_endpgm
        """)[2], 1)

    def test_lane_loop(self):
        self.assertEqual(self.heads("""
            v_cmp_gt_u32_e64 s[20:21], 0, v0
            s_and_saveexec_b64 s[30:31], s[20:21]
            s_cbranch_execz skip
          top:
            v_add_nc_u32_e32 v5, 1, v5
            v_cmp_gt_u32_e32 vcc, s3, v5
            s_cbranch_vccnz top
          skip:
            s_or_b64 exec, exec, s[30:31]
            buffer_store_dword v5, v1, s[12:15], 0 offen
            s_endpgm
        """)[2], 1)

    def test_loop_on_a_mask_that_is_not_empty_without_lanes(self):
        self.assertEqual(self.heads("""
            v_cmp_gt_u32_e64 s[20:21], 0, v0
            s_and_saveexec_b64 s[30:31], s[20:21]
            s_cbranch_execz skip
          top:
            v_add_nc_u32_e32 v5, 1, v5
            v_readfirstlane_b32 s4, v5
            s_cmp_lt_u32 s4, s3
            s_cselect_b64 vcc, -1, 0
            s_cbranch_vccnz top
          skip:
            s_or_b64 exec, exec, s[30:31]
            buffer_store_dword v5, v1, s[12:15], 0 offen
            s_endpgm
        """)[2], 0)

    BREAK = """
            v_cmp_gt_u32_e64 s[20:21], 0, v0
            s_and_saveexec_b64 s[30:31], s[20:21]
            s_cbranch_execz skip
            v_cmp_gt_u32_e64 s[22:23], s3, v1
            s_andn2_b64 exec, exec, s[22:23]
            v_mov_b32_e32 v5, s4
            s_or_b64 exec, exec, s[22:23]
            v_cmp_gt_u32_e32 vcc, s3, v2
            s_or_b64 s[24:25], vcc, s[22:23]
            s_andn2_b64 exec, exec, s[24:25]
            v_mov_b32_e32 v6, s4
            s_or_b64 exec, exec, s[24:25]
          skip:
            s_or_b64 exec, exec, s[30:31]
            buffer_store_dword v5, v6, s[12:15], 0 offen
            s_endpgm
        """

    def test_restore_from_compare_mask(self):
        u, g = plan(self.BREAK)
        self.assertEqual(len(g.wr["fallthrough"]), 0)
        self.assertEqual(g.wr["ft_refused"]["exec-may-widen"], 1)
        u, g = plan(self.BREAK, cmp_empty=True)
        self.assertEqual(props.wround_claims(u, g), [])
        self.assertEqual(len(g.wr["fallthrough"]), 1)


class SpillLanes(unittest.TestCase):
    def park(self, text):
        import wround_halves as WR
        u = asm.Unit(text)
        g = props.FakeGen(u)
        ids = WR.park_spills(g, u.blocks, u.succ)
        return u, g, ids

    def test_spill_and_reload(self):
        u, g, ids = self.park("""
            v_writelane_b32 v60, s4, 3
            s_mov_b32 s4, 0
            v_readlane_b32 s5, v60, 3
            s_endpgm
        """)
        self.assertEqual(sorted(g.w64_scalar_spills), [(60, 3)])
        self.assertEqual(len(ids), 2)

    def test_lane_never_written(self):
        u, g, ids = self.park("""
            v_writelane_b32 v60, s4, 3
            v_readlane_b32 s5, v60, 3
            v_readlane_b32 s6, v60, 4
            s_endpgm
        """)
        self.assertEqual(sorted(g.w64_scalar_spills), [(60, 3)])

    def test_lane_written_on_one_path(self):
        u, g, ids = self.park("""
            s_cmp_gt_u32 s2, s3
            s_cbranch_scc0 join
            v_writelane_b32 v60, s4, 3
          join:
            v_readlane_b32 s5, v60, 3
            s_endpgm
        """)
        self.assertEqual(sorted(g.w64_scalar_spills), [])


if __name__ == "__main__":
    unittest.main()
