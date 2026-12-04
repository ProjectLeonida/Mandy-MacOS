import random
import unittest

import asm
import gen
import halves_stats
import props
import test_fuzz

import wave64_halves as WH

TAIL = "\nbuffer_store_dword v0, v1, s[12:15], 0 offen\ns_endpgm"
EXACT = (
    "s_mov_b64 vcc, 0\nv_cndmask_b32_e32 v0, v1, v4, vcc",
    "s_mov_b64 s[20:21], -1\nv_cndmask_b32_e64 v0, v1, v4, s[20:21]",
    "v_cmp_gt_u32_e64 s[20:21], v2, v1\ns_and_saveexec_b64 s[30:31], s[20:21]\nv_mov_b32_e32 v0, s5\n"
    "s_or_b64 exec, exec, s[30:31]",
    "v_cmp_gt_u32_e32 vcc, v2, v1\nv_cndmask_b32_e32 v0, v1, v4, vcc",
    "s_mov_b64 s[30:31], exec\nv_cmp_gt_u32_e32 vcc, v2, v1\ns_and_b64 exec, exec, vcc\nv_mov_b32_e32 v0, s5\n"
    "s_mov_b64 exec, s[30:31]",
)
LANE_INDEXED = (
    "s_mov_b32 vcc_lo, s4\ns_mov_b32 vcc_hi, s5\nv_cndmask_b32_e32 v0, v1, v2, vcc",
    "s_load_dwordx2 s[20:21], s[16:17], s4\nv_cndmask_b32_e64 v0, v1, v2, s[20:21]",
    "s_load_dwordx2 s[20:21], s[16:17], s4\ns_mov_b64 s[30:31], exec\ns_mov_b64 exec, s[20:21]\n"
    "v_mov_b32_e32 v0, s5\ns_mov_b64 exec, s[30:31]",
    "s_load_dwordx2 s[20:21], s[16:17], s4\ns_and_saveexec_b64 s[30:31], s[20:21]\nv_mov_b32_e32 v0, s5\n"
    "s_or_b64 exec, exec, s[30:31]",
    "s_load_dwordx2 s[20:21], s[16:17], s4\ns_mov_b64 vcc, s[20:21]\nv_cndmask_b32_e32 v0, v1, v2, vcc",
    "v_cmp_gt_u32_e32 vcc, v2, v1\ns_mov_b32 vcc_hi, -1\nv_cndmask_b32_e32 v0, v1, v4, vcc",
    "s_mov_b32 s20, 0xff\ns_mov_b32 s21, 0\nv_cndmask_b32_e64 v0, v1, v4, s[20:21]",
    "s_bfm_b64 exec, s4, 0\nv_mov_b32_e32 v0, s5\ns_mov_b64 exec, -1",
    "s_mov_b64 s[30:31], exec\ns_mov_b64 exec, 1\nv_mov_b32_e32 v0, s5\ns_mov_b64 exec, s[30:31]",
    "s_mov_b64 s[20:21], 1\nv_cndmask_b32_e64 v0, v1, v4, s[20:21]",
)


def tier(text):
    u = asm.Unit(text + TAIL)
    return u, WH.analyse(u.blocks, u.succ, u.masks, "vs")["tier"]


class Halves(unittest.TestCase):
    def test_masks_stay_exact(self):
        for text in EXACT:
            u, t = tier(text)
            self.assertEqual(t, "A", text)
            self.assertEqual(props.halves_claims(u, range(6)), [], text)

    def test_data_read_as_a_lane_mask(self):
        for text in LANE_INDEXED:
            u, t = tier(text)
            self.assertTrue(props.halves_claims(u, range(6)), text)
            self.assertEqual(t, "C", text)

    def test_fuzz(self):
        bad, exact = [], 0
        for seed in range(test_fuzz.N * 2):
            rng = random.Random(seed)
            text = gen.program(rng, halves_stats.PROFILES[seed % len(halves_stats.PROFILES)], init=seed % 3 > 0)
            u = asm.Unit(text)
            if WH.analyse(u.blocks, u.succ, u.masks, "vs")["tier"] != "C":
                exact += 1
                what = props.halves_claims(u, range(3))
                if what:
                    bad.append((seed, text, what))
        if bad:
            self.fail("%d programs fail; first seed %d: %s\n%s" % (len(bad), bad[0][0], bad[0][2], bad[0][1]))
        self.assertGreater(exact, test_fuzz.N // 3)


if __name__ == "__main__":
    unittest.main()
