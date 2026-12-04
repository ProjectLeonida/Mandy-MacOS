import unittest

import asm
import props
import test_fuzz

WO = asm.WO


def blocks_of(tree):
    out = []
    stack = [tree]
    while stack:
        for it in stack.pop():
            if it[0] == "block":
                out.append(it[1])
            else:
                stack.append(it[2])
    return out


class Structured(unittest.TestCase):
    def check(self, u, g, p, lanes):
        folds, chain, absorbed = g.folds
        eff = set(range(len(u.blocks))) - absorbed
        if p["mode"] == "inline_all":
            seen = blocks_of(p["tree"])
            self.assertEqual(sorted(seen), sorted(eff))
            self.assertEqual(p["inline_blocks"], eff)
            return
        seen = []
        kinds = [s[0] for s in p["steps"]]
        self.assertNotIn("tail_scheduler", kinds[:-1])
        for step in p["steps"]:
            if step[0] == "inline_block":
                seen.append(step[1])
                self.assertIn(step[1], p["dirty_in"])
            elif step[0] == "inline_sync_free":
                part = blocks_of([step[1]])
                seen += part
                self.assertTrue(set(part) <= p["sync_free_blocks"])
                for b in part:
                    cur = b
                    while True:
                        for ins in WO._active_insns(u.blocks[cur]):
                            op = WO.base_op(ins["op"])
                            self.assertNotIn(op, ("s_barrier", "s_endpgm"))
                            self.assertFalse(WO._insn_may_barrier(ins, u.masks, g.scc_live), op)
                        if cur in folds and cur in chain:
                            cur = chain[cur]
                            continue
                        break
            elif step[0] == "mini_scheduler":
                seen += sorted(step[2])
                self.assertEqual(p["mini_blocks"][step[1]], step[2])
                for b in step[2]:
                    self.assertEqual(p["mini_of_block"][b], step[1])
            else:
                seen += sorted(step[1])
                self.assertEqual(p["tail_blocks"], step[1])
        self.assertEqual(sorted(seen), sorted(eff))
        self.assertEqual(p["inline_blocks"] & set(p["mini_of_block"]), set())
        self.assertEqual(p["inline_blocks"] & p["tail_blocks"], set())

    def test_plans_cover_the_blocks_once(self):
        made = 0
        for seed, text, u in test_fuzz.units():
            for wr in (False, True):
                g = props.plan(u, wave_rounds=wr)
                for lanes in (64, 128):
                    for tail in (False, True):
                        WO.BARRIER_TAIL = tail
                        try:
                            p = WO.plan_structured_emulation(u.blocks, u.raw_edges, u.succ, g.folds[0], g.folds[1],
                                                             g.folds[2], u.masks, g.scc_live, lanes)
                        finally:
                            WO.BARRIER_TAIL = False
                        if p is not None:
                            made += 1
                            self.check(u, g, p, lanes)
                for blk in u.blocks:
                    for ins in blk:
                        for k in ("own_lane", "exec_guard", "lane_local_ok", "fold_own_bit"):
                            ins.pop(k, None)
        self.assertGreater(made, test_fuzz.N)


if __name__ == "__main__":
    unittest.main()
