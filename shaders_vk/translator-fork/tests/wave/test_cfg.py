import hashlib
import random
import unittest

import asm  # noqa: F401

import cfg_structure as CS


def graph(rng, n):
    succ = []
    for b in range(n):
        k = rng.choice((0, 1, 1, 2, 2, 2)) if b else 2
        out = []
        for _ in range(k):
            r = rng.random()
            if r < 0.7 and b + 1 < n:
                out.append(rng.randrange(b + 1, min(n, b + 4)))
            elif r < 0.9:
                out.append(rng.randrange(0, b + 1))
            else:
                out.append(rng.randrange(n))
        succ.append(list(dict.fromkeys(out)))
    return succ


def reachable(succ):
    seen, work = set([0]), [0]
    while work:
        for s in succ[work.pop()]:
            if s not in seen:
                seen.add(s)
                work.append(s)
    return seen


def walk(succ, pick, limit):
    trace, b = [], 0
    while b != CS.END and len(trace) < limit:
        trace.append(b)
        b = pick(b, len(trace))
    return trace


def picker(succ, seed):
    def pick(b, step):
        opts = succ[b] or [CS.END]
        return opts[random.Random(seed * 1000003 + step * 7919 + b).randrange(len(opts))]
    return pick


class Structure(unittest.TestCase):
    def test_tree_follows_the_graph(self):
        made = 0
        h = hashlib.sha256()
        for seed in range(400):
            rng = random.Random(seed)
            succ = graph(rng, rng.randint(2, 40))
            tree = CS.structure(succ)
            h.update(repr(tree).encode())
            if tree is None:
                continue
            made += 1
            live = reachable(succ)
            out_pcs = dict((b, frozenset(succ[b] or [CS.END])) for b in live)
            flat = CS.unwrap_known_pc_guards(tree, out_pcs)
            for trial in range(4):
                want = walk(succ, picker(succ, trial), 200)
                step = [0]

                def choose(b, pick=picker(succ, trial)):
                    step[0] += 1
                    return pick(b, step[0])
                self.assertEqual(CS.run(tree, choose, 200), want, (seed, succ))
                step[0] = 0
                self.assertEqual(CS.run(flat, choose, 200), want, (seed, succ))
        self.assertGreater(made, 100)
        self.digest = h.hexdigest()

    def test_split_keeps_paths(self):
        split = 0
        for seed in range(400):
            rng = random.Random(seed)
            succ = graph(rng, rng.randint(2, 30))
            res = CS.split_irreducible(succ)
            if res is None:
                continue
            new, orig = res
            if len(new) > len(succ):
                split += 1
            self.assertIsNotNone(CS.structure(new), (seed, succ))
            for b, out in enumerate(new):
                self.assertEqual([orig[s] for s in out], succ[orig[b]], (seed, succ))
        self.assertGreater(split, 20)


if __name__ == "__main__":
    unittest.main()
