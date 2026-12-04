import os
import subprocess
import sys
import unittest

import sim


class HashSeed(unittest.TestCase):
    def test_goldens_under_other_hash_seeds(self):
        for seed in ("1", "77", "4242"):
            r = subprocess.run([sys.executable, os.path.join(sim.HERE, "golden_diff.py")], capture_output=True, text=True,
                               env=dict(os.environ, PYTHONHASHSEED=seed), timeout=600)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr[-500:])


if __name__ == "__main__":
    unittest.main()
