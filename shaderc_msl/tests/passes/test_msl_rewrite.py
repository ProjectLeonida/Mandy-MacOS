import hashlib
import os
import subprocess
import unittest

import sim

ROOT = os.path.abspath(os.path.join(sim.HERE, "..", "..", ".."))
SRC = os.path.join(ROOT, "metal", "src", "msl_rewrite.cpp")
TEST = os.path.join(sim.HERE, "msl_rewrite_test.cpp")


def build():
    os.makedirs(sim.CACHE, exist_ok=True)
    h = hashlib.sha256()
    for p in (SRC, TEST, SRC[:-4] + ".h"):
        with open(p, "rb") as f:
            h.update(f.read())
    key = h.hexdigest()[:24]
    exe = os.path.join(sim.CACHE, "rw-" + key)
    if not os.path.exists(exe):
        r = subprocess.run(["g++", "-std=c++20", "-O1", "-w", "-I", os.path.join(ROOT, "metal", "include"),
                            "-I", os.path.join(ROOT, "metal", "src"), TEST, SRC, "-o", exe + ".part"],
                           capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            raise RuntimeError("g++: " + r.stderr[:3000])
        os.replace(exe + ".part", exe)
    return exe


class MslRewrite(unittest.TestCase):
    def test_unit(self):
        r = subprocess.run([build()], capture_output=True, text=True, timeout=900,
                           env=dict(os.environ, GTA6RT_METAL_MSL_FIXES="1"))
        self.assertEqual(r.returncode, 0, r.stdout[-3000:] + r.stderr[-1000:])


if __name__ == "__main__":
    unittest.main()
