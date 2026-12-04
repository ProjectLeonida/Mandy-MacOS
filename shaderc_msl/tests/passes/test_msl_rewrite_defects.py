import hashlib
import os
import subprocess
import unittest

import sim

ROOT = os.path.abspath(os.path.join(sim.HERE, "..", "..", ".."))
SRC = os.environ.get("MSL_REWRITE_DIR", os.path.join(ROOT, "metal", "src"))
TEST = os.path.join(sim.HERE, "msl_rewrite_defects_test.cpp")
FILES = [os.path.join(SRC, "msl_rewrite.cpp"), os.path.join(SRC, "rect_list.cpp")]


def build():
    os.makedirs(sim.CACHE, exist_ok=True)
    h = hashlib.sha256()
    for p in FILES + [TEST, os.path.join(SRC, "msl_rewrite.h")]:
        with open(p, "rb") as f:
            h.update(f.read())
    exe = os.path.join(sim.CACHE, "rwd-" + h.hexdigest()[:24])
    if not os.path.exists(exe):
        r = subprocess.run(["g++", "-std=c++20", "-O1", "-w", "-I", os.path.join(ROOT, "metal", "include"), "-I", SRC, TEST] + FILES +
                           ["-o", exe + ".part"], capture_output=True, text=True, timeout=900)
        if r.returncode != 0:
            raise RuntimeError("g++: " + r.stderr[:3000])
        os.replace(exe + ".part", exe)
    return exe


def run(what):
    r = subprocess.run([build(), what], capture_output=True, text=True, timeout=300,
                       env=dict(os.environ, GTA6RT_METAL_MSL_FIXES="1"))
    return r.returncode, r.stdout


class MslRewriteDefects(unittest.TestCase):
    def test_matrix_member(self):
        rc, out = run("matrix")
        self.assertEqual(rc, 0, out)

    def test_d24_position_in_stage_in(self):
        rc, out = run("d24")
        self.assertEqual(rc, 0, out)

    def test_rect_matrix_input(self):
        rc, out = run("rect")
        self.assertEqual(rc, 0, out)


if __name__ == "__main__":
    unittest.main()
