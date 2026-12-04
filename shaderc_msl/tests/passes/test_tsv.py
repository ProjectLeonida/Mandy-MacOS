import contextlib
import io
import os
import sys
import tempfile
import unittest

import sim

import mspeed_passes_tsv as T

HEAD = "kind\twindow\tfirst\tlast\tgroups\tvertex_ms\tms\n"


def table(rows):
    f = tempfile.NamedTemporaryFile("w", suffix=".tsv", delete=False)
    f.write(HEAD + "".join("\t".join(str(x) for x in r) + "\n" for r in rows))
    f.close()
    return f.name


def run(*args):
    out = io.StringIO()
    old = sys.argv
    sys.argv = ["mspeed_passes_tsv.py"] + list(args)
    try:
        with contextlib.redirect_stdout(out):
            T.main()
    finally:
        sys.argv = old
    return out.getvalue()


class Tsv(unittest.TestCase):
    def test_table(self):
        a = table([("R", 1, "ms_a (pcache),x", "ms_a (pcache),x", 100, 2.0, 3.0), ("R", 2, "ms_a,x", "ms_a,x", 100, 4.0, 5.0),
                   ("R", 2, "ms_b", "ms_c", 9, 9.0, 9.0), ("C", 2, "cs", "cs", 0, "", 1.0)])
        b = table([("R", 1, "ms_a", "ms_a", 200, 3.0, 3.0)])
        try:
            out = run(a, b)
            self.assertIn("| 1 | `ms_a` | 1.0 | 33 | 30.00 | 1.0 | 67 | 15.00 | 0.50 |", out)
        finally:
            os.remove(a)
            os.remove(b)

    def test_no_window_with_groups(self):
        a = table([("R", 1, "ms_a", "ms_a", 0, 2.0, 3.0)])
        try:
            out = run(a)
            self.assertIn("`ms_a`", out)
        finally:
            os.remove(a)


if __name__ == "__main__":
    unittest.main()
