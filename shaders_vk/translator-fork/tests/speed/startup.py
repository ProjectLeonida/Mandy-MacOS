import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.realpath(__file__))
TOOLS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools")


def best(cmd, n=3, cwd=None):
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, cwd=cwd)
        ts.append(time.perf_counter() - t0)
    return min(ts), r.returncode


def main(tools, scratch):
    tools = os.path.abspath(tools)
    script = os.path.join(tools, "rdna2spirv.py")
    py = sys.executable
    imp = "import sys; sys.path.insert(0, %r); import rdna2spirv" % tools
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        pyc = ["-X", "pycache_prefix=" + os.path.join(tmp, "pyc")]
        rows = [("python start, no modules", [py, "-I", "-c", "pass"]),
                ("script --help, -B (as tests/e2e/chain.py)", [py, "-I", "-B", script, "--help"]),
                ("script --help, cached imports (as setup)", [py, "-I"] + pyc + [script, "--help"]),
                ("import rdna2spirv, -B", [py, "-I", "-B", "-c", imp]),
                ("import rdna2spirv, cached", [py, "-I"] + pyc + ["-c", imp])]
        for label, cmd in rows:
            t, rc = best(cmd)
            print("%7.3f s  rc %d  %s" % (t, rc, label))
    print("load %s" % " ".join("%.2f" % x for x in os.getloadavg()))


if __name__ == "__main__":
    main(sys.argv[2] if len(sys.argv) > 2 else TOOLS, sys.argv[1] if len(sys.argv) > 1 else None)
