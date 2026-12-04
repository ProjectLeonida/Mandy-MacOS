import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.realpath(__file__))
TESTS = os.path.dirname(HERE)


def main():
    jobs = [os.path.join(TESTS, "wave", "run.py")]
    isel = os.path.join(TESTS, "isel")
    jobs += [os.path.join(isel, f) for f in sorted(os.listdir(isel)) if f.startswith("test_") and f.endswith(".py")]
    bad = 0
    for path in jobs:
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable, "-B", path], capture_output=True, text=True, cwd=os.path.dirname(path))
        tail = (r.stdout + r.stderr).strip().splitlines()[-1:]
        print("%-4s %6.1f s  %s  %s" % ("ok" if r.returncode == 0 else "FAIL", time.perf_counter() - t0,
                                        os.path.relpath(path, TESTS), tail[0] if tail else ""))
        sys.stdout.flush()
        bad += r.returncode != 0
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
