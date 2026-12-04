import os
import subprocess
import sys

HERE = os.path.dirname(os.path.realpath(__file__))


def run(flags, seed, args):
    env = dict(os.environ, PYTHONHASHSEED=str(seed))
    return subprocess.run([sys.executable] + flags + args, env=env, capture_output=True, text=True)


def main(root, saved, seeds):
    bad = 0
    for flags in (["-I", "-B"], ["-B", "-s"]):
        seen = set()
        for seed in seeds:
            seen.add(run(flags, seed, ["-c", "print(hash('rdna2spirv'))"]).stdout.strip())
        fixed = len(seen) == len(seeds) and all(
            run(flags, seeds[0], ["-c", "print(hash('rdna2spirv'))"]).stdout.strip() in seen for _ in range(2))
        print("python3 %s: PYTHONHASHSEED %s" % (" ".join(flags), "sets the seed" if fixed else
                                                 "is ignored (a random seed every run)"))
        for seed in seeds:
            r = run(flags, seed, [os.path.join(HERE, "digest.py"), root, "--work",
                                  os.path.join(root, "work-seed%s" % seed), "--check", saved])
            lines = [x for x in (r.stdout + r.stderr).strip().splitlines() if x.startswith(("each", "check", "DIFF"))]
            print("  seed %s rc %d: %s" % (seed, r.returncode, " | ".join(lines[-2:])))
            sys.stdout.flush()
            bad += r.returncode != 0
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3:] or ["1", "2"]))
