#!/usr/bin/env python3
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = os.path.dirname(os.path.dirname(HERE))
LIST = os.path.join(PORT, "tools", "fast_switches.txt")
PLAY = os.path.join(PORT, "tools", "play.sh")
SKIP = {"build", "third_party", "tests", "run", ".git"}
KINDS = (".cpp", ".mm", ".h", ".c", ".rs")
NAME = re.compile(r"GTA6RT_[A-Z0-9_]+")


def entries(path=LIST):
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            k, _, v = line.partition("=")
            out.append((k, v))
    return out


def read_names():
    found = set()
    for root, dirs, files in os.walk(PORT):
        dirs[:] = [d for d in dirs if d not in SKIP]
        for f in files:
            if f.endswith(KINDS):
                with open(os.path.join(root, f), errors="replace") as h:
                    found.update(m[1:-1] for m in re.findall(r'"GTA6RT_[A-Z0-9_]+"', h.read()))
    return found


def play_env(args, extra=None):
    env = dict(os.environ, PLAY_EXE="/usr/bin/true", PLAY_PACKAGE="/tmp", PLAY_VULKAN_BIN="/usr/bin/true",
               GTA6RT_VK_DRIVER="x", LEONIDA_SHADERS="x")
    for k in list(env):
        if k == "PLAY_FAST" or (NAME.fullmatch(k) and k != "GTA6RT_VK_DRIVER"):
            del env[k]
    env.update(extra or {})
    r = subprocess.run(["bash", PLAY, "--vulkan", "--dry-run", "--force", *args], capture_output=True, text=True, env=env)
    return dict(m.groups() for m in re.finditer(r"^  (GTA6RT_[A-Z0-9_]+)=(\S*)$", r.stdout, re.M)), r


def main():
    bad = []
    rows = entries()
    names = [k for k, _ in rows]
    for k, v in rows:
        if not NAME.fullmatch(k):
            bad.append("%s: not a switch name" % k)
        if not re.fullmatch(r"[0-9]+", v):
            bad.append("%s: value %r" % (k, v))
    for k in sorted(set(names)):
        if names.count(k) > 1:
            bad.append("%s: listed %d times" % (k, names.count(k)))
    known = read_names()
    for k in names:
        if k not in known:
            bad.append("%s: no source reads it" % k)
    plain, r = play_env([])
    if r.returncode != 0:
        bad.append("play.sh --dry-run exited with %d: %s" % (r.returncode, r.stderr.strip()[-300:]))
    for k in names:
        if k in plain:
            bad.append("%s: set without --fast" % k)
    fast, r = play_env(["--fast"])
    for k, v in rows:
        if fast.get(k) != v:
            bad.append("%s: --fast gives %r, the list says %r" % (k, fast.get(k), v))
    if rows:
        k, v = rows[0]
        kept, r = play_env(["--fast"], {k: "0"})
        if k in kept:
            bad.append("%s: --fast replaced a value set by hand" % k)
    for line in bad:
        print(line)
    print("%d switches, %d problems" % (len(rows), len(bad)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
