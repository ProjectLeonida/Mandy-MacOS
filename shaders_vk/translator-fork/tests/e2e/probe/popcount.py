import os
import subprocess
import struct
import sys

HERE = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import chain as C  # noqa: E402

N = 128
OUT = 4096
WANT = ("64 or 0", "64 or 0", "32 or 0", "2 pop(x)", "pop(x)", "2 pop(x)", "64 or 0", "64 or 0", "64 or 0", "64 or 0",
        "64 or 0", "64 or 0")


def bits(x):
    return bin(x).count("1")


def main():
    C.ready()
    d = os.path.join(C.BUILD, "probe")
    os.makedirs(d, exist_ok=True)
    air, lib, heap, out = (os.path.join(d, "popcount" + e) for e in (".air", ".metallib", ".heap", ".out"))
    opt = sys.argv[1:] or []
    subprocess.run(["xcrun", "metal", "-std=metal3.1", "-c", "-w"] + opt + [os.path.join(HERE, "popcount.metal"), "-o", air],
                   check=True)
    subprocess.run(["xcrun", "metallib", air, "-o", lib], check=True)
    xs = [0 if i % 5 == 0 else (0x9E3779B1 * (i + 1)) & 0xFFFFFFFF for i in range(N)]
    with open(heap, "wb") as f:
        f.write(struct.pack("<%dI" % N, *xs))
    push = [0] * 36
    push[0] = OUT
    job = {"id": "popcount", "lib": lib, "threads": [64, 1, 1], "groups": [N // 64, 1, 1], "push": push, "push_index": 0,
           "va0": 0x40000000, "heap": {"bytes": OUT + N * 64, "file": heap, "fill": 0xDEADBEEF}, "out_off": OUT,
           "out_bytes": N * 64, "out_file": out, "limit_s": 2.0}
    r = C.gpu([job], 20, "probe")[0]
    if r.get("result") != "OK":
        print(r)
        return 2
    got = C.read_out(out)
    bad = [0] * 12
    for i, x in enumerate(xs):
        row = got[16 * i:16 * i + 16]
        full = 64 if x else 0
        want = (full, full, full // 2, 2 * bits(x), bits(x), 2 * bits(x), full, full, full, full, full, full)
        for k in range(12):
            bad[k] += row[k] != want[k]
        if i in (1, 5):
            print("x=%08x row %s" % (x, row[:14]))
    for k in range(12):
        print("out[%d] want %-8s wrong in %d of %d" % (k, WANT[k], bad[k], N))
    for p in (air, lib, heap, out):
        os.remove(p)
    return int(any(bad))


if __name__ == "__main__":
    sys.exit(main())
