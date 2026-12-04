#!/usr/bin/env python3
"""Model tests of the desc_slots stamp (desc_slots.rewrite(..., stamp=...)): every distinct stamped lookup shape of
the MSL given (rewritten with stamp "all", both windows) runs over desc_slots_gen tables for a third of the keys
(present and absent alike). Passes when 0 answers differ from SlotTable::lookup(), word 10 of exactly the slots of the
present keys looked up is set, and no other table word changed.

  desc_slots_stamptest.py cpu OUTDIR --gen SLOTS_GEN [--keys N] [--real KEYS] MSL...   (C++ compile of the lookups)
  desc_slots_stamptest.py gpu OUTDIR --gen SLOTS_GEN --probe BIN [--keys N] [--real KEYS] MSL...
                                                    (Metal kernels, desc_slots_stampgpu through tmem_slot.sh)
"""
import argparse
import gzip
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import desc_slots as D  # noqa: E402

DRIVER = r"""
#include <vector>
int main(int argc, char** argv) {
    FILE* f = std::fopen(argv[1], "rb");
    uint nk = 0, nw = 0;
    std::fread(&nk, 4, 1, f);
    std::fread(&nw, 4, 1, f);
    std::vector<uint> rec(std::size_t(nk) * 9);
    std::fread(rec.data(), 4, rec.size(), f);
    std::vector<uint4> buf((nw + 3) / 4);
    std::fread(buf.data(), 4, nw, f);
    std::fclose(f);
    std::vector<uint> before(nw);
    std::memcpy(before.data(), buf.data(), std::size_t(nw) * 4);
    TableBlock& t = *reinterpret_cast<TableBlock*>(buf.data());
    unsigned long bad = 0, looked = 0, present = 0;
    std::vector<char> want_stamp((nw - 16) / 12, 0);
    for (uint i = 0; i < nk; i += 3) {
        const uint* k = &rec[std::size_t(i) * 9];
        const uint got = LOOKUP(k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], t);
        ++looked;
        if (got != k[8] && ++bad <= 4) std::printf("DIFF key %08x.. want %u got %u\n", k[0], k[8], got);
        if (!k[8]) continue;
        ++present;
        static const uint mul[8] = {0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du, 0x27D4EB2Fu,
                                    0x165667B1u, 0xD3A2646Du, 0xFD7046C5u, 0xB55A4F09u};
        uint h = 0;
        for (int q = 0; q < 8; ++q) h += k[q] * mul[q];
        const uint home = (h >> before[1]) & before[0];
        for (uint d = 0; d < 8; ++d) {
            const std::size_t s = (home + d) & before[0];
            if (std::memcmp(&before[16 + 12 * s], k, 32) == 0 && before[16 + 12 * s + 8]) { want_stamp[s] = 1; break; }
        }
    }
    const uint* after = reinterpret_cast<const uint*>(buf.data());
    unsigned long stamp_bad = 0, other_bad = 0, stamped = 0;
    for (uint w = 0; w < nw; ++w) {
        const bool stamp_word = w >= 16 && (w - 16) % 12 == 10;
        if (!stamp_word) { other_bad += after[w] != before[w]; continue; }
        const bool want = want_stamp[(w - 16) / 12];
        stamped += after[w] != 0;
        stamp_bad += want ? after[w] != 1u : after[w] != before[w];
    }
    std::printf("RESULT %lu lookups (%lu present), %lu differ; %lu slots stamped, %lu stamp words wrong, %lu other words "
                "changed\n", looked, present, bad, stamped, stamp_bad, other_bad);
    return bad || stamp_bad || other_bad ? 1 : 0;
}
"""


def shapes_of(paths, keep_const=False):
    shapes = {}
    for p in paths:
        text = gzip.open(p, "rt").read() if p.endswith(".gz") else open(p).read()
        if D.FNV_BASIS not in text:
            continue
        for window in (1, 2):
            for fn in D.lookup_functions(D.rewrite(text, window, stamp="all", keep_const=keep_const)[0]):
                if "_sw[" in fn:
                    shapes.setdefault(re.sub(r"\b_\d+(_mspeed)?\b", "_", fn), fn)
    if not shapes:
        raise SystemExit("no stamped lookup in the MSL given")
    return list(shapes.values())


def dumps(outdir, gen, keys, real):
    out = []
    for seed in (1, 2, 3):
        d = os.path.join(outdir, "dump%d" % seed)
        r = subprocess.run([gen, str(keys), str(seed), d] + ([real] if real else []), capture_output=True, text=True,
                           check=True)
        print(r.stdout.strip().splitlines()[-1], flush=True)
        out.append(d)
    return out


def cpu(a):
    os.makedirs(a.outdir, exist_ok=True)
    shapes = shapes_of(a.msl, a.keep_const)
    ds = dumps(a.outdir, a.gen, a.keys, a.real)
    bad = 0
    for n, fn in enumerate(shapes):
        name = re.match(r"uint (\w+)\(", fn.split("\n")[0]).group(1)
        body = re.sub(r"device \w+& ", "TableBlock& ", fn, count=1)
        src = os.path.join(a.outdir, "stamp%d.cpp" % n)
        open(src, "w").write(D.SHIM + "static " + body + "\n#define LOOKUP " + name + "\n" + DRIVER)
        subprocess.run(["clang++", "-std=c++17", "-O1", src, "-o", src[:-4]], check=True)
        for d in ds:
            r = subprocess.run([src[:-4], d], capture_output=True, text=True)
            print("shape %d %s: %s" % (n, os.path.basename(d), r.stdout.strip().splitlines()[-1]), flush=True)
            bad += r.returncode != 0
    for d in ds:
        os.remove(d)
    print("stamptest cpu: %d shapes x %d tables, %s" % (len(shapes), len(ds), "0 failed" if not bad else "%d FAILED" % bad))
    return 1 if bad else 0


GPU_KERNEL = """
kernel void k%(n)d(const device uint* keys [[buffer(0)]], device TableBlock& t [[buffer(1)]],
                  device uint* out [[buffer(2)]], constant uint& nk [[buffer(3)]], uint i [[thread_position_in_grid]])
{
    uint j = 3u * i;
    if (j >= nk)
    {
        return;
    }
    const device uint* k = keys + 9u * j;
    out[i] = %(fn)s(k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7], t);
}
"""


def gpu(a):
    os.makedirs(a.outdir, exist_ok=True)
    shapes = shapes_of(a.msl, a.keep_const)
    src = ["#include <metal_stdlib>", "using namespace metal;", "struct TableBlock", "{", "    uint _m0[1];", "};"]
    names = []
    for n, fn in enumerate(shapes):
        name = re.match(r"uint (\w+)\(", fn).group(1)
        body = re.sub(r"device \w+& ", "device TableBlock& ", fn, count=1)
        src.append(body.replace("uint " + name + "(", "static uint lk%d(" % n, 1))
        src.append(GPU_KERNEL % {"n": n, "fn": "lk%d" % n})
        names.append("k%d" % n)
    sp = os.path.join(a.outdir, "stampgpu.metal")
    open(sp, "w").write("\n".join(src) + "\n")
    slot = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tmem_slot.sh")
    bad = 0
    for d in dumps(a.outdir, a.gen, a.keys, a.real):
        r = subprocess.run([slot, a.probe, sp, d] + names, capture_output=True, text=True)
        print(r.stdout.strip(), flush=True)
        bad += r.returncode != 0
        os.remove(d)
        if r.returncode >= 2:
            print("stopped: probe error %d" % r.returncode)
            return 2
    print("stamptest gpu: %d shapes x 3 tables, %s" % (len(shapes), "0 failed" if not bad else "%d FAILED" % bad))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cpu", "gpu"])
    ap.add_argument("outdir")
    ap.add_argument("msl", nargs="+")
    ap.add_argument("--gen", required=True)
    ap.add_argument("--probe")
    ap.add_argument("--keys", type=int, default=40000)
    ap.add_argument("--real")
    ap.add_argument("--keep-const", action="store_true", help="the const_cast form (measurement variant)")
    a = ap.parse_args()
    return cpu(a) if a.cmd == "cpu" else gpu(a)


if __name__ == "__main__":
    sys.exit(main())
