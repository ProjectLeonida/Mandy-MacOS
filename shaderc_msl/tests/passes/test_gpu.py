import os
import struct
import sys
import tempfile
import unittest

import corpus
import mtl
import sim

N = int(os.environ.get("MSL_PASSES_GPU_N", "1"))
DUP = int(os.environ.get("MSL_PASSES_DUP_SEEDS", "40"))
HAVE = sys.platform == "darwin"


def sim_words(msl, seed):
    out, _ = sim.run(msl, seed, seed == 0)
    w = [0xDEADBEEF] * mtl.WORDS
    for line in out.splitlines():
        lane, i, v = map(int, line.split())
        w[lane * 32 + i if i < 1000 else 4096 + i - 1000] = v
    return w


@unittest.skipUnless(HAVE, "no Metal")
class Gpu(unittest.TestCase):
    def test_every_pass_equal(self):
        bad, runs, skipped = [], 0, 0
        for pi, (name, msl, kind) in enumerate(corpus.programs(N)):
            names, libs = ["source", "source again"], []
            texts = [msl, msl]
            for vn, fn in corpus.variants().items():
                t, err = corpus.guarded(fn, msl)
                if err or t == msl:
                    skipped += 1
                    continue
                names.append(vn)
                texts.append(t)
            for t in texts:
                lib, err, dt, size = mtl.compile_msl(t)
                self.assertIsNotNone(lib, "%s: %s" % (name, err[:500]))
                libs.append(lib)
            seed = pi + 1
            with tempfile.NamedTemporaryFile(dir=mtl.BUILD, suffix=".bin") as f:
                diffs, _ = mtl.gpu(libs, [seed, 1000 + seed, "z"], regs=4096, dump=f.name)
                got = struct.unpack("<%dI" % (4 * mtl.WORDS), f.read())
            want = sim_words(msl, seed)
            for g in range(4):
                self.assertEqual(list(got[g * mtl.WORDS:(g + 1) * mtl.WORDS]), want, "%s: GPU and simulator differ, group %d" % (name, g))
            for (s, v), (all_, regs) in sorted(diffs.items()):
                runs += 1
                want_ = "all" if v == 1 else corpus.expect(name, names[v])
                ok = {"all": all_ == 0, "regs": regs == 0, "differs": all_ > 0}[want_]
                if not ok:
                    bad.append("%s %s seed %s: %d words differ, %d in registers (want %s)" % (name, names[v], s, all_, regs, want_))
        self.assertEqual(bad, [], "\n".join(bad[:10]))
        self.assertGreater(runs, 300)

    def test_dup_reads(self):
        import synth
        import synth_dup
        import test_dup_reads
        import mspeed_passes as MP
        progs = [("fixed", test_dup_reads.fixed())] + [("dup%d" % s, synth_dup.program(s)) for s in range(DUP)]
        progs += [("hash%d" % s, synth.program(s, kinds=corpus.HASH)) for s in range(4)]
        progs += [("memo%d" % s, MP.hash_memo(synth.program(s, kinds=corpus.HASH))[0]) for s in range(4)]
        hits, bad = 0, []
        for i in range(0, len(progs), 8):
            libs, names = [], []
            for name, msl in progs[i:i + 8]:
                new, info = MP.dup_reads(msl)
                hits += info["dup_reads"]
                for t in (msl, new):
                    lib, err, dt, size = mtl.compile_msl(t)
                    self.assertIsNotNone(lib, "%s: %s" % (name, err[:500]))
                    libs.append(lib)
                names.append(name)
            for j, name in enumerate(names):
                diffs, _ = mtl.gpu(libs[2 * j:2 * j + 2], [i + j + 1, "z"])
                bad += ["%s seed %s: %d words differ" % (name, s, a) for (s, v), (a, r) in diffs.items() if a]
        self.assertEqual(bad, [], "\n".join(bad[:10]))
        self.assertGreater(hits, 2 * DUP)

    def test_sext48_values(self):
        import mspeed_passes as MP
        src = ("#include <metal_stdlib>\n\nusing namespace metal;\n\n"
               "kernel void main0(const device uint* _i [[buffer(0)]], device uint* _o [[buffer(1)]], uint _g [[thread_position_in_grid]], "
               "uint _mg [[threadgroup_position_in_grid]], uint _l [[thread_index_in_threadgroup]])\n{\n"
               "    uint _n = 0u;\n"
               "    for (uint _k = 0u; _k < 256u; _k++)\n    {\n"
               "        uint _h = (_g * 256u + _k) * 2654435761u;\n"
               "        uint _a = _i[_k & 1023u] ^ (_h >> 3u);\n"
               "        uint _b = (_k < 64u) ? ((_k & 1u) ? (0x7fffu + _k) : (0x8000u ^ (_g << 16u))) : (_h ^ _i[(_k * 7u) & 1023u]);\n"
               "        ulong _x = (ulong(_b) << 32ul) | ulong(_a);\n"
               "        ulong _y = ulong(long(_x << ulong(16u)) >> long(16u));\n"
               "        ulong _z = ulong(long(_x << ulong(16u)) >> long(16u));\n"
               "        _n += (_y != _z) ? 1u : 0u;\n"
               "        _n += (uint(_y >> 47ul) == ((_b & 0x8000u) != 0u ? 131071u : 0u)) ? 0u : 1000u;\n"
               "    }\n"
               "    _o[_mg * %du + _l] = _n;\n}\n" % mtl.WORDS)
        half = src.replace("ulong _z = ulong(long(_x << ulong(16u)) >> long(16u));", "ulong _z = 0ul;")
        new, info = MP.sext48(half)
        self.assertEqual(info["sext48"], 1)
        new = new.replace("ulong _z = 0ul;", "ulong _z = ulong(long(_x << ulong(16u)) >> long(16u));")
        lib, err, dt, size = mtl.compile_text(new)
        self.assertIsNotNone(lib, err)
        with tempfile.NamedTemporaryFile(dir=mtl.BUILD, suffix=".bin") as f:
            mtl.gpu([lib], [1, 2], dump=f.name)
            got = struct.unpack("<%dI" % (4 * mtl.WORDS), f.read())
        self.assertEqual([got[g * mtl.WORDS + l] for g in range(4) for l in range(128)], [0] * 512)


if __name__ == "__main__":
    unittest.main()
