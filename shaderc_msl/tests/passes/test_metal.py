import concurrent.futures as cf
import os
import shutil
import unittest

import corpus
import mtl

import speckle_msl as S

N = int(os.environ.get("MSL_PASSES_METAL_N", "1"))
HAVE = shutil.which("xcrun") is not None

TEX = """#include <metal_stdlib>

using namespace metal;

struct _7
{
    texture2d<uint, access::write> _m0[4];
};

struct _8
{
    _7 _m1[2];
};

kernel void main0(const device _7& spvDescriptorSet0 [[buffer(1)]], const device _8* _a [[buffer(2)]], array<texture2d<uint, access::write>, 4> _tex [[texture(0)]], uint2 gl_GlobalInvocationID [[thread_position_in_grid]])
{
    uint _lo = gl_GlobalInvocationID.x * 3u;
    uint _hi = gl_GlobalInvocationID.y;
    uint _x = gl_GlobalInvocationID.x;
    uint _y[3] = { 0u, 1u, 2u };
    uint _idx[4] = { 0u, 1u, 2u, 3u };
    spvDescriptorSet0._m0[_idx[1]].write(uint4(_lo, _hi, 1554098973u, 1688666460u), uint2(_x, uint(_y[2])));
    _a[1]._m1[_idx[0]]._m0[2].write(uint4(_lo, _hi, 1554098974u, 1688666460u), uint2(_x, uint(_y[1])));
    _tex[0].write(uint4(1u, 2u, 3u, 4u), uint2(0u));
}
"""


@unittest.skipUnless(HAVE, "no xcrun")
class Metal(unittest.TestCase):
    def test_every_pass_compiles(self):
        jobs, skipped = [], 0
        for name, msl, kind in corpus.programs(N):
            jobs.append((name, "source", msl))
            for vn, fn in corpus.variants().items():
                t, err = corpus.guarded(fn, msl)
                if err:
                    self.assertTrue(kind == "dup" and "no dispatch switch" in err, "%s %s: %s" % (name, vn, err))
                    skipped += 1
                    continue
                if t != msl:
                    jobs.append((name, vn, t))
        bad = []
        with cf.ThreadPoolExecutor(1) as ex:
            for (name, vn, t), r in zip(jobs, ex.map(lambda j: mtl.compile_msl(j[2]), jobs)):
                if r[0] is None:
                    bad.append("%s %s: %s" % (name, vn, r[1][:800]))
        self.assertEqual(bad, [], "\n".join(bad[:4]))
        self.assertGreater(len(jobs), 100)

    def test_atomic64_texture_compiles(self):
        lib, err, dt, size = mtl.compile_text(TEX)
        self.assertIsNotNone(lib, err)
        out, n = S.atomic64_texture(TEX)
        self.assertEqual(n, 2)
        lib, err, dt, size = mtl.compile_text(out)
        self.assertIsNotNone(lib, err)


if __name__ == "__main__":
    unittest.main()
