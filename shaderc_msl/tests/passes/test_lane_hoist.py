import shutil
import unittest

import sim  # noqa: F401
import synth

import mspeed_passes2 as P2

CORE = "(gl_LocalInvocationID.x + (gl_LocalInvocationID.y * 128u)) + (gl_LocalInvocationID.z * 128u)"
SRC = """using namespace metal;

kernel void main0(device uint* _o [[buffer(0)]], uint3 gl_LocalInvocationID [[thread_position_in_threadgroup]])
{
    uint _441 = %(c)s;
    uint _442 = (%(c)s) & 63u;
    uint _5 = ((%(c)s) >> 6u) + (((%(c)s) & 63u) * 3u);
    _o[_441] = _442 + _5;
}
""" % {"c": CORE}


class LaneHoist(unittest.TestCase):
    def test_unit(self):
        new, info = P2.lane_hoist(SRC)
        self.assertEqual(info, {"functions": 1, "replaced": 4})
        self.assertIn("    const uint _mspeed_li0 = %s;" % CORE, new)
        self.assertIn("uint _441 = _mspeed_li0;", new)
        self.assertIn("uint _442 = _mspeed_lane0;", new)
        self.assertIn("uint _5 = _mspeed_wave0 + (_mspeed_lane0 * 3u);", new)
        self.assertEqual(new.count(CORE), 1)
        self.assertEqual(P2.lane_hoist(new)[0], new)

    def test_refusals(self):
        for src in (SRC.replace("    _o[_441]", "    gl_LocalInvocationID.x = 3u;\n    _o[_441]"),
                    SRC.replace("uint3 gl_LocalInvocationID [[", "uint gl_LocalInvocationID [["),
                    SRC.replace("uint _441 = %s;" % CORE, "uint _441 = 2u * %s;" % CORE)):
            new, info = P2.lane_hoist(src)
            self.assertEqual(new, src)
            self.assertIn("why", info)

    def test_sim(self):
        self.assertGreater(synth.sim_equal(self, lambda m: P2.lane_hoist(m)[0]), 4)

    @unittest.skipUnless(shutil.which("xcrun"), "no Metal")
    def test_gpu(self):
        self.assertGreater(synth.gpu_equal(self, lambda m: P2.lane_hoist(m)[0]), 4)


if __name__ == "__main__":
    unittest.main()
