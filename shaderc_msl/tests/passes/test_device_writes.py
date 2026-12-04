import os
import unittest

import sim  # noqa: F401
import synth

import mspeed_passes as MP

STRUCTS = """template<typename T, size_t Num>
struct spvUnsafeArray
{
    T elements[Num ? Num : 1];

    thread T& operator [] (size_t pos) thread
    {
        return elements[pos];
    }
    constexpr const thread T& operator [] (size_t pos) const thread
    {
        return elements[pos];
    }

    device T& operator [] (size_t pos) device
    {
        return elements[pos];
    }
    constexpr const device T& operator [] (size_t pos) const device
    {
        return elements[pos];
    }
};

struct spvDescriptorSetBuffer0
{
    device uint* m_buf [[id(0)]];
    device atomic_uint* m_abuf [[id(1)]];
    const device uint* m_ro [[id(2)]];
};

struct _78
{
    uint m_buf[4];
};

"""
BASE = "spvBase(_10)"
WRITES = {
    "cast_deref": ["*((device uint*)(%s + 16ul)) = _40[1u];" % BASE],
    "cast_index": ["((device uint*)(%s))[_44[2u] & 3u] = _40[1u];" % BASE],
    "cast_compound": ["((device uint*)(%s))[0u] += 1u;" % BASE],
    "cast_bare_deref": ["*(device uint*)(%s) = 5u;" % BASE],
    "cast_arrow": ["((device _78*)(%s))->m_buf[1u] = 2u;" % BASE],
    "cast_increment": ["((device uint*)(%s))[1u]++;" % BASE],
    "cast_local": ["device uint* _905 = (device uint*)(%s);" % BASE, "_905[1u] = 2u;"],
    "cast_ref": ["device uint& _905 = *(device uint*)(%s);" % BASE, "_905 = 2u;"],
    "cast_helper": ["_95w((device uint*)(%s), 3u);" % BASE],
    "member_index": ["_12.m_buf[_44[1u] & 7u] = _40[2u];"],
    "member_deref": ["*_12.m_buf = _40[2u];"],
    "member_atomic": ["atomic_fetch_or_explicit(&_12.m_abuf[3u], 1u, memory_order_relaxed);"],
    "member_local": ["device uint* _906 = _12.m_buf + 4u;", "_906[0u] = 1u;"],
    "member_or": ["_12.m_buf[1u] |= 4u;"],
    "member_shift": ["_12.m_buf[1u] <<= 1u;"],
    "member_prefix": ["++_12.m_buf[2u];"],
}
READS = {
    "cast_deref": ["_40[1u] = *((device uint*)(%s + 16ul));" % BASE],
    "cast_index": ["uint _906 = ((device uint*)(%s))[_44[2u] & 3u];" % BASE, "_40[1u] = _906;"],
    "cast_arrow": ["_40[1u] = ((device _78*)(%s))->m_buf[1u];" % BASE],
    "cast_arg": ["_40[1u] = max(*((device uint*)(%s)), ((device uint*)(%s))[1u] + 1u);" % (BASE, BASE)],
    "cast_local": ["device uint* _905 = (device uint*)(%s);" % BASE, "_40[3u] = _905[1u] + 1u;"],
    "cast_helper": ["_40[3u] = _95r((device uint*)(%s));" % BASE],
    "member_index": ["_40[2u] = _12.m_buf[_44[1u] & 7u];"],
    "member_deref": ["_40[2u] = *_12.m_buf;"],
    "member_atomic": ["_40[4u] = atomic_load_explicit(&_12.m_abuf[1u], memory_order_relaxed);"],
    "member_const": ["_40[4u] = _12.m_ro[1u];"],
    "member_compare": ["bool _908 = _12.m_buf[0u] <= 3u;", "_40[1u] = (_12.m_buf[1u] >= _44[2u]) ? 1u : 0u;"],
    "other_struct": ["_78 _907;", "_907.m_buf[1u] = 3u;", "_40[5u] = _907.m_buf[1u];"],
}
HELPERS = """static inline __attribute__((always_inline))
void _95w(device uint* _96, uint _97)
{
    _96[0u] = _97;
}

static inline __attribute__((always_inline))
uint _95r(const device uint* _96)
{
    return _96[0u];
}

"""


def program(lines):
    msl = synth.program(3)
    msl = msl.replace("using namespace metal;\n\n", "using namespace metal;\n\n" + STRUCTS, 1)
    msl = msl.replace("static inline __attribute__((always_inline))\nvoid _100(", HELPERS + "static inline __attribute__((always_inline))\nvoid _100(", 1)
    msl = msl.replace("const device _9& _10, uint gl_LocalInvocationIndex)", "const device _9& _10, constant spvDescriptorSetBuffer0& _12, uint gl_LocalInvocationIndex)")
    msl = msl.replace("const device _9& _10 [[buffer(0)]], ", "const device _9& _10 [[buffer(0)]], constant spvDescriptorSetBuffer0& _12 [[buffer(1)]], ")
    msl = msl.replace("_100(_20, _40, _44, _10, gl_LocalInvocationIndex);", "_100(_20, _40, _44, _10, _12, gl_LocalInvocationIndex);")
    case = "                case 0u:\n                {\n"
    assert case in msl
    return msl.replace(case, case + "".join(" " * 20 + l + "\n" for l in lines), 1)


class DeviceWrites(unittest.TestCase):
    def setUp(self):
        os.environ["GTA6RT_MSPEED_STRICT_WRITES"] = "1"

    def tearDown(self):
        os.environ.pop("GTA6RT_MSPEED_STRICT_WRITES", None)

    def test_off_by_default(self):
        os.environ.pop("GTA6RT_MSPEED_STRICT_WRITES", None)
        for name in ("cast_deref", "member_index"):
            self.assertFalse(MP.device_writes(program(WRITES[name])), name)

    def test_plain(self):
        msl = program([])
        self.assertFalse(MP.device_writes(msl))
        self.assertGreater(MP.chain_segments(msl)[1]["chained"], 0)

    def test_writes(self):
        for name, lines in sorted(WRITES.items()):
            msl = program(lines)
            self.assertTrue(MP.device_writes(msl), name)
            self.assertEqual(MP.chain_segments(msl), (msl, {"chained": 0, "why": "device or texture writes"}), name)
            self.assertEqual(MP.barrier_tg_only(msl), (msl, {"barriers_narrowed": 0}), name)

    def test_reads(self):
        narrowed = MP.barrier_tg_only(program([]))[1]["barriers_narrowed"]
        self.assertGreater(narrowed, 0)
        for name, lines in sorted(READS.items()):
            msl = program(lines)
            self.assertFalse(MP.device_writes(msl), name)
            info = MP.chain_segments(msl)[1]
            self.assertNotIn("why", info, name)
            self.assertGreater(info["chained"], 0, name)
            self.assertEqual(MP.barrier_tg_only(msl)[1]["barriers_narrowed"], narrowed, name)


if __name__ == "__main__":
    unittest.main()
