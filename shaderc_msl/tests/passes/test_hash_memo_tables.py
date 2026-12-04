import unittest

import sim
import synth

import mspeed_passes as MP

MAIN = """
static uint shim_tab[2048];
template <typename T> void shim_go(void (*f)(Mesh_t, const T&, const T&, uint), uint lane)
{
    Mesh_t m;
    f(m, *reinterpret_cast<const T*>(shim_tab), *reinterpret_cast<const T*>(shim_tab + 1024), lane);
}
int main(int argc, char** argv)
{
    uint s = argc > 1 ? uint(strtoul(argv[1], 0, 10)) : 1u;
    for (int i = 0; i < 2048; ++i)
    {
        s = s * 1664525u + 1013904223u;
        shim_tab[i] = s >> 8;
    }
    return shim::run([](uint lane) { shim_go(main0, lane); });
}
"""
ONES = ", ".join(["4294967295u"] * 4)
KEY = "_44[1u], _44[2u], _44[3u], _44[4u]"


def program(seed, second):
    msl = synth.program(seed)
    msl = msl.replace("const device _9& _10, uint gl_LocalInvocationIndex)", "const device _9& _10, const device _9& _11, uint gl_LocalInvocationIndex)")
    msl = msl.replace("const device _9& _10 [[buffer(0)]], ", "const device _9& _10 [[buffer(0)]], const device _9& _11 [[buffer(1)]], ")
    msl = msl.replace("_100(_20, _40, _44, _10, gl_LocalInvocationIndex);", "_100(_20, _40, _44, _10, _11, gl_LocalInvocationIndex);")
    case = "                case 0u:\n                {\n"
    add = ("                    uint _901 = _90(%s, %s, _10);\n                    uint _902 = _90(%s, %s, %s);\n"
           "                    _40[5u] = (_40[5u] ^ _901) + (_902 * 3u);\n") % (KEY, ONES, KEY, ONES, second)
    assert case in msl
    return msl.replace(case, case + add, 1)


class HashMemoTables(unittest.TestCase):
    def test_one_table(self):
        for seed in range(3):
            msl = program(seed, "_10")
            base, _ = sim.run(msl, seed, main=MAIN)
            new, info = MP.hash_memo(msl)
            self.assertEqual(info["memo"], 1)
            self.assertEqual(sim.run(new, seed, main=MAIN)[0], base)

    def test_two_tables(self):
        for seed in range(3):
            msl = program(seed, "_11")
            base, _ = sim.run(msl, seed, main=MAIN)
            new, info = MP.hash_memo(msl)
            self.assertEqual(sim.run(new, seed, main=MAIN)[0], base, "seed %d" % seed)
            self.assertEqual(new, msl)
            self.assertEqual(info["memo"], 0)


if __name__ == "__main__":
    unittest.main()
