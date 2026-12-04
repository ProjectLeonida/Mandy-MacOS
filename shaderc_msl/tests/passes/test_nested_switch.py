import unittest

import sim

import sstruct_passes as SP

MSL = """static inline __attribute__((always_inline))
void _100(threadgroup spvUnsafeArray<uint, 4>& _20, uint gl_LocalInvocationIndex)
{
    uint _30 = 0u;
    bool _31 = false;
    bool _32 = false;
    uint _34 = 0u;
    uint _41 = 0u;
    for (;;)
    {
        switch (_30)
        {
            case 0u:
            {
                switch (_30)
                {
                    case 0u:
                    {
                        _41 = _41 + 1u;
                        _30 = 7u;
                        break;
                    }
                    case 7u:
                    {
                        _41 = _41 + 2u;
                        _30 = 9u;
                        break;
                    }
                }
                break;
            }
            default:
            {
                _32 = true;
                break;
            }
        }
        bool _35 = _31;
        _31 = false;
        if (_35 && (_34 < 65536u))
        {
            _34++;
            continue;
        }
        break;
    }
}

[[mesh]] void main0(uint gl_LocalInvocationIndex [[thread_index_in_threadgroup]])
{
    threadgroup spvUnsafeArray<uint, 4> _20;
    _100(_20, gl_LocalInvocationIndex);
}
"""


class NestedSwitch(unittest.TestCase):
    def test_one_edit_per_case(self):
        new, info = SP.chain_segments_all(MSL)
        self.assertEqual(info["switches"], 2)
        self.assertEqual(new.count("_sstruct_chain++;"), 2)
        self.assertEqual(new.count("_31 = true;"), 2)
        self.assertEqual(info["chained"], 2)


if __name__ == "__main__":
    unittest.main()
