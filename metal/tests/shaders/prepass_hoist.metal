#include <metal_stdlib>
using namespace metal;

struct PushBlock
{
    uint user[32];
    uint heap_lo;
    uint heap_hi;
    uint code_lo;
    uint code_hi;
};

constant uint3 gl_WorkGroupSize [[maybe_unused]] = uint3(64u, 1u, 1u);

static inline device uint* at(constant PushBlock& p, uint offset)
{
    const ulong base = (ulong(p.heap_hi) << 32) | ulong(p.heap_lo);
    return (device uint*)(base + ulong(offset));
}

kernel void cs_ph_args(constant PushBlock& push [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    if (i >= push.user[1])
        return;
    device uint* a = at(push, push.user[0]) + i * 4u;
    const uint g = i == push.user[2] ? push.user[3] : 1u + ((i + push.user[4]) * 5u) % 11u;
    a[0] = g;
    a[1] = 1u;
    a[2] = 1u;
    a[3] = 0u;
}

kernel void cs_ph_out(constant PushBlock& push [[buffer(0)]], uint3 g [[threadgroup_position_in_grid]],
                      uint l [[thread_index_in_threadgroup]])
{
    const uint idx = g.x * 64u + l;
    if (idx < push.user[2])
        at(push, push.user[0])[idx] = push.user[1] * 100003u + idx;
}
