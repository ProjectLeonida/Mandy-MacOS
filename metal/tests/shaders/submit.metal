#include <metal_stdlib>
using namespace metal;

template<typename T>
struct spvDescriptor
{
    T value;
};

template<typename T>
struct spvDescriptorArray
{
    spvDescriptorArray(const device spvDescriptor<T>* ptr_) : ptr(&ptr_->value) {}
    const device T& operator [] (size_t i) const { return ptr[i]; }
    const device T* ptr;
};

struct PushBlock
{
    uint user[32];
    uint heap_lo;
    uint heap_hi;
    uint code_lo;
    uint code_hi;
};

struct spvDescriptorSetBuffer1
{
    spvDescriptor<texture2d<float>> images [[id(0)]][1];
};

struct spvDescriptorSetBuffer2
{
    spvDescriptor<sampler> samplers [[id(0)]][1];
};

struct spvDescriptorSetBuffer3
{
    spvDescriptor<texture2d<float>> images [[id(0)]][1];
};

struct vs_in
{
    float2 pos [[attribute(0)]];
    float2 uv [[attribute(1)]];
};

struct vs_out
{
    float2 uv [[user(locn0)]];
    float4 tint [[user(locn1)]];
    float4 gl_Position [[position]];
};

static inline float4 rect_of(constant PushBlock& push)
{
    return float4(as_type<float>(push.user[0]), as_type<float>(push.user[1]), as_type<float>(push.user[2]),
                  as_type<float>(push.user[3]));
}

static inline float4 tint_of(constant PushBlock& push)
{
    return float4(as_type<float>(push.user[5]), as_type<float>(push.user[6]), as_type<float>(push.user[7]),
                  as_type<float>(push.user[8]));
}

static inline vs_out place(vs_in in, constant PushBlock& push)
{
    const float4 r = rect_of(push);
    vs_out out = {};
    out.gl_Position = float4(mix(r.xy, r.zw, in.pos), as_type<float>(push.user[4]), 1.0);
    out.uv = in.uv;
    out.tint = tint_of(push);
    return out;
}

vertex vs_out vs_plain(vs_in in [[stage_in]], constant PushBlock& push [[buffer(0)]])
{
    return place(in, push);
}

vertex vs_out vs_table(vs_in in [[stage_in]], constant PushBlock& push [[buffer(0)]],
                       const device spvDescriptorSetBuffer3& spvDescriptorSet3 [[buffer(1)]])
{
    spvDescriptorArray<texture2d<float>> images {spvDescriptorSet3.images};
    vs_out out = place(in, push);
    out.tint *= images[push.user[11]].read(uint2(1, 1));
    return out;
}

vertex vs_out vs_table0(vs_in in [[stage_in]], const device spvDescriptorSetBuffer1& spvDescriptorSet1 [[buffer(1)]],
                        constant PushBlock& push [[buffer(2)]])
{
    spvDescriptorArray<texture2d<float>> images {spvDescriptorSet1.images};
    vs_out out = place(in, push);
    out.tint *= images[push.user[9]].read(uint2(2, 2));
    return out;
}

struct ps_in
{
    float2 uv [[user(locn0)]];
    float4 tint [[user(locn1)]];
};

struct ps_out
{
    float4 color [[color(0)]];
};

fragment ps_out ps_tint(ps_in in [[stage_in]])
{
    ps_out out = {};
    out.color = in.tint;
    return out;
}

fragment ps_out ps_tex(ps_in in [[stage_in]], const device spvDescriptorSetBuffer1& spvDescriptorSet1 [[buffer(1)]],
                       const device spvDescriptorSetBuffer2& spvDescriptorSet2 [[buffer(2)]],
                       constant PushBlock& push [[buffer(3)]])
{
    spvDescriptorArray<texture2d<float>> images {spvDescriptorSet1.images};
    spvDescriptorArray<sampler> samplers {spvDescriptorSet2.samplers};
    ps_out out = {};
    out.color = images[push.user[9]].sample(samplers[push.user[10]], in.uv) * in.tint;
    return out;
}

fragment ps_out ps_tex2(ps_in in [[stage_in]], constant PushBlock& push [[buffer(0)]],
                        const device spvDescriptorSetBuffer3& spvDescriptorSet3 [[buffer(1)]],
                        const device spvDescriptorSetBuffer2& spvDescriptorSet2 [[buffer(2)]])
{
    spvDescriptorArray<texture2d<float>> images {spvDescriptorSet3.images};
    spvDescriptorArray<sampler> samplers {spvDescriptorSet2.samplers};
    ps_out out = {};
    out.color = images[push.user[11]].sample(samplers[push.user[10]], in.uv) * in.tint;
    return out;
}

fragment ps_out ps_push1(ps_in in [[stage_in]], constant PushBlock& push [[buffer(1)]])
{
    ps_out out = {};
    out.color = in.tint * float4(as_type<float>(push.user[12]), as_type<float>(push.user[13]),
                                 as_type<float>(push.user[14]), 1.0);
    return out;
}

fragment ps_out ps_two(ps_in in [[stage_in]], const device spvDescriptorSetBuffer3& spvDescriptorSet3 [[buffer(1)]],
                       const device spvDescriptorSetBuffer1& spvDescriptorSet1 [[buffer(2)]],
                       constant PushBlock& push [[buffer(3)]])
{
    spvDescriptorArray<texture2d<float>> first {spvDescriptorSet1.images};
    spvDescriptorArray<texture2d<float>> second {spvDescriptorSet3.images};
    ps_out out = {};
    out.color = (first[push.user[9]].read(uint2(0, 0)) + second[push.user[11]].read(uint2(3, 3))) * 0.5 * in.tint;
    return out;
}

struct spvPerVertex
{
    float4 gl_Position [[position]];
    float2 uv [[user(locn0)]];
    float4 tint [[user(locn1)]];
};

struct spvPerPrimitive
{
    bool gl_CullPrimitiveEXT [[primitive_culled]];
};

using spvMesh_t = mesh<spvPerVertex, spvPerPrimitive, 4, 2, topology::triangle>;

constant uint3 gl_WorkGroupSize [[maybe_unused]] = uint3(4u, 1u, 1u);

[[mesh]] void ms_table(constant PushBlock& push [[buffer(0)]],
                       const device spvDescriptorSetBuffer3& spvDescriptorSet3 [[buffer(1)]],
                       uint lid [[thread_index_in_threadgroup]], spvMesh_t spvMesh)
{
    spvDescriptorArray<texture2d<float>> images {spvDescriptorSet3.images};
    const float4 r = rect_of(push);
    const float2 c[4] = {float2(0, 0), float2(1, 0), float2(1, 1), float2(0, 1)};
    if (lid < 4u)
    {
        spvPerVertex v;
        v.gl_Position = float4(mix(r.xy, r.zw, c[lid]), as_type<float>(push.user[4]), 1.0);
        v.uv = c[lid];
        v.tint = tint_of(push) * images[push.user[11]].read(uint2(1, 2));
        spvMesh.set_vertex(lid, v);
    }
    if (lid < 2u)
    {
        spvPerPrimitive p;
        p.gl_CullPrimitiveEXT = false;
        spvMesh.set_primitive(lid, p);
        spvMesh.set_index(lid * 3u + 0u, 0u);
        spvMesh.set_index(lid * 3u + 1u, lid == 0u ? 1u : 2u);
        spvMesh.set_index(lid * 3u + 2u, lid == 0u ? 2u : 3u);
    }
    if (lid == 0u)
        spvMesh.set_primitive_count(2u);
}

kernel void cs_tint(constant PushBlock& push [[buffer(0)]],
                    const device spvDescriptorSetBuffer1& spvDescriptorSet1 [[buffer(1)]],
                    uint i [[thread_position_in_grid]])
{
    if (i >= push.user[2])
        return;
    spvDescriptorArray<texture2d<float>> images {spvDescriptorSet1.images};
    const ulong base = (ulong(push.heap_hi) << 32) | ulong(push.heap_lo);
    device uint* dst = (device uint*)(base + ulong(push.user[1]));
    const float4 c = images[push.user[9]].read(uint2(i & 3u, 0u));
    dst[i] = push.user[0] + i + uint(c.x * 255.0 + 0.5);
}
