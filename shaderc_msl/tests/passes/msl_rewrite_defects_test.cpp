#include "msl_rewrite.h"
#include "gta6rt_metal/rect_list.h"

#include <cstdio>
#include <cstring>

using namespace gta6rt;
using namespace gta6rt::msl;

static int fails = 0;
static long checks = 0;

#define CHECK(c)                                                    \
    do {                                                            \
        ++checks;                                                   \
        if (!(c)) {                                                 \
            ++fails;                                                \
            std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); \
        }                                                           \
    } while (0)

static const char* kMesh = R"MSL(#include <metal_stdlib>
using namespace metal;

struct spvPerVertex
{
    float4 gl_Position [[position]];
    float4x4 m_1 [[user(locn1)]];
    float3x2 m_2 [[user(locn5)]];
};

struct spvPerPrimitive
{
    uint gl_PrimitiveID [[primitive_id]];
};

using spvMesh_t = mesh<spvPerVertex, spvPerPrimitive, 64, 126, topology::triangle>;
)MSL";

static const char* kFragment = R"MSL(#include <metal_stdlib>
using namespace metal;

struct main0_out
{
    float4 m_0 [[color(0)]];
};

struct main0_in
{
    float4 gl_FragCoord [[position]];
    float2 m_1 [[user(locn1)]];
};

fragment main0_out main0(main0_in in [[stage_in]], constant uint& _10 [[buffer(0)]])
{
    main0_out out = {};
    out.m_0 = float4(in.m_1, in.gl_FragCoord.z, 1.0);
    return out;
}
)MSL";

static const char* kVertex = R"MSL(#include <metal_stdlib>
using namespace metal;

struct main0_out
{
    float4 gl_Position [[position]];
};

struct main0_in
{
    float4x4 m_0 [[attribute(0)]];
};

vertex main0_out main0(main0_in in [[stage_in]])
{
    main0_out out = {};
    out.gl_Position = in.m_0[0];
    return out;
}
)MSL";

static int count(const std::string& s, const char* key) {
    int n = 0;
    for (std::size_t at = s.find(key); at != std::string::npos; at = s.find(key, at + 1)) ++n;
    return n;
}

static void matrix() {
    CHECK(vector_size("float4x4") == 16);
    CHECK(vector_size("half3x2") == 6);
    CHECK(base_type("float4x4") == "float");
    CHECK(base_type("half2x3") == "half");
    CHECK(vector_size("float4") == 4 && base_type("float4") == "float");
    CHECK(vector_size("packed_float3") == 3 && base_type("packed_float3") == "packed_float");
    CHECK(vector_size("uint") == 1 && base_type("uint") == "uint");
    const gpu::MeshEstimate e = estimate_mesh(kMesh, "main0");
    CHECK(e.parsed && e.vertex_scalars == 4 + 16 + 6 && e.primitive_scalars == 1);
    CHECK(e.mesh_bytes == 64ull * 16ull * 7ull);
    CHECK(mesh_unique_scalars(kMesh, "spvPerVertex") == 4 + 16 + 6);
}

static void d24() {
    const D24Wrapper w = d24_fragment_wrapper(kFragment, "main0");
    CHECK(w.ok && w.entry == "main0_d24");
    CHECK(count(w.source, "[[position]]") == 1);
    CHECK(w.source.find("gta6rt_fc") == std::string::npos);
    CHECK(w.source.find("const float gta6rt_z = in.gl_FragCoord.z;") != std::string::npos);
}

static void rect_input() {
    const rect::WrapperInput in[1] = {{0, 2, 0, 0}};
    const rect::WrapperResult r = rect::generate_rect_wrapper(kVertex, "main0", in);
    CHECK(!r.ok && r.error.find("not generated") != std::string::npos);
}

int main(int argc, char** argv) {
    const char* what = argc > 1 ? argv[1] : "";
    if (!std::strcmp(what, "matrix")) matrix();
    if (!std::strcmp(what, "d24")) d24();
    if (!std::strcmp(what, "rect")) rect_input();
    std::printf("%ld checks, %d failed\n", checks, fails);
    return fails || !checks ? 1 : 0;
}
