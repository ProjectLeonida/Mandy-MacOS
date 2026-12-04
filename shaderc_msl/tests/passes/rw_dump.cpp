#include "msl_rewrite.h"

#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>

using namespace gta6rt;
using namespace gta6rt::msl;

static std::string q(const std::string& s) {
    if (s.size() > 200) {
        std::uint64_t h = 1469598103934665603ull;
        for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
        char b[64];
        std::snprintf(b, sizeof b, "#%zu:%016llx", s.size(), (unsigned long long)h);
        return b;
    }
    std::string o = "\"";
    for (char c : s) {
        if (c == '\n') o += "\\n";
        else if (c == '"' || c == '\\') o += std::string("\\") + c;
        else o += c;
    }
    return o + "\"";
}

template <typename F> static void guard(const char* what, F f) {
    try {
        f();
    } catch (const std::exception& e) {
        std::printf("%s EXC\n", what);
    }
}

static void dump(const std::string& s) {
    guard("trim", [&] { std::printf("trim %s\n", q(trim(s)).c_str()); });
    guard("split", [&] {
        const auto v = split_top_level(s);
        std::printf("split %zu", v.size());
        for (std::size_t i = 0; i < v.size() && i < 8; ++i) std::printf(" %s", q(v[i]).c_str());
        std::printf("\n");
    });
    guard("param", [&] {
        Param p;
        const bool r = parse_param(s.substr(0, 300), p);
        std::printf("param %d %s %s %s\n", int(r), q(p.decl).c_str(), q(p.attr).c_str(), q(p.name).c_str());
    });
    for (const char* qual : {"fragment", "[[mesh]]", "kernel", "vertex", "[[object]]"}) {
        for (const char* en : {"main0", "main1"}) {
            guard("entry", [&] {
                Entry e;
                std::string err;
                const bool r = find_entry(s, qual, en, e, err);
                std::printf("entry %s %s %d %s %s %zu %zu %zu %zu", qual, en, int(r), q(err).c_str(), q(e.out_type).c_str(), e.sig_begin,
                            e.open, e.close, e.params.size());
                for (const Param& p : e.params) std::printf(" [%s|%s|%s]", q(p.decl).c_str(), q(p.attr).c_str(), q(p.name).c_str());
                std::printf("\n");
            });
        }
    }
    guard("wg", [&] {
        const auto w = workgroup_size(s);
        if (w) std::printf("wg %u %u %u\n", (*w)[0], (*w)[1], (*w)[2]);
        else std::printf("wg none\n");
    });
    for (const char* n : {"main0_out", "main0_in", "spvPerVertex", "spvPerPrimitive", "Empty", "V", "P", "Push", "_9"}) {
        for (bool arrays : {false, true}) {
            guard("struct", [&] {
                std::vector<Member> m;
                std::string err;
                const bool r = struct_members(s, n, m, err, arrays);
                std::printf("struct %s %d %d %s %zu", n, int(arrays), int(r), q(err).c_str(), m.size());
                for (const Member& x : m)
                    std::printf(" [%s|%s|%s|%s|%d|%s]", q(x.type).c_str(), q(x.name).c_str(), q(x.attr).c_str(), q(x.array).c_str(),
                                vector_size(x.type), q(base_type(x.type)).c_str());
                std::printf("\n");
            });
        }
    }
    guard("mesh", [&] {
        const gpu::MeshEstimate e = estimate_mesh(s, "main0");
        std::printf("mesh %d %u %u %u %u %llu %s\n", int(e.parsed), e.max_vertices, e.max_primitives, e.vertex_scalars, e.primitive_scalars,
                    (unsigned long long)e.mesh_bytes, q(e.error).c_str());
    });
    for (const char* n : {"spvPerVertex", "V"})
        guard("unique", [&] { std::printf("unique %s %u\n", n, mesh_unique_scalars(s, n)); });
    for (const char* en : {"main0", "main1"}) {
        guard("d24", [&] {
            const D24Wrapper w = d24_fragment_wrapper(s, en);
            std::printf("d24 %s %d %s %s %s %u %d\n", en, int(w.ok), q(w.entry).c_str(), q(w.error).c_str(), q(w.source).c_str(), w.params_index,
                        int(w.shader_depth));
        });
    }
}

static const char* kFragment = R"MSL(#include <metal_stdlib>
using namespace metal;

struct main0_out
{
    float4 m_0 [[color(0)]];
    uint2 m_1 [[color(1)]];
    float gl_ClipDistance [[clip_distance]] [2];
    float gl_FragDepth [[depth(any)]];
};

struct main0_in
{
    float4 m_5 [[user(locn0)]];
    float3 m_6 [[user(locn1), flat]];
};

struct Empty
{
};

struct Push
{
    uint _m0[32];
    spvUnsafeArray<uint, 4> _m1;
};

fragment main0_out main0(main0_in in [[stage_in]], constant Push& _10 [[buffer(0)]], texture2d<float, access::read> _t [[texture(0)]], float4 gl_FragCoord [[position]])
{
    main0_out out = {};
    out.m_0 = in.m_5;
    return out;
}
)MSL";

static const char* kMesh = R"MSL(#include <metal_stdlib>
using namespace metal;

struct spvPerVertex
{
    float4 gl_Position [[position]];
    float4 m_3 [[user(locn0)]];
    float4x4 m_4 [[user(locn1)]];
    float gl_ClipDistance [[clip_distance]] [2];
    float gl_ClipDistance_0 [[user(clip0)]];
    float gl_ClipDistance_1 [[user(clip1)]];
};

struct spvPerPrimitive
{
    bool gl_CullPrimitiveEXT [[primitive_culled]];
    uint m_7 [[user(locn3), flat]];
};

using spvMesh_t = mesh<spvPerVertex, spvPerPrimitive, 128, 126, topology::triangle>;

constant uint3 gl_WorkGroupSize [[maybe_unused]] = uint3(128u, 1u, 1u);

[[mesh]] void main0(spvMesh_t spvMesh, constant Push& _10 [[buffer(0)]], uint gl_LocalInvocationIndex [[thread_index_in_threadgroup]])
{
}

kernel void main1(uint3 gl_GlobalInvocationID [[thread_position_in_grid]])
{
}
)MSL";

static std::string mutate(const std::string& base, std::mt19937& rng) {
    static const std::string pool[] = {"\n", " ", "\n\n", "fragment ", "[[mesh]] ", "main0", "main0(", "struct main0_out\n{\n", "\n};", "{", "}",
                                       "(", ")", "[[", "]]", ";", "kernel void main0 (", "gl_WorkGroupSize = uint3(4, 5u,6)", "mesh<",
                                       "mesh<V, P, 3, 4, topology::line>", "struct V\n{\n", "struct P\n{\n", "\t", ",", "<", ">", "x",
                                       "[[buffer(3)]]", "[[position]]", "float4 p [[depth(any)]];\n", "[99999999999999999999]", "[7]",
                                       "uint3(99999999999, 1u, 1u)", "[[early_fragment_tests]] ", "vertex ", "\r", "float c [[user(clip3)]];\n",
                                       "\n    float2 a [[user(locn9)]] [N];", " main1(", "__attribute__((always_inline)) "};
    std::string s = base;
    const int edits = 1 + int(rng() % 5);
    for (int e = 0; e < edits; ++e) {
        const std::size_t at = rng() % (s.size() + 1);
        if (rng() % 3 == 0 && at < s.size()) s.erase(at, 1 + rng() % 16);
        else s.insert(at, pool[rng() % (sizeof(pool) / sizeof(pool[0]))]);
    }
    return s;
}

int main(int argc, char** argv) {
    std::vector<std::string> bases = {kFragment, kMesh, "", "fragment main0_out main0(", "x fragment a fragment main0_out main0(float4 p [[position]])",
                                      "using t = mesh<V, P, 99999999999999999999, 2, topology::triangle>;\ngl_WorkGroupSize = uint3(99999999999999999999, 1, 1)"};
    for (int i = 1; i < argc; ++i) {
        std::ifstream in(argv[i]);
        std::stringstream ss;
        ss << in.rdbuf();
        bases.push_back(ss.str());
    }
    const int rounds = std::getenv("RW_ROUNDS") ? std::atoi(std::getenv("RW_ROUNDS")) : 400;
    for (std::size_t b = 0; b < bases.size(); ++b) {
        std::printf("== base %zu\n", b);
        dump(bases[b]);
        std::mt19937 rng(unsigned(b) * 7919u + 1u);
        const int n = bases[b].size() > 20000 ? rounds / 20 : rounds;
        for (int r = 0; r < n; ++r) {
            std::printf("== base %zu fuzz %d\n", b, r);
            dump(mutate(bases[b], rng));
        }
    }
    return 0;
}
