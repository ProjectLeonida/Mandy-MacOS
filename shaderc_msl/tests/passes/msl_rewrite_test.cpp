#include "msl_rewrite.h"

#include <cstdio>
#include <fstream>
#include <random>
#include <regex>
#include <sstream>

using namespace gta6rt;
using namespace gta6rt::msl;

namespace ref {

bool struct_members(const std::string& src, const std::string& name, std::vector<Member>& out, std::string& err,
                    bool allow_arrays) {
    const std::regex head("(^|\\n)struct " + name + "\\s*\\n\\{\\n");
    std::smatch m;
    if (!std::regex_search(src, m, head)) {
        err = "struct " + name + " not found";
        return false;
    }
    const std::size_t begin = std::size_t(m.position(0) + m.length(0));
    const std::size_t end = src.find("\n};", begin);
    if (end == std::string::npos) {
        err = "struct " + name + " not closed";
        return false;
    }
    std::istringstream body(src.substr(begin, end - begin));
    std::string line;
    const std::regex row("^\\s*([A-Za-z_][\\w:<>, ]*?)\\s+(\\w+)\\s*(\\[\\[([^\\]]*)\\]\\])?\\s*(\\[[^\\]]*\\])?\\s*;\\s*$");
    while (std::getline(body, line)) {
        if (trim(line).empty() || trim(line).rfind("//", 0) == 0) continue;
        std::smatch r;
        if (!std::regex_match(line, r, row)) {
            err = "struct " + name + ": cannot parse '" + trim(line) + "'";
            return false;
        }
        if (r[5].matched && !allow_arrays) {
            err = "struct " + name + ": array member '" + r[2].str() + "' not supported";
            return false;
        }
        out.push_back({trim(r[1].str()), r[2].str(), r[4].matched ? trim(r[4].str()) : "", r[5].matched ? r[5].str() : ""});
    }
    return true;
}

bool find_entry(const std::string& msl, const std::string& qualifier, const std::string& entry, Entry& out,
                std::string& err) {
    std::string q;
    for (char c : qualifier) {
        if (c == '[' || c == ']') q += '\\';
        q += c;
    }
    const std::regex sig("(^|\\n)([^\\n]*?)" + q + "\\s+([\\w:<>]+)\\s+" + entry + "\\s*\\(");
    std::smatch m;
    if (!std::regex_search(msl, m, sig)) {
        err = qualifier + " entry '" + entry + "' not found";
        return false;
    }
    out.out_type = m[3].str();
    out.sig_begin = std::size_t(m.position(2));
    out.open = std::size_t(m.position(0) + m.length(0)) - 1;
    int depth = 0;
    std::size_t close = out.open;
    for (; close < msl.size(); ++close) {
        if (msl[close] == '(') ++depth;
        if (msl[close] == ')' && --depth == 0) break;
    }
    if (close >= msl.size()) {
        err = "unbalanced entry signature";
        return false;
    }
    out.close = close;
    for (const std::string& p : split_top_level(msl.substr(out.open + 1, close - out.open - 1))) {
        Param prm;
        if (!parse_param(p, prm)) {
            err = "cannot parse parameter '" + p + "'";
            return false;
        }
        out.params.push_back(prm);
    }
    return true;
}

std::optional<std::array<std::uint32_t, 3>> workgroup_size(const std::string& msl) {
    const std::regex re("gl_WorkGroupSize\\s*(\\[\\[maybe_unused\\]\\])?\\s*=\\s*uint3\\(\\s*(\\d+)u?\\s*,\\s*(\\d+)u?\\s*,\\s*(\\d+)u?\\s*\\)");
    std::smatch m;
    if (!std::regex_search(msl, m, re)) return std::nullopt;
    return std::array<std::uint32_t, 3>{std::uint32_t(std::stoul(m[2].str())), std::uint32_t(std::stoul(m[3].str())),
                                        std::uint32_t(std::stoul(m[4].str()))};
}

bool mesh_decl(const std::string& msl, std::string& v, std::string& p, std::uint32_t& nv, std::uint32_t& np) {
    const std::regex decl("mesh<\\s*(\\w+)\\s*,\\s*(\\w+)\\s*,\\s*(\\d+)\\s*,\\s*(\\d+)\\s*,\\s*topology::(\\w+)\\s*>");
    std::smatch m;
    if (!std::regex_search(msl, m, decl)) return false;
    v = m[1].str();
    p = m[2].str();
    nv = std::uint32_t(std::stoul(m[3].str()));
    np = std::uint32_t(std::stoul(m[4].str()));
    return true;
}

}

static int fails = 0;
static long checks = 0;

#define CHECK(c)                                              \
    do {                                                      \
        ++checks;                                             \
        if (!(c)) {                                           \
            ++fails;                                          \
            if (fails < 20) printf("FAIL %s:%d %s\n", __FILE__, __LINE__, #c); \
        }                                                     \
    } while (0)

static bool same(const std::vector<Member>& a, const std::vector<Member>& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (a[i].type != b[i].type || a[i].name != b[i].name || a[i].attr != b[i].attr || a[i].array != b[i].array) return false;
    return true;
}

static void compare_all(const std::string& s, bool known_fix);

static void compare(const std::string& s, bool known_fix = false) {
    try {
        compare_all(s, known_fix);
    } catch (const std::exception& e) {
        ++checks;
        ++fails;
        if (fails < 20) printf("FAIL exception %s\n", e.what());
    }
}

static void compare_all(const std::string& s, bool known_fix) {
    for (const char* q : {"fragment", "[[mesh]]", "kernel", "vertex"}) {
        for (const char* en : {"main0", "main1"}) {
            Entry a, b;
            std::string ea, eb;
            const bool ra = find_entry(s, q, en, a, ea), rb = ref::find_entry(s, q, en, b, eb);
            CHECK(ra == rb);
            CHECK(ea == eb);
            if (ra && rb) {
                CHECK(a.out_type == b.out_type && a.sig_begin == b.sig_begin && a.open == b.open && a.close == b.close);
                CHECK(a.params.size() == b.params.size());
                for (std::size_t i = 0; i < a.params.size() && i < b.params.size(); ++i)
                    CHECK(a.params[i].decl == b.params[i].decl && a.params[i].attr == b.params[i].attr && a.params[i].name == b.params[i].name);
            }
        }
    }
    try {
        const auto want = ref::workgroup_size(s);
        CHECK(workgroup_size(s) == want);
    } catch (const std::exception&) {
        CHECK(!workgroup_size(s));
    }
    for (const char* n : {"main0_out", "main0_in", "spvPerVertex", "spvPerPrimitive", "Empty", "main0"}) {
        for (bool arrays : {false, true}) {
            std::vector<Member> a, b;
            std::string ea, eb;
            const bool ra = struct_members(s, n, a, ea, arrays), rb = ref::struct_members(s, n, b, eb, arrays);
            if (known_fix && ra && a.empty() && !rb && s.find(std::string("struct ") + n) != std::string::npos) continue;
            CHECK(ra == rb);
            CHECK(ea == eb);
            CHECK(same(a, b));
        }
    }
    std::string v, p;
    std::uint32_t nv = 0, np = 0;
    const gpu::MeshEstimate e = estimate_mesh(s, "main0");
    (void)mesh_unique_scalars(s, "spvPerVertex");
    bool has = false;
    try {
        has = ref::mesh_decl(s, v, p, nv, np);
    } catch (const std::exception&) {
        CHECK(!e.parsed && !e.error.empty());
        return;
    }
    if (!has) {
        CHECK(!e.parsed && e.error == "no mesh<V, P, nv, np, topology> declaration");
    } else {
        std::vector<Member> vm, pm;
        std::string err;
        const bool ok = ref::struct_members(s, v, vm, err, true) && ref::struct_members(s, p, pm, err, true);
        bool bounds = true;
        for (const std::vector<Member>* l : {&vm, &pm})
            for (const Member& x : *l)
                if (!x.array.empty() && x.attr != "primitive_culled" && !std::isdigit(static_cast<unsigned char>(x.array[x.array.find_first_not_of(" \t", 1)])))
                    bounds = false;
        if (!known_fix) {
            CHECK(e.parsed == (ok && bounds));
            if (ok && bounds) CHECK(e.max_vertices == nv && e.max_primitives == np);
            if (!ok) CHECK(e.error == err);
            if (ok && !bounds) CHECK(!e.error.empty());
        }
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

static inline __attribute__((always_inline))
uint _90(uint _91, const device Push& _99)
{
    return _91 + _99._m0[1];
}

fragment main0_out main0(main0_in in [[stage_in]], constant Push& _10 [[buffer(0)]], texture2d<float, access::read> _t [[texture(0)]], float4 gl_FragCoord [[position]])
{
    main0_out out = {};
    out.m_0 = in.m_5;
    out.m_1 = uint2(_90(3u, _10), 0u);
    return out;
}
)MSL";

static const char* kMesh = R"MSL(#include <metal_stdlib>
using namespace metal;

struct spvPerVertex
{
    float4 gl_Position [[position]];
    float4 m_3 [[user(locn0)]];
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

static void fuzz(const std::string& base, unsigned seed, int rounds) {
    std::mt19937 rng(seed);
    const std::string pool[] = {"\n", " ", "\n\n", "fragment ", "[[mesh]] ", "main0", "main0(", "struct main0_out\n{\n", "\n};", "{", "}",
                                "(", ")", "[[", "]]", ";", "kernel void main0 (", "gl_WorkGroupSize = uint3(4, 5u,6)", "mesh<",
                                "mesh<Empty, spvPerPrimitive, 3, 4, topology::line>", "struct Empty\n{\n", "\t", ",", "<", ">", "x"};
    for (int r = 0; r < rounds; ++r) {
        std::string s = base;
        const int edits = 1 + int(rng() % 4);
        bool empty = false;
        for (int e = 0; e < edits; ++e) {
            const std::size_t at = rng() % (s.size() + 1);
            const int kind = int(rng() % 3);
            if (kind == 0 && at < s.size()) {
                s.erase(at, 1 + rng() % 12);
            } else {
                const std::string& ins = pool[rng() % (sizeof(pool) / sizeof(pool[0]))];
                s.insert(at, ins);
            }
        }
        empty = s.find("\n{\n};") != std::string::npos;
        compare(s, empty);
    }
}

static std::string big(int funcs) {
    std::string s = kMesh;
    std::string f;
    for (int i = 0; i < funcs; ++i) {
        f += "static inline __attribute__((always_inline))\nuint _h" + std::to_string(i) +
             "(uint _1, uint _2)\n{\n    uint _3 = _1 * 3u;\n    if (_3 > _2)\n    {\n        _3 = _3 + 1u;\n    }\n    return _3;\n}\n\n";
    }
    s.insert(s.find("using spvMesh_t"), f);
    return s;
}

int main(int argc, char** argv) {
    if (argc > 2 && std::string(argv[1]) == "wrap") {
        std::ifstream in(argv[2]);
        std::stringstream ss;
        ss << in.rdbuf();
        const D24Wrapper w = d24_fragment_wrapper(ss.str(), "main0");
        if (!w.ok) {
            fprintf(stderr, "%s\n", w.error.c_str());
            return 2;
        }
        printf("// %s %u %d\n%s", w.entry.c_str(), w.params_index, int(w.shader_depth), w.source.c_str());
        return 0;
    }
    compare(kFragment, true);
    compare(kMesh);
    compare(big(300));
    compare("");
    compare("fragment main0_out main0(");
    compare("fragment main0_out\nmain0 (int a)\n{}");
    compare("x fragment a fragment main0_out main0(float4 p [[position]])");
    compare("fragmentmain0_out main0()\n[[early_fragment_tests]] fragment void main0()\n{\n}");
    compare("struct main0_out\n{\n    float4 a [[color(0)]];\n};\nstruct main0_out \n{\n    float b;\n};\n");
    compare("kernel void main0()\n{\n}\nconstant uint3 gl_WorkGroupSize = uint3(8u, 8u, 1u);\nuint3 gl_WorkGroupSize=uint3( 1 ,2,3 );");
    compare("gl_WorkGroupSize;\ngl_WorkGroupSize [[maybe_unused]] = uint3(1u, 2u, 3u)");
    compare("mesh<A, B>;\nusing t = mesh< spvPerVertex , spvPerPrimitive , 4 , 2 , topology::triangle >;\nstruct spvPerVertex\n{\n    float4 p [[position]];\n};\nstruct spvPerPrimitive\n{\n    uint a;\n};\n");
    compare("using t = mesh<V, P, 4, 2, topology::triangle>;\nstruct V\n{\n    float4 p [[position]];\n    float c [[clip_distance]] [N];\n};\nstruct P\n{\n    uint a;\n};\n");
    compare("using t = mesh<V, P, 99999999999999999999, 2, topology::triangle>;\ngl_WorkGroupSize = uint3(99999999999999999999, 1, 1)");
    {
        const gpu::MeshEstimate e = estimate_mesh("using t = mesh<V, P, 4, 2, topology::triangle>;\nstruct V\n{\n    float c [[clip_distance]] [N];\n};\nstruct P\n{\n    uint a;\n};\n", "main0");
        CHECK(!e.parsed && !e.error.empty());
    }
    fuzz(kFragment, 1, 1500);
    fuzz(kMesh, 2, 1500);

    {
        std::vector<Member> m;
        std::string err;
        CHECK(struct_members(kFragment, "Empty", m, err, true));
        CHECK(m.empty());
        m.clear();
        CHECK(struct_members(kFragment, "main0_out", m, err, true));
        CHECK(m.size() == 4 && m[2].array == "[2]" && m[2].attr == "clip_distance" && m[3].attr == "depth(any)");
        m.clear();
        CHECK(struct_members(kFragment, "Push", m, err, true));
        CHECK(m.size() == 2 && m[0].array == "[32]" && m[1].type == "spvUnsafeArray<uint, 4>");
    }
    {
        Entry e;
        std::string err;
        CHECK(find_entry(kFragment, "fragment", "main0", e, err));
        CHECK(e.out_type == "main0_out" && e.params.size() == 4);
        CHECK(e.params[2].decl == "texture2d<float, access::read> _t" && e.params[2].attr == "texture(0)" && e.params[2].name == "_t");
        CHECK(e.params[3].attr == "position" && e.params[3].name == "gl_FragCoord");
        Entry k;
        CHECK(find_entry(kMesh, "kernel", "main1", k, err) && k.out_type == "void" && k.params.size() == 1);
    }
    {
        const auto wg = workgroup_size(kMesh);
        CHECK(wg && (*wg)[0] == 128 && (*wg)[1] == 1 && (*wg)[2] == 1);
        const gpu::MeshEstimate e = estimate_mesh(kMesh, "main0");
        CHECK(e.parsed && e.max_vertices == 128 && e.max_primitives == 126);
        CHECK(e.vertex_scalars == 4 + 4 + 2 + 1 + 1 && e.primitive_scalars == 1);
        CHECK(e.mesh_bytes == 128ull * 16ull * 3ull);
        CHECK(mesh_unique_scalars(kMesh, "spvPerVertex") == 4 + 4 + 2 + 1);
    }
    {
        const D24Wrapper w = d24_fragment_wrapper(kFragment, "main0");
        CHECK(w.ok && w.entry == "main0_d24" && w.params_index == 1 && w.shader_depth);
        CHECK(w.source.find("main0_out main0_d24_body(main0_in in, constant Push& _10, texture2d<float, access::read> _t, float4 gl_FragCoord)") != std::string::npos);
        CHECK(w.source.find("constant gta6rt_D24Params& gta6rt_d24 [[buffer(1)]]") != std::string::npos);
        CHECK(w.source.find("gta6rt_r.gta6rt_depth = gta6rt_d24_quantize(gta6rt_o.gl_FragDepth);") != std::string::npos);
        CHECK(w.source.find("gta6rt_r.gl_ClipDistance[gta6rt_i] = gta6rt_o.gl_ClipDistance[gta6rt_i];") != std::string::npos);
        const D24Wrapper only = d24_fragment_wrapper("", "main0");
        CHECK(only.ok && only.entry == "gta6rt_d24_only");
        const D24Wrapper early = d24_fragment_wrapper("[[early_fragment_tests]] fragment void main0()\n{\n}\n", "main0");
        CHECK(!early.ok);
    }
    printf("%ld checks, %d failed\n", checks, fails);
    return fails ? 1 : 0;
}
