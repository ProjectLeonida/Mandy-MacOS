#!/usr/bin/env python3
"""End-to-end offline check of captured textures in cspeed_ab: a synthetic compute capture (CSCAP001) whose table holds
the T#s of cap_selftest's texture file, cspeed_capcfg.py -> cspeed_captex.py -> a copy of cspeed_ab.mm with the three
cap_textures.h lines applied -> KERNEL below (a 16-thread kernel in the translated kernels' binding shape: it
hashes each T#, looks it up, reads texel (1,1) of the texture at the index found and writes it out). The texel of
thread 0 must be the captured one (mip 0 of the first texture, rewritten on the GPU before the capture). Then the mesh
side: cap_selftest's mesh capture -> mcap_input.py (+ --check) -> a copy of w64p_probe.mm with the cap_textures.h lines
-> MESH_KERNEL (one bounded mesh group: hashes the table's T# with fnv1a_fmix32, reads texel (1,1) at the index).

  cap_ab_selftest.py SELFTEST_OUT_DIR WORK_DIR     (SELFTEST_OUT_DIR holds cap_selftest's selftest.tex)
"""
import json
import os
import shutil
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import capfile  # noqa: E402

KERNEL = r"""#include <metal_stdlib>
using namespace metal;

template<typename T> struct spvDescriptor { T value; };

struct _12
{
    uint _m0[32];
    uint _m1;
    uint _m2;
    uint _m3;
    uint _m4;
};

struct _T
{
    uint _m0[1];
};

struct spvDescriptorSetBuffer0
{
    spvDescriptor<texture2d<float>> m [[id(0)]];
};

struct spvDescriptorSetBuffer1
{
    spvDescriptor<texture2d<float, access::write>> m [[id(0)]];
};

struct spvDescriptorSetBuffer2
{
    const device _T* m [[id(0)]];
};

kernel void main0(constant _12& _34 [[buffer(8)]], const device spvDescriptorSetBuffer0& spvDescriptorSet0 [[buffer(0)]], const device spvDescriptorSetBuffer1& spvDescriptorSet1 [[buffer(1)]], const device spvDescriptorSetBuffer2& spvDescriptorSet2 [[buffer(2)]], uint3 gl_GlobalInvocationID [[thread_position_in_grid]])
{
    uint t = gl_GlobalInvocationID.x;
    const device uint* heap = (const device uint*)((ulong(_34._m2) << 32ul) | ulong(_34._m1));
    const device uint* key = heap + (((_34._m0[8] & ~3u) + 64u * (t + 1u)) >> 2);
    uint h = 2166136261u;
    for (uint i = 0; i < 8; ++i) h = (h ^ key[i]) * 16777619u;
    const device uint* tab = spvDescriptorSet2.m->_m0;
    uint mask = tab[0];
    uint idx = 0;
    for (uint p = 0; p < 8; ++p)
    {
        uint s = (h + p) & mask;
        bool eq = true;
        for (uint i = 0; i < 8; ++i) eq = eq && tab[s * 10u + 1u + i] == key[i];
        if (eq)
        {
            idx = tab[s * 10u + 9u];
            break;
        }
    }
    float4 v = (&spvDescriptorSet0.m)[idx].value.read(uint2(1, 1));
    (&spvDescriptorSet1.m)[1].value.write(float4(as_type<float>(idx), v.x, v.y, v.z), uint2(t, 0));
}
"""

MESH_KERNEL = r"""#include <metal_stdlib>
using namespace metal;
template<typename T> struct spvDescriptor { T value; };
struct V { float4 p [[position]]; };
struct P { };
struct Push { uint u[36]; };
struct T { uint w[1]; };
struct S0 { spvDescriptor<texture2d<float>> m [[id(0)]]; };
struct S2 { const device T* m [[id(0)]]; };
[[mesh]] void main0(metal::mesh<V, P, 3, 1, topology::triangle> out, constant Push& push [[buffer(8)]],
                    const device S0& set0 [[buffer(0)]], const device S2& set2 [[buffer(2)]],
                    device uint* res [[buffer(30)]], uint t [[thread_index_in_threadgroup]])
{
    if (t != 0) return;
    const device uint* heap = (const device uint*)((ulong(push.u[33]) << 32ul) | ulong(push.u[32]));
    const device uint* key = heap + (((push.u[8] & ~3u) + 512u) >> 2);
    uint h = 2166136261u;
    for (uint i = 0; i < 8; ++i) h = (h ^ key[i]) * 16777619u;
    h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
    const device uint* tab = set2.m->w;
    uint idx = 0;
    for (uint p = 0; p < 8; ++p)
    {
        uint s = (h + p) & tab[0];
        bool eq = true;
        for (uint i = 0; i < 8; ++i) eq = eq && tab[s * 10u + 1u + i] == key[i];
        if (eq) { idx = tab[s * 10u + 9u]; break; }
    }
    float4 v = (&set0.m)[idx].value.read(uint2(1, 1));
    res[0] = idx; res[1] = as_type<uint>(v.x); res[2] = as_type<uint>(v.y); res[3] = as_type<uint>(v.z);
    out.set_primitive_count(0);
}
"""

PROBE_LINES = [
    ("#include <vector>\n", "#include <vector>\n#include \"cap_textures.h\"\n"),
    ("        NSMutableArray* resources = [NSMutableArray array];\n",
     "        NSMutableArray* resources = [NSMutableArray array];\n"
     "        CapTextures cap; if (!cap_textures_load(dev, job, cap)) return 2; for (id<MTLTexture> t : cap.all) [resources addObject:t];\n"),
    ("                    id<MTLTexture> x = tex(t, uint32_t(i * 977 + k.integerValue));",
     "                    id<MTLTexture> x = cap_texture_or(cap, i, kind, tex(t, uint32_t(i * 977 + k.integerValue)));"),
    ("                    [en drawMeshThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)",
     "                    NSArray* g3 = job[@\"grid\"];\n"
     "                    [en drawMeshThreadgroups:(g3 ? MTLSizeMake([g3[0] unsignedIntegerValue], [g3[1] unsignedIntegerValue], [g3[2] unsignedIntegerValue]) : MTLSizeMake(groups, 1, 1)) threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)"),
]

LINES = [
    ("#include <vector>\n", "#include <vector>\n#include \"cap_textures.h\"\n"),
    ("    const NSUInteger slots = cls.count;\n",
     "    const NSUInteger slots = cls.count;\n"
     "    CapTextures cap; if (!cap_textures_load(dev, cfg, cap)) return false; for (id<MTLTexture> t : cap.all) r.tex.push_back({t, false});\n"),
    ("for (NSUInteger s = 0; s < slots; ++s) ((MTLResourceID*)ab.contents)[s] = per[[cls[s] intValue]].gpuResourceID;",
     "for (NSUInteger s = 0; s < slots; ++s) ((MTLResourceID*)ab.contents)[s] = cap_texture_or(cap, s, type, per[[cls[s] intValue]]).gpuResourceID;"),
]


def run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        raise SystemExit("%s: rc %d\n%s%s" % (cmd[0], r.returncode, r.stdout[-2000:], r.stderr[-2000:]))
    return r.stdout


def main():
    st, work = sys.argv[1], sys.argv[2]
    os.makedirs(work, exist_ok=True)
    os.environ.setdefault("GTA6RT_CAPTURE_BLOBS", os.path.join(st, "blobs"))
    tex = capfile.read_tex(os.path.join(st, "selftest.tex"))
    table = bytearray(4096)
    for n, e in enumerate(tex["entries"][:16]):
        struct.pack_into("<8I", table, 64 * (n + 1), *e["key"])
    ud = [0] * 32
    ud[8] = 0x100000
    cap = {"label": "library/lib_cs_captest", "groups": [1, 1, 1], "indirect": 0, "user_data": ud,
           "regions": [{"va": 0x100000, "data": table, "kind": 0}]}
    cp = os.path.join(work, "library_lib_cs_captest_0.cap")
    with open(cp, "wb") as f:
        capfile.write_head(f, b"CSCAP001", cap)
    shutil.copyfile(os.path.join(st, "selftest.tex"), cp[:-4] + ".tex")
    index = os.path.join(work, "index.json")
    json.dump({"lib_cs_captest": {"user_sgpr_reads": [{"sgpr": 8, "kind": "ptr32_lo"}], "local_size": [16, 1, 1]}},
              open(index, "w"))
    src = os.path.join(work, "cap_ab_test.metal")
    open(src, "w").write(KERNEL)
    lib = os.path.join(work, "cap_ab_test.metallib")
    run(["xcrun", "metal", "-std=metal3.1", src, "-o", lib])
    prefix = os.path.join(work, "cfg")
    print(run([sys.executable, "-I", os.path.join(HERE, "cspeed_capcfg.py"), src, cp, prefix, "--index", index]).strip())
    shutil.copyfile(prefix + ".json", prefix + "_plain.json")
    print(run([sys.executable, "-I", os.path.join(HERE, "cspeed_captex.py"), prefix + ".json", cp]).strip())
    s = open(os.path.join(HERE, "cspeed_ab.mm")).read()
    for a, b in LINES:
        if s.count(a) != 1:
            raise SystemExit("cspeed_ab.mm changed: %r not found once" % a[:60])
        s = s.replace(a, b)
    mm = os.path.join(work, "cspeed_ab_captex.mm")
    open(mm, "w").write(s)
    exe = os.path.join(work, "gta6rt_cs_ab_captex")
    run(["xcrun", "clang++", "-std=c++20", "-O1", "-fobjc-arc", "-I", HERE, mm, "-framework", "Metal", "-framework",
         "Foundation", "-o", exe])
    slot = os.path.join(HERE, "tmem_slot.sh")
    got = {}
    for tag in ("plain", "captured"):
        cfg = prefix + ("_plain.json" if tag == "plain" else ".json")
        dump = os.path.join(work, "b_%s.bin" % tag)
        out = run([slot, exe, lib, lib, cfg, "--dump-b", dump])
        print(tag, out.strip().replace("\n", " | "))
        w = open(dump, "rb").read()
        base = 1 * 32 * 32 * 4 * 4
        got[tag] = [struct.unpack_from("<I4f", w, base + 16 * t) for t in range(len(tex["entries"][:16]))]
    first = tex["entries"][0]
    data = first["subs"][0]["data"]
    want = tuple(data[(1 * first["subs"][0]["width"] + 1) * 4 + c] / 255.0 for c in range(3))
    idx0, *v0 = got["captured"][0]
    ok = idx0 == 1 and all(abs(a - b) < 1e-6 for a, b in zip(v0[:3], want))
    plain_same = all(abs(a - b) < 1e-6 for a, b in zip(got["plain"][0][1:4], want))
    idx_ok = all(got["captured"][t][0] == t + 1 for t in range(len(tex["entries"][:16]))
                 if tex["entries"][t]["status"] != "unbound")
    print(json.dumps({"thread0_index": idx0, "thread0_texel": v0[:3], "want": want, "captured_texel_ok": ok,
                      "synthetic_texel_differs": not plain_same, "indices_ok": idx_ok}))
    return 0 if ok and not plain_same and idx_ok and mesh(st, work) else 1


def mesh(st, work):
    cap = sorted(f for f in os.listdir(st) if f.endswith(".mscap") and f.startswith("+MS_selftest"))[0]
    inp = os.path.join(work, "mcap_selftest_0")
    print(run([sys.executable, "-I", os.path.join(HERE, "mcap_input.py"), os.path.join(st, cap), inp]).strip())
    print(run([sys.executable, "-I", os.path.join(HERE, "mcap_input.py"), "--check", inp]).strip())
    s = open(os.path.join(HERE, "w64p_probe.mm")).read()
    for a, b in PROBE_LINES:
        if s.count(a) != 1:
            raise SystemExit("w64p_probe.mm changed: %r not found once" % a[:60])
        s = s.replace(a, b)
    mm = os.path.join(work, "w64p_probe_captex.mm")
    open(mm, "w").write(s)
    exe = os.path.join(work, "gta6rt_w64p_captex")
    run(["xcrun", "clang++", "-std=c++20", "-O1", "-fobjc-arc", "-I", HERE, mm, "-framework", "Metal", "-framework",
         "Foundation", "-o", exe])
    src = os.path.join(work, "mtest.metal")
    open(src, "w").write(MESH_KERNEL)
    lib = os.path.join(work, "mtest.metallib")
    run(["xcrun", "metal", "-std=metal3.1", src, "-o", lib])
    m = json.load(open(inp + ".meta.json"))
    job = {"libs": [lib], "entry": "main0", "push_index": 8, "push": json.load(open(inp + ".push.json")),
           "heap_bytes": m["heap_bytes"], "heap_image": inp + ".heap", "hash_words": inp + ".hash",
           "argbufs": {"0": "tex2d", "2": "table"}, "textures": max(16, m["textures"]), "locations": [], "groups": 1,
           "grid": [1, 1, 1], "reps": 1, "out_index": 30, "out_bytes": 4096, "out_prefix": os.path.join(work, "mt"),
           "mesh_threads": [32], "cap_textures": m["cap_textures"]}
    jp = os.path.join(work, "mjob.json")
    json.dump(job, open(jp, "w"))
    print(run([os.path.join(HERE, "tmem_slot.sh"), exe, jp]).strip().replace("\n", " | "))
    idx, *v = struct.unpack_from("<I3f", open(os.path.join(work, "mt.mtest.metallib.out"), "rb").read(), 0)
    t = capfile.read_tex(os.path.join(st, cap[:-len(".mscap")] + ".tex"))["entries"][0]["subs"][0]
    want = [t["data"][(t["width"] + 1) * 4 + c] / 255.0 for c in range(3)]
    ok = idx == 1 and all(abs(a - b) < 1e-6 for a, b in zip(v, want))
    print(json.dumps({"mesh_index": idx, "mesh_texel": v, "want": want, "mesh_captured_texel_ok": ok}))
    return ok


if __name__ == "__main__":
    sys.exit(main())
