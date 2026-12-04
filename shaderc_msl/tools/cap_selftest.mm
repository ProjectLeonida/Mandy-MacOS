// Offline self-test of the layer's capture code (d3d12_metal/src/metal_capture.h) through the real Metal backend:
// textures of several kinds behind layer-style views (mip and layer ranges, a reinterpreting format, a swizzle) are
// planned from a synthetic table, copied by the backend's command lists after GPU work that rewrites one of them,
// written by the completion path, read back by the C++ reader and by cap_textures.h (the offline loader), and
// compared texel for texel; then a synthetic mesh capture (regions found through user data -> table -> V#s, one range
// staged on the GPU, indirect arguments) goes through finish_mesh and read_mesh. Then a capture whose queue is held at
// the commit gate (a wait the CPU signals late) while the compute and copy queues have work in flight: it must be given
// up after GTA6RT_METAL_CAPTURE_GIVEUP_S with its bytes released, a capture on another queue must still complete and be
// written meanwhile, the late completion must write the same file without releasing the bytes twice, and a dropped
// submission must release everything.
//   cap_selftest OUTDIR          (run through tmem_slot.sh; prints PASS/FAIL lines, exit 0 when all pass)
#include "metal_capture.h"
#include "cap_textures.h"

#include <cstdio>
#include <map>
#include <unistd.h>
#include <string>
#include <vector>

namespace gpu = gta6rt::gpu;
namespace C = leonida::capture;
namespace gfx10 = leonida::gfx10;

static int failures = 0;
#define EXPECT(cond, ...)                                              \
    do {                                                               \
        if (!(cond)) {                                                 \
            ++failures;                                                \
            std::printf("FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond); \
            std::printf(__VA_ARGS__);                                  \
            std::printf("\n");                                         \
        }                                                              \
    } while (0)

static std::uint8_t pat(std::uint32_t id, std::uint32_t mip, std::uint32_t slice, std::uint64_t k) {
    std::uint32_t x = id * 0x9E3779B1u ^ mip * 0x85EBCA77u ^ slice * 0xC2B2AE3Du ^ std::uint32_t(k) * 0x27D4EB2Fu;
    x ^= x >> 15, x *= 0x2C1B3C6Du, x ^= x >> 12;
    return std::uint8_t(x);
}

struct Case {
    std::string name;
    gpu::TextureDesc desc;
    gpu::TextureViewDesc view;
    bool make_view = true;
    C::TexStatus want = C::TexStatus::captured;
    bool depth = false, depth_plane = false, upload = true;
    std::uint32_t bb = 4, bd = 1;
    std::unique_ptr<gpu::Texture> base;
    std::shared_ptr<gpu::Texture> tex;
    C::Key key{};
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::vector<std::uint8_t>> base_data;
};

static std::uint32_t slices_of(const gpu::TextureDesc& d) {
    return d.dimension == gpu::TextureDimension::tex3d ? 1 : d.depth_or_layers;
}

static bool run(gpu::Queue& q, gpu::CommandList& l) {
    if (l.close() != gpu::Status::ok) return false;
    gpu::CommandList* ls[] = {&l};
    return q.execute(ls) == gpu::Status::ok && q.wait_idle(10'000'000'000ull) == gpu::Status::ok;
}

static bool wait_written(std::uint64_t files) {
    for (int i = 0; i < 1000; ++i) {
        if (C::budget().finished.load() >= files && !C::budget().inflight.load()) return true;
        usleep(10000);
    }
    return false;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2) return 2;
        const std::string out = argv[1];
        setenv("GTA6RT_METAL_CAPTURE_GIVEUP_S", "2", 1);
        setenv("GTA6RT_METAL_CAPTURE_TEX_PER_MB", "2", 1);
        auto dev = gta6rt::metal::create_device();
        if (!dev) {
            std::printf("FAIL no device\n");
            return 1;
        }
        auto q = dev->create_queue(gpu::QueueType::direct, "cap selftest");
        using TD = gpu::TextureDimension;
        std::vector<Case> cases;
        auto add = [&](const char* name, TD dim, std::uint32_t fmt, std::uint32_t w, std::uint32_t h, std::uint32_t dl,
                       std::uint32_t mips, std::uint32_t bb, std::uint32_t bd) -> Case& {
            Case c;
            c.name = name;
            c.desc.dimension = dim, c.desc.format = fmt, c.desc.width = w, c.desc.height = h;
            c.desc.depth_or_layers = dl, c.desc.mip_levels = mips;
            c.desc.usage = gpu::usage::shader_read | gpu::usage::copy | gpu::usage::pixel_format_view;
            c.view.dimension = dim;
            c.bb = bb, c.bd = bd;
            cases.push_back(std::move(c));
            return cases.back();
        };
        add("rgba8 2d 3 mips", TD::tex2d, gpu::format::r8g8b8a8_unorm, 32, 16, 1, 3, 4, 1);
        add("bc1 2d 4 mips", TD::tex2d, gpu::format::bc1_unorm, 64, 64, 1, 4, 8, 4);
        add("r32f 2d array 4 layers 2 mips", TD::tex2d_array, gpu::format::r32_float, 8, 8, 4, 2, 4, 1);
        add("rgba16f 3d 2 mips", TD::tex3d, gpu::format::r16g16b16a16_float, 8, 8, 4, 2, 8, 1);
        {
            Case& c = add("rgba8 cube as 2d array", TD::cube, gpu::format::r8g8b8a8_unorm, 16, 16, 6, 1, 4, 1);
            c.view.dimension = TD::tex2d_array;
        }
        {
            Case& c = add("rgba8 view: mip 1.., r32 uint, swizzle b g r 1", TD::tex2d, gpu::format::r8g8b8a8_unorm, 16,
                          16, 1, 3, 4, 1);
            c.view.first_mip = 1;
            c.view.format = gpu::format::r32_uint;
            c.view.swizzle = {gpu::Swizzle::b, gpu::Swizzle::g, gpu::Swizzle::r, gpu::Swizzle::one};
        }
        {
            Case& c = add("r32f array view: layers 1-2", TD::tex2d_array, gpu::format::r32_float, 4, 4, 4, 1, 4, 1);
            c.view.first_layer = 1, c.view.layer_count = 2;
        }
        {
            Case& c = add("d32 float", TD::tex2d, gpu::format::d32_float, 16, 16, 1, 1, 4, 1);
            c.desc.usage = gpu::usage::shader_read | gpu::usage::copy | gpu::usage::depth_stencil;
            c.depth = true;
        }
        {
            Case& c = add("d32 s8 (depth plane)", TD::tex2d, gpu::format::d32_float_s8x24_uint, 16, 16, 1, 1, 4, 1);
            c.desc.usage = gpu::usage::shader_read | gpu::usage::copy | gpu::usage::depth_stencil;
            c.depth = true, c.depth_plane = true;
        }
        {
            Case& c = add("msaa x4", TD::tex2d, gpu::format::r8g8b8a8_unorm, 16, 16, 1, 1, 4, 1);
            c.desc.samples = 4;
            c.desc.usage = gpu::usage::shader_read | gpu::usage::render_target;
            c.make_view = false, c.upload = false, c.want = C::TexStatus::multisampled;
        }
        {
            Case& c = add("too big (20 MiB)", TD::tex2d, gpu::format::r8g8b8a8_unorm, 2048, 2560, 1, 1, 4, 1);
            c.upload = false, c.want = C::TexStatus::too_big;
        }
        add("rgba8 768 KiB (inside the 2 MiB per-capture cap)", TD::tex2d, gpu::format::r8g8b8a8_unorm, 512, 384, 1, 1, 4, 1);
        {
            Case& c = add("rgba8 1.5 MiB (the largest: over the per-capture cap)", TD::tex2d, gpu::format::r8g8b8a8_unorm,
                          768, 512, 1, 1, 4, 1);
            c.want = C::TexStatus::capture_cap;
        }

        std::map<C::Key, std::shared_ptr<gpu::Texture>> bound;
        std::vector<std::uint8_t> table(4096, 0);
        std::uint32_t serial = 0;
        auto list = dev->create_command_list(gpu::QueueType::direct);
        std::vector<std::unique_ptr<gpu::Buffer>> ups;
        for (Case& c : cases) {
            ++serial;
            c.base = dev->create_texture(c.desc);
            EXPECT(c.base != nullptr, "%s: create_texture", c.name.c_str());
            if (!c.base) continue;
            if (c.make_view) {
                std::string err;
                c.tex = dev->create_texture_view(c.base.get(), c.view, &err);
                EXPECT(c.tex != nullptr, "%s: view: %s", c.name.c_str(), err.c_str());
            } else {
                c.tex = std::shared_ptr<gpu::Texture>(std::move(c.base));
            }
            gfx10::Image img{};
            img.address = std::uint64_t(serial) << 24;
            img.type = c.desc.dimension == TD::tex3d ? gfx10::ImageType::image_3d : gfx10::ImageType::image_2d;
            img.width = c.desc.width, img.height = c.desc.height;
            img.format = serial;
            c.key = gfx10::encode(img);
            std::memcpy(table.data() + 64 * serial, c.key.data(), 32);
            bound[c.key] = c.tex;
            if (!c.upload || !c.base) continue;
            const bool volume = c.desc.dimension == TD::tex3d;
            for (std::uint32_t m = 0; m < c.desc.mip_levels; ++m) {
                const std::uint32_t w = std::max(1u, c.desc.width >> m), h = std::max(1u, c.desc.height >> m);
                const std::uint32_t zs = volume ? std::max(1u, c.desc.depth_or_layers >> m) : slices_of(c.desc);
                const std::uint32_t pitch = c.bb * ((w + c.bd - 1) / c.bd), rows = (h + c.bd - 1) / c.bd;
                for (std::uint32_t s = 0; s < zs; ++s) {
                    std::vector<std::uint8_t> bytes(std::size_t(pitch) * rows);
                    for (std::size_t k = 0; k < bytes.size(); ++k) bytes[k] = pat(serial, m, s, k);
                    if (c.depth)
                        for (std::size_t k = 0; k + 4 <= bytes.size(); k += 4) {
                            const float f = float(pat(serial, m, s, k)) / 255.0f;
                            std::memcpy(&bytes[k], &f, 4);
                        }
                    auto up = dev->create_buffer({bytes.size(), gpu::MemoryKind::upload, gpu::usage::copy, "up"});
                    std::memcpy(up->cpu_pointer(), bytes.data(), bytes.size());
                    gpu::BufferTextureCopy k;
                    k.buffer = up.get(), k.row_pitch = pitch, k.texture = c.base.get(), k.mip = m, k.layer = s;
                    k.width = w, k.height = h, k.depth_plane = c.depth_plane;
                    list->copy_buffer_to_texture(k);
                    ups.push_back(std::move(up));
                    c.base_data[{m, s}] = std::move(bytes);
                }
            }
        }
        EXPECT(run(*q, *list), "upload");
        ups.clear();

        gfx10::Image loose{};
        loose.address = 0x77000000ull;
        loose.type = gfx10::ImageType::image_2d;
        loose.width = loose.height = 8;
        const C::Key unbound_key = gfx10::encode(loose);
        std::memcpy(table.data() + 2048, unbound_key.data(), 32);
        for (std::size_t k = 3072; k < 4096; ++k) table[k] = std::uint8_t(k * 7);

        C::install(
            [&](const std::vector<C::Key>& keys, std::vector<C::ImageView>& views) {
                for (std::size_t i = 0; i < keys.size(); ++i)
                    if (auto it = bound.find(keys[i]); it != bound.end()) views[i].sampled = it->second, views[i].index = 100 + std::uint32_t(i);
            },
            [] { return C::BindlessInfo{7, 0, 1}; });

        // GPU work in the same list before the capture: mip 0 of case 0 rewritten.
        list = dev->create_command_list(gpu::QueueType::direct);
        Case& first = cases[0];
        std::vector<std::uint8_t> again(32 * 16 * 4);
        for (std::size_t k = 0; k < again.size(); ++k) again[k] = std::uint8_t(0x5a ^ k);
        auto up = dev->create_buffer({again.size(), gpu::MemoryKind::upload, gpu::usage::copy, "rewrite"});
        std::memcpy(up->cpu_pointer(), again.data(), again.size());
        gpu::BufferTextureCopy k;
        k.buffer = up.get(), k.row_pitch = 128, k.texture = first.base.get(), k.width = 32, k.height = 16;
        list->copy_buffer_to_texture(k);
        first.base_data[{0, 0}] = again;

        const std::string tex_path = out + "/selftest.tex";
        std::shared_ptr<C::TexJob> job = C::plan_textures(*dev, {C::Span{table.data(), table.size()}});
        EXPECT(job->readback != nullptr, "readback buffer");
        EXPECT(job->over_cap == 1 && job->largest_over == 768ull * 512 * 4, "per-capture cap: %zu over, largest %llu",
               job->over_cap, (unsigned long long)job->largest_over);
        std::printf("plan: %s\n", C::tex_summary(*job).c_str());
        C::record_texture_copies(*list, *job);
        C::after_gpu([job, tex_path](bool done) { C::finish_textures(job, tex_path, done); });
        EXPECT(list->close() == gpu::Status::ok, "close");
        auto fence = dev->create_fence(0);
        gpu::CommandList* ls[] = {list.get()};
        EXPECT(q->execute(ls) == gpu::Status::ok, "execute");
        q->signal(fence.get(), 1);
        for (C::Completion& f : C::take_completions()) fence->on_completion(1, [f] { f(true); });
        EXPECT(wait_written(1), "texture file written");

        C::TexJob back;
        EXPECT(C::read_textures(tex_path, back), "read_textures");
        EXPECT(back.info.generation == 7 && back.info.hash_kind == 1, "bindless info");
        std::map<C::Key, const C::TexEntry*> by_key;
        for (const C::TexEntry& e : back.entries) by_key[e.key] = &e;
        EXPECT(by_key.count(unbound_key) && by_key[unbound_key]->status == C::TexStatus::unbound, "unbound T# listed");
        EXPECT(back.entries.size() == cases.size() + 1, "%zu entries (want %zu)", back.entries.size(), cases.size() + 1);

        id<MTLDevice> mdev = MTLCreateSystemDefaultDevice();
        std::vector<id<MTLTexture>> made;
        std::vector<CapTexEntry> loaded;
        std::string err;
        EXPECT(cap_tex_read(mdev, tex_path.c_str(), made, loaded, err), "loader: %s", err.c_str());
        id<MTLCommandQueue> mq = [mdev newCommandQueue];

        for (Case& c : cases) {
            auto it = by_key.find(c.key);
            EXPECT(it != by_key.end(), "%s: entry", c.name.c_str());
            if (it == by_key.end()) continue;
            const C::TexEntry& e = *it->second;
            EXPECT(e.status == c.want, "%s: status %s, want %s", c.name.c_str(), C::tex_status_name(e.status),
                   C::tex_status_name(c.want));
            gta6rt::metal::TextureLayout L{};
            gta6rt::metal::texture_layout(c.tex.get(), L);
            EXPECT(e.layout.pixel_format == L.pixel_format && e.layout.texture_type == L.texture_type &&
                       !std::memcmp(e.layout.swizzle, L.swizzle, 4),
                   "%s: layout", c.name.c_str());
            EXPECT(e.width == L.width && e.height == L.height, "%s: size %ux%u, Metal says %ux%u", c.name.c_str(),
                   e.width, e.height, L.width, L.height);
            if (e.status != C::TexStatus::captured) continue;
            EXPECT(e.depth_plane == c.depth_plane, "%s: depth plane", c.name.c_str());
            std::size_t wrong = 0, compared = 0;
            for (const C::TexSub& s : e.subs) {
                const std::uint32_t bm = s.mip + c.view.first_mip;
                const std::uint32_t bs = s.slice + (c.desc.dimension == TD::tex3d ? 0 : c.view.first_layer);
                const auto& want = c.base_data[{bm, bs}];
                EXPECT(want.size() == s.bytes(), "%s: mip %u slice %u: %zu bytes, want %llu", c.name.c_str(), s.mip,
                       s.slice, want.size(), (unsigned long long)s.bytes());
                for (std::size_t i = 0; i < want.size() && i < s.bytes(); ++i) wrong += e.data[s.offset + i] != want[i];
                compared += want.size();
            }
            EXPECT(!wrong, "%s: %zu of %zu captured bytes differ", c.name.c_str(), wrong, compared);
            const std::size_t at = std::size_t(std::find_if(back.entries.begin(), back.entries.end(),
                                                            [&](const C::TexEntry& x) { return x.key == c.key; }) -
                                               back.entries.begin());
            id<MTLTexture> t = at < made.size() ? made[at] : nil;
            EXPECT(t != nil, "%s: loader made no texture", c.name.c_str());
            if (!t) continue;
            const MTLTextureSwizzleChannels sw = t.swizzle;
            EXPECT((c.depth_plane || t.pixelFormat == L.pixel_format) && t.textureType == L.texture_type &&
                       std::uint8_t(sw.red) == L.swizzle[0] && std::uint8_t(sw.green) == L.swizzle[1] &&
                       std::uint8_t(sw.blue) == L.swizzle[2] && std::uint8_t(sw.alpha) == L.swizzle[3] &&
                       t.width == L.width && t.height == L.height && t.mipmapLevelCount == L.mip_levels &&
                       t.arrayLength == L.array_length,
                   "%s: loaded texture differs from the layer's view (format %lu/%u, type %lu/%u, %lux%lu/%ux%u, "
                   "mips %lu/%u, array %lu/%u)",
                   c.name.c_str(), (unsigned long)t.pixelFormat, L.pixel_format, (unsigned long)t.textureType,
                   L.texture_type, (unsigned long)t.width, (unsigned long)t.height, L.width, L.height,
                   (unsigned long)t.mipmapLevelCount, L.mip_levels, (unsigned long)t.arrayLength, L.array_length);
            std::uint64_t total = 0;
            for (const C::TexSub& s : e.subs) total += (s.bytes() + 255) & ~255ull;
            id<MTLBuffer> rb = [mdev newBufferWithLength:std::max<std::uint64_t>(total, 256) options:MTLResourceStorageModeShared];
            id<MTLCommandBuffer> cb = [mq commandBuffer];
            id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
            std::uint64_t o = 0;
            std::vector<std::uint64_t> offs;
            for (const C::TexSub& s : e.subs) {
                const bool volume = t.textureType == MTLTextureType3D;
                [bl copyFromTexture:t sourceSlice:volume ? 0 : s.slice sourceLevel:s.mip
                       sourceOrigin:MTLOriginMake(0, 0, volume ? s.slice : 0) sourceSize:MTLSizeMake(s.width, s.height, 1)
                           toBuffer:rb destinationOffset:o destinationBytesPerRow:s.row_pitch
                 destinationBytesPerImage:s.bytes()];
                offs.push_back(o);
                o += (s.bytes() + 255) & ~255ull;
            }
            [bl endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            std::size_t lw = 0;
            for (std::size_t i = 0; i < e.subs.size(); ++i)
                lw += std::memcmp((const std::uint8_t*)rb.contents + offs[i], e.data.data() + e.subs[i].offset,
                                  std::size_t(e.subs[i].bytes())) != 0;
            EXPECT(!lw, "%s: %zu loaded subresources differ from the file", c.name.c_str(), lw);
            if (!wrong && !lw) std::printf("PASS texture %s (%zu subresources, %zu bytes)\n", c.name.c_str(), e.subs.size(), compared);
        }

        const std::string tex2 = out + "/selftest_rewritten.tex";
        EXPECT(C::write_textures(tex2, back, nullptr), "rewrite");
        std::vector<std::uint8_t> a, b;
        C::slurp(tex_path, a), C::slurp(tex2, b);
        EXPECT(a == b, "TXCAP001 read -> write is byte-identical");

        // A mesh capture: user data -> a table -> V#s; one range in a "layer buffer" staged on the GPU.
        std::map<std::uint64_t, std::vector<std::uint8_t>> memory;
        std::vector<std::uint8_t> mtable(1024, 0);
        const std::uint64_t ranges[3][2] = {{0x200000, 256}, {0x300000, 4096}, {0x400000, 100}};
        for (int i = 0; i < 3; ++i) {
            gfx10::Buffer v{};
            v.address = ranges[i][0], v.num_records = std::uint32_t(ranges[i][1]);
            const gfx10::BufferWords w = gfx10::encode(v);
            std::memcpy(mtable.data() + 16 * i, w.data(), 16);
            std::vector<std::uint8_t> m((ranges[i][1] + 3) & ~3ull);
            for (std::size_t k = 0; k < m.size(); ++k) m[k] = pat(50 + i, 0, 0, k);
            memory[ranges[i][0]] = m;
        }
        std::memcpy(mtable.data() + 512, cases[0].key.data(), 32);
        memory[0x100000] = mtable;
        std::array<std::uint32_t, 32> ud{};
        ud[8] = 0x100000, ud[3] = 7;
        auto c = std::make_shared<C::MeshCapture>();
        c->label = "+MS_selftest~1,PS_selftest";
        c->path = C::file_stem(out, C::mesh_stage(c->label.c_str()), 0);
        c->user_data = ud;
        c->grid = {0, 0, 0}, c->indirect = 1, c->split = 1, c->code_base = 0x4000;
        auto gpu_mem = dev->create_buffer({4096, gpu::MemoryKind::upload, gpu::usage::copy, "layer buffer"});
        std::memcpy(gpu_mem->cpu_pointer(), memory[0x300000].data(), 4096);
        c->tables = C::collect_regions(
            ud, c->regions, 16ull << 20, 256ull << 20, [](std::uint64_t va, std::uint64_t) { return va == 0x300000; },
            [&](std::uint64_t va, std::uint8_t* to, std::uint64_t n) {
                auto it = memory.find(va);
                if (it == memory.end() || it->second.size() < n) return false;
                std::memcpy(to, it->second.data(), std::size_t(n));
                return true;
            });
        EXPECT(c->tables == 1 && c->regions.size() == 4, "regions: %u tables, %zu regions", c->tables, c->regions.size());
        std::uint64_t at = 0;
        for (C::Region& r : c->regions)
            if (r.staged >= 0) r.staged = std::int64_t(at), at += (r.size + 255) & ~255ull;
        const std::uint32_t args[6] = {5, 3, 1, 9, 9, 9};
        auto args_buf = dev->create_buffer({24, gpu::MemoryKind::upload, gpu::usage::copy, "args"});
        std::memcpy(args_buf->cpu_pointer(), args, 24);
        c->stride = 12, c->max_count = 2, c->has_count = 0, c->args_bytes = 24, c->args_staged = std::int64_t(at);
        at += 256;
        c->readback = dev->create_buffer({at, gpu::MemoryKind::readback, gpu::usage::copy, "mesh capture"});
        std::uint64_t bytes = 24;
        for (const C::Region& r : c->regions) bytes += r.size;
        EXPECT(C::reserve(bytes) && C::enter_flight(bytes), "budget");
        c->reserved = bytes;
        c->tex = C::plan_textures(*dev, {C::Span{c->regions[0].bytes.data(), c->regions[0].bytes.size()}});
        c->info = c->tex->info;
        list = dev->create_command_list(gpu::QueueType::direct);
        for (const C::Region& r : c->regions)
            if (r.staged >= 0) list->copy_buffer(c->readback.get(), std::uint64_t(r.staged), gpu_mem.get(), 0, r.size);
        list->copy_buffer(c->readback.get(), std::uint64_t(c->args_staged), args_buf.get(), 0, 24);
        C::record_texture_copies(*list, *c->tex);
        C::after_gpu([c](bool done) { C::finish_mesh(c, done); });
        EXPECT(list->close() == gpu::Status::ok, "close");
        gpu::CommandList* ls2[] = {list.get()};
        EXPECT(q->execute(ls2) == gpu::Status::ok, "execute");
        q->signal(fence.get(), 2);
        for (C::Completion& f : C::take_completions()) fence->on_completion(2, [f] { f(true); });
        EXPECT(wait_written(2), "mesh capture written");
        C::MeshCapture m;
        EXPECT(C::read_mesh(c->path + ".mscap", m), "read_mesh");
        EXPECT(m.label == c->label && m.grid == (std::array<std::uint32_t, 3>{5, 3, 1}) && m.indirect == 1 && m.split == 1 &&
                   m.code_base == 0x4000 && m.stride == 12 && m.max_count == 2 && m.args.size() == 24 &&
                   m.info.generation == 7 && m.tables == 1 && m.user_data == ud,
               "mesh header");
        std::size_t rw = 0;
        for (const C::Region& r : m.regions) rw += !memory.count(r.va) || r.bytes.size() != r.size ||
                                                   std::memcmp(r.bytes.data(), memory[r.va].data(), r.bytes.size()) != 0;
        EXPECT(!rw && m.regions.size() == 4, "%zu of %zu regions differ", rw, m.regions.size());
        C::TexJob mt;
        EXPECT(C::read_textures(c->path + ".tex", mt) && mt.entries.size() == 1 &&
                   mt.entries[0].status == C::TexStatus::captured,
               "mesh capture texture");
        if (!failures) std::printf("PASS mesh capture round trip (%zu regions, 1 staged, args, 1 texture)\n", m.regions.size());

        // A capture held at the commit gate while other queues have work in flight.
        {
            const int before = failures;
            auto qc = dev->create_queue(gpu::QueueType::compute, "cap selftest compute");
            auto qy = dev->create_queue(gpu::QueueType::copy, "cap selftest copy");
            auto gate = dev->create_fence(0), fq = dev->create_fence(0), fc = dev->create_fence(0), fy = dev->create_fence(0);
            const std::uint64_t big = 64ull << 20;
            auto ba = dev->create_buffer({big, gpu::MemoryKind::device_local, gpu::usage::copy, "busy a"});
            auto bb = dev->create_buffer({big, gpu::MemoryKind::device_local, gpu::usage::copy, "busy b"});
            auto busy = [&](gpu::QueueType t) {
                auto l = dev->create_command_list(t);
                for (int i = 0; i < 16; ++i) l->copy_buffer(i & 1 ? ba.get() : bb.get(), 0, i & 1 ? bb.get() : ba.get(), 0, big);
                EXPECT(l->close() == gpu::Status::ok, "busy close");
                return l;
            };
            auto lc = busy(gpu::QueueType::compute), ly = busy(gpu::QueueType::copy);
            gpu::CommandList* lcs[] = {lc.get()};
            gpu::CommandList* lys[] = {ly.get()};
            EXPECT(qc->execute(lcs) == gpu::Status::ok, "compute busy execute");
            EXPECT(qy->wait(gate.get(), 1) == gpu::Status::ok && qy->execute(lys) == gpu::Status::ok, "copy busy execute");
            qy->signal(fy.get(), 1);

            const auto capture_on = [&](gpu::Queue& queue, gpu::QueueType type, gpu::Fence& done, std::uint64_t value,
                                        const std::string& path) {
                auto l = dev->create_command_list(type);
                std::shared_ptr<C::TexJob> j = C::plan_textures(*dev, {C::Span{table.data(), table.size()}});
                C::record_texture_copies(*l, *j);
                j->flight = C::track(path, j->staged);
                C::after_gpu([j, path](bool ok) { C::finish_textures(j, path, ok); }, j->flight);
                EXPECT(l->close() == gpu::Status::ok, "capture close");
                gpu::CommandList* one[] = {l.get()};
                EXPECT(queue.execute(one) == gpu::Status::ok, "capture execute");
                queue.signal(&done, value);
                for (C::Completion& f : C::take_completions()) done.on_completion(value, [f] { f(true); });
                return j;
            };
            const std::uint64_t finished0 = C::budget().finished.load();
            const std::string held_path = out + "/selftest_held.tex", free_path = out + "/selftest_free.tex";
            std::remove(held_path.c_str());
            EXPECT(q->wait(gate.get(), 1) == gpu::Status::ok, "wait");
            auto held = capture_on(*q, gpu::QueueType::direct, *fq, 1, held_path);
            EXPECT(held->staged > 0 && C::budget().inflight.load() == held->staged, "held capture in flight: %llu",
                   (unsigned long long)C::budget().inflight.load());
            EXPECT(held->flight->stage.load() == C::Stage::submitted, "held capture marked submitted");
            bool gave_up = false;
            for (int i = 0; i < 600 && !gave_up; ++i) {
                gave_up = held->flight->stage.load() == C::Stage::gave_up;
                if (!gave_up) usleep(10000);
            }
            EXPECT(gave_up && C::flights().gave_up.load() == 1, "held capture given up after GTA6RT_METAL_CAPTURE_GIVEUP_S");
            EXPECT(C::budget().inflight.load() == 0, "its bytes left the in-flight count: %llu",
                   (unsigned long long)C::budget().inflight.load());
            EXPECT(fq->completed_value() == 0 && access(held_path.c_str(), F_OK) != 0, "nothing written while held");

            auto free_job = capture_on(*qc, gpu::QueueType::compute, *fc, 1, free_path);
            EXPECT(wait_written(finished0 + 1), "a capture on another queue is written while the first is held");
            EXPECT(fq->completed_value() == 0, "the held queue is still held");
            EXPECT(access(free_path.c_str(), F_OK) == 0, "free capture file");

            EXPECT(gate->signal_cpu(1) == gpu::Status::ok, "gate opened");
            EXPECT(wait_written(finished0 + 2), "the late completion is written");
            EXPECT(C::flights().late.load() == 1, "one late completion: %llu", (unsigned long long)C::flights().late.load());
            EXPECT(C::budget().inflight.load() == 0, "in-flight count after the late completion: %llu (not released twice)",
                   (unsigned long long)C::budget().inflight.load());
            std::vector<std::uint8_t> h, f, ref;
            C::slurp(held_path, h), C::slurp(free_path, f), C::slurp(tex_path, ref);
            EXPECT(!h.empty() && h == f && h == ref, "late, free and first files hold the same bytes (%zu %zu %zu)", h.size(),
                   f.size(), ref.size());
            EXPECT(fy->wait_cpu(1, 10'000'000'000ull) == gpu::Status::ok && qc->wait_idle(10'000'000'000ull) == gpu::Status::ok,
                   "busy queues drained");

            const std::uint64_t written0 = C::budget().written.load();
            auto dl = dev->create_command_list(gpu::QueueType::direct);
            std::shared_ptr<C::TexJob> dj = C::plan_textures(*dev, {C::Span{table.data(), table.size()}});
            C::record_texture_copies(*dl, *dj);
            dj->flight = C::track("dropped", dj->staged);
            C::after_gpu([dj](bool ok) { C::finish_textures(dj, "unused", ok); }, dj->flight);
            EXPECT(C::budget().written.load() == written0 + dj->staged && dj->staged, "dropped capture reserved");
            C::drop_completions();
            EXPECT(dj->flight->stage.load() == C::Stage::dropped && C::budget().inflight.load() == 0 &&
                       C::budget().written.load() == written0,
                   "a dropped submission releases its bytes");
            if (failures == before)
                std::printf("PASS held capture: given up after 2 s with its bytes released, another queue's capture written "
                            "meanwhile, the late completion written once (identical bytes), drop releases\n");
        }
        std::printf("%s: %d failures\n", failures ? "FAIL" : "PASS", failures);
        return failures ? 1 : 0;
    }
}
