// copy_plane (gpu.h v6): a depth or stencil plane into and out of a colour texture of the same size and layers, as
// the D3D12 layer's depth-stencil UAV planes use it at UNORDERED_ACCESS transitions. Each direction is checked on its
// own (the other texture holds different bytes before the copy, and an unrelated plane copy overwrites the queue's
// scratch buffer in between), bit-exact for raw copies and the unorm16 round trip, against the kernels' own
// arithmetic for float depth -> unorm16.

#include "test_util.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

using namespace gta6rt::gpu;

namespace {

struct Shape {
    std::uint32_t w, h, layers;
    std::size_t texels() const { return std::size_t(w) * h; }
};

bool run(Queue& q, CommandList& list) {
    if (list.close() != Status::ok) return false;
    CommandList* lists[] = {&list};
    return q.execute(lists) == Status::ok && q.wait_idle(10'000'000'000ull) == Status::ok;
}

std::unique_ptr<Texture> make_depth(Device& dev, std::uint32_t format, Shape s) {
    TextureDesc d;
    d.dimension = s.layers > 1 ? TextureDimension::tex2d_array : TextureDimension::tex2d;
    d.format = format;
    d.width = s.w;
    d.height = s.h;
    d.depth_or_layers = s.layers;
    d.usage = usage::shader_read | usage::depth_stencil | usage::copy | usage::pixel_format_view;
    d.label = "plane test depth";
    return dev.create_texture(d);
}

std::unique_ptr<Texture> make_plane(Device& dev, std::uint32_t format, Shape s) {
    TextureDesc d;
    d.dimension = s.layers > 1 ? TextureDimension::tex2d_array : TextureDimension::tex2d;
    d.format = format;
    d.width = s.w;
    d.height = s.h;
    d.depth_or_layers = s.layers;
    d.usage = usage::copy | usage::pixel_format_view | usage::shader_read | usage::unordered_access |
              usage::render_target;
    d.label = "plane test colour";
    return dev.create_texture(d);
}

// One layer's bytes; `seed` makes patterns that differ from each other everywhere.
std::vector<std::uint8_t> pattern(std::uint32_t bpp, Shape s, std::uint32_t seed, bool depth_float) {
    std::vector<std::uint8_t> out(std::size_t(bpp) * s.texels() * s.layers);
    const std::size_t n = out.size() / bpp;
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t x = std::uint32_t(i) * 2654435761u + seed * 0x9e3779b9u + 0x7f4a7c15u;
        if (bpp == 4 && depth_float) {
            float v = float(x >> 8) / 16777216.0f;
            if (i % 97 == 0) v = 0.0f;
            if (i % 89 == 0) v = 1.0f;
            if (i % 83 == 0) v = float(i % 65536) / 65535.0f;
            std::memcpy(out.data() + i * 4, &v, 4);
        } else if (bpp == 4) {
            std::memcpy(out.data() + i * 4, &x, 4);
        } else if (bpp == 2) {
            std::uint16_t v = std::uint16_t(x >> 7);
            if (i % 101 == 0) v = 0;
            if (i % 103 == 0) v = 0xffff;
            std::memcpy(out.data() + i * 2, &v, 2);
        } else {
            out[i] = std::uint8_t(x >> 13);
        }
    }
    return out;
}

const std::uint8_t* layer_of(const std::vector<std::uint8_t>& all, std::uint32_t bpp, Shape s, std::uint32_t layer) {
    return all.data() + std::size_t(layer) * s.texels() * bpp;
}

bool upload(Device& dev, Queue& q, Texture& t, std::uint32_t bpp, Shape s, std::uint32_t layer, const std::uint8_t* bytes,
            bool depth_plane) {
    auto list = dev.create_command_list(QueueType::direct);
    auto buf = dev.create_buffer({std::uint64_t(s.texels()) * bpp, MemoryKind::upload, usage::copy, "plane upload"});
    if (!list || !buf) return false;
    std::memcpy(buf->cpu_pointer(), bytes, s.texels() * bpp);
    BufferTextureCopy c;
    c.buffer = buf.get();
    c.row_pitch = s.w * bpp;
    c.texture = &t;
    c.layer = layer;
    c.depth_plane = depth_plane;
    list->copy_buffer_to_texture(c);
    return run(q, *list);
}

bool upload_all(Device& dev, Queue& q, Texture& t, std::uint32_t bpp, Shape s, const std::vector<std::uint8_t>& all,
                bool depth_plane) {
    for (std::uint32_t l = 0; l < s.layers; ++l)
        if (!upload(dev, q, t, bpp, s, l, layer_of(all, bpp, s, l), depth_plane)) return false;
    return true;
}

bool read_layer(Device& dev, Queue& q, Texture& t, std::uint32_t bpp, Shape s, std::uint32_t layer,
                std::vector<std::uint8_t>& out, bool depth_plane) {
    auto list = dev.create_command_list(QueueType::direct);
    auto buf = dev.create_buffer({std::uint64_t(s.texels()) * bpp, MemoryKind::readback, usage::copy, "plane readback"});
    if (!list || !buf) return false;
    std::memset(buf->cpu_pointer(), 0xee, s.texels() * bpp);
    BufferTextureCopy c;
    c.buffer = buf.get();
    c.row_pitch = s.w * bpp;
    c.texture = &t;
    c.layer = layer;
    c.depth_plane = depth_plane;
    list->copy_texture_to_buffer(c);
    if (!run(q, *list)) return false;
    const auto* p = static_cast<const std::uint8_t*>(buf->cpu_pointer());
    out.assign(p, p + s.texels() * bpp);
    return true;
}

bool plane_copy(Device& dev, Queue& q, Texture& depth, Texture& colour, PlaneCopyKind kind, bool to_colour,
                std::uint32_t first, std::uint32_t count) {
    auto list = dev.create_command_list(QueueType::direct);
    PlaneCopy c;
    c.depth = &depth;
    c.colour = &colour;
    c.kind = kind;
    c.to_colour = to_colour;
    c.first_layer = first;
    c.layer_count = count;
    list->copy_plane(c);
    return run(q, *list);
}

// Bytes of `t`'s layer that differ from `want` (the layer's slice of all layers).
std::size_t differ(Device& dev, Queue& q, Texture& t, std::uint32_t bpp, Shape s, std::uint32_t layer,
                   const std::vector<std::uint8_t>& want, bool depth_plane) {
    std::vector<std::uint8_t> got;
    if (!read_layer(dev, q, t, bpp, s, layer, got, depth_plane)) return SIZE_MAX;
    const std::uint8_t* w = layer_of(want, bpp, s, layer);
    std::size_t n = 0;
    for (std::size_t i = 0; i < got.size(); ++i) n += got[i] != w[i];
    return n;
}

// Another plane copy of unrelated bytes through the same queue: the scratch buffer no longer holds the last copy's.
void clobber_scratch(Device& dev, Queue& q, Shape s) {
    auto d = make_depth(dev, format::d32_float, s);
    auto c = make_plane(dev, format::r32_float, s);
    if (!d || !c) return;
    const auto junk = pattern(4, s, 991, true);
    upload_all(dev, q, *c, 4, s, junk, false);
    CHECK(plane_copy(dev, q, *d, *c, PlaneCopyKind::depth, false, 0, s.layers), "scratch clobber copy");
}

// Raw depth: depth -> colour, colour -> depth, then one layer each way with the rest untouched.
void raw_depth(Device& dev, Queue& q, const char* name, std::uint32_t depth_format, std::uint32_t colour_format,
               std::uint32_t bpp, Shape s) {
    const bool combined = depth_format == format::d32_float_s8x24_uint || depth_format == format::d24_unorm_s8_uint;
    auto depth = make_depth(dev, depth_format, s);
    auto colour = make_plane(dev, colour_format, s);
    CHECK(depth && colour, "%s: textures", name);
    if (!depth || !colour) return;
    const auto a = pattern(bpp, s, 1, bpp == 4), b = pattern(bpp, s, 2, bpp == 4), c = pattern(bpp, s, 3, bpp == 4);
    CHECK(upload_all(dev, q, *depth, bpp, s, a, combined), "%s: upload depth", name);
    CHECK(upload_all(dev, q, *colour, bpp, s, b, false), "%s: upload colour", name);
    CHECK(plane_copy(dev, q, *depth, *colour, PlaneCopyKind::depth, true, 0, s.layers), "%s: depth -> colour", name);
    for (std::uint32_t l = 0; l < s.layers; ++l) {
        const std::size_t n = differ(dev, q, *colour, bpp, s, l, a, false);
        CHECK(!n, "%s: depth -> colour, layer %u: %zu bytes differ", name, l, n);
    }
    clobber_scratch(dev, q, s);
    CHECK(upload_all(dev, q, *colour, bpp, s, b, false), "%s: upload colour 2", name);
    CHECK(plane_copy(dev, q, *depth, *colour, PlaneCopyKind::depth, false, 0, s.layers), "%s: colour -> depth", name);
    for (std::uint32_t l = 0; l < s.layers; ++l) {
        const std::size_t n = differ(dev, q, *depth, bpp, s, l, b, combined);
        CHECK(!n, "%s: colour -> depth, layer %u: %zu bytes differ", name, l, n);
    }
    if (s.layers < 3) return;
    // One layer in the middle each way; every other layer keeps what it had.
    CHECK(upload(dev, q, *colour, bpp, s, 1, layer_of(c, bpp, s, 1), false), "%s: upload colour layer 1", name);
    CHECK(plane_copy(dev, q, *depth, *colour, PlaneCopyKind::depth, false, 1, 1), "%s: layer 1 -> depth", name);
    CHECK(upload(dev, q, *depth, bpp, s, s.layers - 1, layer_of(c, bpp, s, s.layers - 1), combined),
          "%s: upload depth last layer", name);
    CHECK(plane_copy(dev, q, *depth, *colour, PlaneCopyKind::depth, true, s.layers - 1, 1), "%s: last layer -> colour",
          name);
    for (std::uint32_t l = 0; l < s.layers; ++l) {
        const bool written_depth = l == 1 || l == s.layers - 1;
        std::size_t n = differ(dev, q, *depth, bpp, s, l, written_depth ? c : b, combined);
        CHECK(!n, "%s: partial copies, depth layer %u: %zu bytes differ", name, l, n);
        const bool written_colour = l == 1 || l == s.layers - 1;
        n = differ(dev, q, *colour, bpp, s, l, written_colour ? c : b, false);
        CHECK(!n, "%s: partial copies, colour layer %u: %zu bytes differ", name, l, n);
    }
}

std::uint16_t to_unorm16(float v) {
    const float c = std::min(std::max(v, 0.0f), 1.0f);
    return std::uint16_t(std::nearbyint(c * 65535.0f));
}

// Float depth (a Depth32Float_Stencil8 texture: the D16S8 / D24S8 families on Metal) seen through an R16_UNORM UAV.
void unorm16_depth(Device& dev, Queue& q, const char* name, std::uint32_t depth_format, Shape s) {
    const bool combined = depth_format == format::d32_float_s8x24_uint || depth_format == format::d24_unorm_s8_uint;
    auto depth = make_depth(dev, depth_format, s);
    auto colour = make_plane(dev, format::r16_unorm, s);
    CHECK(depth && colour, "%s: textures", name);
    if (!depth || !colour) return;
    const auto f = pattern(4, s, 11, true);
    const auto u = pattern(2, s, 12, false), junk = pattern(2, s, 13, false);
    CHECK(upload_all(dev, q, *depth, 4, s, f, combined), "%s: upload depth", name);
    CHECK(upload_all(dev, q, *colour, 2, s, junk, false), "%s: upload colour", name);
    CHECK(plane_copy(dev, q, *depth, *colour, PlaneCopyKind::depth_unorm16, true, 0, s.layers), "%s: depth -> R16", name);
    for (std::uint32_t l = 0; l < s.layers; ++l) {
        std::vector<std::uint8_t> got;
        CHECK(read_layer(dev, q, *colour, 2, s, l, got, false), "%s: read colour %u", name, l);
        std::size_t wrong = 0, off_by_one = 0;
        for (std::size_t i = 0; i < s.texels() && got.size() == s.texels() * 2; ++i) {
            float v;
            std::memcpy(&v, layer_of(f, 4, s, l) + i * 4, 4);
            std::uint16_t g;
            std::memcpy(&g, got.data() + i * 2, 2);
            const std::uint16_t e = to_unorm16(v);
            if (g != e) ++(std::abs(int(g) - int(e)) == 1 ? off_by_one : wrong);
        }
        CHECK(!wrong && !off_by_one, "%s: float -> unorm16, layer %u: %zu texels off by one, %zu more", name, l,
              off_by_one, wrong);
    }
    clobber_scratch(dev, q, s);
    CHECK(upload_all(dev, q, *colour, 2, s, u, false), "%s: upload unorm16", name);
    CHECK(plane_copy(dev, q, *depth, *colour, PlaneCopyKind::depth_unorm16, false, 0, s.layers), "%s: R16 -> depth", name);
    float worst_ulps = 0;
    for (std::uint32_t l = 0; l < s.layers; ++l) {
        std::vector<std::uint8_t> got;
        CHECK(read_layer(dev, q, *depth, 4, s, l, got, combined), "%s: read depth %u", name, l);
        std::size_t wrong = 0;
        for (std::size_t i = 0; i < s.texels() && got.size() == s.texels() * 4; ++i) {
            std::uint16_t v;
            std::memcpy(&v, layer_of(u, 2, s, l) + i * 2, 2);
            float g;
            std::memcpy(&g, got.data() + i * 4, 4);
            const float e = float(v) / 65535.0f;
            if (g != e) {
                const float ulp = std::max(std::nextafter(e, 2.0f) - e, 1e-30f);
                worst_ulps = std::max(worst_ulps, std::fabs(g - e) / ulp);
            }
            wrong += to_unorm16(g) != v;
        }
        CHECK(!wrong, "%s: unorm16 -> depth, layer %u: %zu texels do not map back to their unorm16", name, l, wrong);
    }
    CHECK(worst_ulps <= 1.0f, "%s: unorm16 -> depth: %.1f ulps from v / 65535", name, worst_ulps);
    std::printf("%s: unorm16 -> float depth within %.1f ulp of v / 65535\n", name, worst_ulps);
    CHECK(upload_all(dev, q, *colour, 2, s, junk, false), "%s: upload colour 3", name);
    CHECK(plane_copy(dev, q, *depth, *colour, PlaneCopyKind::depth_unorm16, true, 0, s.layers), "%s: depth -> R16 again",
          name);
    for (std::uint32_t l = 0; l < s.layers; ++l) {
        const std::size_t n = differ(dev, q, *colour, 2, s, l, u, false);
        CHECK(!n, "%s: unorm16 -> depth -> unorm16, layer %u: %zu bytes differ", name, l, n);
    }
}

// The stencil byte of a Depth32Float_Stencil8 texture through an R8_UINT plane, and the two planes of one texture
// leave each other alone.
void stencil(Device& dev, Queue& q, const char* name, std::uint32_t depth_format, Shape s) {
    auto depth = make_depth(dev, depth_format, s);
    auto other = make_depth(dev, depth_format, s);
    auto in = make_plane(dev, format::r8_uint, s), out = make_plane(dev, format::r8_uint, s);
    auto other_in = make_plane(dev, format::r8_uint, s);
    auto depth_plane = make_plane(dev, format::r32_float, s);
    CHECK(depth && other && in && out && other_in && depth_plane, "%s: textures", name);
    if (!depth || !other || !in || !out || !other_in || !depth_plane) return;
    const auto p = pattern(1, s, 21, false), r = pattern(1, s, 22, false), junk = pattern(1, s, 23, false);
    const auto z = pattern(4, s, 24, true), z2 = pattern(4, s, 25, true);
    CHECK(upload_all(dev, q, *depth, 4, s, z, true), "%s: upload depth", name);
    CHECK(upload_all(dev, q, *in, 1, s, p, false), "%s: upload stencil source", name);
    CHECK(upload_all(dev, q, *out, 1, s, junk, false), "%s: upload stencil target", name);
    CHECK(upload_all(dev, q, *other_in, 1, s, r, false), "%s: upload other stencil", name);
    CHECK(plane_copy(dev, q, *depth, *in, PlaneCopyKind::stencil, false, 0, s.layers), "%s: R8 -> stencil", name);
    CHECK(plane_copy(dev, q, *other, *other_in, PlaneCopyKind::stencil, false, 0, s.layers), "%s: other R8 -> stencil",
          name);
    CHECK(plane_copy(dev, q, *depth, *out, PlaneCopyKind::stencil, true, 0, s.layers), "%s: stencil -> R8", name);
    for (std::uint32_t l = 0; l < s.layers; ++l) {
        std::size_t n = differ(dev, q, *out, 1, s, l, p, false);
        CHECK(!n, "%s: R8 -> stencil -> R8, layer %u: %zu bytes differ", name, l, n);
        n = differ(dev, q, *depth, 4, s, l, z, true);
        CHECK(!n, "%s: stencil copies left the depth alone, layer %u: %zu bytes differ", name, l, n);
    }
    // A depth copy into the same texture leaves the stencil alone.
    CHECK(upload_all(dev, q, *depth_plane, 4, s, z2, false), "%s: upload depth plane", name);
    CHECK(plane_copy(dev, q, *depth, *depth_plane, PlaneCopyKind::depth, false, 0, s.layers), "%s: R32F -> depth", name);
    CHECK(upload_all(dev, q, *out, 1, s, junk, false), "%s: upload stencil target 2", name);
    CHECK(plane_copy(dev, q, *depth, *out, PlaneCopyKind::stencil, true, 0, s.layers), "%s: stencil -> R8 again", name);
    for (std::uint32_t l = 0; l < s.layers; ++l) {
        std::size_t n = differ(dev, q, *out, 1, s, l, p, false);
        CHECK(!n, "%s: depth copy left the stencil alone, layer %u: %zu bytes differ", name, l, n);
        n = differ(dev, q, *depth, 4, s, l, z2, true);
        CHECK(!n, "%s: R32F -> depth with a stencil, layer %u: %zu bytes differ", name, l, n);
    }
}

// Upload, plane copy and readback in ONE command list: the copy's own ordering against the copies around it.
void one_list(Device& dev, Queue& q, Shape s) {
    auto depth = make_depth(dev, format::d16_unorm, s);
    auto colour = make_plane(dev, format::r16_unorm, s);
    auto up = dev.create_buffer({std::uint64_t(s.texels()) * 2, MemoryKind::upload, usage::copy, "one list up"});
    auto down = dev.create_buffer({std::uint64_t(s.texels()) * 2, MemoryKind::readback, usage::copy, "one list down"});
    auto list = dev.create_command_list(QueueType::direct);
    CHECK(depth && colour && up && down && list, "one list: objects");
    if (!depth || !colour || !up || !down || !list) return;
    const auto a = pattern(2, s, 31, false), b = pattern(2, s, 32, false);
    std::memcpy(up->cpu_pointer(), a.data(), s.texels() * 2);
    CHECK(upload(dev, q, *depth, 2, s, 0, b.data(), false), "one list: depth");
    std::memset(down->cpu_pointer(), 0xee, s.texels() * 2);
    BufferTextureCopy c;
    c.buffer = up.get();
    c.row_pitch = s.w * 2;
    c.texture = colour.get();
    list->copy_buffer_to_texture(c);
    PlaneCopy k;
    k.depth = depth.get();
    k.colour = colour.get();
    k.to_colour = false;
    list->copy_plane(k);
    k.to_colour = true;
    list->copy_plane(k);
    c.buffer = down.get();
    c.texture = depth.get();
    list->copy_texture_to_buffer(c);
    CHECK(run(q, *list), "one list: run");
    std::size_t n = 0;
    for (std::size_t i = 0; i < s.texels() * 2; ++i) n += static_cast<const std::uint8_t*>(down->cpu_pointer())[i] != a[i];
    CHECK(!n, "one list: upload -> colour -> depth -> colour -> readback: %zu bytes differ", n);
}

// Wall time of 20 plane copies in one command list (each joins the work before and after it), per copy: what a UAV
// entry or exit of the title's screen-size depths costs, an upper bound with the submission included.
void timing(Device& dev, Queue& q, const char* name, std::uint32_t depth_format, std::uint32_t colour_format,
            PlaneCopyKind kind, Shape s) {
    auto depth = make_depth(dev, depth_format, s);
    auto colour = make_plane(dev, colour_format, s);
    if (!depth || !colour) return;
    const auto once = [&](int copies) {
        auto list = dev.create_command_list(QueueType::direct);
        for (int i = 0; i < copies; ++i) {
            PlaneCopy k;
            k.depth = depth.get();
            k.colour = colour.get();
            k.kind = kind;
            k.to_colour = i % 2 == 0;
            list->copy_plane(k);
        }
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = run(q, *list);
        return ok ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() : -1.0;
    };
    once(2);
    const double one = once(1), twenty = once(21);
    std::printf("timing %s: %.3f ms a copy (21 in one list: %.2f ms; one alone: %.3f ms)\n", name,
                (twenty - one) / 20.0, twenty, one);
}

}  // namespace

int main() {
    auto dev = gta6rt::metal::create_device();
    auto q = dev ? dev->create_queue(QueueType::direct, "depth-stencil planes") : nullptr;
    CHECK(dev && q, "Metal device and queue");
    if (!dev || !q) return test::finish("metal_test_plane");
    test::print_caps(dev->caps());
    const Shape odd{61, 37, 1}, cube{61, 37, 6}, arr3{61, 37, 3};
    raw_depth(*dev, *q, "Depth16Unorm <-> R16Unorm, 6 layers", format::d16_unorm, format::r16_unorm, 2, cube);
    raw_depth(*dev, *q, "Depth32Float <-> R32Float, 3 layers", format::d32_float, format::r32_float, 4, arr3);
    raw_depth(*dev, *q, "D32S8 depth <-> R32Float, 3 layers", format::d32_float_s8x24_uint, format::r32_float, 4, arr3);
    raw_depth(*dev, *q, "Depth16Unorm <-> R16Unorm, 1536x1536", format::d16_unorm, format::r16_unorm, 2, {1536, 1536, 1});
    unorm16_depth(*dev, *q, "D24S8 depth <-> R16Unorm, 2 layers", format::d24_unorm_s8_uint, {61, 37, 2});
    unorm16_depth(*dev, *q, "D32 depth <-> R16Unorm, 3 layers", format::d32_float, arr3);
    unorm16_depth(*dev, *q, "D24S8 depth <-> R16Unorm, 1280x720", format::d24_unorm_s8_uint, {1280, 720, 1});
    stencil(*dev, *q, "D24S8 stencil <-> R8Uint", format::d24_unorm_s8_uint, odd);
    stencil(*dev, *q, "D32S8 stencil <-> R8Uint, 2 layers", format::d32_float_s8x24_uint, {61, 37, 2});
    stencil(*dev, *q, "D24S8 stencil <-> R8Uint, 1280x720", format::d24_unorm_s8_uint, {1280, 720, 1});
    one_list(*dev, *q, odd);
    timing(*dev, *q, "1280x720 D32S8 <-> R32Float", format::d32_float_s8x24_uint, format::r32_float, PlaneCopyKind::depth,
           {1280, 720, 1});
    timing(*dev, *q, "1920x1080 D32 <-> R32Float", format::d32_float, format::r32_float, PlaneCopyKind::depth,
           {1920, 1080, 1});
    timing(*dev, *q, "1280x720 D24S8 <-> R16Unorm", format::d24_unorm_s8_uint, format::r16_unorm,
           PlaneCopyKind::depth_unorm16, {1280, 720, 1});
    timing(*dev, *q, "1280x720 D24S8 stencil <-> R8Uint", format::d24_unorm_s8_uint, format::r8_uint, PlaneCopyKind::stencil,
           {1280, 720, 1});
    timing(*dev, *q, "256x256x6 D16 <-> R16Unorm", format::d16_unorm, format::r16_unorm, PlaneCopyKind::depth,
           {256, 256, 6});
    test::print_stats(dev->stats());
    return test::finish("metal_test_plane");
}
