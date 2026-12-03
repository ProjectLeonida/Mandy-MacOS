#include "test_util.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

using namespace gta6rt::gpu;

namespace {

bool run(Queue& q, CommandList& list) {
    if (list.close() != Status::ok) return false;
    CommandList* lists[] = {&list};
    return q.execute(lists) == Status::ok && q.wait_idle(10'000'000'000ull) == Status::ok;
}

std::unique_ptr<Texture> make(Device& dev, std::uint32_t format, bool depth, std::uint32_t layers) {
    TextureDesc d;
    d.dimension = layers > 1 ? TextureDimension::tex2d_array : TextureDimension::tex2d;
    d.format = format;
    d.width = 61;
    d.height = 37;
    d.depth_or_layers = layers;
    d.usage = usage::shader_read | usage::copy | usage::unordered_access | usage::render_target |
              usage::pixel_format_view;
    if (depth) d.usage |= usage::depth_stencil;
    return dev.create_texture(d);
}

std::vector<std::uint8_t> pattern(std::uint32_t bpp, std::uint32_t layers) {
    std::vector<std::uint8_t> out(std::size_t(bpp) * 61 * 37 * layers);
    for (std::uint32_t i = 0; i < out.size() / bpp; ++i) {
        if (bpp == 4) {
            const float v = float((i * 2654435761u) % 1000003u) / 1000003.0f;
            std::memcpy(out.data() + i * 4, &v, 4);
        } else if (bpp == 2) {
            const std::uint16_t v = std::uint16_t(i * 40503u + 7);
            std::memcpy(out.data() + i * 2, &v, 2);
        } else {
            out[i] = std::uint8_t(i * 151u + 3);
        }
    }
    return out;
}

bool upload(Device& dev, Queue& q, Texture& texture, std::uint32_t bpp, std::uint32_t layer,
            const std::vector<std::uint8_t>& bytes, bool depth_plane) {
    auto list = dev.create_command_list(QueueType::direct);
    auto buf = dev.create_buffer({std::uint64_t(61) * 37 * bpp, MemoryKind::upload, usage::copy, "plane upload"});
    if (!list || !buf) return false;
    std::memcpy(buf->cpu_pointer(), bytes.data() + std::size_t(layer) * 61 * 37 * bpp, std::size_t(61) * 37 * bpp);
    BufferTextureCopy c;
    c.buffer = buf.get();
    c.row_pitch = 61 * bpp;
    c.texture = &texture;
    c.layer = layer;
    c.depth_plane = depth_plane;
    list->copy_buffer_to_texture(c);
    return run(q, *list);
}

bool read_layer(Device& dev, Queue& q, Texture& texture, std::uint32_t bpp, std::uint32_t layer,
                std::vector<std::uint8_t>& out, bool depth_plane) {
    auto list = dev.create_command_list(QueueType::direct);
    auto buf = dev.create_buffer({std::uint64_t(61) * 37 * bpp, MemoryKind::readback, usage::copy, "plane readback"});
    if (!list || !buf) return false;
    std::memset(buf->cpu_pointer(), 0xee, std::size_t(61) * 37 * bpp);
    BufferTextureCopy c;
    c.buffer = buf.get();
    c.row_pitch = 61 * bpp;
    c.texture = &texture;
    c.layer = layer;
    c.depth_plane = depth_plane;
    list->copy_texture_to_buffer(c);
    if (!run(q, *list)) return false;
    const auto* p = static_cast<const std::uint8_t*>(buf->cpu_pointer());
    out.assign(p, p + std::size_t(61) * 37 * bpp);
    return true;
}

void copy_plane(Device& dev, Queue& q, Texture& depth, Texture& colour, PlaneCopyKind kind, bool to_colour,
                std::uint32_t layers) {
    auto list = dev.create_command_list(QueueType::direct);
    PlaneCopy c;
    c.depth = &depth;
    c.colour = &colour;
    c.kind = kind;
    c.to_colour = to_colour;
    c.layer_count = layers;
    list->copy_plane(c);
    CHECK(run(q, *list), "copy_plane kind %u, to colour %d", unsigned(kind), to_colour);
}

void compare(const char* name, const char* what, const std::vector<std::uint8_t>& got,
             const std::vector<std::uint8_t>& want, std::uint32_t layer, std::uint32_t layers) {
    const std::size_t bytes = want.size() / layers;
    const std::size_t wrong = got.size() != bytes
                                  ? got.size()
                                  : std::size_t(std::mismatch(got.begin(), got.end(), want.begin() + std::size_t(layer) * bytes,
                                                              want.begin() + std::size_t(layer + 1) * bytes).first - got.begin());
    CHECK(!wrong, "%s: %s, %zu bytes differ in layer %u", name, what, wrong, layer);
}

void raw_case(Device& dev, Queue& q, const char* name, std::uint32_t depth_format, std::uint32_t colour_format,
              PlaneCopyKind kind, std::uint32_t bpp, std::uint32_t layers) {
    auto depth = make(dev, depth_format, true, layers), colour = make(dev, colour_format, false, layers);
    CHECK(depth && colour, "%s textures", name);
    if (!depth || !colour) return;
    const auto want = pattern(bpp, layers);
    const bool combined = depth_format == format::d32_float_s8x24_uint;
    if (kind == PlaneCopyKind::stencil) {
        // Start in the colour plane: there is deliberately no colour-format descriptor for a stencil texture.
        for (std::uint32_t l = 0; l < layers; ++l) CHECK(upload(dev, q, *colour, bpp, l, want, false), "%s upload %u", name, l);
        copy_plane(dev, q, *depth, *colour, kind, false, layers);
        copy_plane(dev, q, *depth, *colour, kind, true, layers);
        for (std::uint32_t l = 0; l < layers; ++l) {
            std::vector<std::uint8_t> got;
            CHECK(read_layer(dev, q, *colour, bpp, l, got, false), "%s read colour %u", name, l);
            compare(name, "stencil round trip", got, want, l, layers);
        }
        return;
    }
    for (std::uint32_t l = 0; l < layers; ++l) CHECK(upload(dev, q, *depth, bpp, l, want, combined), "%s upload %u", name, l);
    copy_plane(dev, q, *depth, *colour, kind, true, layers);
    for (std::uint32_t l = 0; l < layers; ++l) {
        std::vector<std::uint8_t> got;
        CHECK(read_layer(dev, q, *colour, bpp, l, got, false), "%s read colour %u", name, l);
        compare(name, "depth -> colour", got, want, l, layers);
    }
    copy_plane(dev, q, *depth, *colour, kind, false, layers);
    for (std::uint32_t l = 0; l < layers; ++l) {
        std::vector<std::uint8_t> got;
        CHECK(read_layer(dev, q, *depth, bpp, l, got, combined), "%s read depth %u", name, l);
        compare(name, "colour -> depth", got, want, l, layers);
    }
}

void convert_case(Device& dev, Queue& q) {
    constexpr const char* name = "Depth32Float_Stencil8 <-> R16Unorm";
    auto depth = make(dev, format::d32_float_s8x24_uint, true, 2), colour = make(dev, format::r16_unorm, false, 2);
    CHECK(depth && colour, "%s textures", name);
    if (!depth || !colour) return;
    const auto input = pattern(4, 2);
    for (std::uint32_t l = 0; l < 2; ++l) CHECK(upload(dev, q, *depth, 4, l, input, true), "%s upload %u", name, l);
    copy_plane(dev, q, *depth, *colour, PlaneCopyKind::depth_unorm16, true, 2);
    auto check = [&](const char* what) {
        for (std::uint32_t l = 0; l < 2; ++l) {
            std::vector<std::uint8_t> got;
            CHECK(read_layer(dev, q, *colour, 2, l, got, false), "%s read colour %u", name, l);
            int wrong = 0;
            for (std::uint32_t i = 0; i < 61 * 37 && got.size() == 61 * 37 * 2; ++i) {
                float v;
                std::memcpy(&v, input.data() + (std::size_t(l) * 61 * 37 + i) * 4, 4);
                const auto expected = std::uint16_t(std::nearbyint(std::clamp(v, 0.0f, 1.0f) * 65535.0f));
                std::uint16_t actual;
                std::memcpy(&actual, got.data() + i * 2, 2);
                wrong += actual != expected;
            }
            CHECK(!wrong, "%s: %s, %d texels differ in layer %u", name, what, wrong, l);
        }
    };
    check("float depth quantised to R16");
    copy_plane(dev, q, *depth, *colour, PlaneCopyKind::depth_unorm16, false, 2);
    copy_plane(dev, q, *depth, *colour, PlaneCopyKind::depth_unorm16, true, 2);
    check("depth/colour/depth round trip");
}

}  // namespace

int main() {
    auto dev = gta6rt::metal::create_device();
    auto q = dev ? dev->create_queue(QueueType::direct, "depth-stencil planes") : nullptr;
    CHECK(dev && q, "Metal device and queue");
    if (!dev || !q) return test::finish("metal_test_plane");
    raw_case(*dev, *q, "Depth16Unorm <-> R16Unorm", format::d16_unorm, format::r16_unorm, PlaneCopyKind::depth, 2, 6);
    raw_case(*dev, *q, "Depth32Float <-> R32Float", format::d32_float, format::r32_float, PlaneCopyKind::depth, 4, 1);
    raw_case(*dev, *q, "Depth32Float_Stencil8 depth <-> R32Float", format::d32_float_s8x24_uint, format::r32_float,
             PlaneCopyKind::depth, 4, 1);
    raw_case(*dev, *q, "Depth32Float_Stencil8 stencil <-> R8Uint", format::d32_float_s8x24_uint, format::r8_uint,
             PlaneCopyKind::stencil, 1, 1);
    convert_case(*dev, *q);
    return test::finish("metal_test_plane");
}
