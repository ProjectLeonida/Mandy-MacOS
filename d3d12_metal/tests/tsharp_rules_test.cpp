// The per-class rules of tsharp_rules.h on synthetic T#s, and the Metal views make_view builds from their output
// (port/metal create_texture_view), read back texel by texel. Run through shaderc_msl/tools/tmem_slot.sh.

#include "../shims/tsharp_rules.h"
#include "test_util.h"

#include <cstdlib>
#include <cstring>
#include <vector>

using namespace gta6rt::gpu;
namespace g = leonida::gfx10;
namespace tr = rt::d3d12::tsharp_rules;

namespace {

std::uint32_t texel(std::uint32_t layer, std::uint32_t mip, std::uint32_t x, std::uint32_t y) {
    return 0x80000000u | (layer << 24) | (mip << 16) | (y << 8) | x;
}

bool submit(Queue& q, CommandList& list) {
    if (list.close() != Status::ok) return false;
    CommandList* lists[] = {&list};
    return q.execute(lists) == Status::ok && q.wait_idle(10'000'000'000ull) == Status::ok;
}

bool fill(Device& dev, Queue& q, Texture& t, std::uint32_t layer, std::uint32_t mip) {
    const std::uint32_t w = std::max(1u, t.desc().width >> mip), h = std::max(1u, t.desc().height >> mip);
    auto buf = dev.create_buffer({std::uint64_t(w) * h * 4, MemoryKind::upload, usage::copy, "fill"});
    auto list = dev.create_command_list(QueueType::direct);
    if (!buf || !list) return false;
    auto* p = static_cast<std::uint32_t*>(buf->cpu_pointer());
    for (std::uint32_t y = 0; y < h; ++y)
        for (std::uint32_t x = 0; x < w; ++x) p[y * w + x] = texel(layer, mip, x, y);
    BufferTextureCopy c;
    c.buffer = buf.get();
    c.row_pitch = w * 4;
    c.texture = &t;
    c.mip = mip;
    c.layer = layer;
    list->copy_buffer_to_texture(c);
    return submit(q, *list);
}

// make_view's mapping of a decoded T# to a view (dimension, levels, layers).
TextureViewDesc view_of(const g::Image& image) {
    TextureViewDesc d;
    switch (image.type) {
    case g::ImageType::image_1d: case g::ImageType::image_1d_array: d.dimension = TextureDimension::tex1d; break;
    case g::ImageType::image_2d_array: case g::ImageType::cube: d.dimension = TextureDimension::tex2d_array; break;
    case g::ImageType::image_3d: d.dimension = TextureDimension::tex3d; break;
    default: d.dimension = TextureDimension::tex2d; break;
    }
    const VkImageSubresourceRange r = g::vulkan_subresource_range(image, VK_IMAGE_ASPECT_COLOR_BIT);
    d.first_mip = r.baseMipLevel;
    d.mip_count = r.levelCount;
    d.first_layer = r.baseArrayLayer;
    d.layer_count = r.layerCount;
    return d;
}

int wrong_texels(Device& dev, Queue& q, Texture& view, std::uint32_t layer, std::uint32_t mip, std::uint32_t z = 0) {
    const std::uint32_t w = view.desc().width, h = view.desc().height;
    auto rb = dev.create_buffer({std::uint64_t(w) * h * 4, MemoryKind::readback, usage::copy, "readback"});
    auto list = dev.create_command_list(QueueType::direct);
    if (!rb || !list) return -1;
    std::memset(rb->cpu_pointer(), 0xee, std::size_t(w) * h * 4);
    BufferTextureCopy c;
    c.buffer = rb.get();
    c.row_pitch = w * 4;
    c.texture = &view;
    c.layer = z;
    list->copy_texture_to_buffer(c);
    if (!submit(q, *list)) return -1;
    const auto* p = static_cast<const std::uint32_t*>(rb->cpu_pointer());
    int wrong = 0;
    for (std::uint32_t y = 0; y < h; ++y)
        for (std::uint32_t x = 0; x < w; ++x) wrong += p[y * w + x] != texel(layer, mip, x, y);
    return wrong;
}

g::ImageWords tsharp(g::ImageType type, std::uint32_t w, std::uint32_t h, std::uint32_t first_mip, std::uint32_t mips,
                     std::uint32_t word4, std::uint32_t word5_low = 0) {
    g::Image i;
    i.address = 0x7800000000ull;
    i.format = 56;
    i.type = type;
    i.width = w;
    i.height = h;
    i.first_mip = first_mip;
    i.mip_count = mips;
    i.resource_mips = first_mip + mips;
    g::ImageWords words = g::encode(i);
    words[4] = word4;
    words[5] |= word5_low;
    return words;
}

void pure_rules() {
    g::Image image;
    CHECK(g::decode(tsharp(g::ImageType::image_2d_array, 8, 8, 0, 4, (0x1f7fu << 16) | 0x1f91u), image) &&
              image.first_layer == 8063 && image.layer_count == 19,
          "a 2D-array T# with data in word 4 decodes as layers %u+%u", image.first_layer, image.layer_count);
    CHECK(tr::clamp_layers(image, 1) && image.first_layer == 0 && image.layer_count == 1, "layers past a 1-layer texture: %u+%u",
          image.first_layer, image.layer_count);
    image.first_layer = 1;
    image.layer_count = 5;
    CHECK(tr::clamp_layers(image, 3) && image.first_layer == 1 && image.layer_count == 2, "layers 1-5 of 3: %u+%u",
          image.first_layer, image.layer_count);
    image.type = g::ImageType::cube;
    image.first_layer = 6;
    image.layer_count = 12;
    CHECK(tr::clamp_layers(image, 12) && image.first_layer == 6 && image.layer_count == 6, "cube 6+12 of 12: %u+%u",
          image.first_layer, image.layer_count);
    image.first_layer = 6;
    image.layer_count = 6;
    CHECK(tr::clamp_layers(image, 6) && image.first_layer == 0 && image.layer_count == 6, "cube 6+6 of 6: %u+%u",
          image.first_layer, image.layer_count);
    CHECK(!tr::clamp_layers(image, 5), "a cube T# on 5 layers stays refused");

    image = {};
    image.first_mip = 6;
    image.mip_count = 1;
    CHECK(tr::clamp_mips(image, 6) && image.first_mip == 5 && image.mip_count == 1, "mip 6 of 6 levels: %u+%u",
          image.first_mip, image.mip_count);
    image.first_mip = 2;
    image.mip_count = 6;
    CHECK(tr::clamp_mips(image, 5) && image.first_mip == 2 && image.mip_count == 3, "mips 2-7 of 5: %u+%u",
          image.first_mip, image.mip_count);

    const g::ImageWords garbage = tsharp(g::ImageType::image_3d, 4, 4, 0, 1, 0x3b800000u, 1);
    CHECK(g::decode(garbage, image) && g::has_hardware_volume_uav_slice_offset(garbage, image),
          "a 3D T# with BASE_ARRAY data and ARRAY_PITCH 1 is a slice-offset T#");
    CHECK(!tr::volume_slices_inside(image, 4), "BASE_ARRAY %u, DEPTH %u is no slice range of a depth-4 volume",
          image.first_layer, image.depth - 1);
    tr::whole_volume(image, 4);
    CHECK(image.first_layer == 0 && image.depth == 4, "whole volume");
    const g::ImageWords sliced = tsharp(g::ImageType::image_3d, 4, 4, 0, 1, (1u << 16) | 2u, 1);
    CHECK(g::decode(sliced, image) && g::has_hardware_volume_uav_slice_offset(sliced, image) &&
              tr::volume_slices_inside(image, 4),
          "slices 1-2 of a depth-4 volume are a real slice range (stays refused)");
    image.first_mip = 1;
    CHECK(!tr::volume_slices_inside(image, 4), "slices 1-2 at level 1 of depth 4 (2 slices) are not");

    CHECK(tr::class_on(tr::layers) && tr::class_on(tr::volume) && !tr::class_on(tr::mips) && !tr::class_on(tr::format),
          "switches: LAYERS and VOLUME set, MIPS and FORMAT not");
    CHECK(tr::summary().find("(LAYERS on)") != std::string::npos &&
              tr::summary().find("(MIPS off)") != std::string::npos,
          "summary: %s", tr::summary().c_str());
}

void metal_views(Device& dev, Queue& q) {
    std::string err;
    g::Image image;

    TextureDesc td;
    td.dimension = TextureDimension::tex2d_array;
    td.format = format::r8g8b8a8_unorm;
    td.width = td.height = 8;
    td.depth_or_layers = 1;
    td.mip_levels = 4;
    td.usage = usage::shader_read | usage::copy;
    auto one = dev.create_texture(td);
    td.depth_or_layers = 3;
    auto three = dev.create_texture(td);
    CHECK(one && three, "2D array textures");
    if (!one || !three) return;
    for (std::uint32_t m = 0; m < 4; ++m) {
        CHECK(fill(dev, q, *one, 0, m), "fill one mip %u", m);
        for (std::uint32_t l = 0; l < 3; ++l) CHECK(fill(dev, q, *three, l, m), "fill three %u %u", l, m);
    }
    g::decode(tsharp(g::ImageType::image_2d_array, 8, 8, 0, 4, (0x1f7fu << 16) | 0x1f91u), image);
    tr::clamp_layers(image, 1);
    auto v = dev.create_texture_view(one.get(), view_of(image), &err);
    CHECK(v && v->desc().depth_or_layers == 1 && v->desc().mip_levels == 4, "clamped layer view: %s", err.c_str());
    if (v) CHECK(wrong_texels(dev, q, *v, 0, 0) == 0, "clamped layer view reads layer 0");

    g::decode(tsharp(g::ImageType::image_2d_array, 8, 8, 0, 4, (1u << 16) | 5u), image);
    tr::clamp_layers(image, 3);
    v = dev.create_texture_view(three.get(), view_of(image), &err);
    CHECK(v && v->desc().depth_or_layers == 2, "layers 1-5 of 3 view: %s", err.c_str());
    if (v) CHECK(wrong_texels(dev, q, *v, 1, 0) == 0, "its first layer is texture layer 1");

    td.dimension = TextureDimension::tex2d;
    td.width = td.height = 16;
    td.depth_or_layers = 1;
    td.mip_levels = 3;
    auto mipped = dev.create_texture(td);
    CHECK(mipped, "2D texture with 3 levels");
    if (mipped) {
        for (std::uint32_t m = 0; m < 3; ++m) CHECK(fill(dev, q, *mipped, 0, m), "fill mip %u", m);
        g::decode(tsharp(g::ImageType::image_2d, 16, 16, 4, 1, 0), image);
        TextureViewDesc raw = view_of(image);
        CHECK(!dev.create_texture_view(mipped.get(), raw, &err), "the unclamped mip-4 view is refused by Metal's guard");
        tr::clamp_mips(image, 3);
        v = dev.create_texture_view(mipped.get(), view_of(image), &err);
        CHECK(v && v->desc().width == 4 && v->desc().mip_levels == 1, "clamped mip view: %s", err.c_str());
        if (v) CHECK(wrong_texels(dev, q, *v, 0, 2) == 0, "clamped mip view reads level 2");
    }

    TextureDesc vol;
    vol.dimension = TextureDimension::tex3d;
    vol.format = format::r8g8b8a8_unorm;
    vol.width = vol.height = vol.depth_or_layers = 4;
    vol.memory = MemoryKind::shared;
    vol.usage = usage::shader_read | usage::unordered_access | usage::copy;
    auto v3 = dev.create_texture(vol);
    CHECK(v3, "3D texture");
    if (v3) {
        std::uint32_t slice[16];
        for (std::uint32_t z = 0; z < 4; ++z) {
            for (std::uint32_t i = 0; i < 16; ++i) slice[i] = texel(z, 0, i % 4, i / 4);
            CHECK(v3->write_region(0, z, 0, 0, 4, 4, slice, 16) == Status::ok, "write slice %u", z);
        }
        g::decode(tsharp(g::ImageType::image_3d, 4, 4, 0, 1, 0x3b800000u, 1), image);
        tr::whole_volume(image, 4);
        v = dev.create_texture_view(v3.get(), view_of(image), &err);
        CHECK(v && v->desc().depth_or_layers == 4, "whole-volume view: %s", err.c_str());
        for (std::uint32_t z = 0; v && z < 4; ++z) CHECK(wrong_texels(dev, q, *v, z, 0, z) == 0, "volume view slice %u", z);
    }

    TextureDesc bc;
    bc.format = format::bc7_unorm;
    bc.width = bc.height = 8;
    bc.usage = usage::shader_read | usage::copy;
    auto bc7 = dev.create_texture(bc);
    bc.format = format::bc5_unorm;
    auto twin = dev.create_texture(bc);
    CHECK(bc7 && twin, "BC7 texture and its BC5 twin");
    if (bc7 && twin) {
        TextureViewDesc as_bc5;
        as_bc5.format = format::bc5_unorm;
        CHECK(!dev.create_texture_view(bc7.get(), as_bc5, &err), "Metal's guard refuses a BC5 view of BC7 (%s)",
              err.c_str());
        auto up = dev.create_buffer({64, MemoryKind::upload, usage::copy, "blocks"});
        auto rb = dev.create_buffer({64, MemoryKind::readback, usage::copy, "blocks back"});
        auto list = dev.create_command_list(QueueType::direct);
        if (up && rb && list) {
            auto* p = static_cast<std::uint8_t*>(up->cpu_pointer());
            for (int i = 0; i < 64; ++i) p[i] = std::uint8_t(i * 7 + 3);
            for (Texture* t : {bc7.get(), twin.get()}) {
                BufferTextureCopy c;
                c.buffer = up.get();
                c.row_pitch = 32;
                c.texture = t;
                list->copy_buffer_to_texture(c);
            }
            BufferTextureCopy c;
            c.buffer = rb.get();
            c.row_pitch = 32;
            c.texture = twin.get();
            list->copy_texture_to_buffer(c);
            CHECK(submit(q, *list), "BC copies");
            CHECK(std::memcmp(rb->cpu_pointer(), p, 64) == 0, "the twin holds the title's blocks unchanged");
        }
    }
}

}  // namespace

int main() {
    unsetenv("GTA6RT_METAL_TSHARP_ALL");
    unsetenv("GTA6RT_METAL_TSHARP_MIPS");
    unsetenv("GTA6RT_METAL_TSHARP_FORMAT");
    setenv("GTA6RT_METAL_TSHARP_LAYERS", "1", 1);
    setenv("GTA6RT_METAL_TSHARP_VOLUME", "1", 1);
    pure_rules();
    auto dev = gta6rt::metal::create_device();
    CHECK(dev, "Metal device");
    if (dev) {
        auto q = dev->create_queue(QueueType::direct, "tsharp rules");
        CHECK(q, "queue");
        if (q) metal_views(*dev, *q);
    }
    return test::finish("tsharp_rules");
}
