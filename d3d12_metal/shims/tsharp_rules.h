#pragma once

// Rules that bind classes of title-written T#s the layer used to refuse (bind_title_image). Each class has its own
// switch, OFF by default: GTA6RT_METAL_TSHARP_LAYERS, _MIPS, _VOLUME, _FORMAT, or GTA6RT_METAL_TSHARP_ALL=1 for all.
//   layers: a layer range past the texture's layers is clamped to the layers it has (first layer 0 when the T#'s
//           first layer is past them). The console reads the slices the T# names, so past the texture it reads
//           whatever memory follows it.
//   mips:   a level range past the texture's levels is clamped to its last level (the console reads where those
//           levels would lie in the T#'s layout: other memory).
//   volume: a 3D T# with ARRAY_PITCH 1 and a BASE_ARRAY..DEPTH slice range that is not inside the volume is not a
//           slice range: the whole volume is bound for sampling only, writes keep reading the fallback. A range inside
//           the volume stays refused (only the translator could offset W).
//   format: another BC format of the texture's block size gets a format twin (GTA6RT_METAL_TSHARP_TWINS). A T# whose
//           FORMAT is 0 (invalid) reads zero on the console and stays unbound under every switch.

#include "../../d3d12_vulkan/src/gfx10_descriptors.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace rt::d3d12::tsharp_rules {

enum Class : unsigned { layers, mips, volume, format, class_count };

inline constexpr const char* kSwitch[class_count] = {"GTA6RT_METAL_TSHARP_LAYERS", "GTA6RT_METAL_TSHARP_MIPS",
                                                     "GTA6RT_METAL_TSHARP_VOLUME", "GTA6RT_METAL_TSHARP_FORMAT"};
inline constexpr const char* kName[class_count] = {"layers past the texture", "mips past the texture",
                                                   "3D slice offset", "another BC format"};
// Distinct T#s a rule may bind (each takes a bindless index): the title keeps data in words 4-7, so one texture can
// come with thousands of keys, and a full index array would leave real T#s of that dimension on the fallback.
inline constexpr std::uint64_t kBindCap[class_count] = {4096, 1024, 512, ~std::uint64_t(0)};

inline bool switch_set(const char* name) {
    const char* v = std::getenv(name);
    return v && *v && std::strcmp(v, "0") != 0;
}

inline bool class_on(Class c) {
    static const std::array<bool, class_count> on = [] {
        const bool all = switch_set("GTA6RT_METAL_TSHARP_ALL");
        std::array<bool, class_count> a{};
        for (unsigned i = 0; i < class_count; ++i) a[i] = all || switch_set(kSwitch[i]);
        return a;
    }();
    return on[c];
}

struct Counters {
    std::atomic<std::uint64_t> bound[class_count]{}, refused[class_count]{}, capped[class_count]{};
    std::atomic<std::uint64_t> volume_inside{0}, null_format{0}, other_view{0};
};

inline Counters& counters() {
    static Counters c;
    return c;
}

inline void note(Class c, bool bound) {
    (bound ? counters().bound[c] : counters().refused[c]).fetch_add(1, std::memory_order_relaxed);
}

inline bool under_cap(Class c) {
    if (counters().bound[c].load(std::memory_order_relaxed) < kBindCap[c]) return true;
    counters().capped[c].fetch_add(1, std::memory_order_relaxed);
    return false;
}

inline bool clamp_layers(leonida::gfx10::Image& image, std::uint32_t layers) {
    namespace g = leonida::gfx10;
    if (!layers || !image.layer_count) return false;
    if (image.type == g::ImageType::cube) {
        if (layers < 6) return false;
        const std::uint32_t first = image.first_layer + 6 <= layers ? image.first_layer : 0;
        image.first_layer = first;
        image.layer_count = std::max(6u, std::min(image.layer_count, layers - first) / 6 * 6);
        return true;
    }
    const std::uint32_t first = image.first_layer < layers ? image.first_layer : 0;
    image.first_layer = first;
    image.layer_count = std::min(image.layer_count, layers - first);
    return true;
}

inline bool clamp_mips(leonida::gfx10::Image& image, std::uint32_t mips) {
    if (!mips || !image.mip_count) return false;
    const std::uint32_t first = std::min(image.first_mip, mips - 1);
    image.first_mip = first;
    image.mip_count = std::min(image.mip_count, mips - first);
    return true;
}

// decode() keeps a 3D T#'s DEPTH field + 1 in depth and BASE_ARRAY in first_layer; with ARRAY_PITCH 1 they are the
// first and last W slice of the view's first level.
inline bool volume_slices_inside(const leonida::gfx10::Image& image, std::uint32_t texture_depth) {
    const std::uint32_t level_depth = std::max(1u, texture_depth >> image.first_mip);
    const std::uint32_t last = image.depth - 1;
    return image.first_layer <= last && last < level_depth;
}

inline void whole_volume(leonida::gfx10::Image& image, std::uint32_t texture_depth) {
    image.first_layer = 0;
    image.layer_count = 1;
    image.depth = texture_depth;
}

inline std::string summary() {
    const Counters& c = counters();
    std::string s;
    for (unsigned i = 0; i < class_count; ++i) {
        char part[200];
        std::snprintf(part, sizeof part, "%s%s (%s %s) %llu/%llu", i ? "; " : "", kName[i], kSwitch[i] + 20,
                      class_on(Class(i)) ? "on" : "off",
                      static_cast<unsigned long long>(c.bound[i].load(std::memory_order_relaxed)),
                      static_cast<unsigned long long>(c.refused[i].load(std::memory_order_relaxed)));
        s += part;
        if (const auto n = c.capped[i].load(std::memory_order_relaxed))
            s += ", " + std::to_string(n) + " past the cap of " + std::to_string(kBindCap[i]);
        if (i == volume) s += ", inside the volume " + std::to_string(c.volume_inside.load(std::memory_order_relaxed));
    }
    s += "; FORMAT 0 (the console reads zero, never bound) " +
         std::to_string(c.null_format.load(std::memory_order_relaxed)) + "; no view for another reason " +
         std::to_string(c.other_view.load(std::memory_order_relaxed));
    return s;
}

inline bool any_counted() {
    const Counters& c = counters();
    for (unsigned i = 0; i < class_count; ++i)
        if (c.bound[i].load(std::memory_order_relaxed) || c.refused[i].load(std::memory_order_relaxed)) return true;
    return c.null_format.load(std::memory_order_relaxed) || c.other_view.load(std::memory_order_relaxed);
}

}  // namespace rt::d3d12::tsharp_rules
