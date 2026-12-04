// What the XboxBvhBuilder shim needs from the D3D12 layer (S1.6), which owns the proxies in front of the title's device
// and command lists and the lifetime of a list's resources. d3d12_vulkan registers these once; null hooks mean the
// pointers the title passes are already the layer's own objects and nothing holds scratch for a list.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

struct IUnknown;
struct ID3D12Device;
struct ID3D12GraphicsCommandList;

namespace rt::xbox_bvh {

struct Hooks {
    ID3D12Device* (*device_proxy_real_device)(const void* device);
    IUnknown* (*real_object_behind_proxy)(const void* object);
    // Keep `object` alive until `list` is reset or released; false when the list cannot hold it.
    bool (*hold_until_reset)(ID3D12GraphicsCommandList* list, IUnknown* object);
};

void set_hooks(const Hooks& hooks);

// Builders constructed and not destroyed (tests).
size_t live_count();

// Bytes the title gave the destination of the rehydrate element being built on this thread (its dehydrated
// header's size, the console rehydrates in place); 0 outside a rehydrate, kUnknownCapacity when the header was not
// readable. Set by the shim around the element's BuildRaytracingAccelerationStructure; a layer may bound the build.
// These are defined in xbox_bvh_builder.cpp, not inline here: the D3D12 layer is prelinked with its symbols made
// local, so a header-inline static would be a second copy the shim never writes.
inline constexpr std::uint64_t kUnknownCapacity = 1;
std::uint64_t& rehydrate_capacity();

// The CPU address of that element's dehydrated header (source_data[i]); 0 outside a rehydrate.
std::uint64_t& rehydrate_source();

// Which shim entry issued the BuildRaytracingAccelerationStructure running on this thread (0: the title's own list
// call). Set and counted only under GTA6RT_METAL_RAYTRACING=1.
enum class Origin : std::uint8_t { list = 0, batched = 1, rehydrate = 2 };
Origin& build_origin();
struct Census {
    std::atomic<std::uint64_t> batched_calls{0}, batched_elements{0};
    std::atomic<std::uint64_t> rehydrate_calls{0}, rehydrate_elements{0}, rehydrate_geometry{0};
    std::atomic<std::uint64_t> rehydrate_source_only{0}, rehydrate_in_place{0}, rehydrate_skipped{0};
};
Census& census();

}  // namespace rt::xbox_bvh
