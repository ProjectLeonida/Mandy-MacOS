// What the XboxBvhBuilder shim needs from the D3D12 layer (S1.6), which owns the proxies in front of the title's device
// and command lists and the lifetime of a list's resources. d3d12_vulkan registers these once; null hooks mean the
// pointers the title passes are already the layer's own objects and nothing holds scratch for a list.
#pragma once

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
inline constexpr std::uint64_t kUnknownCapacity = 1;
inline std::uint64_t& rehydrate_capacity() {
    thread_local std::uint64_t capacity = 0;
    return capacity;
}

}  // namespace rt::xbox_bvh
