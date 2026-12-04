// Captured textures (TXCAP001 / TXCAP002, d3d12_metal/src/metal_capture.h) as Metal textures for the offline probes;
// TXCAP002 subresources may sit in <the file's directory>/blobs (GTA6RT_CAPTURE_BLOBS: another directory). A config
// names them with "cap_textures": {"file": TEX, "slots": {"<argument-buffer slot>": <entry of TEX>, ...}}
// (cspeed_captex.py, mcap_input.py); without that key nothing changes.
//   CapTextures cap; if (!cap_textures_load(dev, cfg, cap)) fail;            textures made once a setup
//   id<MTLTexture> t = cap_texture_or(cap, slot, @"texture2d", fallback);    the captured one when its type fits
// Every texture made is in cap.all (residency: useResource them). Unimplemented cases fail the load loudly.
#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct CapTexEntry {
    std::uint32_t status = 0, pixel_format = 0, texture_type = 0, width = 0, height = 0, depth = 0, mips = 0, slices = 0;
    std::uint32_t samples = 0, block_bytes = 0, block_dim = 1;
    std::uint8_t swizzle[4] = {2, 3, 4, 5};
    bool depth_plane = false;
    struct Sub {
        std::uint32_t mip, slice, width, height, row_pitch, rows;
        std::uint64_t at;
    };
    std::vector<Sub> subs;
    std::uint32_t key[8] = {};
};

struct CapTextures {
    std::vector<id<MTLTexture>> all;
    std::map<NSUInteger, id<MTLTexture>> by_slot;
    std::map<NSUInteger, std::uint32_t> slot_type;
    NSUInteger bound = 0, type_mismatch = 0;
};

// TXCAP002 (`packed` given): every subresource's bytes, from the file or its blob, are appended to `packed` and `at`
// is the offset there; TXCAP001: `at` is the offset in the file.
inline bool cap_tex_parse(NSData* d, std::vector<CapTexEntry>& out, std::string& err, const std::string& blob_dir = "",
                          NSMutableData* packed = nil) {
    const std::uint8_t* b = (const std::uint8_t*)d.bytes;
    const std::uint64_t n = d.length;
    std::uint64_t at = 0;
    auto need = [&](std::uint64_t k) { return at + k <= n; };
    auto u32 = [&]() { std::uint32_t v = 0; if (need(4)) std::memcpy(&v, b + at, 4); at += 4; return v; };
    auto u64 = [&]() { std::uint64_t v = 0; if (need(8)) std::memcpy(&v, b + at, 8); at += 8; return v; };
    const bool v2 = n >= 8 && !std::memcmp(b, "TXCAP002", 8);
    if (n < 28 || (!v2 && std::memcmp(b, "TXCAP001", 8))) return err = "not a TXCAP001/002 file", false;
    if (v2 && !packed) return err = "a TXCAP002 file needs its blob directory", false;
    at = 8;
    u64(), u32(), u32();
    const std::uint32_t count = u32();
    for (std::uint32_t i = 0; i < count; ++i) {
        CapTexEntry e;
        for (auto& k : e.key) k = u32();
        e.status = u32();
        u32(), u32(), u32(), u32();
        u64();
        e.pixel_format = u32(), e.texture_type = u32(), e.width = u32(), e.height = u32(), e.depth = u32();
        e.mips = u32(), e.slices = u32(), e.samples = u32();
        if (need(4)) std::memcpy(e.swizzle, b + at, 4);
        at += 4;
        e.block_bytes = u32(), e.block_dim = u32(), e.depth_plane = u32() != 0;
        const std::uint32_t subs = u32();
        std::uint64_t total = 0;
        std::vector<std::string> blob;
        for (std::uint32_t k = 0; k < subs; ++k) {
            CapTexEntry::Sub s;
            s.mip = u32(), s.slice = u32(), s.width = u32(), s.height = u32(), s.row_pitch = u32(), s.rows = u32();
            const std::uint64_t bytes = u64();
            if (bytes != std::uint64_t(s.row_pitch) * s.rows) return err = "subresource size mismatch", false;
            std::string name;
            if (v2) {
                const std::uint32_t storage = u32();
                if (storage == 1) {
                    if (!need(16)) return err = "truncated", false;
                    static const char* hex = "0123456789abcdef";
                    for (int i = 0; i < 16; ++i) name += hex[b[at + i] >> 4], name += hex[b[at + i] & 15];
                    at += 16;
                } else if (storage != 0) {
                    return err = "unknown subresource storage", false;
                }
            }
            blob.push_back(name);
            s.at = total;
            total += bytes;
            e.subs.push_back(s);
        }
        if (!v2) {
            if (!need(total)) return err = "truncated", false;
            for (auto& s : e.subs) s.at += at;
            at += total;
        } else {
            for (std::size_t k = 0; k < e.subs.size(); ++k) {
                auto& s = e.subs[k];
                const std::uint64_t bytes = std::uint64_t(s.row_pitch) * s.rows;
                s.at = packed.length;
                if (blob[k].empty()) {
                    if (!need(bytes)) return err = "truncated", false;
                    [packed appendBytes:b + at length:bytes];
                    at += bytes;
                } else {
                    const std::string path = blob_dir + "/" + blob[k] + ".blob";
                    NSData* bd = [NSData dataWithContentsOfFile:@(path.c_str())];
                    if (!bd || bd.length != bytes) return err = "blob " + path + " missing or of another size", false;
                    [packed appendData:bd];
                }
            }
        }
        out.push_back(e);
    }
    if (at != n) return err = "trailing bytes or truncated", false;
    return true;
}

inline id<MTLTexture> cap_tex_make(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLBuffer> up, const CapTexEntry& e,
                                   std::string& err) {
    MTLTextureDescriptor* d = [MTLTextureDescriptor new];
    d.textureType = MTLTextureType(e.texture_type);
    d.pixelFormat = e.depth_plane ? MTLPixelFormatDepth32Float : MTLPixelFormat(e.pixel_format);
    d.width = e.width, d.height = e.height;
    d.depth = e.texture_type == MTLTextureType3D ? e.depth : 1;
    d.mipmapLevelCount = e.mips;
    const bool cube = e.texture_type == MTLTextureTypeCube || e.texture_type == MTLTextureTypeCubeArray;
    d.arrayLength = e.texture_type == MTLTextureType3D ? 1 : (cube ? e.slices / 6 : e.slices);
    d.sampleCount = 1;
    d.storageMode = MTLStorageModePrivate;
    const bool identity = e.swizzle[0] == 2 && e.swizzle[1] == 3 && e.swizzle[2] == 4 && e.swizzle[3] == 5;
    d.usage = MTLTextureUsageShaderRead |
              (identity && e.block_dim == 1 && !e.depth_plane ? MTLTextureUsageShaderWrite : 0);
    d.swizzle = MTLTextureSwizzleChannelsMake(MTLTextureSwizzle(e.swizzle[0]), MTLTextureSwizzle(e.swizzle[1]),
                                              MTLTextureSwizzle(e.swizzle[2]), MTLTextureSwizzle(e.swizzle[3]));
    if (!d.arrayLength || (cube && e.slices % 6)) return err = "bad slice count", nil;
    id<MTLTexture> t = [dev newTextureWithDescriptor:d];
    if (!t) return err = "Metal refused the texture (format " + std::to_string(e.pixel_format) + ")", nil;
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    for (const auto& s : e.subs) {
        const bool volume = e.texture_type == MTLTextureType3D;
        [bl copyFromBuffer:up sourceOffset:s.at sourceBytesPerRow:s.row_pitch
            sourceBytesPerImage:std::uint64_t(s.row_pitch) * s.rows sourceSize:MTLSizeMake(s.width, s.height, 1)
                      toTexture:t destinationSlice:volume ? 0 : s.slice destinationLevel:s.mip
              destinationOrigin:MTLOriginMake(0, 0, volume ? s.slice : 0)];
    }
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) return err = "upload failed", nil;
    return t;
}

// All 'captured' entries of `path` as textures, in file order (nil for the others).
inline bool cap_tex_read(id<MTLDevice> dev, const char* path, std::vector<id<MTLTexture>>& out,
                         std::vector<CapTexEntry>& entries, std::string& err) {
    NSData* file = [NSData dataWithContentsOfFile:@(path)];
    if (!file) return err = std::string("cannot read ") + path, false;
    std::string blobs = std::getenv("GTA6RT_CAPTURE_BLOBS") ? std::getenv("GTA6RT_CAPTURE_BLOBS") : "";
    if (blobs.empty()) {
        const std::string p = path;
        const auto slash = p.rfind('/');
        blobs = (slash == std::string::npos ? std::string(".") : p.substr(0, slash)) + "/blobs";
    }
    NSMutableData* packed = file.length >= 8 && !std::memcmp(file.bytes, "TXCAP002", 8) ? [NSMutableData data] : nil;
    if (!cap_tex_parse(file, entries, err, blobs, packed)) return false;
    NSData* src = packed ? packed : file;
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLBuffer> up = [dev newBufferWithBytes:src.bytes length:std::max<NSUInteger>(src.length, 16)
                                       options:MTLResourceStorageModeShared];
    for (const CapTexEntry& e : entries) {
        id<MTLTexture> t = nil;
        if (e.status == 0) {
            t = cap_tex_make(dev, q, up, e, err);
            if (!t) return false;
        }
        out.push_back(t);
    }
    return true;
}

inline bool cap_textures_load(id<MTLDevice> dev, NSDictionary* cfg, CapTextures& cap) {
    NSDictionary* c = cfg[@"cap_textures"];
    if (!c) return true;
    std::vector<id<MTLTexture>> made;
    std::vector<CapTexEntry> entries;
    std::string err;
    if (!cap_tex_read(dev, [c[@"file"] UTF8String], made, entries, err)) {
        std::printf("cap_textures: %s: %s\n", [c[@"file"] UTF8String], err.c_str());
        return false;
    }
    for (id<MTLTexture> t : made)
        if (t) cap.all.push_back(t);
    NSDictionary* slots = c[@"slots"];
    for (NSString* k in slots) {
        const NSUInteger entry = [slots[k] unsignedIntegerValue];
        if (entry >= made.size()) {
            std::printf("cap_textures: slot %s names entry %lu of %zu\n", k.UTF8String, (unsigned long)entry, made.size());
            return false;
        }
        if (!made[entry]) continue;
        cap.by_slot[(NSUInteger)k.integerValue] = made[entry];
        cap.slot_type[(NSUInteger)k.integerValue] = entries[entry].texture_type;
    }
    return true;
}

inline bool cap_type_fits(NSString* type, std::uint32_t t) {
    NSDictionary* probe = @{@"tex1d": @"texture1d", @"tex2d": @"texture2d", @"tex2darr": @"texture2d_array",
                            @"tex3d": @"texture3d", @"texcube": @"texturecube"};
    if (probe[type]) type = probe[type];
    if ([type isEqualToString:@"texture1d"]) return t == MTLTextureType1D;
    if ([type isEqualToString:@"texture1d_array"]) return t == MTLTextureType1DArray;
    if ([type isEqualToString:@"texture2d_array"]) return t == MTLTextureType2DArray;
    if ([type isEqualToString:@"texture3d"]) return t == MTLTextureType3D;
    if ([type isEqualToString:@"texturecube"]) return t == MTLTextureTypeCube;
    if ([type isEqualToString:@"texturecube_array"]) return t == MTLTextureTypeCubeArray;
    if ([type isEqualToString:@"depth2d"]) return t == MTLTextureType2D;
    if ([type isEqualToString:@"depth2d_array"]) return t == MTLTextureType2DArray;
    return t == MTLTextureType2D;
}

// The captured texture at `slot` when the binding's type (an MSL texture type name, or w64p_probe's tex2d, tex3d, ...)
// fits it, else `fallback`.
inline id<MTLTexture> cap_texture_or(CapTextures& cap, NSUInteger slot, NSString* type, id<MTLTexture> fallback) {
    const auto it = cap.by_slot.find(slot);
    if (it == cap.by_slot.end()) return fallback;
    if (!cap_type_fits(type, cap.slot_type[slot])) {
        ++cap.type_mismatch;
        return fallback;
    }
    ++cap.bound;
    return it->second;
}
