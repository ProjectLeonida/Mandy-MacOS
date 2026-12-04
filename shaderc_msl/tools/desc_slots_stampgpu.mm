// desc_slots_stamptest.py gpu: each stamped lookup kernel of SRC runs over DUMP (desc_slots_gen output) for every third
// key on a fresh copy of the table, placed in a shared untracked placement heap as MetalBindless places a stamped
// generation. Counts answers that differ, stamp words (word 10 of a slot) that are not set exactly for the present keys
// looked up, and other table words that changed.
//   desc_slots_stampgpu SRC.metal DUMP KERNEL...
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <vector>

static const uint32_t kMul[8] = {0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du, 0x27D4EB2Fu,
                                 0x165667B1u, 0xD3A2646Du, 0xFD7046C5u, 0xB55A4F09u};

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 4) return 2;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError* e = nil;
        NSString* src = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&e];
        MTLCompileOptions* co = [MTLCompileOptions new];
        co.languageVersion = MTLLanguageVersion3_1;
        id<MTLLibrary> lib = src ? [dev newLibraryWithSource:src options:co error:&e] : nil;
        if (!lib) { std::printf("FAIL compile %s\n", e.localizedDescription.UTF8String); return 2; }
        NSData* d = [NSData dataWithContentsOfFile:@(argv[2])];
        if (!d || d.length < 8) return 2;
        const uint32_t* w = (const uint32_t*)d.bytes;
        const uint32_t nk = w[0], nw = w[1];
        if (d.length < 8 + std::size_t(nk) * 36 + std::size_t(nw) * 4 || nw < 16) return 2;
        const uint32_t* table0 = w + 2 + std::size_t(nk) * 9;
        const std::size_t slots = (nw - 16) / 12;
        std::vector<char> want_stamp(slots, 0);
        for (uint32_t j = 0; j < nk; j += 3) {
            const uint32_t* k = w + 2 + std::size_t(j) * 9;
            if (!k[8]) continue;
            uint32_t h = 0;
            for (int q = 0; q < 8; ++q) h += k[q] * kMul[q];
            const uint32_t home = (h >> table0[1]) & table0[0];
            for (uint32_t dd = 0; dd < 8; ++dd) {
                const std::size_t s = (home + dd) & table0[0];
                if (std::memcmp(&table0[16 + 12 * s], k, 32) == 0 && table0[16 + 12 * s + 8]) { want_stamp[s] = 1; break; }
            }
        }
        const std::size_t tbytes = std::max<std::size_t>(std::size_t(nw) * 4, 64);
        MTLHeapDescriptor* hd = [MTLHeapDescriptor new];
        hd.type = MTLHeapTypePlacement;
        hd.storageMode = MTLStorageModeShared;
        hd.hazardTrackingMode = MTLHazardTrackingModeUntracked;
        hd.size = (tbytes + 0xffff) & ~std::size_t(0xffff);
        id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
        id<MTLBuffer> table = [heap newBufferWithLength:tbytes
                                                options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked
                                                 offset:0];
        if (!table) { std::printf("FAIL no untracked shared placement buffer\n"); return 2; }
        id<MTLBuffer> keys = [dev newBufferWithBytes:w + 2 length:std::size_t(nk) * 36 options:MTLResourceStorageModeShared];
        const uint32_t nl = (nk + 2) / 3;
        id<MTLBuffer> out = [dev newBufferWithLength:std::size_t(nl) * 4 options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> q = [dev newCommandQueue];
        int bad_all = 0;
        for (int a = 3; a < argc; ++a) {
            id<MTLFunction> fn = [lib newFunctionWithName:@(argv[a])];
            id<MTLComputePipelineState> ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&e] : nil;
            if (!ps) { std::printf("FAIL pipeline %s\n", argv[a]); return 2; }
            std::memcpy(table.contents, table0, std::size_t(nw) * 4);
            std::memset(out.contents, 0xff, out.length);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:ps];
            [ce useHeap:heap];
            [ce setBuffer:keys offset:0 atIndex:0];
            [ce setBuffer:table offset:0 atIndex:1];
            [ce setBuffer:out offset:0 atIndex:2];
            [ce setBytes:&nk length:4 atIndex:3];
            [ce dispatchThreads:MTLSizeMake(nl, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                std::printf("FAIL gpu %s\n", cb.error.localizedDescription.UTF8String);
                return 3;
            }
            const uint32_t* got = (const uint32_t*)out.contents;
            unsigned long bad = 0, present = 0;
            for (uint32_t i = 0; i < nl; ++i) {
                const uint32_t want = w[2 + std::size_t(3 * i) * 9 + 8];
                present += want != 0;
                if (got[i] != want && ++bad <= 3) std::printf("DIFF %s key %u want %u got %u\n", argv[a], 3 * i, want, got[i]);
            }
            const uint32_t* after = (const uint32_t*)table.contents;
            unsigned long stamped = 0, stamp_bad = 0, other_bad = 0;
            for (uint32_t x = 0; x < nw; ++x) {
                const bool sw = x >= 16 && (x - 16) % 12 == 10;
                if (!sw) { other_bad += after[x] != table0[x]; continue; }
                stamped += after[x] != 0;
                stamp_bad += want_stamp[(x - 16) / 12] ? after[x] != 1u : after[x] != table0[x];
            }
            std::printf("RESULT %s %u lookups (%lu present), %lu differ; %lu slots stamped, %lu stamp words wrong, %lu "
                        "other words changed\n", argv[a], nl, present, bad, stamped, stamp_bad, other_bad);
            bad_all += bad || stamp_bad || other_bad;
        }
        return bad_all ? 1 : 0;
    }
}
