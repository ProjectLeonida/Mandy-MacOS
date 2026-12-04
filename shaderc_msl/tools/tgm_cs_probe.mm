// Compute self-check probe (round 21, threadgroup memory): every library of the job runs one dispatch on its own copy
// of the same synthetic heap; the heap after the run is compared word for word with the first library's first run.
// Libraries are built by tgm_cs.py selfcheck: loop cap compiled in, every raw memory access guarded by buffer 29
// (words 0-1 heap start, 2-3 heap end, 4-5 sink, 6 accesses sent to the sink), the x_buf_push contract in user-data
// dwords 28-31 when "words" > 0.
//   tgm_cs_probe JOB.json
// JOB: {"libs": [metallib...], "words": [scratch words a group for each lib], "heap": file, "va0": N,
//       "user": [32 words], "push_index": 0, "groups": [x, y, z], "threads": [x, y, z], "runs": R, "max_ms": MS}
// Lines: RUN <lib> <run> ms, changed words (against the input heap), words differing from the first run, sink hits;
// FAIL on a command-buffer error (the job stops there).
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc != 2) {
            std::fprintf(stderr, "usage: tgm_cs_probe JOB.json\n");
            return 2;
        }
        NSError* e = nil;
        NSData* jd = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:argv[1]]];
        NSDictionary* job = jd ? [NSJSONSerialization JSONObjectWithData:jd options:0 error:&e] : nil;
        NSData* heap0 = job ? [NSData dataWithContentsOfFile:job[@"heap"]] : nil;
        if (!heap0 || heap0.length < 4096 || (heap0.length & 4095)) {
            std::fprintf(stderr, "job or heap unreadable\n");
            return 2;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        const uint64_t va0 = [job[@"va0"] unsignedLongLongValue];
        NSArray* user = job[@"user"];
        NSArray* g = job[@"groups"];
        NSArray* t = job[@"threads"];
        const MTLSize grid = MTLSizeMake([g[0] unsignedIntegerValue], [g[1] unsignedIntegerValue], [g[2] unsignedIntegerValue]);
        const MTLSize tg = MTLSizeMake([t[0] unsignedIntegerValue], [t[1] unsignedIntegerValue], [t[2] unsignedIntegerValue]);
        const uint64_t groups = grid.width * grid.height * grid.depth;
        const int runs = job[@"runs"] ? [job[@"runs"] intValue] : 2;
        const double max_ms = job[@"max_ms"] ? [job[@"max_ms"] doubleValue] : 2000.0;
        const NSUInteger pad = 4096;
        std::vector<uint32_t> first;
        NSArray* libs = job[@"libs"];
        for (NSUInteger li = 0; li < libs.count; ++li) {
            @autoreleasepool {
                id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:libs[li]] error:&e];
                id<MTLFunction> f = lib ? [lib newFunctionWithName:@"main0"] : nil;
                id<MTLComputePipelineState> ps = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
                if (!ps) {
                    std::printf("FAIL\t%s\tpipeline %s\n", [libs[li] lastPathComponent].UTF8String,
                                e ? e.localizedDescription.UTF8String : "");
                    return 3;
                }
                const uint64_t words = [job[@"words"][li] unsignedLongLongValue];
                for (int r = 0; r < runs; ++r) {
                    id<MTLBuffer> heap = [dev newBufferWithLength:heap0.length + pad options:MTLResourceStorageModeShared];
                    std::memcpy(heap.contents, heap0.bytes, heap0.length);
                    std::memset((uint8_t*)heap.contents + heap0.length, 0, pad);
                    id<MTLBuffer> sink = [dev newBufferWithLength:pad options:MTLResourceStorageModeShared];
                    std::memset(sink.contents, 0, pad);
                    id<MTLBuffer> guard = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
                    auto* gw = (uint32_t*)guard.contents;
                    std::memset(gw, 0, 256);
                    const uint64_t lo = heap.gpuAddress, hi = heap.gpuAddress + heap0.length, sk = sink.gpuAddress;
                    gw[0] = uint32_t(lo), gw[1] = uint32_t(lo >> 32), gw[2] = uint32_t(hi), gw[3] = uint32_t(hi >> 32);
                    gw[4] = uint32_t(sk), gw[5] = uint32_t(sk >> 32);
                    uint32_t push[36] = {};
                    for (NSUInteger i = 0; i < 32 && i < user.count; ++i) push[i] = uint32_t([user[i] unsignedLongLongValue]);
                    const uint64_t hb = heap.gpuAddress - va0;
                    push[32] = uint32_t(hb), push[33] = uint32_t(hb >> 32);
                    id<MTLBuffer> scratch = nil;
                    if (words) {
                        scratch = [dev newBufferWithLength:words * 4 * groups options:MTLResourceStorageModePrivate];
                        const uint64_t a = scratch.gpuAddress;
                        push[28] = uint32_t(groups);
                        push[30] = uint32_t(a), push[31] = uint32_t(a >> 32);
                        push[29] = 0x7467A11Fu ^ push[30] ^ push[31] ^ uint32_t(words);
                    }
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                    [ce setComputePipelineState:ps];
                    [ce setBytes:push length:sizeof(push) atIndex:[job[@"push_index"] unsignedIntegerValue]];
                    [ce setBuffer:guard offset:0 atIndex:29];
                    [ce useResource:heap usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                    [ce useResource:sink usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                    if (scratch) [ce useResource:scratch usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                    [ce dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                    [ce endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    const double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                    if (cb.status != MTLCommandBufferStatusCompleted || cb.error) {
                        std::printf("FAIL\t%s\trun %d\tcommand buffer status %d %s\n", [libs[li] lastPathComponent].UTF8String,
                                    r, int(cb.status), cb.error ? cb.error.localizedDescription.UTF8String : "");
                        return 4;
                    }
                    const uint32_t* hw = (const uint32_t*)heap.contents;
                    const uint32_t* iw = (const uint32_t*)heap0.bytes;
                    const size_t n = heap0.length / 4;
                    size_t changed = 0, differ = 0;
                    for (size_t i = 0; i < n; ++i) changed += hw[i] != iw[i];
                    if (first.empty()) first.assign(hw, hw + n);
                    for (size_t i = 0; i < n; ++i) differ += hw[i] != first[i];
                    std::printf("RUN\t%s\t%d\t%.3f ms\tchanged %zu\tdiffer %zu\tsink %u\n", [libs[li] lastPathComponent].UTF8String,
                                r, ms, changed, differ, gw[6]);
                    if (gw[6] && r == 0) {
                        std::printf("SINK\t%s", [libs[li] lastPathComponent].UTF8String);
                        for (uint32_t k = 0; k < 8 && k < gw[6]; ++k)
                            std::printf("\t%+lld", (long long)((uint64_t(gw[9 + 2 * k]) << 32) | gw[8 + 2 * k]));
                        std::printf("\n");
                    }
                    std::fflush(stdout);
                    if (ms > max_ms) {
                        std::printf("SLOW\t%s\t%.1f ms\n", [libs[li] lastPathComponent].UTF8String, ms);
                        return 5;
                    }
                }
            }
        }
        return 0;
    }
}
