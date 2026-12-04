// The rewritten lookup functions run on the GPU: desc_slots.py gputest writes SRC (every distinct rewritten lookup
// function + one kernel per function calling it for key i); this runs each kernel over DUMP (desc_slots_gen output:
// key count, word count, records of key[8] + expected index, the table words) and counts answers that differ.
//   desc_slots_gputest SRC.metal DUMP KERNEL...
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <vector>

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
        if (d.length < 8 + std::size_t(nk) * 36 + std::size_t(nw) * 4) return 2;
        id<MTLBuffer> keys = [dev newBufferWithBytes:w + 2 length:std::size_t(nk) * 36 options:MTLResourceStorageModeShared];
        id<MTLBuffer> table = [dev newBufferWithBytes:w + 2 + std::size_t(nk) * 9 length:std::max<std::size_t>(nw * 4, 64)
                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> out = [dev newBufferWithLength:std::size_t(nk) * 4 options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> q = [dev newCommandQueue];
        int bad_all = 0;
        for (int a = 3; a < argc; ++a) {
            id<MTLFunction> fn = [lib newFunctionWithName:@(argv[a])];
            id<MTLComputePipelineState> ps = fn ? [dev newComputePipelineStateWithFunction:fn error:&e] : nil;
            if (!ps) { std::printf("FAIL pipeline %s\n", argv[a]); return 2; }
            std::memset(out.contents, 0xff, out.length);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
            [ce setComputePipelineState:ps];
            [ce setBuffer:keys offset:0 atIndex:0];
            [ce setBuffer:table offset:0 atIndex:1];
            [ce setBuffer:out offset:0 atIndex:2];
            [ce setBytes:&nk length:4 atIndex:3];
            [ce dispatchThreads:MTLSizeMake(nk, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [ce endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                std::printf("FAIL gpu %s\n", cb.error.localizedDescription.UTF8String);
                return 3;
            }
            const uint32_t* got = (const uint32_t*)out.contents;
            unsigned long bad = 0, present = 0;
            for (uint32_t i = 0; i < nk; ++i) {
                const uint32_t want = w[2 + std::size_t(i) * 9 + 8];
                present += want != 0;
                if (got[i] != want && ++bad <= 3) std::printf("DIFF %s key %u want %u got %u\n", argv[a], i, want, got[i]);
            }
            std::printf("RESULT %s %u lookups, %lu present, %lu differ\n", argv[a], nk, present, bad);
            bad_all += bad != 0;
        }
        return bad_all ? 1 : 0;
    }
}
