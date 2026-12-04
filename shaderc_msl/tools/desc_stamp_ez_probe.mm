// Does a device-memory store in a fragment function cost Apple GPUs their early depth test / hidden-surface removal?
// N full-screen opaque quads, each a heavy fragment loop (bounded), depth test less + write, drawn back-to-front
// (only HSR or a late shade order saves work) and front-to-back (early-Z alone saves it). Fragment variants:
//   plain     no store
//   stamp     a conditional uint store into an untracked buffer, as the slot stamp does (if (word == 0) word = 1)
//   stamp_eft the same with [[early_fragment_tests]]
// Prints GPU ms per command buffer (best of R) and the store count seen.
//   desc_stamp_ez_probe [N=32] [R=7] [ITER=256]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static const char* kSrc = R"(
#include <metal_stdlib>
using namespace metal;
struct VOut { float4 pos [[position]]; };
vertex VOut vmain(uint vid [[vertex_id]], constant float& z [[buffer(0)]]) {
    float2 p = float2((vid << 1) & 2, vid & 2);
    VOut o; o.pos = float4(p * 2.0 - 1.0, z, 1.0); return o;
}
static float4 heavy(float4 pos, constant uint& iters) {
    float a = pos.x * 0.001, b = pos.y * 0.001;
    for (uint i = 0; i < min(iters, 4096u); ++i) { a = fract(sin(a * 12.9898 + b) * 43758.5453); b = fract(a + b * 1.618); }
    return float4(a, b, 0.5, 1.0);
}
fragment float4 f_plain(VOut in [[stage_in]], constant uint& iters [[buffer(0)]]) { return heavy(in.pos, iters); }
fragment float4 f_stamp(VOut in [[stage_in]], constant uint& iters [[buffer(0)]], device uint* st [[buffer(1)]]) {
    uint s = (uint(in.pos.x) & 63u);
    if (st[s] == 0u) st[s] = 1u;
    return heavy(in.pos, iters);
}
[[early_fragment_tests]]
fragment float4 f_stamp_eft(VOut in [[stage_in]], constant uint& iters [[buffer(0)]], device uint* st [[buffer(1)]]) {
    uint s = (uint(in.pos.x) & 63u);
    if (st[s] == 0u) st[s] = 1u;
    return heavy(in.pos, iters);
}
)";

int main(int argc, char** argv) {
    @autoreleasepool {
        const int N = argc > 1 ? std::atoi(argv[1]) : 32, R = argc > 2 ? std::atoi(argv[2]) : 7;
        const uint32_t iters = argc > 3 ? uint32_t(std::atoi(argv[3])) : 256;
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        NSError* e = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(kSrc) options:[MTLCompileOptions new] error:&e];
        if (!lib) { std::printf("FAIL compile %s\n", e.localizedDescription.UTF8String); return 2; }
        const MTLPixelFormat cf = MTLPixelFormatRGBA8Unorm, df = MTLPixelFormatDepth32Float;
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:cf width:512 height:512 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget; td.storageMode = MTLStorageModePrivate;
        id<MTLTexture> color = [dev newTextureWithDescriptor:td];
        td.pixelFormat = df;
        id<MTLTexture> depth = [dev newTextureWithDescriptor:td];
        id<MTLBuffer> st = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        MTLDepthStencilDescriptor* dd = [MTLDepthStencilDescriptor new];
        dd.depthCompareFunction = MTLCompareFunctionLess; dd.depthWriteEnabled = YES;
        id<MTLDepthStencilState> ds = [dev newDepthStencilStateWithDescriptor:dd];
        id<MTLCommandQueue> q = [dev newCommandQueue];
        for (NSString* fname in @[ @"f_plain", @"f_stamp", @"f_stamp_eft" ]) {
            MTLRenderPipelineDescriptor* pd = [MTLRenderPipelineDescriptor new];
            pd.vertexFunction = [lib newFunctionWithName:@"vmain"];
            pd.fragmentFunction = [lib newFunctionWithName:fname];
            pd.colorAttachments[0].pixelFormat = cf;
            pd.depthAttachmentPixelFormat = df;
            id<MTLRenderPipelineState> ps = [dev newRenderPipelineStateWithDescriptor:pd error:&e];
            if (!ps) { std::printf("FAIL pipeline %s\n", fname.UTF8String); return 2; }
            for (int order = 0; order < 2; ++order) {
                double best = 1e9;
                for (int r = 0; r < R; ++r) {
                    std::memset(st.contents, 0, 4096);
                    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    rp.colorAttachments[0].texture = color;
                    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                    rp.depthAttachment.texture = depth;
                    rp.depthAttachment.loadAction = MTLLoadActionClear;
                    rp.depthAttachment.clearDepth = 1.0;
                    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                    [re setRenderPipelineState:ps];
                    [re setDepthStencilState:ds];
                    [re setFragmentBytes:&iters length:4 atIndex:0];
                    [re setFragmentBuffer:st offset:0 atIndex:1];
                    for (int i = 0; i < N; ++i) {
                        const float z = order == 0 ? 0.9f - 0.8f * float(i) / float(N) : 0.1f + 0.8f * float(i) / float(N);
                        [re setVertexBytes:&z length:4 atIndex:0];
                        [re drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                    }
                    [re endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        std::printf("FAIL gpu %s\n", cb.error.localizedDescription.UTF8String);
                        return 3;
                    }
                    best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) * 1e3);
                }
                unsigned stamped = 0;
                for (int i = 0; i < 64; ++i) stamped += ((uint32_t*)st.contents)[i] != 0;
                std::printf("RESULT %-12s %-13s N=%d iters=%u best %.3f ms (stamp words set %u)\n", fname.UTF8String,
                            order == 0 ? "back-to-front" : "front-to-back", N, iters, best, stamped);
            }
        }
    }
    return 0;
}
