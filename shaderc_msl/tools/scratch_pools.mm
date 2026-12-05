// Driver scratch pools by stage, on synthetic shaders only (no title shader): each step makes one pipeline whose
// threads keep a dynamically indexed private array of the given size, encodes one indirect dispatch / draw whose
// argument buffer holds zero groups or vertices (no thread runs), and prints the graphics-ledger step.
//   scratch_pools STEP...      STEP = cs:KiB[:threads] | vs:KiB | fs:KiB | ms:KiB[:threads] | os:KiB[:threads]
// Steps run in order on one device; a stage whose pool another stage already sized adds nothing.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static double graphics_mib() {
    task_vm_info_data_t v{};
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&v, &n);
    return v.ledger_tag_graphics_footprint / 1048576.0;
}

static std::string body(unsigned words, const char* index) {
    char b[1024];
    std::snprintf(b, sizeof b,
                  "    uint a[%u];\n"
                  "    for (uint i = 0; i < %uu; ++i) a[i] = o[i & 255u] + i;\n"
                  "    uint r = a[(%s) %% %uu];\n",
                  words, words, index, words);
    return b;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [d newCommandQueue];
        id<MTLBuffer> zero = [d newBufferWithLength:1 << 16 options:MTLResourceStorageModeShared];
        std::memset(zero.contents, 0, zero.length);
        id<MTLBuffer> ind = [d newBufferWithLength:64 options:MTLResourceStorageModeShared];
        std::memset(ind.contents, 0, 64);
        MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:16 height:16 mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget;
        td.storageMode = MTLStorageModePrivate;
        id<MTLTexture> rt = [d newTextureWithDescriptor:td];
        { id<MTLCommandBuffer> cb = [q commandBuffer]; [cb commit]; [cb waitUntilCompleted]; }
        double last = graphics_mib();
        std::printf("start graphics %.1f MiB\n", last);
        for (int i = 1; i < argc; ++i) {
            @autoreleasepool {
                char stage[8] = {0};
                unsigned kib = 0, threads = 0;
                std::sscanf(argv[i], "%7[^:]:%u:%u", stage, &kib, &threads);
                const unsigned words = std::max(1u, kib * 256u);
                const std::string s = stage;
                std::string src = "#include <metal_stdlib>\nusing namespace metal;\n"
                                  "struct V { float4 p [[position]]; };\n"
                                  "struct P { uint x; };\n"
                                  "using M = metal::mesh<V, void, 3, 1, metal::topology::triangle>;\n";
                if (s == "cs")
                    src += "kernel void f(device uint* o [[buffer(0)]], uint t [[thread_position_in_grid]]) {\n" +
                           body(words, "o[0] + t") + "    o[t] = r;\n}\n";
                else if (s == "vs")
                    src += "vertex V f(device uint* o [[buffer(0)]], uint t [[vertex_id]]) {\n" + body(words, "o[0] + t") +
                           "    V v; v.p = float4(float(r)); return v;\n}\n"
                           "fragment float4 fz() { return float4(0); }\n";
                else if (s == "fs")
                    src += "vertex V vtx(uint t [[vertex_id]]) { V v; v.p = float4(0, 0, 0, 1); return v; }\n"
                           "fragment float4 f(V in [[stage_in]], device uint* o [[buffer(0)]]) {\n" +
                           body(words, "o[0] + uint(in.p.x)") + "    return float4(float(r));\n}\n";
                else if (s == "ms")
                    src += "[[mesh]] void f(M m, device uint* o [[buffer(0)]], uint t [[thread_index_in_threadgroup]]) {\n" +
                           body(words, "o[0] + t") +
                           "    if (t == 0) m.set_primitive_count(0);\n"
                           "    if (t < 3) { V v; v.p = float4(float(r)); m.set_vertex(t, v); }\n}\n"
                           "fragment float4 fz() { return float4(0); }\n";
                else if (s == "os")
                    src += "[[object]] void f(object_data P& p [[payload]], mesh_grid_properties g, device uint* o [[buffer(0)]],"
                           " uint t [[thread_index_in_threadgroup]]) {\n" +
                           body(words, "o[0] + t") +
                           "    if (t == 0) { p.x = r; g.set_threadgroups_per_grid(uint3(0)); }\n}\n"
                           "[[mesh]] void mz(M m, uint t [[thread_index_in_threadgroup]]) { if (t == 0) m.set_primitive_count(0); }\n"
                           "fragment float4 fz() { return float4(0); }\n";
                else {
                    std::printf("%s: unknown stage\n", argv[i]);
                    continue;
                }
                NSError* e = nil;
                MTLCompileOptions* co = [MTLCompileOptions new];
                id<MTLLibrary> lib = [d newLibraryWithSource:@(src.c_str()) options:co error:&e];
                if (!lib) {
                    std::printf("%s: library: %s\n", argv[i], e.localizedDescription.UTF8String);
                    continue;
                }
                id<MTLCommandBuffer> cb = [q commandBuffer];
                unsigned long maxt = 0;
                if (s == "cs") {
                    MTLComputePipelineDescriptor* pd = [MTLComputePipelineDescriptor new];
                    pd.computeFunction = [lib newFunctionWithName:@"f"];
                    if (threads) pd.maxTotalThreadsPerThreadgroup = threads;
                    id<MTLComputePipelineState> ps = [d newComputePipelineStateWithDescriptor:pd options:0 reflection:nil error:&e];
                    if (!ps) { std::printf("%s: %s\n", argv[i], e.localizedDescription.UTF8String); continue; }
                    maxt = ps.maxTotalThreadsPerThreadgroup;
                    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
                    [ce setComputePipelineState:ps];
                    [ce setBuffer:zero offset:0 atIndex:0];
                    [ce dispatchThreadgroupsWithIndirectBuffer:ind indirectBufferOffset:0
                                         threadsPerThreadgroup:MTLSizeMake(threads ? threads : 64, 1, 1)];
                    [ce endEncoding];
                } else {
                    id<MTLRenderPipelineState> ps = nil;
                    if (s == "vs" || s == "fs") {
                        MTLRenderPipelineDescriptor* pd = [MTLRenderPipelineDescriptor new];
                        if (s == "vs") {
                            pd.vertexFunction = [lib newFunctionWithName:@"f"];
                            pd.fragmentFunction = [lib newFunctionWithName:@"fz"];
                        } else {
                            pd.vertexFunction = [lib newFunctionWithName:@"vtx"];
                            pd.fragmentFunction = [lib newFunctionWithName:@"f"];
                        }
                        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
                        ps = [d newRenderPipelineStateWithDescriptor:pd error:&e];
                    } else {
                        MTLMeshRenderPipelineDescriptor* pd = [MTLMeshRenderPipelineDescriptor new];
                        if (s == "ms") {
                            pd.meshFunction = [lib newFunctionWithName:@"f"];
                            pd.maxTotalThreadsPerMeshThreadgroup = threads ? threads : 64;
                        } else {
                            pd.objectFunction = [lib newFunctionWithName:@"f"];
                            pd.meshFunction = [lib newFunctionWithName:@"mz"];
                            pd.payloadMemoryLength = 16;
                            pd.maxTotalThreadsPerObjectThreadgroup = threads ? threads : 64;
                            pd.maxTotalThreadsPerMeshThreadgroup = 32;
                        }
                        pd.fragmentFunction = [lib newFunctionWithName:@"fz"];
                        pd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
                        ps = [d newRenderPipelineStateWithMeshDescriptor:pd options:0 reflection:nil error:&e];
                    }
                    if (!ps) { std::printf("%s: %s\n", argv[i], e.localizedDescription.UTF8String); continue; }
                    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
                    rp.colorAttachments[0].texture = rt;
                    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                    rp.colorAttachments[0].storeAction = MTLStoreActionDontCare;
                    id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
                    [re setRenderPipelineState:ps];
                    if (s == "vs" || s == "fs") {
                        [re setVertexBuffer:zero offset:0 atIndex:0];
                        [re setFragmentBuffer:zero offset:0 atIndex:0];
                        [re drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:ind indirectBufferOffset:0];
                    } else {
                        [re setMeshBuffer:zero offset:0 atIndex:0];
                        [re setObjectBuffer:zero offset:0 atIndex:0];
                        const NSUInteger tt = threads ? threads : 64;
                        [re drawMeshThreadgroupsWithIndirectBuffer:ind indirectBufferOffset:0
                                       threadsPerObjectThreadgroup:MTLSizeMake(s == "os" ? tt : 1, 1, 1)
                                         threadsPerMeshThreadgroup:MTLSizeMake(s == "ms" ? tt : 32, 1, 1)];
                    }
                    [re endEncoding];
                }
                [cb commit];
                [cb waitUntilCompleted];
                const double g = graphics_mib();
                std::printf("%-10s status %d maxthreads %lu graphics %8.1f step %+8.1f MiB\n", argv[i], int(cb.status), maxt,
                            g, g - last);
                std::fflush(stdout);
                last = g;
            }
        }
    }
    return 0;
}
