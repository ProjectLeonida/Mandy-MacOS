// Pipeline-creation probe (round 21, threadgroup memory): makes pipelines the way the layer makes them and prints what
// Metal says; nothing is drawn or dispatched.
//   tgm_pso_probe JOB.json
// JOB: {"pipelines": [
//   {"label": L, "kind": "mesh", "object": metallib, "mesh": metallib, "fragment": metallib | "",
//    "fragment_src": MSL (used when "fragment" is empty; entry "tgm_f"), "colors": [MTLPixelFormat...],
//    "depth": MTLPixelFormat, "payload": 24, "mesh_threads": 128},
//   {"label": L, "kind": "compute", "lib": metallib}]}
// Lines: DEVICE, then per pipeline PSO <label> ok ... | FAIL <label> <Metal's error>.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>

static id<MTLFunction> load(id<MTLDevice> dev, NSString* path, NSString* src, NSString* entry, NSString** why) {
    NSError* e = nil;
    id<MTLLibrary> lib = path.length ? [dev newLibraryWithURL:[NSURL fileURLWithPath:path] error:&e]
                                     : [dev newLibraryWithSource:src options:nil error:&e];
    if (!lib) {
        *why = e ? e.localizedDescription : @"no library";
        return nil;
    }
    id<MTLFunction> f = [lib newFunctionWithName:entry];
    if (!f) *why = [NSString stringWithFormat:@"no function %@", entry];
    return f;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc != 2) {
            std::fprintf(stderr, "usage: tgm_pso_probe JOB.json\n");
            return 2;
        }
        NSError* e = nil;
        NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:argv[1]]];
        NSDictionary* job = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:&e] : nil;
        if (![job isKindOfClass:[NSDictionary class]]) {
            std::fprintf(stderr, "job: %s\n", e ? e.localizedDescription.UTF8String : "unreadable");
            return 2;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        std::printf("DEVICE\t%s\tmax threadgroup memory %lu\n", dev.name.UTF8String,
                    (unsigned long)dev.maxThreadgroupMemoryLength);
        int failed = 0;
        for (NSDictionary* p in job[@"pipelines"]) {
            @autoreleasepool {
                NSString* label = p[@"label"] ?: @"?";
                NSString* why = nil;
                const uint64_t mem0 = dev.currentAllocatedSize;
                const double c0 = [NSDate timeIntervalSinceReferenceDate];
                if ([p[@"kind"] isEqualToString:@"compute"]) {
                    id<MTLFunction> f = load(dev, p[@"lib"], nil, @"main0", &why);
                    id<MTLComputePipelineState> ps = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
                    if (!ps) {
                        std::printf("FAIL\t%s\t%s\n", label.UTF8String, (f ? e.localizedDescription : why).UTF8String);
                        ++failed;
                        continue;
                    }
                    std::printf("PSO\t%s\tok %.2f s\tstatic threadgroup memory %lu\tmax threads %lu\texecution width %lu\t"
                                "+%.2f MiB\n", label.UTF8String, [NSDate timeIntervalSinceReferenceDate] - c0,
                                (unsigned long)ps.staticThreadgroupMemoryLength, (unsigned long)ps.maxTotalThreadsPerThreadgroup,
                                (unsigned long)ps.threadExecutionWidth, double(dev.currentAllocatedSize - mem0) / 1048576.0);
                    std::fflush(stdout);
                    continue;
                }
                id<MTLFunction> of = load(dev, p[@"object"], nil, @"main0", &why);
                id<MTLFunction> mf = of ? load(dev, p[@"mesh"], nil, @"main0", &why) : nil;
                NSString* fp = p[@"fragment"] ?: @"";
                id<MTLFunction> ff = mf ? load(dev, fp, p[@"fragment_src"], fp.length ? @"main0" : @"tgm_f", &why) : nil;
                if (!ff) {
                    std::printf("FAIL\t%s\t%s\n", label.UTF8String, why.UTF8String);
                    ++failed;
                    continue;
                }
                MTLMeshRenderPipelineDescriptor* pd = [MTLMeshRenderPipelineDescriptor new];
                pd.objectFunction = of;
                pd.meshFunction = mf;
                pd.fragmentFunction = ff;
                pd.maxTotalThreadsPerObjectThreadgroup = 1;
                pd.payloadMemoryLength = [p[@"payload"] unsignedIntegerValue];
                pd.maxTotalThreadsPerMeshThreadgroup = p[@"mesh_threads"] ? [p[@"mesh_threads"] unsignedIntegerValue] : 128;
                NSArray* colors = p[@"colors"] ?: @[];
                for (NSUInteger i = 0; i < colors.count; ++i)
                    pd.colorAttachments[i].pixelFormat = (MTLPixelFormat)[colors[i] unsignedIntegerValue];
                const MTLPixelFormat depth = (MTLPixelFormat)[p[@"depth"] unsignedIntegerValue];
                pd.depthAttachmentPixelFormat = depth;
                if (depth == MTLPixelFormatDepth32Float_Stencil8)
                    pd.stencilAttachmentPixelFormat = depth;
                id<MTLRenderPipelineState> ps = [dev newRenderPipelineStateWithMeshDescriptor:pd options:MTLPipelineOptionNone
                                                                                   reflection:nil error:&e];
                if (!ps) {
                    std::printf("FAIL\t%s\t%s\n", label.UTF8String, e.localizedDescription.UTF8String);
                    ++failed;
                    continue;
                }
                std::printf("PSO\t%s\tok %.2f s\tmesh threads %lu\tobject threads %lu\t+%.2f MiB\n", label.UTF8String,
                            [NSDate timeIntervalSinceReferenceDate] - c0, (unsigned long)ps.maxTotalThreadsPerMeshThreadgroup,
                            (unsigned long)ps.maxTotalThreadsPerObjectThreadgroup,
                            double(dev.currentAllocatedSize - mem0) / 1048576.0);
                std::fflush(stdout);
            }
        }
        return failed ? 1 : 0;
    }
}
