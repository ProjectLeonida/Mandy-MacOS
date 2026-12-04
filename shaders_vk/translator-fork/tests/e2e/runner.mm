#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <unistd.h>
#include <vector>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static NSMutableDictionary* pipes;
static NSMutableDictionary* pipe_info;
static NSMutableDictionary* heaps;
static std::atomic<double> deadline{0};

static double now() { return [NSDate timeIntervalSinceReferenceDate]; }

static void emit(NSDictionary* r) {
    NSData* j = [NSJSONSerialization dataWithJSONObject:r options:0 error:nil];
    fwrite(j.bytes, 1, j.length, stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

static void watchdog() {
    for (;;) {
        usleep(50000);
        const double d = deadline.load();
        if (d > 0 && now() > d) {
            printf("{\"result\":\"TIMEOUT\"}\n");
            fflush(stdout);
            _exit(9);
        }
    }
}

static id<MTLComputePipelineState> pipeline(NSString* path, NSArray* th, NSMutableDictionary* r) {
    id<MTLComputePipelineState> ps = pipes[path];
    if (ps) {
        [r addEntriesFromDictionary:pipe_info[path]];
        return ps;
    }
    NSError* e = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:path] error:&e];
    if (!lib) {
        r[@"result"] = @"LIB_FAIL";
        r[@"error"] = e.localizedDescription ?: @"";
        return nil;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:@"main0"];
    if (!fn) {
        r[@"result"] = @"NO_FUNCTION";
        return nil;
    }
    MTLComputePipelineDescriptor* d = [MTLComputePipelineDescriptor new];
    d.computeFunction = fn;
    d.maxTotalThreadsPerThreadgroup = [th[0] intValue] * [th[1] intValue] * [th[2] intValue];
    const double t0 = now();
    ps = [dev newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&e];
    if (!ps) {
        r[@"result"] = @"PSO_FAIL";
        r[@"error"] = e.localizedDescription ?: @"";
        return nil;
    }
    NSDictionary* info = @{@"pso_s": @(now() - t0), @"tg_mem": @(ps.staticThreadgroupMemoryLength),
                           @"width": @(ps.threadExecutionWidth), @"max_threads": @(ps.maxTotalThreadsPerThreadgroup)};
    pipes[path] = ps;
    pipe_info[path] = info;
    [r addEntriesFromDictionary:info];
    return ps;
}

struct Heap {
    id<MTLBuffer> buf;
    NSData* init;
    uint32_t fill;
};

static bool heap_for(NSDictionary* h, Heap& out, NSMutableDictionary* r) {
    const NSUInteger bytes = [h[@"bytes"] unsignedIntegerValue];
    NSString* key = [NSString stringWithFormat:@"%lu", (unsigned long)bytes];
    id<MTLBuffer> b = heaps[key];
    if (!b) {
        if (bytes > (64u << 20)) {
            r[@"result"] = @"HEAP_TOO_BIG";
            return false;
        }
        b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        heaps[key] = b;
    }
    out.buf = b;
    out.init = [NSData dataWithContentsOfFile:h[@"file"]];
    out.fill = uint32_t([h[@"fill"] unsignedLongLongValue]);
    if (!out.init || out.init.length > bytes) {
        r[@"result"] = @"HEAP_FILE";
        return false;
    }
    return true;
}

static void reset(const Heap& h) {
    uint32_t* p = (uint32_t*)h.buf.contents;
    memcpy(p, h.init.bytes, h.init.length);
    const size_t n = h.buf.length / 4;
    for (size_t i = h.init.length / 4; i < n; ++i) p[i] = h.fill;
}

static double dispatch(id<MTLComputePipelineState> ps, const Heap& h, NSDictionary* job, int reps, double limit, NSString** err) {
    NSArray* pw = job[@"push"];
    std::vector<uint32_t> push(pw.count);
    for (NSUInteger i = 0; i < pw.count; ++i) push[i] = uint32_t([pw[i] unsignedLongLongValue]);
    const uint64_t base = h.buf.gpuAddress - [job[@"va0"] unsignedLongLongValue];
    push[32] = uint32_t(base);
    push[33] = uint32_t(base >> 32);
    push[34] = uint32_t(base);
    push[35] = uint32_t(base >> 32);
    NSArray* th = job[@"threads"];
    NSArray* gr = job[@"groups"];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:ps];
    [ce setBytes:push.data() length:push.size() * 4 atIndex:[job[@"push_index"] unsignedIntegerValue]];
    [ce useResource:h.buf usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    for (int i = 0; i < reps; ++i)
        [ce dispatchThreadgroups:MTLSizeMake([gr[0] intValue], [gr[1] intValue], [gr[2] intValue])
            threadsPerThreadgroup:MTLSizeMake([th[0] intValue], [th[1] intValue], [th[2] intValue])];
    [ce endEncoding];
    deadline.store(now() + limit);
    [cb commit];
    [cb waitUntilCompleted];
    deadline.store(0);
    if (cb.status != MTLCommandBufferStatusCompleted) {
        *err = cb.error ? cb.error.localizedDescription : @"command buffer failed";
        return -1;
    }
    return (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
}

static NSDictionary* run(NSDictionary* job) {
    NSMutableDictionary* r = [NSMutableDictionary dictionary];
    if (job[@"id"]) r[@"id"] = job[@"id"];
    id<MTLComputePipelineState> ps = pipeline(job[@"lib"], job[@"threads"], r);
    if (!ps) return r;
    Heap h;
    if (!heap_for(job[@"heap"], h, r)) return r;
    const double limit = job[@"limit_s"] ? [job[@"limit_s"] doubleValue] : 4.0;
    NSString* err = nil;
    reset(h);
    const double ms = dispatch(ps, h, job, 1, limit, &err);
    if (ms < 0) {
        r[@"result"] = @"GPU_ERROR";
        r[@"error"] = err;
        return r;
    }
    r[@"gpu_ms"] = @(ms);
    const NSUInteger off = [job[@"out_off"] unsignedIntegerValue], len = [job[@"out_bytes"] unsignedIntegerValue];
    if (job[@"out_file"] && off + len <= h.buf.length)
        [[NSData dataWithBytesNoCopy:(uint8_t*)h.buf.contents + off length:len freeWhenDone:NO] writeToFile:job[@"out_file"] atomically:NO];
    r[@"result"] = @"OK";
    return r;
}

static NSDictionary* timing(NSDictionary* job) {
    NSMutableDictionary* r = [NSMutableDictionary dictionary];
    if (job[@"id"]) r[@"id"] = job[@"id"];
    NSArray* vars = job[@"variants"];
    const int n = int(vars.count), runs = [job[@"runs"] intValue], reps = [job[@"dispatches"] intValue];
    const double limit = job[@"limit_s"] ? [job[@"limit_s"] doubleValue] : 4.0;
    std::vector<id<MTLComputePipelineState>> ps(n);
    NSMutableArray* info = [NSMutableArray array];
    for (int k = 0; k < n; ++k) {
        NSMutableDictionary* pi = [NSMutableDictionary dictionary];
        ps[k] = pipeline(vars[k][@"lib"], vars[k][@"threads"], pi);
        if (!ps[k]) {
            [r addEntriesFromDictionary:pi];
            r[@"variant"] = @(k);
            return r;
        }
        [info addObject:pi];
    }
    Heap h;
    if (!heap_for(job[@"heap"], h, r)) return r;
    NSMutableArray* samples = [NSMutableArray array];
    for (int k = 0; k < n; ++k) [samples addObject:[NSMutableArray array]];
    NSString* err = nil;
    for (int t = -1; t < runs; ++t) {
        for (int j = 0; j < n; ++j) {
            const int k = (j + std::max(t, 0)) % n;
            reset(h);
            const double ms = dispatch(ps[k], h, vars[k], t < 0 ? 1 : reps, limit, &err);
            if (ms < 0) {
                r[@"result"] = @"GPU_ERROR";
                r[@"error"] = err;
                r[@"variant"] = @(k);
                return r;
            }
            if (t >= 0) [samples[k] addObject:@(ms)];
        }
    }
    r[@"samples"] = samples;
    r[@"info"] = info;
    r[@"result"] = @"OK";
    return r;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2) return 2;
        dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            printf("{\"result\":\"NO_DEVICE\"}\n");
            return 1;
        }
        queue = [dev newCommandQueue];
        pipes = [NSMutableDictionary dictionary];
        pipe_info = [NSMutableDictionary dictionary];
        heaps = [NSMutableDictionary dictionary];
        std::thread(watchdog).detach();
        NSString* text = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:nil];
        for (NSString* line in [text componentsSeparatedByString:@"\n"]) {
            if (!line.length) continue;
            @autoreleasepool {
                NSDictionary* job = [NSJSONSerialization JSONObjectWithData:[line dataUsingEncoding:NSUTF8StringEncoding] options:0 error:nil];
                if (!job) {
                    emit(@{@"result": @"BAD_JOB"});
                    continue;
                }
                emit([job[@"kind"] isEqualToString:@"time"] ? timing(job) : run(job));
            }
        }
    }
    return 0;
}
