#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;

static void fill(uint32_t* p, const std::string& seed) {
    uint32_t s = seed == "z" ? 1u : uint32_t(strtoul(seed.c_str(), nullptr, 10));
    for (int i = 0; i < 1024; ++i) {
        s = s * 1664525u + 1013904223u;
        p[i] = seed == "z" ? 0u : (s >> 8);
    }
}

static double dispatch(id<MTLComputePipelineState> ps, id<MTLBuffer> in, id<MTLBuffer> out, int groups, int threads, int reps, bool* ok) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:ps];
    [ce setBuffer:in offset:0 atIndex:0];
    [ce setBuffer:out offset:0 atIndex:1];
    for (int i = 0; i < reps; ++i)
        [ce dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [ce endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    *ok = cb.status == MTLCommandBufferStatusCompleted;
    if (cb.error) std::fprintf(stderr, "command buffer error: %s\n", cb.error.localizedDescription.UTF8String);
    return (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / reps;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 6) return 2;
        const int words = atoi(argv[1]), groups = atoi(argv[2]), threads = atoi(argv[3]);
        std::vector<std::string> seeds;
        {
            std::string s = argv[4];
            size_t a = 0;
            while (true) {
                size_t b = s.find(',', a);
                seeds.push_back(s.substr(a, b == std::string::npos ? std::string::npos : b - a));
                if (b == std::string::npos) break;
                a = b + 1;
            }
        }
        std::vector<std::string> libs;
        int timed = 0, reps = 1, regs = words;
        const char* dump = nullptr;
        for (int i = 5; i < argc; ++i) {
            if (!strcmp(argv[i], "--time") && i + 1 < argc) timed = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--reps") && i + 1 < argc) reps = atoi(argv[++i]);
            else if (!strcmp(argv[i], "--dump") && i + 1 < argc) dump = argv[++i];
            else if (!strcmp(argv[i], "--regs") && i + 1 < argc) regs = atoi(argv[++i]);
            else libs.push_back(argv[i]);
        }
        dev = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        std::vector<id<MTLComputePipelineState>> ps;
        for (auto& l : libs) {
            NSError* err = nil;
            id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(l.c_str())] error:&err];
            id<MTLFunction> fn = [lib newFunctionWithName:@"main0"];
            id<MTLComputePipelineState> p = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
            if (!p) {
                std::printf("pipeline failed: %s %s\n", l.c_str(), err ? err.localizedDescription.UTF8String : "no main0");
                return 3;
            }
            if (p.maxTotalThreadsPerThreadgroup < NSUInteger(threads)) {
                std::printf("too many threads for %s: max %lu\n", l.c_str(), (unsigned long)p.maxTotalThreadsPerThreadgroup);
                return 3;
            }
            ps.push_back(p);
        }
        const size_t n = size_t(words) * groups;
        id<MTLBuffer> in = [dev newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        id<MTLBuffer> out = [dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
        int bad = 0;
        for (auto& seed : seeds) {
            fill((uint32_t*)in.contents, seed);
            std::vector<uint32_t> first;
            for (size_t v = 0; v < ps.size(); ++v) {
                uint32_t* o = (uint32_t*)out.contents;
                for (size_t i = 0; i < n; ++i) o[i] = 0xDEADBEEFu;
                bool ok = false;
                dispatch(ps[v], in, out, groups, threads, 1, &ok);
                if (!ok) {
                    std::printf("seed %s variant %zu: command buffer failed\n", seed.c_str(), v);
                    return 4;
                }
                std::vector<uint32_t> got(o, o + n);
                if (v == 0) {
                    first = got;
                    if (dump && seed == seeds[0]) {
                        FILE* f = std::fopen(dump, "wb");
                        std::fwrite(got.data(), 4, n, f);
                        std::fclose(f);
                    }
                    continue;
                }
                size_t diff = 0, rdiff = 0, at = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (got[i] == first[i]) continue;
                    if (!diff++) at = i;
                    if (int(i % size_t(words)) < regs) ++rdiff;
                }
                bad += diff != 0;
                std::printf("diff %s %zu %zu %zu", seed.c_str(), v, diff, rdiff);
                if (diff) std::printf(" at %zu %08x %08x", at, got[at], first[at]);
                std::printf("\n");
            }
        }
        std::printf("checked %zu variants x %zu inputs, %d differ\n", ps.size(), seeds.size(), bad);
        if (timed > 0) {
            fill((uint32_t*)in.contents, seeds[0]);
            std::vector<std::vector<double>> t(ps.size());
            for (int r = -3; r < timed; ++r) {
                for (size_t k = 0; k < ps.size(); ++k) {
                    const size_t v = (k + size_t(r + 3)) % ps.size();
                    bool ok = false;
                    const double us = dispatch(ps[v], in, out, groups, threads, reps, &ok);
                    if (!ok) return 4;
                    if (r >= 0) t[v].push_back(us);
                }
            }
            for (size_t v = 0; v < ps.size(); ++v) {
                auto& x = t[v];
                std::sort(x.begin(), x.end());
                std::printf("time %zu median %.3f p10 %.3f p90 %.3f us\n", v, x[x.size() / 2], x[x.size() / 10], x[(x.size() * 9) / 10]);
            }
        }
        return bad ? 1 : 0;
    }
}
