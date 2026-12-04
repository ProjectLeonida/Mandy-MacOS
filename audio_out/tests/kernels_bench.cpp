#include "downmix.h"
#include "kernels.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

using namespace gta6rt::audio_out;
namespace dsp = gta6rt::dsp;

namespace {

double cpu_seconds() {
    timespec ts{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

struct Case {
    const char* name;
    uint32_t in, out, streams;
    float level;
    bool tap;
};

double run(const Case& c, bool kernels, double budget, double* us_per_callback) {
    constexpr uint32_t kFrames = 512, kCapacity = 4800;
    const Matrix mx = build_matrix(layout_from_mask(0, c.in), layout_from_mask(0, c.out));
    std::vector<std::vector<float>> rings(c.streams, std::vector<float>(static_cast<size_t>(kCapacity) * c.in));
    uint32_t seed = 99;
    for (auto& ring : rings)
        for (float& x : ring) {
            seed = seed * 1664525u + 1013904223u;
            x = (static_cast<float>(seed >> 8) / 8388608.0f - 1.0f) * c.level;
        }
    std::vector<float> out(static_cast<size_t>(kFrames) * c.out), scratch(static_cast<size_t>(kFrames) * c.in);
    std::vector<float> tap(static_cast<size_t>(48000) * c.out);
    float gains[kMaxChannels];
    for (float& g : gains) g = 0.8f;
    Limiter limiter;
    limiter.configure(0.98f, 48000);
    const float master = 0.9f;
    uint64_t callbacks = 0, pos = 0;
    const double t0 = cpu_seconds();
    double t1 = t0;
    while (t1 - t0 < budget) {
        for (int i = 0; i < 200; ++i) {
            std::memset(out.data(), 0, sizeof(float) * out.size());
            for (auto& ring : rings)
                mix_ring(mx, ring.data(), kCapacity, static_cast<uint32_t>(pos % kCapacity), kFrames, kFrames, gains,
                         out.data(), scratch.data(), kernels);
            limiter.process(out.data(), kFrames, c.out, kernels);
            if (c.tap) tap_copy(tap.data(), 48000, c.out, pos, out.data(), kFrames, c.out, kernels);
            if (kernels) dsp::scale(out.data(), master, out.size(), true);
            else
                for (size_t k = 0; k < out.size(); ++k) out[k] *= master;
            __asm__ volatile("" : : "r"(out.data()) : "memory");
            pos += kFrames;
        }
        callbacks += 200;
        t1 = cpu_seconds();
    }
    *us_per_callback = (t1 - t0) * 1e6 / static_cast<double>(callbacks);
    return static_cast<double>(c.streams) * static_cast<double>(callbacks) * kFrames / 48000.0 / (t1 - t0);
}

}  // namespace

int main(int argc, char** argv) {
    const double budget = argc > 1 ? std::atof(argv[1]) : 0.3;
    const Case cases[] = {
        {"1 stream stereo to stereo", 2, 2, 1, 0.3f, false},
        {"1 stream 7.1 to stereo", 8, 2, 1, 0.1f, false},
        {"1 stream 5.1 to stereo, tap on", 6, 2, 1, 0.1f, true},
        {"4 streams 5.1 to 5.1", 6, 6, 4, 0.1f, false},
        {"1 stream stereo, limiter active", 2, 2, 1, 1.6f, false},
    };
    std::printf("audio_out_kernels_bench (%s, %s): streams x seconds of audio per CPU second, 512-frame callbacks\n",
#if defined(__x86_64__)
                "x86_64",
#else
                "arm64",
#endif
                dsp::simd_name());
    for (const Case& c : cases) {
        double us_old = 0.0, us_new = 0.0;
        const double a = run(c, false, budget, &us_old);
        const double b = run(c, true, budget, &us_new);
        std::printf("device callback  %-32s legacy %10.0f (%6.2f us)  GTA6RT_AUDIO_KERNELS %10.0f (%6.2f us)  x%.2f\n",
                    c.name, a, us_old, b, us_new, b / a);
    }
    return 0;
}
