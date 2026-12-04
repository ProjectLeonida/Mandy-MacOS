#include "frame_ring.h"
#include "media_common.h"
#include "media_exports.h"
#include "test_util.h"
#include "xaudio2_engine.h"

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <new>
#include <vector>

namespace {
std::atomic<uint64_t> g_allocations{0};
}

void* operator new(size_t n) {
    g_allocations.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }

using namespace rt::media;
using mt::call;
using rt::xa2::Tuning;

namespace {

enum Slot { Release = 2, CreateSource = 5, CreateMaster = 7, SetVolume = 12, Destroy = 18, Start = 19, Submit = 21, SetFreqRatio = 26 };

double cpu_seconds() {
    timespec ts{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

struct Spec {
    uint16_t tag, bits, ch;
    uint32_t rate;
    float ratio;
    uint32_t count;
};

struct Case {
    const char* name;
    std::vector<Spec> specs;
    uint32_t idle_of_four;
};

struct Mode {
    const char* name;
    Tuning tune;
};

Tuning tuning(bool simd, bool block, bool skip, bool reuse, bool fixed_src) {
    Tuning t;
    t.simd = simd;
    t.block = block;
    t.skip = skip;
    t.reuse = reuse;
    t.split = false;
    t.fixed_src = fixed_src;
    t.qos = false;
    return t;
}

double run_case(const Case& c, const Tuning& tune, double budget, double* us_per_pass, double* allocs) {
    rt::xa2::set_tuning_override(&tune);
    uint64_t x = 0, master = 0;
    XAudio2Create(&x, 0x400, 1);
    rt::xa2::Engine* e = rt::xa2::engine_of(x);
    call<int32_t>(x, CreateMaster, &master, 2u, 48000u, 0u, static_cast<const char16_t*>(nullptr),
                  static_cast<const void*>(nullptr), 6u);
    std::vector<float> out(static_cast<size_t>(e->master_channels()) * e->quantum());
    std::vector<std::vector<uint8_t>> pools;
    std::vector<uint64_t> voices;
    uint32_t seed = 12345, index = 0;
    for (const Spec& s : c.specs) {
        for (uint32_t k = 0; k < s.count; ++k, ++index) {
            const uint32_t align = s.ch * s.bits / 8;
            pools.emplace_back(static_cast<size_t>(s.rate) * align);
            std::vector<uint8_t>& pool = pools.back();
            if (s.tag == kWaveFormatIeeeFloat) {
                for (size_t i = 0; i < pool.size() / 4; ++i) {
                    seed = seed * 1664525u + 1013904223u;
                    const float f = static_cast<float>(seed >> 8) / 8388608.0f - 1.0f;
                    std::memcpy(&pool[i * 4], &f, 4);
                }
            } else {
                for (uint8_t& b : pool) {
                    seed = seed * 1664525u + 1013904223u;
                    b = static_cast<uint8_t>(seed >> 24);
                }
            }
            WaveFormatEx f{};
            f.wFormatTag = s.tag;
            f.nChannels = s.ch;
            f.nSamplesPerSec = s.rate;
            f.wBitsPerSample = s.bits;
            f.nBlockAlign = static_cast<uint16_t>(align);
            f.nAvgBytesPerSec = s.rate * align;
            uint64_t v = 0;
            call<int32_t>(x, CreateSource, &v, &f, 0u, 4.0f, static_cast<void*>(nullptr),
                          static_cast<const void*>(nullptr), static_cast<const void*>(nullptr));
            voices.push_back(v);
            const uint32_t slot = index % 4;
            const bool starved = slot < c.idle_of_four && slot % 2 == 0;
            const bool muted = slot < c.idle_of_four && slot % 2 == 1;
            if (!starved) {
                XAudio2Buffer b{};
                b.AudioBytes = static_cast<uint32_t>(pool.size());
                b.pAudioData = reinterpret_cast<uint64_t>(pool.data());
                b.LoopCount = kXa2LoopInfinite;
                call<int32_t>(v, Submit, &b, static_cast<const void*>(nullptr));
            }
            if (muted) call<int32_t>(v, SetVolume, 0.0f, 0u);
            else call<int32_t>(v, SetVolume, 0.05f, 0u);
            if (s.ratio != 1.0f) call<int32_t>(v, SetFreqRatio, s.ratio, 0u);
            call<int32_t>(v, Start, 0u, 0u);
        }
    }
    for (int i = 0; i < 20; ++i) e->run_pass(out.data());
    uint64_t passes = 0;
    const uint64_t a0 = g_allocations.load();
    const double t0 = cpu_seconds();
    double t1 = t0;
    while (t1 - t0 < budget) {
        for (int i = 0; i < 20; ++i) e->run_pass(out.data());
        passes += 20;
        t1 = cpu_seconds();
    }
    const double cpu = t1 - t0;
    const double audio = static_cast<double>(passes) * e->quantum() / e->engine_rate();
    *us_per_pass = cpu * 1e6 / static_cast<double>(passes);
    *allocs = static_cast<double>(g_allocations.load() - a0) / static_cast<double>(passes);
    for (uint64_t v : voices) call<void>(v, Destroy);
    call<void>(master, Destroy);
    call<uint32_t>(x, Release);
    rt::xa2::set_tuning_override(nullptr);
    return static_cast<double>(voices.size()) * audio / cpu;
}

void bench_ring(double budget) {
    for (int block = 0; block < 2; ++block) {
        rt::xa2::FrameRing ring;
        ring.reset(8192, 2);
        std::vector<float> in(480 * 2, 0.25f), out(512 * 2);
        uint64_t frames = 0;
        const double t0 = cpu_seconds();
        double t1 = t0;
        while (t1 - t0 < budget) {
            for (int i = 0; i < 2000; ++i) {
                __asm__ volatile("" : : "r"(in.data()) : "memory");
                ring.push(in.data(), 480, block != 0);
                ring.pop(out.data(), 480, block != 0);
                __asm__ volatile("" : : "r"(out.data()) : "memory");
            }
            frames += 2000 * 480;
            t1 = cpu_seconds();
        }
        std::printf("ring   %-28s %12.0f s of stereo audio per CPU second (write+read)\n",
                    block ? "GTA6RT_AUDIO_RING=1" : "legacy", static_cast<double>(frames) / 48000.0 / (t1 - t0));
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const double budget = argc > 1 ? std::atof(argv[1]) : 0.3;
    set_guest_invoker(&direct_guest_invoker);
    rt::xa2::set_output_mode_override(static_cast<int>(rt::xa2::Engine::OutputMode::Manual));
    const uint16_t pcm = kWaveFormatPcm, flt = kWaveFormatIeeeFloat;
    const Case cases[] = {
        {"bink 2x s16 stereo 48k", {{pcm, 16, 2, 48000, 1.0f, 2}}, 0},
        {"64 s16 stereo 48k", {{pcm, 16, 2, 48000, 1.0f, 64}}, 0},
        {"64 s16 mono 44.1k", {{pcm, 16, 1, 44100, 1.0f, 64}}, 0},
        {"64 mixed formats and rates",
         {{pcm, 16, 2, 48000, 1.0f, 24}, {pcm, 16, 1, 44100, 1.0f, 16}, {flt, 32, 2, 48000, 1.3f, 8},
          {pcm, 24, 1, 32000, 1.0f, 8}, {pcm, 16, 6, 48000, 1.0f, 8}},
         0},
        {"64 mixed, 3 of 4 idle",
         {{pcm, 16, 2, 48000, 1.0f, 24}, {pcm, 16, 1, 44100, 1.0f, 16}, {flt, 32, 2, 48000, 1.3f, 8},
          {pcm, 24, 1, 32000, 1.0f, 8}, {pcm, 16, 6, 48000, 1.0f, 8}},
         3},
    };
    const Mode modes[] = {
        {"legacy", tuning(false, false, false, false, false)},
        {"REUSE", tuning(false, false, false, true, false)},
        {"BLOCK", tuning(false, true, false, false, false)},
        {"BLOCK+SIMD", tuning(true, true, false, false, false)},
        {"BLOCK+SIMD+SKIP+REUSE", tuning(true, true, true, true, false)},
        {"same+FIXED_SRC", tuning(true, true, true, true, true)},
    };
    std::printf("media_audio_opt_bench (%s): voices x seconds of audio per CPU second\n",
#if defined(__x86_64__)
                "x86_64"
#else
                "arm64"
#endif
    );
    for (const Case& c : cases) {
        double base = 0.0;
        for (const Mode& m : modes) {
            double us = 0.0, allocs = 0.0;
            const double score = run_case(c, m.tune, budget, &us, &allocs);
            if (base == 0.0) base = score;
            std::printf("mixer  %-28s %-24s %10.0f  (%8.2f us per pass, x%5.2f, %.2f allocations per pass)\n", c.name,
                        m.name, score, us, score / base, allocs);
        }
    }
    bench_ring(budget);
    return 0;
}
