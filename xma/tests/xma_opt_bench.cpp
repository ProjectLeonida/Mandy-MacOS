#include <gta6rt/xma.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <thread>
#include <vector>

#include <sys/resource.h>

#include "synth_xma.h"
#include "title_driver.h"

namespace {

constexpr uint32_t kRates[4] = {24000, 32000, 44100, 48000};

double cpu_seconds() {
    timespec ts;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return double(ts.tv_sec) + double(ts.tv_nsec) * 1e-9;
}

double wall_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

uint64_t switches() {
    rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return static_cast<uint64_t>(ru.ru_nvcsw) + static_cast<uint64_t>(ru.ru_nivcsw);
}

struct EngineHal {
    void command(uint32_t cmd, const void* cfg) { gta6rt_xma_command(cmd, cfg); }
};

struct Rig {
    title::Apu apu{96u << 20};
    std::vector<uint32_t> contexts = std::vector<uint32_t>(title::kContexts * 16);
    EngineHal hal;
    title::Title<EngineHal> t{hal, apu, contexts.data()};
    Rig() { gta6rt_xma_bind(contexts.data(), title::kContexts, &title::Apu::span, &apu); }
    ~Rig() { gta6rt_xma_unbind(); }
    title::Wave load(const std::vector<uint8_t>& bytes, uint32_t rate, uint32_t ch) {
        title::Wave w;
        w.apu = apu.alloc(static_cast<uint32_t>(bytes.size()));
        std::memcpy(apu.ptr(w.apu), bytes.data(), bytes.size());
        w.data = apu.ptr(w.apu);
        w.bytes = static_cast<uint32_t>(bytes.size());
        w.rate = rate;
        w.channels = ch;
        return w;
    }
    uint32_t available(const title::Voice& v) {
        const uint32_t* c = t.w(v.index);
        const uint32_t w0 = __atomic_load_n(&c[0], __ATOMIC_ACQUIRE);
        const uint32_t size = (w0 >> 22) & 31, write = (w0 >> 27) & 31;
        const uint32_t read = __atomic_load_n(&c[9], __ATOMIC_ACQUIRE) & 31;
        if (write > read) return write - read;
        if (write < read) return size - read + write;
        return (__atomic_load_n(&c[1], __ATOMIC_ACQUIRE) & 0x80000000u) ? 0 : size;
    }
};

struct Case {
    const char* name;
    uint32_t voices;
    bool stereo;
    uint32_t rate_index;
};

void throughput(const Case& c, const char* fast, uint32_t frames) {
    setenv("GTA6RT_AUDIO_XMA_FAST", fast, 1);
    setenv("GTA6RT_AUDIO_XMA_WAKE", "0", 1);
    const uint32_t ch = c.stereo ? 2 : 1;
    const auto bytes = synth::stream(frames, c.stereo, c.rate_index);
    Rig rig;
    auto wave = rig.load(bytes, kRates[c.rate_index], ch);
    std::vector<title::Voice> vs;
    for (uint32_t i = 0; i < c.voices; ++i) vs.push_back(rig.t.submit(wave, {}));
    const std::size_t want = std::size_t(frames) * 512 * ch;
    std::vector<std::size_t> got(c.voices, 0);
    gta6rt_xma_stats s0{}, s1{};
    gta6rt_xma_get_stats(&s0);
    const double c0 = cpu_seconds(), w0 = wall_seconds();
    for (auto& v : vs) rig.t.enable(v);
    double last = wall_seconds();
    for (;;) {
        bool any = false, done = true;
        for (uint32_t i = 0; i < c.voices; ++i) {
            if (got[i] >= want) continue;
            done = false;
            const uint32_t n = rig.available(vs[i]);
            if (!n) continue;
            const uint32_t cfg[2] = {vs[i].index, n};
            gta6rt_xma_command(18, cfg);
            got[i] += std::size_t(n) * 128;
            any = true;
        }
        if (done) break;
        if (any) last = wall_seconds();
        else if (wall_seconds() - last > 2.0) break;
        else std::this_thread::sleep_for(std::chrono::microseconds(500));
    }
    const double cpu = cpu_seconds() - c0, wall = wall_seconds() - w0;
    gta6rt_xma_get_stats(&s1);
    for (auto& v : vs) rig.t.release(v);
    std::size_t total = 0;
    for (std::size_t g : got) total += std::min(g, want);
    const double audio = double(total) / ch / kRates[c.rate_index];
    const uint64_t decoded = s1.frames - s0.frames;
    std::printf("  %-28s FAST=%s  %8.0f voices x s per CPU s  (%.3f s CPU, %.3f s wall, %llu frames, "
                "%.2f us per frame in the decoder, %.2f us per frame in all)\n",
                c.name, fast, audio / cpu, cpu, wall, (unsigned long long)decoded,
                decoded ? double(s1.decode_ns - s0.decode_ns) / 1e3 / double(decoded) : 0.0,
                decoded ? cpu * 1e6 / double(decoded) : 0.0);
}

void paced(uint32_t voices, const char* wake, double seconds) {
    setenv("GTA6RT_AUDIO_XMA_FAST", "1", 1);
    setenv("GTA6RT_AUDIO_XMA_WAKE", wake, 1);
    const uint32_t frames = 400;
    const auto bytes = synth::stream(frames);
    Rig rig;
    auto wave = rig.load(bytes, 32000, 1);
    std::vector<title::Voice> vs;
    for (uint32_t i = 0; i < voices; ++i) vs.push_back(rig.t.submit(wave, {0, 0, 0, (frames - 2) * 512}));
    for (auto& v : vs) rig.t.enable(v);
    std::this_thread::sleep_for(std::chrono::milliseconds(150));
    std::vector<uint64_t> taken(voices, 0);
    uint64_t commands = 0, command_ns = 0, command_max = 0, short_ticks = 0, ticks = 0;
    gta6rt_xma_stats s0{}, s1{};
    gta6rt_xma_get_stats(&s0);
    const uint64_t x0 = switches();
    const double c0 = cpu_seconds();
    const auto t0 = std::chrono::steady_clock::now();
    auto next = t0;
    for (;;) {
        next += std::chrono::milliseconds(5);
        std::this_thread::sleep_until(next);
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed >= seconds) break;
        const uint64_t due = static_cast<uint64_t>(elapsed * 32000.0 / 128.0);
        ++ticks;
        for (uint32_t i = 0; i < voices; ++i) {
            const uint64_t owe = due - taken[i];
            if (!owe) continue;
            const uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(owe, rig.available(vs[i])));
            if (n < owe) ++short_ticks;
            if (!n) continue;
            const uint32_t cfg[2] = {vs[i].index, n};
            const auto a = std::chrono::steady_clock::now();
            gta6rt_xma_command(18, cfg);
            const uint64_t ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - a).count());
            command_ns += ns;
            command_max = std::max(command_max, ns);
            ++commands;
            taken[i] += n;
        }
    }
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double cpu = cpu_seconds() - c0;
    const uint64_t x1 = switches();
    gta6rt_xma_get_stats(&s1);
    for (auto& v : vs) rig.t.release(v);
    const uint64_t decoded = s1.frames - s0.frames;
    std::printf("  %3u voices at real time, WAKE=%s  %7.1f ms CPU per s  (%.0f voices x s per CPU s, %llu frames, "
                "%.0f context switches per s, ADVANCE %.0f ns mean %.0f us max, %llu of %llu voice ticks short)\n",
                voices, wake, cpu * 1e3 / wall, voices * wall / cpu, (unsigned long long)decoded,
                double(x1 - x0) / wall, commands ? double(command_ns) / double(commands) : 0.0, command_max / 1e3,
                (unsigned long long)short_ticks, (unsigned long long)(ticks * voices));
}

}  // namespace

int main(int argc, char** argv) {
    const double scale = argc > 1 ? std::atof(argv[1]) : 1.0;
    const uint32_t frames = static_cast<uint32_t>(std::max(60.0, 500.0 * scale));
#if defined(__x86_64__)
    std::printf("xma_opt_bench x86_64\n");
#else
    std::printf("xma_opt_bench arm64\n");
#endif
    std::printf("unpaced, 4 workers, %u frames per voice:\n", frames);
    const Case cases[] = {{"64 voices mono 32 kHz", 64, false, 1},
                          {"64 voices stereo 48 kHz", 64, true, 3},
                          {"256 voices mono 44.1 kHz", 256, false, 2}};
    for (const Case& c : cases) {
        const uint32_t n = c.voices > 64 ? frames / 4 : frames;
        throughput(c, "0", n);
        throughput(c, "1", n);
    }
    std::printf("paced, 4 workers, 5 ms consumer tick, %.1f s:\n", 2.0 * scale);
    for (uint32_t voices : {64u, 256u}) {
        paced(voices, "0", 2.0 * scale);
        paced(voices, "1", 2.0 * scale);
    }
    return 0;
}
