#include <gta6rt/xma.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include "synth_xma.h"
#include "title_driver.h"

namespace {

int g_checks = 0, g_fail = 0;
void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) ++g_fail;
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
}

constexpr uint32_t kRates[4] = {24000, 32000, 44100, 48000};

struct Rng {
    uint64_t s;
    uint32_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return static_cast<uint32_t>((z ^ (z >> 31)) >> 16);
    }
};

uint32_t bit_of(const uint8_t* p, uint64_t at) { return (p[at / 8] >> (7 - at % 8)) & 1u; }

void set_bit(uint8_t* p, uint64_t at, uint32_t v) {
    p[at / 8] = static_cast<uint8_t>((p[at / 8] & ~(0x80u >> (at % 8))) | (v << (7 - at % 8)));
}

struct Frame {
    uint64_t at;
    uint32_t bits;
};

std::vector<uint8_t> payload_of(const std::vector<uint8_t>& packets) {
    std::vector<uint8_t> out;
    for (std::size_t p = 0; p + 2048 <= packets.size(); p += 2048) {
        out.insert(out.end(), packets.begin() + static_cast<std::ptrdiff_t>(p + 4),
                   packets.begin() + static_cast<std::ptrdiff_t>(p + 2048));
    }
    return out;
}

std::vector<Frame> frames_of(const std::vector<uint8_t>& payload, uint32_t count) {
    std::vector<Frame> out;
    uint64_t at = 0;
    for (uint32_t k = 0; k < count; ++k) {
        uint32_t bits = 0;
        for (uint32_t i = 0; i < 15; ++i) bits = (bits << 1) | bit_of(payload.data(), at + i);
        out.push_back({at, bits});
        at += bits;
    }
    return out;
}

struct PathTotals {
    uint64_t frames = 0, failed = 0, samples = 0, state_values = 0, differ = 0;
};

void decoder_paths(bool stereo, uint32_t rate_index, uint32_t count, uint32_t corrupt_every, uint64_t seed,
                   PathTotals* t) {
    const uint32_t ch = stereo ? 2 : 1;
    const auto packets = synth::stream(count, stereo, rate_index);
    const auto payload = payload_of(packets);
    const auto frames = frames_of(payload, count);
    Gta6rtXmaDecoder* dec[2] = {};
    for (auto& d : dec) gta6rt_xma_decoder_create(kRates[rate_index], ch, &d);
    const std::size_t state_len = gta6rt_xma_decoder_state_len(dec[0]);
    std::vector<float> state[2];
    for (auto& s : state) s.assign(state_len, 0.0f);
    Rng rng{seed};
    std::vector<uint8_t> full(2048);
    int16_t pcm[2][1024];
    for (uint32_t k = 0; k < count; ++k) {
        const Frame f = frames[k];
        std::memset(full.data(), 0xFF, full.size());
        full[0] = 1u << 2, full[1] = 0, full[2] = 1, full[3] = 0;
        for (uint32_t i = 0; i < f.bits; ++i) set_bit(full.data(), 32 + i, bit_of(payload.data(), f.at + i));
        if (corrupt_every && rng.next() % corrupt_every == 0) {
            const uint32_t flips = 1 + rng.next() % 3;
            for (uint32_t n = 0; n < flips; ++n) {
                const uint64_t at = 32 + 15 + rng.next() % (f.bits - 15);
                set_bit(full.data(), at, bit_of(full.data(), at) ^ 1u);
            }
        }
        uint32_t got[2] = {};
        int32_t st[2];
        std::memset(pcm, 0, sizeof pcm);
        gta6rt_xma_decoder_set_fast(0);
        st[0] = gta6rt_xma_decoder_packet(dec[0], full.data(), pcm[0], 512 * ch, &got[0]);
        gta6rt_xma_decoder_set_fast(1);
        st[1] = gta6rt_xma_decoder_packet(dec[1], full.data(), pcm[1], 512 * ch, &got[1]);
        bool same = st[1] == st[0] && got[1] == got[0] && std::memcmp(pcm[1], pcm[0], sizeof pcm[0]) == 0;
        if (st[0] != GTA6RT_XMA_OK || got[0] != 1) {
            ++t->failed;
            for (auto* d : dec) gta6rt_xma_decoder_reset(d);
        } else {
            t->samples += 512 * ch;
        }
        for (int m = 0; m < 2; ++m) gta6rt_xma_decoder_export(dec[m], state[m].data(), state_len);
        same = same && std::memcmp(state[1].data(), state[0].data(), state_len * sizeof(float)) == 0;
        t->state_values += state_len;
        ++t->frames;
        if (!same) ++t->differ;
    }
    for (auto* d : dec) gta6rt_xma_decoder_destroy(d);
    gta6rt_xma_decoder_set_fast(0);
}

struct EngineHal {
    void command(uint32_t cmd, const void* cfg) { gta6rt_xma_command(cmd, cfg); }
};

using Words = std::array<uint32_t, 16>;

struct Capture {
    std::vector<std::vector<int16_t>> pcm;
    std::vector<Words> words;
};

struct Rig {
    title::Apu apu{64u << 20};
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
    std::vector<int16_t> run(title::Voice& v, std::size_t want) {
        std::vector<int16_t> out;
        auto last = std::chrono::steady_clock::now();
        while (out.size() < want) {
            if (t.update(v, out)) {
                last = std::chrono::steady_clock::now();
            } else if (std::chrono::steady_clock::now() - last > std::chrono::milliseconds(400)) {
                break;
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(300));
            }
        }
        return out;
    }
    std::vector<Words> settled(const std::vector<title::Voice>& vs) {
        auto read = [&] {
            std::vector<Words> all(vs.size());
            for (std::size_t i = 0; i < vs.size(); ++i) {
                for (uint32_t k = 0; k < 16; ++k) {
                    all[i][k] = __atomic_load_n(&t.w(vs[i].index)[k], __ATOMIC_ACQUIRE);
                }
            }
            return all;
        };
        std::vector<Words> last = read();
        int calm = 0;
        for (int n = 0; n < 200 && calm < 12; ++n) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            std::vector<Words> now = read();
            calm = now == last ? calm + 1 : 0;
            last.swap(now);
        }
        return last;
    }
    Words settled(const title::Voice& v) { return settled(std::vector<title::Voice>{v})[0]; }
};

void scenarios(Capture* cap) {
    for (uint32_t stereo = 0; stereo < 2; ++stereo) {
        for (uint32_t rate = 0; rate < 4; ++rate) {
            const uint32_t frames = 110 + 17 * rate + 9 * stereo;
            const auto bytes = synth::stream(frames, stereo != 0, rate, rate * 5 + stereo);
            Rig rig;
            auto wave = rig.load(bytes, kRates[rate], stereo + 1);
            auto v = rig.t.submit(wave, {});
            rig.t.enable(v);
            cap->pcm.push_back(rig.run(v, std::size_t(frames) * 512 * (stereo + 1)));
            cap->words.push_back(rig.settled(v));
            rig.t.release(v);
        }
    }
    {
        const uint32_t frames = 300;
        const auto bytes = synth::stream(frames);
        for (uint32_t s : {100u, 511u, 700u, 5000u, 40000u, 150001u}) {
            Rig rig;
            auto wave = rig.load(bytes, 32000, 1);
            auto v = rig.t.submit(wave, {s, 0, 0, 0});
            rig.t.enable(v);
            cap->pcm.push_back(rig.run(v, std::size_t(frames) * 512 - v.base - v.position));
            cap->words.push_back(rig.settled(v));
            rig.t.release(v);
        }
        struct L {
            uint32_t ls, le;
        };
        for (L c : {L{0, 20000}, L{5128, 60300}, L{65536, 66176}, L{1000, 140000}}) {
            Rig rig;
            auto wave = rig.load(bytes, 32000, 1);
            auto v = rig.t.submit(wave, {0, 0, c.ls, c.le});
            rig.t.enable(v);
            const uint32_t region_start = (c.ls >> 9) * 512 + ((c.ls >> 7) & 3) * 128;
            const uint32_t region_end = (c.le >> 9) * 512 + (((c.le >> 7) & 3) + 1) * 128;
            const std::size_t want = region_end + 4 * std::size_t(region_end - region_start);
            auto out = rig.run(v, want);
            if (out.size() > want) out.resize(want);
            cap->pcm.push_back(std::move(out));
            rig.t.release(v);
        }
    }
    {
        const auto bytes = synth::stream(200, true, 3);
        const std::size_t split = (bytes.size() / 2048 / 2) * 2048;
        Rig rig;
        auto wave = rig.load(bytes, 48000, 2);
        auto v = rig.t.submit(wave, {});
        uint32_t* c = rig.t.w(v.index);
        c[0] = (c[0] & 0xfffff000u) | uint32_t(split / 2048);
        c[1] = (c[1] & 0xfffff000u) | uint32_t((bytes.size() - split) / 2048);
        c[6] = wave.apu + uint32_t(split);
        c[0] |= 3u << 20;
        rig.t.enable(v);
        cap->pcm.push_back(rig.run(v, 200 * 1024));
        cap->words.push_back(rig.settled(v));
        rig.t.release(v);
    }
    for (int copy = 0; copy < 2; ++copy) {
        const auto a = synth::stream(90, false, 1, 0);
        const auto b = synth::stream(110, false, 1, 90);
        Rig rig;
        auto wa = rig.load(a, 32000, 1), wb = rig.load(b, 32000, 1);
        auto va = rig.t.submit(wa, {});
        auto vb = rig.t.submit(wb, {});
        rig.t.enable(va);
        cap->pcm.push_back(rig.run(va, 90 * 512));
        cap->words.push_back(rig.settled(va));
        if (copy) rig.t.copy_work(va, vb);
        rig.t.release(va);
        rig.t.enable(vb);
        cap->pcm.push_back(rig.run(vb, 110 * 512));
        cap->words.push_back(rig.settled(vb));
        rig.t.release(vb);
    }
    for (int kick = 0; kick < 2; ++kick) {
        const auto a = synth::stream(60, false, 1, 0);
        const auto b = synth::stream(60, false, 1, 60);
        Rig rig;
        auto wa = rig.load(a, 32000, 1), wb = rig.load(b, 32000, 1);
        auto v = rig.t.submit(wa, {});
        rig.t.enable(v);
        auto out = rig.run(v, 60 * 512);
        cap->words.push_back(rig.settled(v));
        uint32_t* c = rig.t.w(v.index);
        c[5] = wb.apu;
        c[0] = (c[0] & 0xfffff000u) | uint32_t(b.size() / 2048);
        c[2] = (c[2] & 0xfc000000u) | 32u;
        __atomic_fetch_or(&c[0], 1u << 20, __ATOMIC_SEQ_CST);
        if (kick) {
            const uint32_t cfg[2] = {v.index, 0};
            gta6rt_xma_command(18, cfg);
        }
        const auto more = rig.run(v, 60 * 512);
        out.insert(out.end(), more.begin(), more.end());
        cap->pcm.push_back(std::move(out));
        cap->words.push_back(rig.settled(v));
        rig.t.release(v);
    }
    {
        const uint32_t voices = 96;
        std::vector<std::vector<uint8_t>> streams;
        for (uint32_t k = 0; k < 4; ++k) streams.push_back(synth::stream(50 + 7 * k, (k & 1) != 0, k, 3 * k));
        Rig rig;
        std::vector<title::Wave> waves;
        for (uint32_t k = 0; k < 4; ++k) waves.push_back(rig.load(streams[k], kRates[k], 1 + (k & 1)));
        std::vector<title::Voice> vs;
        std::vector<std::size_t> want;
        for (uint32_t i = 0; i < voices; ++i) {
            const uint32_t k = (i * 7) % 4;
            vs.push_back(rig.t.submit(waves[k], {}));
            want.push_back(std::size_t(50 + 7 * k) * 512 * (1 + (k & 1)));
        }
        for (auto& v : vs) rig.t.enable(v);
        std::vector<std::vector<int16_t>> outs(voices);
        auto last = std::chrono::steady_clock::now();
        for (;;) {
            bool any = false, done = true;
            for (uint32_t i = 0; i < voices; ++i) {
                if (outs[i].size() < want[i]) {
                    done = false;
                    any |= rig.t.update(vs[i], outs[i]) != 0;
                }
            }
            if (done) break;
            if (any) last = std::chrono::steady_clock::now();
            else if (std::chrono::steady_clock::now() - last > std::chrono::milliseconds(800)) break;
            else std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
        for (const Words& w : rig.settled(vs)) cap->words.push_back(w);
        for (auto& o : outs) cap->pcm.push_back(std::move(o));
        for (auto& v : vs) rig.t.release(v);
    }
}

Capture run_mode(const char* fast, const char* wake) {
    setenv("GTA6RT_AUDIO_XMA_FAST", fast, 1);
    setenv("GTA6RT_AUDIO_XMA_WAKE", wake, 1);
    Capture cap;
    scenarios(&cap);
    return cap;
}

void engine_modes() {
    const Capture ref = run_mode("0", "0");
    std::size_t samples = 0;
    for (const auto& p : ref.pcm) samples += p.size();
    struct Mode {
        const char* name;
        const char* fast;
        const char* wake;
    };
    for (Mode m : {Mode{"GTA6RT_AUDIO_XMA_FAST=1", "1", "0"}, Mode{"GTA6RT_AUDIO_XMA_WAKE=1", "0", "1"},
                   Mode{"GTA6RT_AUDIO_XMA_FAST=1 GTA6RT_AUDIO_XMA_WAKE=1", "1", "1"}}) {
        const Capture got = run_mode(m.fast, m.wake);
        std::size_t streams_differ = 0, samples_differ = 0, short_streams = 0, words_differ = 0;
        for (std::size_t i = 0; i < ref.pcm.size(); ++i) {
            const auto& a = ref.pcm[i];
            const auto& b = i < got.pcm.size() ? got.pcm[i] : std::vector<int16_t>{};
            if (a.size() != b.size()) ++short_streams;
            std::size_t bad = 0;
            for (std::size_t k = 0; k < std::min(a.size(), b.size()); ++k) bad += a[k] != b[k];
            samples_differ += bad;
            if (bad || a.size() != b.size()) ++streams_differ;
        }
        for (std::size_t i = 0; i < ref.words.size(); ++i) {
            if (i >= got.words.size() || ref.words[i] != got.words[i]) ++words_differ;
        }
        char msg[256];
        std::snprintf(msg, sizeof msg, "%s against both switches off: %zu streams, %zu samples, %zu samples differ, "
                      "%zu streams of another length, %zu of %zu settled context records differ", m.name,
                      ref.pcm.size(), samples, samples_differ, short_streams, words_differ, ref.words.size());
        check(streams_differ == 0 && words_differ == 0 && got.pcm.size() == ref.pcm.size() &&
                  got.words.size() == ref.words.size() && samples > 0, msg);
    }
    unsetenv("GTA6RT_AUDIO_XMA_FAST");
    unsetenv("GTA6RT_AUDIO_XMA_WAKE");
}

}  // namespace

int main() {
    PathTotals clean, damaged;
    uint64_t seed = 1;
    for (uint32_t stereo = 0; stereo < 2; ++stereo) {
        for (uint32_t rate = 0; rate < 4; ++rate) {
            decoder_paths(stereo != 0, rate, 400, 0, seed++, &clean);
            decoder_paths(stereo != 0, rate, 400, 5, seed++, &damaged);
        }
    }
    char msg[256];
    std::snprintf(msg, sizeof msg, "fast bit reader and conversion against the plain ones, same 2048-byte packet: %llu frames, "
                  "%llu samples, %llu state values, %llu frames differ",
                  (unsigned long long)clean.frames, (unsigned long long)clean.samples,
                  (unsigned long long)clean.state_values, (unsigned long long)clean.differ);
    check(clean.differ == 0 && clean.failed == 0 && clean.frames == 3200, msg);
    std::snprintf(msg, sizeof msg, "the same with bits flipped in one frame of five: %llu frames (%llu rejected by "
                  "both), %llu samples, %llu frames differ in status, samples or state",
                  (unsigned long long)damaged.frames, (unsigned long long)damaged.failed,
                  (unsigned long long)damaged.samples, (unsigned long long)damaged.differ);
    check(damaged.differ == 0 && damaged.frames == 3200, msg);
    engine_modes();
    std::printf("%d checks, %d failed\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
