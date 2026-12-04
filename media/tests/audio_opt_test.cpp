#include "frame_ring.h"
#include "media_common.h"
#include "media_exports.h"
#include "test_util.h"
#include "xaudio2_engine.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

using namespace rt::media;
using mt::call;
using rt::xa2::Tuning;

namespace {

enum Slot {
    Release = 2, CreateSource = 5, CreateSubmix = 6, CreateMaster = 7,
    SetVolume = 12, SetChannelVolumes = 14, SetOutputMatrix = 16, Destroy = 18,
    Start = 19, Stop = 20, Submit = 21, Flush = 22, Discontinuity = 23, ExitLoop = 24, GetState = 25, SetFreqRatio = 26,
};

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint32_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return static_cast<uint32_t>((z ^ (z >> 31)) >> 16);
    }
    uint32_t below(uint32_t n) { return n ? next() % n : 0; }
    bool chance(uint32_t pct) { return below(100) < pct; }
    float unit() { return static_cast<float>(next() & 0xFFFFFF) / 8388608.0f - 1.0f; }
    template <class T, size_t N>
    T pick(const T (&a)[N]) {
        return a[below(N)];
    }
};

struct Event {
    uint32_t voice;
    int type;
    uint64_t arg;
    uint32_t pass;
    bool operator==(const Event& o) const {
        return voice == o.voice && type == o.type && arg == o.arg && pass == o.pass;
    }
};

struct World;
struct VoiceCb {
    const void* const* vtbl;
    World* w;
    uint32_t voice;
};

struct World {
    uint64_t x = 0, master = 0;
    rt::xa2::Engine* e = nullptr;
    std::vector<uint64_t> subs, voices;
    std::vector<std::unique_ptr<VoiceCb>> cbs;
    std::vector<Event> events;
    std::vector<float> out, all;
    std::vector<uint64_t> states;
    uint32_t pass = 0;
    void log(VoiceCb* cb, int type, uint64_t arg) { events.push_back({cb->voice, type, arg, pass}); }
};

GTA6RT_GUEST_ABI void cb_pass_start(VoiceCb* s, uint32_t bytes) { s->w->log(s, 0, bytes); }
GTA6RT_GUEST_ABI void cb_pass_end(VoiceCb* s) { s->w->log(s, 1, 0); }
GTA6RT_GUEST_ABI void cb_stream_end(VoiceCb* s) { s->w->log(s, 2, 0); }
GTA6RT_GUEST_ABI void cb_buffer_start(VoiceCb* s, uint64_t ctx) { s->w->log(s, 3, ctx); }
GTA6RT_GUEST_ABI void cb_buffer_end(VoiceCb* s, uint64_t ctx) { s->w->log(s, 4, ctx); }
GTA6RT_GUEST_ABI void cb_loop_end(VoiceCb* s, uint64_t ctx) { s->w->log(s, 5, ctx); }
GTA6RT_GUEST_ABI void cb_voice_error(VoiceCb* s, uint64_t ctx, int32_t) { s->w->log(s, 6, ctx); }
const void* const kCbVtbl[] = {
    reinterpret_cast<const void*>(&cb_pass_start),  reinterpret_cast<const void*>(&cb_pass_end),
    reinterpret_cast<const void*>(&cb_stream_end),  reinterpret_cast<const void*>(&cb_buffer_start),
    reinterpret_cast<const void*>(&cb_buffer_end),  reinterpret_cast<const void*>(&cb_loop_end),
    reinterpret_cast<const void*>(&cb_voice_error),
};

struct Format {
    uint16_t tag, bits;
};
const Format kFormats[] = {{kWaveFormatPcm, 8},  {kWaveFormatPcm, 16}, {kWaveFormatPcm, 16}, {kWaveFormatPcm, 24},
                           {kWaveFormatPcm, 32}, {kWaveFormatIeeeFloat, 32}, {kWaveFormatIeeeFloat, 32}};
const uint32_t kRates[] = {8000, 11025, 22050, 24000, 32000, 44100, 44100, 48000, 48000, 48000, 96000, 192000};
const uint16_t kChannels[] = {1, 1, 2, 2, 2, 6};
constexpr uint32_t kPoolFrames = 6000;

float wild_value(Rng& r, bool wild) {
    if (wild && r.chance(12)) {
        const float odd[] = {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                             std::numeric_limits<float>::quiet_NaN(), -0.0f, 1e-42f, 3.0e38f};
        return r.pick(odd);
    }
    const float plain[] = {0.0f, 0.0f, 1.0f, 1.0f, 0.5f, -1.0f, 0.25f};
    return r.chance(60) ? r.pick(plain) : r.unit() * 2.0f;
}

struct Plan {
    uint64_t seed;
    bool wild;
    bool steady;
    uint32_t passes;
};

struct VoiceInfo {
    Format fmt;
    uint16_t ch;
    uint32_t rate, sends;
    float max_ratio;
    bool pitch;
    uint64_t dest[2];
    uint32_t dest_ch[2];
    std::vector<uint8_t> pool;
};

void fill_pool(Rng& r, VoiceInfo* v, bool wild) {
    const uint32_t bytes = v->fmt.bits / 8;
    v->pool.resize(static_cast<size_t>(kPoolFrames) * v->ch * bytes);
    if (v->fmt.tag == kWaveFormatIeeeFloat) {
        for (size_t i = 0; i < static_cast<size_t>(kPoolFrames) * v->ch; ++i) {
            float f = r.unit();
            if (r.chance(4)) f = 0.0f;
            if (wild && r.chance(1)) f = wild_value(r, true);
            std::memcpy(&v->pool[i * 4], &f, 4);
        }
    } else {
        for (uint8_t& b : v->pool) b = static_cast<uint8_t>(r.next());
        if (r.chance(30)) std::memset(v->pool.data(), bytes == 1 ? 0x80 : 0, v->pool.size() / 3);
    }
}

void run_world(World& w, const Tuning& tune, const Plan& plan) {
    rt::xa2::set_tuning_override(&tune);
    Rng r(plan.seed);
    const uint32_t mch = r.pick(kChannels);
    const uint32_t rate = r.chance(25) ? 44100 : 48000;
    const uint32_t flags = 0x400 | (r.chance(20) ? kXa21024Quantum : 0);
    CHECK_HR(XAudio2Create(&w.x, flags, 1), kSOk);
    w.e = rt::xa2::engine_of(w.x);
    CHECK_HR((call<int32_t>(w.x, CreateMaster, &w.master, mch, rate, 0u, static_cast<const char16_t*>(nullptr),
                            static_cast<const void*>(nullptr), 6u)),
             kSOk);
    w.out.assign(static_cast<size_t>(w.e->master_channels()) * w.e->quantum(), 0.0f);

    const uint32_t nsubs = plan.steady ? 0 : r.below(3);
    std::vector<uint32_t> sub_ch;
    for (uint32_t i = 0; i < nsubs; ++i) {
        uint64_t sub = 0;
        const uint32_t ch = r.pick(kChannels);
        CHECK_HR((call<int32_t>(w.x, CreateSubmix, &sub, ch, rate, 0u, 2u - i, static_cast<void*>(nullptr),
                                static_cast<void*>(nullptr))),
                 kSOk);
        w.subs.push_back(sub);
        sub_ch.push_back(ch);
    }
    if (nsubs == 2 && r.chance(60)) {
        XAudio2SendDescriptor sd{0, w.subs[0]};
        XAudio2VoiceSends sends{1, reinterpret_cast<uint64_t>(&sd)};
        CHECK_HR(call<int32_t>(w.subs[1], 1, &sends), kSOk);
    }

    const uint32_t nvoices = 1 + r.below(plan.steady ? 3 : 6);
    std::vector<VoiceInfo> info(nvoices);
    uint64_t ctx = 1;
    for (uint32_t i = 0; i < nvoices; ++i) {
        VoiceInfo& vi = info[i];
        vi.fmt = r.pick(kFormats);
        vi.ch = r.pick(kChannels);
        vi.rate = r.pick(kRates);
        vi.pitch = !r.chance(20);
        vi.max_ratio = vi.pitch ? (r.chance(25) ? 8.0f : 2.0f) : 1.0f;
        if (plan.steady) {
            vi.max_ratio = 2.0f;
            vi.pitch = true;
        }
        fill_pool(r, &vi, plan.wild);
        WaveFormatEx f{};
        f.wFormatTag = vi.fmt.tag;
        f.nChannels = vi.ch;
        f.nSamplesPerSec = vi.rate;
        f.wBitsPerSample = vi.fmt.bits;
        f.nBlockAlign = static_cast<uint16_t>(vi.ch * vi.fmt.bits / 8);
        f.nAvgBytesPerSec = vi.rate * f.nBlockAlign;
        VoiceCb* cb = nullptr;
        if (r.chance(55)) {
            w.cbs.push_back(std::make_unique<VoiceCb>(VoiceCb{kCbVtbl, &w, i}));
            cb = w.cbs.back().get();
        }
        XAudio2SendDescriptor sd[2];
        XAudio2VoiceSends sends{0, reinterpret_cast<uint64_t>(sd)};
        const uint32_t route = nsubs ? r.below(4) : 0;
        vi.sends = 1;
        vi.dest[0] = w.master;
        vi.dest_ch[0] = mch;
        if (route == 1 || route == 2) {
            const uint32_t s = r.below(nsubs);
            sd[0] = {0, w.subs[s]};
            vi.dest[0] = w.subs[s];
            vi.dest_ch[0] = sub_ch[s];
            sends.SendCount = 1;
            if (route == 2) {
                sd[1] = {0, w.master};
                vi.dest[1] = w.master;
                vi.dest_ch[1] = mch;
                sends.SendCount = 2;
                vi.sends = 2;
            }
        }
        uint64_t v = 0;
        CHECK_HR((call<int32_t>(w.x, CreateSource, &v, &f, vi.pitch ? 0u : kXa2VoiceNoPitch, vi.max_ratio, cb,
                                sends.SendCount ? &sends : nullptr, static_cast<const void*>(nullptr))),
                 kSOk);
        w.voices.push_back(v);
    }

    auto submit = [&](uint32_t i, bool forever) {
        VoiceInfo& vi = info[i];
        const uint32_t align = vi.ch * vi.fmt.bits / 8;
        const uint32_t frames = forever ? kPoolFrames : 1 + r.below(r.chance(30) ? 40 : 4000);
        const uint32_t first = r.below(kPoolFrames - frames + 1);
        XAudio2Buffer b{};
        b.AudioBytes = frames * align;
        b.pAudioData = reinterpret_cast<uint64_t>(vi.pool.data() + static_cast<size_t>(first) * align);
        b.pContext = ctx++;
        if (forever) {
            b.LoopCount = kXa2LoopInfinite;
        } else {
            if (r.chance(20)) b.Flags = kXa2EndOfStream;
            if (r.chance(20)) {
                b.PlayBegin = r.below(frames);
                b.PlayLength = r.chance(50) ? 0 : 1 + r.below(frames - b.PlayBegin);
            }
            if (r.chance(18)) {
                const uint32_t begin = b.PlayBegin;
                const uint32_t end = b.PlayLength ? b.PlayBegin + b.PlayLength : frames;
                b.LoopBegin = begin + r.below(end - begin);
                b.LoopLength = r.chance(40) ? 0 : 1 + r.below(end - b.LoopBegin);
                b.LoopCount = r.chance(15) ? kXa2LoopInfinite : 1 + r.below(3);
            }
        }
        call<int32_t>(w.voices[i], Submit, &b, static_cast<const void*>(nullptr));
    };
    const float ratios[] = {1.0f, 1.0f, 0.5f, 2.0f, 0.75f, 1.5f, 44100.0f / 48000.0f, 4.0f, 8.0f};
    auto retune = [&](uint32_t i) {
        const float ratio = r.chance(50) ? r.pick(ratios) : 0.01f + (r.unit() + 1.0f) * 0.5f * info[i].max_ratio;
        call<int32_t>(w.voices[i], SetFreqRatio, ratio, 0u);
    };

    for (uint32_t i = 0; i < nvoices; ++i) {
        if (plan.steady) {
            submit(i, true);
            if (r.chance(60)) retune(i);
            call<int32_t>(w.voices[i], Start, 0u, 0u);
            continue;
        }
        for (uint32_t k = r.below(4); k; --k) submit(i, false);
        if (r.chance(85)) call<int32_t>(w.voices[i], Start, 0u, 0u);
    }

    float m[64 * 6];
    for (uint32_t p = 0; p < plan.passes; ++p) {
        for (uint32_t ops = plan.steady ? (r.chance(10) ? 1 : 0) : r.below(4); ops; --ops) {
            const uint32_t i = r.below(nvoices);
            const VoiceInfo& vi = info[i];
            const uint64_t v = w.voices[i];
            if (plan.steady) {
                retune(i);
                continue;
            }
            const uint32_t kind = r.below(100);
            if (kind < 34) {
                submit(i, false);
            } else if (kind < 44) {
                call<int32_t>(v, SetVolume, wild_value(r, plan.wild), 0u);
            } else if (kind < 50) {
                for (uint32_t c = 0; c < vi.ch; ++c) m[c] = wild_value(r, plan.wild);
                call<int32_t>(v, SetChannelVolumes, static_cast<uint32_t>(vi.ch), m, 0u);
            } else if (kind < 62) {
                const uint32_t s = r.below(vi.sends);
                for (uint32_t k = 0; k < vi.dest_ch[s] * vi.ch; ++k) m[k] = wild_value(r, plan.wild);
                call<int32_t>(v, SetOutputMatrix, vi.dest[s], static_cast<uint32_t>(vi.ch), vi.dest_ch[s], m, 0u);
            } else if (kind < 72) {
                retune(i);
            } else if (kind < 78) {
                call<int32_t>(v, Stop, 0u, 0u);
            } else if (kind < 86) {
                call<int32_t>(v, Start, 0u, 0u);
            } else if (kind < 90) {
                call<int32_t>(v, Flush);
            } else if (kind < 94) {
                call<int32_t>(v, ExitLoop, 0u);
            } else if (kind < 97) {
                call<int32_t>(v, Discontinuity);
            } else if (nsubs && r.chance(50)) {
                call<int32_t>(w.subs[r.below(nsubs)], SetVolume, wild_value(r, plan.wild), 0u);
            } else {
                call<int32_t>(w.master, SetVolume, wild_value(r, false), 0u);
            }
        }
        ++w.pass;
        w.e->run_pass(w.out.data());
        w.all.insert(w.all.end(), w.out.begin(), w.out.end());
        for (uint64_t v : w.voices) {
            XAudio2VoiceState s{};
            call<void>(v, GetState, &s, 0u);
            w.states.push_back(s.pCurrentBufferContext);
            w.states.push_back(s.BuffersQueued);
            w.states.push_back(s.SamplesPlayed);
        }
    }
    for (uint64_t v : w.voices) call<void>(v, Destroy);
    for (size_t i = w.subs.size(); i--;) call<void>(w.subs[i], Destroy);
    call<void>(w.master, Destroy);
    CHECK(call<uint32_t>(w.x, Release) == 0);
    rt::xa2::set_tuning_override(nullptr);
}

struct Tally {
    uint64_t samples = 0, differing = 0, nan_pairs = 0, events = 0, event_diffs = 0, state_diffs = 0;
    double worst = 0.0;
};

void compare(const World& a, const World& b, Tally* t) {
    if (a.all.size() != b.all.size()) {
        ++t->differing;
        return;
    }
    for (size_t i = 0; i < a.all.size(); ++i) {
        const float x = a.all[i], y = b.all[i];
        ++t->samples;
        if (std::isnan(x) && std::isnan(y)) {
            ++t->nan_pairs;
            continue;
        }
        if (std::memcmp(&x, &y, 4) != 0) {
            ++t->differing;
            const double d = std::fabs(static_cast<double>(x) - y);
            if (!(d <= t->worst)) t->worst = d;
        }
    }
    t->events += a.events.size();
    if (!(a.events == b.events)) ++t->event_diffs;
    if (a.states != b.states) ++t->state_diffs;
}

struct Mode {
    const char* name;
    Tuning tune;
};

Tuning tuning(bool simd, bool block, bool skip, bool reuse, bool split, bool fixed_src) {
    Tuning t;
    t.simd = simd;
    t.block = block;
    t.skip = skip;
    t.reuse = reuse;
    t.split = split;
    t.fixed_src = fixed_src;
    t.qos = false;
    return t;
}

void test_exact_paths() {
    const Tuning legacy = tuning(false, false, false, false, false, false);
    const Mode modes[] = {
        {"GTA6RT_AUDIO_REUSE", tuning(false, false, false, true, false, false)},
        {"GTA6RT_AUDIO_BLOCK", tuning(false, true, false, false, false, false)},
        {"GTA6RT_AUDIO_BLOCK+SIMD", tuning(true, true, false, false, false, false)},
        {"GTA6RT_AUDIO_BLOCK+SIMD+SKIP", tuning(true, true, true, false, false, false)},
        {"GTA6RT_AUDIO_BLOCK+SKIP (scalar)", tuning(false, true, true, true, false, false)},
        {"BLOCK+SIMD+SKIP+REUSE", tuning(true, true, true, true, false, false)},
        {"BLOCK+SIMD+SKIP+REUSE+SPLIT", tuning(true, true, true, true, true, false)},
    };
    constexpr uint32_t kScenarios = 240;
    Tally tally[std::size(modes)];
    for (uint32_t s = 0; s < kScenarios; ++s) {
        const Plan plan{1000 + s, s % 2 == 1, false, 70};
        World base;
        run_world(base, legacy, plan);
        for (size_t m = 0; m < std::size(modes); ++m) {
            World w;
            run_world(w, modes[m].tune, plan);
            compare(base, w, &tally[m]);
        }
    }
    for (size_t m = 0; m < std::size(modes); ++m) {
        const Tally& t = tally[m];
        std::printf("exact  %-34s %u scenarios, %llu samples (%llu NaN pairs), %llu callbacks: %llu samples differ, "
                    "%llu callback logs differ, %llu state logs differ\n",
                    modes[m].name, kScenarios, static_cast<unsigned long long>(t.samples),
                    static_cast<unsigned long long>(t.nan_pairs), static_cast<unsigned long long>(t.events),
                    static_cast<unsigned long long>(t.differing), static_cast<unsigned long long>(t.event_diffs),
                    static_cast<unsigned long long>(t.state_diffs));
        CHECK(t.samples > 1000000);
        CHECK(t.differing == 0);
        CHECK(t.event_diffs == 0);
        CHECK(t.state_diffs == 0);
    }
}

void test_fixed_src() {
    const Tuning legacy = tuning(false, false, false, false, false, false);
    const Tuning fixed = tuning(true, true, true, true, false, true);
    Tally t;
    constexpr uint32_t kScenarios = 80;
    for (uint32_t s = 0; s < kScenarios; ++s) {
        const Plan plan{5000 + s, false, true, 400};
        World a, b;
        run_world(a, legacy, plan);
        run_world(b, fixed, plan);
        compare(a, b, &t);
    }
    std::printf("bound  GTA6RT_AUDIO_FIXED_SRC             %u scenarios, %llu samples: %llu differ, worst |a-b| %.3g "
                "(bound 4e-6)\n",
                kScenarios, static_cast<unsigned long long>(t.samples), static_cast<unsigned long long>(t.differing),
                t.worst);
    CHECK(t.samples > 1000000);
    CHECK(t.nan_pairs == 0);
    CHECK(t.worst <= 4e-6);
}

void test_ring() {
    Rng r(77);
    uint64_t compared = 0, differing = 0;
    for (uint32_t round = 0; round < 40; ++round) {
        const uint32_t ch = 1 + r.below(8), frames = 64 + r.below(4000);
        rt::xa2::FrameRing a, b;
        a.reset(frames, ch);
        b.reset(frames, ch);
        std::vector<float> in(static_cast<size_t>(frames) * ch), oa(in.size()), ob(in.size());
        for (uint32_t step = 0; step < 400; ++step) {
            const uint32_t room = frames - static_cast<uint32_t>(a.fill());
            const uint32_t n = r.below(room + 1);
            for (size_t i = 0; i < static_cast<size_t>(n) * ch; ++i) in[i] = r.unit();
            a.push(in.data(), n, false);
            b.push(in.data(), n, true);
            const uint32_t want = r.below(frames + 1);
            const uint32_t ta = a.pop(oa.data(), want, false);
            const uint32_t tb = b.pop(ob.data(), want, true);
            compared += static_cast<uint64_t>(want) * ch;
            if (ta != tb || a.fill() != b.fill() ||
                std::memcmp(oa.data(), ob.data(), static_cast<size_t>(want) * ch * sizeof(float)) != 0)
                ++differing;
        }
        b.arm();
        CHECK(b.take_waiter());
        CHECK(!b.take_waiter());
    }
    std::printf("exact  GTA6RT_AUDIO_RING                  %llu samples through both rings, %llu steps differ\n",
                static_cast<unsigned long long>(compared), static_cast<unsigned long long>(differing));
    CHECK(compared > 1000000);
    CHECK(differing == 0);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    set_guest_invoker(&direct_guest_invoker);
    rt::xa2::set_output_mode_override(static_cast<int>(rt::xa2::Engine::OutputMode::Manual));
    test_exact_paths();
    test_fixed_src();
    test_ring();
    return mt::finish("media_audio_opt_test");
}
