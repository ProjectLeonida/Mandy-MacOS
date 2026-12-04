#include "xaudio2_engine.h"

#include "kernels.h"
#include "media_common.h"

#include <pthread.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>

namespace rt::xa2 {

using namespace rt::media;
namespace dsp = gta6rt::dsp;

namespace {

constexpr double kBlockMaxStep = 4.0;

std::mutex g_tuning_mu;
bool g_tuning_set = false;
Tuning g_tuning;

dsp::Pcm pcm_of(const SampleFormat& f) {
    if (f.tag == kWaveFormatIeeeFloat) return dsp::Pcm::F32;
    switch (f.container_bits) {
    case 8: return dsp::Pcm::U8;
    case 16: return dsp::Pcm::S16;
    case 24: return dsp::Pcm::S24;
    default: return dsp::Pcm::S32;
    }
}

std::atomic<int> g_mode_override{-1};
std::atomic<bool> g_logged_mode{false}, g_logged_device{false}, g_logged_effects{false}, g_logged_filter{false},
    g_logged_destroy_cb{false}, g_logged_wma{false};

uint64_t self_marker() { return reinterpret_cast<uint64_t>(pthread_self()); }

const char* format_name(uint16_t tag) {
    switch (tag) {
    case kWaveFormatAdpcm: return "ADPCM";
    case kWaveFormatWmaudio2: return "xWMA (WMAUDIO2)";
    case kWaveFormatWmaudio3: return "xWMA (WMAUDIO3)";
    case kWaveFormatXma2: return "XMA2";
    default: return "unknown";
    }
}

uint32_t default_mask(uint32_t channels) {
    switch (channels) {
    case 1: return 0x4;
    case 2: return 0x3;
    case 4: return 0x33;
    case 6: return 0x3F;
    case 8: return 0x63F;
    default: return 0;
    }
}

}  // namespace

Engine::OutputMode default_output_mode() {
    const int o = g_mode_override.load();
    if (o >= 0) return static_cast<Engine::OutputMode>(o);
    const char* v = std::getenv("GTA6RT_XAUDIO2_OUTPUT");
    if (v && std::strcmp(v, "silent") == 0) return Engine::OutputMode::Silent;
    if (v && *v && std::strcmp(v, "coreaudio") != 0)
        MLOG_ONCE(g_logged_mode, WARN, "xaudio2", "GTA6RT_XAUDIO2_OUTPUT=%s not understood; using coreaudio", v);
    return Engine::OutputMode::CoreAudio;
}

void set_output_mode_override(int mode) { g_mode_override.store(mode); }

Tuning default_tuning() {
    {
        std::lock_guard lock(g_tuning_mu);
        if (g_tuning_set) return g_tuning;
    }
    Tuning t;
    t.simd = dsp::env_switch("GTA6RT_AUDIO_SIMD");
    t.block = dsp::env_switch("GTA6RT_AUDIO_BLOCK");
    t.skip = dsp::env_switch("GTA6RT_AUDIO_SKIP");
    t.reuse = dsp::env_switch("GTA6RT_AUDIO_REUSE");
    t.split = dsp::env_switch("GTA6RT_AUDIO_SPLIT");
    t.fixed_src = dsp::env_switch("GTA6RT_AUDIO_FIXED_SRC");
    t.qos = dsp::env_switch("GTA6RT_AUDIO_QOS");
    return t;
}

void set_tuning_override(const Tuning* t) {
    std::lock_guard lock(g_tuning_mu);
    g_tuning_set = t != nullptr;
    if (t) g_tuning = *t;
}

Engine::Engine(uint32_t flags, uint32_t processor, OutputMode mode)
    : tune_(default_tuning()), flags_(flags), mode_(mode) {
    (void)processor;
    if (flags & kXa21024Quantum) quantum_ = 1024;
}

Engine::~Engine() {
    stop_thread();
    std::lock_guard lock(mu_);
    for (Voice* v : voices_) delete v;
    voices_.clear();
    live_.clear();
    master_ = nullptr;
}

bool Engine::on_engine_thread() const { return engine_thread_marker_.load() == self_marker(); }

Voice* Engine::lookup(uint64_t guest_voice) {
    if (!guest_voice) return nullptr;
    Voice* v = reinterpret_cast<GuestVoice*>(guest_voice)->voice;
    std::lock_guard lock(mu_);
    return live_.count(v) ? v : nullptr;
}

void Engine::defer_or_run(uint32_t op, std::function<void()> fn) {
    if (op == kXa2CommitNow) {
        fn();
        return;
    }
    deferred_.push_back({op, std::move(fn)});
}

HRESULT Engine::commit(uint32_t op) {
    std::lock_guard lock(mu_);
    std::vector<Deferred> keep;
    for (auto& d : deferred_) {
        if (op == kXa2CommitAll || d.op == op) d.fn();
        else keep.push_back(std::move(d));
    }
    deferred_.swap(keep);
    return kSOk;
}

void Engine::default_matrix(uint32_t src, uint32_t dst, uint32_t dst_mask, std::vector<float>* m) const {
    m->assign(static_cast<size_t>(src) * dst, 0.0f);
    auto at = [&](uint32_t d, uint32_t s) -> float& { return (*m)[static_cast<size_t>(d) * src + s]; };
    if (src == dst) {
        for (uint32_t i = 0; i < src; ++i) at(i, i) = 1.0f;
        return;
    }
    if (src == 1) {
        if (dst >= 2) {
            at(0, 0) = 1.0f;
            at(1, 0) = 1.0f;
        } else {
            at(0, 0) = 1.0f;
        }
        return;
    }
    if (dst == 1) {
        for (uint32_t s = 0; s < src; ++s) at(0, s) = 1.0f / static_cast<float>(src);
        return;
    }
    if (dst == 2 && src > 2) {
        // Speaker order FL FR FC LFE BL BR (SL SR): fold centre and surrounds into the front pair.
        constexpr float k = 0.70710678f;
        at(0, 0) = 1.0f;
        at(1, 1) = 1.0f;
        if (src > 2) at(0, 2) = at(1, 2) = k;
        for (uint32_t s = 4; s < src; ++s) at((s - 4) % 2, s) = k;
        return;
    }
    (void)dst_mask;
    for (uint32_t i = 0; i < std::min(src, dst); ++i) at(i, i) = 1.0f;
}

HRESULT Engine::build_sends(Voice* v, const XAudio2VoiceSends* sends, std::vector<Send>* out) {
    out->clear();
    const uint32_t src_ch = v->channels;
    if (!sends) {
        if (!master_) return kXAudio2EInvalidCall;
        Send s;
        s.out = master_;
        default_matrix(src_ch, master_->channels, default_mask(master_->channels), &s.matrix);
        out->push_back(std::move(s));
        return kSOk;
    }
    if (sends->SendCount && !sends->pSends) return kEInvalidArg;
    const auto* desc = reinterpret_cast<const XAudio2SendDescriptor*>(sends->pSends);
    uint32_t rate = 0;
    for (uint32_t i = 0; i < sends->SendCount; ++i) {
        XAudio2SendDescriptor d;
        std::memcpy(&d, desc + i, sizeof d);
        Voice* dst = d.pOutputVoice ? reinterpret_cast<GuestVoice*>(d.pOutputVoice)->voice : nullptr;
        if (!dst || !live_.count(dst) || dst == v || dst->kind == Kind::Source) return kEInvalidArg;
        if (v->kind == Kind::Submix && dst->kind == Kind::Submix && dst->stage <= v->stage) return kXAudio2EInvalidCall;
        if (rate && dst->rate != rate) return kXAudio2EInvalidCall;
        rate = dst->rate;
        if (d.Flags & kXa2SendUseFilter) {
            MLOG_ONCE(g_logged_filter, ERROR, "xaudio2",
                      "send filters (XAUDIO2_SEND_USEFILTER) are not implemented: E_NOTIMPL");
            return kENotImpl;
        }
        for (const Send& s : *out)
            if (s.out == dst) return kEInvalidArg;
        Send s;
        s.out = dst;
        s.flags = d.Flags;
        default_matrix(src_ch, dst->channels, default_mask(dst->channels), &s.matrix);
        out->push_back(std::move(s));
    }
    return kSOk;
}

HRESULT Engine::create_mastering(uint32_t channels, uint32_t rate, uint32_t flags, uint64_t device_id,
                                 uint64_t effects, uint32_t category, Voice** out) {
    if (!out) return kEInvalidArg;
    *out = nullptr;
    if (effects && reinterpret_cast<const XAudio2EffectChain*>(effects)->EffectCount) {
        MLOG_ONCE(g_logged_effects, ERROR, "xaudio2", "effect chains (XAPO) are not implemented: E_NOTIMPL");
        return kENotImpl;
    }
    std::lock_guard lock(mu_);
    if (master_) return kXAudio2EInvalidCall;
    if (channels == 0) channels = 2;
    if (rate == 0) rate = 48000;
    if (channels > kXa2MaxAudioChannels || rate < kXa2MinSampleRate || rate > kXa2MaxSampleRate) return kEInvalidArg;
    if (device_id) MLOG_ONCE(g_logged_device, INFO, "xaudio2", "CreateMasteringVoice: device id ignored, default output");
    auto* v = new Voice;
    v->guest.voice = v;
    v->engine = this;
    v->kind = Kind::Master;
    v->creation_flags = flags;
    v->channels = channels;
    v->rate = rate;
    v->channel_volumes.assign(channels, 1.0f);
    (void)category;
    rate_ = rate;
    if (flags_ & kXa21024Quantum) quantum_ = 1024;
    else quantum_ = rate / 100;
    v->mix.assign(static_cast<size_t>(channels) * quantum_, 0.0f);
    master_ = v;
    voices_.push_back(v);
    live_.insert(v);
    out_buffer_.assign(static_cast<size_t>(channels) * quantum_, 0.0f);
    if (mode_ != OutputMode::Manual) start_thread_locked();
    *out = v;
    MLOG(INFO, "xaudio2", "mastering voice: %u ch, %u Hz, quantum %u frames, output %s", channels, rate, quantum_,
         output_ ? output_->name() : "manual");
    if (tune_.block || tune_.simd || tune_.skip || tune_.reuse || tune_.split || tune_.fixed_src || tune_.qos) {
        MLOG(INFO, "xaudio2", "mixer paths: block %d, simd %d (%s), skip %d, reuse %d, split %d, fixed src %d, qos %d",
             tune_.block, tune_.simd, dsp::simd_name(), tune_.skip, tune_.reuse, tune_.split, tune_.fixed_src,
             tune_.qos);
    }
    return kSOk;
}

HRESULT Engine::create_source(const WaveFormatEx* wfx, uint32_t flags, float max_ratio, uint64_t callback,
                              const XAudio2VoiceSends* sends, uint64_t effects, Voice** out) {
    if (!out || !wfx) return kEInvalidArg;
    *out = nullptr;
    WaveFormatEx f;
    std::memcpy(&f, wfx, sizeof f);
    SampleFormat sf;
    sf.channels = f.nChannels;
    sf.rate = f.nSamplesPerSec;
    sf.container_bits = f.wBitsPerSample;
    sf.block_align = f.nBlockAlign;
    uint16_t tag = f.wFormatTag;
    if (tag == kWaveFormatExtensible) {
        if (f.cbSize < 22) return kEInvalidArg;
        WaveFormatExtensible x;
        std::memcpy(&x, wfx, sizeof x);
        sf.channel_mask = x.dwChannelMask;
        if (x.SubFormat == kSubtypePcm) tag = kWaveFormatPcm;
        else if (x.SubFormat == kSubtypeFloat) tag = kWaveFormatIeeeFloat;
        else {
            MLOG(ERROR, "xaudio2", "CreateSourceVoice: WAVE_FORMAT_EXTENSIBLE subformat {%08X-...} not implemented: E_NOTIMPL",
                 x.SubFormat.data1);
            return kENotImpl;
        }
    }
    if (tag != kWaveFormatPcm && tag != kWaveFormatIeeeFloat) {
        MLOG(ERROR, "xaudio2", "CreateSourceVoice: format 0x%04x (%s) not implemented: E_NOTIMPL", tag, format_name(tag));
        return kENotImpl;
    }
    sf.tag = tag;
    const bool bits_ok = tag == kWaveFormatIeeeFloat ? sf.container_bits == 32
                                                      : (sf.container_bits == 8 || sf.container_bits == 16 ||
                                                         sf.container_bits == 24 || sf.container_bits == 32);
    if (!bits_ok || sf.channels == 0 || sf.channels > kXa2MaxAudioChannels || sf.rate < kXa2MinSampleRate ||
        sf.rate > kXa2MaxSampleRate || sf.block_align != sf.channels * (sf.container_bits / 8))
        return kEInvalidArg;
    if (flags & kXa2VoiceUseFilter) {
        MLOG_ONCE(g_logged_filter, ERROR, "xaudio2", "voice filters (XAUDIO2_VOICE_USEFILTER) are not implemented: E_NOTIMPL");
        return kENotImpl;
    }
    if (effects && reinterpret_cast<const XAudio2EffectChain*>(effects)->EffectCount) {
        MLOG_ONCE(g_logged_effects, ERROR, "xaudio2", "effect chains (XAPO) are not implemented: E_NOTIMPL");
        return kENotImpl;
    }
    if (!(flags & kXa2VoiceNoPitch)) {
        if (max_ratio == 0.0f) max_ratio = kXa2DefaultFreqRatio;
        if (!(max_ratio >= kXa2MinFreqRatio && max_ratio <= kXa2MaxFreqRatio)) return kEInvalidArg;
    } else {
        max_ratio = 1.0f;
    }
    std::lock_guard lock(mu_);
    if (!master_) return kXAudio2EInvalidCall;
    auto* v = new Voice;
    v->guest.voice = v;
    v->engine = this;
    v->kind = Kind::Source;
    v->creation_flags = flags;
    v->channels = sf.channels;
    v->rate = sf.rate;
    v->fmt = sf;
    v->max_ratio = max_ratio;
    v->callback = callback;
    v->channel_volumes.assign(v->channels, 1.0f);
    v->cur.assign(v->channels, 0.0f);
    v->nxt.assign(v->channels, 0.0f);
    v->scratch.assign(static_cast<size_t>(v->channels) * quantum_, 0.0f);
    const HRESULT h = build_sends(v, sends, &v->sends);
    if (h < 0) {
        delete v;
        return h;
    }
    voices_.push_back(v);
    live_.insert(v);
    ++created_sources_;
    *out = v;
    return kSOk;
}

HRESULT Engine::create_submix(uint32_t channels, uint32_t rate, uint32_t flags, uint32_t stage,
                              const XAudio2VoiceSends* sends, uint64_t effects, Voice** out) {
    if (!out) return kEInvalidArg;
    *out = nullptr;
    if (effects && reinterpret_cast<const XAudio2EffectChain*>(effects)->EffectCount) {
        MLOG_ONCE(g_logged_effects, ERROR, "xaudio2", "effect chains (XAPO) are not implemented: E_NOTIMPL");
        return kENotImpl;
    }
    if (flags & kXa2VoiceUseFilter) {
        MLOG_ONCE(g_logged_filter, ERROR, "xaudio2", "voice filters (XAUDIO2_VOICE_USEFILTER) are not implemented: E_NOTIMPL");
        return kENotImpl;
    }
    if (channels == 0 || channels > kXa2MaxAudioChannels || rate < kXa2MinSampleRate || rate > kXa2MaxSampleRate)
        return kEInvalidArg;
    std::lock_guard lock(mu_);
    if (!master_) return kXAudio2EInvalidCall;
    if (rate != master_->rate) {
        MLOG(ERROR, "xaudio2",
             "CreateSubmixVoice: input rate %u differs from the mastering rate %u; submix sample-rate conversion is not "
             "implemented: E_NOTIMPL",
             rate, master_->rate);
        return kENotImpl;
    }
    auto* v = new Voice;
    v->guest.voice = v;
    v->engine = this;
    v->kind = Kind::Submix;
    v->creation_flags = flags;
    v->channels = channels;
    v->rate = rate;
    v->stage = stage;
    v->channel_volumes.assign(channels, 1.0f);
    v->mix.assign(static_cast<size_t>(channels) * quantum_, 0.0f);
    const HRESULT h = build_sends(v, sends, &v->sends);
    if (h < 0) {
        delete v;
        return h;
    }
    voices_.push_back(v);
    live_.insert(v);
    stage_dirty_ = true;
    *out = v;
    return kSOk;
}

void Engine::destroy_voice(Voice* v) {
    if (on_engine_thread()) {
        MLOG_ONCE(g_logged_destroy_cb, ERROR, "xaudio2",
                  "DestroyVoice called from an XAudio2 callback (not allowed); the voice is kept");
        return;
    }
    std::unique_lock lock(mu_);
    if (!live_.count(v)) return;
    for (Voice* o : voices_)
        for (const Send& s : o->sends)
            if (s.out == v && o != v) {
                MLOG(ERROR, "xaudio2", "DestroyVoice: another voice still sends to this voice; not destroyed");
                return;
            }
    pass_cv_.wait(lock, [&] { return !in_pass_; });
    live_.erase(v);
    voices_.erase(std::remove(voices_.begin(), voices_.end(), v), voices_.end());
    stage_dirty_ = true;
    const bool was_master = v == master_;
    if (was_master) master_ = nullptr;
    lock.unlock();
    if (was_master) stop_thread();
    delete v;
}

HRESULT Engine::register_callback(uint64_t cb) {
    if (!cb) return kEInvalidArg;
    std::lock_guard lock(mu_);
    if (std::find(engine_callbacks_.begin(), engine_callbacks_.end(), cb) == engine_callbacks_.end())
        engine_callbacks_.push_back(cb);
    return kSOk;
}

void Engine::unregister_callback(uint64_t cb) {
    std::lock_guard lock(mu_);
    engine_callbacks_.erase(std::remove(engine_callbacks_.begin(), engine_callbacks_.end(), cb), engine_callbacks_.end());
}

HRESULT Engine::start_engine() {
    std::lock_guard lock(mu_);
    engine_running_ = true;
    return kSOk;
}

void Engine::stop_engine() {
    std::lock_guard lock(mu_);
    engine_running_ = false;
}

struct VoiceAdded {
    uint64_t fx_frac;
    uint32_t fx_phase, fx_num, fx_den;
    bool fx_live, mix_clean, mix_touched;
};

void Engine::performance(XAudio2PerformanceData* out) {
    std::lock_guard lock(mu_);
    std::memset(out, 0, sizeof *out);
    const uint64_t passes = stats_.passes - stats_query_passes_;
    const uint64_t busy = stats_.pass_ns_total - stats_query_ns_;
    const uint64_t now = now_ns();
    out->AudioCyclesSinceLastQuery = busy;
    out->TotalCyclesSinceLastQuery = stats_query_wall_ ? now - stats_query_wall_ : busy;
    out->MinimumCyclesPerQuantum = passes ? static_cast<uint32_t>(std::min<uint64_t>(stats_.pass_ns_min, UINT32_MAX)) : 0;
    out->MaximumCyclesPerQuantum = static_cast<uint32_t>(std::min<uint64_t>(stats_.pass_ns_max, UINT32_MAX));
    stats_query_passes_ = stats_.passes;
    stats_query_ns_ = stats_.pass_ns_total;
    stats_query_wall_ = now;
    out->CurrentLatencyInSamples = output_ ? output_->latency_frames() + quantum_ : quantum_;
    out->GlitchesSinceEngineStarted = output_ ? output_->glitches() : 0;
    for (Voice* v : voices_) {
        if (v->kind == Kind::Source) {
            ++out->TotalSourceVoiceCount;
            if (v->running) ++out->ActiveSourceVoiceCount;
            if (v->running && (v->rate != rate_ || v->ratio != 1.0f)) ++out->ActiveResamplerCount;
        } else if (v->kind == Kind::Submix) {
            ++out->ActiveSubmixVoiceCount;
        }
        out->ActiveMatrixMixCount += static_cast<uint32_t>(v->sends.size());
        out->MemoryUsageInBytes +=
            static_cast<uint32_t>(sizeof(Voice) - sizeof(VoiceAdded) + v->mix.size() * 4 + v->scratch.size() * 4);
    }
}

void Engine::details(Voice* v, XAudio2VoiceDetails* out) {
    std::lock_guard lock(mu_);
    out->CreationFlags = v->creation_flags;
    out->ActiveFlags = v->creation_flags;
    out->InputChannels = v->channels;
    out->InputSampleRate = v->rate;
}

HRESULT Engine::set_output_voices(Voice* v, const XAudio2VoiceSends* sends) {
    if (v->kind == Kind::Master) return kXAudio2EInvalidCall;
    std::unique_lock lock(mu_);
    std::vector<Send> s;
    const HRESULT h = build_sends(v, sends, &s);
    if (h < 0) return h;
    v->sends.swap(s);
    return kSOk;
}

HRESULT Engine::set_volume(Voice* v, float volume, uint32_t op) {
    if (!(std::fabs(volume) <= kXa2MaxVolumeLevel)) return kEInvalidArg;
    std::lock_guard lock(mu_);
    defer_or_run(op, [v, volume] { v->volume = volume; });
    return kSOk;
}

void Engine::get_volume(Voice* v, float* out) {
    std::lock_guard lock(mu_);
    *out = v->volume;
}

HRESULT Engine::set_channel_volumes(Voice* v, uint32_t count, const float* volumes, uint32_t op) {
    if (!volumes) return kEInvalidArg;
    std::lock_guard lock(mu_);
    if (count != v->channels) return kEInvalidArg;
    std::vector<float> vol(volumes, volumes + count);
    for (float x : vol)
        if (!(std::fabs(x) <= kXa2MaxVolumeLevel)) return kEInvalidArg;
    defer_or_run(op, [v, vol = std::move(vol)] { v->channel_volumes = vol; });
    return kSOk;
}

HRESULT Engine::get_channel_volumes(Voice* v, uint32_t count, float* out) {
    std::lock_guard lock(mu_);
    if (!out || count != v->channels) return kEInvalidArg;
    std::copy(v->channel_volumes.begin(), v->channel_volumes.end(), out);
    return kSOk;
}

HRESULT Engine::set_output_matrix(Voice* v, uint64_t dest, uint32_t src_ch, uint32_t dst_ch, const float* m,
                                  uint32_t op) {
    if (!m) return kEInvalidArg;
    std::lock_guard lock(mu_);
    Send* s = nullptr;
    if (!dest) {
        if (v->sends.size() != 1) return kXAudio2EInvalidCall;
        s = &v->sends[0];
    } else {
        Voice* d = reinterpret_cast<GuestVoice*>(dest)->voice;
        for (Send& x : v->sends)
            if (x.out == d) s = &x;
        if (!s) return kXAudio2EInvalidCall;
    }
    if (src_ch != v->channels || dst_ch != s->out->channels) {
        MLOG(WARN, "xaudio2", "SetOutputMatrix: %ux%u does not match the voices (%ux%u): XAUDIO2_E_INVALID_CALL", src_ch,
             dst_ch, v->channels, s->out->channels);
        return kXAudio2EInvalidCall;
    }
    std::vector<float> mat(m, m + static_cast<size_t>(src_ch) * dst_ch);
    Voice* target = s->out;
    defer_or_run(op, [v, target, mat = std::move(mat)] {
        for (Send& x : v->sends)
            if (x.out == target) x.matrix = mat;
    });
    return kSOk;
}

HRESULT Engine::get_output_matrix(Voice* v, uint64_t dest, uint32_t src_ch, uint32_t dst_ch, float* m) {
    std::lock_guard lock(mu_);
    if (!m) return kEInvalidArg;
    const Send* s = nullptr;
    if (!dest) {
        if (v->sends.size() == 1) s = &v->sends[0];
    } else {
        Voice* d = reinterpret_cast<GuestVoice*>(dest)->voice;
        for (const Send& x : v->sends)
            if (x.out == d) s = &x;
    }
    if (!s || src_ch != v->channels || dst_ch != s->out->channels) return kXAudio2EInvalidCall;
    std::copy(s->matrix.begin(), s->matrix.end(), m);
    return kSOk;
}

HRESULT Engine::start(Voice* v, uint32_t flags, uint32_t op) {
    if (v->kind != Kind::Source) return kXAudio2EInvalidCall;
    if (flags != 0) return kXAudio2EInvalidCall;
    std::lock_guard lock(mu_);
    defer_or_run(op, [v] { v->running = true; });
    return kSOk;
}

HRESULT Engine::stop(Voice* v, uint32_t flags, uint32_t op) {
    if (v->kind != Kind::Source) return kXAudio2EInvalidCall;
    if (flags & ~kXa2PlayTails) return kXAudio2EInvalidCall;
    std::lock_guard lock(mu_);
    defer_or_run(op, [v] { v->running = false; });
    return kSOk;
}

HRESULT Engine::submit(Voice* v, const XAudio2Buffer* buf, const XAudio2BufferWma* wma) {
    if (v->kind != Kind::Source) return kXAudio2EInvalidCall;
    if (!buf) return kEInvalidArg;
    if (wma) {
        MLOG_ONCE(g_logged_wma, ERROR, "xaudio2", "SubmitSourceBuffer with XAUDIO2_BUFFER_WMA is not implemented: E_NOTIMPL");
        return kENotImpl;
    }
    QueuedBuffer q;
    std::memcpy(&q.desc, buf, sizeof q.desc);
    const XAudio2Buffer& b = q.desc;
    const uint32_t align = v->fmt.block_align;
    if (b.Flags & ~kXa2EndOfStream) return kXAudio2EInvalidCall;
    if (b.AudioBytes == 0 || b.AudioBytes > kXa2MaxBufferBytes || b.AudioBytes % align || !b.pAudioData)
        return kXAudio2EInvalidCall;
    const uint32_t frames = b.AudioBytes / align;
    const uint32_t play_begin = b.PlayBegin;
    const uint32_t play_end = b.PlayLength ? b.PlayBegin + b.PlayLength : frames;
    if (play_begin >= frames || play_end > frames || play_end <= play_begin) return kXAudio2EInvalidCall;
    if (b.LoopCount == 0) {
        if (b.LoopBegin || b.LoopLength) return kXAudio2EInvalidCall;
    } else {
        if (b.LoopCount > kXa2MaxLoopCount && b.LoopCount != kXa2LoopInfinite) return kXAudio2EInvalidCall;
        q.loop_begin = b.LoopBegin;
        q.loop_end = b.LoopLength ? b.LoopBegin + b.LoopLength : play_end;
        if (q.loop_begin < play_begin || q.loop_end > play_end || q.loop_end <= q.loop_begin) return kXAudio2EInvalidCall;
        q.loops_left = b.LoopCount;
    }
    q.data = reinterpret_cast<const uint8_t*>(b.pAudioData);
    q.play_end = play_end;
    q.pos = play_begin;
    std::lock_guard lock(mu_);
    if (v->queue.size() >= kXa2MaxQueuedBuffers) return kXAudio2EInvalidCall;
    v->queue.push_back(q);
    return kSOk;
}

HRESULT Engine::flush(Voice* v) {
    if (v->kind != Kind::Source) return kXAudio2EInvalidCall;
    std::lock_guard lock(mu_);
    const size_t keep = (v->running && !v->queue.empty() && v->queue.front().started) ? 1 : 0;
    if (keep == 0) {
        v->deferred_events.insert(v->deferred_events.end(), v->cur_ev.begin(), v->cur_ev.end());
        v->deferred_events.insert(v->deferred_events.end(), v->nxt_ev.begin(), v->nxt_ev.end());
        v->cur_ev.clear();
        v->nxt_ev.clear();
        v->primed = false;
        v->cur_real = v->nxt_real = false;
    }
    for (size_t i = keep; i < v->queue.size(); ++i) {
        v->finished_ctx.push_back(v->queue[i].desc.pContext);
        v->deferred_events.push_back({VoiceEvent::BufferEnd, v->queue[i].desc.pContext});
    }
    v->queue.erase(v->queue.begin() + static_cast<long>(keep), v->queue.end());
    return kSOk;
}

HRESULT Engine::discontinuity(Voice* v) {
    if (v->kind != Kind::Source) return kXAudio2EInvalidCall;
    std::lock_guard lock(mu_);
    if (!v->queue.empty()) v->queue.back().desc.Flags |= kXa2EndOfStream;
    return kSOk;
}

HRESULT Engine::exit_loop(Voice* v, uint32_t op) {
    if (v->kind != Kind::Source) return kXAudio2EInvalidCall;
    std::lock_guard lock(mu_);
    defer_or_run(op, [v] {
        if (!v->queue.empty()) v->queue.front().loops_left = 0;
    });
    return kSOk;
}

void Engine::get_state(Voice* v, XAudio2VoiceState* out, uint32_t flags) {
    std::lock_guard lock(mu_);
    XAudio2VoiceState s{};
    s.BuffersQueued = static_cast<uint32_t>(v->queue.size() + v->finished_ctx.size());
    s.pCurrentBufferContext = !v->finished_ctx.empty() ? v->finished_ctx.front()
                              : v->queue.empty()       ? 0
                                                       : v->queue.front().desc.pContext;
    s.SamplesPlayed = (flags & kXa2VoiceNoSamplesPlayed) ? 0 : v->samples_played;
    std::memcpy(out, &s, sizeof s);
}

HRESULT Engine::set_frequency_ratio(Voice* v, float ratio, uint32_t op) {
    if (v->kind != Kind::Source || (v->creation_flags & kXa2VoiceNoPitch)) return kXAudio2EInvalidCall;
    if (!(ratio >= 0.0f)) return kEInvalidArg;
    const float r = std::clamp(ratio, kXa2MinFreqRatio, v->max_ratio);
    std::lock_guard lock(mu_);
    defer_or_run(op, [v, r] { v->ratio = r; });
    return kSOk;
}

void Engine::get_frequency_ratio(Voice* v, float* out) {
    std::lock_guard lock(mu_);
    *out = v->ratio;
}

HRESULT Engine::set_source_sample_rate(Voice* v, uint32_t rate) {
    if (v->kind != Kind::Source) return kXAudio2EInvalidCall;
    if (rate < kXa2MinSampleRate || rate > kXa2MaxSampleRate) return kEInvalidArg;
    std::lock_guard lock(mu_);
    if (!v->queue.empty() || !v->finished_ctx.empty()) return kXAudio2EInvalidCall;
    v->rate = rate;
    v->fmt.rate = rate;
    return kSOk;
}

HRESULT Engine::get_channel_mask(Voice* v, uint32_t* mask) {
    if (!mask) return kEInvalidArg;
    std::lock_guard lock(mu_);
    *mask = default_mask(v->channels);
    return kSOk;
}

EngineStats Engine::stats() {
    std::lock_guard lock(mu_);
    return stats_;
}

// ---- processing ----

void Engine::finish_buffer(Voice* v, std::vector<Voice::Pending>* attach) {
    const QueuedBuffer b = v->queue.front();
    v->queue.pop_front();
    v->finished_ctx.push_back(b.desc.pContext);
    attach->push_back({VoiceEvent::BufferEnd, b.desc.pContext});
    if (b.desc.Flags & kXa2EndOfStream) attach->push_back({VoiceEvent::StreamEnd, 0});
}

void Engine::release(Voice* v, std::vector<Voice::Pending>* evs, std::vector<VoiceEvent>* out) {
    for (const Voice::Pending& e : *evs) {
        if (e.type == VoiceEvent::BufferEnd && !v->finished_ctx.empty()) v->finished_ctx.pop_front();
        if (e.type == VoiceEvent::StreamEnd) v->samples_played = 0;
        if (v->callback) out->push_back({static_cast<VoiceEvent::Type>(e.type), v->callback, e.context, 0});
    }
    evs->clear();
}

bool Engine::fetch_frame(Voice* v, float* frame, std::vector<Voice::Pending>* attach, std::vector<VoiceEvent>* events) {
    while (!v->queue.empty()) {
        QueuedBuffer& b = v->queue.front();
        if (!b.started) {
            b.started = true;
            if (v->callback) events->push_back({VoiceEvent::BufferStart, v->callback, b.desc.pContext, 0});
        }
        const SampleFormat& f = v->fmt;
        const uint8_t* p = b.data + static_cast<size_t>(b.pos) * f.block_align;
        for (uint32_t c = 0; c < f.channels; ++c) {
            float s;
            if (f.tag == kWaveFormatIeeeFloat) {
                std::memcpy(&s, p + c * 4, 4);
            } else {
                switch (f.container_bits) {
                case 8: s = (static_cast<float>(p[c]) - 128.0f) * (1.0f / 128.0f); break;
                case 16: {
                    int16_t x;
                    std::memcpy(&x, p + c * 2, 2);
                    s = static_cast<float>(x) * (1.0f / 32768.0f);
                    break;
                }
                case 24: {
                    const uint8_t* q = p + c * 3;
                    const int32_t x = static_cast<int32_t>((static_cast<uint32_t>(q[0]) << 8) |
                                                           (static_cast<uint32_t>(q[1]) << 16) |
                                                           (static_cast<uint32_t>(q[2]) << 24)) >>
                                      8;
                    s = static_cast<float>(x) * (1.0f / 8388608.0f);
                    break;
                }
                default: {
                    int32_t x;
                    std::memcpy(&x, p + c * 4, 4);
                    s = static_cast<float>(x) * (1.0f / 2147483648.0f);
                    break;
                }
                }
            }
            frame[c] = s;
        }
        ++b.pos;
        if (b.loops_left > 0 && b.pos == b.loop_end) {
            if (b.loops_left != kXa2LoopInfinite) --b.loops_left;
            b.pos = b.loop_begin;
            attach->push_back({VoiceEvent::LoopEnd, b.desc.pContext});
        } else if (b.pos >= b.play_end) {
            finish_buffer(v, attach);
        }
        return true;
    }
    return false;
}

uint32_t Engine::bytes_required(Voice* v) const {
    const double step = static_cast<double>(v->rate) * v->ratio / rate_;
    const uint64_t need = static_cast<uint64_t>(std::ceil(quantum_ * step + v->frac)) + (v->primed ? 0 : 2);
    uint64_t have = v->primed ? (v->cur_real ? 1 : 0) + (v->nxt_real ? 1 : 0) : 0;
    for (const QueuedBuffer& b : v->queue) {
        if (b.loops_left == kXa2LoopInfinite) return 0;
        have += (b.play_end - b.pos) + static_cast<uint64_t>(b.loops_left) * (b.loop_end - b.loop_begin);
        if (have >= need) return 0;
    }
    return static_cast<uint32_t>((need - have) * v->fmt.block_align);
}

void Engine::render_source(Voice* v, std::vector<VoiceEvent>* events) {
    const uint32_t ch = v->channels;
    float* out = v->scratch.data();
    const double step = static_cast<double>(v->rate) * v->ratio / rate_;
    auto pull_next = [&] {
        v->nxt_real = fetch_frame(v, v->nxt.data(), &v->nxt_ev, events);
        if (!v->nxt_real) std::fill(v->nxt.begin(), v->nxt.end(), 0.0f);
    };
    if (!v->primed) {
        v->cur_real = fetch_frame(v, v->cur.data(), &v->cur_ev, events);
        if (!v->cur_real) std::fill(v->cur.begin(), v->cur.end(), 0.0f);
        pull_next();
        v->primed = v->cur_real;
        v->frac = 0.0;
    }
    for (uint32_t i = 0; i < quantum_; ++i) {
        const float t = static_cast<float>(v->frac);
        for (uint32_t c = 0; c < ch; ++c) out[i * ch + c] = v->cur[c] + (v->nxt[c] - v->cur[c]) * t;
        v->frac += step;
        while (v->frac >= 1.0) {
            v->frac -= 1.0;
            if (v->cur_real) ++v->samples_played;
            release(v, &v->cur_ev, events);
            v->cur.swap(v->nxt);
            v->cur_ev.swap(v->nxt_ev);
            v->cur_real = v->nxt_real;
            pull_next();
        }
    }
    if (!v->cur_real && !v->nxt_real) v->primed = false;
}

void Engine::route(Voice* v, const float* frames) {
    const uint32_t ch = v->channels;
    for (Send& s : v->sends) {
        const uint32_t dch = s.out->channels;
        float* dst = s.out->mix.data();
        for (uint32_t i = 0; i < quantum_; ++i) {
            const float* in = frames + static_cast<size_t>(i) * ch;
            float* o = dst + static_cast<size_t>(i) * dch;
            for (uint32_t d = 0; d < dch; ++d) {
                const float* row = &s.matrix[static_cast<size_t>(d) * ch];
                float acc = 0.0f;
                for (uint32_t c = 0; c < ch; ++c) acc += row[c] * in[c];
                o[d] += acc;
            }
        }
    }
}

void Engine::rebuild_stage_order() {
    stage_order_.clear();
    for (Voice* v : voices_)
        if (v->kind == Kind::Submix) stage_order_.push_back(v);
    std::stable_sort(stage_order_.begin(), stage_order_.end(), [](Voice* a, Voice* b) { return a->stage < b->stage; });
    stage_dirty_ = false;
}

void Engine::push_seg(const uint8_t* data, uint32_t first, uint32_t count) {
    if (segs_.size() > seg_floor_) {
        Seg& b = segs_.back();
        if (b.data == data && (!data || b.first + b.count == first)) {
            b.count += count;
            return;
        }
    }
    segs_.push_back({data, first, count});
}

bool Engine::plan_fetch(Voice* v, std::vector<Voice::Pending>* attach, std::vector<VoiceEvent>* events) {
    if (v->queue.empty()) {
        push_seg(nullptr, 0, 1);
        return false;
    }
    QueuedBuffer& b = v->queue.front();
    if (!b.started) {
        b.started = true;
        if (v->callback) events->push_back({VoiceEvent::BufferStart, v->callback, b.desc.pContext, 0});
    }
    push_seg(b.data, b.pos, 1);
    ++b.pos;
    if (b.loops_left > 0 && b.pos == b.loop_end) {
        if (b.loops_left != kXa2LoopInfinite) --b.loops_left;
        b.pos = b.loop_begin;
        attach->push_back({VoiceEvent::LoopEnd, b.desc.pContext});
    } else if (b.pos >= b.play_end) {
        finish_buffer(v, attach);
    }
    return true;
}

void Engine::plan_release(Voice* v, std::vector<Voice::Pending>* evs, std::vector<VoiceEvent>* out, Item* it) {
    for (const Voice::Pending& e : *evs) {
        if (e.type == VoiceEvent::BufferEnd && v->finished_ctx.size() > it->pops) ++it->pops;
        if (e.type == VoiceEvent::StreamEnd) it->played = 0;
        if (v->callback) out->push_back({static_cast<VoiceEvent::Type>(e.type), v->callback, e.context, 0});
    }
    evs->clear();
}

void Engine::plan_sends(Voice* v, Item* it) {
    it->send_begin = static_cast<uint32_t>(sends_snap_.size());
    for (const Send& s : v->sends) {
        SendSnap ss;
        ss.out = s.out;
        ss.matrix = static_cast<uint32_t>(floats_.size());
        ss.finite = true;
        for (float m : s.matrix) ss.finite = ss.finite && std::isfinite(m);
        floats_.insert(floats_.end(), s.matrix.begin(), s.matrix.end());
        sends_snap_.push_back(ss);
    }
    it->send_end = static_cast<uint32_t>(sends_snap_.size());
}

const Engine::PhaseTable* Engine::phase_table(uint32_t num, uint32_t den) {
    PhaseTable* slot = &tables_[0];
    for (PhaseTable& t : tables_) {
        if (t.num == num && t.den == den) {
            t.used = ++table_clock_;
            return &t;
        }
        if (t.used < slot->used) slot = &t;
    }
    slot->num = num;
    slot->den = den;
    slot->used = ++table_clock_;
    slot->k.resize(den + 1);
    slot->t.resize(den);
    for (uint32_t j = 0; j <= den; ++j) slot->k[j] = static_cast<uint32_t>(static_cast<uint64_t>(j) * num / den);
    for (uint32_t j = 0; j < den; ++j)
        slot->t[j] = static_cast<float>(static_cast<double>((static_cast<uint64_t>(j) * num) % den) / den);
    return slot;
}

void Engine::fixed_setup(Voice* v) {
    const double x = static_cast<double>(v->rate) * v->ratio;
    uint32_t num = 0, den = 0;
    if (x >= 1.0 && x <= 4.0e9 && x == std::floor(x)) {
        const uint64_t n = static_cast<uint64_t>(x);
        const uint64_t g = std::gcd(n, static_cast<uint64_t>(rate_));
        if (rate_ / g > 1 && rate_ / g <= 4096) {
            num = static_cast<uint32_t>(n / g);
            den = static_cast<uint32_t>(rate_ / g);
        }
    }
    if (!v->fx_live) {
        v->fx_live = true;
        v->fx_phase = 0;
        v->fx_frac = static_cast<uint64_t>(std::ldexp(v->frac, 64));
        v->fx_num = v->fx_den = 0;
        if (den && v->frac == 0.0) {
            v->fx_num = num;
            v->fx_den = den;
        }
        return;
    }
    if (v->fx_den && (v->fx_num != num || v->fx_den != den)) {
        const uint64_t r = (static_cast<uint64_t>(v->fx_phase) * v->fx_num) % v->fx_den;
        v->fx_frac = static_cast<uint64_t>((static_cast<unsigned __int128>(r) << 64) / v->fx_den);
        v->fx_num = v->fx_den = 0;
    }
}

uint32_t Engine::phase_fill(const Item& it, bool write, PhaseEnd* end) {
    const uint32_t q = quantum_;
    uint32_t* kk = kk_.data();
    float* tt = tt_.data();
    uint32_t k = 0;
    PhaseEnd e{it.frac, it.fx_frac, it.fx_phase};
    if (!it.fixed) {
        double f = it.frac;
        const double step = it.step;
        for (uint32_t i = 0; i < q; ++i) {
            if (write) {
                tt[i] = static_cast<float>(f);
                kk[i] = k;
            }
            f += step;
            while (f >= 1.0) {
                f -= 1.0;
                ++k;
            }
        }
        e.frac = f;
    } else if (it.fx_den) {
        const PhaseTable* tab = phase_table(it.fx_num, it.fx_den);
        const uint32_t base = tab->k[it.fx_phase];
        uint32_t r = it.fx_phase, wrap = 0;
        for (uint32_t i = 0; i < q; ++i) {
            if (write) {
                kk[i] = wrap + tab->k[r] - base;
                tt[i] = tab->t[r];
            }
            if (++r == it.fx_den) {
                r = 0;
                wrap += it.fx_num;
            }
        }
        k = wrap + tab->k[r] - base;
        e.fx_phase = r;
        e.frac = static_cast<double>((static_cast<uint64_t>(r) * it.fx_num) % it.fx_den) / it.fx_den;
    } else {
        const double whole = std::floor(it.step);
        const uint32_t si = static_cast<uint32_t>(whole);
        const uint64_t sf = static_cast<uint64_t>(std::ldexp(it.step - whole, 64));
        uint64_t f = it.fx_frac;
        for (uint32_t i = 0; i < q; ++i) {
            if (write) {
                kk[i] = k;
                tt[i] = static_cast<float>(static_cast<double>(f >> 11) * 0x1p-53);
            }
            const uint64_t nf = f + sf;
            k += si + (nf < f ? 1u : 0u);
            f = nf;
        }
        e.fx_frac = f;
        e.frac = static_cast<double>(f >> 11) * 0x1p-53;
    }
    if (end) *end = e;
    return k;
}

void Engine::plan_source(Voice* v, std::vector<VoiceEvent>* events, bool phase) {
    Item it{};
    it.v = v;
    it.ch = v->channels;
    it.align = v->fmt.block_align;
    it.pcm = static_cast<uint8_t>(pcm_of(v->fmt));
    it.seg_begin = static_cast<uint32_t>(segs_.size());
    it.seg_end = it.seg_begin;
    seg_floor_ = segs_.size();
    it.gain = static_cast<uint32_t>(floats_.size());
    bool mute = true, tame = true;
    for (uint32_t c = 0; c < it.ch; ++c) {
        const float g = v->volume * v->channel_volumes[c];
        mute = mute && g == 0.0f;
        tame = tame && std::isfinite(g);
        floats_.push_back(g);
    }
    plan_sends(v, &it);
    for (uint32_t s = it.send_begin; s < it.send_end; ++s) tame = tame && sends_snap_[s].finite;
    const double step = static_cast<double>(v->rate) * v->ratio / rate_;
    it.step = step;
    if (!(step <= kBlockMaxStep)) {
        render_source(v, events);
        const uint32_t ch = v->channels;
        for (uint32_t i = 0; i < quantum_; ++i)
            for (uint32_t c = 0; c < ch; ++c) v->scratch[i * ch + c] *= v->volume * v->channel_volumes[c];
        v->fx_live = false;
        it.kind = Item::Scratch;
        it.played = v->samples_played;
        items_.push_back(it);
        return;
    }
    it.kind = Item::Block;
    it.played = v->samples_played;
    it.primed_in = v->primed;
    if (!v->primed) {
        v->cur_real = plan_fetch(v, &v->cur_ev, events);
        v->nxt_real = plan_fetch(v, &v->nxt_ev, events);
        v->primed = v->cur_real;
        v->frac = 0.0;
        v->fx_live = false;
    }
    it.frac = v->frac;
    if (tune_.fixed_src) {
        fixed_setup(v);
        it.fixed = true;
        it.fx_frac = v->fx_frac;
        it.fx_phase = v->fx_phase;
        it.fx_num = v->fx_num;
        it.fx_den = v->fx_den;
        it.unit = !it.fx_den && step == 1.0 && it.fx_frac == 0;
    } else {
        it.unit = step == 1.0 && v->frac == 0.0;
    }
    uint32_t left = quantum_;
    if (!it.unit) {
        PhaseEnd end{};
        left = phase_fill(it, phase, &end);
        v->frac = end.frac;
        v->fx_frac = end.fx_frac;
        v->fx_phase = end.fx_phase;
    }
    it.advances = left;
    while (left) {
        if (v->cur_ev.empty() && v->nxt_ev.empty() && v->queue.empty()) {
            it.played += v->cur_real ? 1 : 0;
            if (left >= 2) it.played += v->nxt_real ? 1 : 0;
            push_seg(nullptr, 0, left);
            v->cur_real = left >= 2 ? false : v->nxt_real;
            v->nxt_real = false;
            break;
        }
        if (v->cur_ev.empty() && v->nxt_ev.empty()) {
            QueuedBuffer& b = v->queue.front();
            if (b.started) {
                uint32_t stop = b.play_end ? b.play_end - 1 : 0;
                if (b.loops_left > 0 && b.loop_end - 1 >= b.pos) stop = std::min(stop, b.loop_end - 1);
                const uint32_t n = stop > b.pos ? std::min(left, stop - b.pos) : 0;
                if (n) {
                    it.played += v->cur_real ? 1 : 0;
                    if (n >= 2) it.played += (v->nxt_real ? 1 : 0) + (n - 2);
                    push_seg(b.data, b.pos, n);
                    b.pos += n;
                    v->cur_real = n >= 2 ? true : v->nxt_real;
                    v->nxt_real = true;
                    left -= n;
                    continue;
                }
            }
        }
        if (v->cur_real) ++it.played;
        plan_release(v, &v->cur_ev, events, &it);
        v->cur_ev.swap(v->nxt_ev);
        v->cur_real = v->nxt_real;
        v->nxt_real = plan_fetch(v, &v->nxt_ev, events);
        --left;
    }
    if (!v->cur_real && !v->nxt_real) v->primed = false;
    it.seg_end = static_cast<uint32_t>(segs_.size());
    if (tune_.skip && tame) {
        bool empty = !it.primed_in;
        for (uint32_t s = it.seg_begin; s < it.seg_end && empty; ++s) empty = segs_[s].data == nullptr;
        it.quiet = empty || (mute && pcm_of(v->fmt) != dsp::Pcm::F32);
    }
    items_.push_back(it);
}

void Engine::plan_mix(Voice* v) {
    Item it{};
    it.v = v;
    it.ch = v->channels;
    it.gain = static_cast<uint32_t>(floats_.size());
    if (v->kind == Kind::Master) {
        it.kind = Item::Master;
        it.volume = v->volume;
        floats_.insert(floats_.end(), v->channel_volumes.begin(), v->channel_volumes.end());
    } else {
        it.kind = Item::Submix;
        for (uint32_t c = 0; c < it.ch; ++c) floats_.push_back(v->volume * v->channel_volumes[c]);
        plan_sends(v, &it);
    }
    items_.push_back(it);
}

void Engine::tail_frames(const Item& it, float* cur, float* nxt) const {
    const Voice* v = it.v;
    const uint32_t ch = it.ch;
    const dsp::Pcm pcm = static_cast<dsp::Pcm>(it.pcm);
    const uint32_t bytes = dsp::pcm_bytes(pcm);
    float old[2][kXa2MaxAudioChannels];
    std::copy(v->cur.begin(), v->cur.end(), old[0]);
    std::copy(v->nxt.begin(), v->nxt.end(), old[1]);
    float* dst[2] = {nxt, cur};
    for (uint32_t back = 0; back < 2; ++back) {
        uint32_t skip = back;
        bool found = false;
        for (uint32_t s = it.seg_end; s-- > it.seg_begin;) {
            const Seg& sg = segs_[s];
            if (skip >= sg.count) {
                skip -= sg.count;
                continue;
            }
            if (!sg.data) {
                std::fill(dst[back], dst[back] + ch, 0.0f);
            } else {
                const uint8_t* p = sg.data + static_cast<size_t>(sg.first + sg.count - 1 - skip) * it.align;
                for (uint32_t c = 0; c < ch; ++c) dsp::pcm_strided(p + c * bytes, pcm, 0, dst[back] + c, 1);
            }
            found = true;
            break;
        }
        if (!found) std::copy(old[1 - skip], old[1 - skip] + ch, dst[back]);
    }
}

void Engine::route_planes(const Item& it, float* const* planes, const bool* fin) {
    const uint32_t q = quantum_;
    const uint32_t ch = it.ch;
    const bool simd = tune_.simd;
    const uint32_t fused_from = ch & ~3u;
    for (uint32_t s = it.send_begin; s < it.send_end; ++s) {
        const SendSnap& ss = sends_snap_[s];
        Voice* dst = ss.out;
        const float* m = floats_.data() + ss.matrix;
        for (uint32_t d = 0; d < dst->channels; ++d) {
            const float* row = m + static_cast<size_t>(d) * ch;
            float* o = dst->mix.data() + static_cast<size_t>(d) * q;
            uint32_t term[kXa2MaxAudioChannels];
            uint32_t n = 0;
            for (uint32_t c = 0; c < ch; ++c)
                if (!(row[c] == 0.0f && fin[c])) term[n++] = c;
            if (!n) continue;
            if (n == 1) {
                dsp::acc1(o, planes[term[0]], row[term[0]], q, simd);
            } else {
                dsp::mul_to(acc_.data(), planes[term[0]], row[term[0]], q, simd);
                for (uint32_t k = 1; k < n; ++k) {
                    if (term[k] >= fused_from) dsp::fma_acc(acc_.data(), planes[term[k]], row[term[k]], q, simd);
                    else dsp::acc1(acc_.data(), planes[term[k]], row[term[k]], q, simd);
                }
                dsp::add_to(o, acc_.data(), q, simd);
            }
            dst->mix_touched = true;
            dst->mix_clean = false;
        }
    }
}

void Engine::render_item(const Item& it, float* out, bool phased) {
    const uint32_t q = quantum_;
    const uint32_t ch = it.ch;
    const bool simd = tune_.simd;
    Voice* v = it.v;
    float* planes[kXa2MaxAudioChannels];
    bool fin[kXa2MaxAudioChannels];
    const float* gain = floats_.data() + it.gain;
    if (it.kind == Item::Master) {
        for (uint32_t c = 0; c < ch; ++c) planes[c] = v->mix.data() + static_cast<size_t>(c) * q;
        dsp::interleave_scaled(out, planes, ch, it.volume, gain, q, simd);
        return;
    }
    if (it.kind == Item::Submix) {
        for (uint32_t c = 0; c < ch; ++c) planes[c] = v->mix.data() + static_cast<size_t>(c) * q;
        if (tune_.skip && !v->mix_touched) {
            bool tame = true;
            for (uint32_t c = 0; c < ch; ++c) tame = tame && std::isfinite(gain[c]);
            for (uint32_t s = it.send_begin; s < it.send_end; ++s) tame = tame && sends_snap_[s].finite;
            if (tame) return;
        }
        for (uint32_t c = 0; c < ch; ++c)
            fin[c] = gain[c] != 1.0f ? dsp::scale_check(planes[c], gain[c], q, simd)
                                     : dsp::all_finite(planes[c], q, simd);
        v->mix_clean = false;
        route_planes(it, planes, fin);
        return;
    }
    if (out_planes_.size() < static_cast<size_t>(ch) * q) out_planes_.resize(static_cast<size_t>(ch) * q);
    if (it.kind == Item::Scratch) {
        for (uint32_t c = 0; c < ch; ++c) planes[c] = out_planes_.data() + static_cast<size_t>(c) * q;
        dsp::deinterleave(v->scratch.data(), ch, planes, q, simd);
        for (uint32_t c = 0; c < ch; ++c) fin[c] = dsp::all_finite(planes[c], q, simd);
        route_planes(it, planes, fin);
        return;
    }
    if (it.quiet) {
        float cur[kXa2MaxAudioChannels], nxt[kXa2MaxAudioChannels];
        tail_frames(it, cur, nxt);
        std::copy(cur, cur + ch, v->cur.begin());
        std::copy(nxt, nxt + ch, v->nxt.begin());
        return;
    }
    const dsp::Pcm pcm = static_cast<dsp::Pcm>(it.pcm);
    const size_t need = static_cast<size_t>(it.advances) + 2;
    if (in_planes_.size() < need * ch) in_planes_.resize(need * ch);
    float* pin[kXa2MaxAudioChannels];
    float* dst[kXa2MaxAudioChannels];
    for (uint32_t c = 0; c < ch; ++c) pin[c] = in_planes_.data() + need * c;
    size_t at = 0;
    if (it.primed_in) {
        for (uint32_t c = 0; c < ch; ++c) {
            pin[c][0] = v->cur[c];
            pin[c][1] = v->nxt[c];
        }
        at = 2;
    }
    for (uint32_t s = it.seg_begin; s < it.seg_end; ++s) {
        const Seg& sg = segs_[s];
        for (uint32_t c = 0; c < ch; ++c) dst[c] = pin[c] + at;
        if (!sg.data) {
            for (uint32_t c = 0; c < ch; ++c) std::fill(dst[c], dst[c] + sg.count, 0.0f);
        } else {
            dsp::pcm_to_planar(sg.data + static_cast<size_t>(sg.first) * it.align, pcm, ch, dst, sg.count, simd);
        }
        at += sg.count;
    }
    for (uint32_t c = 0; c < ch; ++c) {
        v->cur[c] = pin[c][it.advances];
        v->nxt[c] = pin[c][it.advances + 1];
    }
    const bool integer = pcm != dsp::Pcm::F32;
    if (!it.unit && !phased) phase_fill(it, true, nullptr);
    for (uint32_t c = 0; c < ch; ++c) {
        if (it.unit && integer) {
            planes[c] = pin[c];
        } else {
            planes[c] = out_planes_.data() + static_cast<size_t>(c) * q;
            if (it.unit) dsp::lerp_seq(planes[c], pin[c], 0.0f, q, simd);
            else dsp::lerp_gather(planes[c], pin[c], kk_.data(), tt_.data(), q, simd);
        }
        const float g = gain[c];
        if (integer) {
            if (g != 1.0f) dsp::scale(planes[c], g, q, simd);
            fin[c] = true;
        } else {
            fin[c] = g != 1.0f ? dsp::scale_check(planes[c], g, q, simd) : dsp::all_finite(planes[c], q, simd);
        }
    }
    route_planes(it, planes, fin);
}

void Engine::commit_item(const Item& it) {
    if (it.kind != Item::Block) return;
    Voice* v = it.v;
    for (uint32_t i = 0; i < it.pops; ++i) v->finished_ctx.pop_front();
    v->samples_played = it.played;
}

void Engine::run_block(float* out, const std::vector<Active>& active, std::vector<VoiceEvent>* events,
                       std::unique_lock<std::recursive_mutex>& lock) {
    const uint32_t q = quantum_;
    if (stage_dirty_) rebuild_stage_order();
    if (kk_.size() < q) {
        kk_.resize(q);
        tt_.resize(q);
        acc_.resize(q);
    }
    for (Voice* v : voices_) {
        if (v->kind == Kind::Source) continue;
        if (!v->mix_clean) std::fill(v->mix.begin(), v->mix.end(), 0.0f);
        v->mix_clean = true;
        v->mix_touched = false;
    }
    auto reset = [&] {
        items_.clear();
        segs_.clear();
        sends_snap_.clear();
        floats_.clear();
    };
    reset();
    if (tune_.split) {
        for (const Active& a : active)
            if (a.v->running) plan_source(a.v, events, false);
        const size_t sources = items_.size();
        for (Voice* v : stage_order_) plan_mix(v);
        plan_mix(master_);
        lock.unlock();
        for (const Item& it : items_) render_item(it, out, false);
        lock.lock();
        for (size_t i = 0; i < sources; ++i) commit_item(items_[i]);
        return;
    }
    for (const Active& a : active) {
        if (!a.v->running) continue;
        reset();
        plan_source(a.v, events, true);
        render_item(items_.back(), out, true);
        commit_item(items_.back());
    }
    for (Voice* v : stage_order_) {
        reset();
        plan_mix(v);
        render_item(items_.back(), out, true);
    }
    reset();
    plan_mix(master_);
    render_item(items_.back(), out, true);
}

void Engine::run_pass(float* out) {
    const uint64_t t0 = now_ns();
    const bool reuse = tune_.reuse;
    std::vector<uint64_t> own_cbs;
    std::vector<Active> own_active;
    std::vector<std::pair<uint64_t, Voice::Pending>> own_early;
    std::vector<VoiceEvent> own_events;
    std::vector<uint64_t>& engine_cbs = reuse ? pass_cbs_ : own_cbs;
    std::vector<Active>& active = reuse ? pass_active_ : own_active;
    std::vector<std::pair<uint64_t, Voice::Pending>>& early = reuse ? pass_early_ : own_early;
    std::vector<VoiceEvent>& events = reuse ? pass_events_ : own_events;
    {
        std::unique_lock lock(mu_);
        pass_cv_.wait(lock, [&] { return !in_pass_; });
        in_pass_ = true;
        engine_cbs = engine_callbacks_;
        active.clear();
        early.clear();
        events.clear();
        if (engine_running_)
            for (Voice* v : voices_) {
                if (v->kind != Kind::Source) continue;
                for (const auto& e : v->deferred_events) {
                    if (e.type == VoiceEvent::BufferEnd && !v->finished_ctx.empty()) v->finished_ctx.pop_front();
                    if (e.type == VoiceEvent::StreamEnd) v->samples_played = 0;
                    if (v->callback) early.push_back({v->callback, e});
                }
                v->deferred_events.clear();
                if (v->running) active.push_back({v, v->callback, v->callback ? bytes_required(v) : 0});
            }
    }
    uint64_t ncb = 0;
    for (uint64_t cb : engine_cbs) {
        guest_method(cb, 0);
        ++ncb;
    }
    for (const auto& [cb, e] : early) {
        const uint64_t a[1] = {e.context};
        guest_method(cb, static_cast<uint32_t>(e.type), a, e.type == VoiceEvent::StreamEnd ? 0 : 1);
        ++ncb;
    }
    for (const Active& a : active)
        if (a.cb) {
            const uint64_t arg[1] = {a.bytes};
            guest_method(a.cb, 0, arg, 1);
            ++ncb;
        }
    {
        std::unique_lock lock(mu_);
        const uint32_t mch = master_ ? master_->channels : 0;
        if (master_ && engine_running_ && tune_.block) {
            run_block(out, active, &events, lock);
        } else if (master_ && engine_running_) {
            for (Voice* v : voices_)
                if (v->kind != Kind::Source) std::fill(v->mix.begin(), v->mix.end(), 0.0f);
            for (const Active& a : active) {
                Voice* v = a.v;
                if ((!reuse && !live_.count(v)) || !v->running) continue;
                render_source(v, &events);
                const uint32_t ch = v->channels;
                for (uint32_t i = 0; i < quantum_; ++i)
                    for (uint32_t c = 0; c < ch; ++c) v->scratch[i * ch + c] *= v->volume * v->channel_volumes[c];
                route(v, v->scratch.data());
            }
            std::vector<Voice*> own_subs;
            if (reuse) {
                if (stage_dirty_) rebuild_stage_order();
            } else {
                for (Voice* v : voices_)
                    if (v->kind == Kind::Submix) own_subs.push_back(v);
                std::stable_sort(own_subs.begin(), own_subs.end(),
                                 [](Voice* a, Voice* b) { return a->stage < b->stage; });
            }
            const std::vector<Voice*>& subs = reuse ? stage_order_ : own_subs;
            for (Voice* v : subs) {
                const uint32_t ch = v->channels;
                for (uint32_t i = 0; i < quantum_; ++i)
                    for (uint32_t c = 0; c < ch; ++c) v->mix[i * ch + c] *= v->volume * v->channel_volumes[c];
                route(v, v->mix.data());
            }
            for (uint32_t i = 0; i < quantum_; ++i)
                for (uint32_t c = 0; c < mch; ++c)
                    out[i * mch + c] = master_->mix[i * mch + c] * master_->volume * master_->channel_volumes[c];
        } else if (mch) {
            std::fill(out, out + static_cast<size_t>(quantum_) * mch, 0.0f);
        }
    }
    for (const VoiceEvent& e : events) {
        if (e.type == VoiceEvent::StreamEnd) {
            guest_method(e.callback, e.type);
        } else if (e.type == VoiceEvent::VoiceError) {
            const uint64_t a[2] = {e.context, static_cast<uint32_t>(e.error)};
            guest_method(e.callback, e.type, a, 2);
        } else {
            const uint64_t a[1] = {e.context};
            guest_method(e.callback, e.type, a, 1);
        }
        ++ncb;
    }
    for (const Active& a : active)
        if (a.cb) {
            guest_method(a.cb, 1);
            ++ncb;
        }
    for (uint64_t cb : engine_cbs) {
        guest_method(cb, 1);
        ++ncb;
    }
    const uint64_t dt = now_ns() - t0;
    std::lock_guard lock(mu_);
    in_pass_ = false;
    ++stats_.passes;
    stats_.pass_ns_total += dt;
    stats_.pass_ns_max = std::max(stats_.pass_ns_max, dt);
    stats_.pass_ns_min = std::min(stats_.pass_ns_min, dt);
    stats_.callbacks += ncb;
    pass_cv_.notify_all();
}

// ---- engine thread ----

void Engine::start_thread_locked() {
    if (os_thread_ || std_thread_.joinable()) return;
    if (mode_ == OutputMode::CoreAudio) {
        output_ = make_coreaudio_output();
        if (!output_->start(rate_, master_->channels, quantum_)) {
            MLOG(ERROR, "xaudio2", "falling back to silent output");
            output_ = make_silent_output();
            output_->start(rate_, master_->channels, quantum_);
        }
    } else {
        output_ = make_silent_output();
        output_->start(rate_, master_->channels, quantum_);
    }
    thread_stop_.store(false);
    gta6rt_thread_desc d{};
    d.fn = [](void* self) { static_cast<Engine*>(self)->thread_main(); };
    d.arg = this;
    d.name = "xaudio2";
    d.guest = 1;
    if (gta6rt_thread_create(&d, &os_thread_) != GTA6RT_OK) {
        os_thread_ = nullptr;
        std_thread_ = std::thread([this] { thread_main(); });
    }
}

void Engine::stop_thread() {
    thread_stop_.store(true);
    if (output_) output_->stop();
    if (os_thread_) {
        gta6rt_thread_join(os_thread_, GTA6RT_WAIT_INFINITE);
        gta6rt_thread_release(os_thread_);
        os_thread_ = nullptr;
    }
    if (std_thread_.joinable()) std_thread_.join();
    std::lock_guard lock(mu_);
    output_.reset();
}

void Engine::thread_main() {
    engine_thread_marker_.store(self_marker());
    pthread_setname_np("xaudio2");
    if (tune_.qos) {
        const int rc = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        MLOG(INFO, "xaudio2", "engine thread QoS user-interactive: %s", rc == 0 ? "set" : std::strerror(rc));
    }
    std::vector<float> buf;
    while (!thread_stop_.load()) {
        if (!output_->wait_ready()) break;
        uint32_t ch;
        {
            std::lock_guard lock(mu_);
            if (!master_) break;
            ch = master_->channels;
        }
        buf.resize(static_cast<size_t>(ch) * quantum_);
        run_pass(buf.data());
        output_->write(buf.data(), quantum_);
    }
    engine_thread_marker_.store(0);
}

}  // namespace rt::xa2
