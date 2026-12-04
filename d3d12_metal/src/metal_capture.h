#pragma once

// Opt-in captures of the inputs translated shaders really read, for the offline probes (all OFF by default; formats
// and recipe: spike r17-capture STATUS.md):
//   GTA6RT_METAL_MS_CAPTURE=<dir> and GTA6RT_METAL_MS_CAPTURE_LIST=<file, one mesh stage name a line>: the first
//     GTA6RT_METAL_MS_CAPTURE_MAX (2) draws of each listed mesh pipeline, 3 s apart, from GTA6RT_METAL_MS_CAPTURE_AFTER_S,
//     as <dir>/<name>_<n>.mscap and .tex, copied on the GPU right before the draw and written once it completed.
//     GTA6RT_METAL_MS_CAPTURE_TEX=0: no textures.
//   GTA6RT_METAL_CS_CAPTURE_TEX=1 (with GTA6RT_METAL_CS_CAPTURE): each .cap gets a .tex of the textures its tables name.
//   GTA6RT_METAL_CAPTURE_TOTAL_MB (512) caps everything these write, GTA6RT_METAL_CAPTURE_TEX_MAX_MB (16) each texture
//   (a larger one is listed as skipped), GTA6RT_METAL_CAPTURE_TEX_PER_MB (64) the textures of one capture (the largest
//   are skipped first and listed), GTA6RT_METAL_CAPTURE_INFLIGHT_MB (768) what captures not yet written may hold.
//   GTA6RT_METAL_CAPTURE_GIVEUP_S (15): a capture whose command buffer has not completed by then is given up loudly
//   and its bytes leave the in-flight count. GTA6RT_METAL_CAPTURE_LIVE_S (2, 0: off): no capture is taken unless the
//   layer presented within that many seconds (none while the world is stalled).

#include "gfx10_descriptors.h"

#include <gta6rt_metal/gpu.h>
#include <gta6rt_metal/metal_backend.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace leonida::capture {

namespace cgpu = gta6rt::gpu;
using Key = std::array<std::uint32_t, 8>;

inline std::uint64_t env_mb(const char* name, std::uint64_t fallback) {
    const char* v = std::getenv(name);
    return (v && *v ? std::strtoull(v, nullptr, 10) : fallback) << 20;
}
inline bool env_on(const char* name, bool fallback) {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    return *v != '0';
}

enum class TexStatus : std::uint32_t {
    captured = 0,
    too_big = 1,
    unbound = 2,
    multisampled = 3,
    stencil_view = 4,
    budget = 5,
    no_buffer = 6,
    unsupported_format = 7,
    no_layout = 8,
    capture_cap = 9,
};
inline const char* tex_status_name(TexStatus s) {
    static const char* const names[] = {"captured", "too_big", "unbound", "multisampled", "stencil_view",
                                        "budget", "no_buffer", "unsupported_format", "no_layout", "capture_cap"};
    return std::uint32_t(s) < 10 ? names[std::uint32_t(s)] : "?";
}

struct ImageView {
    std::shared_ptr<cgpu::Texture> sampled, storage;
    std::uint32_t index = 0, dimension = 0, sampled_class = 0;
    std::uint64_t address = 0;
};
struct BindlessInfo {
    std::uint64_t generation = 0;
    std::uint32_t table_kind = 0;  // 0 hash table, 1 slots
    std::uint32_t hash_kind = 0;   // 0 fnv1a, 1 fnv1a_fmix32
};
// For each key, what the layer binds for it (no texture: it reads the fallback).
using Resolver = std::function<void(const std::vector<Key>& keys, std::vector<ImageView>& out)>;
using InfoFn = std::function<BindlessInfo()>;

struct Hooks {
    std::mutex mutex;
    Resolver resolve;
    InfoFn info;
};
inline Hooks& hooks() {
    static Hooks h;
    return h;
}
inline void install(Resolver resolve, InfoFn info) {
    std::lock_guard lock(hooks().mutex);
    hooks().resolve = std::move(resolve);
    hooks().info = std::move(info);
}

struct Budget {
    std::atomic<std::uint64_t> written{0}, inflight{0};
    std::atomic<std::uint64_t> finished{0};  // captures whose files are closed
    std::atomic<bool> told_full{false};
};
inline Budget& budget() {
    static Budget b;
    return b;
}
inline std::uint64_t total_cap() {
    static const std::uint64_t c = env_mb("GTA6RT_METAL_CAPTURE_TOTAL_MB", 512);
    return c;
}
inline std::uint64_t inflight_cap() {
    static const std::uint64_t c = env_mb("GTA6RT_METAL_CAPTURE_INFLIGHT_MB", 768);
    return c;
}
inline std::uint64_t texture_cap() {
    static const std::uint64_t c = env_mb("GTA6RT_METAL_CAPTURE_TEX_MAX_MB", 16);
    return c;
}
inline bool take(std::atomic<std::uint64_t>& used, std::uint64_t cap, std::uint64_t n) {
    std::uint64_t cur = used.load();
    do {
        if (cur + n > cap) return false;
    } while (!used.compare_exchange_weak(cur, cur + n));
    return true;
}
inline bool reserve(std::uint64_t n) {
    if (take(budget().written, total_cap(), n)) return true;
    if (!budget().told_full.exchange(true))
        std::fprintf(stderr, "[rt] d3d12-metal: capture: GTA6RT_METAL_CAPTURE_TOTAL_MB (%llu MiB) reached; later "
                             "captures and textures are skipped\n",
                     static_cast<unsigned long long>(total_cap() >> 20));
    return false;
}
inline void unreserve(std::uint64_t n) { budget().written.fetch_sub(n); }
inline bool enter_flight(std::uint64_t n) { return take(budget().inflight, inflight_cap(), n); }
inline void leave_flight(std::uint64_t n) { budget().inflight.fetch_sub(n); }
inline bool room() { return budget().written.load() + (1u << 20) < total_cap() && budget().inflight.load() < inflight_cap(); }
inline std::uint64_t per_capture_tex_cap() {
    static const std::uint64_t c = env_mb("GTA6RT_METAL_CAPTURE_TEX_PER_MB", 64);
    return c;
}
inline double env_seconds(const char* name, double fallback) {
    const char* v = std::getenv(name);
    return v && *v ? std::atof(v) : fallback;
}
inline double seconds_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

// ---- captures in flight ----

// One capture from encode until its files are written. Its bytes stay in the in-flight count until then, or until
// GTA6RT_METAL_CAPTURE_GIVEUP_S pass without its command buffer completing: the watchdog then gives it up (loud line,
// bytes released); a completion after that still writes the files.
enum class Stage : int { encoded, submitted, completed, gave_up, dropped };
struct Flight {
    std::string what;
    std::uint64_t bytes = 0;
    std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
    std::atomic<Stage> stage{Stage::encoded};
};
inline double giveup_s() {
    static const double s = std::max(0.5, env_seconds("GTA6RT_METAL_CAPTURE_GIVEUP_S", 15.0));
    return s;
}
struct Flights {
    std::mutex mutex;
    std::vector<std::shared_ptr<Flight>> live;
    bool watching = false;
    std::atomic<std::uint64_t> gave_up{0}, late{0};
};
inline Flights& flights() {
    static Flights* f = new Flights;  // detached writers may outlive static destruction
    return *f;
}
inline void reap() {
    Flights& fl = flights();
    std::vector<std::pair<std::shared_ptr<Flight>, Stage>> given;
    {
        std::lock_guard lock(fl.mutex);
        std::erase_if(fl.live, [&](const std::shared_ptr<Flight>& f) {
            Stage s = f->stage.load();
            if (s != Stage::encoded && s != Stage::submitted) return true;
            if (seconds_since(f->since) < giveup_s() || !f->stage.compare_exchange_strong(s, Stage::gave_up)) return false;
            given.emplace_back(f, s);
            return true;
        });
    }
    for (const auto& [f, was] : given) {
        leave_flight(f->bytes);
        fl.gave_up.fetch_add(1);
        std::fprintf(stderr,
                     "[rt] d3d12-metal: capture %s GAVE UP after %.1f s: %s; its %.1f MiB leave "
                     "GTA6RT_METAL_CAPTURE_INFLIGHT_MB (%llu given up so far; files are still written if it completes)\n",
                     f->what.c_str(), seconds_since(f->since),
                     was == Stage::encoded ? "encoded but never submitted (the execute holding it did not reach its queue)"
                                           : "submitted, but its command buffer has not completed",
                     double(f->bytes) / 1048576.0, static_cast<unsigned long long>(fl.gave_up.load()));
    }
}
inline std::shared_ptr<Flight> track(std::string what, std::uint64_t bytes) {
    auto f = std::make_shared<Flight>();
    f->what = std::move(what);
    f->bytes = bytes;
    Flights& fl = flights();
    std::lock_guard lock(fl.mutex);
    fl.live.push_back(f);
    if (!fl.watching) {
        fl.watching = true;
        std::thread([] {
            for (;;) {
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
                reap();
                Flights& w = flights();
                std::lock_guard l(w.mutex);
                if (w.live.empty()) {
                    w.watching = false;
                    return;
                }
            }
        }).detach();
    }
    return f;
}
// The command buffer completed (done) or never will (!done). False when the capture had been given up: its bytes
// already left the in-flight count.
inline bool settle(const std::shared_ptr<Flight>& f, bool done) {
    if (!f) return true;
    Stage s = f->stage.load();
    while (s == Stage::encoded || s == Stage::submitted)
        if (f->stage.compare_exchange_weak(s, done ? Stage::completed : Stage::dropped)) return true;
    if (done) flights().late.fetch_add(1);
    return false;
}

// Work recorded by this thread's replays that must wait for its command buffer: run(true) once it completed, run(false)
// when it never will (the submission failed). MetalQueue::execute_now hands them to the queue's progress fence.
using Completion = std::function<void(bool)>;
inline std::vector<Completion>& completions() {
    thread_local std::vector<Completion> pending;
    return pending;
}
inline std::vector<std::shared_ptr<Flight>>& pending_flights() {
    thread_local std::vector<std::shared_ptr<Flight>> pending;
    return pending;
}
inline void after_gpu(Completion f, std::shared_ptr<Flight> flight = nullptr) {
    completions().push_back(std::move(f));
    if (flight) pending_flights().push_back(std::move(flight));
}
inline void drop_completions() {
    pending_flights().clear();
    if (completions().empty()) return;
    std::vector<Completion> stale;
    stale.swap(completions());
    for (Completion& f : stale) f(false);
}
inline std::vector<Completion> take_completions() {
    for (const std::shared_ptr<Flight>& f : pending_flights()) {
        Stage s = Stage::encoded;
        f->stage.compare_exchange_strong(s, Stage::submitted);
    }
    pending_flights().clear();
    std::vector<Completion> out;
    out.swap(completions());
    return out;
}

// GTA6RT_METAL_CAPTURE_LIVE_S: has the layer presented in that many seconds? `presents` is its present counter.
inline bool frames_flowing(std::uint64_t presents) {
    static const double live = env_seconds("GTA6RT_METAL_CAPTURE_LIVE_S", 2.0);
    if (live <= 0) return true;
    using clock = std::chrono::steady_clock;
    static std::atomic<std::uint64_t> seen{~0ull};
    static std::atomic<std::int64_t> changed{std::numeric_limits<std::int64_t>::min() / 2};
    const std::int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(clock::now().time_since_epoch()).count();
    const std::uint64_t prev = seen.exchange(presents);
    if (prev != ~0ull && prev != presents) changed.store(now);
    if (double(now - changed.load()) < live * 1e9) return true;
    static std::atomic<unsigned> told{0};
    static std::atomic<std::int64_t> last_told{std::numeric_limits<std::int64_t>::min() / 2};
    if (now - last_told.load() > 10'000'000'000ll && told.fetch_add(1) < 8) {
        last_told.store(now);
        std::fprintf(stderr, "[rt] d3d12-metal: capture held back: no present in the last %.1f s "
                             "(GTA6RT_METAL_CAPTURE_LIVE_S)\n", live);
    }
    return false;
}

inline bool cs_textures_on() {
    static const bool on = std::getenv("GTA6RT_METAL_CS_CAPTURE") && env_on("GTA6RT_METAL_CS_CAPTURE_TEX", false);
    return on;
}

// ---- textures ----

struct TexSub {
    std::uint32_t mip = 0, slice = 0, width = 0, height = 0, row_pitch = 0, rows = 0;
    std::uint64_t offset = 0;  // in the job's readback buffer (in the file: packed in order)
    std::uint64_t bytes() const { return std::uint64_t(row_pitch) * rows; }
};
struct TexEntry {
    Key key{};
    TexStatus status = TexStatus::unbound;
    std::uint32_t index = 0, dimension = 0, sampled_class = 0, storage_pixel_format = 0;
    std::uint64_t address = 0;
    gta6rt::metal::TextureLayout layout{};
    std::uint32_t width = 0, height = 0, depth = 0, mips = 0, slices = 0;
    bool depth_plane = false;
    std::vector<TexSub> subs;
    std::shared_ptr<cgpu::Texture> keep;
    std::vector<std::uint8_t> data;  // read back from a file only
    std::uint64_t bytes() const {
        std::uint64_t n = 0;
        for (const TexSub& s : subs) n += s.bytes();
        return n;
    }
};
struct TexJob {
    BindlessInfo info;
    std::vector<TexEntry> entries;
    std::shared_ptr<cgpu::Buffer> readback;
    std::uint64_t staged = 0;  // texture bytes, reserved in the budget and in flight
    std::shared_ptr<Flight> flight;  // a capture of its own (compute), else the mesh capture's
    std::size_t found = 0, bound = 0, over_cap = 0;
    std::uint64_t over_cap_bytes = 0, largest_over = 0;
};
inline std::string tex_summary(const TexJob& j) {
    std::size_t n[10] = {};
    for (const TexEntry& e : j.entries) ++n[std::min<std::uint32_t>(std::uint32_t(e.status), 9)];
    char t[512];
    std::snprintf(t, sizeof t,
                  "%zu T#s in reach, %zu bound, %zu captured (%.1f MiB); skipped: %zu over the per-capture cap "
                  "GTA6RT_METAL_CAPTURE_TEX_PER_MB (%.1f MiB, largest %.1f MiB), %zu too big, %zu budget, %zu no buffer, "
                  "%zu unbound, %zu other",
                  j.found, j.bound, n[0], double(j.staged) / 1048576.0, j.over_cap, double(j.over_cap_bytes) / 1048576.0,
                  double(j.largest_over) / 1048576.0, n[1], n[5], n[6], n[2], n[3] + n[4] + n[7] + n[8]);
    return t;
}
struct Span {
    const std::uint8_t* data = nullptr;
    std::size_t size = 0;
};

inline constexpr std::uint32_t kMtlTextureType1D = 0, kMtlTextureType1DArray = 1, kMtlTextureTypeCube = 5,
                                kMtlTextureTypeCubeArray = 6, kMtlTextureType3D = 7;
inline constexpr std::uint32_t kMtlX32Stencil8 = 261, kMtlX24Stencil8 = 262;
inline constexpr std::size_t kMaxTexEntries = 4096;

// Lays out the copies of every texture the layer binds for a T# found at a 16-byte step of `tables` (the T#s an
// unbound T# would name are listed as unbound when they decode), reserving their bytes; one readback buffer holds all.
// Smallest first while the per-capture cap, the in-flight cap and the total cap allow: the largest are skipped.
inline std::shared_ptr<TexJob> plan_textures(cgpu::Device& device, const std::vector<Span>& tables) {
    auto job = std::make_shared<TexJob>();
    Resolver resolve;
    InfoFn info;
    {
        std::lock_guard lock(hooks().mutex);
        resolve = hooks().resolve;
        info = hooks().info;
    }
    if (info) job->info = info();
    std::set<Key> seen;
    std::vector<Key> keys;
    for (const Span& t : tables)
        for (std::size_t o = 0; o + 32 <= t.size && keys.size() < 4 * kMaxTexEntries; o += 16) {
            Key key;
            std::memcpy(key.data(), t.data + o, 32);
            if (gfx10::is_image(key) && seen.insert(key).second) keys.push_back(key);
        }
    std::vector<ImageView> views(keys.size());
    if (resolve && !keys.empty()) resolve(keys, views);
    job->found = keys.size();
    std::vector<std::size_t> wanted;
    for (std::size_t k = 0; k < keys.size() && job->entries.size() < kMaxTexEntries; ++k) {
        const Key& key = keys[k];
        const ImageView& v = views[k];
        const bool bound = v.sampled || v.storage;
        if (!bound) {
            gfx10::Image img{};
            if (!gfx10::decode(key, img) || !img.address) continue;
        }
        TexEntry e;
        e.key = key;
        job->entries.push_back(e);
        TexEntry& x = job->entries.back();
        if (!bound) continue;
        ++job->bound;
        x.index = v.index, x.dimension = v.dimension, x.sampled_class = v.sampled_class, x.address = v.address;
        const std::shared_ptr<cgpu::Texture>& tex = v.sampled ? v.sampled : v.storage;
        gta6rt::metal::TextureLayout storage{};
        if (v.sampled && v.storage && gta6rt::metal::texture_layout(v.storage.get(), storage))
            x.storage_pixel_format = storage.pixel_format;
        if (!gta6rt::metal::texture_layout(tex.get(), x.layout)) {
            x.status = TexStatus::no_layout;
            continue;
        }
        const cgpu::TextureDesc& d = tex->desc();
        const std::uint32_t type = x.layout.texture_type;
        const bool volume = type == kMtlTextureType3D;
        const bool line = type == kMtlTextureType1D || type == kMtlTextureType1DArray;
        x.width = std::max(1u, d.width);
        x.height = line ? 1 : std::max(1u, d.height);
        x.depth = volume ? std::max(1u, d.depth_or_layers) : 1;
        x.mips = std::max(1u, x.layout.mip_levels);
        x.slices = volume ? 1
                          : std::max(1u, x.layout.array_length) *
                                (type == kMtlTextureTypeCube || type == kMtlTextureTypeCubeArray ? 6 : 1);
        if (x.layout.sample_count > 1) {
            x.status = TexStatus::multisampled;
            continue;
        }
        if (x.layout.pixel_format == kMtlX32Stencil8 || x.layout.pixel_format == kMtlX24Stencil8) {
            x.status = TexStatus::stencil_view;
            continue;
        }
        std::uint32_t bb = x.layout.block_bytes, bd = std::max(1u, x.layout.block_dim);
        if (x.layout.depth_format && x.layout.stencil_format) x.depth_plane = true, bb = 4, bd = 1;
        if (!bb) {
            x.status = TexStatus::unsupported_format;
            continue;
        }
        for (std::uint32_t m = 0; m < x.mips; ++m) {
            const std::uint32_t w = std::max(1u, x.width >> m), h = std::max(1u, x.height >> m);
            const std::uint32_t zs = volume ? std::max(1u, x.depth >> m) : x.slices;
            for (std::uint32_t s = 0; s < zs; ++s) x.subs.push_back({m, s, w, h, bb * ((w + bd - 1) / bd), (h + bd - 1) / bd, 0});
        }
        if (x.bytes() > texture_cap()) {
            x.status = TexStatus::too_big, x.subs.clear();
            continue;
        }
        x.status = TexStatus::captured;
        x.keep = tex;
        wanted.push_back(job->entries.size() - 1);
    }
    std::stable_sort(wanted.begin(), wanted.end(),
                     [&](std::size_t a, std::size_t b) { return job->entries[a].bytes() < job->entries[b].bytes(); });
    const auto left = [](std::uint64_t used, std::uint64_t cap) { return cap > used ? cap - used : 0; };
    const std::uint64_t room_flight = left(budget().inflight.load(), inflight_cap());
    const std::uint64_t room_total = left(budget().written.load(), total_cap());
    std::uint64_t sum = 0;
    std::vector<std::size_t> taken;
    for (std::size_t i : wanted) {
        TexEntry& x = job->entries[i];
        const std::uint64_t n = x.bytes();
        if (sum + n > per_capture_tex_cap()) {
            ++job->over_cap, job->over_cap_bytes += n, job->largest_over = std::max(job->largest_over, n);
            x.status = TexStatus::capture_cap;
        } else if (sum + n > room_flight || sum + n > room_total) {
            x.status = TexStatus::budget;
        } else {
            sum += n;
            taken.push_back(i);
            continue;
        }
        x.subs.clear(), x.keep.reset();
    }
    const auto drop_taken = [&](TexStatus why) {
        for (std::size_t i : taken) {
            TexEntry& x = job->entries[i];
            x.status = why, x.subs.clear(), x.keep.reset();
        }
    };
    if (sum && !reserve(sum)) {
        drop_taken(TexStatus::budget);
        return job;
    }
    if (sum && !enter_flight(sum)) {
        unreserve(sum);
        drop_taken(TexStatus::budget);
        return job;
    }
    job->staged = sum;
    std::uint64_t at = 0;
    for (TexEntry& x : job->entries) {
        if (x.status != TexStatus::captured) continue;
        for (TexSub& s : x.subs) s.offset = at, at += (s.bytes() + 255) & ~255ull;
    }
    if (!at) return job;
    cgpu::BufferDesc bd;
    bd.size = at;
    bd.memory = cgpu::MemoryKind::readback;
    bd.usage = cgpu::usage::copy;
    bd.label = "capture textures";
    std::unique_ptr<cgpu::Buffer> b = device.create_buffer(bd);
    if (b && b->cpu_pointer()) {
        job->readback = std::move(b);
        return job;
    }
    for (TexEntry& e : job->entries)
        if (e.status == TexStatus::captured) {
            const std::uint64_t n = e.bytes();
            unreserve(n), leave_flight(n);
            e.status = TexStatus::no_buffer, e.subs.clear(), e.keep.reset();
        }
    job->staged = 0;
    return job;
}

inline void record_texture_copies(cgpu::CommandList& out, const TexJob& job) {
    if (!job.readback) return;
    for (const TexEntry& e : job.entries) {
        if (e.status != TexStatus::captured) continue;
        for (const TexSub& s : e.subs) {
            cgpu::BufferTextureCopy c;
            c.buffer = job.readback.get();
            c.offset = s.offset;
            c.row_pitch = s.row_pitch;
            c.texture = e.keep.get();
            c.mip = s.mip;
            c.layer = s.slice;
            c.width = s.width;
            c.height = s.height;
            c.depth_plane = e.depth_plane;
            out.copy_texture_to_buffer(c);
        }
    }
}

// ---- files ----

struct Writer {
    std::FILE* f = nullptr;
    bool ok = true;
    void bytes(const void* p, std::size_t n) {
        if (n && std::fwrite(p, 1, n, f) != n) ok = false;
    }
    void u32(std::uint32_t v) { bytes(&v, 4); }
    void u64(std::uint64_t v) { bytes(&v, 8); }
};
struct Reader {
    const std::vector<std::uint8_t>& b;
    std::size_t at = 0;
    bool ok = true;
    bool bytes(void* p, std::size_t n) {
        if (!ok || at + n > b.size()) return ok = false;
        std::memcpy(p, b.data() + at, n);
        at += n;
        return true;
    }
    std::uint32_t u32() {
        std::uint32_t v = 0;
        bytes(&v, 4);
        return v;
    }
    std::uint64_t u64() {
        std::uint64_t v = 0;
        bytes(&v, 8);
        return v;
    }
};
inline bool slurp(const std::string& path, std::vector<std::uint8_t>& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return true;
}

// TXCAP001: magic, u64 generation, u32 table kind, u32 hash kind, u32 entries; each entry: u32 key[8], u32 status,
// index, dimension, sampled class, storage pixel format, u64 address, u32 pixel format, texture type, width, height,
// depth, mips, slices, sample count, u8 swizzle[4], u32 block bytes, block dim, depth plane, subresources; each
// subresource u32 mip, slice, width, height, row pitch, rows, u64 bytes; then the subresources' bytes in that order.
inline bool write_textures(const std::string& path, const TexJob& job, const std::uint8_t* data) {
    Writer w{std::fopen(path.c_str(), "wb")};
    if (!w.f) return false;
    w.bytes("TXCAP001", 8);
    w.u64(job.info.generation);
    w.u32(job.info.table_kind);
    w.u32(job.info.hash_kind);
    w.u32(std::uint32_t(job.entries.size()));
    for (const TexEntry& e : job.entries) {
        const bool has = e.status == TexStatus::captured && (data || !e.data.empty());
        w.bytes(e.key.data(), 32);
        w.u32(std::uint32_t(has || e.status != TexStatus::captured ? e.status : TexStatus::no_buffer));
        w.u32(e.index), w.u32(e.dimension), w.u32(e.sampled_class), w.u32(e.storage_pixel_format);
        w.u64(e.address);
        w.u32(e.layout.pixel_format), w.u32(e.layout.texture_type), w.u32(e.width), w.u32(e.height), w.u32(e.depth);
        w.u32(e.mips), w.u32(e.slices), w.u32(e.layout.sample_count);
        w.bytes(e.layout.swizzle, 4);
        w.u32(e.layout.block_bytes), w.u32(e.layout.block_dim), w.u32(e.depth_plane);
        const std::uint32_t n = has ? std::uint32_t(e.subs.size()) : 0;
        w.u32(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            const TexSub& s = e.subs[i];
            w.u32(s.mip), w.u32(s.slice), w.u32(s.width), w.u32(s.height), w.u32(s.row_pitch), w.u32(s.rows);
            w.u64(s.bytes());
        }
        if (!has) continue;
        if (!e.data.empty()) {
            w.bytes(e.data.data(), e.data.size());
            continue;
        }
        for (const TexSub& s : e.subs) w.bytes(data + s.offset, std::size_t(s.bytes()));
    }
    const bool ok = w.ok;
    return std::fclose(w.f) == 0 && ok;
}

inline bool read_textures(const std::string& path, TexJob& job) {
    std::vector<std::uint8_t> b;
    if (!slurp(path, b)) return false;
    Reader r{b};
    char magic[8];
    if (!r.bytes(magic, 8) || std::memcmp(magic, "TXCAP001", 8)) return false;
    job.info.generation = r.u64();
    job.info.table_kind = r.u32();
    job.info.hash_kind = r.u32();
    const std::uint32_t n = r.u32();
    job.entries.clear();
    for (std::uint32_t i = 0; i < n && r.ok; ++i) {
        TexEntry e;
        r.bytes(e.key.data(), 32);
        e.status = TexStatus(r.u32());
        e.index = r.u32(), e.dimension = r.u32(), e.sampled_class = r.u32(), e.storage_pixel_format = r.u32();
        e.address = r.u64();
        e.layout.pixel_format = r.u32(), e.layout.texture_type = r.u32();
        e.width = r.u32(), e.height = r.u32(), e.depth = r.u32(), e.mips = r.u32(), e.slices = r.u32();
        e.layout.sample_count = r.u32();
        r.bytes(e.layout.swizzle, 4);
        e.layout.block_bytes = r.u32(), e.layout.block_dim = r.u32();
        e.depth_plane = r.u32() != 0;
        const std::uint32_t subs = r.u32();
        std::uint64_t total = 0;
        for (std::uint32_t k = 0; k < subs && r.ok; ++k) {
            TexSub s;
            s.mip = r.u32(), s.slice = r.u32(), s.width = r.u32(), s.height = r.u32(), s.row_pitch = r.u32();
            s.rows = r.u32();
            if (r.u64() != s.bytes()) r.ok = false;
            s.offset = total;
            total += s.bytes();
            e.subs.push_back(s);
        }
        if (total > b.size() - std::min(b.size(), r.at)) r.ok = false;
        if (!r.ok) break;
        e.data.assign(b.begin() + std::ptrdiff_t(r.at), b.begin() + std::ptrdiff_t(r.at + total));
        r.at += std::size_t(total);
        job.entries.push_back(std::move(e));
    }
    return r.ok && r.at == b.size();
}

// ---- mesh draws ----

struct Region {
    std::uint64_t va = 0, size = 0;
    std::uint32_t kind = 0;          // 0 a table (a user-data word read as one), 1 the range of a V# in a table
    std::int64_t staged = -1;        // offset in the capture's readback buffer: read on the GPU right before the draw
    std::vector<std::uint8_t> bytes;  // the CPU's view at encode until the staged copy replaces it
};

struct MeshCapture {
    std::string label, path;
    std::array<std::uint32_t, 3> grid{};
    std::uint32_t indirect = 0;
    std::array<std::uint32_t, 32> user_data{};
    std::vector<Region> regions;
    std::uint32_t tables = 0;
    std::uint32_t split = 0;
    std::uint64_t code_base = 0;
    std::uint32_t stride = 0, max_count = 0, has_count = 0, count_value = 0;
    std::uint32_t args_bytes = 0;
    std::int64_t args_staged = -1, count_staged = -1;
    std::vector<std::uint8_t> args;
    BindlessInfo info;
    std::shared_ptr<cgpu::Buffer> readback;
    std::shared_ptr<TexJob> tex;
    std::uint64_t reserved = 0;
    std::shared_ptr<Flight> flight;
};

// The regions of a draw or dispatch, as GTA6RT_METAL_CS_CAPTURE takes them: each user-data word >= 0x10000 read as a
// table (64, 16, 4, 1 KiB or 256 bytes, the first that reads), then the range of every V# in those tables (up to
// `range_cap` each, `total_cap` in all). `gpu(va, n)`: a layer buffer holds [va, va + n), so it is copied on the GPU
// (a table is read on the CPU as well, to find its V#s); `read(va, to, n)`: the CPU's view.
template <class OnGpu, class Read>
std::uint32_t collect_regions(const std::array<std::uint32_t, 32>& user_data, std::vector<Region>& regions,
                              std::uint64_t range_cap, std::uint64_t total_cap_bytes, OnGpu&& gpu, Read&& read) {
    std::set<std::uint64_t> seen;
    std::uint64_t total = 0;
    const auto take = [&](std::uint64_t va, std::uint64_t bytes, std::uint32_t kind) {
        if (seen.count(va) || total + bytes > total_cap_bytes) return false;
        Region r;
        r.va = va, r.size = bytes, r.kind = kind;
        const bool on_gpu = gpu(va, bytes);
        if (kind == 0 || !on_gpu) {
            r.bytes.resize(std::size_t(bytes));
            if (!read(va, r.bytes.data(), bytes)) return false;
        }
        if (on_gpu) r.staged = 0;
        seen.insert(va);
        total += bytes;
        regions.push_back(std::move(r));
        return true;
    };
    for (std::uint32_t i = 0; i < 32; ++i) {
        const std::uint64_t t = user_data[i] & ~3ull;
        if (t < 0x10000) continue;
        for (std::uint64_t n : {65536ull, 16384ull, 4096ull, 1024ull, 256ull})
            if (take(t, n, 0)) break;
    }
    const std::uint32_t tables = std::uint32_t(regions.size());
    for (std::uint32_t r = 0; r < tables; ++r) {
        const std::vector<std::uint8_t> table = regions[r].bytes;
        for (std::size_t at = 0; at + 16 <= table.size(); at += 16) {
            gfx10::BufferWords bw{};
            std::memcpy(bw.data(), table.data() + at, 16);
            gfx10::Buffer v{};
            if (!gfx10::decode(bw, v) || !v.num_records) continue;
            const std::uint64_t base = std::uint64_t(std::int64_t(v.address << 16) >> 16);
            const std::uint64_t bytes = v.stride ? std::uint64_t(v.stride) * v.num_records : v.num_records;
            if (base < 0x10000 || !bytes || bytes > range_cap) continue;
            take(base, (bytes + 3) & ~3ull, 1);
        }
    }
    return tables;
}

// MSCAP001: CSCAP001's layout (magic, u32 label bytes, label, u32 x, y, z, indirect, u32 user data[32], u32 regions;
// each u64 va, u64 bytes, u32 kind, bytes), then: u32 split, u64 code base, u32 stride, max count, has count, count
// value, u32 args bytes, args, u64 generation, u32 table kind, hash kind, u32 tables, u32 staged regions.
inline bool write_mesh(const std::string& path, const MeshCapture& c) {
    Writer w{std::fopen(path.c_str(), "wb")};
    if (!w.f) return false;
    w.bytes("MSCAP001", 8);
    w.u32(std::uint32_t(c.label.size()));
    w.bytes(c.label.data(), c.label.size());
    w.u32(c.grid[0]), w.u32(c.grid[1]), w.u32(c.grid[2]), w.u32(c.indirect);
    w.bytes(c.user_data.data(), 128);
    w.u32(std::uint32_t(c.regions.size()));
    std::uint32_t staged = 0;
    for (const Region& r : c.regions) {
        w.u64(r.va);
        w.u64(r.bytes.size());
        w.u32(r.kind);
        w.bytes(r.bytes.data(), r.bytes.size());
        staged += r.staged >= 0;
    }
    w.u32(c.split);
    w.u64(c.code_base);
    w.u32(c.stride), w.u32(c.max_count), w.u32(c.has_count), w.u32(c.count_value);
    w.u32(std::uint32_t(c.args.size()));
    w.bytes(c.args.data(), c.args.size());
    w.u64(c.info.generation);
    w.u32(c.info.table_kind), w.u32(c.info.hash_kind);
    w.u32(c.tables);
    w.u32(staged);
    const bool ok = w.ok;
    return std::fclose(w.f) == 0 && ok;
}

inline bool read_mesh(const std::string& path, MeshCapture& c) {
    std::vector<std::uint8_t> b;
    if (!slurp(path, b)) return false;
    Reader r{b};
    char magic[8];
    if (!r.bytes(magic, 8) || std::memcmp(magic, "MSCAP001", 8)) return false;
    c.label.resize(r.u32());
    r.bytes(c.label.data(), c.label.size());
    c.grid[0] = r.u32(), c.grid[1] = r.u32(), c.grid[2] = r.u32(), c.indirect = r.u32();
    r.bytes(c.user_data.data(), 128);
    const std::uint32_t n = r.u32();
    c.regions.clear();
    for (std::uint32_t i = 0; i < n && r.ok; ++i) {
        Region g;
        g.va = r.u64();
        g.size = r.u64();
        g.kind = r.u32();
        if (g.size > b.size()) return false;
        g.bytes.resize(std::size_t(g.size));
        r.bytes(g.bytes.data(), g.bytes.size());
        c.regions.push_back(std::move(g));
    }
    c.split = r.u32();
    c.code_base = r.u64();
    c.stride = r.u32(), c.max_count = r.u32(), c.has_count = r.u32(), c.count_value = r.u32();
    c.args.resize(r.u32());
    if (c.args.size() > b.size()) return false;
    r.bytes(c.args.data(), c.args.size());
    c.info.generation = r.u64();
    c.info.table_kind = r.u32(), c.info.hash_kind = r.u32();
    c.tables = r.u32();
    r.u32();
    return r.ok && r.at == b.size();
}

struct MeshConfig {
    std::string dir;
    std::set<std::string> names;
    int max = 2;
    double after_s = 0;
    bool textures = true;
};
inline const MeshConfig& mesh_config() {
    static const MeshConfig cfg = [] {
        MeshConfig c;
        const char* dir = std::getenv("GTA6RT_METAL_MS_CAPTURE");
        if (!dir || !*dir) return c;
        const char* list = std::getenv("GTA6RT_METAL_MS_CAPTURE_LIST");
        std::ifstream in(list ? list : "");
        if (!list || !in) {
            std::fprintf(stderr, "[rt] d3d12-metal: mesh capture: GTA6RT_METAL_MS_CAPTURE is set but "
                                 "GTA6RT_METAL_MS_CAPTURE_LIST (%s) cannot be read: no mesh capture\n",
                         list ? list : "unset");
            return c;
        }
        for (std::string line; std::getline(in, line);) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ' || line.back() == '\t')) line.pop_back();
            if (const auto tab = line.find('\t'); tab != std::string::npos) line = line.substr(0, tab);
            if (!line.empty() && line[0] != '#') c.names.insert(line);
        }
        c.dir = dir;
        std::error_code ec;
        std::filesystem::create_directories(c.dir, ec);
        if (ec) {
            std::fprintf(stderr, "[rt] d3d12-metal: mesh capture: cannot make %s (%s): no mesh capture\n", dir,
                         ec.message().c_str());
            c.names.clear();
            return c;
        }
        if (const char* m = std::getenv("GTA6RT_METAL_MS_CAPTURE_MAX")) c.max = std::max(1, std::atoi(m));
        if (const char* a = std::getenv("GTA6RT_METAL_MS_CAPTURE_AFTER_S")) c.after_s = std::atof(a);
        c.textures = env_on("GTA6RT_METAL_MS_CAPTURE_TEX", true);
        std::fprintf(stderr, "[rt] d3d12-metal: mesh capture: %zu names into %s, %d a pipeline, textures %s, total cap "
                             "%llu MiB, texture cap %llu MiB, in flight %llu MiB\n",
                     c.names.size(), c.dir.c_str(), c.max, c.textures ? "on" : "off",
                     static_cast<unsigned long long>(total_cap() >> 20),
                     static_cast<unsigned long long>(texture_cap() >> 20),
                     static_cast<unsigned long long>(inflight_cap() >> 20));
        return c;
    }();
    return cfg;
}
inline bool mesh_on() { return !mesh_config().names.empty(); }

// The mesh stage's name: a pipeline label is "<mesh stage>,<pixel stage>".
inline std::string mesh_stage(const char* label) {
    std::string s = label ? label : "";
    return s.substr(0, s.find(','));
}

struct Taken {
    std::string name;
    int index = -1;
};
struct TakenMap {
    struct Slot {
        int made = 0;
        double last = 0, not_before = 0;
    };
    std::mutex mutex;
    std::map<std::string, Slot> by_stage;
};
inline TakenMap& taken_map() {
    static TakenMap m;
    return m;
}
inline double capture_clock() {
    static const auto t0 = std::chrono::steady_clock::now();
    return seconds_since(t0);
}
// A slot for a capture of this pipeline's draw now, or index -1. `presents`: the layer's present counter.
inline Taken mesh_take(const char* label, std::uint64_t presents) {
    const MeshConfig& cfg = mesh_config();
    Taken t;
    if (cfg.names.empty() || !label) return t;
    const std::string stage = mesh_stage(label);
    if (!cfg.names.count(stage) && !cfg.names.count(label)) return t;
    static const double t0 = capture_clock();
    const double now = capture_clock();
    if (now - t0 < cfg.after_s || !room()) return t;
    TakenMap& m = taken_map();
    std::lock_guard lock(m.mutex);
    TakenMap::Slot& s = m.by_stage[stage];
    if (s.made >= cfg.max || (s.made && now - s.last < 3.0) || now < s.not_before || !frames_flowing(presents)) return t;
    t.name = stage;
    t.index = s.made++;
    s.last = now;
    return t;
}
// The capture was not made: with `retry` (captures in flight hold too much now) a draw 3 s later takes the slot
// again; without (the total cap, a capture larger than the in-flight cap, no readback buffer) none of this pipeline.
inline void mesh_give_back(const Taken& t, const char* why, bool retry) {
    if (t.index < 0) return;
    TakenMap& m = taken_map();
    std::lock_guard lock(m.mutex);
    TakenMap::Slot& s = m.by_stage[t.name];
    if (retry) --s.made, s.not_before = capture_clock() + 3.0;
    else s.made = mesh_config().max;
    static unsigned told = 0;
    if (told++ < 16)
        std::fprintf(stderr, "[rt] d3d12-metal: mesh capture %s_%d not made: %s%s\n", t.name.c_str(), t.index, why,
                     retry ? " (retried 3 s later)" : " (no more of this pipeline)");
}
inline std::string file_stem(const std::string& dir, const std::string& name, int index) {
    std::string f = name;
    for (char& ch : f)
        if (ch == '/' || ch == ' ' || ch == ',') ch = '_';
    return dir + "/" + f + "_" + std::to_string(index);
}

inline std::string late_note(const std::shared_ptr<Flight>& f, bool owned) {
    if (owned || !f) return "";
    char t[96];
    std::snprintf(t, sizeof t, " (LATE: completed %.1f s after encode, after the give-up)", seconds_since(f->since));
    return t;
}

// After the GPU copies completed: the staged bytes into the regions and arguments, both files written, the bytes
// left in flight released (unless the watchdog gave the capture up and released them already).
inline void finish_mesh(const std::shared_ptr<MeshCapture>& c, bool done) {
    const std::uint64_t tex_bytes = c->tex ? c->tex->staged : 0;
    const bool owned = settle(c->flight, done);
    if (!done) {
        unreserve(c->reserved + tex_bytes);
        if (owned) leave_flight(c->reserved + tex_bytes);
        std::fprintf(stderr, "[rt] d3d12-metal: mesh capture %s not written: its submission failed\n", c->path.c_str());
        return;
    }
    std::thread([c, tex_bytes, owned] {
        const auto* rb = c->readback ? static_cast<const std::uint8_t*>(c->readback->cpu_pointer()) : nullptr;
        for (Region& r : c->regions)
            if (r.staged >= 0 && rb) r.bytes.assign(rb + r.staged, rb + r.staged + r.size);
        if (rb && c->args_staged >= 0) c->args.assign(rb + c->args_staged, rb + c->args_staged + c->args_bytes);
        if (rb && c->count_staged >= 0) std::memcpy(&c->count_value, rb + c->count_staged, 4);
        if (c->indirect && c->args.size() >= 12) std::memcpy(c->grid.data(), c->args.data(), 12);
        const bool ok = write_mesh(c->path + ".mscap", *c);
        bool tok = true;
        std::size_t tex_n = 0, tex_ok = 0;
        if (c->tex) {
            const auto* td = c->tex->readback ? static_cast<const std::uint8_t*>(c->tex->readback->cpu_pointer()) : nullptr;
            tok = write_textures(c->path + ".tex", *c->tex, td);
            tex_n = c->tex->entries.size();
            for (const TexEntry& e : c->tex->entries) tex_ok += e.status == TexStatus::captured;
        }
        std::size_t staged = 0;
        for (const Region& r : c->regions) staged += r.staged >= 0;
        std::fprintf(stderr, "[rt] d3d12-metal: mesh capture %s.mscap%s: groups %ux%ux%u%s, %u tables, %zu ranges (%zu read "
                             "on the GPU before the draw), %.1f MiB; textures %zu of %zu T#s, %.1f MiB%s%s\n",
                     c->path.c_str(), ok && tok ? "" : " WRITE FAILED", c->grid[0], c->grid[1], c->grid[2],
                     c->indirect ? " (indirect, first record)" : "", c->tables, c->regions.size() - c->tables, staged,
                     double(c->reserved) / 1048576.0, tex_ok, tex_n, double(tex_bytes) / 1048576.0,
                     c->split ? "; split64 route" : "", late_note(c->flight, owned).c_str());
        c->readback.reset();
        if (c->tex) c->tex->readback.reset();
        if (owned) leave_flight(c->reserved + tex_bytes);
        budget().finished.fetch_add(1);
    }).detach();
}

inline void finish_textures(const std::shared_ptr<TexJob>& job, const std::string& path, bool done) {
    const bool owned = settle(job->flight, done);
    if (!done) {
        unreserve(job->staged);
        if (owned) leave_flight(job->staged);
        if (job->staged)
            std::fprintf(stderr, "[rt] d3d12-metal: capture textures %s not written: its submission failed\n", path.c_str());
        return;
    }
    std::thread([job, path, owned] {
        const auto* td = job->readback ? static_cast<const std::uint8_t*>(job->readback->cpu_pointer()) : nullptr;
        const bool ok = write_textures(path, *job, td);
        std::size_t n = 0;
        for (const TexEntry& e : job->entries) n += e.status == TexStatus::captured;
        std::fprintf(stderr, "[rt] d3d12-metal: capture textures %s%s: %zu of %zu T#s, %.1f MiB%s\n", path.c_str(),
                     ok ? "" : " WRITE FAILED", n, job->entries.size(), double(job->staged) / 1048576.0,
                     late_note(job->flight, owned).c_str());
        job->readback.reset();
        if (owned) leave_flight(job->staged);
        budget().finished.fetch_add(1);
    }).detach();
}

}  // namespace leonida::capture
