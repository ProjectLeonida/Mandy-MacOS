#include "pcache.h"
#include "phase.h"

#include <gta6rt/governor.h>
#include <gta6rt_metal/metal_backend.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <mutex>
#include <pthread.h>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

namespace gta6rt::pcache {

namespace {

enum class HeldState { queued, waiting_lib, building, ready, failed, dropped, released, adopted, on_demand };

struct Held {
    Spec spec;
    std::string text, key, label;
    Phase phase = Phase::boot;
    std::uint64_t seq = 0;
    HeldState state = HeldState::queued;
    bool hold = true;
    bool bootstrap = false;
    bool archived = false;  // listed under this key by a tier or this directory's manifest: an archive lookup finds it
    std::uint32_t runs = 0;  // the most runs any manifest says used it
    double t_start = 0, t_ready = 0;
    double expect_rel = 0;  // recorded first use, seconds after its phase began
    std::unique_ptr<gpu::RenderPipeline> render;
    std::unique_ptr<gpu::MeshPipeline> mesh;
    std::unique_ptr<gpu::ComputePipeline> compute;
    gpu::Pipeline* pipeline() const {
        return render ? static_cast<gpu::Pipeline*>(render.get())
               : mesh ? static_cast<gpu::Pipeline*>(mesh.get())
                      : static_cast<gpu::Pipeline*>(compute.get());
    }
    void release() {
        render.reset();
        mesh.reset();
        compute.reset();
    }
};

struct Watch {
    const void* owner;
    gpu::Pipeline* pipeline;
    std::string key;
    double t;
    bool adopted;
};

struct Stats {
    std::uint64_t first_uses = 0, adopted_ready = 0, adopted_compiling = 0, created = 0, demanded_queued = 0;
    std::uint64_t demand_ready_from_archive = 0, demand_compiled = 0, demand_failed = 0;
    std::uint64_t prebuilt = 0, prebuilt_from_archive = 0, prebuild_failed = 0, dropped = 0, bootstrap_matched = 0;
    std::uint64_t released_unused = 0, tier_entries = 0, on_demand = 0;
    std::uint64_t waits = 0;
    double wait_sum = 0, wait_longest = 0, prebuild_seconds = 0;
    std::string wait_longest_label;
    std::map<std::string, std::uint64_t> failures;
};

struct State {
    std::mutex m;
    std::condition_variable cv;
    StartConfig cfg;
    bool started = false, stopping = false, paused = false;
    std::atomic<bool> ready{false};
    std::string manifest_path, run_path, cold_path;
    // Keys whose pipeline was compiled, not found in an archive (pcache-cold.txt beside the manifest): the window mode
    // prebuilds these (a library built from MSL at run time, for example, never comes from an archive).
    std::unordered_set<std::string> cold_keys;
    std::string cold_lines;
    bool cold_known = false, cold_written = false;
    Manifest prior, run;
    bool dirty = false;
    std::unordered_map<std::string, Phase> boot_keys, boot_labels;
    std::unordered_map<std::string, unsigned> label_uses;
    std::unordered_map<std::string, std::unique_ptr<Held>> table;
    // (speculative, phase, first-use order, key): every recorded pipeline before any bootstrap guess.
    std::set<std::tuple<int, int, std::uint64_t, std::string>> queue;
    std::uint64_t seq = 0;
    std::vector<Held*> in_flight;
    std::vector<Watch> watch;
    Phase phase = Phase::boot;
    double phase_t0[8] = {};
    double release_s = 30, ahead_s = 10;
    double entry_s = 0;               // GTA6RT_METAL_PCACHE_ENTRY_S
    std::uint32_t entry_background = 2;  // GTA6RT_METAL_PCACHE_ENTRY_BACKGROUND
    std::uint64_t entry_started = 0;
    bool cold_only = true;      // GTA6RT_METAL_PCACHE_PREBUILD unset, =window or =cold
    bool phase_window = true;   // GTA6RT_METAL_PCACHE_PREBUILD unset or =window
    std::uint32_t min_runs = 1;  // GTA6RT_METAL_PCACHE_MIN_RUNS
    bool movie = false;
    double quiet_until = 0, quiet_s = 10;
    double world_t0 = 0, world_next = 0, evict_next = 0;
    std::uint64_t world_skips0 = 0, world_first_uses0 = 0, world_ready0 = 0, world_waits0 = 0;
    double world_wait_longest = 0;
    std::string world_wait_label;
    std::uint64_t flushed_pending = 0;
    std::size_t held_count = 0, max_hold = 4096;
    Stats stats;
    std::thread worker, monitor;
    std::string run_lines;
    // GTA6RT_METAL_PCACHE_DIRECT=1: refused keys (this directory's memo and the tiers'), and the round-20 label memo
    // folded in (labels Metal refused for threadgroup memory, checked against the shaders' content keys).
    bool direct = false;
    std::string refused_path;
    std::unordered_map<std::string, std::string> refused, refused_labels;
    std::uint64_t refused_first_uses = 0, refused_learned = 0, variant_skipped = 0;
};

State& st() {
    static State* s = new State;
    return *s;
}

const char* stage_of(Kind k, int i) {
    if (i == 1) return "ps";
    return k == Kind::render ? "vs" : k == Kind::mesh ? "ms" : "cs";
}

std::string label_of(const Spec& s) {
    return s.names[1].empty() ? s.names[0] : s.names[0] + "," + s.names[1];
}

bool is_bink(const Spec& s) {
    for (const auto& n : s.names) {
        std::string l = n;
        std::transform(l.begin(), l.end(), l.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        if (l.find("bink") != std::string::npos) return true;
    }
    return false;
}

void log_line(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void log_line(const char* fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    std::fprintf(stderr, "[rt] pcache: %s\n", buf);
}

void note_cold_locked(State& s, const std::string& key) {
    if (s.cold_keys.insert(key).second) s.cold_lines += key + "\n";
}

std::string& archive_version_text();

void learn_refusal_locked(State& s, const std::string& key, const std::string& text, const gpu::Pipeline& p) {
    if (!s.direct || text.empty() || !function_refusal(p.status(), p.limit(), p.error())) return;
    if (!s.refused.emplace(key, p.error().substr(0, 300)).second) return;
    ++s.refused_learned;
    log_line("refused-key memo: %s refused by Metal (%s); never compiled again for this archive", key.c_str(),
             p.error().substr(0, 160).c_str());
    if (!s.refused_path.empty() && !append_refused(s.refused_path, archive_version_text(), {key, text, p.error()}))
        log_line("refused-key memo not written to %s", s.refused_path.c_str());
}

// Called with the lock held.
std::tuple<int, int, std::uint64_t, std::string> queue_key(const Held& h) {
    return {h.bootstrap ? 1 : 0, int(h.phase), h.seq, h.key};
}

void enqueue_locked(State& s, Held& h) {
    h.state = HeldState::queued;
    s.queue.emplace(queue_key(h));
    s.cv.notify_all();
}

// The first seconds of the world (its opening cutscene) and of a movie: only pipelines recorded for the phase so
// far are prebuilt, no guesses and nothing of a later phase. Otherwise a recorded pipeline is prebuilt at most
// ahead_s before its recorded first use (a later phase counts from that phase's start), which bounds what is held.
// Window mode (the default): only what an archive does not hold is prebuilt (pcache-cold.txt), and only once its
// recorded first use is in the current phase and at most ahead_s away; nothing of an earlier or later phase, no
// bootstrap guesses. Prebuilding each phase's opening seconds as well (archive hits included) was measured in lrun-r3:
// 2,341 prebuilt, +0.6 GiB footprint at world+50 s and the wired stop at world+48 s, against world+102 s without.
// GTA6RT_METAL_PCACHE_ENTRY_S=N (cold-only modes): from the start of the story load, a pipeline recorded in the
// world's first N seconds is prebuilt too, so the world's opening frames do not compile on the submission thread.
bool entry_prebuild(const State& s, const Held& h) {
    return s.entry_s > 0 && s.cold_only && !h.bootstrap && s.phase == Phase::story_load && h.phase == Phase::world &&
           h.expect_rel <= s.entry_s;
}

bool startable_locked(const State& s, const Held& h) {
    const double now = process_age_s();
    if (entry_prebuild(s, h)) return true;
    if (s.phase_window) {
        if (h.bootstrap || int(h.phase) != int(s.phase)) return false;
        const double rel = now - s.phase_t0[int(s.phase)];
        return s.ahead_s <= 0 || h.expect_rel <= rel + s.ahead_s;
    }
    if (now < s.quiet_until && (h.bootstrap || int(h.phase) > int(s.phase))) return false;
    if (s.ahead_s <= 0 || h.bootstrap || int(h.phase) < int(s.phase)) return true;
    const double rel = int(h.phase) == int(s.phase) ? now - s.phase_t0[int(s.phase)] : 0;
    return h.expect_rel <= rel + s.ahead_s;
}

Held& add_locked(State& s, const std::string& key, const std::string& text, const Spec& spec, Phase phase, bool bootstrap) {
    auto [it, fresh] = s.table.try_emplace(key);
    if (fresh) {
        it->second = std::make_unique<Held>();
        Held& h = *it->second;
        h.key = key;
        h.text = text;
        h.spec = spec;
        h.label = label_of(spec) + " (pcache)";
        h.phase = phase;
        h.seq = ++s.seq;
        h.bootstrap = bootstrap;
        enqueue_locked(s, h);
    }
    return *it->second;
}

bool should_hold_locked(const State& s, const Held& h) {
    return s.held_count < s.max_hold;
}

void note_use_locked(State& s, const std::string& key, const std::string& text, const Spec& spec, const char* how) {
    if (s.run.find(key)) return;
    Entry e;
    e.key = key;
    if (s.phase == Phase::landing && !s.movie && is_bink(spec)) s.movie = true;
    e.phase = s.phase == Phase::landing && s.movie ? Phase::movie : s.phase;
    e.t = process_age_s();
    e.text = text;
    s.run.note(e);
    s.dirty = true;
    ++s.stats.first_uses;
    char t[32];
    std::snprintf(t, sizeof t, "%.3f", e.t);
    s.run_lines += std::string(t) + "\t" + phase_name(e.phase) + "\t" + key + "\t" + how + "\t" + label_of(spec) + "\n";
}

void write_locked(State& s, const char* why) {
    if (s.manifest_path.empty()) return;
    if (!s.cold_path.empty() && (!s.cold_lines.empty() || (!s.cold_written && s.phase == Phase::world))) {
        s.cold_written = true;
        if (FILE* f = std::fopen(s.cold_path.c_str(), "a")) {
            std::fwrite(s.cold_lines.data(), 1, s.cold_lines.size(), f);
            std::fclose(f);
            s.cold_lines.clear();
        }
    }
    if (s.dirty) {
        Manifest merged = s.prior;
        merged.merge(s.run, true);
        std::string error;
        if (!merged.save(s.manifest_path, &error))
            log_line("manifest not written (%s): %s", why, error.c_str());
        else
            s.dirty = false;
    }
    if (!s.run_lines.empty() && !s.run_path.empty()) {
        if (FILE* f = std::fopen(s.run_path.c_str(), "a")) {
            std::fwrite(s.run_lines.data(), 1, s.run_lines.size(), f);
            std::fclose(f);
            s.run_lines.clear();
        }
    }
}

std::string report_locked(State& s) {
    const auto& t = s.stats;
    std::size_t queued = s.queue.size(), held = 0, waiting = 0;
    for (const auto& [k, h] : s.table) {
        if (h->state == HeldState::ready || (h->state == HeldState::building && h->pipeline())) ++held;
        if (h->state == HeldState::waiting_lib) ++waiting;
    }
    char buf[1024];
    std::snprintf(buf, sizeof buf,
                  "t=%.0fs phase=%s: first uses %llu (adopted ready %llu, adopted compiling %llu, created at use %llu: "
                  "%llu from the archive, %llu compiled, %llu failed); prebuild: %zu known, %llu built (%llu archive "
                  "hits, %.1f s), %llu failed, %zu queued, %zu waiting for a shader, %zu holding, %llu dropped after "
                  "build, %llu released unused, %zu tier entries, %llu at first use only, %llu bootstrap matches; first-use waits %llu (sum %.0f ms, longest %.0f ms: %s); manifest "
                  "%zu earlier + %zu this run",
                  process_age_s(), phase_name(s.phase), (unsigned long long)t.first_uses,
                  (unsigned long long)t.adopted_ready, (unsigned long long)t.adopted_compiling,
                  (unsigned long long)t.created, (unsigned long long)t.demand_ready_from_archive,
                  (unsigned long long)t.demand_compiled, (unsigned long long)t.demand_failed, s.table.size(),
                  (unsigned long long)t.prebuilt, (unsigned long long)t.prebuilt_from_archive, t.prebuild_seconds,
                  (unsigned long long)t.prebuild_failed, queued, waiting, held, (unsigned long long)t.dropped,
                  (unsigned long long)t.released_unused, std::size_t(t.tier_entries), (unsigned long long)t.on_demand, (unsigned long long)t.bootstrap_matched, (unsigned long long)t.waits, t.wait_sum * 1e3,
                  t.wait_longest * 1e3, t.wait_longest_label.empty() ? "-" : t.wait_longest_label.c_str(),
                  s.prior.size(), s.run.size());
    std::string out = buf;
    if (s.direct) {
        std::size_t variants = 0;
        for (const auto& [k, h] : s.table) variants += !h->spec.split.empty() || h->spec.dual;
        std::snprintf(buf, sizeof buf,
                      "; direct: %zu split64/dual-source known, %zu refused keys (%llu learned this run), %llu first "
                      "uses refused without a compile",
                      variants, s.refused.size(), (unsigned long long)s.refused_learned,
                      (unsigned long long)s.refused_first_uses);
        out += buf;
    }
    if (s.cfg.device) {
        const auto pc = s.cfg.device->pipeline_cache_stats();
        const auto ds = s.cfg.device->stats();
        const auto q = s.cfg.device->compile_queue_stats();
        std::snprintf(buf, sizeof buf,
                      "; archive %s: %u shards, %llu hits, %llu misses, %llu added (%llu not written yet), %llu bytes on "
                      "disk, longest shard write %.2f s, %llu write failures; build time: lookups %.1f s, compiles %.1f "
                      "s, archive adds %.1f s; compile queue: %llu running (%llu background, limits %u/%u), queued "
                      "%llu/%llu/%llu; draws skipped not ready %llu",
                      pc.open ? (pc.loaded ? "loaded" : "new") : "off", pc.shards, (unsigned long long)pc.hits,
                      (unsigned long long)pc.misses, (unsigned long long)pc.added, (unsigned long long)pc.pending,
                      (unsigned long long)pc.file_bytes, pc.serialize_longest, (unsigned long long)pc.flush_failures,
                      pc.lookup_seconds, pc.compile_seconds, pc.add_seconds, (unsigned long long)q.running,
                      (unsigned long long)q.running_background, q.active_limit, q.background_limit,
                      (unsigned long long)q.queued[0], (unsigned long long)q.queued[1], (unsigned long long)q.queued[2],
                      (unsigned long long)ds.draws_skipped_not_ready);
        out += buf;
    }
    return out;
}

struct Made {
    std::unique_ptr<gpu::RenderPipeline> render;
    std::unique_ptr<gpu::MeshPipeline> mesh;
    std::unique_ptr<gpu::ComputePipeline> compute;
    bool any() const { return render || mesh || compute; }
};

// Creates the backend pipeline for a held entry (libraries resolved, no lock held; `spec`, `key`, `label` are not
// changed by anyone once the entry exists).
bool create_held(State& s, const Held& h, Made& made, std::string& why) {
    gpu::ShaderRef refs[3];
    for (int i = 0; i < 3; ++i) {
        const bool object = i == 2;
        if (object && h.spec.split.empty()) continue;
        const std::string& name = h.spec.names[object ? 0 : i];
        if (name.empty()) continue;
        std::string stage = object ? "os" : stage_of(h.spec.kind, i);
        if (!h.spec.split.empty() && i != 1) stage += "+split";
        if (h.spec.dual && i == 1) stage += "+dual";
        const std::string key = h.key;
        Library lib = s.cfg.libraries(name, stage.c_str(), [key] {
            State& s = st();
            std::lock_guard lock(s.m);
            auto it = s.table.find(key);
            if (it != s.table.end() && it->second->state == HeldState::waiting_lib) enqueue_locked(s, *it->second);
        });
        if (lib.pending) return false;
        if (!lib.library) {
            why = "no library for " + name + " (" + stage + "): " + lib.error;
            return false;
        }
        refs[i] = {lib.library, lib.entry};
    }
    switch (h.spec.kind) {
    case Kind::render: {
        gpu::RenderPipelineDesc d = h.spec.render;
        d.vs = refs[0];
        d.ps = refs[1];
        d.root = s.cfg.root;
        d.mode = gpu::CompileMode::async;
        d.not_ready = gpu::NotReady::skip;
        d.priority = gpu::Priority::background;
        d.label = h.label.c_str();
        made.render = s.cfg.device->create_render_pipeline(d);
        break;
    }
    case Kind::mesh: {
        gpu::MeshPipelineDesc d = h.spec.mesh;
        d.mesh = refs[0];
        d.ps = refs[1];
        d.object = refs[2];
        d.root = s.cfg.root;
        d.mode = gpu::CompileMode::async;
        d.not_ready = gpu::NotReady::skip;
        d.priority = gpu::Priority::background;
        d.label = h.label.c_str();
        made.mesh = s.cfg.device->create_mesh_pipeline(d);
        break;
    }
    case Kind::compute: {
        gpu::ComputePipelineDesc d = h.spec.compute;
        d.cs = refs[0];
        d.root = s.cfg.root;
        d.mode = gpu::CompileMode::async;
        d.not_ready = gpu::NotReady::skip;
        d.priority = gpu::Priority::background;
        d.label = h.label.c_str();
        made.compute = s.cfg.device->create_compute_pipeline(d);
        break;
    }
    }
    if (!made.any()) {
        why = "the backend refused the description";
        return false;
    }
    return true;
}

void worker_main() {
    pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
    pthread_setname_np("pcache prebuild");
    State& s = st();
    std::unique_lock lock(s.m);
    while (!s.stopping) {
        s.cv.wait_for(lock, std::chrono::milliseconds(250), [&] {
            return s.stopping || (!s.paused && !s.queue.empty() && s.in_flight.size() < s.cfg.max_in_flight);
        });
        if (s.stopping) break;
        if (s.paused || s.queue.empty() || s.in_flight.size() >= s.cfg.max_in_flight) continue;
        auto qi = s.queue.begin();
        while (qi != s.queue.end()) {
            auto t = s.table.find(std::get<3>(*qi));
            if (t == s.table.end() || startable_locked(s, *t->second)) break;
            ++qi;
        }
        if (qi == s.queue.end()) {
            s.cv.wait_for(lock, std::chrono::milliseconds(250));
            continue;
        }
        const auto key = std::get<3>(*qi);
        s.queue.erase(qi);
        auto it = s.table.find(key);
        if (it == s.table.end() || it->second->state != HeldState::queued) continue;
        Held& h = *it->second;
        if (s.direct && s.refused.count(key)) {
            h.state = HeldState::failed;
            continue;
        }
        if (entry_prebuild(s, h)) ++s.entry_started;
        h.state = HeldState::building;
        h.hold = should_hold_locked(s, h);
        if (h.hold) ++s.held_count;
        h.t_start = process_age_s();
        lock.unlock();
        std::string why;
        Made made;
        const bool ok = create_held(s, h, made, why);
        lock.lock();
        if (h.state == HeldState::adopted) {
            if (h.hold) --s.held_count;
            lock.unlock();
            made = Made{};  // a first use created its own meanwhile
            lock.lock();
            continue;
        }
        if (!ok) {
            if (h.hold) --s.held_count;
            if (why.empty()) {
                h.state = HeldState::waiting_lib;
            } else {
                h.state = HeldState::failed;
                ++s.stats.prebuild_failed;
                ++s.stats.failures[why.substr(0, 80)];
            }
            continue;
        }
        h.render = std::move(made.render);
        h.mesh = std::move(made.mesh);
        h.compute = std::move(made.compute);
        s.in_flight.push_back(&h);
    }
}

void poll_locked(State& s) {
    const double now = process_age_s();
    for (std::size_t i = 0; i < s.in_flight.size();) {
        Held& h = *s.in_flight[i];
        gpu::Pipeline* p = h.state == HeldState::adopted ? nullptr : h.pipeline();
        const gpu::PipelineState ps = p ? p->state() : gpu::PipelineState::ready;
        if (p && ps != gpu::PipelineState::ready && ps != gpu::PipelineState::failed) {
            ++i;
            continue;
        }
        s.in_flight.erase(s.in_flight.begin() + std::ptrdiff_t(i));
        s.cv.notify_all();
        if (!p) continue;
        if (ps == gpu::PipelineState::failed) {
            if (s.stats.prebuild_failed < 5) log_line("prebuild failed (%s): %s", h.label.c_str(), p->error().substr(0, 300).c_str());
            ++s.stats.prebuild_failed;
            ++s.stats.failures[p->error().substr(0, 80)];
            learn_refusal_locked(s, h.key, h.text, *p);
            h.state = HeldState::failed;
            if (h.hold) --s.held_count;
            h.release();
            continue;
        }
        ++s.stats.prebuilt;
        if (p->from_archive()) ++s.stats.prebuilt_from_archive;
        else note_cold_locked(s, h.key);
        s.stats.prebuild_seconds += now - h.t_start;
        h.state = HeldState::ready;
        h.t_ready = now;
        if (!h.hold) {
            h.release();
            h.state = HeldState::dropped;
            ++s.stats.dropped;
        }
    }
    for (std::size_t i = 0; i < s.watch.size();) {
        Watch& w = s.watch[i];
        const gpu::PipelineState ps = w.pipeline->state();
        if (ps != gpu::PipelineState::ready && ps != gpu::PipelineState::failed) {
            ++i;
            continue;
        }
        const double waited = now - w.t;
        if (ps == gpu::PipelineState::ready) {
            ++s.stats.waits;
            s.stats.wait_sum += waited;
            if (!w.adopted) ++(w.pipeline->from_archive() ? s.stats.demand_ready_from_archive : s.stats.demand_compiled);
            if (!w.pipeline->from_archive()) note_cold_locked(s, w.key);
            if (s.world_t0 > 0 && waited > s.world_wait_longest) {
                s.world_wait_longest = waited;
                s.world_wait_label = w.key;
                if (const Entry* e = s.run.find(w.key)) {
                    Spec spec;
                    if (decode(e->text, spec)) s.world_wait_label = label_of(spec);
                }
            }
            if (waited > s.stats.wait_longest) {
                s.stats.wait_longest = waited;
                auto it = s.table.find(w.key);
                s.stats.wait_longest_label = it != s.table.end() ? it->second->label : w.key;
                const Entry* e = s.run.find(w.key);
                if (e) {
                    Spec spec;
                    if (decode(e->text, spec)) s.stats.wait_longest_label = label_of(spec);
                }
            }
            char line[160];
            std::snprintf(line, sizeof line, "%.3f\twait\t%s\t%.1f ms\t%s\n", now, w.key.c_str(), waited * 1e3,
                          w.pipeline->from_archive() ? "archive" : "compiled");
            s.run_lines += line;
        } else {
            if (++s.stats.demand_failed <= 5)
                log_line("pipeline failed at first use: %s", w.pipeline->error().substr(0, 300).c_str());
            if (s.direct)
                if (const Entry* e = s.run.find(w.key)) learn_refusal_locked(s, w.key, e->text, *w.pipeline);
        }
        s.watch.erase(s.watch.begin() + std::ptrdiff_t(i));
    }
}

// A held pipeline not used within release_s of when its recording says it is first used (seconds after its phase
// began), or of being ready, is released: the archive keeps it, a later first use costs an archive lookup.
void release_unused_locked(State& s) {
    if (s.release_s <= 0) return;
    const double now = process_age_s();
    std::uint64_t n = 0;
    for (auto& [k, hp] : s.table) {
        Held& h = *hp;
        if (h.state != HeldState::ready || int(h.phase) > int(s.phase)) continue;
        const double due = int(h.phase) < int(s.phase) ? s.phase_t0[int(s.phase)] : s.phase_t0[int(h.phase)] + h.expect_rel;
        if (now < std::max(due, h.t_ready) + s.release_s) continue;
        h.release();
        h.state = HeldState::released;
        if (h.hold) --s.held_count;
        ++n;
    }
    if (n) {
        s.stats.released_unused += n;
        log_line("released %llu prebuilt pipelines unused %.0f s after their recorded first use (%llu in all, %zu held)",
                 (unsigned long long)n, s.release_s, (unsigned long long)s.stats.released_unused, s.held_count);
    }
}

void set_phase_locked(State& s, Phase p) {
    if (p == s.phase) return;
    const Phase before = s.phase;
    s.phase = p;
    s.phase_t0[int(p)] = process_age_s();
    if (p != Phase::landing) s.movie = false;
    if (p == Phase::world) {
        s.quiet_until = process_age_s() + s.quiet_s;
        s.world_t0 = s.world_next = process_age_s();
        if (s.cfg.device) gta6rt::metal::note_world_entered(s.cfg.device);
        s.world_skips0 = s.cfg.device ? s.cfg.device->stats().draws_skipped_not_ready : 0;
        s.world_first_uses0 = s.stats.first_uses;
        s.world_ready0 = s.stats.adopted_ready;
        s.world_waits0 = s.stats.waits;
    }
    log_line("phase %s -> %s at t=%.1fs", phase_name(before), phase_name(p), process_age_s());
    if (p == Phase::world && s.entry_s > 0 && s.cold_only) {
        std::size_t ready = 0, building = 0, waiting = 0;
        for (const auto& [k, h] : s.table) {
            if (h->phase != Phase::world || h->bootstrap || h->expect_rel > s.entry_s) continue;
            if (h->state == HeldState::ready) ++ready;
            else if (h->state == HeldState::building) ++building;
            else if (h->state == HeldState::queued || h->state == HeldState::waiting_lib) ++waiting;
        }
        log_line("entry prebuild (GTA6RT_METAL_PCACHE_ENTRY_S=%.0f): %llu started during the story load; at world entry "
                 "%zu ready, %zu compiling, %zu not started",
                 s.entry_s, (unsigned long long)s.entry_started, ready, building, waiting);
    }
    if (s.cfg.device) {
        const bool late = p == Phase::story_load || p == Phase::world;
        const std::uint32_t threads = std::max<std::uint32_t>(1, s.cfg.device->compile_queue_stats().active_limit);
        const char* v = std::getenv("GTA6RT_METAL_PCACHE_LATE_BACKGROUND");
        std::uint32_t bg = late ? (v ? std::uint32_t(std::atoi(v)) : 1) : std::max<std::uint32_t>(1, threads - 1);
        if (s.entry_s > 0 && s.cold_only && p == Phase::story_load) bg = std::max(bg, s.entry_background);
        if (bg) gta6rt::metal::set_compile_limits(s.cfg.device, 0, bg);
        gta6rt::metal::set_pipeline_cache_tag(s.cfg.device, phase_name(p));
    }
    for (auto& [k, h] : s.table)
        if (h->state == HeldState::dropped && int(h->phase) <= int(p) + 2) enqueue_locked(s, *h);
    write_locked(s, "phase change");
}

std::vector<std::string>& tier_dirs();

// GTA6RT_METAL_PCACHE_EVICT_S=N (5 by default, 0 = off): every N s the page-cache pages of the pipeline archives (the
// tiers, and this directory's archives untouched for 120 s) are dropped. A lookup reads its binary once; left cached,
// ~3 GiB of archive pages stay recently used and the kernel compresses the title's memory instead (spike/r27-mem).
double evict_period_s() {
    static const double v = [] {
        const char* e = std::getenv("GTA6RT_METAL_PCACHE_EVICT_S");
        return e && *e ? std::max(0.0, std::atof(e)) : 5.0;
    }();
    return v;
}

void evict_archive_pages(const std::string& own) {
    static std::uint64_t passes = 0, dropped_total = 0;
    const double t0 = process_age_s();
    const std::time_t now = std::time(nullptr);
    const std::size_t page = std::size_t(::getpagesize());
    std::vector<std::string> dirs = tier_dirs();
    dirs.push_back(own);
    std::uint64_t dropped = 0, files = 0;
    std::vector<char> in;
    for (const std::string& d : dirs) {
        DIR* dir = ::opendir(d.c_str());
        if (!dir) continue;
        while (const dirent* e = ::readdir(dir)) {
            const std::string name = e->d_name;
            constexpr std::size_t kExt = sizeof(".metalarchive") - 1;
            if (name.size() <= kExt || name.compare(name.size() - kExt, kExt, ".metalarchive") != 0) continue;
            const int fd = ::open((d + "/" + name).c_str(), O_RDONLY);
            if (fd < 0) continue;
            struct stat sb {};
            if (::fstat(fd, &sb) == 0 && sb.st_size > 0 && (d != own || now - sb.st_mtime >= 120)) {
                const std::size_t len = (std::size_t(sb.st_size) + 0x3fff) & ~std::size_t(0x3fff);
                void* m = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
                if (m != MAP_FAILED) {
                    in.assign(len / page, 0);
                    std::uint64_t resident = 0;
                    if (::mincore(m, len, in.data()) == 0)
                        for (char c : in) resident += (c & 1) ? page : 0;
                    if (resident && ::msync(m, len, MS_SYNC | MS_INVALIDATE) == 0) {
                        dropped += resident;
                        ++files;
                    }
                    ::munmap(m, len);
                }
            }
            ::close(fd);
        }
        ::closedir(dir);
    }
    dropped_total += dropped;
    if (++passes <= 3 || dropped >= (64ull << 20) || passes % 30 == 0)
        log_line("archive pages: dropped %.0f MiB from the page cache in %llu files (%.0f MiB in %llu passes), %.0f ms",
                 double(dropped) / 1048576.0, (unsigned long long)files, double(dropped_total) / 1048576.0,
                 (unsigned long long)passes, (process_age_s() - t0) * 1e3);
}

void monitor_main() {
    pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
    pthread_setname_np("pcache monitor");
    State& s = st();
    unsigned tick = 0;
    std::unique_lock lock(s.m);
    while (!s.stopping) {
        s.cv.wait_for(lock, std::chrono::milliseconds(10));
        if (s.stopping) break;
        poll_locked(s);
        ++tick;
        if (tick % 25 == 0) {
            Phase p;
            lock.unlock();
            const bool known = read_title_phase(p);
            lock.lock();
            if (known) set_phase_locked(s, p);
            const std::uint32_t level = gta6rt_governor_level ? gta6rt_governor_level() : 0;
            const bool pause = level >= 2;
            if (pause != s.paused) {
                s.paused = pause;
                log_line("prebuild %s (governor level %u)", pause ? "paused" : "resumed", level);
                s.cv.notify_all();
            }
        }
        // Every 2 s while there is something new: the world's first seconds are where runs end in a crash.
        if (tick % 200 == 0 && (s.dirty || !s.run_lines.empty())) write_locked(s, "periodic");
        if (tick % 100 == 0) release_unused_locked(s);
        // The world's first seconds: what was handed over ready, what is still compiling, draws dropped meanwhile.
        if (s.world_t0 > 0 && s.cfg.device && process_age_s() >= s.world_next) {
            const double rel = process_age_s() - s.world_t0;
            s.world_next = s.world_t0 + (rel < 14.5 ? std::floor(rel) + 1 : rel < 118 ? std::floor(rel / 5) * 5 + 5 : 1e30);
            const auto q = s.cfg.device->compile_queue_stats();
            const std::uint64_t skips = s.cfg.device->stats().draws_skipped_not_ready;
            log_line("world+%.0fs: first uses %llu (handed over ready %llu, compiled or waited for %llu), %zu of all first "
                     "uses not ready yet; first-use waits %llu, longest %.0f ms (%s); compiles running %llu, queued %llu; "
                     "backend NotReady skips %llu",
                     rel,
                     (unsigned long long)(s.stats.first_uses - s.world_first_uses0),
                     (unsigned long long)(s.stats.adopted_ready - s.world_ready0),
                     (unsigned long long)(s.stats.first_uses - s.world_first_uses0 - (s.stats.adopted_ready - s.world_ready0)),
                     s.watch.size(), (unsigned long long)(s.stats.waits - s.world_waits0), s.world_wait_longest * 1e3,
                     s.world_wait_label.empty() ? "-" : s.world_wait_label.c_str(), (unsigned long long)q.running,
                     (unsigned long long)(q.queued[0] + q.queued[1] + q.queued[2]),
                     (unsigned long long)(skips - s.world_skips0));
        }
        if (tick % 3000 == 0) log_line("%s", report_locked(s).c_str());
        if (evict_period_s() > 0 && process_age_s() >= s.evict_next) {
            s.evict_next = process_age_s() + evict_period_s();
            const std::string own = s.cfg.directory;
            lock.unlock();
            evict_archive_pages(own);
            lock.lock();
        }
        // A burst of new pipelines (the world's first seconds) is written at once, not at the next 20 s flush: runs
        // have ended there in a crash. The write holds no lock a compile needs.
        if (tick % 100 == 50 && s.cfg.device) {
            const auto pc = s.cfg.device->pipeline_cache_stats();
            if (pc.pending >= 64) {
                lock.unlock();
                std::string why;
                flush_archive(*s.cfg.device, &why, false);
                lock.lock();
            }
        }
    }
}

std::uint64_t governor_reclaim(void*, std::uint32_t level, std::uint64_t) {
    State& s = st();
    std::lock_guard lock(s.m);
    s.paused = level >= 1;
    std::uint64_t dropped = 0;
    if (level >= 2) {
        for (auto& [k, h] : s.table) {
            if (h->state != HeldState::ready) continue;
            h->release();
            h->state = HeldState::dropped;
            if (h->hold) --s.held_count;
            ++dropped;
        }
    }
    if (dropped) log_line("governor level %u: %llu held pipelines dropped (the archive keeps them)", level,
                          (unsigned long long)dropped);
    s.cv.notify_all();
    return 0;
}

void load_bootstrap(State& s, const std::string& path) {
    std::ifstream in(path);
    if (!in) return;
    std::string line;
    std::size_t keys = 0, labels = 0;
    while (std::getline(in, line)) {
        if (line.size() < 4 || line[0] == '#') continue;
        const auto t1 = line.find('\t'), t2 = line.find('\t', t1 + 1);
        if (t1 == std::string::npos || t2 == std::string::npos) continue;
        const auto phase = phase_from_name(line.substr(t1 + 1, t2 - t1 - 1));
        if (!phase) continue;
        const std::string what = line.substr(t2 + 1);
        if (line[0] == 'V') {
            s.boot_keys.emplace(what, *phase);
            ++keys;
        } else if (line[0] == 'L') {
            s.boot_labels.emplace(what, *phase);
            ++labels;
        }
    }
    log_line("bootstrap %s: %zu PSO keys (Vulkan boot manifests), %zu pipeline names (census logs)", path.c_str(), keys,
             labels);
}

template <class D>
void created_any(const std::string& pso_key, const std::string& label, const D& d, const std::string& n0,
                 const std::string& n1, bool compute) {
    State& s = st();
    if (!s.ready.load(std::memory_order_acquire)) return;
    const Phase* phase = nullptr;
    if (!pso_key.empty())
        if (auto it = s.boot_keys.find(pso_key); it != s.boot_keys.end()) phase = &it->second;
    if (!phase)
        if (auto it = s.boot_labels.find(label); it != s.boot_labels.end()) phase = &it->second;
    if (!phase) return;
    Spec spec;
    if constexpr (std::is_same_v<D, gpu::ComputePipelineDesc>)
        spec = spec_of(d, n0, s.cfg.content_key);
    else
        spec = spec_of(d, n0, n1, s.cfg.content_key);
    (void)compute;
    const std::string text = encode(spec), key = key_of(text);
    std::lock_guard lock(s.m);
    if (s.stopping || s.table.count(key)) return;
    if (++s.label_uses[label] > 4) return;
    ++s.stats.bootstrap_matched;
    add_locked(s, key, text, spec, *phase, true);
}

// A first use the refused-key memo (or the folded label memo) names: recorded, never compiled.
bool refused_locked(State& s, const std::string& key, const std::string& text, const Spec& spec, std::string* why) {
    if (!s.direct) return false;
    auto r = s.refused.find(key);
    if (r == s.refused.end()) {
        auto l = s.refused_labels.find(label_of(spec));
        if (l == s.refused_labels.end()) return false;
        r = s.refused.emplace(key, l->second).first;
        if (!s.refused_path.empty()) append_refused(s.refused_path, archive_version_text(), {key, text, l->second});
    }
    if (++s.refused_first_uses <= 8)
        log_line("%s: refused by Metal for this archive before (%s); not compiled", label_of(spec).c_str(),
                 r->second.substr(0, 160).c_str());
    note_use_locked(s, key, text, spec, "refused-earlier");
    if (why) *why = r->second;
    return true;
}

template <class P, class D>
std::unique_ptr<P> make_any(gpu::Device& device, const D& desc, const void* owner, const Spec& spec,
                            std::unique_ptr<P> Held::*member, std::unique_ptr<P> (gpu::Device::*create)(const D&),
                            std::string* refused = nullptr) {
    State& s = st();
    const std::string text = encode(spec), key = key_of(text);
    std::unique_ptr<P> out;
    bool bump = false;
    {
        std::lock_guard lock(s.m);
        if (refused_locked(s, key, text, spec, refused)) return nullptr;
        auto it = s.table.find(key);
        if (it != s.table.end()) {
            Held& h = *it->second;
            if ((h.state == HeldState::ready || h.state == HeldState::building) && h.*member) {
                out = std::move(h.*member);
                const bool ready = out->state() == gpu::PipelineState::ready;
                ++(ready ? s.stats.adopted_ready : s.stats.adopted_compiling);
                bump = !ready;
                if (h.hold) --s.held_count;
                h.state = HeldState::adopted;
                note_use_locked(s, key, text, spec, ready ? "adopted-ready" : "adopted-compiling");
                if (bump) s.watch.push_back({owner, out.get(), key, process_age_s(), true});
            } else if (h.state == HeldState::queued || h.state == HeldState::waiting_lib ||
                       h.state == HeldState::building) {
                s.queue.erase(queue_key(h));
                h.state = HeldState::adopted;
                ++s.stats.demanded_queued;
            }
        }
    }
    if (out) {
        if (bump) {
            gpu::Pipeline* p = out.get();
            device.precompile(std::span<gpu::Pipeline* const>(&p, 1), gpu::Priority::demand);
        }
        return out;
    }
    out = (device.*create)(desc);
    std::lock_guard lock(s.m);
    ++s.stats.created;
    note_use_locked(s, key, text, spec, "created");
    if (out) s.watch.push_back({owner, out.get(), key, process_age_s(), false});
    return out;
}

std::vector<std::string>& tier_dirs() {
    static auto* v = new std::vector<std::string>;
    return *v;
}

bool is_dir(const std::string& path) {
    struct stat sb {};
    return ::stat(path.c_str(), &sb) == 0 && S_ISDIR(sb.st_mode);
}

bool same_dir(const std::string& a, const std::string& b) {
    struct stat x {}, y {};
    return ::stat(a.c_str(), &x) == 0 && ::stat(b.c_str(), &y) == 0 && x.st_dev == y.st_dev && x.st_ino == y.st_ino;
}

std::vector<std::string> split_colons(const char* v) {
    std::vector<std::string> out;
    std::string cur;
    for (const char* c = v;; ++c) {
        if (*c == ':' || !*c) {
            if (!cur.empty()) out.push_back(cur);
            cur.clear();
            if (!*c) break;
        } else {
            cur += *c;
        }
    }
    return out;
}

// GTA6RT_METAL_ARCHIVE_TIERS: "off", or directories separated by ':'. Unset: the "tier" lines of the defaults manifest
// (GTA6RT_METAL_DEFAULTS, else <port>/d3d12_metal/tools/default_overlays.txt; "off": none), each when it exists, and
// its "fmix32-tier" first when the descriptor table hashes with fnv1a_fmix32 (the rule of metal_bindless.cpp's
// table_hash_kind: GTA6RT_METAL_TABLE_HASH, else the manifest's fmix32-overlay exists and is in the overlay list).
std::vector<std::string> resolve_tiers(const std::string& own) {
    std::vector<std::string> out, want;
    const char* v = std::getenv("GTA6RT_METAL_ARCHIVE_TIERS");
    if (v && std::string(v) == "off") return out;
    if (v && *v) {
        want = split_colons(v);
    } else {
        const char* root = std::getenv("GTA6RT_SOURCE_ROOT");
#ifdef GTA6RT_D3D12_METAL_PORT_ROOT
        if (!root || !*root) root = GTA6RT_D3D12_METAL_PORT_ROOT;
#endif
        const char* m = std::getenv("GTA6RT_METAL_DEFAULTS");
        const std::string manifest = m && *m ? std::string(m)
                                     : root  ? std::string(root) + "/d3d12_metal/tools/default_overlays.txt"
                                             : std::string();
        std::ifstream in(manifest == "off" ? std::string() : manifest);
        std::string fmix_overlay, fmix_tier;
        for (std::string line; std::getline(in, line);) {
            const std::size_t a = line.find_first_not_of(" \t");
            if (a == std::string::npos || line[a] == '#') continue;
            const std::size_t b = line.find_first_of(" \t", a);
            const std::size_t c = b == std::string::npos ? b : line.find_first_not_of(" \t", b);
            if (c == std::string::npos) continue;
            const std::string kw = line.substr(a, b - a);
            std::string path = line.substr(c, line.find_last_not_of(" \t\r") + 1 - c);
            if (path[0] != '/' && root) path = std::string(root) + "/" + path;
            if (kw == "tier") want.push_back(path);
            if (kw == "fmix32-overlay") fmix_overlay = path;
            if (kw == "fmix32-tier") fmix_tier = path;
        }
        const char* h = std::getenv("GTA6RT_METAL_TABLE_HASH");
        const char* ov = std::getenv("GTA6RT_METAL_SHADER_OVERLAY");
        bool fmix = false;
        if (h && *h) {
            fmix = std::string(h) == "fnv1a_fmix32" || std::string(h) == "fmix32";
        } else if (!fmix_overlay.empty() && ::access(fmix_overlay.c_str(), R_OK) == 0) {
            fmix = !ov || !*ov;
            if (!fmix)
                for (const auto& o : split_colons(ov)) fmix = fmix || same_dir(o, fmix_overlay);
        }
        if (fmix && !fmix_tier.empty()) want.insert(want.begin(), fmix_tier);
    }
    for (const auto& d : want)
        if (is_dir(d) && !same_dir(d, own)) out.push_back(d);
    return out;
}

void set_expected_rel(std::vector<Entry>& entries) {
    double t0[8];
    for (double& t : t0) t = 1e30;
    for (const Entry& e : entries) t0[int(e.phase)] = std::min(t0[int(e.phase)], e.t);
    for (Entry& e : entries) e.t -= t0[int(e.phase)];
}

constexpr const char* kRefusedHeader = "# gta6rt pcache refused 1";

struct Refusals {
    std::mutex m;
    std::string path;
    std::unordered_map<std::string, std::string> reasons;  // label -> reason; never erased (c_str() stays valid)
};

Refusals& refusals() {
    static auto* r = new Refusals;
    return *r;
}

std::string& archive_version_text() {
    static auto* v = new std::string;
    return *v;
}

bool refusal_memo_on() {
    static const bool on = [] {
        const char* v = std::getenv("GTA6RT_METAL_PCACHE_REFUSED");
        return v && v[0] == '1';
    }();
    return on;
}

// Only a refusal that depends on the shader functions alone is kept (not on targets, blend or formats).
bool function_refusal(const char* reason) { return std::strstr(reason, "Threadgroup memory") != nullptr; }

// "name0,name1" -> both names' content keys; a name may itself start with ',' (its length byte), so every comma is tried.
std::string label_content(const std::string& label, const ContentKeyFn& ck) {
    if (!ck) return "-";
    const auto key = [&](const std::string& n) {
        const std::string k = n.empty() ? std::string("-") : ck(n);
        return k.empty() || k == "-" ? std::string() : k.substr(0, 16);
    };
    for (std::size_t i = label.find(','); i != std::string::npos; i = label.find(',', i + 1)) {
        const std::string a = key(label.substr(0, i));
        if (a.empty()) continue;
        const std::string b = key(label.substr(i + 1));
        if (!b.empty()) return a + "," + b;
    }
    const std::string a = key(label);
    return a.empty() ? "-" : a;
}

std::string version_line() { return "# version " + archive_version_text(); }

// Called from start() with the content keys available: lines of another archive version, or whose shaders now have
// other content, are dropped (the file is rewritten with what is kept).
void load_refusals(const std::string& directory, const ContentKeyFn& ck) {
    Refusals& r = refusals();
    std::lock_guard lock(r.m);
    r.path = directory + "/pcache-refused.txt";
    std::ifstream in(r.path);
    if (!in) return;
    std::string line, kept;
    std::size_t dropped = 0;
    bool version_ok = false;
    while (std::getline(in, line)) {
        if (line.rfind("# version ", 0) == 0) version_ok = line == version_line();
        if (line.empty() || line[0] == '#') continue;
        const auto t1 = line.find('\t'), t2 = t1 == std::string::npos ? t1 : line.find('\t', t1 + 1);
        if (t2 == std::string::npos || !version_ok) {
            ++dropped;
            continue;
        }
        const std::string label = line.substr(0, t1);
        if (line.substr(t1 + 1, t2 - t1 - 1) != label_content(label, ck)) {
            ++dropped;
            continue;
        }
        if (r.reasons.emplace(label, line.substr(t2 + 1)).second) kept += line + "\n";
    }
    in.close();
    if (dropped || !version_ok) {
        const std::string tmp = r.path + ".tmp";
        if (FILE* f = std::fopen(tmp.c_str(), "w")) {
            std::fprintf(f, "%s\n%s\n%s", kRefusedHeader, version_line().c_str(), kept.c_str());
            std::fclose(f);
            std::rename(tmp.c_str(), r.path.c_str());
        }
    }
    log_line("refusal memo %s: %zu pipelines Metal refused in earlier runs are skipped at first use without a compile "
             "(%zu lines dropped: other archive version or shader content)",
             r.path.c_str(), r.reasons.size(), dropped);
}

// GTA6RT_METAL_PCACHE_DIRECT=1: this directory's refused-key memo (rewritten without lines of another archive key or
// shader content), the tiers' (read-only), and the round-20 label memo pcache-refused.txt (read-only, same checks as
// load_refusals) folded in: a recorded pipeline it names is refused under its key, and so is a later first use.
void load_refused_keys(State& s, const std::string& directory) {
    s.refused_path = directory + "/" + kRefusedKeysFile;
    const auto current = [&s](const Spec& spec) {
        for (int k = 0; k < 2; ++k) {
            if (spec.names[k].empty()) continue;
            const std::string ck = s.cfg.content_key ? s.cfg.content_key(spec.names[k]) : std::string("-");
            if ((ck.empty() ? std::string("-") : ck.substr(0, 16)) != spec.content[k]) return false;
        }
        return spec.split.empty() || (s.cfg.split_content && s.cfg.split_content(spec.names[0]) == spec.split);
    };
    std::size_t dropped = 0, from_tiers = 0, folded = 0;
    for (const auto& r : load_refused(s.refused_path, archive_version_text(), current, true, &dropped))
        s.refused.emplace(r.key, r.reason);
    for (const auto& d : tier_dirs())
        for (const auto& r : load_refused(d + "/" + kRefusedKeysFile, archive_version_text(), current, false))
            from_tiers += s.refused.emplace(r.key, r.reason).second;
    std::ifstream in(directory + "/pcache-refused.txt");
    bool version_ok = false;
    for (std::string line; std::getline(in, line);) {
        if (line.rfind("# version ", 0) == 0) version_ok = line == version_line();
        if (line.empty() || line[0] == '#' || !version_ok) continue;
        const auto t1 = line.find('\t'), t2 = t1 == std::string::npos ? t1 : line.find('\t', t1 + 1);
        if (t2 == std::string::npos) continue;
        const std::string label = line.substr(0, t1);
        if (line.substr(t1 + 1, t2 - t1 - 1) == label_content(label, s.cfg.content_key))
            s.refused_labels.emplace(label, line.substr(t2 + 1));
    }
    for (const auto& [k, h] : s.table) {
        if (h->bootstrap || s.refused.count(k)) continue;
        auto l = s.refused_labels.find(label_of(h->spec));
        if (l == s.refused_labels.end()) continue;
        s.refused.emplace(k, l->second);
        append_refused(s.refused_path, archive_version_text(), {k, h->text, l->second});
        ++folded;
    }
    log_line("refused-key memo %s (GTA6RT_METAL_PCACHE_DIRECT=1): %zu pipelines Metal refused are never compiled for "
             "this archive (%zu from tiers, %zu recorded ones folded from %zu round-20 labels; %zu stale lines dropped)",
             s.refused_path.c_str(), s.refused.size(), from_tiers, folded, s.refused_labels.size(), dropped);
}

// GTA6RT_METAL_PCACHE_WORLD_CHECK (default on, 0: off): one line at start on the recorded world set (this directory's
// manifest and the tiers'): how many no tier lists, how many earlier runs compiled instead of finding in an archive.
// The names go to <directory>/pcache-world-missing.txt (by recorded first use), not to the log.
void world_set_check(const State& s, const std::string& directory, const std::unordered_set<std::string>& tier_keys) {
    const char* v = std::getenv("GTA6RT_METAL_PCACHE_WORLD_CHECK");
    if (v && v[0] == '0') return;
    std::size_t world = 0, untiered = 0, cold = 0, early = 0;
    std::vector<std::tuple<double, std::string, std::string, std::string>> rows;
    for (const auto& [k, h] : s.table) {
        if (h->phase != Phase::world || h->bootstrap) continue;
        ++world;
        const bool in_tier = tier_keys.count(k) != 0, was_cold = s.cold_keys.count(k) != 0;
        untiered += !in_tier;
        cold += was_cold;
        if (in_tier && !was_cold) continue;
        early += h->expect_rel <= 20;
        rows.emplace_back(h->expect_rel, was_cold ? "compiled-earlier" : "no-tier", k, label_of(h->spec));
    }
    std::sort(rows.begin(), rows.end());
    const std::string path = directory + "/pcache-world-missing.txt";
    if (FILE* f = std::fopen(path.c_str(), "w")) {
        std::fprintf(f, "# world first use (s after the phase began)\tstate\tkey\tpipeline\n");
        for (const auto& [t, what, key, label] : rows) std::fprintf(f, "%.3f\t%s\t%s\t%s\n", t, what.c_str(), key.c_str(), label.c_str());
        std::fclose(f);
    }
    log_line("world set check: %zu recorded world pipelines; %zu in no tier manifest, %zu compiled (no archive hit) in "
             "an earlier run; %zu of those recorded in the world's first 20 s; names in %s",
             world, untiered, cold, early, path.c_str());
}

}  // namespace

const char* refused_reason(const char* label_text) {
    if (!refusal_memo_on() || !label_text) return nullptr;
    const std::string label = label_text;
    Refusals& r = refusals();
    std::lock_guard lock(r.m);
    auto it = r.reasons.find(label);
    return it == r.reasons.end() ? nullptr : it->second.c_str();
}

void note_refused(const char* label_text, const char* reason) {
    if (!refusal_memo_on() || !label_text || !*label_text || !reason || !function_refusal(reason)) return;
    const std::string label = label_text;
    {
        Refusals& r = refusals();
        std::lock_guard lock(r.m);
        if (r.reasons.count(label)) return;
    }
    std::string one = reason;
    std::replace(one.begin(), one.end(), '\n', ' ');
    std::replace(one.begin(), one.end(), '\t', ' ');
    if (one.size() > 300) one.resize(300);
    State& s = st();
    const std::string content = s.ready.load(std::memory_order_acquire) ? label_content(label, s.cfg.content_key) : "-";
    Refusals& r = refusals();
    std::lock_guard lock(r.m);
    if (!r.reasons.emplace(label, one).second) return;
    log_line("refusal memo: %s refused by Metal (%s); later first uses skip it without a compile", label.c_str(),
             one.substr(0, 160).c_str());
    if (r.path.empty() || content == "-") return;
    struct stat sb {};
    const bool fresh = ::stat(r.path.c_str(), &sb) != 0 || sb.st_size == 0;
    if (FILE* f = std::fopen(r.path.c_str(), "a")) {
        if (fresh) std::fprintf(f, "%s\n%s\n", kRefusedHeader, version_line().c_str());
        std::fprintf(f, "%s\t%s\t%s\n", label.c_str(), content.c_str(), one.c_str());
        std::fclose(f);
    }
}

bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("GTA6RT_METAL_PCACHE");
        return !v || v[0] != '0';
    }();
    return on;
}

void start(const StartConfig& config) {
    if (!enabled() || !config.device || config.directory.empty()) return;
    State& s = st();
    std::lock_guard lock(s.m);
    if (s.started) return;
    s.started = true;
    s.cfg = config;
    s.direct = direct_enabled();
    if (const char* v = std::getenv("GTA6RT_METAL_PCACHE_INFLIGHT")) s.cfg.max_in_flight = unsigned(std::atoi(v));
    if (const char* v = std::getenv("GTA6RT_METAL_PCACHE_HOLD")) s.max_hold = std::size_t(std::atol(v));
    if (const char* v = std::getenv("GTA6RT_METAL_PCACHE_QUIET_S")) s.quiet_s = std::atof(v);
    if (const char* v = std::getenv("GTA6RT_METAL_PCACHE_RELEASE_S")) s.release_s = std::atof(v);
    if (const char* v = std::getenv("GTA6RT_METAL_PCACHE_AHEAD_S")) s.ahead_s = std::atof(v);
    if (const char* v = std::getenv("GTA6RT_METAL_PCACHE_ENTRY_S")) s.entry_s = std::atof(v);
    if (const char* v = std::getenv("GTA6RT_METAL_PCACHE_ENTRY_BACKGROUND")) s.entry_background = std::uint32_t(std::max(1, std::atoi(v)));
    const char* prebuild_mode = std::getenv("GTA6RT_METAL_PCACHE_PREBUILD");
    if (prebuild_mode && *prebuild_mode && std::string(prebuild_mode) != "auto") {
        const std::string m = prebuild_mode;
        s.cold_only = m != "all";
        s.phase_window = m != "all" && m != "cold";
    }
    if (const char* v = std::getenv("GTA6RT_METAL_PCACHE_MIN_RUNS")) s.min_runs = std::uint32_t(std::max(1, std::atoi(v)));
    ::mkdir(config.directory.c_str(), 0755);
    s.manifest_path = config.directory + "/pcache-manifest.txt";
    s.cold_path = config.directory + "/pcache-cold.txt";
    {
        std::ifstream cold(s.cold_path);
        s.cold_known = bool(cold);
        for (std::string line; std::getline(cold, line);)
            if (line.size() == 16) s.cold_keys.insert(line);
    }
    // Auto (the default): the window only where its premise holds, i.e. the recorded pipelines are archive hits: an
    // earlier run in this directory listed what it compiled (pcache-cold.txt, written once a run reaches the world),
    // and the shaders are the default overlays and tier the tier was folded for. A fresh run directory, or one with
    // GTA6RT_METAL_SHADER_OVERLAY / GTA6RT_METAL_ARCHIVE_TIERS set, prebuilds everything recorded (round 14): with the
    // window, a fresh directory made ~1,200 pipelines at first use and showed black for 100 s (subcpu-b/-c1).
    if (!prebuild_mode || !*prebuild_mode || std::string(prebuild_mode) == "auto") {
        const auto set = [](const char* n) { const char* v = std::getenv(n); return v && *v; };
        const bool window = s.cold_known && !set("GTA6RT_METAL_SHADER_OVERLAY") && !set("GTA6RT_METAL_ARCHIVE_TIERS");
        s.cold_only = s.phase_window = window;
        log_line("prebuild auto: %s (%s)", window ? "window" : "all",
                 window ? "pcache-cold.txt from an earlier run, default overlays and tier"
                 : !s.cold_known ? "no pcache-cold.txt in this directory yet" : "overlays or tiers set");
    }
    {
        const std::string runs = config.directory + "/pcache-runs";
        ::mkdir(runs.c_str(), 0755);
        char stamp[32];
        const std::time_t now = std::time(nullptr);
        std::strftime(stamp, sizeof stamp, "%Y%m%d-%H%M%S", std::localtime(&now));
        s.run_path = runs + "/" + stamp + "-" + std::to_string(::getpid()) + ".tsv";
    }
    std::string error;
    struct stat sb {};
    if (::stat(s.manifest_path.c_str(), &sb) == 0) {
        if (!s.prior.load(s.manifest_path, &error)) {
            const std::string aside = s.manifest_path + ".unreadable";
            std::rename(s.manifest_path.c_str(), aside.c_str());
            log_line("%s; moved to %s, starting a new manifest", error.c_str(), aside.c_str());
            s.prior = Manifest{};
        }
    }
    std::size_t bad = 0, rekeyed = 0;
    std::unordered_set<std::string> tier_keys;
    auto add_all = [&](std::vector<Entry> entries, std::unordered_set<std::string>* keys) {
        std::vector<Entry> rel = entries;
        set_expected_rel(rel);
        std::size_t added = 0;
        for (std::size_t i = 0; i < entries.size(); ++i) {
            Entry& e = entries[i];
            Spec spec;
            if (!decode(e.text, spec, &error)) {
                ++bad;
                continue;
            }
            bool changed = false;
            if (!spec.split.empty() || spec.dual) {
                if (!s.direct) {
                    ++s.variant_skipped;
                    continue;
                }
                if (!spec.split.empty()) {
                    const std::string now = s.cfg.split_content ? s.cfg.split_content(spec.names[0]) : std::string();
                    if (now.empty()) {
                        ++s.variant_skipped;
                        continue;
                    }
                    changed = now != spec.split;
                    spec.split = now;
                }
            }
            // A shader the store (or an overlay) now has at another content key: prebuild what a first use will ask for.
            for (int k = 0; k < 2; ++k) {
                if (spec.names[k].empty() || !s.cfg.content_key) continue;
                const std::string ck = s.cfg.content_key(spec.names[k]).substr(0, 16);
                if (!ck.empty() && ck != "-" && ck != spec.content[k]) {
                    spec.content[k] = ck;
                    changed = true;
                }
            }
            if (changed) {
                e.text = encode(spec);
                e.key = key_of(e.text);
                ++rekeyed;
            }
            if (keys) keys->insert(e.key);
            const bool fresh = !s.table.count(e.key);
            Held& h = add_locked(s, e.key, e.text, spec, e.phase, false);
            // Re-keyed entries are archive hits too when the tier was rebuilt over the current catalog (ten-g: 2,597
            // of 2,597 prebuilt from the archive, 2,357 of them re-keyed), so the window mode makes them at first use.
            if ((!changed || s.phase_window) && !s.cold_keys.count(e.key)) h.archived = true;
            h.runs = std::max(h.runs, e.runs);
            if (!fresh) {
                h.expect_rel = std::min(h.expect_rel, rel[i].t);
                continue;
            }
            h.seq = std::uint64_t(rel[i].t * 1000);
            h.expect_rel = rel[i].t;
            ++added;
        }
        return added;
    };
    add_all(s.prior.ordered(), nullptr);
    // Tiers (read-only, open_archive): their manifest is prebuilt like this directory's, but never written here.
    for (const std::string& d : tier_dirs()) {
        Manifest tier;
        std::string terr;
        const std::string path = is_dir(d) && ::access((d + "/pcache-tier.txt").c_str(), R_OK) == 0
                                     ? d + "/pcache-tier.txt"
                                     : d + "/pcache-manifest.txt";
        if (::access(path.c_str(), R_OK) != 0) continue;
        if (!tier.load(path, &terr)) {
            log_line("tier manifest %s not used: %s", path.c_str(), terr.c_str());
            continue;
        }
        const std::size_t added = add_all(tier.ordered(), &tier_keys);
        s.stats.tier_entries += added;
        log_line("tier manifest %s: %zu pipelines, %zu not in this directory's manifest", path.c_str(), tier.size(), added);
    }
    world_set_check(s, config.directory, tier_keys);
    if (refusal_memo_on()) load_refusals(config.directory, s.cfg.content_key);
    if (s.direct) load_refused_keys(s, config.directory);
    else if (s.variant_skipped)
        log_line("%llu recorded split64 / dual-source pipelines not prebuilt (GTA6RT_METAL_PCACHE_DIRECT unset: they "
                 "are created at first use as before); the manifest keeps them",
                 (unsigned long long)s.variant_skipped);
    s.queue.clear();
    for (auto& [k, h] : s.table) {
        if (s.direct && s.refused.count(k)) {
            h->state = HeldState::failed;
            continue;
        }
        if ((s.cold_only || h->runs < s.min_runs) && h->archived) {
            h->state = HeldState::on_demand;
            ++s.stats.on_demand;
            continue;
        }
        s.queue.emplace(queue_key(*h));
    }
    load_bootstrap(s, config.directory + "/pcache-bootstrap.txt");
    if (rekeyed) log_line("%zu recorded pipelines re-keyed to the shaders' current content keys", rekeyed);
    if (!s.cold_keys.empty()) log_line("%zu pipelines compiled, not found in an archive, in earlier runs (%s)", s.cold_keys.size(), s.cold_path.c_str());
    log_line("manifest %s: %zu pipelines%s; prebuilding in phase order, %u at a time, holding up to %zu, %.0f s ahead of "
             "recorded first use, released %.0f s after it unused", s.manifest_path.c_str(),
             s.prior.size(), bad ? (" (" + std::to_string(bad) + " unreadable)").c_str() : "", s.cfg.max_in_flight,
             s.max_hold, s.ahead_s, s.release_s);
    if (s.cold_only || s.min_runs > 1)
        log_line("%s: %llu pipelines an archive lists are made at their first use, %zu prebuilt%s",
                 s.phase_window ? "prebuild window (GTA6RT_METAL_PCACHE_PREBUILD unset; =all: everything recorded)"
                 : s.cold_only  ? "GTA6RT_METAL_PCACHE_PREBUILD=cold"
                                : "GTA6RT_METAL_PCACHE_MIN_RUNS (fewer runs at first use)",
                 (unsigned long long)s.stats.on_demand, s.queue.size(),
                 s.phase_window ? " when their recorded first use is in the current phase window" : "");
    if (gta6rt_governor_register) gta6rt_governor_register(GTA6RT_GOV_COMPILE_SHRINK, "pcache prebuild", governor_reclaim, nullptr);
    s.worker = std::thread(worker_main);
    s.monitor = std::thread(monitor_main);
    s.ready.store(true, std::memory_order_release);
}

void flush(const char* why) {
    State& s = st();
    std::lock_guard lock(s.m);
    if (!s.started) return;
    poll_locked(s);
    write_locked(s, why);
    log_line("%s (%s)", report_locked(s).c_str(), why);
}

void stop() {
    State& s = st();
    {
        std::lock_guard lock(s.m);
        if (!s.started || s.stopping) return;
        s.stopping = true;
        s.ready.store(false);
        write_locked(s, "stop");
    }
    s.cv.notify_all();
    if (s.worker.joinable()) s.worker.join();
    if (s.monitor.joinable()) s.monitor.join();
    std::lock_guard lock(s.m);
    s.watch.clear();
    s.in_flight.clear();
    for (auto& [k, h] : s.table) h->release();
}

void created(const void*, const std::string& pso_key, const std::string& label, const gpu::RenderPipelineDesc& d,
             const std::string& vs, const std::string& ps) {
    created_any(pso_key, label, d, vs, ps, false);
}
void created(const void*, const std::string& pso_key, const std::string& label, const gpu::MeshPipelineDesc& d,
             const std::string& ms, const std::string& ps) {
    created_any(pso_key, label, d, ms, ps, false);
}
void created(const void*, const std::string& pso_key, const std::string& label, const gpu::ComputePipelineDesc& d,
             const std::string& cs) {
    created_any(pso_key, label, d, cs, std::string(), true);
}

std::unique_ptr<gpu::RenderPipeline> make_render(gpu::Device& device, const gpu::RenderPipelineDesc& desc,
                                                 const void* owner, const std::string& vs, const std::string& ps) {
    State& s = st();
    if (!s.ready.load(std::memory_order_acquire)) return device.create_render_pipeline(desc);
    return make_any(device, desc, owner, spec_of(desc, vs, ps, s.cfg.content_key), &Held::render,
                    &gpu::Device::create_render_pipeline);
}

std::unique_ptr<gpu::MeshPipeline> make_mesh(gpu::Device& device, const gpu::MeshPipelineDesc& desc, const void* owner,
                                             const std::string& ms, const std::string& ps) {
    State& s = st();
    if (!s.ready.load(std::memory_order_acquire)) return device.create_mesh_pipeline(desc);
    return make_any(device, desc, owner, spec_of(desc, ms, ps, s.cfg.content_key), &Held::mesh,
                    &gpu::Device::create_mesh_pipeline);
}

std::unique_ptr<gpu::ComputePipeline> make_compute(gpu::Device& device, const gpu::ComputePipelineDesc& desc,
                                                   const void* owner, const std::string& cs) {
    State& s = st();
    if (!s.ready.load(std::memory_order_acquire)) return device.create_compute_pipeline(desc);
    return make_any(device, desc, owner, spec_of(desc, cs, s.cfg.content_key), &Held::compute,
                    &gpu::Device::create_compute_pipeline);
}

bool direct_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("GTA6RT_METAL_PCACHE_DIRECT");
        return v && v[0] == '1';
    }();
    return on;
}

std::unique_ptr<gpu::RenderPipeline> make_render(gpu::Device& device, const gpu::RenderPipelineDesc& desc,
                                                 const void* owner, const std::string& vs, const std::string& ps,
                                                 const Variant& variant, std::string* refused) {
    State& s = st();
    if (!s.ready.load(std::memory_order_acquire) || (variant.any() && !s.direct))
        return device.create_render_pipeline(desc);
    if (!variant.split.empty()) {
        log_line("a render pipeline with a split64 variant (%s): not recorded", vs.c_str());
        return device.create_render_pipeline(desc);
    }
    Spec spec = spec_of(desc, vs, ps, s.cfg.content_key);
    spec.dual = variant.dual;
    return make_any(device, desc, owner, spec, &Held::render, &gpu::Device::create_render_pipeline, refused);
}

std::unique_ptr<gpu::MeshPipeline> make_mesh(gpu::Device& device, const gpu::MeshPipelineDesc& desc, const void* owner,
                                             const std::string& ms, const std::string& ps, const Variant& variant,
                                             std::string* refused) {
    State& s = st();
    if (!s.ready.load(std::memory_order_acquire) || (variant.any() && !s.direct))
        return device.create_mesh_pipeline(desc);
    Spec spec = spec_of(desc, ms, ps, s.cfg.content_key);
    spec.split = variant.split;
    spec.dual = variant.dual;
    return make_any(device, desc, owner, spec, &Held::mesh, &gpu::Device::create_mesh_pipeline, refused);
}

std::unique_ptr<gpu::ComputePipeline> make_compute(gpu::Device& device, const gpu::ComputePipelineDesc& desc,
                                                   const void* owner, const std::string& cs, std::string* refused) {
    State& s = st();
    if (!s.ready.load(std::memory_order_acquire)) return device.create_compute_pipeline(desc);
    return make_any(device, desc, owner, spec_of(desc, cs, s.cfg.content_key), &Held::compute,
                    &gpu::Device::create_compute_pipeline, refused);
}

void forget(const void* owner) {
    State& s = st();
    if (!s.started) return;
    std::lock_guard lock(s.m);
    std::erase_if(s.watch, [owner](const Watch& w) { return w.owner == owner; });
}

Counters counters() {
    State& s = st();
    std::lock_guard lock(s.m);
    poll_locked(s);
    Counters c;
    const auto& t = s.stats;
    c.first_uses = t.first_uses;
    c.adopted_ready = t.adopted_ready;
    c.adopted_compiling = t.adopted_compiling;
    c.created = t.created;
    c.prebuilt = t.prebuilt;
    c.prebuilt_from_archive = t.prebuilt_from_archive;
    c.prebuild_failed = t.prebuild_failed;
    c.bootstrap_matched = t.bootstrap_matched;
    c.waits = t.waits;
    c.queued = s.queue.size() + s.in_flight.size();
    c.wait_longest = t.wait_longest;
    c.wait_sum = t.wait_sum;
    c.refused_first_uses = s.refused_first_uses;
    c.refused_learned = s.refused_learned;
    c.refused_known = s.refused.size();
    return c;
}

gpu::Status open_archive(gpu::Device& device, const std::string& directory, const std::string& version, bool load,
                         std::string* log) {
    gpu::PipelineCacheDesc pc;
    pc.directory = directory.c_str();
    tier_dirs() = resolve_tiers(directory);
    pc.read_only = tier_dirs();
    pc.translator_version = version;
    pc.load = load;
    if (const char* v = std::getenv("GTA6RT_METAL_PCACHE_SHARD_MB")) pc.shard_bytes = std::uint64_t(std::atof(v) * 1e6);
    std::string error;
    const gpu::Status status = device.open_pipeline_cache(pc, &error);
    const auto stats = device.pipeline_cache_stats();
    archive_version_text() = stats.key.empty() ? version : stats.key;
    std::replace(archive_version_text().begin(), archive_version_text().end(), '\n', ' ');
    if (log) {
        char buf[200];
        std::snprintf(buf, sizeof buf, " (%u shards, %llu bytes, %.3f s, %u threads%s)", stats.shards,
                      static_cast<unsigned long long>(stats.file_bytes), stats.load_seconds, stats.load_threads,
                      stats.shards_unreadable ? (", " + std::to_string(stats.shards_unreadable) + " unreadable moved aside").c_str() : "");
        *log = stats.path + "-*: " + gpu::status_name(status) + (stats.loaded ? ", loaded" : ", new") + buf;
        for (const auto& d : tier_dirs()) *log += "; read-only tier " + d;
        if (status != gpu::Status::ok) *log += ": " + error;
    }
    return status;
}

std::string opened_archive_key() { return archive_version_text(); }

// Each flush writes what was added since the last one as a new shard file; a failed write loses that shard only
// (port/metal never overwrites a written shard and drops a shard that failed to serialise from its lookups).
// when_idle is kept for callers; GTA6RT_METAL_PCACHE_FLUSH_WHEN_IDLE=1 restores the old deferral.
gpu::Status flush_archive(gpu::Device& device, std::string* error, bool when_idle) {
    static std::mutex m;
    static double last = 0;
    static std::uint64_t deferred = 0, failures = 0;
    std::lock_guard lock(m);
    const double now = process_age_s();
    static const bool defer = [] {
        const char* v = std::getenv("GTA6RT_METAL_PCACHE_FLUSH_WHEN_IDLE");
        return v && v[0] == '1';
    }();
    if (when_idle && defer && now - last < 120) {
        const auto q = device.compile_queue_stats();
        if (q.running || q.queued[0] || q.queued[1] || q.queued[2]) {
            if (++deferred <= 3 || deferred % 20 == 0)
                log_line("archive flush deferred: %llu compiles running, %llu queued (%llu deferrals so far)",
                         (unsigned long long)q.running, (unsigned long long)(q.queued[0] + q.queued[1] + q.queued[2]),
                         (unsigned long long)deferred);
            return gpu::Status::not_ready;
        }
    }
    last = now;
    const auto before = device.pipeline_cache_stats();
    std::string why;
    const gpu::Status st = device.flush_pipeline_cache(&why);
    const auto after = device.pipeline_cache_stats();
    if (st != gpu::Status::ok && st != gpu::Status::not_ready) {
        if (++failures <= 5)
            log_line("archive shard not written (%s); %llu pipelines lost from this run's archive, the files on disk "
                     "are unchanged", why.substr(0, 300).c_str(), (unsigned long long)before.pending);
    } else if (after.shards > before.shards) {
        log_line("archive shard written at t=%.0fs: %llu pipelines, %llu bytes in %.2f s with no compile lock held; %u "
                 "shards, %llu bytes on disk",
                 now, (unsigned long long)(after.written - before.written),
                 (unsigned long long)(after.file_bytes - before.file_bytes), after.serialize_seconds, after.shards,
                 (unsigned long long)after.file_bytes);
    }
    if (error) *error = why;
    return st;
}

std::string report() {
    State& s = st();
    std::lock_guard lock(s.m);
    return report_locked(s);
}

}  // namespace gta6rt::pcache
