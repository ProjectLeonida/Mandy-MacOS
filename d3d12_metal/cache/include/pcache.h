#pragma once

// Pipeline cache for the native Metal path (port/d3d12_metal/cache, STATUS-cache.md).
//
// Recorder: every pipeline the title uses is written to a manifest in first-use order with its phase and time, keyed
// by a canonical text of everything the backend pipeline is made from (codec below). Manifests merge across runs.
// Prebuild: at start-up the manifest's pipelines are created on background compile slots (never a title thread) into
// the backend's MTLBinaryArchive; a pipeline the title then asks for is handed over (adopted) instead of compiled.
// prepare_shaders builds the same archive offline from the manifest (d3d12_metal/tools/prepare_shaders.cpp).
//
// GTA6RT_METAL_PCACHE=0: no recorder, no prebuild; the make_* calls create exactly what they are given.

#include <gta6rt_metal/gpu.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace gta6rt::pcache {

enum class Kind : std::uint8_t { render = 'R', mesh = 'M', compute = 'C' };

enum class Phase : std::uint8_t { boot = 0, landing, movie, first_run, story_load, world, count };
const char* phase_name(Phase p);
std::optional<Phase> phase_from_name(const std::string& s);

// Shader name -> the store's content key ("-" when the store does not have it).
using ContentKeyFn = std::function<std::string(const std::string& name)>;

// One pipeline as data: kind, shader names (stage 0: vs/ms/cs, stage 1: ps or empty) and the backend description
// without libraries, root layout, compile mode, priority or label.
// Variants (GTA6RT_METAL_PCACHE_DIRECT=1; encoded only when set, so a plain pipeline's text and key do not change):
// split: a mesh pipeline of the split64 route (stage 0 is the store's split mesh library plus its object library),
// identified by split_content(); dual: the pixel shader is the dual-source build of names[1].
struct Spec {
    Kind kind = Kind::render;
    std::string names[2];
    std::string content[2];
    gpu::RenderPipelineDesc render;
    gpu::MeshPipelineDesc mesh;
    gpu::ComputePipelineDesc compute;
    std::string split;
    bool dual = false;
};

std::string encode(const Spec& spec);
bool decode(const std::string& text, Spec& out, std::string* error = nullptr);
std::string key_of(const std::string& text);  // 16 hex digits, FNV-1a 64 of the text

Spec spec_of(const gpu::RenderPipelineDesc& d, const std::string& vs, const std::string& ps, const ContentKeyFn& ck);
Spec spec_of(const gpu::MeshPipelineDesc& d, const std::string& ms, const std::string& ps, const ContentKeyFn& ck);
Spec spec_of(const gpu::ComputePipelineDesc& d, const std::string& cs, const ContentKeyFn& ck);

struct Variant {
    std::string split;  // split_content() of the split64 route, empty: none
    bool dual = false;
    bool any() const { return !split.empty() || dual; }
};
// "<chunks>.<vmax>.<pmax>.<mesh lib>.<object lib>": a library is its content-addressed file name (16 characters).
std::string split_content(int chunks, int vmax, int pmax, const std::string& mesh_metallib,
                          const std::string& object_metallib);
// GTA6RT_METAL_PCACHE_DIRECT=1: split64 and dual-source pipelines are recorded, prebuilt and archived like the others,
// and a pipeline Metal refused for a property of its functions is never compiled again for this archive.
bool direct_enabled();

// Refused-key memo: <archive dir>/pcache-refused-keys.txt, a header, "# version <archive key>", then
// key<TAB>text<TAB>reason. load_refused keeps the lines of `version` whose key matches its text and whose text
// decodes to a spec `current` accepts (the shaders' content keys now); with `rewrite` the file is rewritten without
// the others.
struct Refused {
    std::string key, text, reason;
};
constexpr const char* kRefusedKeysFile = "pcache-refused-keys.txt";
std::vector<Refused> load_refused(const std::string& path, const std::string& version,
                                  const std::function<bool(const Spec&)>& current, bool rewrite,
                                  std::size_t* dropped = nullptr);
bool append_refused(const std::string& path, const std::string& version, const Refused& r);
// Deterministic refusals only: Metal's limit errors after a compile, threadgroup memory in any wording.
bool function_refusal(gpu::Status status, const gpu::PipelineLimit& limit, const std::string& error);

// ---- manifest ----

struct Entry {
    std::string key;
    Phase phase = Phase::boot;
    double t = 0;            // seconds since process start at first use (in the run that gave `phase`)
    std::uint32_t runs = 1;  // runs that used it
    std::string text;        // encode(Spec)
};

class Manifest {
public:
    static constexpr const char* kHeader = "# gta6rt pcache manifest 1";
    bool load(const std::string& path, std::string* error = nullptr);
    bool save(const std::string& path, std::string* error = nullptr) const;  // tmp + fsync + rename
    // Union; an entry keeps its earliest phase (and that run's time); runs add up when `new_run`.
    void merge(const Manifest& other, bool new_run);
    void note(const Entry& e);  // this run: first use only
    std::vector<Entry> ordered() const;  // by phase, then time
    std::size_t size() const { return entries_.size(); }
    const Entry* find(const std::string& key) const;

private:
    std::vector<Entry> entries_;
    std::vector<std::pair<std::string, std::size_t>> index_;  // sorted by key
    std::size_t lookup(const std::string& key) const;
    void reindex();
};

// Archive key part this module adds: shader translator/recipe fingerprint and catalog format. The backend adds
// GPU name, OS version and build, and process arch (port/metal open_pipeline_cache).
std::string archive_version(const std::string& port_root, const std::string& catalog_manifest);

// Opens the archive shards with this key in `directory` (all of them, read-only) and starts an in-memory shard for
// new pipelines. A shard Metal cannot read is moved aside to <file>.unreadable by the backend. `log` gets one line.
// Tiers: the shards of GTA6RT_METAL_ARCHIVE_TIERS (dirs separated by ':', or "off"; default <port>/build/pc7/arch-world
// when it exists) are looked up too, read-only, and start() prebuilds their pcache-tier.txt (else pcache-manifest.txt).
// GTA6RT_METAL_PCACHE_RELEASE_S (30): a prebuilt pipeline unused that long after its recorded first use is released.
// GTA6RT_METAL_PCACHE_AHEAD_S (10, 0 = no limit): a recorded pipeline is prebuilt at most that long before its
// recorded first use (a later phase's from that phase's start).
// GTA6RT_METAL_PCACHE_PREBUILD: window: a pipeline an archive or tier lists is made at its first use (an archive hit);
// pipelines compiled in earlier runs (pcache-cold.txt) are prebuilt within the current phase's window; cold: no window;
// all: every recorded pipeline is prebuilt (the round-14 behaviour; ~660 never used). Unset/auto (default since round
// 15): window when this directory has a pcache-cold.txt from an earlier run and neither GTA6RT_METAL_SHADER_OVERLAY nor
// GTA6RT_METAL_ARCHIVE_TIERS is set, else all.
gpu::Status open_archive(gpu::Device& device, const std::string& directory, const std::string& version, bool load,
                         std::string* log);
// The key of the archive open_archive opened last (one line): the refusal memos' version.
std::string opened_archive_key();

// Writes what was added since the last flush as a new shard (port/metal: serialised with no compile lock held, to
// .tmp, re-opened, then linked under a new name, so a file on disk is never overwritten). A failed write loses only
// that shard. when_idle: ignored unless GTA6RT_METAL_PCACHE_FLUSH_WHEN_IDLE=1 (the old deferral while compiles run).
gpu::Status flush_archive(gpu::Device& device, std::string* error, bool when_idle = false);

// ---- in-process recorder and prebuild (the D3D12 layer's hooks) ----

struct Library {
    gpu::ShaderLibrary* library = nullptr;  // owned by the caller's store, alive for the process
    std::string entry;
    bool pending = false;  // being built; `ready` runs later
    std::string error;
};
// Name + stage ("vs", "ps", "ms", "cs") -> library; ready() is called once a pending build ends.
using LibraryFn = std::function<Library(const std::string& name, const char* stage, std::function<void()> ready)>;

struct StartConfig {
    gpu::Device* device = nullptr;
    const gpu::RootLayout* root = nullptr;
    LibraryFn libraries;
    ContentKeyFn content_key;
    std::string directory;        // beside the archive: pcache-manifest.txt, pcache-bootstrap.txt
    unsigned max_in_flight = 4;   // prebuilt pipelines queued or compiling at once (port/metal runs at most its background limit)
    // GTA6RT_METAL_PCACHE_DIRECT=1: a mesh shader's split_content() now, empty when it has no split64 route. Variant
    // libraries are asked of `libraries` with the stages "ms+split", "os+split" (the object stage) and "ps+dual".
    std::function<std::string(const std::string& name)> split_content;
};

bool enabled();
void start(const StartConfig& config);
void stop();
void flush(const char* why);  // writes the manifest now (also every 2 s while it grows and at every phase change)

// PSO creation (bootstrap triggers: the Vulkan boot manifest's PSO keys, census pipeline names). Cheap when unmatched.
void created(const void* owner, const std::string& pso_key, const std::string& label, const gpu::RenderPipelineDesc& d,
             const std::string& vs, const std::string& ps);
void created(const void* owner, const std::string& pso_key, const std::string& label, const gpu::MeshPipelineDesc& d,
             const std::string& ms, const std::string& ps);
void created(const void* owner, const std::string& pso_key, const std::string& label, const gpu::ComputePipelineDesc& d,
             const std::string& cs);

// First use (ensure_built / ensure_rect): a prebuilt pipeline when there is one (pushed to the front of the compile
// queue if it is not ready), else device.create_*(desc). Records the first use either way.
std::unique_ptr<gpu::RenderPipeline> make_render(gpu::Device& device, const gpu::RenderPipelineDesc& desc,
                                                 const void* owner, const std::string& vs, const std::string& ps);
std::unique_ptr<gpu::MeshPipeline> make_mesh(gpu::Device& device, const gpu::MeshPipelineDesc& desc, const void* owner,
                                             const std::string& ms, const std::string& ps);
std::unique_ptr<gpu::ComputePipeline> make_compute(gpu::Device& device, const gpu::ComputePipelineDesc& desc,
                                                   const void* owner, const std::string& cs);
// With a variant and the refused-key memo (GTA6RT_METAL_PCACHE_DIRECT=1): null with `refused` set, and no compile,
// for a pipeline Metal refused before. Unset: a variant pipeline is created as given and not recorded (the old path).
std::unique_ptr<gpu::RenderPipeline> make_render(gpu::Device& device, const gpu::RenderPipelineDesc& desc,
                                                 const void* owner, const std::string& vs, const std::string& ps,
                                                 const Variant& variant, std::string* refused);
std::unique_ptr<gpu::MeshPipeline> make_mesh(gpu::Device& device, const gpu::MeshPipelineDesc& desc, const void* owner,
                                             const std::string& ms, const std::string& ps, const Variant& variant,
                                             std::string* refused);
std::unique_ptr<gpu::ComputePipeline> make_compute(gpu::Device& device, const gpu::ComputePipelineDesc& desc,
                                                   const void* owner, const std::string& cs, std::string* refused);
// The owner (a PSO) is going away: its pipelines leave the stall watch.
void forget(const void* owner);

// Refusal memo (GTA6RT_METAL_PCACHE_REFUSED=1; off: refused_reason is always null and note_refused does nothing).
// A pipeline Metal refused for a property of its shader functions alone (threadgroup memory over the device limit) is
// kept by label (shader names; the stores' content keys and the archive version guard it) in
// <directory>/pcache-refused.txt, so a later first use with that label is skipped without a compile, in this run and
// the next ones. refused_reason: the recorded reason (stable for the process) or null.
const char* refused_reason(const char* label);
void note_refused(const char* label, const char* reason);

struct Counters {
    std::uint64_t first_uses = 0, adopted_ready = 0, adopted_compiling = 0, created = 0, prebuilt = 0,
                  prebuilt_from_archive = 0, prebuild_failed = 0, bootstrap_matched = 0, waits = 0, queued = 0;
    std::uint64_t refused_first_uses = 0, refused_learned = 0, refused_known = 0;
    double wait_longest = 0, wait_sum = 0;
};
Counters counters();
std::string report();

}  // namespace gta6rt::pcache
