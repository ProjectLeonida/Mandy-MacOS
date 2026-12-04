#include "metal_present_planes.h"

#include "present_dump.h"
#include "upscale.h"
#include "../shims/value_wait_tally.h"

#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace leonida {

namespace {
constexpr std::int32_t kOk = 0;
constexpr std::int32_t kFail = std::int32_t(0x80004005u);           // E_FAIL
constexpr std::int32_t kInvalidArg = std::int32_t(0x80070057u);     // E_INVALIDARG
constexpr std::int32_t kDeviceRemoved = std::int32_t(0x887A0005u);  // DXGI_ERROR_DEVICE_REMOVED
}  // namespace

// GTA6RT_METAL_WORLD_PRESENT_DUMP=dir[,every[,count[,first]]]: once the scene probe has seen an upscaled frame (the
// world; with `first`, that many upscaled frames), every `every`-th presented frame (default 10) is written as
// dir/world_present_<frame>.png, `count` times (default 6).
struct MetalPresenter::Dump {
    present_dump::PresentDump writer;
    std::vector<std::uint8_t> pixels;
    std::string world_dir;
    std::uint64_t world_every = 10, world_count = 6, world_done = 0, world_seen = 0, world_first = 1;
    Dump() {
        const char* v = std::getenv("GTA6RT_METAL_WORLD_PRESENT_DUMP");
        if (!v || !*v) return;
        std::string s = v;
        const std::size_t c = s.find(',');
        world_dir = s.substr(0, c);
        if (c != std::string::npos) {
            unsigned long long e = 0, n = 0, f = 0;
            const int got = std::sscanf(s.c_str() + c + 1, "%llu,%llu,%llu", &e, &n, &f);
            if (got >= 1 && e) world_every = e;
            if (got >= 2) world_count = n;
            if (got >= 3 && f) world_first = f;
        }
        ::mkdir(world_dir.c_str(), 0755);
    }
    bool world_due(SceneProbe* scene) {
        if (world_dir.empty() || world_done >= world_count || !scene || scene->upscaled_frames() < world_first)
            return false;
        return world_seen++ % world_every == 0;
    }
};

// GTA6RT_METAL_PRESENT_CHECK=1[,dir]: once the host upscaler has run (the world), plane 0 of every present is copied
// to a shared buffer behind the present and inspected when that copy's fence completes, so the present path never
// waits for the GPU. A present is black when under 5% of its texels have a channel >= 4, dark when its mean luma < 8.
struct MetalPresenter::Check {
    struct Slot {
        std::unique_ptr<gpu::Buffer> buffer;
        std::unique_ptr<gpu::CommandList> list;
        std::uint32_t width = 0, height = 0, pitch = 0;
        std::uint64_t present = 0, upscaled = 0;
        std::atomic<bool> busy{false};
    };
    struct State {
        std::mutex mutex;
        std::string dir;
        std::uint64_t checked = 0, black = 0, dark = 0, run = 0, longest = 0, missed = 0, dumped_black = 0, idle = 0;
        std::uint64_t banded = 0, lit_checked = 0;
        std::array<Slot, 3> slots;
    };

    // A full-width horizontal band (spike r14-stencil stripe.py's smear test at half resolution): the share of sampled
    // columns whose grey level differs by more than 35, with one sign, from the rows 16 above and 16 below; the
    // highest row share and its row. Calibrated on dumped presents: band 0.34-0.77, clean 0.14-0.25.
    static double band_score(const std::uint8_t* px, std::uint32_t width, std::uint32_t height, std::uint32_t pitch,
                             std::uint32_t& at_row) {
        const std::uint32_t w = width / 2, h = height / 2;
        at_row = 0;
        if (w < 16 || h < 32) return 0.0;
        std::vector<std::int16_t> grey(std::size_t(w) * h);
        for (std::uint32_t y = 0; y < h; ++y) {
            const std::uint8_t* row = px + std::size_t(2 * y) * pitch;
            for (std::uint32_t x = 0; x < w; ++x) {
                const std::uint8_t* p = row + std::size_t(2 * x) * 4;
                grey[std::size_t(y) * w + x] = std::int16_t((p[0] + 2 * p[1] + p[2]) / 4);
            }
        }
        double best = 0.0;
        for (std::uint32_t y = 8; y + 8 < h; ++y) {
            std::uint32_t n = 0;
            const std::int16_t* v = &grey[std::size_t(y) * w];
            const std::int16_t* a = v - std::size_t(8) * w;
            const std::int16_t* b = v + std::size_t(8) * w;
            for (std::uint32_t x = 0; x < w; ++x) {
                const int da = v[x] - a[x], db = v[x] - b[x];
                n += (da > 35 && db > 35) || (da < -35 && db < -35);
            }
            const double share = double(n) / double(w);
            if (share > best) best = share, at_row = 2 * y;
        }
        return best;
    }
    std::shared_ptr<State> state;
    std::unique_ptr<gpu::Fence> fence;
    std::uint64_t value = 0, last_upscaled = 0;
    bool told_format = false;

    static std::unique_ptr<Check> create(gpu::Device& device) {
        const char* v = std::getenv("GTA6RT_METAL_PRESENT_CHECK");
        if (!v || !*v || *v == '0') return nullptr;
        auto c = std::make_unique<Check>();
        c->state = std::make_shared<State>();
        if (const char* comma = std::strchr(v, ',')) {
            c->state->dir = comma + 1;
            ::mkdir(c->state->dir.c_str(), 0755);
        }
        c->fence = device.create_fence(0);
        if (!c->fence) return nullptr;
        std::fprintf(stderr, "[rt] d3d12-metal present check: plane 0 of every world present is inspected%s%s\n",
                     c->state->dir.empty() ? "" : "; black ones and every 20th written to ", c->state->dir.c_str());
        return c;
    }

    static void inspect(State& s, Slot& slot) {
        const auto* px = static_cast<const std::uint8_t*>(slot.buffer->cpu_pointer());
        const std::uint64_t n = std::uint64_t(slot.width) * slot.height;
        std::uint64_t lit = 0;
        double sum[3] = {0, 0, 0};
        for (std::uint32_t y = 0; y < slot.height; ++y) {
            const std::uint8_t* row = px + std::size_t(y) * slot.pitch;
            for (std::uint32_t x = 0; x < slot.width; ++x) {
                const std::uint8_t* p = row + std::size_t(x) * 4;
                lit += std::max({p[0], p[1], p[2]}) >= 4;
                sum[0] += p[0], sum[1] += p[1], sum[2] += p[2];
            }
        }
        const double share = n ? double(lit) / double(n) : 0.0;
        const double m0 = sum[0] / double(n ? n : 1), m1 = sum[1] / double(n ? n : 1), m2 = sum[2] / double(n ? n : 1);
        const double luma = 0.2126 * m0 + 0.7152 * m1 + 0.0722 * m2;
        const bool black = share < 0.05, dark = !black && luma < 8.0;
        std::uint32_t band_row = 0;
        const double band = black ? 0.0 : band_score(px, slot.width, slot.height, slot.pitch, band_row);
        const bool banded = band >= 0.30;
        char gates[320] = "";
        if (auto& t = value_wait_tally::tally(); t.active.load(std::memory_order_relaxed)) {
            const auto take = [](std::atomic<std::uint64_t>& v) {
                return static_cast<unsigned long long>(v.exchange(0, std::memory_order_relaxed));
            };
            const unsigned long long met = take(t.met), relayed = take(t.relayed), held = take(t.held);
            const unsigned long long held_ms = take(t.held_ms_max);
            const unsigned long long capped = take(t.capped), none = take(t.open[0]), known = take(t.open[1]);
            const unsigned long long flight = take(t.open[2]), direct = take(t.open_kind[0]);
            const unsigned long long compute = take(t.open_kind[1]), copy = take(t.open_kind[2]);
            const unsigned long long late = take(t.late), late_ms = take(t.late_ms_max);
            std::snprintf(gates, sizeof gates,
                          "; gates t=%.3f: met %llu, relayed %llu (held %llu, longest %llu ms), unmet %llu (in flight %llu, "
                          "known %llu, none %llu; direct %llu, compute %llu, copy %llu; capped %llu), late values %llu "
                          "(longest %llu ms)",
                          std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(),
                          met, relayed, held, held_ms, none + known + flight, flight, known, none, direct, compute, copy,
                          capped, late, late_ms);
        }
        std::string file;
        {
            std::lock_guard lock(s.mutex);
            ++s.checked;
            s.black += black;
            s.dark += dark;
            s.lit_checked += !black;
            s.banded += banded;
            s.run = black ? 0 : s.run + 1;
            s.longest = std::max(s.longest, s.run);
            if (!s.dir.empty() && ((black && s.dumped_black < 8) || s.checked % 20 == 1)) {
                s.dumped_black += black;
                char name[80];
                std::snprintf(name, sizeof name, "/present_check_%06llu%s.png",
                              static_cast<unsigned long long>(slot.present), black ? "_black" : "");
                file = s.dir + name;
            }
            std::fprintf(stderr,
                         "[rt] d3d12-metal present check %llu (present %llu, upscaled %llu): %.1f%% lit, mean %.1f %.1f "
                         "%.1f%s; non-black run %llu (longest %llu), black %llu, dark %llu, missed %llu; band %.2f at "
                         "row %u%s (%llu of %llu lit presents)%s\n",
                         static_cast<unsigned long long>(s.checked), static_cast<unsigned long long>(slot.present),
                         static_cast<unsigned long long>(slot.upscaled),
                         100.0 * share, m0, m1, m2, black ? " BLACK" : dark ? " dark" : "",
                         static_cast<unsigned long long>(s.run), static_cast<unsigned long long>(s.longest),
                         static_cast<unsigned long long>(s.black), static_cast<unsigned long long>(s.dark),
                         static_cast<unsigned long long>(s.missed), band, band_row, banded ? " BAND" : "",
                         static_cast<unsigned long long>(s.banded), static_cast<unsigned long long>(s.lit_checked),
                         gates);
        }
        if (!file.empty()) {
            std::vector<std::uint8_t> rgba(std::size_t(n) * 4);
            for (std::uint32_t y = 0; y < slot.height; ++y)
                std::memcpy(rgba.data() + std::size_t(y) * slot.width * 4, px + std::size_t(y) * slot.pitch,
                            std::size_t(slot.width) * 4);
            for (std::size_t i = 3; i < rgba.size(); i += 4) rgba[i] = 255;
            if (std::FILE* f = std::fopen(file.c_str(), "wb")) {
                present_dump::write_png(f, VkExtent2D{slot.width, slot.height}, VK_FORMAT_R8G8B8A8_UNORM, false, rgba.data());
                std::fclose(f);
            }
        }
    }
};

// GTA6RT_METAL_PRESENT_ORDER=1 (r19 present audit D1, D2): a present that reads a texture while any queue holds work
// (a held ExecuteCommandLists or Signal, or one a release worker is running) is queued, returns S_OK, and is composed
// by the thread that releases the last of that work, in order with the presents before it; its compose then GPU-waits
// for every queue's submitted values, held work included (every queue, not only the ones that wrote the planes: the
// layer does not know which did). A present of a texture an earlier compose read waits on the CPU for that compose to
// finish, as PresentX blocks while its resources are still queued. Caps: a present queued longer than
// GTA6RT_METAL_PRESENT_ORDER_CAP_MS (1000) or behind 8 others is composed at the next PresentX without the held work,
// and the same-texture wait gives up after that long; both are logged. GTA6RT_METAL_DRAWABLE_WAIT=1: a drawable
// timeout is retried (up to 10 times, while not aborted) instead of dropping the frame. Drawable timeouts are counted
// and logged with or without the switches.
struct MetalPresenter::Order {
    struct Pending {
        std::uint64_t id;
        std::chrono::steady_clock::time_point at;
        std::vector<const gpu::Texture*> textures;
        std::function<std::int32_t()> job;
    };
    static constexpr std::size_t kMaxQueued = 8;
    static constexpr unsigned kDrawableRetries = 10;
    bool on = false, drawable_wait = false;
    std::chrono::milliseconds cap{1000};
    std::mutex mutex;
    std::deque<Pending> deferred;
    std::uint64_t next_id = 0;
    std::unique_ptr<gpu::Fence> fence;
    std::uint64_t composed = 0;
    std::unordered_map<const gpu::Texture*, std::uint64_t> last_read;
    std::uint64_t queued = 0, released = 0, forced = 0, failed = 0, most_queued = 0, longest_ms = 0;
    std::uint64_t same_waits = 0, same_capped = 0, same_longest_ms = 0, same_queued = 0;
    std::atomic<std::uint64_t> timeouts{0}, retries{0}, recovered{0};
    std::atomic<std::int64_t> next_report_ns{0};

    static bool env_on(const char* name) {
        const char* v = std::getenv(name);
        return v && *v && *v != '0';
    }
    explicit Order(gpu::Device& device) {
        on = env_on("GTA6RT_METAL_PRESENT_ORDER");
        drawable_wait = env_on("GTA6RT_METAL_DRAWABLE_WAIT");
        if (const char* v = std::getenv("GTA6RT_METAL_PRESENT_ORDER_CAP_MS"); v && std::atoll(v) > 0)
            cap = std::chrono::milliseconds(std::atoll(v));
        if (on) {
            fence = device.create_fence(0);
            if (!fence) {
                std::fprintf(stderr, "[rt] d3d12-metal: GTA6RT_METAL_PRESENT_ORDER refused: no fence for the composes\n");
                on = false;
            }
        }
        if (on)
            std::fprintf(stderr, "[rt] d3d12-metal: GTA6RT_METAL_PRESENT_ORDER: presents are ordered behind held work and "
                                 "earlier composes of their textures (cap %lld ms)\n",
                         static_cast<long long>(cap.count()));
        if (drawable_wait)
            std::fprintf(stderr, "[rt] d3d12-metal: GTA6RT_METAL_DRAWABLE_WAIT: a drawable timeout is retried up to %u "
                                 "times\n",
                         kDrawableRetries);
    }
    static std::uint64_t ms_since(std::chrono::steady_clock::time_point t) {
        return std::uint64_t(std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t)
                                 .count());
    }
    static bool loud(std::uint64_t n) { return n <= 16 || n % 100 == 0; }
    // With `mutex` held, or from the only presenting thread when the order switch is off.
    void report(bool force = false) {
        const std::int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch()).count();
        std::int64_t due = next_report_ns.load(std::memory_order_relaxed);
        if (!force && (now < due || !next_report_ns.compare_exchange_strong(due, now + 10'000'000'000ll))) return;
        const auto u = [](std::uint64_t v) { return static_cast<unsigned long long>(v); };
        std::fprintf(stderr, "[rt] d3d12-metal present order: queued behind held work %llu (released %llu, composed at "
                             "the cap %llu, failed %llu, most queued %llu, longest %llu ms), same-texture waits %llu "
                             "(capped %llu, longest %llu ms, earlier one still queued %llu), drawable timeouts %llu "
                             "(retried %llu, recovered %llu); order %s, drawable wait %s\n",
                     u(queued), u(released), u(forced), u(failed), u(most_queued), u(longest_ms), u(same_waits),
                     u(same_capped), u(same_longest_ms), u(same_queued), u(timeouts.load()), u(retries.load()),
                     u(recovered.load()), on ? "on" : "off", drawable_wait ? "on" : "off");
    }
    // With `mutex` held: the oldest queued presents are composed now, without the held work, when they waited past
    // the cap or too many are queued.
    void compose_overdue() {
        while (!deferred.empty() && (deferred.size() >= kMaxQueued || ms_since(deferred.front().at) >= std::uint64_t(cap.count()))) {
            Pending p = std::move(deferred.front());
            deferred.pop_front();
            const std::uint64_t waited = ms_since(p.at);
            longest_ms = std::max(longest_ms, waited);
            if (loud(++forced))
                std::fprintf(stderr, "[rt] d3d12-metal present order: CAP: a present queued %llu ms behind held work "
                                     "(%zu queued) is composed now without it (%llu so far)\n",
                             static_cast<unsigned long long>(waited), deferred.size() + 1,
                             static_cast<unsigned long long>(forced));
            if (p.job() < 0) ++failed;
        }
    }
};

void MetalPresenter::check_plane(gpu::Texture* source) {
    if (!check_ || !source) return;
    // A world frame is a present after which the upscaler ran again: presents with no new world render (the title's
    // own fades and menus) are counted apart and leave the run of non-black world frames as it is.
    const std::uint64_t upscaled = gta6rt::upscale::frames_upscaled();
    if (!upscaled) return;
    if (upscaled == check_->last_upscaled) {
        std::lock_guard lock(check_->state->mutex);
        if (++check_->state->idle <= 3 || !(check_->state->idle % 50))
            std::fprintf(stderr, "[rt] d3d12-metal present check: present %llu has no new world render (%llu so far); not "
                                 "counted\n",
                         static_cast<unsigned long long>(presented_), static_cast<unsigned long long>(check_->state->idle));
        return;
    }
    check_->last_upscaled = upscaled;
    const gpu::TextureDesc& td = source->desc();
    gpu::FormatInfo info;
    if (!context_.gpu().describe_format(td.format, info) || info.block_bytes != 4 || info.block_dim != 1 || !td.width ||
        !td.height) {
        if (!check_->told_format) {
            check_->told_format = true;
            std::fprintf(stderr, "[rt] d3d12-metal present check: plane 0 format %u is not 4-byte texels; not checked\n",
                         td.format);
        }
        return;
    }
    auto state = check_->state;
    Check::Slot& slot = state->slots[check_->value % state->slots.size()];
    if (slot.busy.exchange(true)) {
        std::lock_guard lock(state->mutex);
        ++state->missed;
        return;
    }
    slot.width = td.width;
    slot.height = td.height;
    slot.pitch = td.width * 4;
    slot.present = presented_;
    slot.upscaled = gta6rt::upscale::frames_upscaled();
    const std::uint64_t bytes = std::uint64_t(slot.pitch) * slot.height;
    if (slot.buffer && slot.buffer->size() < bytes) slot.buffer.reset();
    if (!slot.buffer || !slot.list) {
        gpu::BufferDesc bd;
        bd.size = bytes;
        bd.memory = gpu::MemoryKind::shared;
        bd.usage = gpu::usage::copy;
        bd.label = "present check";
        if (!slot.buffer) slot.buffer = context_.gpu().create_buffer(bd);
        if (!slot.list) slot.list = context_.gpu().create_command_list(queue_.queue()->type());
    }
    if (!slot.buffer || !slot.buffer->cpu_pointer() || !slot.list) {
        slot.busy = false;
        return;
    }
    slot.list->reset();
    gpu::BufferTextureCopy k;
    k.buffer = slot.buffer.get();
    k.row_pitch = slot.pitch;
    k.texture = source;
    k.width = slot.width;
    k.height = slot.height;
    slot.list->copy_texture_to_buffer(k);
    if (slot.list->close() != gpu::Status::ok) {
        slot.busy = false;
        return;
    }
    gpu::CommandList* lists[] = {slot.list.get()};
    if (queue_.queue()->execute(lists) != gpu::Status::ok ||
        queue_.queue()->signal(check_->fence.get(), ++check_->value) != gpu::Status::ok) {
        slot.busy = false;
        return;
    }
    Check::Slot* sp = &slot;
    check_->fence->on_completion(check_->value, [state, sp] {
        Check::inspect(*state, *sp);
        sp->busy = false;
    });
}

MetalPresenter::MetalPresenter(MetalContext& context, MetalQueue& queue, void* layer,
                               std::function<bool(std::uint32_t&, std::uint32_t&)> extent)
    : context_(context), queue_(queue), layer_(layer), extent_(std::move(extent)), dump_(std::make_unique<Dump>()) {
    gpu::TextureDesc d;
    d.width = d.height = 1;
    d.format = gpu::format::r8g8b8a8_unorm;
    d.memory = gpu::MemoryKind::shared;
    d.usage = gpu::usage::shader_read;
    d.label = "present black";
    black_ = context_.gpu().create_texture(d);
    if (black_) {
        const std::uint32_t texel = 0xff000000u;
        black_->write_region(0, 0, 0, 0, 1, 1, &texel, 4);
    }
    check_ = Check::create(context_.gpu());
    order_ = std::make_unique<Order>(context_.gpu());
    ensure_swapchain();
}

MetalPresenter::~MetalPresenter() {
    if (order_->on) {
        context_.holds().cancel_after(this);
        std::lock_guard lock(order_->mutex);
        if (!order_->deferred.empty())
            std::fprintf(stderr, "[rt] d3d12-metal present order: %zu queued present(s) dropped with the presenter\n",
                         order_->deferred.size());
        order_->deferred.clear();
    }
    queue_.idle(2'000'000'000ull);
}

bool MetalPresenter::ensure_swapchain() {
    std::uint32_t w = 0, h = 0;
    if (extent_ && !extent_(w, h)) w = h = 0;
    if (!w || !h) {
        if (swapchain_) return true;
        w = 1920, h = 1080;
    }
    if (swapchain_ && w == width_ && h == height_) return true;
    gpu::SwapchainDesc d;
    d.layer = layer_;
    d.width = w;
    d.height = h;
    d.buffer_count = 2;
    d.keep_last_frame = dump_->writer.enabled() || !dump_->world_dir.empty();
    d.srgb_colour_space = Order::env_on("GTA6RT_METAL_PRESENT_SRGB");
    if (swapchain_) queue_.idle(2'000'000'000ull);
    swapchain_ = context_.gpu().create_swapchain(d);
    width_ = w;
    height_ = h;
    if (!swapchain_) std::fprintf(stderr, "[rt] d3d12-metal: no swapchain on the window's layer (%ux%u)\n", w, h);
    else std::fprintf(stderr, "[rt] d3d12-metal: swapchain %ux%u on the window's CAMetalLayer\n", w, h);
    return swapchain_ != nullptr;
}

std::int32_t MetalPresenter::submit(const gpu::PresentDesc& desc) {
    if (abort_ && abort_()) return kOk;
    if (!ensure_swapchain()) return kFail;
    gpu::Fence* own = nullptr;
    for (const auto& [fence, value] : context_.submitted_only())
        if (value) queue_.queue()->wait(fence, value), own = fence;
    (void)own;
    Order& o = *order_;
    gpu::Status s = queue_.queue()->present_planes(swapchain_.get(), desc);
    for (unsigned tries = 0; s == gpu::Status::timeout && o.drawable_wait && tries < Order::kDrawableRetries &&
                             !(abort_ && abort_());
         ++tries) {
        o.retries.fetch_add(1, std::memory_order_relaxed);
        s = queue_.queue()->present_planes(swapchain_.get(), desc);
        if (s != gpu::Status::timeout) o.recovered.fetch_add(1, std::memory_order_relaxed);
    }
    if (s == gpu::Status::device_lost) {
        context_.mark_device_lost("present");
        return kDeviceRemoved;
    }
    if (s == gpu::Status::timeout) {
        const std::uint64_t n = o.timeouts.fetch_add(1, std::memory_order_relaxed) + 1;
        if (Order::loud(n)) {
            std::fprintf(stderr, "[rt] d3d12-metal: DRAWABLE TIMEOUT: present %llu dropped, reported as S_OK (%llu so "
                                 "far%s)\n",
                         static_cast<unsigned long long>(presented_ + 1), static_cast<unsigned long long>(n),
                         o.drawable_wait ? ", after the retries" : "; GTA6RT_METAL_DRAWABLE_WAIT=1 retries");
            o.report(true);
        }
        return kOk;
    }
    if (s != gpu::Status::ok) {
        std::fprintf(stderr, "[rt] d3d12-metal: present failed: %s\n", gpu::status_name(s));
        return kFail;
    }
    if (o.on && queue_.queue()->signal(o.fence.get(), o.composed + 1) == gpu::Status::ok) {
        ++o.composed;
        for (std::uint32_t i = 0; i < desc.plane_count; ++i)
            if (desc.planes[i].source) o.last_read[desc.planes[i].source] = o.composed;
    }
    ++presented_;
    if (!o.on && o.timeouts.load(std::memory_order_relaxed)) o.report();
    check_plane(desc.planes[0].source);
    if (SceneProbe* scene = context_.scene()) scene->end_frame();
    context_.stats().presents.fetch_add(1, std::memory_order_relaxed);
    submit_phases::totals().presents.fetch_add(1, std::memory_order_relaxed);
    submit_phases::totals().present_serial.fetch_add(1, std::memory_order_relaxed);
    after_present();
    return kOk;
}

void MetalPresenter::after_present() {
    auto& w = dump_->writer;
    const bool world = dump_->world_due(context_.scene());
    const bool due = w.enabled() && w.due(presented_ - 1);
    if (!world && !due) return;
    std::uint32_t pw = 0, ph = 0;
    if (swapchain_->read_last_frame(dump_->pixels, pw, ph) != gpu::Status::ok || !pw || !ph) return;
    // The window's CAMetalLayer is opaque, so the screen shows these texels with alpha ignored; the PNGs say the same.
    for (std::size_t i = 3; i < dump_->pixels.size(); i += 4) dump_->pixels[i] = 255;
    if (world) {
        ++dump_->world_done;
        std::uint64_t lit = 0;
        const std::uint64_t n = std::uint64_t(pw) * ph;
        for (std::uint64_t i = 0; i < n && 4 * i + 3 < dump_->pixels.size(); ++i)
            lit += (dump_->pixels[4 * i] | dump_->pixels[4 * i + 1] | dump_->pixels[4 * i + 2]) != 0;
        char name[64];
        std::snprintf(name, sizeof name, "/world_present_%06llu.png", static_cast<unsigned long long>(presented_));
        const std::string path = dump_->world_dir + name;
        bool written = false;
        if (std::FILE* f = std::fopen(path.c_str(), "wb")) {
            written = present_dump::write_png(f, VkExtent2D{pw, ph}, VK_FORMAT_B8G8R8A8_UNORM, false, dump_->pixels.data());
            std::fclose(f);
        }
        std::fprintf(stderr, "[rt] d3d12-metal world present %llu (%ux%u): %.1f%% of pixels not black; %s %s\n",
                     static_cast<unsigned long long>(presented_), pw, ph, n ? 100.0 * double(lit) / double(n) : 0.0,
                     written ? "written to" : "NOT written to", path.c_str());
    }
    if (due)
        w.save(presented_, VkExtent2D{pw, ph}, VK_FORMAT_B8G8R8A8_UNORM, false, dump_->pixels.data(), dump_->pixels.size());
}

std::int32_t MetalPresenter::ordered(const ResourceId* sources, std::uint32_t count, std::function<std::int32_t()> job) {
    Order& o = *order_;
    std::vector<const gpu::Texture*> textures;
    for (std::uint32_t i = 0; i < count; ++i) {
        MetalBinding b;
        if (!context_.binding(sources[i], b) || !b.texture) return kInvalidArg;
        textures.push_back(b.texture);
    }
    std::uint64_t target = 0;
    {
        std::lock_guard lock(o.mutex);
        for (const gpu::Texture* t : textures) {
            if (const auto it = o.last_read.find(t); it != o.last_read.end()) target = std::max(target, it->second);
            for (const Order::Pending& p : o.deferred)
                if (std::find(p.textures.begin(), p.textures.end(), t) != p.textures.end()) {
                    ++o.same_queued;
                    break;
                }
        }
    }
    if (target && o.fence->completed_value() < target) {
        const auto t0 = std::chrono::steady_clock::now();
        const gpu::Status s = o.fence->wait_cpu(target, std::uint64_t(std::chrono::nanoseconds(o.cap).count()));
        const std::uint64_t ms = Order::ms_since(t0);
        std::lock_guard lock(o.mutex);
        ++o.same_waits;
        o.same_longest_ms = std::max(o.same_longest_ms, ms);
        if (s != gpu::Status::ok && Order::loud(++o.same_capped))
            std::fprintf(stderr, "[rt] d3d12-metal present order: CAP: the earlier compose of a texture this present "
                                 "reads is not done after %llu ms (%s); presenting anyway (%llu so far)\n",
                         static_cast<unsigned long long>(ms), gpu::status_name(s),
                         static_cast<unsigned long long>(o.same_capped));
    }
    std::uint64_t id = 0;
    {
        std::lock_guard lock(o.mutex);
        o.compose_overdue();
        if (o.deferred.empty() && !(count && context_.holds().any_held())) {
            const std::int32_t r = job();
            o.report();
            return r;
        }
        id = ++o.next_id;
        o.deferred.push_back({id, std::chrono::steady_clock::now(), std::move(textures), std::move(job)});
        ++o.queued;
        o.most_queued = std::max<std::uint64_t>(o.most_queued, o.deferred.size());
        o.report();
    }
    context_.holds().after_held(this, [this, id] { run_ordered(id); });
    return kOk;
}

void MetalPresenter::run_ordered(std::uint64_t upto) {
    Order& o = *order_;
    std::lock_guard lock(o.mutex);
    while (!o.deferred.empty() && o.deferred.front().id <= upto) {
        Order::Pending p = std::move(o.deferred.front());
        o.deferred.pop_front();
        o.longest_ms = std::max(o.longest_ms, Order::ms_since(p.at));
        ++o.released;
        if (const std::int32_t r = p.job(); r < 0 && Order::loud(++o.failed))
            std::fprintf(stderr, "[rt] d3d12-metal present order: a present queued behind held work failed when it was "
                                 "released (0x%08x)\n",
                         unsigned(r));
    }
    o.report();
}

std::int32_t MetalPresenter::present(ResourceId source, std::uint32_t sync_interval, const PresentRect* rect) {
    if (!order_->on) return present_now(source, sync_interval, rect);
    const bool has_rect = rect != nullptr;
    const PresentRect r = rect ? *rect : PresentRect{};
    return ordered(&source, 1, [this, source, sync_interval, has_rect, r] {
        return present_now(source, sync_interval, has_rect ? &r : nullptr);
    });
}

std::int32_t MetalPresenter::present_now(ResourceId source, std::uint32_t sync_interval, const PresentRect* rect) {
    MetalBinding b;
    if (!context_.binding(source, b) || !b.texture) return kInvalidArg;
    gpu::PresentDesc d;
    d.plane_count = 1;
    d.sync_interval = sync_interval;
    d.planes[0].source = b.texture;
    d.planes[0].blend = gpu::PlaneBlend::opaque;
    if (rect) d.planes[0].src = {rect->left, rect->top, rect->right, rect->bottom};
    return submit(d);
}

std::int32_t MetalPresenter::present_blank(std::uint32_t sync_interval) {
    if (!black_) return kFail;
    if (order_->on) return ordered(nullptr, 0, [this, sync_interval] {
        gpu::PresentDesc d;
        d.plane_count = 1;
        d.sync_interval = sync_interval;
        d.planes[0].source = black_.get();
        d.planes[0].blend = gpu::PlaneBlend::opaque;
        d.planes[0].filter = gpu::Filter::point;
        return submit(d);
    });
    gpu::PresentDesc d;
    d.plane_count = 1;
    d.sync_interval = sync_interval;
    d.planes[0].source = black_.get();
    d.planes[0].blend = gpu::PlaneBlend::opaque;
    d.planes[0].filter = gpu::Filter::point;
    return submit(d);
}

std::int32_t MetalPresenter::present_planes(const PresentPlanes& planes, std::uint32_t sync_interval) {
    if (!planes.count || planes.count > 2) return kInvalidArg;
    if (!order_->on) return present_planes_now(planes, sync_interval);
    const ResourceId sources[2] = {planes.plane[0].source, planes.plane[1].source};
    return ordered(sources, planes.count, [this, planes, sync_interval] { return present_planes_now(planes, sync_interval); });
}

std::int32_t MetalPresenter::present_planes_now(const PresentPlanes& planes, std::uint32_t sync_interval) {
    if (!ensure_swapchain()) return kFail;
    gpu::PresentDesc d;
    d.sync_interval = sync_interval;
    for (std::uint32_t i = 0; i < planes.count; ++i) {
        const PresentPlane& p = planes.plane[i];
        MetalBinding b;
        if (!context_.binding(p.source, b) || !b.texture) return kInvalidArg;
        if (p.hdr10) {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true))
                std::fprintf(stderr, "[rt] d3d12-metal: an HDR10 plane is shown without PQ decoding (not implemented)\n");
        }
        gpu::PresentPlane& out = d.planes[d.plane_count++];
        out.source = b.texture;
        if (p.has_source_rect) out.src = {p.source_rect.left, p.source_rect.top, p.source_rect.right, p.source_rect.bottom};
        const auto px = [](float f, std::uint32_t n) { return std::int32_t(std::clamp(f, 0.0f, 1.0f) * float(n) + 0.5f); };
        const bool whole = p.dest[0] <= 0 && p.dest[1] <= 0 && p.dest[2] >= 1 && p.dest[3] >= 1;
        if (!whole) out.dst = {px(p.dest[0], width_), px(p.dest[1], height_), px(p.dest[2], width_), px(p.dest[3], height_)};
        static const bool series = Order::env_on("GTA6RT_METAL_PRESENT_SRGB");
        out.filter = p.point_filter && !series ? gpu::Filter::point : gpu::Filter::linear;
        out.blend = i == 0 ? gpu::PlaneBlend::opaque
                    : p.straight_alpha ? gpu::PlaneBlend::straight
                                       : gpu::PlaneBlend::premultiplied;
    }
    if (SceneProbe* scene = context_.scene(); scene && scene->present_mode()) {
        float exposure = 1.0f;
        if (gpu::Texture* colour = scene->present_source(exposure)) {
            gpu::PresentPlane under;
            under.source = colour;
            under.blend = gpu::PlaneBlend::opaque;
            under.tone_exposure = exposure;
            if (scene->present_mode() == 2 || d.plane_count < 2) {
                d.planes[0] = under;
                d.plane_count = 1;
            } else {
                d.planes[0] = under;
            }
        }
    }
    if (d.plane_count > 1) {
        ++composed_;
        context_.stats().composed_presents.fetch_add(1, std::memory_order_relaxed);
    }
    return submit(d);
}

bool MetalPresenter::read_back(std::vector<std::uint8_t>& rgba, std::uint32_t& width, std::uint32_t& height) {
    if (!swapchain_ || swapchain_->read_last_frame(rgba, width, height) != gpu::Status::ok) return false;
    for (std::size_t i = 0; i + 3 < rgba.size(); i += 4) std::swap(rgba[i], rgba[i + 2]);
    return true;
}

}  // namespace leonida
