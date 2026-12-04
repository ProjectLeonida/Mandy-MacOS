#include "metal_va_index.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <unordered_map>
#include <vector>

namespace {

using ResourceId = std::uint64_t;
struct Buffer {
    int n;
};
struct Binding {
    Buffer* buffer = nullptr;
    std::uint64_t va = 0, size = 0, buffer_offset = 0;
    const std::uint8_t* host = nullptr;
};
struct VaRange {
    std::uint64_t end;
    Buffer* buffer;
    std::uint64_t offset;
    ResourceId id;
};

struct Old {
    std::unordered_map<ResourceId, Binding> resources_;
    std::multimap<std::uint64_t, VaRange> vas_;
    std::uint64_t max_range_ = 0;
    Buffer* arena_buffer_ = nullptr;
    std::uint64_t arena_size_ = 0;

    void add_resource(ResourceId id, const Binding& binding) {
        const auto old = resources_.find(id);
        if (old != resources_.end() && old->second.buffer && old->second.va) {
            auto [lo, hi] = vas_.equal_range(old->second.va);
            for (auto it = lo; it != hi; ++it)
                if (it->second.id == id) {
                    vas_.erase(it);
                    break;
                }
        }
        resources_[id] = binding;
        if (binding.buffer && binding.va && binding.size) {
            vas_.emplace(binding.va, VaRange{binding.va + binding.size, binding.buffer, binding.buffer_offset, id});
            max_range_ = std::max(max_range_, binding.size);
        }
    }
    void remove_resource(ResourceId id) {
        const auto it = resources_.find(id);
        if (it == resources_.end()) return;
        if (it->second.buffer && it->second.va) {
            auto [lo, hi] = vas_.equal_range(it->second.va);
            for (auto v = lo; v != hi; ++v)
                if (v->second.id == id) {
                    vas_.erase(v);
                    break;
                }
        }
        resources_.erase(it);
    }
    bool buffer_at(std::uint64_t va, std::uint64_t& bytes, Buffer*& buffer, std::uint64_t& offset) const {
        auto it = vas_.upper_bound(va);
        const VaRange* best = nullptr;
        std::uint64_t best_start = 0;
        while (it != vas_.begin()) {
            --it;
            if (va - it->first > max_range_) break;
            if (va < it->second.end) {
                const bool holds_all = bytes <= it->second.end - va;
                const bool best_holds = best && bytes <= best->end - va;
                if (!best || (holds_all && !best_holds)) {
                    best = &it->second;
                    best_start = it->first;
                    if (holds_all) break;
                }
            }
        }
        if (!best) {
            if (arena_buffer_ && va < arena_size_) {
                buffer = arena_buffer_;
                offset = va;
                bytes = std::min(bytes, arena_size_ - va);
                return true;
            }
            return false;
        }
        buffer = best->buffer;
        offset = best->offset + (va - best_start);
        bytes = std::min(bytes, best->end - va);
        return true;
    }
    bool host_at(std::uint64_t va, std::uint64_t bytes, const std::uint8_t*& host) const {
        auto it = vas_.upper_bound(va);
        while (it != vas_.begin()) {
            --it;
            if (va - it->first > max_range_) break;
            if (va < it->second.end && bytes <= it->second.end - va && it->second.id) {
                const auto r = resources_.find(it->second.id);
                if (r == resources_.end() || !r->second.host) return false;
                host = r->second.host + (va - it->first);
                return true;
            }
        }
        return false;
    }
    bool knows_buffer_va(std::uint64_t va, std::uint64_t bytes) const {
        auto it = vas_.upper_bound(va);
        while (it != vas_.begin()) {
            --it;
            if (va - it->first > max_range_) break;
            if (va < it->second.end && bytes <= it->second.end - va) return true;
        }
        return false;
    }
    bool buffer_resource_at(std::uint64_t va, std::uint64_t bytes, ResourceId& id, std::uint64_t& start,
                            std::uint64_t& size, const std::function<bool(ResourceId)>& accept) const {
        auto it = vas_.upper_bound(va);
        while (it != vas_.begin()) {
            --it;
            if (va - it->first > max_range_) break;
            if (!it->second.id || va >= it->second.end || bytes > it->second.end - va) continue;
            if (accept && !accept(it->second.id)) continue;
            id = it->second.id;
            start = it->first;
            size = it->second.end - it->first;
            return true;
        }
        return false;
    }
    void add_va_range(std::uint64_t va, std::uint64_t bytes, Buffer* buffer, std::uint64_t offset) {
        if (!va || !bytes || !buffer) return;
        vas_.emplace(va, VaRange{va + bytes, buffer, offset, 0});
        max_range_ = std::max(max_range_, bytes);
    }
    void remove_va_range(std::uint64_t va, Buffer* buffer) {
        auto [lo, hi] = vas_.equal_range(va);
        for (auto it = lo; it != hi; ++it)
            if (it->second.buffer == buffer && !it->second.id) {
                vas_.erase(it);
                return;
            }
    }
};

struct New {
    std::unordered_map<ResourceId, Binding> resources_;
    leonida::VaIndex<VaRange> vas_;
    Buffer* arena_buffer_ = nullptr;
    std::uint64_t arena_size_ = 0;

    void add_resource(ResourceId id, const Binding& binding) {
        const auto old = resources_.find(id);
        if (old != resources_.end() && old->second.buffer && old->second.va)
            vas_.erase_first(old->second.va, [id](const VaRange& r) { return r.id == id; });
        resources_[id] = binding;
        if (binding.buffer && binding.va && binding.size)
            vas_.add(binding.va, binding.size, VaRange{binding.va + binding.size, binding.buffer, binding.buffer_offset, id});
    }
    void remove_resource(ResourceId id) {
        const auto it = resources_.find(id);
        if (it == resources_.end()) return;
        if (it->second.buffer && it->second.va)
            vas_.erase_first(it->second.va, [id](const VaRange& r) { return r.id == id; });
        resources_.erase(it);
    }
    bool buffer_at(std::uint64_t va, std::uint64_t& bytes, Buffer*& buffer, std::uint64_t& offset) const {
        const auto* best = vas_.best(va, bytes);
        if (!best) {
            if (arena_buffer_ && va < arena_size_) {
                buffer = arena_buffer_;
                offset = va;
                bytes = std::min(bytes, arena_size_ - va);
                return true;
            }
            return false;
        }
        buffer = best->value.buffer;
        offset = best->value.offset + (va - best->start);
        bytes = std::min(bytes, best->end - va);
        return true;
    }
    bool host_at(std::uint64_t va, std::uint64_t bytes, const std::uint8_t*& host) const {
        const auto* found = vas_.first_holding(va, bytes, [](const VaRange& r) { return r.id != 0; });
        if (!found) return false;
        const auto r = resources_.find(found->value.id);
        if (r == resources_.end() || !r->second.host) return false;
        host = r->second.host + (va - found->start);
        return true;
    }
    bool knows_buffer_va(std::uint64_t va, std::uint64_t bytes) const {
        return vas_.first_holding(va, bytes, [](const VaRange&) { return true; }) != nullptr;
    }
    bool buffer_resource_at(std::uint64_t va, std::uint64_t bytes, ResourceId& id, std::uint64_t& start,
                            std::uint64_t& size, const std::function<bool(ResourceId)>& accept) const {
        const auto* found =
            vas_.first_holding(va, bytes, [&](const VaRange& r) { return r.id && (!accept || accept(r.id)); });
        if (!found) return false;
        id = found->value.id;
        start = found->start;
        size = found->end - found->start;
        return true;
    }
    void add_va_range(std::uint64_t va, std::uint64_t bytes, Buffer* buffer, std::uint64_t offset) {
        if (!va || !bytes || !buffer) return;
        vas_.add(va, bytes, VaRange{va + bytes, buffer, offset, 0});
    }
    void remove_va_range(std::uint64_t va, Buffer* buffer) {
        vas_.erase_first(va, [buffer](const VaRange& r) { return r.buffer == buffer && !r.id; });
    }
};

Buffer g_buffers[64];
std::uint8_t g_host[64];

int history(std::uint64_t seed, int ops) {
    std::mt19937_64 rng(seed);
    Old o;
    New n;
    o.arena_buffer_ = n.arena_buffer_ = (seed & 1) ? &g_buffers[63] : nullptr;
    o.arena_size_ = n.arena_size_ = 1ull << 20;
    const unsigned span_bits = 8 + unsigned(rng() % 24);
    const std::uint64_t space = 1ull << span_bits;
    const auto va_of = [&] { return 1 + rng() % space; };
    const auto size_of = [&]() -> std::uint64_t {
        const unsigned b = unsigned(rng() % (span_bits + 6));
        return 1 + (rng() & ((1ull << b) - 1));
    };
    std::vector<std::pair<std::uint64_t, Buffer*>> windows;
    std::vector<std::uint64_t> starts;
    int bad = 0;
    const auto fail = [&](const char* what, std::uint64_t va, std::uint64_t bytes) {
        if (bad++ < 5) std::printf("seed %llu: %s differs at va 0x%llx bytes %llu\n", (unsigned long long)seed, what,
                                   (unsigned long long)va, (unsigned long long)bytes);
    };
    for (int i = 0; i < ops; ++i) {
        const unsigned op = unsigned(rng() % 100);
        if (op < 25) {
            Binding b;
            b.buffer = rng() % 8 ? &g_buffers[rng() % 16] : nullptr;
            b.va = rng() % 10 ? (!starts.empty() && rng() % 3 == 0 ? starts[rng() % starts.size()] : va_of()) : 0;
            b.size = rng() % 20 ? size_of() : 0;
            b.buffer_offset = rng() % 4096;
            b.host = rng() % 3 ? &g_host[rng() % 32] : nullptr;
            const ResourceId id = 1 + rng() % 64;
            o.add_resource(id, b);
            n.add_resource(id, b);
            starts.push_back(b.va);
        } else if (op < 35) {
            const ResourceId id = 1 + rng() % 64;
            o.remove_resource(id);
            n.remove_resource(id);
        } else if (op < 50) {
            const std::uint64_t va = !starts.empty() && rng() % 3 == 0 ? starts[rng() % starts.size()] : va_of();
            Buffer* b = &g_buffers[16 + rng() % 8];
            const std::uint64_t bytes = size_of(), off = rng() % 4096;
            o.add_va_range(va, bytes, b, off);
            n.add_va_range(va, bytes, b, off);
            windows.emplace_back(va, b);
            starts.push_back(va);
        } else if (op < 58) {
            if (windows.empty()) continue;
            const std::size_t k = rng() % windows.size();
            const auto [va, b] = windows[k];
            Buffer* which = rng() % 5 ? b : &g_buffers[16 + rng() % 8];
            o.remove_va_range(va, which);
            n.remove_va_range(va, which);
            windows.erase(windows.begin() + std::ptrdiff_t(k));
        } else {
            for (int q = 0; q < 8; ++q) {
                const std::uint64_t va = rng() % 4 == 0 && !starts.empty() ? starts[rng() % starts.size()] + rng() % 64 : va_of();
                const std::uint64_t want = rng() % 4 ? 1 + rng() % 256 : size_of();
                {
                    std::uint64_t ob = want, nb = want, oo = 7, no = 7;
                    Buffer *obuf = nullptr, *nbuf = nullptr;
                    const bool r1 = o.buffer_at(va, ob, obuf, oo), r2 = n.buffer_at(va, nb, nbuf, no);
                    if (r1 != r2 || ob != nb || obuf != nbuf || oo != no) fail("buffer_at", va, want);
                }
                {
                    const std::uint8_t *oh = nullptr, *nh = nullptr;
                    const bool r1 = o.host_at(va, want, oh), r2 = n.host_at(va, want, nh);
                    if (r1 != r2 || oh != nh) fail("host_at", va, want);
                }
                if (o.knows_buffer_va(va, want) != n.knows_buffer_va(va, want)) fail("knows_buffer_va", va, want);
                {
                    const std::uint64_t mask = rng();
                    std::vector<ResourceId> oa, na;
                    const std::function<bool(ResourceId)> none;
                    const bool use = rng() % 3 != 0;
                    ResourceId oi = 0, ni = 0;
                    std::uint64_t os = 0, ns = 0, oz = 0, nz = 0;
                    const bool r1 = o.buffer_resource_at(va, want, oi, os, oz, use ? std::function<bool(ResourceId)>([&](ResourceId id) {
                        oa.push_back(id);
                        return ((mask >> (id & 63)) & 1) != 0;
                    }) : none);
                    const bool r2 = n.buffer_resource_at(va, want, ni, ns, nz, use ? std::function<bool(ResourceId)>([&](ResourceId id) {
                        na.push_back(id);
                        return ((mask >> (id & 63)) & 1) != 0;
                    }) : none);
                    if (r1 != r2 || oi != ni || os != ns || oz != nz || oa != na) fail("buffer_resource_at", va, want);
                }
            }
        }
    }
    return bad;
}

template <class Map>
double bench(Map& m, const std::vector<std::pair<std::uint64_t, std::uint64_t>>& queries, std::uint64_t& sink) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int rep = 0; rep < 5; ++rep)
        for (const auto& [va, want] : queries) {
            std::uint64_t bytes = want, off = 0;
            Buffer* b = nullptr;
            if (m.buffer_at(va, bytes, b, off)) sink += off + bytes + std::uint64_t(b->n);
        }
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / (5.0 * double(queries.size()));
}

int run_bench() {
    std::mt19937_64 rng(42);
    Old o;
    New n;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> placed;
    ResourceId id = 1;
    const std::uint64_t base = 0x200000000ull;
    std::uint64_t at = base;
    while (placed.size() < 40000) {
        const unsigned b = 8 + unsigned(rng() % 13);
        const std::uint64_t size = (1ull << b) + (rng() & ((1ull << b) - 1));
        at = (at + 255) & ~std::uint64_t(255);
        Binding bd{&g_buffers[rng() % 16], at, size, rng() % 4096, &g_host[0]};
        o.add_resource(id, bd);
        n.add_resource(id, bd);
        ++id;
        placed.emplace_back(at, size);
        at += size + (rng() % 4 == 0 ? rng() % 65536 : 0);
    }
    const std::uint64_t top = at;
    for (int i = 0; i < 3000; ++i) {
        const std::uint64_t va = base + (rng() % ((top - base) >> 16) << 16);
        o.add_va_range(va, 65536, &g_buffers[20], 0);
        n.add_va_range(va, 65536, &g_buffers[20], 0);
    }
    const std::uint64_t big[] = {38ull << 20, 32ull << 20, 16ull << 20};
    for (int i = 0; i < 60; ++i) {
        const std::uint64_t size = big[i % 3], va = base + (rng() % (top - base - size) & ~std::uint64_t(4095));
        o.add_va_range(va, size, &g_buffers[21], 0);
        n.add_va_range(va, size, &g_buffers[21], 0);
    }
    std::vector<std::pair<std::uint64_t, std::uint64_t>> hits, past, gaps;
    for (int i = 0; i < 200000; ++i) {
        const auto& [va, size] = placed[rng() % placed.size()];
        const std::uint64_t off = rng() % size;
        hits.emplace_back(va + off, 1 + rng() % (size - off));
        past.emplace_back(va + off, size - off + 1 + rng() % 4096);
        gaps.emplace_back(top + (rng() % (16ull << 20)), 16);
    }
    const auto check = [&](const std::vector<std::pair<std::uint64_t, std::uint64_t>>& queries) {
        for (const auto& [va, want] : queries) {
            std::uint64_t ob = want, nb = want, oo = 0, no = 0;
            Buffer *obuf = nullptr, *nbuf = nullptr;
            if (o.buffer_at(va, ob, obuf, oo) != n.buffer_at(va, nb, nbuf, no) || ob != nb || obuf != nbuf || oo != no)
                return false;
        }
        return true;
    };
    if (!check(hits) || !check(past) || !check(gaps)) {
        std::printf("bench layout: buffer_at differs\n");
        return 1;
    }
    o.arena_buffer_ = n.arena_buffer_ = &g_buffers[62];
    o.arena_size_ = n.arena_size_ = ~0ull;
    std::printf("buffer_at, %zu placed buffers + 3000 64 KiB chunks + 60 windows of 16-38 MiB, ns a lookup (best of 3 x 5 x "
                "200000):\n",
                placed.size());
    const char* names[] = {"inside a placed buffer", "past a placed buffer's end", "16 MiB past the last range (arena)"};
    const std::vector<std::pair<std::uint64_t, std::uint64_t>>* sets[] = {&hits, &past, &gaps};
    std::uint64_t sink = 0;
    for (int k = 0; k < 3; ++k) {
        double ot = 1e30, nt = 1e30;
        for (int r = 0; r < 3; ++r) {
            ot = std::min(ot, bench(o, *sets[k], sink));
            nt = std::min(nt, bench(n, *sets[k], sink));
        }
        std::printf("  %-36s base %8.1f  new %8.1f\n", names[k], ot, nt);
    }
    std::printf("[%llu]\n", (unsigned long long)(sink & 1));
    return 0;
}

}

int main(int argc, char** argv) {
    const int histories = argc > 1 ? std::atoi(argv[1]) : 2000;
    int bad = 0;
    for (int h = 0; h < histories; ++h) bad += history(std::uint64_t(h) * 7919 + 1, 600);
    std::printf("%d histories x 600 operations: %s (%d differences)\n", histories, bad ? "FAILED" : "PASS", bad);
    if (bad) return 1;
    for (int i = 2; i < argc; ++i)
        if (!std::strcmp(argv[i], "--bench")) return run_bench();
    return 0;
}
