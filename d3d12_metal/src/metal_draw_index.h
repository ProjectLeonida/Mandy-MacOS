// GTA6RT_METAL_DRAW_INDEX (unset: on when the default set's table build/r28-drawidx-x86_64/drawidx.tsv exists; 0: off;
// 1: on): per-draw descriptor resolution for libraries translated with translator-fork
// --draw-index (shaders_vk/translator-fork/tools/draw_index.py). Such a library reads, at each lookup site whose
// descriptor words are a function of the user data and memory, the bindless index from push word 37 + slot when push
// word 36 holds its layout hash, and hashes the words itself otherwise. Here, at encode, the exported word programs
// (GTA6RT_METAL_DRAW_INDEX_TABLE: one or more files, ':' between, lines `name<TAB>hash<TAB>slot;slot;...` as
// shaderc_msl/tools/drawidx_world.py writes them) are evaluated against the draw's user data and memory, the words are
// resolved in the bindless table (MetalBindless::lookup_keys) and the backend gets them per stage (set_draw_index).
// An unreadable slot gets 0xFFFFFFFF (that site hashes, as before); a key the table does not hold gets 0 (what the
// GPU lookup answers then). Unset, nothing here runs.
// The words are read at encode, the GPU reads them when the draw runs (0.5-3 s later in the world). So a program reads
// only bytes the GPU reads at heap_base + VA (a layer buffer the CPU maps), never bytes a GPU command of the layer wrote
// (Written), and a slot whose address goes through constant-buffer data (s_buffer_load: the per-draw material records
// of the mesh and pixel shaders) is hashed unless GTA6RT_METAL_DRAW_INDEX_CB=1: resolved at encode, the material
// textures came out black and the world washed out.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace leonida::draw_index {

constexpr std::uint32_t kNone = 0xFFFFFFFFu;

enum Op : std::uint32_t {
    c = 1, ud = 2, add = 3, sub = 4, and_ = 5, or_ = 6, xor_ = 7, andn2 = 8, orn2 = 9, shl = 10, shr = 11, ashr = 12,
    mul = 13, bfe = 14, bfm = 15, minu = 16, maxu = 17, carry = 18, borrow = 19, addc = 20, subb = 21, ld = 22,
    bld = 23, cb = 24
};

struct Slot {
    std::uint32_t n = 8;
    bool block = false;
    bool buffer_data = false;  // an address reads constant-buffer data (s_buffer_load): GTA6RT_METAL_DRAW_INDEX_CB
    std::uint64_t imm = 0;
    std::vector<std::vector<std::uint32_t>> progs;  // block: lo, hi, off; else one a word
};

struct Layout {
    std::uint32_t hash = 0;
    std::vector<Slot> slots;
    std::vector<std::uint32_t> uds;  // the user-data words the programs read
    bool code = false;               // a program reads the code base
};

// The user-data words and code-base use of a layout's programs (a draw whose such words equal the last draw's of the
// same layout, in the same list, gets the same words).
inline void note_inputs(Layout& l) {
    std::vector<bool> used(32, false);
    for (const Slot& s : l.slots)
        for (const auto& p : s.progs)
            for (std::size_t i = 0; i < p.size();) {
                const std::uint32_t op = p[i];
                if (op == ud && p[i + 1] < 32) used[p[i + 1]] = true;
                if (op == cb) l.code = true;
                i += op == c || op == ud ? 2 : op == cb || op == ld || op == bld ? 3 : 1;
            }
    for (std::uint32_t k = 0; k < 32; ++k)
        if (used[k]) l.uds.push_back(k);
    for (Slot& s : l.slots)
        for (const auto& p : s.progs)
            for (std::size_t i = 0; i < p.size();) {
                const std::uint32_t op = p[i];
                if (op == bld) s.buffer_data = true;
                i += op == c || op == ud ? 2 : op == cb || op == ld || op == bld ? 3 : 1;
            }
}

inline std::int64_t sext48(std::uint64_t v) {
    v &= (1ull << 48) - 1;
    return (v & (1ull << 47)) ? std::int64_t(v) - std::int64_t(1ull << 48) : std::int64_t(v);
}

inline std::int64_t address(std::uint32_t lo, std::uint32_t hi, std::uint32_t off, std::uint64_t imm) {
    return sext48(((std::uint64_t(hi) << 32) | (lo & ~3u)) + std::uint64_t(off & ~3u) + imm);
}

// read(va, words, count) -> false when [va, va + 4 count) is not memory the layer can prove.
template <class Read>
bool run(const std::vector<std::uint32_t>& p, const std::uint32_t* user, std::uint64_t code_base, Read& read,
         std::uint32_t& out) {
    std::uint32_t st[64];
    std::size_t sp = 0;
    for (std::size_t i = 0; i < p.size();) {
        const std::uint32_t op = p[i];
        if (sp > 60) return false;
        if (op == c) {
            st[sp++] = p[i + 1];
            i += 2;
        } else if (op == ud) {
            st[sp++] = p[i + 1] < 32 ? user[p[i + 1]] : 0;
            i += 2;
        } else if (op == cb) {
            const std::uint64_t v = code_base + p[i + 1];
            st[sp++] = p[i + 2] ? std::uint32_t(v >> 32) : std::uint32_t(v);
            i += 3;
        } else if (op == ld || op == bld) {
            const std::uint64_t imm = p[i + 1] | (std::uint64_t(p[i + 2]) << 32);
            i += 3;
            if (op == ld) {
                if (sp < 3) return false;
                const std::uint32_t off = st[--sp], hi = st[--sp], lo = st[--sp];
                const std::int64_t va = address(lo, hi, off, imm);
                if (va < 0 || !read(std::uint64_t(va), &st[sp], 1)) return false;
                ++sp;
            } else {
                if (sp < 4) return false;
                const std::uint32_t off = st[--sp], w2 = st[--sp], w1 = st[--sp], w0 = st[--sp];
                const std::uint32_t stride = (w1 >> 16) & 0x3FFF;
                const std::uint64_t limit = stride ? std::uint64_t(w2) * stride : w2;
                if (std::uint64_t(off & ~3u) + imm + 4 > limit) {
                    st[sp++] = 0;
                } else {
                    const std::int64_t va = address(w0, w1 & 0xFFFF, off, imm);
                    if (va < 0 || !read(std::uint64_t(va), &st[sp], 1)) return false;
                    ++sp;
                }
            }
        } else if (op == addc || op == subb) {
            if (sp < 3) return false;
            const std::uint32_t z = st[--sp], y = st[--sp], x = st[--sp];
            st[sp++] = op == addc ? x + y + z : x - y - z;
            ++i;
        } else {
            if (sp < 2) return false;
            const std::uint32_t y = st[--sp], x = st[--sp];
            std::uint32_t r = 0;
            switch (op) {
            case add: r = x + y; break;
            case sub: r = x - y; break;
            case and_: r = x & y; break;
            case or_: r = x | y; break;
            case xor_: r = x ^ y; break;
            case andn2: r = x & ~y; break;
            case orn2: r = x | ~y; break;
            case shl: r = x << (y & 31); break;
            case shr: r = x >> (y & 31); break;
            case ashr: r = std::uint32_t(std::int32_t(x) >> (y & 31)); break;
            case mul: r = x * y; break;
            case bfe: {
                const std::uint32_t o = y & 31, w = std::min<std::uint32_t>((y >> 16) & 0x7F, 32 - o);
                r = w >= 32 ? x >> o : (x >> o) & ((1u << w) - 1);
                break;
            }
            case bfm: r = std::uint32_t(((std::uint64_t(1) << (x & 31)) - 1) << (y & 31)); break;
            case minu: r = std::min(x, y); break;
            case maxu: r = std::max(x, y); break;
            case carry: r = std::uint32_t((std::uint64_t(x) + y) >> 32); break;
            case borrow: r = x < y ? 1 : 0; break;
            default: return false;
            }
            st[sp++] = r;
            ++i;
        }
    }
    if (sp != 1) return false;
    out = st[0];
    return true;
}

template <class Read>
bool slot_key(const Slot& s, const std::uint32_t* user, std::uint64_t code_base, Read& read, std::uint32_t key[8]) {
    for (std::uint32_t i = s.n; i < 8; ++i) key[i] = kNone;
    if (s.block) {
        std::uint32_t lo, hi, off;
        if (!run(s.progs[0], user, code_base, read, lo) || !run(s.progs[1], user, code_base, read, hi) ||
            !run(s.progs[2], user, code_base, read, off))
            return false;
        const std::int64_t va = address(lo, hi, off, s.imm);
        return va >= 0 && read(std::uint64_t(va), key, s.n);
    }
    for (std::uint32_t i = 0; i < s.n; ++i)
        if (!run(s.progs[i], user, code_base, read, key[i])) return false;
    return true;
}

inline std::vector<std::uint32_t> numbers(const std::string& t) {
    std::vector<std::uint32_t> v;
    std::istringstream in(t);
    unsigned long long x;
    while (in >> x) v.push_back(std::uint32_t(x));
    return v;
}

inline std::vector<std::string> split(const std::string& s, char d) {
    std::vector<std::string> out;
    std::size_t at = 0;
    while (true) {
        const std::size_t e = s.find(d, at);
        out.push_back(s.substr(at, e == std::string::npos ? std::string::npos : e - at));
        if (e == std::string::npos) return out;
        at = e + 1;
    }
}

// One slot's text as the translator exports it: "N B imm_lo imm_hi|lo|hi|off" or "N W prog|prog|...".
inline bool parse_slot(const std::string& t, Slot& s) {
    const std::size_t a = t.find(' ');
    if (a == std::string::npos || a + 3 > t.size()) return false;
    s.n = std::uint32_t(std::strtoul(t.c_str(), nullptr, 10));
    if (s.n != 4 && s.n != 8) return false;
    const char kind = t[a + 1];
    const std::vector<std::string> parts = split(t.substr(a + 3), '|');
    if (kind == 'B') {
        if (parts.size() != 4) return false;
        const std::vector<std::uint32_t> imm = numbers(parts[0]);
        if (imm.size() != 2) return false;
        s.block = true;
        s.imm = imm[0] | (std::uint64_t(imm[1]) << 32);
        for (int k = 1; k < 4; ++k) s.progs.push_back(numbers(parts[k]));
        return true;
    }
    if (kind != 'W' || parts.size() != s.n) return false;
    for (const std::string& p : parts) s.progs.push_back(numbers(p));
    return true;
}

class Table {
public:
    static Table& get() {
        static Table t;
        return t;
    }
    bool on() const { return on_; }
    bool buffer_data_on() const { return buffer_data_; }
    const Layout* find(const std::string& name) const {
        const auto it = layouts_.find(name);
        return it == layouts_.end() ? nullptr : &it->second;
    }

    std::atomic<std::uint64_t> draws{0}, stages{0}, slots{0}, hits{0}, misses{0}, unreadable{0}, cached{0}, ns{0};
    std::atomic<std::uint64_t> repeats{0}, buffer_data_hashed{0}, written_reads{0};

    void report() {
        const auto now = std::chrono::steady_clock::now();
        std::lock_guard lock(report_mutex_);
        if (now - last_ < std::chrono::seconds(10)) return;
        last_ = now;
        const std::uint64_t d = draws.load(), s = slots.load();
        std::fprintf(stderr, "[rt] d3d12-metal: draw index: %llu draws/dispatches, %llu stages (%llu as the list's last draw "
                             "of the layout), %llu slots (%llu found, %llu not in the table, %llu unreadable: hashed; "
                             "%llu from the list's cache; %llu on constant-buffer data: hashed), %llu reads refused (bytes "
                             "a GPU command wrote), %.0f ns a draw (%zu shaders in the table)\n",
                     static_cast<unsigned long long>(d), static_cast<unsigned long long>(stages.load()),
                     static_cast<unsigned long long>(repeats.load()),
                     static_cast<unsigned long long>(s), static_cast<unsigned long long>(hits.load()),
                     static_cast<unsigned long long>(misses.load()), static_cast<unsigned long long>(unreadable.load()),
                     static_cast<unsigned long long>(cached.load()),
                     static_cast<unsigned long long>(buffer_data_hashed.load()),
                     static_cast<unsigned long long>(written_reads.load()), d ? double(ns.load()) / double(d) : 0.0,
                     layouts_.size());
    }

private:
    Table() {
        const char* v = std::getenv("GTA6RT_METAL_DRAW_INDEX");
        if (v && *v && std::strcmp(v, "1") != 0) return;
        const char* files = std::getenv("GTA6RT_METAL_DRAW_INDEX_TABLE");
        std::string fallback;
        if (!files || !*files) {
#ifdef GTA6RT_D3D12_METAL_PORT_ROOT
            const char* r = std::getenv("GTA6RT_SOURCE_ROOT");
            fallback = std::string(r && *r ? r : GTA6RT_D3D12_METAL_PORT_ROOT) + "/build/r28-drawidx-x86_64/drawidx.tsv";
#endif
            if (!fallback.empty() && ::access(fallback.c_str(), R_OK) == 0)
                files = fallback.c_str();
            else if (!v || !*v)
                return;
        }
        std::size_t bad = 0;
        for (const std::string& path : split(files ? files : "", ':')) {
            if (path.empty()) continue;
            std::ifstream in(path);
            if (!in) {
                std::fprintf(stderr, "[rt] d3d12-metal: draw index: cannot read %s\n", path.c_str());
                continue;
            }
            std::string line;
            while (std::getline(in, line)) {
                if (line.empty() || line[0] == '#') continue;
                const std::vector<std::string> f = split(line, '\t');
                Layout l;
                bool ok = f.size() == 3;
                if (ok) l.hash = std::uint32_t(std::strtoul(f[1].c_str(), nullptr, 10));
                if (ok)
                    for (const std::string& t : split(f[2], ';')) {
                        Slot s;
                        if (!parse_slot(t, s)) {
                            ok = false;
                            break;
                        }
                        l.slots.push_back(std::move(s));
                    }
                if (!ok || l.slots.empty() || l.hash == kNone) {
                    ++bad;
                    continue;
                }
                note_inputs(l);
                layouts_.emplace(f[0], std::move(l));
            }
        }
        on_ = true;
        const char* cbv = std::getenv("GTA6RT_METAL_DRAW_INDEX_CB");
        buffer_data_ = cbv && std::strcmp(cbv, "1") == 0;
        std::fprintf(stderr, "[rt] d3d12-metal: draw index on (GTA6RT_METAL_DRAW_INDEX): %zu shaders from %s%s; slots "
                             "indexed by constant-buffer data %s (GTA6RT_METAL_DRAW_INDEX_CB=1 resolves them)\n",
                     layouts_.size(), files ? files : "(no GTA6RT_METAL_DRAW_INDEX_TABLE)",
                     bad ? " (some lines unreadable, skipped)" : "", buffer_data_ ? "resolved" : "hashed");
    }
    bool on_ = false;
    bool buffer_data_ = false;
    std::unordered_map<std::string, Layout> layouts_;
    std::mutex report_mutex_;
    std::chrono::steady_clock::time_point last_ = std::chrono::steady_clock::now();
};

// Bytes of backend buffers that GPU commands of the layer's lists write (buffer copies, texture-to-buffer copies, UAV
// buffer clears, immediate writes, query resolves), in 4 KiB pages, for the run: a program does not read them at
// encode. Shader UAV writes are not seen here.
class Written {
public:
    static Written& get() {
        static Written w;
        return w;
    }
    void note(const void* buffer, std::uint64_t offset, std::uint64_t bytes) {
        if (!buffer || !bytes) return;
        std::uint64_t b = offset & ~kPageMask, e = (offset + bytes + kPageMask) & ~kPageMask;
        std::unique_lock lock(mutex_);
        auto& m = ranges_[buffer];
        auto it = m.upper_bound(b);
        if (it != m.begin() && std::prev(it)->second >= b) {
            --it;
            b = it->first;
            e = std::max(e, it->second);
            it = m.erase(it);
        }
        while (it != m.end() && it->first <= e) {
            e = std::max(e, it->second);
            it = m.erase(it);
        }
        m.emplace(b, e);
        any_.store(true, std::memory_order_release);
    }
    static bool locate_tracking() {
        static const bool on = [] {
            const auto set = [](const char* name) {
                const char* v = std::getenv(name);
                return v && *v && std::strcmp(v, "0") != 0;
            };
            return set("GTA6RT_METAL_RECORD_LOCATE") && (set("GTA6RT_METAL_MISS_FEED") || set("GTA6RT_METAL_MISS_RING_FEED"));
        }();
        return on;
    }
    std::uint64_t overlap_bytes(const void* buffer, std::uint64_t offset, std::uint64_t bytes) const {
        if (!any_.load(std::memory_order_acquire)) return 0;
        std::shared_lock lock(mutex_);
        const auto f = ranges_.find(buffer);
        if (f == ranges_.end()) return 0;
        std::uint64_t total = 0;
        const std::uint64_t end = offset + bytes;
        auto it = f->second.upper_bound(offset);
        if (it != f->second.begin()) --it;
        for (; it != f->second.end() && it->first < end; ++it)
            if (it->second > offset) total += std::min(it->second, end) - std::max(it->first, offset);
        return total;
    }
    bool overlaps(const void* buffer, std::uint64_t offset, std::uint64_t bytes) const {
        if (!any_.load(std::memory_order_acquire)) return false;
        std::shared_lock lock(mutex_);
        const auto f = ranges_.find(buffer);
        if (f == ranges_.end()) return false;
        const auto it = f->second.upper_bound(offset);
        if (it != f->second.begin() && std::prev(it)->second > offset) return true;
        return it != f->second.end() && it->first < offset + bytes;
    }

private:
    static constexpr std::uint64_t kPageMask = 4095;
    mutable std::shared_mutex mutex_;
    std::unordered_map<const void*, std::map<std::uint64_t, std::uint64_t>> ranges_;
    std::atomic<bool> any_{false};
};

struct KeyHash {
    std::size_t operator()(const std::array<std::uint32_t, 8>& k) const {
        std::uint64_t h = 0x9E3779B97F4A7C15ull;
        for (std::uint32_t w : k) h = (h ^ w) * 0x100000001B3ull;
        return std::size_t(h ^ (h >> 29));
    }
};

// The stages of one pipeline: (backend stage, layout) for each stage that has a table entry; found once per name.
struct Stages {
    std::string name;
    std::array<const Layout*, 5> by_stage{};
};

// One list's replay: pipelines seen, memory already read and keys already resolved (the table at this submission's
// flush is what its GPU lookups see). A GPU write recorded in the list drops what was read before it (written()).
class Encoder {
public:
    void written() {
        reads_.clear();
        memo_.clear();
    }
    template <class Out, class Read, class Lookup>
    void encode(Out& out, const char* name, bool compute, bool mesh, bool split, const std::uint32_t* user,
                std::uint64_t code_base, Read&& raw_read, Lookup&& lookup) {
        Table& t = Table::get();
        const auto t0 = std::chrono::steady_clock::now();
        auto read = [&](std::uint64_t va, std::uint32_t* to, std::uint32_t n) {
            const std::uint64_t k = va | (std::uint64_t(n) << 56);
            auto it = reads_.find(k);
            if (it == reads_.end()) {
                Block b;
                b.ok = n <= 8 && raw_read(va, b.w.data(), n);
                it = reads_.emplace(k, b).first;
            }
            if (it->second.ok) std::memcpy(to, it->second.w.data(), 4ull * n);
            return it->second.ok;
        };
        const Stages& st = stages(name ? name : "", compute, mesh, split);
        std::uint32_t used = 0;
        for (std::uint32_t stage = 0; stage < 5; ++stage) {
            const Layout* l = st.by_stage[stage];
            if (!l) {
                if (set_[stage]) out.set_draw_index(stage, {});
                set_[stage] = false;
                cur_[stage].clear();
                continue;
            }
            Last& last = memo_[l];
            bool same = last.valid && (!l->code || last.code_base == code_base);
            for (std::size_t i = 0; same && i < l->uds.size(); ++i) same = last.uds[i] == user[l->uds[i]];
            if (same) {
                put(out, stage, last.words);
                ++used;
                t.repeats.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            words_.assign(1 + l->slots.size(), kNone);
            words_[0] = l->hash;
            keys_.clear();
            at_.clear();
            for (std::size_t k = 0; k < l->slots.size(); ++k) {
                std::array<std::uint32_t, 8> key;
                if (l->slots[k].buffer_data && !t.buffer_data_on()) {
                    t.buffer_data_hashed.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                if (!slot_key(l->slots[k], user, code_base, read, key.data())) {
                    t.unreadable.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                if (const auto it = cache_.find(key); it != cache_.end()) {
                    words_[1 + k] = it->second;
                    t.cached.fetch_add(1, std::memory_order_relaxed);
                    (it->second ? t.hits : t.misses).fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                keys_.push_back(key);
                at_.push_back(std::uint32_t(1 + k));
            }
            if (!keys_.empty()) {
                found_.resize(keys_.size());
                lookup(keys_.data(), keys_.size(), found_.data());
                for (std::size_t i = 0; i < keys_.size(); ++i) {
                    words_[at_[i]] = found_[i];
                    cache_.emplace(keys_[i], found_[i]);
                    (found_[i] ? t.hits : t.misses).fetch_add(1, std::memory_order_relaxed);
                }
            }
            t.slots.fetch_add(l->slots.size(), std::memory_order_relaxed);
            last.valid = true;
            last.code_base = code_base;
            last.uds.resize(l->uds.size());
            for (std::size_t i = 0; i < l->uds.size(); ++i) last.uds[i] = user[l->uds[i]];
            last.words = words_;
            put(out, stage, words_);
            ++used;
        }
        t.draws.fetch_add(1, std::memory_order_relaxed);
        t.stages.fetch_add(used, std::memory_order_relaxed);
        t.ns.fetch_add(std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now() - t0).count()),
                       std::memory_order_relaxed);
        t.report();
    }

private:
    template <class Out>
    void put(Out& out, std::uint32_t stage, const std::vector<std::uint32_t>& w) {
        if (set_[stage] && cur_[stage] == w) return;
        out.set_draw_index(stage, w);
        cur_[stage] = w;
        set_[stage] = true;
    }
    const Stages& stages(const char* name, bool compute, bool mesh, bool split) {
        if (last_ && last_name_ == name && last_->name == name) return *last_;
        if (const auto p = by_ptr_.find(name); p != by_ptr_.end() && p->second->name == name) {
            last_ = p->second;
            last_name_ = name;
            return *last_;
        }
        auto it = by_name_.find(name);
        if (it == by_name_.end()) {
            Stages s;
            s.name = name;
            const Table& t = Table::get();
            const std::vector<std::string> parts = split_names(name);
            if (compute) {
                if (!parts.empty()) s.by_stage[2] = t.find(parts[0]);
            } else {
                if (!parts.empty()) {
                    const Layout* l = t.find(parts[0]);
                    s.by_stage[mesh ? 4 : 0] = l;
                    if (mesh && split) s.by_stage[3] = l;
                }
                if (parts.size() > 1) s.by_stage[1] = t.find(parts[1]);
            }
            it = by_name_.emplace(name, std::move(s)).first;
        }
        last_ = &it->second;
        last_name_ = name;
        by_ptr_[name] = last_;
        return *last_;
    }
    static std::vector<std::string> split_names(const char* name) {
        std::vector<std::string> out = split(name, ',');
        for (std::string& s : out)
            if (const std::size_t sp = s.find(" ("); sp != std::string::npos) s.resize(sp);
        return out;
    }
    std::unordered_map<std::string, Stages> by_name_;
    std::unordered_map<const char*, const Stages*> by_ptr_;
    const Stages* last_ = nullptr;
    const char* last_name_ = nullptr;
    std::unordered_map<std::array<std::uint32_t, 8>, std::uint32_t, KeyHash> cache_;
    struct Block {
        std::array<std::uint32_t, 8> w{};
        bool ok = false;
    };
    std::unordered_map<std::uint64_t, Block> reads_;
    struct Last {
        bool valid = false;
        std::uint64_t code_base = 0;
        std::vector<std::uint32_t> uds, words;
    };
    std::unordered_map<const Layout*, Last> memo_;
    std::vector<std::array<std::uint32_t, 8>> keys_;
    std::vector<std::uint32_t> at_, found_, words_;
    std::array<bool, 5> set_{};
    std::array<std::vector<std::uint32_t>, 5> cur_;
};

}  // namespace leonida::draw_index
