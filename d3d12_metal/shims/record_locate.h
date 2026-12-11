#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// GTA6RT_METAL_RECORD_LOCATE=1 (only with GTA6RT_METAL_MISS_FEED=1): where in title memory do the T# words the miss feed
// collected live? At world+GTA6RT_METAL_RECORD_LOCATE_AT seconds (default 20,40) a thread of its own scans the title's
// memory for exact matches of the distinct word sets (every 4-byte position, so 8-byte and wider alignments are told
// apart afterwards), reading through fault-guarded copies, and logs where each hit sits: which allocation or layer buffer
// holds it, whether it is an array of 32-byte T#s, and whether a GPU command of the layer wrote the buffer. Diagnostic
// only: nothing it finds is used. The scan stops at GTA6RT_METAL_RECORD_LOCATE_MB (16384) bytes or
// GTA6RT_METAL_RECORD_LOCATE_S (30) seconds.
namespace record_locate {

using Words = std::array<std::uint32_t, 8>;

inline std::uint64_t env_u64(const char* name, std::uint64_t fallback) {
    const char* v = std::getenv(name);
    return v && *v ? std::strtoull(v, nullptr, 10) : fallback;
}

inline bool enabled() {
    static const bool on = [] {
        const auto set = [](const char* name) {
            const char* v = std::getenv(name);
            return v && *v && std::strcmp(v, "0") != 0;
        };
        return set("GTA6RT_METAL_RECORD_LOCATE") && (set("GTA6RT_METAL_MISS_FEED") || set("GTA6RT_METAL_MISS_RING_FEED"));
    }();
    return on;
}

inline const std::vector<double>& schedule() {
    static const std::vector<double> at = [] {
        std::vector<double> out;
        const char* v = std::getenv("GTA6RT_METAL_RECORD_LOCATE_AT");
        std::string text = v && *v ? v : "20,40";
        for (std::size_t from = 0; from < text.size();) {
            const std::size_t comma = text.find(',', from);
            const double s = std::atof(text.substr(from, comma == std::string::npos ? comma : comma - from).c_str());
            if (s >= 0) out.push_back(s);
            if (comma == std::string::npos) break;
            from = comma + 1;
        }
        if (out.empty()) out = {20, 40};
        std::sort(out.begin(), out.end());
        return out;
    }();
    return at;
}

struct Owner {
    const char* kind = "";
    std::uint64_t id = 0;
    std::uint64_t base = 0, size = 0;
    std::uint64_t offset = 0;
    std::string detail;
    int written = -1;
    std::uint64_t written_bytes = 0;
};

struct Config {
    unsigned round = 0;
    double world_s = 0;
    std::vector<Words> sets;
    std::uint64_t skipped_zero = 0;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> title_ranges;
    std::string range_note;
    bool write_tracking = false;
    std::function<std::uint64_t(std::uint64_t)> pool_run;
    std::function<bool(const Words&)> valid;
    std::function<void(std::uint64_t, std::vector<Owner>&)> owners;
    std::function<bool()> stopped;
};

namespace detail {

constexpr std::size_t kChunk = 1u << 20, kPage = 4096, kCarry = 28;
constexpr std::size_t kMaxHits = 262144, kPerSetHits = 256, kAnalyze = 20000, kArrayWalk = 4000, kArrayMax = 1024;

struct Hit {
    std::uint64_t address;
    std::uint32_t set;
};

inline std::string hex(std::uint64_t v) {
    char t[24];
    std::snprintf(t, sizeof t, "0x%llx", static_cast<unsigned long long>(v));
    return t;
}
inline std::string words_text(const Words& w) {
    char t[96];
    std::snprintf(t, sizeof t, "%08x %08x %08x %08x %08x %08x %08x %08x", w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
    return t;
}
inline std::string delta_text(std::uint64_t from, std::uint64_t to) {
    if (to >= from) return "+" + hex(to - from);
    return "-" + hex(from - to);
}
inline unsigned alignment_of(std::uint64_t a) {
    unsigned n = 4;
    while (n < 256 && !(a & n)) n <<= 1;
    return n;
}

struct Group {
    std::uint64_t base = 0, size = 0;
    std::string label;
    std::uint64_t hits = 0;
    std::set<std::uint32_t> sets;
    std::map<std::uint64_t, std::uint64_t> arrays;
    std::uint64_t written_hits = 0, tracked_hits = 0, written_bytes = 0;
};

inline bool unreadable_region(std::uint64_t at, std::uint64_t& end) {
    MEMORY_BASIC_INFORMATION m{};
    if (!VirtualQuery(reinterpret_cast<const void*>(static_cast<std::uintptr_t>(at)), &m, sizeof m)) {
        end = (at + kPage) & ~std::uint64_t(kPage - 1);
        return true;
    }
    const std::uint64_t region_end = reinterpret_cast<std::uintptr_t>(m.BaseAddress) + m.RegionSize;
    end = std::max<std::uint64_t>(region_end, (at + kPage) & ~std::uint64_t(kPage - 1));
    return m.State != MEM_COMMIT || (m.Protect & (PAGE_NOACCESS | PAGE_GUARD)) || !(m.Protect & 0xff);
}

inline bool read_guarded(std::uint64_t at, void* out, std::size_t n) {
    return rthost::guarded_copy(out, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(at)), n);
}

}  // namespace detail

inline void run(Config cfg) {
    using namespace detail;
    using clock = std::chrono::steady_clock;
    const auto began = clock::now();
    const char* tag = "[rt] d3d12-metal: record locate";
    const unsigned round = cfg.round;
    const auto seconds_since = [](clock::time_point t) {
        return std::chrono::duration<double>(clock::now() - t).count();
    };

    std::uint64_t scan_target = 0;
    for (const auto& [lo, hi] : cfg.ranges) scan_target += hi - lo;
    std::fprintf(stderr,
                 "%s round %u (world+%.1f s): searching %zu distinct T# word sets (%llu more skipped: first word zero) in "
                 "%.0f MiB of title address space (%s); GPU write tracking %s\n",
                 tag, round, cfg.world_s, cfg.sets.size(), static_cast<unsigned long long>(cfg.skipped_zero),
                 double(scan_target) / 1048576.0, cfg.range_note.c_str(), cfg.write_tracking ? "on" : "off");

    constexpr unsigned kBits = 26;
    std::vector<std::uint64_t> bloom(std::size_t(1) << (kBits - 6), 0);
    std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> by_first;
    const auto bloom_slot = [](std::uint32_t w) { return (w * 0x9E3779B1u) >> (32 - kBits); };
    for (std::uint32_t i = 0; i < cfg.sets.size(); ++i) {
        const std::uint32_t slot = bloom_slot(cfg.sets[i][0]);
        bloom[slot >> 6] |= std::uint64_t(1) << (slot & 63);
        by_first[cfg.sets[i][0]].push_back(i);
    }

    std::vector<Hit> hits;
    std::vector<std::uint64_t> per_set(cfg.sets.size(), 0), per_set_stored(cfg.sets.size(), 0);
    std::uint64_t total_hits = 0, scanned = 0, unreadable = 0, faults = 0;
    bool cut = false;
    const std::uint64_t cap_bytes = env_u64("GTA6RT_METAL_RECORD_LOCATE_MB", 16384) << 20;
    const double cap_seconds = double(env_u64("GTA6RT_METAL_RECORD_LOCATE_S", 30));
    constexpr std::uint64_t kMaxFaults = 4096;

    std::vector<std::uint8_t> buffer(32 + kChunk);
    std::uint64_t carry = 0, carry_end = 0;
    const auto scan_piece = [&](std::uint64_t at, std::size_t n) {
        const std::uint64_t have = carry && carry_end == at ? carry : 0;
        std::uint8_t* const data = buffer.data() + 32 - have;
        const std::size_t total = have + n;
        const std::uint64_t base = at - have;
        for (std::size_t j = 0; j + 32 <= total; j += 4) {
            std::uint32_t w;
            std::memcpy(&w, data + j, 4);
            const std::uint32_t slot = bloom_slot(w);
            if (!((bloom[slot >> 6] >> (slot & 63)) & 1)) continue;
            const auto it = by_first.find(w);
            if (it == by_first.end()) continue;
            Words got;
            std::memcpy(got.data(), data + j, 32);
            for (const std::uint32_t idx : it->second) {
                if (cfg.sets[idx] != got) continue;
                ++total_hits;
                ++per_set[idx];
                if (hits.size() < kMaxHits && per_set_stored[idx] < kPerSetHits) {
                    ++per_set_stored[idx];
                    hits.push_back({base + j, idx});
                }
            }
        }
        const std::size_t keep = std::min<std::size_t>(kCarry, total) & ~std::size_t(3);
        std::memmove(buffer.data() + 32 - keep, data + total - keep, keep);
        carry = keep;
        carry_end = at + n;
        scanned += n;
    };

    for (const auto& range : cfg.ranges) {
        if (cut) break;
        std::uint64_t at = range.first & ~std::uint64_t(3);
        const std::uint64_t hi = range.second;
        while (at < hi && !cut) {
            if ((cfg.stopped && cfg.stopped()) || seconds_since(began) > cap_seconds || scanned >= cap_bytes ||
                faults >= kMaxFaults) {
                cut = true;
                break;
            }
            std::uint64_t end = 0;
            const std::uint64_t pool = cfg.pool_run ? cfg.pool_run(at) : 0;
            if (pool) {
                end = std::min<std::uint64_t>(hi, at + pool);
            } else {
                if (unreadable_region(at, end)) {
                    end = std::min(end, hi);
                    unreadable += end - at;
                    at = end;
                    continue;
                }
                end = std::min(end, hi);
            }
            while (at < end && !cut) {
                const std::size_t n = std::size_t(std::min<std::uint64_t>(kChunk, end - at)) & ~std::size_t(3);
                if (!n) {
                    at = end;
                    break;
                }
                if (read_guarded(at, buffer.data() + 32, n)) {
                    scan_piece(at, n);
                } else {
                    for (std::size_t off = 0; off < n; off += kPage) {
                        const std::size_t m = std::min<std::size_t>(kPage, n - off);
                        if (read_guarded(at + off, buffer.data() + 32, m)) {
                            scan_piece(at + off, m);
                        } else {
                            ++faults;
                            unreadable += m;
                            carry = 0;
                        }
                    }
                }
                at += n;
                if (seconds_since(began) > cap_seconds || scanned >= cap_bytes) cut = true;
            }
        }
    }
    const double scan_s = seconds_since(began);

    std::vector<bool> decodable(cfg.sets.size());
    std::uint64_t found = 0, found_decodable = 0, decodable_n = 0;
    for (std::uint32_t i = 0; i < cfg.sets.size(); ++i) {
        decodable[i] = cfg.valid ? cfg.valid(cfg.sets[i]) : true;
        decodable_n += decodable[i];
        if (per_set[i]) {
            ++found;
            found_decodable += decodable[i];
        }
    }
    std::uint64_t at8 = 0, only4 = 0, at16 = 0, at32 = 0, at256 = 0;
    for (const Hit& h : hits) {
        const unsigned a = alignment_of(h.address);
        (a >= 8 ? at8 : only4) += 1;
        at16 += a >= 16;
        at32 += a >= 32;
        at256 += a >= 256;
    }
    std::fprintf(stderr,
                 "%s round %u: scanned %.0f MiB in %.2f s (unreadable or unmapped %.0f MiB, %llu faults caught)%s; T# sets "
                 "found %llu of %zu (not found %zu; of the %llu that decode as T#s: found %llu, not found %llu); hits %llu "
                 "(%zu kept); alignment: 8-aligned %llu, only 4-aligned %llu (16: %llu, 32: %llu, 256: %llu of the kept)\n",
                 tag, round, double(scanned) / 1048576.0, scan_s, double(unreadable) / 1048576.0,
                 static_cast<unsigned long long>(faults),
                 cut ? " [cut at the byte, time or fault cap; the rest of the ranges was not searched]" : "",
                 static_cast<unsigned long long>(found), cfg.sets.size(), cfg.sets.size() - std::size_t(found),
                 static_cast<unsigned long long>(decodable_n), static_cast<unsigned long long>(found_decodable),
                 static_cast<unsigned long long>(decodable_n - found_decodable), static_cast<unsigned long long>(total_hits),
                 hits.size(), static_cast<unsigned long long>(at8), static_cast<unsigned long long>(only4),
                 static_cast<unsigned long long>(at16), static_cast<unsigned long long>(at32),
                 static_cast<unsigned long long>(at256));
    {
        unsigned shown = 0;
        for (std::uint32_t i = 0; i < cfg.sets.size() && shown < 8; ++i)
            if (!per_set[i]) {
                ++shown;
                std::fprintf(stderr, "%s round %u: not found T# %s%s\n", tag, round, words_text(cfg.sets[i]).c_str(),
                             decodable[i] ? "" : " (does not decode as a T#)");
            }
    }
    if (hits.empty()) {
        std::fprintf(stderr, "%s round %u: no hits, done in %.2f s\n", tag, round, seconds_since(began));
        return;
    }

    std::sort(hits.begin(), hits.end(), [](const Hit& a, const Hit& b) { return a.address < b.address; });
    const std::size_t step = hits.size() > kAnalyze ? (hits.size() + kAnalyze - 1) / kAnalyze : 1;

    const auto title_range_of = [&](std::uint64_t a, std::uint64_t& lo, std::uint64_t& hi) {
        auto it = std::upper_bound(cfg.title_ranges.begin(), cfg.title_ranges.end(), std::make_pair(a, ~std::uint64_t(0)));
        if (it == cfg.title_ranges.begin()) return false;
        --it;
        if (a >= it->second) return false;
        lo = it->first;
        hi = it->second;
        return true;
    };
    const auto valid_at = [&](std::uint64_t a) {
        Words w;
        return read_guarded(a, w.data(), 32) && cfg.valid && cfg.valid(w);
    };

    std::map<std::string, Group> by_allocation, by_owner;
    std::map<std::string, std::uint64_t> by_kind;
    std::map<std::uint64_t, std::uint64_t> strides;
    std::uint64_t arrays_walked = 0, hits_analyzed = 0, array_lo = 0, array_hi = 0, valid_hits = 0;
    constexpr unsigned kLines = 24;
    unsigned lines = 0;
    std::vector<Owner> owners;

    for (std::size_t i = 0; i < hits.size(); i += step) {
        if (cfg.stopped && cfg.stopped()) break;
        const Hit& h = hits[i];
        const std::uint64_t a = h.address;
        ++hits_analyzed;
        if (i + 1 < hits.size() && hits[i + 1].address - a <= 4096) ++strides[hits[i + 1].address - a];

        const bool in_array = array_hi && a >= array_lo && a < array_hi;
        std::uint64_t back = 0, fwd = 0;
        const bool self_valid = decodable[h.set];
        if (in_array) {
            back = (a - array_lo) / 32;
            fwd = (array_hi - a) / 32 - 1;
        } else if (arrays_walked < kArrayWalk && self_valid) {
            ++arrays_walked;
            std::uint64_t lo = 0, hi = 0;
            const bool known = title_range_of(a, lo, hi);
            while (back < kArrayMax && (!known || a - 32 * (back + 1) >= lo) && valid_at(a - 32 * (back + 1))) ++back;
            while (fwd < kArrayMax && (!known || a + 32 * (fwd + 2) <= hi) && valid_at(a + 32 * (fwd + 1))) ++fwd;
            array_lo = a - 32 * back;
            array_hi = a + 32 * (fwd + 1);
        } else {
            array_lo = array_hi = 0;
        }
        const std::uint64_t array_n = array_hi ? back + fwd + 1 : 0;
        valid_hits += self_valid;

        owners.clear();
        if (cfg.owners) cfg.owners(a, owners);
        std::uint64_t tlo = 0, thi = 0;
        const bool in_title = title_range_of(a, tlo, thi);
        const Owner* primary = owners.empty() ? nullptr : &owners.front();
        const char* kind = primary ? primary->kind : in_title ? "title heap" : "outside the known title ranges";
        ++by_kind[kind];

        const auto note = [&](Group& g, std::uint64_t base, std::uint64_t size, const std::string& label) {
            if (g.label.empty()) {
                g.base = base;
                g.size = size;
                g.label = label;
            }
            ++g.hits;
            g.sets.insert(h.set);
            if (array_n) g.arrays[array_lo] = array_n;
            if (primary && primary->written >= 0) {
                ++g.tracked_hits;
                g.written_hits += primary->written > 0;
                g.written_bytes = std::max(g.written_bytes, primary->written_bytes);
            }
        };
        note(by_allocation[hex(tlo) + "/" + hex(thi)], tlo, thi - tlo,
             in_title ? "title allocation" : "outside the known title ranges");
        if (primary)
            note(by_owner[std::string(primary->kind) + "/" + hex(primary->base) + "/" + hex(primary->id)], primary->base,
                 primary->size, std::string(primary->kind) + " " + primary->detail);
        else
            note(by_owner["heap/" + hex(tlo)], tlo, thi - tlo, "title heap only (no layer buffer maps it)");

        if (lines < kLines && (i / step) % std::max<std::size_t>(1, hits.size() / step / kLines) == 0) {
            ++lines;
            std::string where;
            for (const Owner& o : owners) {
                char t[320];
                std::snprintf(t, sizeof t, "%s%s %s +%s%s", where.empty() ? "" : "; ", o.kind, o.detail.c_str(),
                              hex(o.offset).c_str(),
                              o.written < 0 ? "" : o.written ? ", GPU command of the layer wrote the T#" : ", no layer GPU write at the T#");
                where += t;
            }
            if (where.empty()) where = "no layer buffer maps it";
            char numbers[160];
            std::snprintf(numbers, sizeof numbers, "hit %llu/%zu: set %u at %s (aligned %u)",
                          static_cast<unsigned long long>(i + 1), hits.size(), h.set, hex(a).c_str(), alignment_of(a));
            const std::string head = std::string(tag) + " round " + std::to_string(round) + ": " + numbers + " in " +
                                     (in_title ? "title allocation [" + hex(tlo) + ", " + hex(thi) + ") +" + hex(a - tlo)
                                               : std::string("no known title allocation"));
            char arr[256];
            if (array_n)
                std::snprintf(arr, sizeof arr, "array of %llu consecutive valid T#s (%llu before, %llu after) from %s",
                              static_cast<unsigned long long>(array_n), static_cast<unsigned long long>(back),
                              static_cast<unsigned long long>(fwd), hex(array_lo).c_str());
            else
                std::snprintf(arr, sizeof arr, "%s", self_valid ? "not walked (cap)" : "the set does not decode as a T#");
            const std::string prev = i ? delta_text(a, hits[i - 1].address) : std::string("none");
            const std::string next = i + 1 < hits.size() ? delta_text(a, hits[i + 1].address) : std::string("none");
            std::uint64_t same = 0;
            for (std::size_t k = i + 1; k < hits.size() && k < i + 64; ++k)
                if (hits[k].set == h.set) {
                    same = hits[k].address - a;
                    break;
                }
            std::fprintf(stderr, "%s; owners: %s; %s; neighbours: prev hit %s, next hit %s, same T# again %s\n", head.c_str(),
                         where.c_str(), arr, prev.c_str(), next.c_str(), same ? ("+" + hex(same)).c_str() : "not within 64 hits");
        }
    }

    {
        std::string kinds;
        for (const auto& [k, n] : by_kind)
            kinds += (kinds.empty() ? "" : ", ") + k + " " + std::to_string(n);
        std::fprintf(stderr, "%s round %u: %llu hits analysed (every %zu-th of %zu kept): primary container: %s; hits at valid T# sets %llu\n",
                     tag, round, static_cast<unsigned long long>(hits_analyzed), step, hits.size(), kinds.c_str(),
                     static_cast<unsigned long long>(valid_hits));
    }
    {
        std::vector<std::pair<std::uint64_t, std::uint64_t>> top(strides.begin(), strides.end());
        std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        std::string text;
        for (std::size_t i = 0; i < top.size() && i < 5; ++i)
            text += (text.empty() ? "" : ", ") + hex(top[i].first) + " x" + std::to_string(top[i].second);
        std::fprintf(stderr, "%s round %u: strides between consecutive hits up to 4 KiB (most common): %s\n", tag, round,
                     text.empty() ? "none" : text.c_str());
    }
    const auto report = [&](const char* title, std::map<std::string, Group>& groups) {
        std::vector<const Group*> order;
        for (const auto& [k, g] : groups) order.push_back(&g);
        std::sort(order.begin(), order.end(), [](const Group* a, const Group* b) { return a->hits > b->hits; });
        std::fprintf(stderr, "%s round %u: %s: %zu groups\n", tag, round, title, order.size());
        for (std::size_t i = 0; i < order.size() && i < 5; ++i) {
            const Group& g = *order[i];
            std::uint64_t t_count = 0;
            for (const auto& [start, n] : g.arrays) t_count += n;
            char writes[160] = "";
            if (g.tracked_hits)
                std::snprintf(writes, sizeof writes, "; GPU commands of the layer wrote %llu of %llu hit T#s' ranges (%.1f MiB of the buffer written)",
                              static_cast<unsigned long long>(g.written_hits), static_cast<unsigned long long>(g.tracked_hits),
                              double(g.written_bytes) / 1048576.0);
            std::fprintf(stderr,
                         "%s round %u:   #%zu %s base %s size %s (%.2f MiB): %llu hits, %zu distinct T#s, %zu T# arrays "
                         "holding %llu valid T#s%s\n",
                         tag, round, i + 1, g.label.c_str(), hex(g.base).c_str(), hex(g.size).c_str(),
                         double(g.size) / 1048576.0, static_cast<unsigned long long>(g.hits), g.sets.size(), g.arrays.size(),
                         static_cast<unsigned long long>(t_count), writes);
        }
    };
    report("top groups by title allocation", by_allocation);
    report("top groups by containing buffer (slot-133 buffer, alias window, pool chunk or span)", by_owner);
    std::fprintf(stderr, "%s round %u: done in %.2f s\n", tag, round, seconds_since(began));
}

}  // namespace record_locate
