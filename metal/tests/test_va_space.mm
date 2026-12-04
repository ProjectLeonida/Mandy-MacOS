#include "mtl_internal.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <vector>

using gta6rt::metal::MetalBuffer;
using gta6rt::metal::VaSpace;

namespace {

constexpr std::uint64_t kMiB = 1ull << 20, kLarge = 256ull << 20, kTop = ~0ull;

struct BaseSpace {
    struct Entry {
        std::uint64_t size;
        MetalBuffer* buffer;
    };
    std::multimap<std::uint64_t, Entry> ranges_;
    void add(std::uint64_t va, std::uint64_t size, MetalBuffer* buffer) { ranges_.emplace(va, Entry{size, buffer}); }
    void remove(std::uint64_t va, MetalBuffer* buffer) {
        auto [lo, hi] = ranges_.equal_range(va);
        for (auto it = lo; it != hi; ++it) {
            if (it->second.buffer == buffer) {
                ranges_.erase(it);
                return;
            }
        }
    }
    bool resolve(std::uint64_t va, MetalBuffer** buffer, std::uint64_t* offset) const {
        auto it = ranges_.upper_bound(va);
        while (it != ranges_.begin()) {
            --it;
            if (va - it->first < it->second.size) {
                *buffer = it->second.buffer;
                *offset = va - it->first;
                return true;
            }
        }
        return false;
    }
};

struct Live {
    std::uint64_t va, size;
    MetalBuffer* buffer;
};

struct Totals {
    std::uint64_t adds = 0, removes = 0, resolves = 0, found = 0, mismatches = 0, digest = 1469598103934665603ull;
    void mix(std::uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            digest ^= (v >> (i * 8)) & 0xff;
            digest *= 1099511628211ull;
        }
    }
};

struct Run {
    int profile;
    std::mt19937_64 rng;
    VaSpace space;
    BaseSpace base;
    std::vector<Live> live;
    std::uint64_t previous = 0, next_buffer = 1;
    Totals& t;

    std::uint64_t pick(std::uint64_t n) { return n ? rng() % n : 0; }

    std::uint64_t origin() const { return profile == 3 ? 0 : 0x1'0000'0000ull; }

    std::uint64_t span() const {
        return profile == 0 ? 64 * 0x1000ull : profile == 1 ? 64 * 64 * kMiB : profile == 2 ? 4096 * kMiB : 0x40000;
    }

    void range(std::uint64_t* va, std::uint64_t* size) {
        if (profile == 0) {
            static const std::uint64_t sizes[] = {0, 1, 0x800, 0x1000, 0x1001, 0x2000, 0x8000, 0x40000};
            *va = origin() + pick(64) * 0x1000;
            *size = sizes[pick(8)];
        } else if (profile == 1) {
            static const std::uint64_t sizes[] = {1,         4096,       kMiB,       64 * kMiB,  kLarge - 1,
                                                  kLarge,    kLarge + 1, 300 * kMiB, 1024 * kMiB, 3072 * kMiB};
            *va = origin() + pick(64) * 64 * kMiB + (pick(4) ? 0 : pick(3)) - (pick(8) ? 0 : 1);
            *size = sizes[pick(10)];
        } else if (profile == 2) {
            if (live.empty() || pick(400) == 0) {
                *va = origin() + pick(3) * 512 * kMiB;
                *size = 1024 * kMiB + pick(3) * 1024 * kMiB;
            } else {
                *va = origin() + pick(span() / 4096) * 4096;
                *size = pick(8) ? 4096 * (1 + pick(64)) : kMiB * (1 + pick(300));
            }
        } else {
            static const std::uint64_t starts[] = {0, 1, 0xfff, 0x1000, kTop - 0xffff, kTop - 0x1000, kTop - 1, kTop};
            static const std::uint64_t sizes[] = {0, 1, 2, 0x1000, 0x1001, 0xffff, 0x10000, 0x10001, kLarge + 1, kTop, kTop - 1};
            *va = starts[pick(8)];
            *size = sizes[pick(11)];
        }
    }

    void add() {
        Live l{};
        if (!live.empty() && pick(10) == 0) {
            const Live& other = live[pick(live.size())];
            std::uint64_t unused = 0;
            range(&unused, &l.size);
            l.va = other.va;
            l.buffer = pick(2) ? other.buffer : reinterpret_cast<MetalBuffer*>(std::uintptr_t(next_buffer++ * 64));
        } else {
            range(&l.va, &l.size);
            l.buffer = reinterpret_cast<MetalBuffer*>(std::uintptr_t(next_buffer++ * 64));
        }
        space.add(l.va, l.size, l.buffer);
        base.add(l.va, l.size, l.buffer);
        live.push_back(l);
        t.adds++;
    }

    void remove() {
        if (live.empty()) return;
        const std::uint64_t kind = pick(20);
        const std::size_t at = pick(live.size());
        std::uint64_t va = live[at].va;
        MetalBuffer* buffer = live[at].buffer;
        if (kind == 0) buffer = reinterpret_cast<MetalBuffer*>(std::uintptr_t(8));
        if (kind == 1) va += 1;
        space.remove(va, buffer);
        base.remove(va, buffer);
        if (kind > 1) {
            for (std::size_t i = 0; i < live.size(); ++i) {
                if (live[i].va == va && live[i].buffer == buffer) {
                    live.erase(live.begin() + std::ptrdiff_t(i));
                    break;
                }
            }
        }
        t.removes++;
    }

    std::uint64_t address() {
        const std::uint64_t kind = pick(100);
        if (kind < 30) {
            static const std::uint64_t steps[] = {0, 1, 16, 4096};
            const std::uint64_t d = pick(6) < 4 ? steps[pick(4)] : pick(2) ? pick(4096) : pick(kMiB);
            return pick(2) ? previous + d : previous - d;
        }
        if (kind < 70 && !live.empty()) {
            const Live& l = live[pick(live.size())];
            switch (pick(8)) {
            case 0: return l.va - 1;
            case 1: return l.va;
            case 2: return l.va + 1;
            case 3: return l.va + l.size - 1;
            case 4: return l.va + l.size;
            case 5: return l.va + l.size + 1;
            default: return l.va + pick(l.size);
            }
        }
        if (kind < 85 && !live.empty()) {
            const Live& l = live[pick(live.size())];
            return l.va + kLarge + pick(3) - 1 + (pick(2) ? 0 : pick(64) * 4096);
        }
        if (profile == 3) {
            static const std::uint64_t at[] = {0, 1, 2, 0xfff, 0x1000, 0x1001, 0xffff, 0x10000, kTop, kTop - 1, kTop - 2,
                                               kTop - 0x1000, kTop - 0xffff, kTop - 0x10000, kTop / 2};
            return at[pick(15)];
        }
        return origin() - 0x2000 + pick(span() + 0x4000 + (profile ? 2 * kLarge : 0));
    }

    void resolve() {
        const std::uint64_t va = address();
        previous = va;
        MetalBuffer *got = nullptr, *want = nullptr;
        std::uint64_t got_offset = 0, want_offset = 0;
        const bool a = space.resolve(va, &got, &got_offset);
        const bool b = base.resolve(va, &want, &want_offset);
        t.resolves++;
        t.found += b;
        t.mix(va);
        t.mix(a);
        if (a) {
            t.mix(std::uint64_t(reinterpret_cast<std::uintptr_t>(got)));
            t.mix(got_offset);
        }
        if (a == b && (!a || (got == want && got_offset == want_offset))) return;
        if (t.mismatches++ < 8)
            std::printf("profile %d: 0x%llx resolves to %s %p + 0x%llx, the base walk gives %s %p + 0x%llx (%zu ranges)\n",
                        profile, (unsigned long long)va, a ? "buffer" : "nothing", (void*)got,
                        (unsigned long long)got_offset, b ? "buffer" : "nothing", (void*)want,
                        (unsigned long long)want_offset, live.size());
    }

    void go(std::uint32_t steps) {
        const std::size_t cap = profile == 2 ? 3000 : profile == 3 ? 24 : 160;
        for (std::uint32_t i = 0; i < steps; ++i) {
            const std::uint64_t r = pick(100);
            const bool grow = profile == 2 && live.size() < cap / 2;
            if (r < (grow ? 40u : 10u)) {
                if (live.size() < cap) add();
            } else if (r < (grow ? 42u : 18u)) {
                remove();
            } else {
                resolve();
            }
        }
    }
};

}  // namespace

int main(int argc, char** argv) {
    std::uint32_t seeds = 6, steps = 30000;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto num = [&] { return i + 1 < argc ? std::uint32_t(std::strtoul(argv[++i], nullptr, 0)) : 0u; };
        if (a == "--seeds") seeds = num();
        else if (a == "--steps") steps = num();
        else {
            std::printf("usage: %s [--seeds n] [--steps n]\n", argv[0]);
            return 2;
        }
    }
    static const char* names[4] = {"page grid", "large ranges", "arena with placed ranges", "ends of the address space"};
    Totals all;
    std::uint64_t hits = 0;
    bool thin = false;
    for (int profile = 0; profile < 4; ++profile) {
        Totals t;
        std::uint64_t profile_hits = 0;
        for (std::uint32_t s = 0; s < seeds; ++s) {
            Run r{profile, std::mt19937_64(1000 * std::uint64_t(profile) + s + 1), {}, {}, {}, 0, 1, t};
            r.go(steps);
#ifndef VA_SPACE_BASE
            profile_hits += r.space.memo_hits();
#endif
        }
        std::printf("%s: %llu adds, %llu removes, %llu resolves (%llu found), %llu from the memo, %llu differ\n",
                    names[profile], (unsigned long long)t.adds, (unsigned long long)t.removes,
                    (unsigned long long)t.resolves, (unsigned long long)t.found, (unsigned long long)profile_hits,
                    (unsigned long long)t.mismatches);
        thin = thin || !t.found || t.found == t.resolves || !t.adds || !t.removes;
        all.adds += t.adds;
        all.removes += t.removes;
        all.resolves += t.resolves;
        all.found += t.found;
        all.mismatches += t.mismatches;
        all.mix(t.digest);
        hits += profile_hits;
    }
    std::printf("total: %llu adds, %llu removes, %llu resolves, %llu from the memo, %llu differ, digest %016llx\n",
                (unsigned long long)all.adds, (unsigned long long)all.removes, (unsigned long long)all.resolves,
                (unsigned long long)hits, (unsigned long long)all.mismatches, (unsigned long long)all.digest);
    bool ok = all.mismatches == 0 && !thin;
#ifndef VA_SPACE_BASE
    if (seeds && steps >= 1000 && hits < all.resolves / 20) {
        std::printf("the memo answered too few resolves for the comparison to cover it\n");
        ok = false;
    }
#endif
    if (thin) std::printf("a profile found nothing, found everything or changed no ranges\n");
    std::printf("metal_test_va_space: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
