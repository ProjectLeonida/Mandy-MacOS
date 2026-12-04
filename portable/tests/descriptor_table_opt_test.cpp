#include "descriptor_table.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using leonida::DescriptorHashKind;
using leonida::DescriptorKey;
using leonida::DescriptorTable;

namespace {

int g_failed = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok   " : "FAIL ", what);
    if (!ok) ++g_failed;
}

DescriptorTable make(bool on, DescriptorHashKind kind) {
    if (on) setenv("GTA6RT_GDK_DESCRIPTOR_SEQLOCK", "1", 1);
    else unsetenv("GTA6RT_GDK_DESCRIPTOR_SEQLOCK");
    return DescriptorTable(16, kind);
}

DescriptorKey key_of(std::mt19937& rng, int style) {
    DescriptorKey k{};
    for (auto& d : k) d = rng();
    if (style == 1) {
        k[0] &= 0xF0000000u;
        k[2] = 0;
    } else if (style == 2) {
        k[4] = k[5] = k[6] = k[7] = 0xFFFFFFFFu;
    }
    return k;
}

bool same_changes(DescriptorTable::Changes a, DescriptorTable::Changes b) {
    std::sort(a.slots.begin(), a.slots.end());
    std::sort(b.slots.begin(), b.slots.end());
    return a.all == b.all && a.slots == b.slots;
}

bool same_stats(const DescriptorTable::ProbeStats& a, const DescriptorTable::ProbeStats& b) {
    return a.occupied == b.occupied && a.capacity == b.capacity && a.by_displacement == b.by_displacement &&
           a.homes_shared == b.homes_shared && a.mean_hit_probes == b.mean_hit_probes;
}

void differential(DescriptorHashKind kind, unsigned seed) {
    DescriptorTable off = make(false, kind);
    DescriptorTable on = make(true, kind);
    std::mt19937 rng(seed);
    std::vector<DescriptorKey> keys;
    int mismatches = 0;
    int throws_off = 0, throws_on = 0;
    for (int step = 0; step < 60000; ++step) {
        const unsigned op = rng() % 100;
        DescriptorKey k;
        if (keys.empty() || op < 30) {
            k = key_of(rng, static_cast<int>(rng() % 3));
            keys.push_back(k);
        } else {
            k = keys[rng() % keys.size()];
        }
        if (op < 60) {
            const std::uint32_t index = 1 + rng() % 4;
            DescriptorTable::InsertResult a{}, b{};
            bool ta = false, tb = false;
            try { a = off.insert_or_update(k.data(), index); } catch (const std::length_error&) { ta = true; }
            try { b = on.insert_or_update(k.data(), index); } catch (const std::length_error&) { tb = true; }
            throws_off += ta;
            throws_on += tb;
            if (ta != tb || a != b) ++mismatches;
        } else if (op < 75) {
            if (off.erase(k) != on.erase(k)) ++mismatches;
        } else if (op < 95) {
            if (off.lookup(k) != on.lookup(k) || off.contains(k) != on.contains(k)) ++mismatches;
        } else if (op < 99) {
            if (!same_changes(off.take_changes(), on.take_changes())) ++mismatches;
        } else if (rng() % 40 == 0) {
            off.clear();
            on.clear();
        }
    }
    check(mismatches == 0, "60000 random inserts, updates, erases and lookups: every result matches the locked path");
    check(throws_off == throws_on, "the same inserts are refused");
    check(off.build_gpu_buffer() == on.build_gpu_buffer(), "the GPU buffer is byte for byte the same");
    check(off.size() == on.size() && off.capacity() == on.capacity() && off.mask() == on.mask(),
          "size, capacity and mask match");
    check(same_stats(off.probe_stats(), on.probe_stats()), "probe statistics match");
    check(off.export_keys() == on.export_keys(), "exported keys match");
    std::vector<std::uint32_t> a(off.size_dwords()), b(on.size_dwords());
    off.write_to_buffer(a.data());
    on.write_to_buffer(b.data());
    check(a == b, "write_to_buffer matches");
}

void stress(bool on) {
    DescriptorTable table = make(on, DescriptorHashKind::fnv1a_fmix32);
    std::mt19937 rng(77);
    std::vector<DescriptorKey> stable;
    for (std::uint32_t i = 0; i < 2000; ++i) {
        DescriptorKey k = key_of(rng, static_cast<int>(i % 3));
        k[7] = i;
        stable.push_back(k);
        table.insert(k, i + 1);
    }
    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> wrong{0}, reads{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < 6; ++t) {
        threads.emplace_back([&, t] {
            std::mt19937 r(500 + t);
            std::uint64_t n = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                const std::uint32_t i = r() % stable.size();
                if (table.lookup(stable[i]) != i + 1 || !table.contains(stable[i])) wrong.fetch_add(1);
                ++n;
            }
            reads.fetch_add(n);
        });
    }
    std::vector<std::thread> writers;
    for (int w = 0; w < 2; ++w) {
        writers.emplace_back([&, w] {
            std::mt19937 r(900 + w);
            std::vector<DescriptorKey> mine;
            for (int i = 0; i < 40000; ++i) {
                DescriptorKey k = key_of(r, i % 3);
                k[6] = 0x80000000u | static_cast<std::uint32_t>(w);
                mine.push_back(k);
                table.insert(k, 7);
                if (i % 3 == 0) table.erase(mine[r() % mine.size()]);
                if (table.lookup(k) != 7 && i % 3 != 0) wrong.fetch_add(1);
            }
        });
    }
    for (auto& w : writers) w.join();
    stop.store(true);
    for (auto& t : threads) t.join();
    char what[160];
    std::snprintf(what, sizeof what,
                  "seqlock=%d: 6 readers (%llu lookups) during 80000 inserts, erases and grows always see the stable keys",
                  on ? 1 : 0, static_cast<unsigned long long>(reads.load()));
    check(wrong.load() == 0, what);
}

void grows(bool on) {
    std::atomic<std::uint64_t> wrong{0}, reads{0};
    for (unsigned round = 0; round < 200; ++round) {
        DescriptorTable table = make(on, DescriptorHashKind::fnv1a_fmix32);
        std::mt19937 rng(1000 + round);
        std::vector<DescriptorKey> stable;
        for (std::uint32_t i = 0; i < 6; ++i) {
            DescriptorKey k = key_of(rng, static_cast<int>(i % 3));
            k[7] = i;
            stable.push_back(k);
            table.insert(k, i + 1);
        }
        std::atomic<bool> stop{false};
        std::vector<std::thread> threads;
        for (int t = 0; t < 2; ++t) {
            threads.emplace_back([&] {
                std::uint64_t n = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    for (std::uint32_t i = 0; i < stable.size(); ++i)
                        if (table.lookup(stable[i]) != i + 1 || !table.contains(stable[i])) wrong.fetch_add(1);
                    n += stable.size();
                }
                reads.fetch_add(n);
            });
        }
        for (int i = 0; i < 2000; ++i) {
            DescriptorKey k = key_of(rng, i % 3);
            k[6] = 0x80000000u;
            table.insert(k, 7);
        }
        stop.store(true);
        for (auto& t : threads) t.join();
    }
    char what[160];
    std::snprintf(what, sizeof what,
                  "seqlock=%d: 2 readers (%llu lookups) see the stable keys while 200 tables grow from 16 slots to 4096",
                  on ? 1 : 0, static_cast<unsigned long long>(reads.load()));
    check(wrong.load() == 0, what);
}

void bench() {
    for (int writers : {0, 1}) {
        for (bool on : {false, true}) {
            for (int readers : {1, 4, 8}) {
                DescriptorTable table = make(on, DescriptorHashKind::fnv1a_fmix32);
                std::mt19937 rng(3);
                std::vector<DescriptorKey> keys;
                for (std::uint32_t i = 0; i < 4096; ++i) {
                    keys.push_back(key_of(rng, static_cast<int>(i % 3)));
                    table.insert(keys.back(), i + 1);
                }
                std::atomic<bool> stop{false};
                std::thread writer;
                if (writers) {
                    writer = std::thread([&] {
                        std::mt19937 r(11);
                        std::uint32_t n = 0;
                        while (!stop.load(std::memory_order_relaxed)) {
                            const DescriptorKey& k = keys[r() % keys.size()];
                            table.insert_or_update(k.data(), (++n % 2) ? 1 : 2);
                            std::this_thread::sleep_for(std::chrono::microseconds(20));
                        }
                    });
                }
                constexpr int kOps = 400000;
                std::atomic<std::uint64_t> sink{0};
                const auto start = std::chrono::steady_clock::now();
                std::vector<std::thread> threads;
                for (int t = 0; t < readers; ++t) {
                    threads.emplace_back([&, t] {
                        std::uint64_t s = 0;
                        for (int i = 0; i < kOps; ++i) s += table.lookup(keys[(i * 2654435761u + t) & 4095]);
                        sink.fetch_add(s);
                    });
                }
                for (auto& t : threads) t.join();
                const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - start).count();
                stop.store(true);
                if (writer.joinable()) writer.join();
                std::printf("bench lookup seqlock=%d readers=%d writer=%d wall_ns_per_lookup=%.1f aggregate_mlookups_per_s=%.1f\n",
                            on ? 1 : 0, readers, writers, ns / kOps, readers * kOps / ns * 1000.0);
            }
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc == 2 && std::strcmp(argv[1], "bench") == 0) {
        bench();
        return 0;
    }
    differential(DescriptorHashKind::fnv1a, 1);
    differential(DescriptorHashKind::fnv1a_fmix32, 2);
    stress(false);
    stress(true);
    grows(false);
    grows(true);
    std::printf("%d failure(s)\n", g_failed);
    return g_failed ? 1 : 0;
}
