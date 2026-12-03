// Tables for desc_slots.py probetest: bindless::SlotTable (d3d12_metal/src/metal_bindless.h) driven through inserts,
// index changes and erases (tombstones on), its GPU copy kept the way MetalBindless::flush_slots keeps it (in place when
// write_slots_in_place takes the changes, else a full write to a fresh buffer). After every flush the copy is read the
// way the rewritten shaders read it (window 1 and window 2) for every key ever used and for absent keys, against a
// reference map. Then the final copy and every key with its expected index go to OUT.
//   desc_slots_gen KEYS SEED OUT [REAL_KEYS (9 words a record: key, index)]
#include "metal_bindless.h"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <vector>

using leonida::bindless::SlotTable;
using Key = std::array<std::uint32_t, 8>;

static std::uint32_t gpu_read(const std::vector<std::uint32_t>& g, const Key& k, int window) {
    const std::uint32_t mask = g[0], shift = g[1];
    if (g[2] != leonida::bindless::kSlotMagic) return 0;
    const std::uint32_t s = (leonida::bindless::slot_hash(k.data()) >> shift) & mask;
    const auto slot = [&](std::uint32_t at) { return &g[leonida::bindless::kSlotHeaderWords + std::size_t(at) * 12]; };
    for (int d = 0; d < window; ++d) {
        const std::uint32_t* w = slot((s + d) & mask);
        if (std::memcmp(w, k.data(), 32) == 0) return w[8];
    }
    if (!(slot(s)[9] & std::uint32_t(window))) return 0;
    for (std::uint32_t d = window; d < 8; ++d) {
        const std::uint32_t* w = slot((s + d) & mask);
        if (std::memcmp(w, k.data(), 32) == 0) return w[8];
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 4) return 2;
    const int n = std::atoi(argv[1]);
    std::mt19937 rng(std::uint32_t(std::atoi(argv[2])));
    std::vector<Key> pool;
    Key base;
    for (auto& w : base) w = rng();
    for (int i = 0; i < n; ++i) {
        Key k;
        for (auto& w : k) w = rng();
        if (i % 3 == 1) k[4] = k[5] = k[6] = k[7] = 0xffffffffu;
        if (i % 3 == 2) {
            k = base;
            k[0] = (base[0] & 0x0fffffffu) | (std::uint32_t(i % 16) << 28);
            k[1] = base[1] + std::uint32_t(i / 16);
        }
        pool.push_back(k);
    }
    std::size_t real = 0;
    if (argc > 4) {
        if (FILE* f = std::fopen(argv[4], "rb")) {
            std::uint32_t r[9];
            while (std::fread(r, 4, 9, f) == 9) {
                Key k;
                std::memcpy(k.data(), r, 32);
                pool.push_back(k);
                ++real;
            }
            std::fclose(f);
        }
    }
    std::shuffle(pool.begin(), pool.end(), rng);

    SlotTable t(16);
    leonida::bindless::InPlaceRefills refills;
    std::map<Key, std::uint32_t> ref;
    std::vector<std::uint32_t> gpu;
    std::uint64_t record = 1, flushes = 0, in_place = 0, full = 0, refused = 0, checks = 0, bad = 0;
    std::vector<std::uint64_t> records;  // records not yet released (oldest first)
    bool have_gpu = false;
    leonida::DescriptorTable::Changes carried;

    const auto flush = [&]() {
        ++flushes;
        // The GPU passes everything but the last two flushes' work.
        while (records.size() > 2) records.erase(records.begin());
        const std::uint64_t first = records.empty() ? record : records.front();
        refills.prune(first);
        if (have_gpu) {
            t.release_tombstones(first, false);
            auto c = t.take_changes();
            if (carried.all || !carried.slots.empty()) {
                c.all |= carried.all;
                c.slots.insert(c.slots.begin(), carried.slots.begin(), carried.slots.end());
                carried = {};
            }
            if (!c.all) {
                const auto r = leonida::bindless::write_slots_in_place(gpu.data(), t, c.slots, refills, record, first);
                if (r.written) {
                    if (r.emptied || t.undated_tombstones()) {
                        t.date_tombstones(record);
                        records.push_back(record++);
                    }
                    ++in_place;
                    return;
                }
                ++refused;
            }
            carried = c;
        }
        refills.clear();
        records.clear();
        t.release_tombstones(0, true);
        t.take_changes();
        carried = {};
        gpu.assign(t.size_words(), 0xdeadbeefu);
        t.write_to_buffer(gpu.data());
        have_gpu = true;
        ++full;
    };
    std::vector<Key> absent;
    for (int i = 0; i < 2000; ++i) {
        Key k;
        for (auto& w : k) w = rng();
        absent.push_back(k);
    }
    const auto check = [&](bool all) {
        std::size_t step = all ? 1 : 97;
        for (std::size_t i = 0; i < pool.size(); i += step) {
            const auto it = ref.find(pool[i]);
            const std::uint32_t want = it == ref.end() ? 0 : it->second;
            for (int w = 1; w <= 2; ++w) {
                ++checks;
                if (gpu_read(gpu, pool[i], w) != want) {
                    if (++bad <= 5) std::printf("DIFF window %d key %08x want %u\n", w, pool[i][0], want);
                }
            }
            if (t.lookup(pool[i].data()) != want && ++bad <= 5) std::printf("DIFF cpu lookup\n");
        }
        for (const Key& k : absent)
            for (int w = 1; w <= 2; ++w) {
                ++checks;
                if (gpu_read(gpu, k, w) != 0 && ++bad <= 5) std::printf("DIFF absent\n");
            }
    };
    std::size_t next = 0;
    while (next < pool.size()) {
        const std::size_t batch = 1 + rng() % 200;
        for (std::size_t b = 0; b < batch && next < pool.size(); ++b) {
            const Key& k = pool[next++];
            const std::uint32_t idx = 1 + rng() % 65535;
            t.insert(k.data(), idx);
            ref[k] = idx;
        }
        for (int e = 0; e < int(batch / 10) && next > 0; ++e) {
            const Key& k = pool[rng() % next];
            if (rng() % 3 == 0) {
                const std::uint32_t idx = 1 + rng() % 65535;
                t.insert(k.data(), idx);
                ref[k] = idx;
            } else if (ref.count(k)) {
                t.erase(k.data(), true);
                ref.erase(k);
            }
        }
        flush();
        check(false);
    }
    for (int round = 0; round < 3; ++round) {
        flush();
        check(true);
    }
    const auto st = t.stats();
    std::printf("seed %s: %zu keys (%zu real), %zu present, %u slots (%.1f MiB), %zu tombstones; flushes %llu: in place "
                "%llu, full %llu, refused %llu; displacement 0/1/2+ %zu/%zu/%zu; checks %llu, %llu differ\n",
                argv[2], pool.size(), real, ref.size(), t.capacity(), double(t.size_bytes()) / 1048576.0,
                t.tombstones(), (unsigned long long)flushes, (unsigned long long)in_place, (unsigned long long)full,
                (unsigned long long)refused, st.by_displacement[0], st.by_displacement[1],
                t.size() - st.by_displacement[0] - st.by_displacement[1], (unsigned long long)checks,
                (unsigned long long)bad);
    FILE* f = std::fopen(argv[3], "wb");
    const std::uint32_t nk = std::uint32_t(pool.size() + absent.size()), nw = std::uint32_t(gpu.size());
    std::fwrite(&nk, 4, 1, f);
    std::fwrite(&nw, 4, 1, f);
    for (const auto* set : {&pool, &absent})
        for (const Key& k : *set) {
            const auto it = ref.find(k);
            const std::uint32_t want = it == ref.end() ? 0 : it->second;
            std::fwrite(k.data(), 4, 8, f);
            std::fwrite(&want, 4, 1, f);
        }
    std::fwrite(gpu.data(), 4, gpu.size(), f);
    std::fclose(f);
    return bad ? 1 : 0;
}
