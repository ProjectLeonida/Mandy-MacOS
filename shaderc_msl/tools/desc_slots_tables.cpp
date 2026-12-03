// Probe tables for the desc_slots A/B: the same keys and indices as an FNV-1a and an fmix32 DescriptorTable
// (portable/src/descriptor_table.h, the layer's insert / relocation / growth) and as a bindless::SlotTable
// (d3d12_metal/src/metal_bindless.h), each written as the layer writes its GPU buffer, to a sparse file for
// desc_slots_probe ("lib_tables": u64 byte size, then segments of u64 offset, u32 bytes, bytes).
//   desc_slots_tables KEYS OUTPREFIX [MIN_SLOTS] [FNV_MIN_SLOTS]
// KEYS: records of 9 u32 (key words, index), inserted in file order. Writes OUTPREFIX.{fnv1a,fmix32,slots}.tbl and
// prints sizes and where the keys landed.
#include "metal_bindless.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

static void write_sparse(const char* path, const std::vector<std::uint32_t>& w) {
    FILE* f = std::fopen(path, "wb");
    const std::uint64_t total = w.size() * 4;
    std::fwrite(&total, 8, 1, f);
    std::size_t i = 0;
    while (i < w.size()) {
        if (!w[i]) {
            ++i;
            continue;
        }
        std::size_t j = i;
        std::size_t zeros = 0;
        while (j < w.size() && zeros < 64) {
            zeros = w[j] ? 0 : zeros + 1;
            ++j;
        }
        const std::size_t end = j - zeros;
        const std::uint64_t off = i * 4;
        const std::uint32_t n = std::uint32_t((end - i) * 4);
        std::fwrite(&off, 8, 1, f);
        std::fwrite(&n, 4, 1, f);
        std::fwrite(&w[i], 4, end - i, f);
        i = j;
    }
    std::fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    std::vector<std::array<std::uint32_t, 9>> recs;
    if (FILE* f = std::fopen(argv[1], "rb")) {
        std::array<std::uint32_t, 9> r;
        while (std::fread(r.data(), 4, 9, f) == 9) recs.push_back(r);
        std::fclose(f);
    }
    const std::uint32_t min_slots = argc > 3 ? std::uint32_t(std::atoi(argv[3])) : 1024;
    const std::uint32_t fnv_min = argc > 4 ? std::uint32_t(std::atoi(argv[4])) : min_slots;
    leonida::DescriptorTable fnv(fnv_min, leonida::DescriptorHashKind::fnv1a);
    leonida::DescriptorTable fmix(min_slots, leonida::DescriptorHashKind::fnv1a_fmix32);
    leonida::bindless::SlotTable slots(min_slots);
    for (const auto& r : recs) {
        fnv.insert(r.data(), r[8]);
        fmix.insert(r.data(), r[8]);
        slots.insert(r.data(), r[8]);
    }
    std::size_t bad = 0;
    for (const auto& r : recs)
        bad += fnv.lookup(r.data()) != r[8] || fmix.lookup(r.data()) != r[8] || slots.lookup(r.data()) != r[8];
    const std::string pre = argv[2];
    write_sparse((pre + ".fnv1a.tbl").c_str(), fnv.build_gpu_buffer());
    write_sparse((pre + ".fmix32.tbl").c_str(), fmix.build_gpu_buffer());
    std::vector<std::uint32_t> sw(slots.size_words());
    slots.write_to_buffer(sw.data());
    write_sparse((pre + ".slots.tbl").c_str(), sw);
    const auto ps = [](const leonida::DescriptorTable& t) { return t.probe_stats(); };
    const auto a = ps(fnv), b = ps(fmix);
    const auto s = slots.stats();
    std::printf("keys %zu (mismatch %zu); fnv1a %zu slots %.1f MiB mean hit probes %.2f; fmix32 %zu slots %.1f MiB mean "
                "%.2f; slots %u slots %.1f MiB at home %zu next %zu further %zu\n",
                recs.size(), bad, fnv.capacity(), fnv.size_bytes() / 1048576.0, a.mean_hit_probes, fmix.capacity(),
                fmix.size_bytes() / 1048576.0, b.mean_hit_probes, slots.capacity(), slots.size_bytes() / 1048576.0,
                s.by_displacement[0], s.by_displacement[1], slots.size() - s.by_displacement[0] - s.by_displacement[1]);
    return bad ? 1 : 0;
}
