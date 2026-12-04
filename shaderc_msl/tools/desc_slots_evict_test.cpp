// Unit test of the title-copy eviction's state (bindless::TitleEvictState) and of the slot-table stamp harvest
// (bindless::harvest_slot_stamps) over generation buffers kept as MetalBindless::flush_slots keeps them.
//   desc_slots_evict_test        (built with the layer's flags, as desc_slots_gen)
#include "metal_bindless.h"

#include <cstdio>
#include <vector>

using namespace leonida;
using namespace leonida::bindless;

static int failures = 0;
#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) {                                                      \
            std::printf("FAIL line %d: %s\n", __LINE__, #c);             \
            ++failures;                                                  \
        }                                                                \
    } while (0)

static DescriptorKey key(std::uint32_t n) {
    DescriptorKey k{};
    for (int i = 0; i < 8; ++i) k[i] = n * 0x9E3779B1u + std::uint32_t(i) * 0x1000193u + 1;
    return k;
}

static std::vector<std::uint32_t> gpu_copy(const SlotTable& t) {
    std::vector<std::uint32_t> w(t.size_words());
    t.write_to_buffer(w.data());
    return w;
}

// What a stamping lookup does on the GPU: the hit slot's word 10 set when it reads 0.
static bool gpu_stamp(std::vector<std::uint32_t>& w, const DescriptorKey& k) {
    const std::uint32_t mask = w[0], shift = w[1];
    const std::uint32_t home = (slot_hash(k.data()) >> shift) & mask;
    for (std::uint32_t d = 0; d < kSlotProbes; ++d) {
        std::uint32_t* s = &w[kSlotHeaderWords + std::size_t((home + d) & mask) * kSlotWords];
        if (std::memcmp(s, k.data(), 32) == 0 && s[8]) {
            if (!s[10]) s[10] = 1;
            return true;
        }
    }
    return false;
}

static bool has(const std::vector<DescriptorKey>& v, const DescriptorKey& k) {
    return std::find(v.begin(), v.end(), k) != v.end();
}

static void state_machine() {
    TitleEvictState st(8);
    const std::uint64_t a = 0x7000100000ull, b = 0x7000200000ull;
    // evict: watched from serial 1, idle after 8 presents without a use
    CHECK(!st.idle(a, 1));
    CHECK(!st.idle(a, 8));
    CHECK(st.idle(a, 9));
    st.evicted(a);
    CHECK(st.is_evicted(a) && !st.wanted(a));
    CHECK(!st.idle(a, 30));
    // re-use: a stamp while evicted wants it back; restored counts as a use
    st.used(a, 12);
    CHECK(st.wanted(a));
    st.restored(a, 12);
    CHECK(!st.is_evicted(a) && !st.wanted(a));
    CHECK(!st.idle(a, 19));
    CHECK(st.idle(a, 20));
    // a use in the frame before the sweep keeps it
    st.used(a, 27);
    CHECK(!st.idle(a, 28));
    // a late stamp (an in-flight generation harvested later) reported with an older serial never moves the use back
    st.used(a, 3);
    CHECK(!st.idle(a, 34) && st.idle(a, 35));
    // a T# in a console heap (the sweep's CPU stamp) while evicted: wanted back
    CHECK(!st.idle(b, 40));
    CHECK(st.idle(b, 48));
    st.evicted(b);
    st.used(b, 50);
    CHECK(st.wanted(b));
    // a refused eviction counts as a use
    TitleEvictState r(4);
    CHECK(!r.idle(b, 0) && r.idle(b, 4));
    r.used(b, 4);
    CHECK(!r.idle(b, 7) && r.idle(b, 8));
    // gone while evicted: no longer evicted, watched again with its last use
    r.evicted(b);
    r.gone(b);
    CHECK(!r.is_evicted(b) && !r.wanted(b) && r.idle(b, 8));
    CHECK(st.watched() == 2 && st.evicted_count() == 1);
}

static void harvest_over_generations() {
    SlotTable t(16);
    for (std::uint32_t n = 1; n <= 40; ++n) t.insert(key(n).data(), n);
    t.take_changes();
    InPlaceRefills refills;
    std::vector<std::uint32_t> a = gpu_copy(t);  // generation A, current
    std::vector<DescriptorKey> out;

    // stamps appear for exactly the keys looked up
    CHECK(gpu_stamp(a, key(3)) && gpu_stamp(a, key(7)));
    CHECK(!gpu_stamp(a, key(999)));
    CHECK(harvest_slot_stamps(a.data(), a.size() * 4, out) == 2);
    CHECK(out.size() == 2 && has(out, key(3)) && has(out, key(7)));
    out.clear();
    CHECK(harvest_slot_stamps(a.data(), a.size() * 4, out) == 0);

    // in-place writes (fill another slot, index change of the stamped key) keep the stamp word
    CHECK(gpu_stamp(a, key(5)));
    t.insert(key(41).data(), 41);
    t.insert(key(5).data(), 105);
    const InPlaceResult ip = write_slots_in_place(a.data(), t, t.take_changes().slots, refills, 1, 1);
    CHECK(ip.written);
    CHECK(harvest_slot_stamps(a.data(), a.size() * 4, out) == 1 && has(out, key(5)));
    out.clear();

    // an erased key's stamp is dropped (index 0), not reported under another key
    CHECK(gpu_stamp(a, key(9)));
    t.erase(key(9).data(), true);
    CHECK(write_slots_in_place(a.data(), t, t.take_changes().slots, refills, 2, 2).written);
    CHECK(harvest_slot_stamps(a.data(), a.size() * 4, out) == 0);

    // in flight: A is retired for a new generation B; work encoded with A stamps A after B exists. Reading every
    // live generation finds both; A's stamps are taken before A is freed.
    for (std::uint32_t n = 42; n <= 200; ++n) t.insert(key(n).data(), n);
    t.take_changes();
    std::vector<std::uint32_t> b = gpu_copy(t);
    CHECK(gpu_stamp(a, key(11)));
    CHECK(gpu_stamp(b, key(150)));
    CHECK(harvest_slot_stamps(a.data(), a.size() * 4, out) + harvest_slot_stamps(b.data(), b.size() * 4, out) == 2);
    CHECK(has(out, key(11)) && has(out, key(150)));
    out.clear();

    // a reused generation is written whole: a stamp left in it is lost unless taken first (flush_slots harvests
    // a generation before writing it)
    CHECK(gpu_stamp(b, key(13)));
    std::vector<std::uint32_t> b2 = b;
    t.write_to_buffer(b2.data());
    CHECK(harvest_slot_stamps(b2.data(), b2.size() * 4, out) == 0);
    CHECK(harvest_slot_stamps(b.data(), b.size() * 4, out) == 1 && has(out, key(13)));
    t.write_to_buffer(b.data());
    out.clear();

    // a buffer that is not a slot generation, or too short for its header's mask, is not read
    std::vector<std::uint32_t> junk(64, 0);
    CHECK(harvest_slot_stamps(junk.data(), junk.size() * 4, out) == 0);
    CHECK(harvest_slot_stamps(b.data(), 64 * 4, out) == 0);
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    state_machine();
    harvest_over_generations();
    std::printf("RESULT evict_test: %d failed\n", failures);
    return failures ? 1 : 0;
}
