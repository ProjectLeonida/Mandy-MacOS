#pragma once

// Set 0 of the translated shaders on Metal: d3d12_vulkan/src/vulkan_bindless.h's binding map and index spaces over 29
// gpu::DescriptorHeaps (one argument buffer per contract binding, the split recipe), and the descriptor hash table of
// binding 2 (descriptor_table.h, unchanged) in a shared buffer. Index 0 of every binding is a fallback of the kind
// the binding declares, as on the Vulkan path.

#include "descriptor_table.h"
#include "metal_context.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <deque>
#include <iterator>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace leonida {

enum class ImageDimension : std::uint32_t { dim_2d, dim_2d_array, dim_3d, dim_1d, dim_1d_array, dim_2d_ms, dim_2d_ms_array };

struct StorageViews {
    gpu::Texture* as_float = nullptr;
    gpu::Texture* as_uint = nullptr;
    gpu::Texture* as_sint = nullptr;
    gpu::Texture* r32ui = nullptr;
};

namespace bindless {
inline constexpr std::uint32_t first_ms_binding = 20;
inline constexpr std::uint32_t ms_binding_count = 6;
inline constexpr std::uint32_t first_1d_array_storage_binding = 26;
inline constexpr std::uint32_t no_binding = 0xffffffffu;

constexpr bool multisampled(ImageDimension d) {
    return d == ImageDimension::dim_2d_ms || d == ImageDimension::dim_2d_ms_array;
}
constexpr std::uint32_t sampled_binding(ImageDimension d, std::uint32_t component_class = 0) {
    constexpr std::uint32_t by_dimension[] = {0, 3, 6, 5, no_binding, first_ms_binding, first_ms_binding + 1};
    return by_dimension[std::uint32_t(d)] + (multisampled(d) ? component_class * 2 : 0);
}
constexpr std::uint32_t storage_binding(ImageDimension d, std::uint32_t component_class) {
    if (d == ImageDimension::dim_1d_array) return first_1d_array_storage_binding + component_class;
    return multisampled(d) ? no_binding : 8 + 3 * std::uint32_t(d) + component_class;
}
constexpr std::uint32_t r32ui_binding(ImageDimension d) {
    return d == ImageDimension::dim_2d ? 4 : d == ImageDimension::dim_3d ? 7 : no_binding;
}

// The descriptor hash table written in place, into the buffer the GPU may be reading (MetalBindless::flush). A
// shader matches a slot's 8 key words and then loads its index, with no order between those loads and no pad check,
// so it can see any mix of a slot's old and new words. A change is safe when every mix gives an index the key had or
// 0 (the fallback): a new index for the same key; a key into an empty slot (all zeros); a key removed. One key replaced
// by another is not (a mix can pair the old key with the new index), nor is a refill of a slot emptied in place while
// GPU work that may have read it is in flight (its cached old key can pair with the new index): both go to a new
// generation instead.
class InPlaceRefills {
public:
    void emptied(std::uint32_t slot, std::uint64_t record) { emptied_[slot] = record; }
    bool blocked(std::uint32_t slot, std::uint64_t first_unreleased) const {
        const auto it = emptied_.find(slot);
        return it != emptied_.end() && it->second >= first_unreleased;
    }
    void prune(std::uint64_t first_unreleased) {
        if (emptied_.empty() || first_unreleased == pruned_) return;
        pruned_ = first_unreleased;
        for (auto it = emptied_.begin(); it != emptied_.end();)
            it = it->second < first_unreleased ? emptied_.erase(it) : std::next(it);
    }
    void clear() { emptied_.clear(); }
    std::size_t size() const { return emptied_.size(); }

private:
    std::unordered_map<std::uint32_t, std::uint64_t> emptied_;
    std::uint64_t pruned_ = 0;
};

// A CPU-only placeholder that keeps a slot emptied in place from taking another key until the GPU work that may have
// read the old key has passed (MetalBindless::erase_key / flush). Its key hashes to exactly that slot, so the table
// puts it there; the GPU copy of a tombstone slot stays all zeros (bindless::write_in_place). Key words 0-2 mark it.
inline constexpr std::uint32_t kTombstoneMark[3] = {0x70AB570Eu, 0xDEADDEADu, 0x5107DEADu};

inline bool is_tombstone(const std::uint32_t* key) {
    return key[0] == kTombstoneMark[0] && key[1] == kTombstoneMark[1] && key[2] == kTombstoneMark[2];
}

inline std::uint32_t odd_inverse(std::uint32_t a) {
    std::uint32_t x = a;
    for (int i = 0; i < 5; ++i) x *= 2u - a * x;
    return x;
}

// fmix32 run backwards: the value whose fmix32 is `h`.
inline std::uint32_t unfinalize_descriptor_hash(std::uint32_t h) {
    h ^= h >> 16;
    h *= odd_inverse(0xC2B2AE35u);
    h ^= (h >> 13) ^ (h >> 26);
    h *= odd_inverse(0x85EBCA6Bu);
    h ^= h >> 16;
    return h;
}

// A tombstone key (serial makes each one distinct) whose hash under `kind` is `slot`, so its home slot is `slot`.
inline DescriptorKey tombstone_key(std::uint32_t slot, std::uint64_t serial, DescriptorHashKind kind) {
    DescriptorKey k{};
    k[0] = kTombstoneMark[0];
    k[1] = kTombstoneMark[1];
    k[2] = kTombstoneMark[2];
    k[3] = std::uint32_t(serial);
    k[4] = std::uint32_t(serial >> 32);
    k[5] = 0x7051u;
    k[6] = slot;
    std::uint32_t h = kFnvOffsetBasis;
    for (int i = 0; i < 7; ++i) h = (h ^ k[i]) * kFnvPrime;
    const std::uint32_t want = kind == DescriptorHashKind::fnv1a_fmix32 ? unfinalize_descriptor_hash(slot) : slot;
    k[7] = h ^ (want * odd_inverse(kFnvPrime));
    return k;
}

struct InPlaceResult {
    bool written = false;
    bool emptied = false;  // some slot was emptied: the caller records `record`
    bool rekeyed = false;  // refused: a slot changes from one key to another
};

// `gpu` is the table buffer (word 0 the mask, then 10 words a slot) holding what `table` held before `slots` changed.
// Writes every changed slot when all are safe; writes nothing otherwise.
inline InPlaceResult write_in_place(std::uint32_t* gpu, const DescriptorTable& table,
                                    const std::vector<std::uint32_t>& slots, InPlaceRefills& refills,
                                    std::uint64_t record, std::uint64_t first_unreleased) {
    enum Kind : std::uint8_t { same, index, fill, empty };
    InPlaceResult out;
    std::vector<std::uint32_t> next(slots.size() * 10);
    std::vector<std::uint8_t> kinds(slots.size());
    const std::size_t capacity = table.capacity();
    const auto zero = [](const std::uint32_t* w) {
        for (int i = 0; i < 10; ++i)
            if (w[i]) return false;
        return true;
    };
    for (std::size_t i = 0; i < slots.size(); ++i) {
        if (slots[i] >= capacity || !table.read_slot(slots[i], &next[i * 10])) return out;
        if (is_tombstone(&next[i * 10])) std::memset(&next[i * 10], 0, 40);
        const std::uint32_t* now = gpu + 1 + std::size_t(slots[i]) * 10;
        const std::uint32_t* to = &next[i * 10];
        if (std::memcmp(now, to, 32) == 0) {
            kinds[i] = std::memcmp(now + 8, to + 8, 8) == 0 ? same : index;
        } else if (zero(to)) {
            kinds[i] = empty;
        } else if (zero(now)) {
            if (refills.blocked(slots[i], first_unreleased)) return out;
            kinds[i] = fill;
        } else {
            out.rekeyed = true;
            return out;
        }
    }
    for (std::size_t i = 0; i < slots.size(); ++i) {
        volatile std::uint32_t* dst = gpu + 1 + std::size_t(slots[i]) * 10;
        const std::uint32_t* to = &next[i * 10];
        switch (kinds[i]) {
        case same:
            break;
        case index:
            dst[8] = to[8];
            dst[9] = to[9];
            break;
        case fill:
            for (int w = 9; w >= 1; --w) dst[w] = to[w];
            dst[0] = to[0];
            break;
        case empty:
            dst[0] = 0;
            for (int w = 1; w < 10; ++w) dst[w] = 0;
            refills.emptied(slots[i], record);
            out.emptied = true;
            break;
        }
    }
    std::atomic_thread_fence(std::memory_order_release);
    out.written = true;
    return out;
}

// GTA6RT_METAL_TABLE_KIND=slots (off): the table binding 2 holds for libraries built with shaderc_msl's desc_slots pass.
// Words: a 16-word header (mask, shift = 32 - log2(slots), kSlotMagic, 0, ...), then one 12-word slot each, 16-byte
// aligned: key[8], index, home flags, 0, 0. A key's home is the top bits of a multilinear hash (slot_hash); it lies at
// home + d, d < kSlotProbes (linear probing, as DescriptorTable). The shaders read the home slot and the next one at
// once and probe further only when the home's flags say a key of that home lies past them (bit 0: at d >= 1, bit 1:
// at d >= 2). Flags are only ever set between full writes, so a reader never stops too early.
inline constexpr std::uint32_t kSlotMagic = 0x32544C53u;
inline constexpr std::uint32_t kSlotHeaderWords = 16;
inline constexpr std::uint32_t kSlotWords = 12;
inline constexpr std::uint32_t kSlotProbes = 8;
inline constexpr std::uint32_t kSlotHashMul[8] = {0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du, 0x27D4EB2Fu,
                                                  0x165667B1u, 0xD3A2646Du, 0xFD7046C5u, 0xB55A4F09u};

inline std::uint32_t slot_hash(const std::uint32_t* key) {
    std::uint32_t h = 0;
    for (int i = 0; i < 8; ++i) h += key[i] * kSlotHashMul[i];
    return h;
}

class SlotTable {
public:
    enum class Insert { added, unchanged, replaced, rebuilt };

    explicit SlotTable(std::uint32_t initial_capacity = 16) {
        std::uint32_t bits = 4;
        while (bits < 30 && (std::uint32_t(1) << bits) < initial_capacity) ++bits;
        reset(bits);
    }

    std::uint32_t capacity() const { return std::uint32_t(slots_.size()); }
    std::uint32_t mask() const { return capacity() - 1; }
    std::uint32_t shift() const { return 32 - bits_; }
    std::uint32_t home(const std::uint32_t* key) const { return slot_hash(key) >> shift(); }
    std::size_t size() const { return keys_; }
    std::size_t tombstones() const { return tombs_; }
    std::size_t size_words() const { return kSlotHeaderWords + std::size_t(capacity()) * kSlotWords; }
    std::size_t size_bytes() const { return size_words() * 4; }

    // What every shader read gives: the index of `key`, 0 when absent.
    std::uint32_t lookup(const std::uint32_t* key) const {
        const std::uint32_t h = home(key);
        for (std::uint32_t d = 0; d < kSlotProbes; ++d) {
            const Slot& s = slots_[(h + d) & mask()];
            if (s.state == kKey && std::memcmp(s.key, key, 32) == 0) return s.index;
        }
        return 0;
    }

    // As DescriptorTable: load stays at or under 1/2 (tombstones count), one bounded relocation before doubling.
    Insert insert(const std::uint32_t* key, std::uint32_t index) {
        bool rebuilt = false;
        for (;;) {
            const std::uint32_t h = home(key);
            int hole = -1;
            for (std::uint32_t d = 0; d < kSlotProbes; ++d) {
                const std::uint32_t at = (h + d) & mask();
                Slot& s = slots_[at];
                if (s.state == kKey && std::memcmp(s.key, key, 32) == 0) {
                    if (s.index == index) return rebuilt ? Insert::rebuilt : Insert::unchanged;
                    s.index = index;
                    changed_.push_back(at);
                    return rebuilt ? Insert::rebuilt : Insert::replaced;
                }
                if (s.state == kEmpty && hole < 0) hole = int(at);
            }
            if ((keys_ + tombs_ + 1) * 2 > capacity()) {
                regrow(bits_ + 1);
                rebuilt = true;
                continue;
            }
            if (hole < 0) {
                if (!relocate(h)) regrow(bits_ + 1);
                rebuilt = true;
                continue;
            }
            place(std::uint32_t(hole), h, key, index);
            ++keys_;
            return rebuilt ? Insert::rebuilt : Insert::added;
        }
    }

    // `tombstone`: the slot stays taken (a CPU-only state, all zeros on the GPU) until release_tombstones passes the
    // record date_tombstones gave it, so no other key is written into a slot that work in flight may have read.
    bool erase(const std::uint32_t* key, bool tombstone) {
        const std::uint32_t h = home(key);
        for (std::uint32_t d = 0; d < kSlotProbes; ++d) {
            const std::uint32_t at = (h + d) & mask();
            Slot& s = slots_[at];
            if (s.state != kKey || std::memcmp(s.key, key, 32) != 0) continue;
            std::memset(s.key, 0, sizeof s.key);
            s.index = 0;
            s.state = tombstone ? kTomb : kEmpty;
            s.record = 0;
            --keys_;
            tombs_ += tombstone;
            undated_ += tombstone;
            changed_.push_back(at);
            return true;
        }
        return false;
    }

    bool undated_tombstones() const { return undated_ != 0; }
    void date_tombstones(std::uint64_t record) {
        if (!undated_) return;
        for (Slot& s : slots_)
            if (s.state == kTomb && !s.record) s.record = record;
        undated_ = 0;
    }
    void release_tombstones(std::uint64_t first_unreleased, bool all) {
        if (!tombs_) return;
        for (Slot& s : slots_) {
            if (s.state != kTomb || (!all && (!s.record || s.record >= first_unreleased))) continue;
            s.state = kEmpty;
            s.record = 0;
            --tombs_;
        }
        if (all) undated_ = 0;
    }

    using Changes = DescriptorTable::Changes;
    Changes take_changes() {
        Changes c;
        c.all = all_changed_;
        c.slots = std::move(changed_);
        changed_.clear();
        all_changed_ = false;
        return c;
    }

    void write_header(std::uint32_t* w) const {
        std::memset(w, 0, kSlotHeaderWords * 4);
        w[0] = mask();
        w[1] = shift();
        w[2] = kSlotMagic;
    }
    // The slot's 12 GPU words: a tombstone or an empty slot reads all zeros but its home flags.
    void write_slot(std::uint32_t at, std::uint32_t* w) const {
        const Slot& s = slots_[at];
        const bool key = s.state == kKey;
        for (int i = 0; i < 8; ++i) w[i] = key ? s.key[i] : 0;
        w[8] = key ? s.index : 0;
        w[9] = s.flags;
        w[10] = w[11] = 0;
    }
    void write_to_buffer(std::uint32_t* w) const {
        write_header(w);
        for (std::uint32_t at = 0; at < capacity(); ++at) write_slot(at, w + kSlotHeaderWords + std::size_t(at) * kSlotWords);
    }

    // Occupied slots by displacement from home (index kSlotProbes: never), and homes with each flag set.
    struct Stats {
        std::array<std::size_t, kSlotProbes> by_displacement{};
        std::size_t flag1 = 0, flag2 = 0;
    };
    Stats stats() const {
        Stats st;
        for (std::uint32_t at = 0; at < capacity(); ++at) {
            const Slot& s = slots_[at];
            st.flag1 += (s.flags & 1) != 0;
            st.flag2 += (s.flags & 2) != 0;
            if (s.state == kKey) ++st.by_displacement[std::min<std::uint32_t>((at - home(s.key)) & mask(), kSlotProbes - 1)];
        }
        return st;
    }

private:
    enum : std::uint8_t { kEmpty = 0, kKey = 1, kTomb = 2 };
    struct Slot {
        std::uint32_t key[8] = {};
        std::uint32_t index = 0;
        std::uint8_t state = kEmpty, flags = 0;
        std::uint64_t record = 0;
    };

    void reset(std::uint32_t bits) {
        bits_ = bits;
        slots_.assign(std::size_t(1) << bits, Slot{});
        keys_ = tombs_ = 0;
        undated_ = 0;
        all_changed_ = true;
        changed_.clear();
    }

    void place(std::uint32_t at, std::uint32_t h, const std::uint32_t* key, std::uint32_t index) {
        Slot& s = slots_[at];
        std::memcpy(s.key, key, 32);
        s.index = index;
        s.state = kKey;
        s.record = 0;
        changed_.push_back(at);
        const std::uint32_t d = (at - h) & mask();
        const std::uint8_t f = std::uint8_t((d >= 1 ? 1 : 0) | (d >= 2 ? 2 : 0));
        if (f & ~slots_[h].flags) {
            slots_[h].flags |= f;
            changed_.push_back(h);
        }
    }

    // A key whose 8 slots are taken: one resident moves to the first hole past them that lies within its own 8 slots.
    // Slots change keys, which no in-place write may do, so the whole table goes to a new generation.
    bool relocate(std::uint32_t h) {
        for (std::uint32_t off = kSlotProbes; off < 2 * kSlotProbes - 1; ++off) {
            const std::uint32_t hole = (h + off) & mask();
            if (slots_[hole].state != kEmpty) continue;
            for (std::uint32_t k = kSlotProbes; k > 0; --k) {
                const std::uint32_t at = (h + k - 1) & mask();
                if (slots_[at].state != kKey) continue;
                const std::uint32_t rh = home(slots_[at].key);
                if (((hole - rh) & mask()) >= kSlotProbes) continue;
                const Slot moved = slots_[at];
                slots_[at] = Slot{};
                slots_[at].flags = moved.flags;
                place(hole, rh, moved.key, moved.index);
                all_changed_ = true;
                return true;
            }
            break;
        }
        return false;
    }

    // Keys only, into 2^bits slots (doubling again while a key finds no slot); tombstones are dropped: the result
    // goes to a new generation, which no work in flight reads. Flags are made exact again.
    void regrow(std::uint32_t bits) {
        std::vector<Slot> old;
        old.swap(slots_);
        for (;;) {
            reset(bits);
            bool ok = true;
            for (const Slot& s : old) {
                if (s.state != kKey) continue;
                const std::uint32_t h = home(s.key);
                int hole = -1;
                for (std::uint32_t d = 0; d < kSlotProbes && hole < 0; ++d)
                    if (slots_[(h + d) & mask()].state == kEmpty) hole = int((h + d) & mask());
                if (hole < 0 && relocate(h))
                    for (std::uint32_t d = 0; d < kSlotProbes && hole < 0; ++d)
                        if (slots_[(h + d) & mask()].state == kEmpty) hole = int((h + d) & mask());
                if (hole < 0) {
                    ok = false;
                    break;
                }
                place(std::uint32_t(hole), h, s.key, s.index);
                ++keys_;
            }
            if (ok || bits >= 30) break;
            ++bits;
        }
        all_changed_ = true;
        changed_.clear();
    }

    std::uint32_t bits_ = 4;
    std::vector<Slot> slots_;
    std::size_t keys_ = 0, tombs_ = 0, undated_ = 0;
    bool all_changed_ = true;
    std::vector<std::uint32_t> changed_;
};

// The slot kind's write_in_place: `gpu` is the generation buffer holding what `table` held before `slots` changed.
// A slot's key words change only from zero to a key (fill: key words, flags, then the index last) or from a key to
// zero (empty: the index first); a key to another key is refused, as is a fill of a slot emptied while work that may
// have read it is in flight. Index and flag changes of a kept key are written as they are.
inline InPlaceResult write_slots_in_place(std::uint32_t* gpu, const SlotTable& table,
                                          const std::vector<std::uint32_t>& slots, InPlaceRefills& refills,
                                          std::uint64_t record, std::uint64_t first_unreleased) {
    enum Kind : std::uint8_t { same, fill, empty };
    InPlaceResult out;
    std::vector<std::uint32_t> next(slots.size() * kSlotWords);
    std::vector<std::uint8_t> kinds(slots.size());
    const auto zero = [](const std::uint32_t* w, int n) {
        for (int i = 0; i < n; ++i)
            if (w[i]) return false;
        return true;
    };
    for (std::size_t i = 0; i < slots.size(); ++i) {
        if (slots[i] >= table.capacity()) return out;
        table.write_slot(slots[i], &next[i * kSlotWords]);
        const std::uint32_t* now = gpu + kSlotHeaderWords + std::size_t(slots[i]) * kSlotWords;
        const std::uint32_t* to = &next[i * kSlotWords];
        if (std::memcmp(now, to, 32) == 0) {
            kinds[i] = same;
        } else if (zero(to, 9)) {
            kinds[i] = empty;
        } else if (zero(now, 9)) {
            if (refills.blocked(slots[i], first_unreleased)) return out;
            kinds[i] = fill;
        } else {
            out.rekeyed = true;
            return out;
        }
    }
    for (std::size_t i = 0; i < slots.size(); ++i) {
        volatile std::uint32_t* dst = gpu + kSlotHeaderWords + std::size_t(slots[i]) * kSlotWords;
        const std::uint32_t* to = &next[i * kSlotWords];
        switch (kinds[i]) {
        case same:
            dst[9] = to[9];
            dst[8] = to[8];
            break;
        case fill:
            for (int w = 0; w < 8; ++w) dst[w] = to[w];
            dst[9] = to[9];
            dst[8] = to[8];
            break;
        case empty:
            dst[8] = 0;
            for (int w = 0; w < 8; ++w) dst[w] = 0;
            dst[9] = to[9];
            refills.emptied(slots[i], record);
            out.emptied = true;
            break;
        }
    }
    std::atomic_thread_fence(std::memory_order_release);
    out.written = true;
    return out;
}

// A slot generation's GPU use stamps (desc_slots stamp: word 10 of a slot set by a hit): the key of every stamped slot
// with an index goes to `out`, every stamp word is cleared. `bytes` bounds the read. Returns the keys added.
inline std::size_t harvest_slot_stamps(std::uint32_t* words, std::uint64_t bytes, std::vector<DescriptorKey>& out) {
    if (!words || bytes < kSlotHeaderWords * 4 || words[2] != kSlotMagic) return 0;
    const std::uint64_t slots = std::uint64_t(words[0]) + 1;
    if (bytes < (kSlotHeaderWords + slots * kSlotWords) * 4) return 0;
    std::size_t n = 0;
    std::uint32_t* w = words + kSlotHeaderWords;
    for (std::uint64_t s = 0; s < slots; ++s, w += kSlotWords) {
        if (!w[10]) continue;
        w[10] = 0;
        if (!w[8]) continue;
        DescriptorKey key{};
        std::memcpy(key.data(), w, sizeof(key));
        out.push_back(key);
        ++n;
    }
    return n;
}

// The title-copy eviction's decisions by image address (GTA6RT_METAL_TITLE_EVICT_FRAMES, the device shim keeps the
// textures): a copy is watched from the first frame it is offered, idle once nothing used it for `frames` presents
// (a GPU stamp, a console-heap T# naming it, a refused eviction or a restore count as uses), and an evicted copy is
// wanted back at its next use.
class TitleEvictState {
public:
    explicit TitleEvictState(std::uint64_t frames) : frames_(frames) {}
    void used(std::uint64_t address, std::uint64_t serial) {
        std::uint64_t& last = used_[address];
        last = std::max(last, serial);
        const auto e = evicted_.find(address);
        if (e != evicted_.end()) e->second = true;
    }
    bool idle(std::uint64_t address, std::uint64_t serial) {
        if (evicted_.count(address)) return false;
        const std::uint64_t last = used_.try_emplace(address, serial).first->second;
        return serial >= last && serial - last >= frames_;
    }
    void evicted(std::uint64_t address) { evicted_[address] = false; }
    bool is_evicted(std::uint64_t address) const { return evicted_.count(address) != 0; }
    bool wanted(std::uint64_t address) const {
        const auto e = evicted_.find(address);
        return e != evicted_.end() && e->second;
    }
    void restored(std::uint64_t address, std::uint64_t serial) {
        evicted_.erase(address);
        used(address, serial);
    }
    void gone(std::uint64_t address) { evicted_.erase(address); }
    std::size_t watched() const { return used_.size(); }
    std::size_t evicted_count() const { return evicted_.size(); }

private:
    std::uint64_t frames_;
    std::unordered_map<std::uint64_t, std::uint64_t> used_;
    std::unordered_map<std::uint64_t, bool> evicted_;
};

}  // namespace bindless

class MetalBindless {
public:
    MetalBindless(gpu::Device& device, MetalContext& context);
    bool ok() const { return ok_; }

    // 0 when the dimension's array (or the shorter storage arrays, for an image with storage views) is full.
    std::uint32_t add_image(ImageDimension dimension, gpu::Texture* sampled, const StorageViews& storage = {},
                            std::uint32_t sampled_class = 0);
    void remove_image(ImageDimension dimension, std::uint32_t index);
    // Writes over an index that is already used, without touching the hash table's keys (the title-copy eviction:
    // a T#'s key and index stay, the heap entry names another texture, a later swap back names the real one again).
    void replace_image(ImageDimension dimension, std::uint32_t index, gpu::Texture* sampled,
                       const StorageViews& storage = {}, std::uint32_t sampled_class = 0);
    std::uint32_t add_sampler(gpu::Sampler* sampler);
    void remove_sampler(std::uint32_t index);
    bool insert_key(const DescriptorKey& key, std::uint32_t index);
    bool erase_key(const DescriptorKey& key);
    // GTA6RT_METAL_DRAW_INDEX: the index each key has in the table now (0: not there), one lock for all; the static
    // form asks the device's table (none yet: all 0).
    void lookup_keys(const DescriptorKey* keys, std::size_t n, std::uint32_t* out) const;
    static void lookup_current(const DescriptorKey* keys, std::size_t n, std::uint32_t* out);
    const DescriptorTable& table() const { return table_; }
    // GTA6RT_METAL_TABLE_KIND=slots: the table binding 2 holds is a bindless::SlotTable (table() then stays empty).
    bool slot_kind() const { return slots_ != nullptr; }

    // GTA6RT_METAL_DESC_STAMP=1 (off; fnv1a_fmix32 or the slots kind): the libraries in use mark the slot of every hit
    // (shaderc_msl desc_stamp: one byte a slot after the slots in the generation buffer itself; desc_slots stamp:
    // word 10 of the slot, set when it reads 0). The fmix32 bytes exist in every fnv1a_fmix32 generation, stamping or
    // not, so a stamped library never writes past a buffer. take_stamp_uses returns the keys stamped since its last
    // call and clears them; nothing without GTA6RT_METAL_DESC_STAMP.
    bool stamps() const { return stamps_; }
    std::uint64_t stamp_bytes() const {
        return table_.hash_kind() == DescriptorHashKind::fnv1a_fmix32 ? table_.capacity() : 0;
    }
    std::uint64_t buffer_bytes() const { return slots_ ? slots_->size_bytes() : table_.size_bytes() + stamp_bytes(); }
    void take_stamp_uses(std::vector<DescriptorKey>& out);

    std::uint32_t image_capacity(ImageDimension dimension) const;
    std::uint32_t storage_capacity(ImageDimension dimension) const;
    std::uint32_t sampler_capacity() const { return counts_[bindless::sampler_binding]; }
    bool supports_ms_class(std::uint32_t component_class) const { return component_class < 3; }

    // Before a submission: a changed hash table goes to a new buffer (the GPU may still read the one before) and
    // binding 2 names it; every binding's heap is published to the context.
    bool flush();
    struct Stats {
        std::uint64_t generations = 0, table_bytes = 0, images = 0, samplers = 0, full = 0;
        std::uint64_t live_generations = 0, generation_bytes = 0, generations_made = 0, generations_freed = 0;
        std::uint64_t full_writes = 0, slot_writes = 0, in_place_flushes = 0, in_place_refused_rekey = 0;
        std::uint64_t in_place_refused_refill = 0;
        std::uint64_t tombstones_live = 0, tombstones_made = 0;
    };
    Stats stats() const;

private:
    void write_image(ImageDimension dimension, std::uint32_t index, gpu::Texture* sampled, const StorageViews& storage,
                     std::uint32_t sampled_class);
    static std::uint32_t allocate(std::vector<std::uint8_t>& used, std::uint32_t from, std::uint32_t to);
    gpu::Texture* make_fallback(gpu::TextureDimension dimension, std::uint32_t format, std::uint32_t samples,
                                bool storage);

    gpu::Device& device_;
    MetalContext& context_;
    bool ok_ = false;
    std::array<std::uint32_t, bindless::binding_count> counts_{};
    std::array<std::unique_ptr<gpu::DescriptorHeap>, bindless::binding_count> heaps_{};
    std::array<gpu::Texture*, bindless::binding_count> fallback_{};
    std::vector<std::unique_ptr<gpu::Texture>> fallback_textures_;
    std::unique_ptr<gpu::Sampler> fallback_sampler_;
    std::array<std::vector<std::uint8_t>, 7> image_used_;
    std::vector<std::uint8_t> sampler_used_;
    DescriptorTable table_;
    bool table_dirty_ = true;
    // A generation the table left may still be read by submissions in flight: it is reused, or freed when it is too
    // small, once the queues' progress passed what they had submitted when it was left and again what they had
    // submitted 100 ms later (a queue that was replaying with it then has submitted by that time).
    struct Generation {
        std::unique_ptr<gpu::Buffer> buffer;
        std::unique_ptr<gpu::DescriptorHeap> binding;
        std::uint64_t serial = 0;
        bool retired = false, settled = false;
        std::chrono::steady_clock::time_point retired_time{};
        std::vector<std::pair<gpu::Fence*, std::uint64_t>> retired_marks, settle_marks;
        bool written = false;
        std::uint64_t epoch = 0, synced = 0;  // the table epoch and journal position its contents match
    };
    std::vector<std::uint32_t> journal_;  // changed slots, journal_base_ .. journal_seq_
    std::uint64_t journal_base_ = 0, journal_seq_ = 0, table_epoch_ = 0, full_writes_ = 0, slot_writes_ = 0;
    std::uint64_t throttled_flushes_ = 0, throttled_us_ = 0, in_place_flushes_ = 0;
    std::uint64_t in_place_refused_rekey_ = 0, in_place_refused_refill_ = 0;
    // Tombstones by serial (bindless::tombstone_key): `record` is the empty record of the flush that zeroed the slot on
    // the GPU (0: not flushed yet); the tombstone leaves the table once that record is released.
    struct Tombstone {
        DescriptorKey key;
        std::uint64_t record = 0;
    };
    std::unordered_map<std::uint64_t, Tombstone> tombstones_;
    std::uint64_t tombstone_serial_ = 0, tombstones_made_ = 0, tombstones_released_ = 0, tombstones_refused_ = 0;
    void release_tombstones(std::uint64_t first_unreleased, bool all);
    void date_tombstones(std::uint64_t record);
    void free_settled_generations(std::chrono::steady_clock::time_point now);
    bool cluster_refused(const DescriptorKey& key);
    std::uint64_t cluster_refused_ = 0;
    std::chrono::steady_clock::time_point last_free_scan_{};
    bool generation_free(Generation& g, std::chrono::steady_clock::time_point now);
    DescriptorTable::Changes take_all_changes();
    std::uint64_t release_empty_records(std::chrono::steady_clock::time_point now);
    DescriptorTable::Changes carried_;
    struct EmptyRecord {
        std::uint64_t id = 0;
        std::chrono::steady_clock::time_point time{};
        std::vector<std::pair<gpu::Fence*, std::uint64_t>> marks, settle_marks;
        bool settled = false;
    };
    std::deque<EmptyRecord> empty_records_;
    std::uint64_t next_record_ = 1;
    bindless::InPlaceRefills refills_;
    // Slots kind with stamps: the untracked placement heap of each generation buffer (a GPU store into a tracked buffer
    // orders every later encoder that binds it); declared before generations_ so it outlives their buffers.
    std::unordered_map<const gpu::Buffer*, std::unique_ptr<gpu::Heap>> stamp_heaps_;
    std::chrono::steady_clock::time_point last_report_{};
    void report_in_place(std::chrono::steady_clock::time_point now);
    std::vector<Generation> generations_;
    std::uint64_t generations_freed_ = 0, generations_made_ = 0, generation_bytes_ = 0;
    std::size_t current_ = SIZE_MAX;
    std::uint64_t serial_ = 0;
    std::uint64_t full_ = 0;
    bool stamps_ = false;
    std::unique_ptr<bindless::SlotTable> slots_;
    std::uint64_t slot_rebuilds_ = 0;
    bool flush_slots(std::unique_lock<std::mutex>& lock);
    void report_slots(std::chrono::steady_clock::time_point now);
    // Slots kind with stamps: the keys stamped in `g` go to stamp_pending_ and its stamp words are cleared, before
    // the generation is written over or freed and at every take_stamp_uses.
    void harvest_slot_stamps(Generation& g);
    std::vector<DescriptorKey> stamp_pending_;
    std::uint64_t stamp_harvests_ = 0, stamp_keys_ = 0, stamp_harvest_us_ = 0;
    mutable std::mutex mutex_;
};

}  // namespace leonida
