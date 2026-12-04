#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unordered_map>

namespace leonida {

class TsharpGens {
public:
    static constexpr std::size_t kBuckets = 4096;
    void bump(std::uint64_t key) { at(key).fetch_add(1, std::memory_order_acq_rel); }
    void bump_words(const std::uint32_t* w) { bump(words_key(w)); }
    void bump_all() { all_.fetch_add(1, std::memory_order_acq_rel); }
    std::uint64_t get(std::uint64_t key) const { return at(key).load(std::memory_order_acquire); }
    std::uint64_t all() const { return all_.load(std::memory_order_acquire); }
    static std::uint64_t words_key(const std::uint32_t* w) {
        std::uint64_t h = 0x9E3779B97F4A7C15ull;
        for (int i = 0; i < 8; ++i) h = (h ^ w[i]) * 0xff51afd7ed558ccdull;
        return h ^ (h >> 29) ^ 1;
    }

private:
    static std::size_t index(std::uint64_t key) {
        key ^= key >> 33;
        key *= 0xc4ceb9fe1a85ec53ull;
        key ^= key >> 29;
        return std::size_t(key & (kBuckets - 1));
    }
    std::atomic<std::uint64_t>& at(std::uint64_t key) { return gens_[index(key)]; }
    const std::atomic<std::uint64_t>& at(std::uint64_t key) const { return gens_[index(key)]; }
    std::array<std::atomic<std::uint64_t>, kBuckets> gens_{};
    std::atomic<std::uint64_t> all_{0};
};

struct TsharpWait {
    struct Entry {
        std::uint32_t words[8];
        std::uint64_t address, alias, g_address, g_alias, g_words, g_all;
    };
    std::unordered_map<std::uint32_t, Entry> slots;

    static Entry before(const TsharpGens& gens, const std::uint32_t* words, std::uint64_t address,
                        std::uint64_t alias) {
        Entry e;
        std::memcpy(e.words, words, sizeof e.words);
        e.address = address;
        e.alias = alias;
        e.g_all = gens.all();
        e.g_address = gens.get(address);
        e.g_alias = gens.get(alias);
        e.g_words = gens.get(TsharpGens::words_key(words));
        return e;
    }
    template <class OtherView>
    bool same(std::uint32_t slot, const TsharpGens& gens, const std::uint32_t* words, OtherView&& other_view) {
        const auto it = slots.find(slot);
        if (it == slots.end()) return false;
        const Entry& e = it->second;
        if (!std::memcmp(e.words, words, sizeof e.words) && e.g_all == gens.all() &&
            e.g_address == gens.get(e.address) && e.g_alias == gens.get(e.alias) &&
            e.g_words == gens.get(TsharpGens::words_key(words)) && other_view(e.address) == e.alias)
            return true;
        slots.erase(it);
        return false;
    }
    static constexpr std::size_t kMax = 131072;
    void keep(std::uint32_t slot, const Entry& e) {
        if (slots.size() >= kMax && !slots.count(slot)) slots.clear();
        slots[slot] = e;
    }
    void drop(std::uint32_t slot) {
        if (!slots.empty()) slots.erase(slot);
    }
};

}  // namespace leonida
