#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace leonida {

inline bool replay_lookup_cache_on() {
    static const bool on = [] {
        const char* v = std::getenv("GTA6RT_METAL_REPLAY_LOOKUP_CACHE");
        return v && *v == '1';
    }();
    return on;
}

template <class Value, std::size_t N>
class GenCache {
    static_assert((N & (N - 1)) == 0, "N is a power of two");

public:
    template <class Generation, class Lookup>
    bool get(std::uint64_t key, Value& out, Generation&& generation, Lookup&& lookup) {
        Entry& e = entries_[slot(key)];
        const std::uint64_t g = generation();
        if (e.tag == g + 1 && e.key == key) {
            ++hits_;
            if (e.ok) out = e.value;
            return e.ok;
        }
        ++misses_;
        Value v{};
        const bool ok = lookup(key, v);
        e.key = key;
        e.tag = g + 1;
        e.ok = ok;
        e.value = v;
        if (ok) out = v;
        return ok;
    }
    void clear() {
        for (Entry& e : entries_) e.tag = 0;
    }
    std::uint64_t hits() const { return hits_; }
    std::uint64_t misses() const { return misses_; }

private:
    struct Entry {
        std::uint64_t key = 0;
        std::uint64_t tag = 0;
        bool ok = false;
        Value value{};
    };
    static std::size_t slot(std::uint64_t key) {
        key ^= key >> 31;
        key *= 0x9E3779B97F4A7C15ull;
        return std::size_t(key >> 40) & (N - 1);
    }
    std::array<Entry, N> entries_{};
    std::uint64_t hits_ = 0, misses_ = 0;
};

template <class Buffer>
struct BufferAt {
    Buffer* buffer = nullptr;
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
};

template <class Buffer, std::size_t N>
class BufferAtCache {
public:
    template <class Generation, class Lookup>
    bool get(std::uint64_t va, std::uint64_t& bytes, Buffer*& buffer, std::uint64_t& offset, Generation&& generation,
             Lookup&& lookup) {
        Entry& e = entries_[slot(va, bytes)];
        const std::uint64_t g = generation();
        if (e.tag == g + 1 && e.va == va && e.asked == bytes) {
            ++hits_;
            if (!e.ok) return false;
            buffer = e.buffer;
            offset = e.offset;
            bytes = e.bytes;
            return true;
        }
        ++misses_;
        std::uint64_t n = bytes;
        Buffer* b = nullptr;
        std::uint64_t o = 0;
        const bool ok = lookup(va, n, b, o);
        e.va = va;
        e.asked = bytes;
        e.tag = g + 1;
        e.ok = ok;
        e.buffer = b;
        e.offset = o;
        e.bytes = n;
        if (!ok) return false;
        buffer = b;
        offset = o;
        bytes = n;
        return true;
    }
    std::uint64_t hits() const { return hits_; }
    std::uint64_t misses() const { return misses_; }

private:
    struct Entry {
        std::uint64_t va = 0, asked = 0, tag = 0;
        bool ok = false;
        Buffer* buffer = nullptr;
        std::uint64_t offset = 0, bytes = 0;
    };
    static std::size_t slot(std::uint64_t va, std::uint64_t bytes) {
        std::uint64_t k = va ^ (bytes * 0xff51afd7ed558ccdull);
        k ^= k >> 29;
        k *= 0x9E3779B97F4A7C15ull;
        return std::size_t(k >> 40) & (N - 1);
    }
    std::array<Entry, N> entries_{};
    std::uint64_t hits_ = 0, misses_ = 0;
};

}  // namespace leonida
