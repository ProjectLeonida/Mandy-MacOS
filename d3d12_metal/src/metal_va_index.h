#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <map>
#include <vector>

namespace leonida {

template <class T>
class VaIndex {
public:
    struct Range {
        std::uint64_t start, end;
        T value;
        std::uint64_t seq;
    };

    void add(std::uint64_t start, std::uint64_t bytes, const T& value) {
        const auto it = all_.emplace(start, Range{start, start + bytes, value, ++seq_});
        const unsigned c = size_class(bytes);
        Class& k = classes_[c];
        k.ranges.emplace(start, &it->second);
        k.reach = std::max(k.reach, bytes);
        reach_ = std::max(reach_, bytes);
        used_ |= 1u << c;
    }

    template <class Match>
    bool erase_first(std::uint64_t start, Match&& match) {
        auto [lo, hi] = all_.equal_range(start);
        for (auto it = lo; it != hi; ++it) {
            if (!match(static_cast<const T&>(it->second.value))) continue;
            Class& k = classes_[size_class(it->second.end - it->second.start)];
            auto [clo, chi] = k.ranges.equal_range(start);
            for (auto c = clo; c != chi; ++c)
                if (c->second == &it->second) {
                    k.ranges.erase(c);
                    break;
                }
            all_.erase(it);
            return true;
        }
        return false;
    }

    template <class Visit>
    void holding(std::uint64_t va, Visit&& visit) const {
        auto it = all_.upper_bound(va);
        for (unsigned steps = 0; it != all_.begin();) {
            --it;
            if (va - it->first > reach_) return;
            if (va < it->second.end && visit(static_cast<const Range&>(it->second))) return;
            if (++steps == kWalk && it != all_.begin()) return holding_rest(va, it->second, visit);
        }
    }

    const Range* best(std::uint64_t va, std::uint64_t bytes) const {
        const Range* found = nullptr;
        holding(va, [&](const Range& r) {
            if (found && bytes > r.end - va) return false;
            found = &r;
            return bytes <= r.end - va;
        });
        return found;
    }

    template <class Accept>
    const Range* first_holding(std::uint64_t va, std::uint64_t bytes, Accept&& accept) const {
        const Range* found = nullptr;
        holding(va, [&](const Range& r) {
            if (bytes > r.end - va || !accept(static_cast<const T&>(r.value))) return false;
            found = &r;
            return true;
        });
        return found;
    }

private:
    static constexpr unsigned kWalk = 16;
    struct Class {
        std::multimap<std::uint64_t, const Range*> ranges;
        std::uint64_t reach = 0;
    };
    static unsigned size_class(std::uint64_t bytes) { return unsigned(std::bit_width(bytes)) / 8; }
    static bool before(const Range* a, const Range* b) {
        return a->start != b->start ? a->start > b->start : a->seq > b->seq;
    }

    template <class Visit>
    void holding_rest(std::uint64_t va, const Range& last, Visit& visit) const {
        constexpr std::size_t kSmall = 32;
        const Range* small[kSmall];
        std::vector<const Range*> more;
        std::size_t n = 0;
        for (std::uint32_t u = used_; u; u &= u - 1) {
            const Class& k = classes_[std::countr_zero(u)];
            auto it = k.ranges.upper_bound(va);
            while (it != k.ranges.begin()) {
                --it;
                if (va - it->first > k.reach) break;
                const Range* r = it->second;
                if (va >= r->end || !before(&last, r)) continue;
                if (n == kSmall) more.assign(small, small + kSmall);
                if (n < kSmall) small[n] = r;
                else more.push_back(r);
                ++n;
            }
        }
        const Range** hits = n > kSmall ? more.data() : small;
        std::sort(hits, hits + n, before);
        for (std::size_t i = 0; i < n; ++i)
            if (visit(*hits[i])) return;
    }

    std::multimap<std::uint64_t, Range> all_;
    std::uint64_t reach_ = 0;
    Class classes_[9];
    std::uint32_t used_ = 0;
    std::uint64_t seq_ = 0;
};

}
