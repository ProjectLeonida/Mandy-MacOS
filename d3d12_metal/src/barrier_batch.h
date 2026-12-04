#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <vector>

namespace leonida {

inline bool barrier_batch_on() {
    static const bool on = [] {
        const char* v = std::getenv("GTA6RT_METAL_BARRIER_BATCH");
        return v && *v == '1';
    }();
    return on;
}

template <class List, class Barrier>
class BarrierBatch {
public:
    BarrierBatch(List& out, bool on) : out_(out), on_(on) {
        if (on_) pending_.reserve(64);
    }
    void add(const Barrier& b) {
        if (!on_) {
            out_.barrier(std::span<const Barrier>(&b, 1));
            ++calls_;
            return;
        }
        pending_.push_back(b);
    }
    void flush() {
        if (pending_.empty()) return;
        out_.barrier(std::span<const Barrier>(pending_.data(), pending_.size()));
        ++calls_;
        merged_ += pending_.size() - 1;
        pending_.clear();
    }
    bool pending() const { return !pending_.empty(); }
    std::uint64_t calls() const { return calls_; }
    std::uint64_t merged() const { return merged_; }

private:
    List& out_;
    const bool on_;
    std::vector<Barrier> pending_;
    std::uint64_t calls_ = 0, merged_ = 0;
};

}  // namespace leonida
