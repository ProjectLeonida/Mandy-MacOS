#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <vector>

namespace rt::xa2 {

class FrameRing {
public:
    void reset(uint32_t frames, uint32_t channels) {
        data_.assign(static_cast<size_t>(frames) * channels, 0.0f);
        frames_ = frames;
        channels_ = channels;
        read_.store(0);
        write_.store(0);
        waiting_.store(false);
    }
    uint32_t frames() const { return frames_; }
    uint64_t fill(bool block = false) const {
        const std::memory_order order = block ? std::memory_order_seq_cst : std::memory_order_acquire;
        return write_.load(order) - read_.load(order);
    }

    void push(const float* src, uint32_t frames, bool block) {
        uint64_t w = write_.load(std::memory_order_relaxed);
        if (block) {
            const uint32_t at = static_cast<uint32_t>(w % frames_);
            const uint32_t first = std::min(frames, frames_ - at);
            std::memcpy(&data_[static_cast<size_t>(at) * channels_], src,
                        static_cast<size_t>(first) * channels_ * sizeof(float));
            if (first < frames)
                std::memcpy(data_.data(), src + static_cast<size_t>(first) * channels_,
                            static_cast<size_t>(frames - first) * channels_ * sizeof(float));
            w += frames;
        } else {
            for (uint32_t f = 0; f < frames; ++f, ++w) {
                float* d = &data_[static_cast<size_t>(w % frames_) * channels_];
                std::memcpy(d, src + static_cast<size_t>(f) * channels_, channels_ * sizeof(float));
            }
        }
        write_.store(w, std::memory_order_release);
    }

    uint32_t pop(float* out, uint32_t frames, bool block) {
        const uint32_t ch = channels_;
        uint64_t r = read_.load(std::memory_order_relaxed);
        const uint64_t avail = write_.load(std::memory_order_acquire) - r;
        const uint32_t take = static_cast<uint32_t>(std::min<uint64_t>(avail, frames));
        if (block) {
            const uint32_t at = static_cast<uint32_t>(r % frames_);
            const uint32_t first = std::min(take, frames_ - at);
            std::memcpy(out, &data_[static_cast<size_t>(at) * ch], static_cast<size_t>(first) * ch * sizeof(float));
            if (first < take)
                std::memcpy(out + static_cast<size_t>(first) * ch, data_.data(),
                            static_cast<size_t>(take - first) * ch * sizeof(float));
            r += take;
            read_.store(r, std::memory_order_seq_cst);
        } else {
            for (uint32_t f = 0; f < take; ++f, ++r)
                std::memcpy(out + static_cast<size_t>(f) * ch, &data_[static_cast<size_t>(r % frames_) * ch],
                            ch * sizeof(float));
            read_.store(r, std::memory_order_release);
        }
        if (take < frames)
            std::memset(out + static_cast<size_t>(take) * ch, 0, static_cast<size_t>(frames - take) * ch * sizeof(float));
        return take;
    }

    void arm() { waiting_.store(true, std::memory_order_seq_cst); }
    void disarm() { waiting_.store(false, std::memory_order_seq_cst); }
    bool take_waiter() {
        return waiting_.load(std::memory_order_seq_cst) && waiting_.exchange(false, std::memory_order_seq_cst);
    }

private:
    std::vector<float> data_;
    uint32_t frames_ = 0, channels_ = 0;
    alignas(64) std::atomic<uint64_t> read_{0};
    alignas(64) std::atomic<uint64_t> write_{0};
    alignas(64) std::atomic<bool> waiting_{false};
};

}  // namespace rt::xa2
