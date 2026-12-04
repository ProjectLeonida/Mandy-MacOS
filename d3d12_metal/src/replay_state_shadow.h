#pragma once

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>

namespace leonida {

inline bool state_dedup_on() {
    static const bool on = [] {
        const char* v = std::getenv("GTA6RT_METAL_STATE_DEDUP");
        return v && *v == '1';
    }();
    return on;
}

template <class List, class Vb, class Ib, class Viewport, class Rect>
class StateShadow {
public:
    StateShadow(List& out, bool on) : out_(out), on_(on) {}

    template <class P>
    void pipeline(P* p) {
        if (on_ && (known_ & k_pipeline) && pipeline_ == p) return skip();
        out_.set_pipeline(p);
        pipeline_ = p;
        known_ |= k_pipeline;
    }
    template <class P>
    void mesh_pipeline(P* p) {
        if (on_ && (known_ & k_mesh) && mesh_ == p) return skip();
        out_.set_mesh_pipeline(p);
        mesh_ = p;
        known_ |= k_mesh;
    }
    void user_data(const std::array<std::uint32_t, 32>& data) {
        if (on_ && (known_ & k_user) && !std::memcmp(user_.data(), data.data(), sizeof user_)) return skip();
        out_.set_user_data(0, data);
        user_ = data;
        known_ |= k_user;
    }
    void code_base(std::uint64_t v) {
        if (on_ && (known_ & k_code) && code_ == v) return skip();
        out_.set_code_base(v);
        code_ = v;
        known_ |= k_code;
    }
    void vertex_buffers(std::span<const Vb> views) {
        const std::size_t n = views.size() < vbs_.size() ? views.size() : vbs_.size();
        if (on_ && n) {
            bool same = true;
            for (std::size_t i = 0; i < n && same; ++i)
                same = (vb_known_ >> i & 1u) && !std::memcmp(&vbs_[i], &views[i], sizeof(Vb));
            if (same) return skip();
        }
        out_.set_vertex_buffers(0, views);
        for (std::size_t i = 0; i < n; ++i) {
            std::memcpy(&vbs_[i], &views[i], sizeof(Vb));
            vb_known_ |= 1u << i;
        }
    }
    void index_buffer(const Ib& v) {
        if (on_ && (known_ & k_index) && !std::memcmp(&ib_, &v, sizeof(Ib))) return skip();
        out_.set_index_buffer(v);
        std::memcpy(&ib_, &v, sizeof(Ib));
        known_ |= k_index;
    }
    void topology(std::uint32_t t) {
        if (on_ && (known_ & k_topology) && topology_ == t) return skip();
        out_.set_topology(t);
        topology_ = t;
        known_ |= k_topology;
    }
    void viewport(const Viewport& v) {
        if (on_ && (known_ & k_viewport) && !std::memcmp(&viewport_, &v, sizeof(Viewport))) return skip();
        out_.set_viewport(v);
        std::memcpy(&viewport_, &v, sizeof(Viewport));
        known_ |= k_viewport;
    }
    void scissor(const Rect& r) {
        if (on_ && (known_ & k_scissor) && !std::memcmp(&scissor_, &r, sizeof(Rect))) return skip();
        out_.set_scissor(r);
        std::memcpy(&scissor_, &r, sizeof(Rect));
        known_ |= k_scissor;
    }
    void blend_factor(const std::array<float, 4>& f) {
        if (on_ && (known_ & k_blend) && !std::memcmp(blend_.data(), f.data(), sizeof blend_)) return skip();
        out_.set_blend_factor(f);
        blend_ = f;
        known_ |= k_blend;
    }
    void stencil_refs(std::uint32_t front, std::uint32_t back) {
        if (on_ && (known_ & k_stencil) && front_ == front && back_ == back) return skip();
        out_.set_stencil_refs(front, back);
        front_ = front;
        back_ = back;
        known_ |= k_stencil;
    }
    void forget() {
        known_ = 0;
        vb_known_ = 0;
    }
    std::uint64_t skipped() const { return skipped_; }

private:
    enum : std::uint32_t {
        k_pipeline = 1u << 0, k_mesh = 1u << 1, k_user = 1u << 2, k_code = 1u << 3, k_index = 1u << 4,
        k_topology = 1u << 5, k_viewport = 1u << 6, k_scissor = 1u << 7, k_blend = 1u << 8, k_stencil = 1u << 9
    };
    void skip() { ++skipped_; }

    List& out_;
    const bool on_;
    std::uint32_t known_ = 0;
    std::uint32_t vb_known_ = 0;
    const void* pipeline_ = nullptr;
    const void* mesh_ = nullptr;
    std::array<std::uint32_t, 32> user_{};
    std::uint64_t code_ = 0;
    std::array<Vb, 8> vbs_{};
    Ib ib_{};
    std::uint32_t topology_ = 0;
    Viewport viewport_{};
    Rect scissor_{};
    std::array<float, 4> blend_{};
    std::uint32_t front_ = 0, back_ = 0;
    std::uint64_t skipped_ = 0;
};

}  // namespace leonida
