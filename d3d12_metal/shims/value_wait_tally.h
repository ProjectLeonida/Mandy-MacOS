#pragma once
// List-memory gate outcomes since the last world present, written by the Metal copy of d3d12_xs_list_values.h and
// taken by the present check (src/metal_present.cpp). `active` stays false where that copy is not compiled in.

#include <atomic>
#include <cstdint>

namespace leonida::value_wait_tally {

struct Tally {
    std::atomic<bool> active{false};
    std::atomic<std::uint64_t> met{0}, relayed{0}, held{0}, held_ms_max{0}, capped{0};
    std::atomic<std::uint64_t> open[3]{};       // opened unmet: no writer, writer known but not submitted, in flight
    std::atomic<std::uint64_t> open_kind[3]{};  // opened unmet on a direct, compute, copy queue
    std::atomic<std::uint64_t> late{0}, late_ms_max{0};  // a released wait's value landed afterwards
};

inline Tally& tally() {
    static Tally* t = new Tally;  // immortal: the pump may count during teardown
    return *t;
}

}  // namespace leonida::value_wait_tally
