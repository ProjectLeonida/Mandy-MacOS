// C++ BCPack decoder. Publish the caller's staged output only on success.
#pragma once
#include <array>
#include <cstdint>
#include <span>

namespace leonida::bcpack {
enum class Quality { failed, confirmed, fitted };

// Fixed-size little-endian sidecar produced by
// tools/gen_bcpack_runtime_tables.py --profile. All fields are bytes: BC6H's 12
// endpoint quantities are stored as little-endian uint16 pairs.
struct Calibration {
  struct BC6 {
    std::array<std::uint8_t, 24> ep;
    std::array<std::uint8_t, 16> ix;
    std::array<std::uint8_t, 12> ep_confirmed;
    std::array<std::uint8_t, 16> ix_confirmed;
    std::uint8_t ep_class, ix_class;
  };
  struct BC7 {
    std::array<std::uint8_t, 24> ep, ep_bits, ep_confirmed;
    std::array<std::uint8_t, 32> ix, ix_bits, ix_confirmed;
  };
  std::array<BC6, 256> bc6;
  std::array<BC7, 256> bc7;
};
static_assert(sizeof(Calibration) == 256 * (70 + 168));
Quality decode(unsigned codec, std::span<const std::uint8_t> source,
               std::span<std::uint8_t> output, bool allow_fitted = false,
               const Calibration *history = nullptr, const char** failure = nullptr,
               bool fast_entropy = true);

// Gives every history field the profile does not know (BC7 endpoint/index fields
// with fewer than 4 known bits, BC6H rows of class 0) an estimate from the
// profile's own known entries, keeping known leading bits. Estimates stay
// unconfirmed, so blocks using them decode as fitted. Returns the fields changed.
unsigned estimate_unknown(Calibration &profile);

// A valid block of the codec's BC format (1..7): mid grey, opaque; BC6H black.
// Writes 8 bytes for BC1/BC4 and 16 otherwise; returns the size, 0 for codec 0 or >7.
unsigned neutral_block(unsigned codec, std::uint8_t *dst);
} // namespace leonida::bcpack
