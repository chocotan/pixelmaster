#pragma once

#include "face_highlight_controls.h"
#include <cstdint>

namespace pixelmaster::graph::face_highlight_cutoff {
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559 &&
              std::numeric_limits<double>::digits == 53, "FaceHighlight cutoff requires IEEE binary64");
namespace detail {
inline int32_t signed_low32(uint32_t value) {
  return value <= 0x7fffffffu ? static_cast<int32_t>(value)
      : static_cast<int32_t>(static_cast<int64_t>(value) - 0x100000000ll);
}
inline int32_t truncate(float value) {
  if (!std::isfinite(value) || value < -2147483648.0f || value >= 2147483648.0f)
    throw std::invalid_argument("FaceHighlight cutoff requires I32-representable finite conversion");
  return static_cast<int32_t>(value);
}
inline int32_t target(int32_t roi_size, float detect_weight) {
  const uint32_t n = static_cast<uint32_t>(roi_size);
  const float area = face_highlight_controls::detail::f32(static_cast<float>(signed_low32(n * n)));
  return truncate(face_highlight_controls::detail::f32(area * detect_weight));
}
} // namespace detail

// Supplied logical bins only: original image/mask producer and Windows FP state are unobserved.
// Returns an exact integral F64 in [0,255], including fallback255; lossless U8 handoff is possible.
// Reject native indefinite-I32 conversions; low32 multiplication/addition still wrap exactly.
inline double cutoff_supplied_nearest_even(const std::array<float, 256> &bins,
                                           int32_t roi_size, float detect_weight) {
  face_highlight_controls::detail::profile();
  if (roi_size <= 0 || !std::isfinite(detect_weight))
    throw std::invalid_argument("FaceHighlight cutoff requires positive supplied size and finite F32 weight");
  for (float bin : bins) (void)detail::truncate(bin);
  const int32_t target = detail::target(roi_size, detect_weight);
  uint32_t cumulative = 0;
  for (int bin = 255; bin >= 0; --bin) {
    cumulative += static_cast<uint32_t>(detail::truncate(bins[bin]));
    if (detail::signed_low32(cumulative) >= target) return static_cast<double>(bin);
  }
  return 255.0;
}
} // namespace pixelmaster::graph::face_highlight_cutoff
