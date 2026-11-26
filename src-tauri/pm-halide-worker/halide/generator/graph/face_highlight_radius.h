#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace pixelmaster::graph::face_highlight_radius {

// 0x14232e2cc..e2e2, entered only after the caller's positive-I32 checks.
inline int32_t effective_radius(int32_t width, int32_t height, int32_t requested) {
  if (width <= 0 || height <= 0 || requested <= 0)
    throw std::invalid_argument("FaceHighlight radius requires positive I32 dimensions and request");
  const uint32_t half = std::min(static_cast<uint32_t>(width),
                                 static_cast<uint32_t>(height)) >> 1;
  // In this domain half-1 fits I32; unsigned I64 shift preserves dimension-one underflow.
  const int64_t decremented = static_cast<int64_t>(half) - 1;
  const uint64_t cap = static_cast<uint64_t>(decremented) >> 1;
  return static_cast<int32_t>(std::min(cap, static_cast<uint64_t>(requested)));
}

} // namespace pixelmaster::graph::face_highlight_radius
