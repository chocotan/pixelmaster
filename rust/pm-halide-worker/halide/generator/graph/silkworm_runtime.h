#pragma once

#include "silkworm_mesh.h"
#include <algorithm>

namespace pixelmaster::graph::silkworm_runtime {

using Rectangle = silkworm_mesh::Rectangle;
struct CropRequest {
  bool cropped;
  Rectangle rect;
};

// MU00000002/Eyemakeup SilkWorm 90033 only: all demographic/small-face factors 1, shelter disabled.
// Caller resolves degree and supplies finite metadata; this neither generates metadata nor gates draws.
inline float effective_alpha_nearest_even(float resolved_degree, float backlight_metadata, float blur_metadata) {
  using silkworm_mesh::detail::f32;
  using silkworm_mesh::detail::finite;
  silkworm_mesh::detail::profile();
  finite(resolved_degree); finite(backlight_metadata); finite(blur_metadata);
  // 0x143ad5830 visits backlight key 0 before blur key 3; metadata >= 1 bypasses that entry.
  float degree = resolved_degree;
  if (backlight_metadata < 1.0f) degree = finite(f32(degree * f32(1.0f * backlight_metadata)));
  if (blur_metadata < 1.0f) degree = finite(f32(degree * f32(0.7f * blur_metadata)));
  return finite(f32(degree * f32(75.0f * f32(0.01f))));
}

namespace detail {
inline int32_t checked(int64_t value) {
  if (value < INT32_MIN || value > INT32_MAX)
    throw std::invalid_argument("SilkWorm crop arithmetic exceeds int32 domain");
  return static_cast<int32_t>(value);
}
} // namespace detail

// 0x143d0f8e0, identical left/right request math; provided T is not a recovered native template.
// A path-only cache hit can bypass this request: this does not determine the loaded texture.
inline CropRequest mask_crop_request(const Rectangle &configured_rect, const Rectangle &provided_template_rect) {
  const auto &r = configured_rect;
  const auto &t = provided_template_rect;
  if (r[2] <= 0 || r[3] <= 0 || t[2] <= 0 || t[3] <= 0)
    throw std::invalid_argument("SilkWorm crop requires positive dimensions");
  std::array<int32_t, 2> rend{}, tend{}, start{};
  for (size_t i = 0; i < 2; ++i) {
    // Check source additions too, before R's decrement; wrapped source arithmetic is unsupported.
    rend[i] = detail::checked(int64_t(r[i]) + r[i + 2]) - 1;
    tend[i] = detail::checked(int64_t(t[i]) + t[i + 2]);
    start[i] = std::max(r[i], t[i]);
  }
  if (r[0] >= t[0] && r[1] >= t[1] && rend[0] <= tend[0] && rend[1] <= tend[1])
    return {false, r};
  const int32_t dx = detail::checked(int64_t(std::min(rend[0], tend[0])) - start[0]);
  if (dx < 0) return {false, r};
  const int32_t dy = detail::checked(int64_t(std::min(rend[1], tend[1])) - start[1]);
  if (dy < 0) return {false, r};
  return {true, {start[0], start[1], detail::checked(int64_t(dx) + 1), detail::checked(int64_t(dy) + 1)}};
}

} // namespace pixelmaster::graph::silkworm_runtime
