#pragma once

#include <array>
#include <cfenv>
#include <cfloat>
#include <cmath>
#include <limits>
#include <stdexcept>
#if defined(__SSE2__) || defined(_M_X64)
#include <xmmintrin.h>
#endif
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0)
#error "FaceHighlight controls require strict IEEE arithmetic, without fast-math"
#endif

namespace pixelmaster::graph::face_highlight_controls {
namespace detail {
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 && FLT_EVAL_METHOD == 0,
              "FaceHighlight controls require IEEE binary32 evaluation");
inline void profile() {
#if defined(__SSE2__) || defined(_M_X64)
  if (std::fegetround() != FE_TONEAREST ||
      (_mm_getcsr() & (_MM_ROUND_MASK | (1u << 15) | (1u << 6))) != _MM_ROUND_NEAREST)
    throw std::invalid_argument("FaceHighlight controls require nearest-even without FTZ/DAZ");
#else
  throw std::invalid_argument("FaceHighlight controls FP profile is unsupported on this host");
#endif
}
inline float f32(float value) { volatile float rounded = value; return rounded; }
inline float remap(float u, const std::array<float, 3> &y) {
  constexpr std::array<float, 3> x{0.0f, 0.5f, 1.0f};
  if (x[0] >= u) return y[0];
  if (u >= x[2]) return y[2];
  const unsigned i = u <= x[1] ? 1 : 2; // First inclusive interval at the shared knot.
  const float a = f32(u - x[i - 1]);
  const float b = f32(x[i] - x[i - 1]);
  const float t = f32(a / b);
  const float d = f32(y[i] - y[i - 1]);
  const float p = f32(d * t);
  return f32(p + y[i - 1]);
}
} // namespace detail

// Selected8068 config order; supplied remapper-entry F32, before demographic/other factors.
// Input must precede remapping: +0x90 already-remapped query values or metadata-adjusted E would remap twice.
// Ordinary host profile only: original runtime FP state and exception flags are unobserved.
inline std::array<float, 3> remap_supplied_nearest_even(float u) {
  detail::profile();
  if (!std::isfinite(u))
    throw std::invalid_argument("FaceHighlight controls require finite supplied F32");
  const float positive = detail::remap(u, {0.0f, 0.0f, 1.0f});
  return {positive, positive, detail::remap(u, {1.0f, 0.0f, 0.0f})};
}
} // namespace pixelmaster::graph::face_highlight_controls
