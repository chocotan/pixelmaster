#pragma once

#include <algorithm>
#include <array>
#include <cfenv>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#if defined(__SSE2__) || defined(_M_X64)
#include <xmmintrin.h>
#endif
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0)
#error "SharpnessSkin runtime requires strict IEEE arithmetic, without fast-math"
#endif

namespace pixelmaster::graph::skin_sharpness_runtime {

struct Size { int32_t width, height; };
struct ScaleRequest {
  Size size;
  bool eligible_changed_source;
};
inline constexpr float selected_radius = 0.730000019f;

namespace detail {
static_assert(sizeof(float) == 4 && sizeof(double) == 8 &&
              std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559 &&
              FLT_EVAL_METHOD == 0, "SharpnessSkin runtime requires IEEE binary32/binary64 evaluation");
inline void profile() {
  // shortcut: original runtime MXCSR is unobserved; qualify only RNE without FTZ/DAZ on SSE2 hosts.
#if defined(__SSE2__) || defined(_M_X64)
  if (std::fegetround() != FE_TONEAREST ||
      (_mm_getcsr() & (_MM_ROUND_MASK | (1u << 15) | (1u << 6))) != _MM_ROUND_NEAREST)
    throw std::invalid_argument("SharpnessSkin runtime requires nearest-even without FTZ/DAZ");
#else
  throw std::invalid_argument("SharpnessSkin runtime FP profile is unsupported on this host");
#endif
}
inline void positive(Size size) {
  if (size.width <= 0 || size.height <= 0)
    throw std::invalid_argument("SharpnessSkin runtime requires positive int32 dimensions");
}
} // namespace detail

// PE 509d22938469906d353d44c355f4aa1e445f81ea56ca288a540ae5553cc96b84, 0x143e19fcd..0x143e1a0c7.
// Selected SkinTexture/8070, EnableFixedSize=true, FixedSize=2000 only; no arbitrary size/ScaleOpt.
// Fresh/changed source only: cache equality at 0x143e19fc7 skips this math AND its >10 gate.
// Invalid source dimensions are an unsupported API domain, not an original render result.
inline ScaleRequest changed_source_request_nearest_even(Size source) {
  detail::profile(); detail::positive(source);
  const double aspect = double(source.width) / double(source.height);
  // Original IMUL32 is safe for selected 2000^2; positive-I32 sources keep both casts/adds in range.
  const int32_t height = static_cast<int32_t>(std::sqrt(4000000.0 / aspect));
  // Separate MULSD and ADDSD rounding; do not contract to FMA or use the untruncated square root.
  volatile double width_product = double(height) * aspect;
  const int32_t width = static_cast<int32_t>(width_product + 0.5);
  const Size size{std::min(width + (width & 1), source.width),
                  std::min(height + (height & 1), source.height)};
  return {size, size.width > 10 && size.height > 10};
}

// 0x143e1a148..0x143e1a1b9: supplied Radius F32 / CVTDQ2PS(scaled size), then DIVPS F32.
// Caller supplies a positive computed size; this does not establish draw/mask/FBO readiness.
// Finite radius (including negative and signed zero) is a local domain, not a recovered UI range.
inline std::array<float, 2> blur_step_nearest_even(Size size, float radius) {
  detail::profile(); detail::positive(size);
  if (!std::isfinite(radius))
    throw std::invalid_argument("SharpnessSkin runtime requires finite radius");
  const float width = static_cast<float>(size.width), height = static_cast<float>(size.height);
  const std::array<float, 2> step{radius / width, radius / height};
  if (!std::isfinite(step[0]) || !std::isfinite(step[1]))
    throw std::invalid_argument("SharpnessSkin runtime requires finite blur step");
  return step;
}

} // namespace pixelmaster::graph::skin_sharpness_runtime
