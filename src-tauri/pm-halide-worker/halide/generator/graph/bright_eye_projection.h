#pragma once

#include <array>
#include <cfenv>
#include <cfloat>
#include <cstdint>
#include <limits>
#include <stdexcept>
#if defined(__SSE2__) || defined(_M_X64)
#include <xmmintrin.h>
#endif
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0)
#error "BrightEye projection requires strict IEEE arithmetic, without fast-math"
#endif

namespace pixelmaster::graph::bright_eye_projection {

// PE 509d22938469906d353d44c355f4aa1e445f81ea56ca288a540ae5553cc96b84:
// 0x14573c7b0, matrix stores 0x14573c820..0x14573c8a8; column-major, transpose=false.
// Supplied positive R+208/20c dimensions only; no draw/resource readiness or GPU g computation.
inline std::array<float, 16> orthographic_nearest_even(int32_t width, int32_t height) {
  static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 &&
                FLT_EVAL_METHOD == 0, "BrightEye projection requires IEEE binary32 evaluation");
  // shortcut: original runtime MXCSR is unobserved; qualify RNE without FTZ/DAZ until observed.
#if defined(__SSE2__) || defined(_M_X64)
  if (std::fegetround() != FE_TONEAREST ||
      (_mm_getcsr() & (_MM_ROUND_MASK | (1u << 15) | (1u << 6))) != _MM_ROUND_NEAREST)
    throw std::invalid_argument("BrightEye projection requires nearest-even without FTZ/DAZ");
#else
  throw std::invalid_argument("BrightEye projection FP profile is unsupported on this host");
#endif
  if (width <= 0 || height <= 0)
    throw std::invalid_argument("BrightEye projection requires positive int32 dimensions");
  // CVTDQ2PS rounds dimensions before DIVSS; source -Wf/Wf and -Hf/Hf are exactly -1 here.
  const float wf = static_cast<float>(width), hf = static_cast<float>(height);
  return {{2.0f / wf, 0.0f, 0.0f, 0.0f,
           0.0f, 2.0f / hf, 0.0f, 0.0f,
           0.0f, 0.0f, -1.0f, 0.0f,
           -1.0f, -1.0f, -0.0f, 1.0f}};
}

} // namespace pixelmaster::graph::bright_eye_projection
