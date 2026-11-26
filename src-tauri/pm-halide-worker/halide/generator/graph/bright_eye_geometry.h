#pragma once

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
#error "BrightEye geometry requires strict IEEE arithmetic, without fast-math"
#endif

namespace pixelmaster::graph::bright_eye_geometry {

struct ROI { float x, y, width, height; };
struct Point2 { float x, y; };
struct PreparedQuad {
  std::array<Point2, 4> positions, local_uv, full_uv;
};

// PE 509d22938469906d353d44c355f4aa1e445f81ea56ca288a540ae5553cc96b84:
// 0x143d32782..0x143d32843; 0x143d32ad4 passes positions, local M, full-image ap.
// Supplied ROI only: finite w/h > 5 is the render caller's gate, not a UI range.
// These are 2D arrays; MVP, raster interpolation, resources and ROI producers stay external.
inline PreparedQuad prepare_nearest_even(ROI roi, int32_t width, int32_t height) {
  static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 &&
                FLT_EVAL_METHOD == 0, "BrightEye geometry requires IEEE binary32 evaluation");
  // shortcut: original runtime MXCSR is unobserved; qualify only RNE without FTZ/DAZ on SSE2 hosts.
#if defined(__SSE2__) || defined(_M_X64)
  if (std::fegetround() != FE_TONEAREST ||
      (_mm_getcsr() & (_MM_ROUND_MASK | (1u << 15) | (1u << 6))) != _MM_ROUND_NEAREST)
    throw std::invalid_argument("BrightEye geometry requires nearest-even without FTZ/DAZ");
#else
  throw std::invalid_argument("BrightEye geometry FP profile is unsupported on this host");
#endif
  if (width <= 0 || height <= 0 || !std::isfinite(roi.x) || !std::isfinite(roi.y) ||
      !std::isfinite(roi.width) || !std::isfinite(roi.height) ||
      roi.width <= 5.0f || roi.height <= 5.0f)
    throw std::invalid_argument("BrightEye geometry requires positive dimensions and finite ROI with w/h > 5");
  // Materialize source ADDPS and DIVPS rounding before MULPS; never distribute or divide corners directly.
  const float right = roi.x + roi.width, bottom = roi.y + roi.height;
  const float inverse_width = 1.0f / static_cast<float>(width);
  const float inverse_height = 1.0f / static_cast<float>(height);
  PreparedQuad quad{{{{roi.x, bottom}, {right, bottom}, {roi.x, roi.y}, {right, roi.y}}},
                    {{{0.0f, 1.0f}, {1.0f, 1.0f}, {0.0f, 0.0f}, {1.0f, 0.0f}}}, {}};
  for (size_t i = 0; i < quad.positions.size(); ++i) {
    const auto p = quad.positions[i];
    quad.full_uv[i] = {p.x * inverse_width, p.y * inverse_height};
    if (!std::isfinite(p.x) || !std::isfinite(p.y) ||
        !std::isfinite(quad.full_uv[i].x) || !std::isfinite(quad.full_uv[i].y))
      throw std::invalid_argument("BrightEye geometry requires finite corners and full-image UVs");
  }
  return quad;
}

} // namespace pixelmaster::graph::bright_eye_geometry
