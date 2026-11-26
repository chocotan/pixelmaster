#pragma once

#include "eye_whiten.h"

namespace pixelmaster::graph::eye_whiten {

// 0x143fb8420: supplied F32 gain (renderer F32 product promoted exactly to F64),
// narrowed coefficients before FMA in every YMM/XMM/scalar path; beta is +0.
// Finite F32 operands/result, RNE, FTZ/DAZ off; StrictFloat + Float64 targets
// (OpenCL also CLDoubles). Exact +/-1 retain AddEx's add-zero/zero-minus bypass.
// F32 products are exact in F64 (at most 48 significant bits, exponent >= -298);
// strict +0 fixes exact-zero signs before the sole F32 rounding, retaining -0
// for negative nonzero underflow. No intermediate F32 rounding is permitted.
// shortcut: original capability-11 selection/MXCSR are unknown; qualify before production use.
inline Color evaluate_degree_fma_nearest_even(Color raw, Expr gainF32) {
  using namespace Halide;
  detail::require_type(gainF32, Float(32));
  Color result;
  for (int c = 0; c < 3; ++c) {
    detail::require_type(raw[c], Float(32));
    Expr product = strict_float(detail::wide(raw[c]) * detail::wide(gainF32));
    result[c] = select(gainF32 == 1.f,
        detail::f32(strict_float(detail::wide(raw[c]) + detail::wide(0.f))),
        gainF32 == -1.f,
        detail::f32(strict_float(detail::wide(0.f) - detail::wide(raw[c]))),
        detail::f32(strict_float(product + detail::wide(0.f))));
  }
  return result;
}

} // namespace pixelmaster::graph::eye_whiten
