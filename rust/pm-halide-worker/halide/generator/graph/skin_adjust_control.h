#pragma once

#include "Halide.h"
#include <array>
#include <stdexcept>

namespace pixelmaster::graph::skin_adjust_control {

using Halide::Expr;
namespace detail {
inline void require_type(const Expr &value, Halide::Type type) {
  if (!value.defined() || value.type() != type)
    throw std::invalid_argument("SkinAdjust control requires scalar F64 ratio or F32 query input");
}
} // namespace detail

// Two independent boundaries: no raw-Web conversion or F64-to-F32 handoff.
// RNE, FTZ/DAZ off, StrictFloat and Float64; OpenCL also requires CLDoubles.
// shortcut: original runtime state and cross-boundary handoff are unknown; qualify before production.

// Main 0x1424f846c: converted finite F64 XMM0, unmutated initializer profile
// for both IDs 80003/21015: type=2, A=100, B=-100, alternate bounds absent.
// Preserve the rounded subtraction before division; no UI domain or clamp.
inline Expr normalize_converted_f64_nearest_even(Expr convertedF64) {
  using namespace Halide;
  detail::require_type(convertedF64, Float(64));
  Expr numerator = strict_float(convertedF64 - cast<double>(-100.f));
  Expr denominator = strict_float(cast<double>(100.f) - cast<double>(-100.f));
  return strict_float(numerator / denominator);
}

// Worker 0x145b87fcd / 0x145b87fef: independent queried F32, finite input,
// doubled intermediate and signed result. Return {signed, sign-bit-cleared magnitude}.
// Negative means cold/green, positive warm/magenta; neutral texture state unknown.
inline std::array<Expr, 2> evaluate_query_nearest_even(Expr queryF32) {
  using namespace Halide;
  detail::require_type(queryF32, Float(32));
  Expr doubled = strict_float(queryF32 + queryF32);
  Expr signed_value = strict_float(doubled + -1.f);
  return {signed_value, reinterpret<float>(reinterpret<uint32_t>(signed_value) & 0x7fffffffu)};
}

} // namespace pixelmaster::graph::skin_adjust_control
