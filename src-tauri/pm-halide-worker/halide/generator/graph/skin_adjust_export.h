#pragma once

#include "Halide.h"
#include <cstdint>
#include <stdexcept>

namespace pixelmaster::graph::skin_adjust_export {

// Main 0x148875890 tag0: F32 -> F64, *1e6, intended CRT round, /1e6.
// Finite F32; RNE multiply/divide, FTZ/DAZ off, StrictFloat + FP64 (CLDoubles).
// CRT round is half-away, independent of the multiply/divide rounding mode.
// shortcut: original Windows CRT/MXCSR and delivery are unobserved; qualify before production.
inline Halide::Expr serialize_scalar_nearest_even(Halide::Expr valueF32) {
  using namespace Halide;
  if (!valueF32.defined() || valueF32.type() != Float(32))
    throw std::invalid_argument("SkinAdjust export requires scalar F32 input");
  Expr wide = cast<double>(valueF32);
  Expr scale = cast<double>(1000000.f);
  // F32's 24 bits times 15625*2^6 needs at most 38 bits: exact finite F64.
  Expr product = strict_float(wide * scale);
  Expr integral = strict_float(trunc(product));
  Expr fraction = strict_float(product - integral);
  // Comparing the exact remainder avoids rounding abs(product)+0.5 first.
  Expr rounded = select(abs(fraction) >= cast<double>(.5f),
      strict_float(integral + select(product < cast<double>(0.f),
                                    cast<double>(-1.f), cast<double>(1.f))), integral);
  Expr result = strict_float(rounded / scale);
  Expr sign = Internal::make_const(UInt(64), uint64_t{0x8000000000000000ULL});
  // Restore the input sign explicitly, including negative zero after trunc/divide.
  return reinterpret<double>((reinterpret<uint64_t>(result) & ~sign) |
                             (reinterpret<uint64_t>(wide) & sign));
}

} // namespace pixelmaster::graph::skin_adjust_export
