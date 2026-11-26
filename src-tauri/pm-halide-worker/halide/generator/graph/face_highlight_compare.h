#pragma once
#include <Halide.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace pixelmaster::graph::face_highlight_compare {

// The original histogram supplies an integer-valued F64 in [0,255].
inline uint8_t cutoff_byte(double cutoff) {
  if (!std::isfinite(cutoff) || cutoff < 0.0 || cutoff > 255.0 ||
      std::trunc(cutoff) != cutoff)
    throw std::invalid_argument("face-highlight cutoff must be integer F64 in [0,255]");
  return static_cast<uint8_t>(cutoff);
}

// Supplied GrayU8 only; the selected caller's actual image depth is unproved.
inline Halide::Expr compare_byte(Halide::Expr gray, Halide::Expr cutoff) {
  for (const auto &value : {gray, cutoff}) {
    if (!value.defined() || value.type() != Halide::UInt(8))
      throw std::invalid_argument("face-highlight compare requires scalar UInt8 operands");
  }
  return Halide::select(gray >= cutoff, Halide::cast<uint8_t>(255),
                        Halide::cast<uint8_t>(0));
}

}  // namespace pixelmaster::graph::face_highlight_compare
