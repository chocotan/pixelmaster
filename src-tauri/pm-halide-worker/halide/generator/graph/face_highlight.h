#pragma once

#include "Halide.h"

#include <array>
#include <stdexcept>

namespace pixelmaster::graph::face_highlight {

using Halide::Expr;
using RGB = std::array<Expr, 3>;
using RGBA = std::array<Expr, 4>;

// Original program28 non-fetch arithmetic; caller supplies resolved samples.
// Scalar F32, finite inputs/intermediates and a StrictFloat target are required.
// No sampling, mask selection, resource/ROI binding or Windows GL equivalence.
inline RGBA apply_sampled(const RGBA &source, const RGB &sampled_curve,
                          Expr mask_weight, Expr extra_weight, Expr degree) {
  for (const Expr &value : {source[0], source[1], source[2], source[3],
                            sampled_curve[0], sampled_curve[1], sampled_curve[2],
                            mask_weight, extra_weight, degree}) {
    if (!value.defined() || value.type() != Halide::Float(32)) {
      throw std::invalid_argument("face-highlight samples and weights must be scalar F32");
    }
  }
  Expr p = Halide::strict_float(mask_weight * extra_weight);
  RGBA result = source;
  for (int c = 0; c < 3; ++c) {
    Expr b = Halide::strict_float(Halide::clamp(
        source[c] + (sampled_curve[c] - source[c]) * degree, 0.0f, 1.0f));
    result[c] = Halide::strict_float(source[c] * (1.0f - p) + b * p);
  }
  return result;
}

} // namespace pixelmaster::graph::face_highlight
