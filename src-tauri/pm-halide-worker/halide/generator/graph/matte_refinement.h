#pragma once

#include "Halide.h"

#include <array>
#include <stdexcept>

namespace pixelmaster::graph::matte_refinement {

using Halide::Expr;
using RGBA = std::array<Expr, 4>;

// Pre-sampled finite scalar F32 RGBA/mask/strength; finite intermediates and
// StrictFloat target required. No UV/ROI, producer, premultiplication or final clamp.
inline RGBA apply_sampled(const RGBA &origin, const RGBA &result,
                          Expr mask_red, Expr strength) {
  for (const Expr &value : {origin[0], origin[1], origin[2], origin[3],
                            result[0], result[1], result[2], result[3],
                            mask_red, strength}) {
    if (!value.defined() || value.type() != Halide::Float(32)) {
      throw std::invalid_argument("matte-refinement samples and weights must be scalar F32");
    }
  }
  Expr mask_alpha = Halide::strict_float(Halide::clamp(mask_red, 0.0f, 1.0f));
  Expr weight = Halide::strict_float(Halide::clamp(strength, 0.0f, 1.0f) * mask_alpha);
  RGBA mixed;
  for (int c = 0; c < 4; ++c) {
    mixed[c] = Halide::strict_float(origin[c] * (1.0f - weight) + result[c] * weight);
  }
  return mixed;
}

} // namespace pixelmaster::graph::matte_refinement
