#pragma once

#include "Halide.h"

#include <array>

namespace pixelmaster::graph::skin_sharpness {

using Halide::Expr;
using RGBA = std::array<Expr, 4>;
// Original GLSL order: center, -x, +x, -y, +y, (+x,+y), (-x,-y),
// (-x,+y), (+x,-y). Caller supplies already sampled values, including edges.
using GaussSamples = std::array<RGBA, 9>;

struct Uniforms {
  Expr alpha, threshold, factor;
};

inline RGBA simple_gauss(const GaussSamples &samples) {
  RGBA result = samples[0];
  for (int c = 0; c < 3; ++c) {
    Expr value = 0.25f * samples[0][c];
    for (int k = 1; k < 9; ++k) {
      value += (k <= 4 ? 0.125f : 0.0625f) * samples[k][c];
    }
    result[c] = value;
  }
  return result;
}

// Non-fetch MASK_R arithmetic. selected_mask_r is the original sampled red
// channel, not a generated mask. No UV, resampling, uniform or final clamp.
inline RGBA enhance(const RGBA &src, const RGBA &base, const RGBA &blur,
                    Expr selected_mask_r, const Uniforms &u) {
  Expr amount = u.alpha * selected_mask_r;
  RGBA result = src;
  for (int c = 0; c < 3; ++c) {
    Expr diff = base[c] - blur[c];
    Expr neg = Halide::max(-diff - u.threshold, 0.0f);
    Expr pos = Halide::max(diff - u.threshold, 0.0f);
    Expr ref = Halide::clamp(src[c] + u.factor * (pos - neg), 0.0f, 1.0f);
    result[c] = Halide::select(amount > 0.0f,
                              src[c] * (1.0f - amount) + ref * amount, src[c]);
  }
  return result;
}

} // namespace pixelmaster::graph::skin_sharpness
