#pragma once

#include "Halide.h"

#include <array>
#include <stdexcept>

namespace pixelmaster::graph::surface_blur {

using Halide::Expr;
using RGB = std::array<Expr, 3>;
using RGBA = std::array<Expr, 4>;
using Neighbors = std::array<RGB, 8>;

// Resolved samples: shift1.xy, shift1.zw, ... shift4.xy, shift4.zw.
// Scalar F32, finite inputs/intermediates and StrictFloat target required.
// No UV, ROI, sampler, producer or SkinTexture8069 factory binding.
inline RGBA apply_sampled(const RGBA &center, const Neighbors &neighbors,
                          Expr threshold) {
  for (const Expr &value : {center[0], center[1], center[2], center[3], threshold}) {
    if (!value.defined() || value.type() != Halide::Float(32)) {
      throw std::invalid_argument("surface-blur inputs must be scalar F32");
    }
  }
  for (const RGB &neighbor : neighbors) {
    for (const Expr &value : neighbor) {
      if (!value.defined() || value.type() != Halide::Float(32)) {
        throw std::invalid_argument("surface-blur inputs must be scalar F32");
      }
    }
  }
  RGBA result = center;
  for (int c = 0; c < 3; ++c) {
    Expr sum = center[c], norm = 1.0f;
    for (const RGB &neighbor : neighbors) {
      Expr weight = Halide::strict_float(Halide::max(
          0.0f, 1.0f - Halide::abs(center[c] - neighbor[c]) * threshold));
      sum = Halide::strict_float(sum + weight * neighbor[c]);
      norm = Halide::strict_float(norm + weight);
    }
    result[c] = Halide::strict_float(sum / norm);
  }
  return result;
}

// Basic additionally requires positive finite threshold (GLSL smoothstep).
// Distance uses staged F32 dot/sqrt in the finite, normal distance domain.
inline RGBA apply_basic_sampled(const RGBA &center, const Neighbors &neighbors,
                                Expr threshold) {
  for (const Expr &value : {center[0], center[1], center[2], center[3], threshold}) {
    if (!value.defined() || value.type() != Halide::Float(32)) {
      throw std::invalid_argument("surface-blur inputs must be scalar F32");
    }
  }
  for (const RGB &neighbor : neighbors) {
    for (const Expr &value : neighbor) {
      if (!value.defined() || value.type() != Halide::Float(32)) {
        throw std::invalid_argument("surface-blur inputs must be scalar F32");
      }
    }
  }
  RGB sum{center[0], center[1], center[2]};
  Expr norm = 1.0f;
  for (const RGB &neighbor : neighbors) {
    Expr dx = Halide::strict_float(neighbor[0] - center[0]);
    Expr dy = Halide::strict_float(neighbor[1] - center[1]);
    Expr dz = Halide::strict_float(neighbor[2] - center[2]);
    Expr distance = Halide::strict_float(Halide::sqrt((dx * dx + dy * dy) + dz * dz));
    Expr t = Halide::strict_float(Halide::clamp(distance / threshold, 0.0f, 1.0f));
    Expr weight = Halide::strict_float(1.0f - (t * t) * (3.0f - 2.0f * t));
    for (int c = 0; c < 3; ++c) {
      sum[c] = Halide::strict_float(sum[c] + neighbor[c] * weight);
    }
    norm = Halide::strict_float(norm + weight);
  }
  RGBA result = center;
  for (int c = 0; c < 3; ++c) {
    result[c] = Halide::strict_float(sum[c] / norm);
  }
  return result;
}

} // namespace pixelmaster::graph::surface_blur
