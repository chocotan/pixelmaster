#pragma once

#include "Halide.h"
#include <array>
#include <stdexcept>

namespace pixelmaster::graph::sharpness_raw {
using Halide::Expr;
using RGBA = std::array<Expr, 4>;

// Previously recovered readable-source kernels; resolved samples, scalar F32 only.
// StrictFloat target, finite inputs/intermediates in the normal F32 profile required.
// RGB/y/b1/b2 are normalized source samples; uniforms are already normalized F32.
// No UV/sampler, native CPU 16-bit equivalence, or SharpnessSkin/8070 binding.
inline RGBA luma_sampled(const RGBA &src) {
  for (const Expr &v : src)
    if (!v.defined() || v.type() != Halide::Float(32))
      throw std::invalid_argument("sharpness-raw inputs must be scalar F32");
  Expr y = Halide::strict_float((src[0] * (4899.0f / 16384.0f) +
                                 src[1] * (9617.0f / 16384.0f)) +
                                src[2] * (1868.0f / 16384.0f));
  return {y, Expr(0.0f), Expr(0.0f), Expr(1.0f)};
}

// Supplied finite weights need not sum to one; no normalization or output clamp.
inline RGBA gauss_sampled(Expr center, Expr prev, Expr next, Expr w0, Expr w1) {
  for (const Expr &v : {center, prev, next, w0, w1})
    if (!v.defined() || v.type() != Halide::Float(32))
      throw std::invalid_argument("sharpness-raw inputs must be scalar F32");
  Expr value = Halide::strict_float(center * w0 + (prev + next) * w1);
  return {value, Expr(0.0f), Expr(0.0f), Expr(1.0f)};
}

// Preconditions: db_factor > 0 and threshold >= 0; no zero-factor fallback.
inline RGBA compose_sampled(const RGBA &src, Expr y, Expr b1, Expr b2,
                            Expr b1_param, Expr b2_param, Expr db_factor,
                            Expr db_detail, Expr threshold, Expr db_strength) {
  for (const Expr &v : {src[0], src[1], src[2], src[3], y, b1, b2,
                        b1_param, b2_param, db_factor, db_detail, threshold, db_strength})
    if (!v.defined() || v.type() != Halide::Float(32))
      throw std::invalid_argument("sharpness-raw inputs must be scalar F32");
  Expr d1 = Halide::strict_float(y - b1);
  Expr d2 = Halide::strict_float(y - b2);
  Expr sign = Halide::select(d1 > 0.0f, 1.0f, d1 < 0.0f, -1.0f, 0.0f);
  Expr detail_val = Halide::strict_float(
      ((sign * Halide::min(Halide::abs(d1), db_factor)) / db_factor) * db_detail);
  Expr detail = Halide::strict_float(((d1 * b1_param + d2 * b2_param) + detail_val) * 0.25f);
  detail = Halide::strict_float(Halide::clamp(detail, -threshold, threshold) * db_strength);
  Expr applied = Halide::strict_float(Halide::clamp(y + detail, 0.0f, 1.0f) - y);
  return {Halide::strict_float(Halide::clamp(src[0] + applied, 0.0f, 1.0f)),
          Halide::strict_float(Halide::clamp(src[1] + applied, 0.0f, 1.0f)),
          Halide::strict_float(Halide::clamp(src[2] + applied, 0.0f, 1.0f)), src[3]};
}
} // namespace pixelmaster::graph::sharpness_raw
