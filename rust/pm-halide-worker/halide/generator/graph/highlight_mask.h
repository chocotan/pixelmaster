#pragma once

#include "Halide.h"

#include <array>
#include <stdexcept>

namespace pixelmaster::graph::highlight_mask {

using Halide::Expr;
using RGBA = std::array<Expr, 4>;
using Point = std::array<Expr, 2>;

// HightLightEnhanceMask.frag arithmetic on resolved samples; no sampler/ROI binding.
// Caller supplies scalar F32, finite inputs/intermediates, positive aspect,
// high > low, and both segments nondegenerate after F32 aspect scaling, even
// when disabled. Normal F32/zero and a StrictFloat target are required.
// Qualification uses finite exponents in [-5, 4]; no exceptional-value fallback.
inline RGBA apply_sampled(const RGBA &src, const Point &texcoord,
                          Expr factor, Expr threshold_low, Expr threshold_high,
                          Expr enable_gradient, Expr reverse_gradient,
                          const Point &start1, const Point &end1,
                          const Point &start2, const Point &end2, Expr aspect) {
  for (const Expr &value : {src[0], src[1], src[2], src[3], texcoord[0], texcoord[1],
                            factor, threshold_low, threshold_high,
                            enable_gradient, reverse_gradient,
                            start1[0], start1[1], end1[0], end1[1],
                            start2[0], start2[1], end2[0], end2[1], aspect}) {
    if (!value.defined() || value.type() != Halide::Float(32)) {
      throw std::invalid_argument("highlight-mask arguments must be scalar F32");
    }
  }
  const Point a{Halide::strict_float(start1[0] * aspect), start1[1]};
  const Point b{Halide::strict_float(end1[0] * aspect), end1[1]};
  const Point c{Halide::strict_float(texcoord[0] * aspect), texcoord[1]};
  const Point d{Halide::strict_float(start2[0] * aspect), start2[1]};
  const Point e{Halide::strict_float(end2[0] * aspect), end2[1]};
  const Point ba{Halide::strict_float(b[0] - a[0]), Halide::strict_float(b[1] - a[1])};
  const Point ca{Halide::strict_float(c[0] - a[0]), Halide::strict_float(c[1] - a[1])};
  const Point ed{Halide::strict_float(e[0] - d[0]), Halide::strict_float(e[1] - d[1])};
  const Point cd{Halide::strict_float(c[0] - d[0]), Halide::strict_float(c[1] - d[1])};
  Expr t = Halide::strict_float((ba[0] * ca[0] + ba[1] * ca[1]) /
                                Halide::sqrt(ba[0] * ba[0] + ba[1] * ba[1]));
  Expr r = Halide::strict_float(Halide::sqrt(
      (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1])));
  t = Halide::strict_float(Halide::clamp(t / r, 0.0f, 1.0f));
  Expr t1 = Halide::strict_float((ed[0] * cd[0] + ed[1] * cd[1]) /
                                 Halide::sqrt(ed[0] * ed[0] + ed[1] * ed[1]));
  Expr r1 = Halide::strict_float(Halide::sqrt(
      (e[0] - d[0]) * (e[0] - d[0]) + (e[1] - d[1]) * (e[1] - d[1])));
  t1 = Halide::strict_float(Halide::clamp(t1 / r1, 0.0f, 1.0f));
  Expr grad = Halide::max(t1, t);
  Expr masked = Halide::strict_float(factor * Halide::select(
      reverse_gradient > 0.5f, 1.0f - grad, grad));
  factor = Halide::select(enable_gradient > 0.5f, masked, factor);
  Expr lum = Halide::strict_float((src[0] * 0.299f + src[1] * 0.587f) + src[2] * 0.114f);
  Expr exponent = Halide::strict_float(
      (((factor * 10.0f) * 0.693147f) * (lum - threshold_low)) /
      (threshold_high - threshold_low));
  return {Halide::strict_float(Halide::max(1.0f, Halide::exp(exponent))),
          Expr(0.0f), Expr(0.0f), Expr(0.0f)};
}

} // namespace pixelmaster::graph::highlight_mask
