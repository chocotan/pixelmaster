#pragma once

#include "skin_hsl.h"

#include <string>
#include <utility>
#include <vector>

namespace pixelmaster::graph::skin_hsl_pipeline {

using Halide::Expr;
using Halide::strict_float;
using RGB = std::array<Expr, 3>;
using RGBA = std::array<Expr, 4>;
using Matrix = std::array<Expr, 9>;
using Maps = std::array<Halide::Func, 3>;

namespace detail {
inline void require_f32(const Expr &v) {
  if (!v.defined() || v.type() != Halide::Float(32))
    throw std::invalid_argument("skin-hsl-pipeline requires scalar F32");
}
template<size_t N> inline void require_f32(const std::array<Expr, N> &values) {
  for (const Expr &v : values) require_f32(v);
}
template<class Gamma> Expr sample(Gamma &gamma, Expr coordinate, int channel) {
  Expr value = gamma(coordinate, channel);
  require_f32(value);
  return strict_float(value);
}

// GLSL vec3 * mat3: the supplied array is GL column-major, the vector is on the left.
inline RGB row_multiply(const RGB &v, const Matrix &m) {
  RGB result;
  for (int j = 0; j < 3; ++j)
    result[j] = strict_float(strict_float(strict_float(v[0] * m[j * 3]) +
        strict_float(v[1] * m[j * 3 + 1])) + strict_float(v[2] * m[j * 3 + 2]));
  return result;
}

// Shared RunInv (A=3) / Run (B=2), including the original strict/non-strict ties.
template<class Gamma> RGB tone(const RGB &source, int channel, Gamma &gamma) {
  const Expr r = Halide::clamp(source[0], 0.f, 1.f);
  const Expr g = Halide::clamp(source[1], 0.f, 1.f);
  const Expr b = Halide::clamp(source[2], 0.f, 1.f);
  auto apply = [&](Expr hi, Expr med, Expr lo) -> RGB {
    const Expr new_hi = sample(gamma, hi, channel), new_lo = sample(gamma, lo, channel);
    // Only dead select arms can have equal extrema; keep selected arithmetic unchanged.
    const Expr denominator = Halide::select(hi == lo, 1.f, strict_float(hi - lo));
    const Expr middle = strict_float(new_lo + strict_float(strict_float(
        strict_float(new_hi - new_lo) * strict_float(med - lo)) / denominator));
    return {new_hi, middle, new_lo};
  };
  const RGB rgb = apply(r, g, b), brg = apply(b, r, g), rbg = apply(r, b, g);
  const RGB grb = apply(g, r, b), bgr = apply(b, g, r), gbr = apply(g, b, r);
  const Expr tie_r = sample(gamma, r, channel), tie_g = sample(gamma, g, channel);
  return {
    Halide::select(r >= g,
      Halide::select(g > b, rgb[0], b > r, brg[1], b > g, rbg[0], tie_r),
      Halide::select(r >= b, grb[1], b > g, bgr[2], gbr[2])),
    Halide::select(r >= g,
      Halide::select(g > b, rgb[1], b > r, brg[2], b > g, rbg[2], tie_g),
      Halide::select(r >= b, grb[0], b > g, bgr[1], gbr[0])),
    Halide::select(r >= g,
      Halide::select(g > b, rgb[2], b > r, brg[0], b > g, rbg[1], tie_g),
      Halide::select(r >= b, grb[2], b > g, bgr[0], gbr[1]))};
}

template<class Gamma> RGB convert(const RGBA &source, const Matrix &to_prophoto,
                                  const Matrix &from_prophoto, const Maps &maps,
                                  Gamma &gamma) {
  require_f32(source);
  require_f32(to_prophoto);
  require_f32(from_prophoto);
  // Bind each F32 stage once so lowering cannot expand the color graph as a tree.
  std::vector<std::pair<std::string, Expr>> bindings;
  auto stage = [&](const RGB &values) {
    RGB shared;
    for (int c = 0; c < 3; ++c) {
      const std::string name = Halide::Internal::unique_name("skin_hsl_stage");
      bindings.emplace_back(name, values[c]);
      shared[c] = Halide::Internal::Variable::make(Halide::Float(32), name);
    }
    return shared;
  };
  RGB linear;
  for (int c = 0; c < 3; ++c) linear[c] = sample(gamma, source[c], 1);
  linear = stage(linear);
  const RGB inverse_tone = stage(tone(stage(row_multiply(linear, to_prophoto)), 3, gamma));
  const auto hmm = stage(skin_hsl::to_hue_max_min(inverse_tone));
  const auto tuned = stage(skin_hsl::tune_hue_max_min(hmm, maps));
  const RGB toned = stage(tone(stage(skin_hsl::from_hue_max_min(tuned)), 2, gamma));
  RGB result = stage(row_multiply(toned, from_prophoto));
  for (Expr &v : result) {
    v = sample(gamma, Halide::clamp(v, 0.f, 1.f), 0);
    for (auto binding = bindings.rbegin(); binding != bindings.rend(); ++binding)
      v = Halide::Internal::Let::make(binding->first, binding->second, v);
  }
  return result;
}
} // namespace detail

// Sampled-data composition, not a standalone RGB engine: caller resolves texture/UV
// sampling and supplies gamma(coordinate, channel), 0=R, 1=G, 2=B, 3=A. The callback
// represents the supplied mapping, not recovered gamma/tone assets or their producer.
// On a StrictFloat target: finite scalar F32, source RGB [0,1]; both matrices and
// intermediate arithmetic finite (matrix outputs may leave [0,1], Run clamps them).
// For every coordinate in [0,1], all four gamma channels must be finite, monotone,
// and in [0,1]. Maps HUE/SAT/LIGHT have 74 bins, hue outputs in [0,6], and
// finite intermediates/nonzero selected k. F32 median/tuning extrema remain
// unclamped until the original later Run stage. Mask and alpha are finite, unbounded.
template<class Gamma> RGBA apply_sampled(const RGBA &source, const Matrix &to_prophoto,
                                         const Matrix &from_prophoto, const Maps &maps,
                                         Expr mask_weight, Expr alpha, Gamma gamma) {
  detail::require_f32(mask_weight);
  detail::require_f32(alpha);
  const RGB converted = detail::convert(source, to_prophoto, from_prophoto, maps, gamma);
  RGBA result = source;
  for (int c = 0; c < 3; ++c) {
    const Expr strength = Halide::clamp(strict_float(source[c] +
        strict_float(strict_float(converted[c] - source[c]) * alpha)), 0.f, 1.f);
    const Expr mixed = strict_float(strict_float(source[c] * strict_float(1.f - mask_weight)) +
                                    strict_float(strength * mask_weight));
    result[c] = Halide::select(mask_weight > .001f, mixed, source[c]);
  }
  return result;
}

// Same sampled-data and numeric domain as apply_sampled; Palette has no strength clamp.
template<class Gamma> RGBA apply_palette_sampled(const RGBA &source,
                                                 const Matrix &to_prophoto,
                                                 const Matrix &from_prophoto,
                                                 const Maps &maps, Expr mask_weight,
                                                 Gamma gamma) {
  detail::require_f32(mask_weight);
  const RGB converted = detail::convert(source, to_prophoto, from_prophoto, maps, gamma);
  RGBA result = source;
  for (int c = 0; c < 3; ++c) {
    const Expr mixed = strict_float(strict_float(source[c] * strict_float(1.f - mask_weight)) +
                                    strict_float(converted[c] * mask_weight));
    result[c] = Halide::select(mask_weight > .001f, mixed, source[c]);
  }
  return result;
}

// HAVE_FACE_PARSING_MASK_TEXTURE, with already resolved FP RGBA and face-mask G.
inline Expr palette_mask_weight(Expr base_mask, const RGBA &fp, Expr face_g) {
  detail::require_f32(base_mask);
  detail::require_f32(fp);
  detail::require_f32(face_g);
  return Halide::max(strict_float(strict_float(strict_float(strict_float(fp[3] * .39f) +
      strict_float(fp[1] * .39f)) + strict_float(fp[2] * .39f)) +
      strict_float(face_g * .39f)), base_mask);
}

} // namespace pixelmaster::graph::skin_hsl_pipeline
