#pragma once
#include "uv_remap.h"

namespace pixelmaster::graph::diff_texture {
using uv_remap::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;
using uv_remap::Result;
enum class DiffMode { Plain, Liquify, MergeRgBa };

// Host selects the source compile context; LIQUIFY_MODE takes macro priority.
// Callback RGBA must be scalar F32 throughout, but only consumed numbers matter.
inline Result DiffTexture(DiffMode mode, const Sampler &lut, const Sampler &source,
                          UVExpr uv, Expr width, Expr height) {
  namespace d = uv_remap::detail;
  if (mode != DiffMode::Plain && mode != DiffMode::Liquify && mode != DiffMode::MergeRgBa)
    throw std::invalid_argument("invalid DiffTexture mode");
  d::types(uv); d::f32_type(width); d::f32_type(height);
  d::Stage s;
  uv = s.inputs(uv);
  width = s.let(width); height = s.let(height);
  auto sample = [&](const Sampler &callback, UVExpr at, int base) {
    if (!callback) throw std::invalid_argument("missing DiffTexture sampler");
    at = s.inputs(at);
    RGBA c = callback(at[0], at[1]); d::types(c);
    return UVExpr{s.let(c[base]), s.let(c[base + 1])};
  };
  UVExpr shift = sample(lut, uv, mode == DiffMode::MergeRgBa ? 2 : 0);
  shift = {s.div(shift[0], width), s.div(shift[1], height)};
  if (mode == DiffMode::Plain)
    return s.finish({shift[0], shift[1], Expr(0.f), Expr(0.f)}, uv);
  UVExpr at = d::displaced(s, uv, shift);
  if (mode == DiffMode::Liquify) {
    UVExpr original = sample(source, uv, 0);
    UVExpr warped = sample(source, at, 2);
    return s.finish({original[0], original[1], s.add(warped[0], shift[0]),
                     s.add(warped[1], shift[1])}, at);
  }
  UVExpr warped = sample(lut, at, 0);
  return s.finish({s.add(warped[0], shift[0]), s.add(warped[1], shift[1]),
                   Expr(0.f), Expr(0.f)}, at);
}

inline void check_valid(bool valid) {
  if (!valid) throw std::domain_error("DiffTexture requires finite used values and finite nonzero dimensions");
}
} // namespace pixelmaster::graph::diff_texture
