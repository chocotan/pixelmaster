#pragma once
#include "uv_remap.h"
#include <stdexcept>

namespace pixelmaster::graph::color_dispersion_consumers {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;

// Read `valid` on the host after device completion. The source fragments have
// no discard and no device-side requirement.
struct Result { RGBA rgba; Expr valid; };

inline void check_valid(bool valid) {
  if (!valid)
    throw std::invalid_argument("color_dispersion_consumers selected arithmetic is outside its finite source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

// All four callback components must be scalar F32. Only components the shader
// reads are let, so an unused channel cannot poison validity.
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing color dispersion sampler");
  uv = s.inputs(uv);
  RGBA rgba = callback(s.seal(uv[0]), s.seal(uv[1]));
  uv_remap::detail::types(rgba);
  for (int c = 0; c < 4; ++c)
    if (used & (1u << c)) rgba[c] = s.let(rgba[c]);
  return rgba;
}

inline Result finish(Stage &s, RGBA rgba) {
  for (auto &v : rgba) v = s.seal(v);
  return {rgba, s.seal(s.valid)};
}
} // namespace detail

// ColorDispersion.frag: R = source(uv + offset).r, G = source(uv).g,
// B = source(uv - offset).b, A = source(uv).a. Sample and channel order is the
// fragment's r, g, b order; alpha comes from the centre sample. No clamp or
// wrap is added: texture addressing belongs to the caller's sampler.
inline Result dispersion(const Sampler &source, UVExpr uv, Expr offset_x, Expr offset_y) {
  uv_remap::detail::types(uv);
  uv_remap::detail::f32_type(offset_x);
  uv_remap::detail::f32_type(offset_y);
  detail::Stage s;
  uv = s.inputs(uv);
  Expr x = s.let(offset_x), y = s.let(offset_y);
  UVExpr positive{s.add(uv[0], x), s.add(uv[1], y)};
  UVExpr negative{s.sub(uv[0], x), s.sub(uv[1], y)};
  RGBA red = detail::sample(s, source, positive, 1u << 0);
  RGBA green = detail::sample(s, source, uv, (1u << 1) | (1u << 3));
  RGBA blue = detail::sample(s, source, negative, 1u << 2);
  return detail::finish(s, {red[0], green[1], blue[2], green[3]});
}

// ColorDispersionRGB.frag: each channel samples its own UV; alpha comes from
// the unoffset UV. Sample order is r, g, b, a; no fract or clamp is added.
inline Result dispersion_rgb(const Sampler &source, UVExpr uv,
                             UVExpr offset_r, UVExpr offset_g, UVExpr offset_b) {
  uv_remap::detail::types(uv);
  uv_remap::detail::types(offset_r);
  uv_remap::detail::types(offset_g);
  uv_remap::detail::types(offset_b);
  detail::Stage s;
  uv = s.inputs(uv);
  offset_r = s.inputs(offset_r);
  offset_g = s.inputs(offset_g);
  offset_b = s.inputs(offset_b);
  UVExpr uv_r{s.add(uv[0], offset_r[0]), s.add(uv[1], offset_r[1])};
  UVExpr uv_g{s.add(uv[0], offset_g[0]), s.add(uv[1], offset_g[1])};
  UVExpr uv_b{s.add(uv[0], offset_b[0]), s.add(uv[1], offset_b[1])};
  RGBA red = detail::sample(s, source, uv_r, 1u << 0);
  RGBA green = detail::sample(s, source, uv_g, 1u << 1);
  RGBA blue = detail::sample(s, source, uv_b, 1u << 2);
  RGBA alpha = detail::sample(s, source, uv, 1u << 3);
  return detail::finish(s, {red[0], green[1], blue[2], alpha[3]});
}
} // namespace
