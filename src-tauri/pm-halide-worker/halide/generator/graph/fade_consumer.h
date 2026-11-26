#pragma once
#include "uv_remap.h"
#include <stdexcept>

// Exact provided-input bodies of glsl/Fade/Fade.frag, glsl/Noise/ColorNoise.frag
// and glsl/Noise/GrayNoise.frag. Each shader fetches the supplied texture sampler
// once at the supplied v_texcoord. All scalars are supplied Exprs. The sources
// also read the fragment builtin gl_FragCoord.xy; that builtin is a supplied F32
// pair used literally, never reconstructed from a pixel origin. No producer,
// model, geometry, texture addressing or native path is inferred or recovered.
namespace pixelmaster::graph::fade_noise_consumers {
using Halide::Expr;
using RGBA = uv_remap::RGBA;
using UV = uv_remap::UVExpr;
using Sampler = uv_remap::Sampler;

// valid is an Expr read on the host after device completion; it is false when a
// supplied value or any recorded F32 intermediate is non-finite, or when a
// declared source range is violated. The source clamps in ColorNoise/GrayNoise
// are part of the output, not a substitute for the finite-intermediate domain.
struct Result { RGBA rgba; Expr valid; };

inline void check_valid(bool valid) {
  if (!valid) throw std::domain_error("fade_noise_consumers selected finite F32 domain violation");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

inline void types(const UV &uv) { uv_remap::detail::types(uv); }
inline void f32(const Expr &x) { uv_remap::detail::f32_type(x); }
inline void require(const Sampler &fn) {
  if (!fn) throw std::invalid_argument("fade_noise_consumers requires a sampler");
}

// The whole RGBA is returned; every channel is read by all three sources.
inline RGBA fetch(Stage &s, const Sampler &fn, UV uv) {
  require(fn);
  RGBA c = fn(uv[0], uv[1]);
  uv_remap::detail::types(c);
  for (auto &v : c) v = s.let(v);
  return c;
}

inline Result finish(Stage &s, RGBA rgba) {
  for (auto &v : rgba) v = s.seal(v);
  return {rgba, s.seal(s.valid)};
}
} // namespace detail

// Fade.frag: curve = (-0.87*x + 1.515)*x*x + 0.24, then
// mix(x, curve, u_fade) = x*(1-u_fade) + curve*u_fade, alpha copied unchanged.
// u_fade is documented 0~1; values outside that declared range are rejected
// through valid instead of extrapolating the curve.
inline Result fade(const Sampler &texture, UV uv, Expr amount) {
  detail::types(uv);
  detail::f32(amount);
  detail::Stage s;
  uv = s.inputs(uv);
  Expr a = s.let(amount);
  s.valid = s.valid && (a >= 0.f) && (a <= 1.f);
  RGBA c = detail::fetch(s, texture, uv);
  RGBA out;
  for (int k = 0; k < 3; ++k) {
    Expr x = c[k];
    Expr curve = s.add(s.mul(s.mul(s.add(s.mul(Expr(-.87f), x), Expr(1.515f)), x), x),
                       Expr(.24f));
    out[k] = s.add(s.mul(x, s.sub(1.f, a)), s.mul(curve, a));
  }
  out[3] = c[3]; // alpha is not part of the curve and is not clamped
  return detail::finish(s, out);
}
} // namespace
