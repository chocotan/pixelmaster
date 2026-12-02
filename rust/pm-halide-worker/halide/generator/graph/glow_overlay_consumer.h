#pragma once
#include "uv_remap.h"
#include <array>
#include <stdexcept>

// Exact provided-input body of glsl/Light/GlowOverlay.frag.
// All samplers, one v_texcoord varying and the vec3 u_glowColor uniform are
// caller-supplied. No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::glow_overlay_consumer {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;
using Vec3 = std::array<Expr, 3>;

// Read `valid` on the host after device completion. The source fragment has
// no discard and no device-side requirement.
struct Result { RGBA rgba; Expr valid; };

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error("glow_overlay_consumer selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

// All four callback components must be scalar F32. Only components the shader
// reads are let, so an unused channel cannot poison validity.
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing glow overlay sampler");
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

// GlowOverlay.frag:
// src_color = texture2D(s_texture, v_texcoord);
// glow_color = texture2D(s_glowtexture, v_texcoord);
// glow_color.rgb *= u_glowColor;
// blended = (src_color + glow_color - src_color * glow_color).rgb;
// gl_FragColor = vec4(clamp(blended, 0.0, 1.0), src_color.a).
inline Result glow_overlay(const Sampler &s_texture, const Sampler &s_glowtexture,
                           UVExpr uv, Vec3 glow_color) {
  uv_remap::detail::types(uv);
  for (int k = 0; k < 3; ++k) uv_remap::detail::f32_type(glow_color[k]);
  detail::Stage s;
  uv = s.inputs(uv);
  Vec3 gc{s.let(glow_color[0]), s.let(glow_color[1]), s.let(glow_color[2])};
  RGBA src = detail::sample(s, s_texture, uv, 0xfu);
  RGBA glow = detail::sample(s, s_glowtexture, uv, 0x7u);
  RGBA out;
  for (int k = 0; k < 3; ++k) {
    Expr g = s.mul(glow[k], gc[k]);
    Expr sum = s.add(src[k], g);
    Expr prod = s.mul(src[k], g);
    Expr blend = s.sub(sum, prod);
    out[k] = s.let(Halide::clamp(blend, 0.0f, 1.0f));
  }
  out[3] = src[3];
  return detail::finish(s, out);
}
} // namespace pixelmaster::graph::glow_overlay_consumer
