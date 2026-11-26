#pragma once
#include "uv_remap.h"
#include <stdexcept>

// Exact provided-input bodies of glsl/Glow/Glow_Exposure.frag,
// glsl/Glow/Glow_LayerMerge.frag and glsl/Glow/Glow_OffsetBlur.frag.
// All samplers, one v_texcoordOut varying and scalar/vec2 uniforms are
// caller-supplied. No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::glow_consumers {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;

// Read `valid` on the host after device completion. The source fragments have
// no discard and no device-side requirement.
struct Result { RGBA rgba; Expr valid; };

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error("glow_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

// All four callback components must be scalar F32. Only components the shader
// reads are let, so an unused channel cannot poison validity.
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing glow consumer sampler");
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

// Glow_Exposure.frag: color = texture2D(rgb_img, v_texcoordOut).rgb;
// color = color * brightness_ratio; color = min(color, vec3(1.0));
// gl_FragColor = vec4(color, 1.0). Only RGB of rgb_img is read; alpha is 1.0.
inline Result exposure(const Sampler &rgb_img, UVExpr uv, Expr brightness_ratio) {
  uv_remap::detail::types(uv);
  uv_remap::detail::f32_type(brightness_ratio);
  detail::Stage s;
  uv = s.inputs(uv);
  Expr br = s.let(brightness_ratio);
  RGBA src = detail::sample(s, rgb_img, uv, 0x7u);
  RGBA out;
  for (int k = 0; k < 3; ++k) {
    Expr scaled = s.mul(src[k], br);
    out[k] = s.let(Halide::min(scaled, 1.0f));
  }
  out[3] = 1.0f;
  return detail::finish(s, out);
}

// Glow_LayerMerge.frag: small_color = texture2D(small_img, v_texcoordOut);
// big_color = texture2D(big_img, v_texcoordOut);
// dst_color = vec3(1.0) - (vec3(1.0) - big_color.rgb) * (vec3(1.0) - small_color.rgb);
// gl_FragColor = vec4(dst_color, big_color.a).
inline Result layer_merge(const Sampler &small_img, const Sampler &big_img, UVExpr uv) {
  uv_remap::detail::types(uv);
  detail::Stage s;
  uv = s.inputs(uv);
  RGBA small_c = detail::sample(s, small_img, uv, 0x7u);
  RGBA big_c = detail::sample(s, big_img, uv, 0xfu);
  RGBA out;
  for (int k = 0; k < 3; ++k) {
    Expr inv_base = s.sub(1.0f, big_c[k]);
    Expr inv_over = s.sub(1.0f, small_c[k]);
    out[k] = s.sub(1.0f, s.mul(inv_base, inv_over));
  }
  out[3] = big_c[3];
  return detail::finish(s, out);
}

// Glow_OffsetBlur.frag: r = color_img(uv + offset_r).r,
// g = color_img(uv + offset_g).g, b = color_img(uv + offset_b).b,
// gl_FragColor = vec4(r, g, b, 1.0).
inline Result offset_blur(const Sampler &color_img, UVExpr uv,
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
  RGBA red = detail::sample(s, color_img, uv_r, 1u << 0);
  RGBA green = detail::sample(s, color_img, uv_g, 1u << 1);
  RGBA blue = detail::sample(s, color_img, uv_b, 1u << 2);
  return detail::finish(s, {red[0], green[1], blue[2], 1.0f});
}
} // namespace pixelmaster::graph::glow_consumers
