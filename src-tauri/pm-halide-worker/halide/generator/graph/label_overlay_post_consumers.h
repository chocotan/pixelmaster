#pragma once
#include "uv_remap.h"
#include <array>
#include <stdexcept>

// Exact provided-input bodies of glsl/Label/SingleLabel.frag,
// glsl/MultiColor.frag, glsl/OverLay/BasicTextureMapping.frag and
// glsl/glsl/PixCook/BgShadowRetainPostProcess.frag.
// All samplers, varyings and scalar/int/vec4 uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::label_overlay_post_consumers {
using Halide::Expr;
using RGB = std::array<Expr, 3>;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;

// Read `valid` on the host after device completion. The source fragments have
// no discard and no device-side requirement.
struct Result { RGBA rgba; Expr valid; };

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error("label_overlay_post_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

inline void i32_type(const Expr &x) {
  if (!x.defined() || x.type() != Halide::Int(32))
    throw std::invalid_argument("label_overlay_post_consumers expects scalar Int32 uniform");
}

// All four callback components must be scalar F32. Only components the shader
// reads are let, so an unused channel cannot poison validity.
// Coordinates passed to callback are Stage-bound Variables (never sealed).
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing label/overlay/post consumer sampler");
  uv = s.inputs(uv);
  RGBA rgba = callback(uv[0], uv[1]);
  uv_remap::detail::types(rgba);
  for (int c = 0; c < 4; ++c)
    if (used & (1u << c)) rgba[c] = s.let(rgba[c]);
  return rgba;
}

inline Expr pow_f32(Stage &s, Expr base, Expr exp) {
  base = s.let(base);
  exp = s.let(exp);
  Expr ok = (base > 0.0f) || (base == 0.0f && exp > 0.0f);
  s.valid = s.valid && ok;
  Expr safe_base = Halide::select(base > 0.0f, base, 1.0f);
  Expr safe_exp = Halide::select(ok, exp, 1.0f);
  Expr p = s.let(Halide::pow(safe_base, safe_exp));
  return s.let(Halide::select(base == 0.0f && exp > 0.0f, 0.0f, p));
}

inline Expr mix_f32(Stage &s, Expr a, Expr b, Expr t) {
  return s.add(s.mul(a, s.sub(1.0f, t)), s.mul(b, t));
}

inline Expr rand_noise(Stage &s, Expr uvx, Expr uvy, float scale) {
  constexpr float kNoiseScale = 0.00391f * 4.0f;
  Expr cx = s.mul(uvx, Expr(scale));
  Expr cy = s.mul(uvy, Expr(scale));
  Expr d = s.add(s.mul(cx, 12.9898f), s.mul(cy, 78.233f));
  Expr v = s.mul(s.let(Halide::sin(d)), 43758.5453f);
  Expr fr = s.sub(v, s.let(Halide::floor(v)));
  return s.sub(s.mul(fr, kNoiseScale), kNoiseScale * 0.5f);
}

inline RGBA cacl_rgba(Stage &s, const RGB &effect_rgb, const RGB &shadow_rgb,
                      Expr mask_alpha, Expr shadow_alpha) {
  Expr one_minus_ma = s.sub(1.0f, mask_alpha);
  Expr one_minus_sa = s.sub(1.0f, shadow_alpha);
  Expr second = s.sub(1.0f, s.mul(one_minus_ma, one_minus_sa));
  RGBA out;
  for (int k = 0; k < 3; ++k) {
    Expr first = s.add(s.mul(mask_alpha, effect_rgb[k]),
                       s.mul(s.mul(shadow_alpha, shadow_rgb[k]), one_minus_ma));
    out[k] = s.div(first, second);
  }
  out[3] = second;
  return out;
}

inline Result finish(Stage &s, RGBA rgba) {
  for (auto &v : rgba) v = s.seal(v);
  return {rgba, s.seal(s.valid)};
}
} // namespace detail

// SingleLabel.frag: gl_FragColor = u_color;
inline Result single_label(RGBA u_color) {
  uv_remap::detail::types(u_color);
  detail::Stage s;
  return detail::finish(s, s.inputs(u_color));
}

// MultiColor.frag: gl_FragColor = vec4(v_color.rgb, 1.0);
inline Result multi_color(RGB v_color) {
  uv_remap::detail::types(v_color);
  detail::Stage s;
  RGB c = s.inputs(v_color);
  return detail::finish(s, {c[0], c[1], c[2], Expr(1.0f)});
}

// BasicTextureMapping.frag: gl_FragColor = texture2D(s_material_texture, v_material_texcoord_out);
inline Result basic_texture_mapping(const Sampler &s_material_texture, UVExpr uv_mat) {
  uv_remap::detail::types(uv_mat);
  detail::Stage s;
  return detail::finish(s, detail::sample(s, s_material_texture, uv_mat, 0xfu));
}
} // namespace pixelmaster::graph::label_overlay_post_consumers
