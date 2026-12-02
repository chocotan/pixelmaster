#pragma once
#include "uv_remap.h"
#include <stdexcept>

// Exact provided-input bodies of glsl/Sharpness/Sharpness.frag (non-FRAMEBUFFER_FETCH
// desktop sampler path), glsl/Light/Threshold.frag and glsl/LensBlur/LBS_Blend.frag.
// All samplers, varyings and scalar uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::sharpness_threshold_consumers {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;

// Read `valid` on the host after device completion. The source fragments have
// no discard and no device-side requirement.
struct Result { RGBA rgba; Expr valid; };

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error("sharpness_threshold_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

// All four callback components must be scalar F32. Only components the shader
// reads are let, so an unused channel cannot poison validity.
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing sharpness/threshold consumer sampler");
  uv = s.inputs(uv);
  RGBA rgba = callback(s.seal(uv[0]), s.seal(uv[1]));
  uv_remap::detail::types(rgba);
  for (int c = 0; c < 4; ++c)
    if (used & (1u << c)) rgba[c] = s.let(rgba[c]);
  return rgba;
}

inline Expr hard_threshold(Stage &s, Expr value, Expr low, Expr high) {
  Expr zero_branch = (value <= low) || (value > high);
  Stage s_el;
  Expr num = s_el.sub(value, low);
  Expr den = s_el.let(Halide::max(s_el.sub(1.0f, low), 1e-6f));
  Expr q = s_el.div(num, den);
  s.valid = s.valid && Halide::select(zero_branch, Halide::cast<bool>(true), s_el.seal(s_el.valid));
  return s.let(Halide::select(zero_branch, 0.0f, s_el.seal(q)));
}

inline Result finish(Stage &s, RGBA rgba) {
  for (auto &v : rgba) v = s.seal(v);
  return {rgba, s.seal(s.valid)};
}
} // namespace detail

// Sharpness.frag (non-FRAMEBUFFER_FETCH sampler path):
// vec4 src_color = texture2D(s_texture, v_texcoord);
// vec4 base_color = texture2D(s_base_texture, v_texcoord);
// vec4 blur_color = texture2D(s_blur_texture, v_texcoord);
// vec3 diff_color = (base_color.rgb - blur_color.rgb);
// vec3 neg_diff = max((-diff_color - u_threshold), 0.0);
// vec3 pos_diff = max((diff_color - u_threshold), 0.0);
// diff_color = pos_diff - neg_diff;
// vec3 res_color = clamp(src_color.rgb + u_factor * diff_color, 0.0, 1.0);
// res_color = mix(src_color.rgb, res_color.rgb, u_alpha);
// gl_FragColor = vec4(res_color, src_color.a);
inline Result sharpness(const Sampler &s_texture,
                        const Sampler &s_base_texture,
                        const Sampler &s_blur_texture,
                        UVExpr uv,
                        Expr u_alpha, Expr u_threshold, Expr u_factor) {
  uv_remap::detail::types(uv);
  uv_remap::detail::f32_type(u_alpha);
  uv_remap::detail::f32_type(u_threshold);
  uv_remap::detail::f32_type(u_factor);
  detail::Stage s;
  uv = s.inputs(uv);
  RGBA src = detail::sample(s, s_texture, uv, 0xfu);
  RGBA base = detail::sample(s, s_base_texture, uv, 0x7u);
  RGBA blur = detail::sample(s, s_blur_texture, uv, 0x7u);
  Expr alpha = s.let(u_alpha);
  Expr thresh = s.let(u_threshold);
  Expr factor = s.let(u_factor);
  Expr one_minus_a = s.sub(1.0f, alpha);

  RGBA out;
  for (int k = 0; k < 3; ++k) {
    Expr diff = s.sub(base[k], blur[k]);
    Expr neg_diff = s.let(Halide::max(s.sub(s.let(-diff), thresh), 0.0f));
    Expr pos_diff = s.let(Halide::max(s.sub(diff, thresh), 0.0f));
    Expr adj_diff = s.sub(pos_diff, neg_diff);
    Expr res = s.let(Halide::clamp(s.add(src[k], s.mul(factor, adj_diff)), 0.0f, 1.0f));
    out[k] = s.add(s.mul(src[k], one_minus_a), s.mul(res, alpha));
  }
  out[3] = src[3];
  return detail::finish(s, out);
}

// Threshold.frag:
// vec4 src_color = texture2D(s_texture, v_texcoord);
// float r = HardThreshold(src_color.r, u_thresholdLow, u_thresholdHigh);
// float g = HardThreshold(src_color.g, u_thresholdLow, u_thresholdHigh);
// float b = HardThreshold(src_color.b, u_thresholdLow, u_thresholdHigh);
// float sumOriginal = max(src_color.r + src_color.g + src_color.b, 1e-6);
// float sumThreshold = r + g + b;
// src_color.rgb *= sumThreshold / sumOriginal;
// gl_FragColor = src_color;
inline Result light_threshold(const Sampler &s_texture,
                              UVExpr uv,
                              Expr u_thresholdLow, Expr u_thresholdHigh) {
  uv_remap::detail::types(uv);
  uv_remap::detail::f32_type(u_thresholdLow);
  uv_remap::detail::f32_type(u_thresholdHigh);
  detail::Stage s;
  RGBA src = detail::sample(s, s_texture, uv, 0xfu);
  Expr low = s.let(u_thresholdLow);
  Expr high = s.let(u_thresholdHigh);
  Expr r = detail::hard_threshold(s, src[0], low, high);
  Expr g = detail::hard_threshold(s, src[1], low, high);
  Expr b = detail::hard_threshold(s, src[2], low, high);
  Expr sum_orig = s.let(Halide::max(s.add(s.add(src[0], src[1]), src[2]), 1e-6f));
  Expr sum_thresh = s.add(s.add(r, g), b);
  Expr scale = s.div(sum_thresh, sum_orig);
  RGBA out;
  for (int k = 0; k < 3; ++k) out[k] = s.mul(src[k], scale);
  out[3] = src[3];
  return detail::finish(s, out);
}

// LBS_Blend.frag:
// vec4 small_rgba = texture2D(s_small_tex, v_texcoordOut);
// vec4 big_rgb = texture2D(s_big_tex, v_texcoordOut);
// float depth = texture2D(s_mask_tex, v_texcoordOut).r;
// float depth_diff = abs(depth - depth_mid);
// float alpha = clamp((depth_diff - depth_th) * extend_ratio, 0.0f, 1.0f);
// vec3 dst_rgb = mix(big_rgb.rgb, small_rgba.rgb, alpha);
// gl_FragColor = vec4(dst_rgb, big_rgb.a);
inline Result lbs_blend(const Sampler &s_small_tex,
                        const Sampler &s_big_tex,
                        const Sampler &s_mask_tex,
                        UVExpr uv,
                        Expr depth_mid, Expr depth_th, Expr extend_ratio) {
  uv_remap::detail::types(uv);
  uv_remap::detail::f32_type(depth_mid);
  uv_remap::detail::f32_type(depth_th);
  uv_remap::detail::f32_type(extend_ratio);
  detail::Stage s;
  uv = s.inputs(uv);
  RGBA small = detail::sample(s, s_small_tex, uv, 0x7u);
  RGBA big = detail::sample(s, s_big_tex, uv, 0xfu);
  RGBA mask = detail::sample(s, s_mask_tex, uv, 0x1u);
  Expr dm = s.let(depth_mid);
  Expr dt = s.let(depth_th);
  Expr er = s.let(extend_ratio);

  Expr depth_diff = s.let(Halide::abs(s.sub(mask[0], dm)));
  Expr alpha = s.let(Halide::clamp(s.mul(s.sub(depth_diff, dt), er), 0.0f, 1.0f));
  Expr one_minus_a = s.sub(1.0f, alpha);
  RGBA out;
  for (int k = 0; k < 3; ++k)
    out[k] = s.add(s.mul(big[k], one_minus_a), s.mul(small[k], alpha));
  out[3] = big[3];
  return detail::finish(s, out);
}
} // namespace pixelmaster::graph::sharpness_threshold_consumers
