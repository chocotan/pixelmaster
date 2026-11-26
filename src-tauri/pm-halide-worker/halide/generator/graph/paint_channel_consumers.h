#pragma once
#include "uv_remap.h"
#include <stdexcept>

// Exact provided-input bodies of glsl/glsl/Paint/PaintBase.frag,
// glsl/glsl/Paint/PatchCopy.frag, glsl/glsl/Paint/SingleChannel.frag,
// glsl/glsl/Paint/SmoothSingleChannel.frag and glsl/LumaToAlpha.frag
// (non-FRAMEBUFFER_FETCH desktop sampler path).
// All samplers, varyings and scalar/int uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::paint_channel_consumers {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;

enum class LimitMode { None = 0, WithAlpha = 1, WithRed = 2 };

// Read `valid` on the host after device completion. The source fragments have
// no discard and no device-side requirement.
struct Result { RGBA rgba; Expr valid; };

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error("paint_channel_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

inline void i32_type(const Expr &x) {
  if (!x.defined() || x.type() != Halide::Int(32))
    throw std::invalid_argument("paint_channel_consumers expects scalar Int32 uniform");
}

inline void validate_limit_mode(LimitMode mode) {
  if (mode != LimitMode::None && mode != LimitMode::WithAlpha && mode != LimitMode::WithRed)
    throw std::invalid_argument("invalid SingleChannel limit area mode");
}

// All four callback components must be scalar F32. Only components the shader
// reads are let, so an unused channel cannot poison validity.
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing paint channel consumer sampler");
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

// PaintBase.frag:
// gl_FragColor = texture2D(s_texture, v_texcoordSrc);
inline Result paint_base(const Sampler &s_texture, UVExpr uv_src) {
  uv_remap::detail::types(uv_src);
  detail::Stage s;
  RGBA src = detail::sample(s, s_texture, uv_src, 0xfu);
  return detail::finish(s, src);
}

// PatchCopy.frag:
// vec4 result = texture2D(s_Texture, v_texcoord);
// gl_FragColor = result;
inline Result patch_copy(const Sampler &s_Texture, UVExpr uv) {
  uv_remap::detail::types(uv);
  detail::Stage s;
  RGBA result = detail::sample(s, s_Texture, uv, 0xfu);
  return detail::finish(s, result);
}

// SingleChannel.frag:
// float mask = texture2D(s_texture, v_texcoordOut).r;
// float alpha = u_alpha;
// #if defined(HasLimitAreaWithAlpha)
// float limitAlpha = texture2D(s_textureLimitArea, v_texcoordSrc).a;
// if (u_reverseLimitArea == 1) { limitAlpha = 1.0 - limitAlpha; }
// alpha = min(alpha, limitAlpha);
// #elif defined(HasLimitAreaWithRed)
// float limitRed = texture2D(s_textureLimitArea, v_texcoordSrc).r;
// if (u_reverseLimitArea == 1) { limitRed = 1.0 - limitRed; }
// alpha = min(alpha, limitRed);
// #endif
// gl_FragColor = vec4(u_opacity * mask * alpha, 0.0, 0.0, 1.0);
inline Result single_channel(const Sampler &s_texture,
                             const Sampler &s_textureLimitArea,
                             UVExpr uv_out, UVExpr uv_src,
                             Expr u_opacity, Expr u_alpha,
                             LimitMode limit_mode = LimitMode::None,
                             Expr u_reverseLimitArea = Expr(0)) {
  detail::validate_limit_mode(limit_mode);
  uv_remap::detail::types(uv_out);
  uv_remap::detail::f32_type(u_opacity);
  uv_remap::detail::f32_type(u_alpha);
  if (limit_mode != LimitMode::None) {
    if (!s_textureLimitArea) throw std::invalid_argument("missing SingleChannel limit area sampler");
    uv_remap::detail::types(uv_src);
    detail::i32_type(u_reverseLimitArea);
  }
  detail::Stage s;
  RGBA src = detail::sample(s, s_texture, uv_out, 0x1u);
  Expr mask = src[0];
  Expr op = s.let(u_opacity);
  Expr alpha = s.let(u_alpha);

  if (limit_mode != LimitMode::None) {
    unsigned ch_bit = (limit_mode == LimitMode::WithAlpha) ? 0x8u : 0x1u;
    int ch_idx = (limit_mode == LimitMode::WithAlpha) ? 3 : 0;
    RGBA lim = detail::sample(s, s_textureLimitArea, uv_src, ch_bit);
    Expr lim_raw = lim[ch_idx];
    Expr rev = (u_reverseLimitArea == 1);
    detail::Stage s_rev;
    Expr inv = s_rev.sub(1.0f, lim_raw);
    s.valid = s.valid && Halide::select(rev, s_rev.seal(s_rev.valid), Halide::cast<bool>(true));
    Expr lim_val = s.let(Halide::select(rev, s_rev.seal(inv), lim_raw));
    alpha = s.let(Halide::min(alpha, lim_val));
  }

  Expr out_r = s.mul(s.mul(op, mask), alpha);
  return detail::finish(s, {out_r, Expr(0.0f), Expr(0.0f), Expr(1.0f)});
}

// SmoothSingleChannel.frag:
// float mask = 1.0;
// float distance = 0.5 - sqrt((v_texcoordOut.x-0.5)*(v_texcoordOut.x-0.5)+(v_texcoordOut.y-0.5)*(v_texcoordOut.y-0.5));
// float emergenceRadius = u_emergenceRadius * 0.5;
// if(emergenceRadius > distance) {
//   mask = smoothstep(0.0, emergenceRadius, distance);
//   mask *= mask;
// }
// gl_FragColor = vec4(mask * u_alpha, 0.0, 0.0, 1.0);
// Valid domain: whenever emergenceRadius > distance, GLSL smoothstep(0.0, emergenceRadius, distance)
// requires emergenceRadius > 0.0; non-positive emergenceRadius in that branch marks valid=false.
inline Result smooth_single_channel(UVExpr uv_out, Expr u_alpha, Expr u_emergenceRadius) {
  uv_remap::detail::types(uv_out);
  uv_remap::detail::f32_type(u_alpha);
  uv_remap::detail::f32_type(u_emergenceRadius);
  detail::Stage s;
  uv_out = s.inputs(uv_out);
  Expr alpha = s.let(u_alpha);
  Expr em_u = s.let(u_emergenceRadius);

  Expr dx = s.sub(uv_out[0], 0.5f);
  Expr dy = s.sub(uv_out[1], 0.5f);
  Expr r2 = s.add(s.mul(dx, dx), s.mul(dy, dy));
  Expr root = s.let(Halide::sqrt(Halide::max(r2, 0.0f)));
  Expr dist = s.sub(0.5f, root);
  Expr em_r = s.mul(em_u, 0.5f);

  Expr cond = (em_r > dist);
  detail::Stage s_em;
  s_em.valid = s_em.valid && (em_r > 0.0f);
  Expr safe_em = Halide::select(em_r > 0.0f, em_r, 1.0f);
  Expr t = s_em.let(Halide::clamp(s_em.div(dist, safe_em), 0.0f, 1.0f));
  Expr ss = s_em.mul(s_em.mul(t, t), s_em.sub(3.0f, s_em.mul(2.0f, t)));
  Expr ss2 = s_em.mul(ss, ss);

  s.valid = s.valid && Halide::select(cond, s_em.seal(s_em.valid), Halide::cast<bool>(true));
  Expr mask = s.let(Halide::select(cond, s_em.seal(ss2), 1.0f));
  Expr out_r = s.mul(mask, alpha);
  return detail::finish(s, {out_r, Expr(0.0f), Expr(0.0f), Expr(1.0f)});
}

// LumaToAlpha.frag (non-FRAMEBUFFER_FETCH sampler path):
// vec4 src_color = texture2D(s_texture, v_texcoord);
// gl_FragColor = vec4(src_color.rgb, dot(src_color.rgb, vec3(0.2989, 0.5870, 0.1140)));
inline Result luma_to_alpha(const Sampler &s_texture, UVExpr uv) {
  uv_remap::detail::types(uv);
  detail::Stage s;
  RGBA src = detail::sample(s, s_texture, uv, 0x7u);
  Expr luma = s.add(s.add(s.mul(src[0], 0.2989f), s.mul(src[1], 0.5870f)), s.mul(src[2], 0.1140f));
  return detail::finish(s, {src[0], src[1], src[2], luma});
}
} // namespace pixelmaster::graph::paint_channel_consumers
