#pragma once
#include "uv_remap.h"
#include <stdexcept>

// Exact provided-input bodies of glsl/LensBlur/LB_BlendWidthDepth.frag,
// glsl/LensBlur/LB_ShowMask.frag and glsl/LensBlur/LB_UpdateRadius.frag.
// All samplers, varyings and scalar/vec4 uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::lensblur_mask_consumers {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;

// Read `valid` on the host after device completion. The source fragments have
// no discard and no device-side requirement.
struct Result { RGBA rgba; Expr valid; };

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error("lensblur_mask_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

// All four callback components must be scalar F32. Only components the shader
// reads are let, so an unused channel cannot poison validity.
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing lensblur mask consumer sampler");
  uv = s.inputs(uv);
  RGBA rgba = callback(uv[0], uv[1]);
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

// LB_BlendWidthDepth.frag:
// float depth = texture2D(depth_img, v_texcoordOut).r * 255.0;
// float depth_diff = abs(depth - blend_depth_mid);
// float alpha = clamp((depth_diff - blend_depth_th) * blend_extend_ratio, 0.0, 1.0);
// if (index < 0.5) {
//   float fg_alpha = texture2D(alpha_img, v_texcoordOut).r > 0.0 ? 1.0 : 0.0;
//   alpha = max(alpha, fg_alpha);
// } else {
//   float mask = texture2D(mask_img, v_texcoordOut).r > 0.0 ? 1.0 : 0.0;
//   alpha = max(alpha, mask);
// }
// vec4 blur = texture2D(blur_img, v_texcoordOut);
// vec4 org = texture2D(src_img_org, v_texcoordOut);
// vec4 dst = mix(org, blur, alpha);
// dst = clamp(dst, vec4(0.0), vec4(1.0));
// gl_FragColor = vec4(dst.rgb, org.a);
inline Result lb_blend_width_depth(const Sampler &blur_img,
                                   const Sampler &src_img_org,
                                   const Sampler &depth_img,
                                   const Sampler &alpha_img,
                                   const Sampler &mask_img,
                                   UVExpr uv_out,
                                   Expr index,
                                   Expr blend_depth_mid,
                                   Expr blend_depth_th,
                                   Expr blend_extend_ratio) {
  if (!alpha_img || !mask_img) throw std::invalid_argument("missing LB_BlendWidthDepth branch sampler");
  uv_remap::detail::types(uv_out);
  uv_remap::detail::f32_type(index);
  uv_remap::detail::f32_type(blend_depth_mid);
  uv_remap::detail::f32_type(blend_depth_th);
  uv_remap::detail::f32_type(blend_extend_ratio);

  detail::Stage s;
  uv_out = s.inputs(uv_out);
  Expr idx = s.let(index);
  Expr dm = s.let(blend_depth_mid);
  Expr dt = s.let(blend_depth_th);
  Expr er = s.let(blend_extend_ratio);

  RGBA d_s = detail::sample(s, depth_img, uv_out, 0x1u);
  Expr depth = s.mul(d_s[0], 255.0f);
  Expr depth_diff = s.let(Halide::abs(s.sub(depth, dm)));
  Expr base_alpha = s.let(Halide::clamp(s.mul(s.sub(depth_diff, dt), er), 0.0f, 1.0f));

  Expr use_fg = (idx < 0.5f);
  detail::Stage s_fg;
  RGBA fg_s = detail::sample(s_fg, alpha_img, uv_out, 0x1u);
  Expr fg_a = Halide::select(fg_s[0] > 0.0f, 1.0f, 0.0f);
  Expr alpha_fg = s_fg.let(Halide::max(base_alpha, fg_a));

  detail::Stage s_mk;
  RGBA mk_s = detail::sample(s_mk, mask_img, uv_out, 0x1u);
  Expr mk_a = Halide::select(mk_s[0] > 0.0f, 1.0f, 0.0f);
  Expr alpha_mk = s_mk.let(Halide::max(base_alpha, mk_a));

  s.valid = s.valid && Halide::select(use_fg, s_fg.seal(s_fg.valid), s_mk.seal(s_mk.valid));
  Expr alpha = s.let(Halide::select(use_fg, s_fg.seal(alpha_fg), s_mk.seal(alpha_mk)));

  RGBA blur = detail::sample(s, blur_img, uv_out, 0x7u);
  RGBA org = detail::sample(s, src_img_org, uv_out, 0xfu);
  Expr one_minus_a = s.sub(1.0f, alpha);
  RGBA out;
  for (int k = 0; k < 3; ++k) {
    Expr mixed = s.add(s.mul(org[k], one_minus_a), s.mul(blur[k], alpha));
    out[k] = s.let(Halide::clamp(mixed, 0.0f, 1.0f));
  }
  out[3] = org[3];
  return detail::finish(s, out);
}

// LB_ShowMask.frag:
// vec4 rgba = texture2D(s_texture, v_src_coord);
// vec3 mask = texture2D(s_mask_tex, v_texcoordOut).rgb;
// gl_FragColor = debug_para; // unconditionally overwritten below
// if (type == 3.0) { /* commented out in original */ }
// if (type == 4.0) { mask.rgb = mask.rgb * 2.0; }
// vec3 new_color = mix(rgba.rgb, mask, alpha);
// gl_FragColor = vec4(new_color, rgba.a);
inline Result lb_show_mask(const Sampler &s_texture,
                           const Sampler &s_mask_tex,
                           UVExpr uv_src,
                           UVExpr uv_out,
                           Expr alpha,
                           Expr type,
                           RGBA debug_para = {Expr(0.f), Expr(0.f), Expr(0.f), Expr(0.f)}) {
  uv_remap::detail::types(uv_src);
  uv_remap::detail::types(uv_out);
  uv_remap::detail::f32_type(alpha);
  uv_remap::detail::f32_type(type);
  uv_remap::detail::types(debug_para);

  detail::Stage s;
  RGBA rgba = detail::sample(s, s_texture, uv_src, 0xfu);
  RGBA mask = detail::sample(s, s_mask_tex, uv_out, 0x7u);
  Expr al = s.let(alpha);
  Expr ty = s.let(type);

  Expr is_t4 = (ty == 4.0f);
  detail::Stage s_t4;
  std::array<Expr, 3> m2;
  for (int k = 0; k < 3; ++k) m2[k] = s_t4.mul(mask[k], 2.0f);
  s.valid = s.valid && Halide::select(is_t4, s_t4.seal(s_t4.valid), Halide::cast<bool>(true));

  Expr one_minus_a = s.sub(1.0f, al);
  RGBA out;
  for (int k = 0; k < 3; ++k) {
    Expr mk = s.let(Halide::select(is_t4, s_t4.seal(m2[k]), mask[k]));
    out[k] = s.add(s.mul(rgba[k], one_minus_a), s.mul(mk, al));
  }
  out[3] = rgba[3];
  return detail::finish(s, out);
}

// LB_UpdateRadius.frag:
// float depth = texture2D(s_depth_tex, v_texcoordOut).r;
// vec3 radius = texture2D(s_radius_tex, vec2(depth, 0.5)).gba;
// if (field > 0.0) {
//   float dis = distance(v_texcoordOut, vec2(0.5));
//   dis = clamp(0.7071 - dis, 0.0, 1.0);
//   radius *= 1.0 - field * dis * dis;
// }
// gl_FragColor = vec4(depth, radius);
inline Result lb_update_radius(const Sampler &s_depth_tex,
                               const Sampler &s_radius_tex,
                               UVExpr uv_out,
                               Expr field) {
  uv_remap::detail::types(uv_out);
  uv_remap::detail::f32_type(field);

  detail::Stage s;
  uv_out = s.inputs(uv_out);
  Expr fld = s.let(field);
  RGBA d_s = detail::sample(s, s_depth_tex, uv_out, 0x1u);
  Expr depth = d_s[0];
  RGBA rad_s = detail::sample(s, s_radius_tex, {depth, Expr(0.5f)}, 0xeu);

  Expr pos_fld = (fld > 0.0f);
  detail::Stage s_f;
  Expr dx = s_f.sub(uv_out[0], 0.5f);
  Expr dy = s_f.sub(uv_out[1], 0.5f);
  Expr r2 = s_f.add(s_f.mul(dx, dx), s_f.mul(dy, dy));
  Expr dis0 = s_f.let(Halide::sqrt(Halide::max(r2, 0.0f)));
  Expr dis = s_f.let(Halide::clamp(s_f.sub(0.7071f, dis0), 0.0f, 1.0f));
  Expr scale = s_f.sub(1.0f, s_f.mul(s_f.mul(fld, dis), dis));
  std::array<Expr, 3> scaled;
  for (int k = 0; k < 3; ++k) scaled[k] = s_f.mul(rad_s[k + 1], scale);

  s.valid = s.valid && Halide::select(pos_fld, s_f.seal(s_f.valid), Halide::cast<bool>(true));
  RGBA out;
  out[0] = depth;
  for (int k = 0; k < 3; ++k)
    out[k + 1] = s.let(Halide::select(pos_fld, s_f.seal(scaled[k]), rad_s[k + 1]));
  return detail::finish(s, out);
}
} // namespace pixelmaster::graph::lensblur_mask_consumers
