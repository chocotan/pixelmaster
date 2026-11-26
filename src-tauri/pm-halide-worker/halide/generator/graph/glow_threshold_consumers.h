#pragma once
#include "uv_remap.h"
#include <array>
#include <stdexcept>

// Exact provided-input bodies of glsl/LensBlur/LBS_NormalizeAndGammaInv.frag,
// glsl/Light/ThresholdRGBGamma.frag, glsl/Glow/Glow_OutherGlow.frag and
// glsl/Glow/Glow_ShowRange.frag.
// All samplers, varyings and scalar/int/vec4 uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::glow_threshold_consumers {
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
    throw std::domain_error("glow_threshold_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

inline void i32_type(const Expr &x) {
  if (!x.defined() || x.type() != Halide::Int(32))
    throw std::invalid_argument("glow_threshold_consumers expects scalar Int32 uniform");
}

// All four callback components must be scalar F32. Only components the shader
// reads are let, so an unused channel cannot poison validity.
// Coordinates passed to callback are Stage-bound Variables (never sealed).
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing glow/threshold consumer sampler");
  uv = s.inputs(uv);
  RGBA rgba = callback(uv[0], uv[1]);
  uv_remap::detail::types(rgba);
  for (int c = 0; c < 4; ++c)
    if (used & (1u << c)) rgba[c] = s.let(rgba[c]);
  return rgba;
}

// GLSL pow(x, y) is undefined for x < 0 or (x == 0 && y <= 0).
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

inline RGB mix_rgb(Stage &s, const RGB &a, const RGB &b, Expr t) {
  Expr omt = s.sub(1.0f, t);
  return {
      s.add(s.mul(a[0], omt), s.mul(b[0], t)),
      s.add(s.mul(a[1], omt), s.mul(b[1], t)),
      s.add(s.mul(a[2], omt), s.mul(b[2], t))};
}

inline RGB rgb_to_hcv(Stage &s, const RGB &rgb) {
  constexpr float flt_epsilon = 0.001f;
  Expr gb_lt = (rgb[1] < rgb[2]);
  Expr p0 = s.let(Halide::select(gb_lt, rgb[2], rgb[1]));
  Expr p1 = s.let(Halide::select(gb_lt, rgb[1], rgb[2]));
  Expr p2 = s.let(Halide::select(gb_lt, -1.0f, 0.0f));
  Expr p3 = s.let(Halide::select(gb_lt, 0.66666667f, -0.33333333f));
  Expr r_lt = (rgb[0] < p0);
  Expr q0 = s.let(Halide::select(r_lt, p0, rgb[0]));
  Expr q1 = p1;
  Expr q2 = s.let(Halide::select(r_lt, p3, p2));
  Expr q3 = s.let(Halide::select(r_lt, rgb[0], p0));
  Expr c = s.sub(q0, s.let(Halide::min(q3, q1)));
  Expr denom = s.add(s.mul(6.0f, c), flt_epsilon);
  Expr h = s.let(Halide::abs(s.add(s.div(s.sub(q3, q1), denom), q2)));
  return {h, c, q0};
}

inline RGB rgb_to_hsl(Stage &s, const RGB &rgb) {
  constexpr float flt_epsilon = 0.001f;
  RGB hcv = rgb_to_hcv(s, rgb);
  Expr l = s.sub(hcv[2], s.mul(hcv[1], 0.5f));
  Expr abs_l = s.let(Halide::abs(s.sub(s.mul(l, 2.0f), 1.0f)));
  Expr sat = s.div(hcv[1], s.add(s.sub(1.0f, abs_l), flt_epsilon));
  return {hcv[0], sat, l};
}

inline RGB hsl_to_rgb(Stage &s, const RGB &hsl) {
  Expr x = s.mul(hsl[0], 6.0f);
  Expr r0 = s.let(Halide::clamp(s.sub(s.let(Halide::abs(s.sub(x, 3.0f))), 1.0f), 0.0f, 1.0f));
  Expr g0 = s.let(Halide::clamp(s.sub(2.0f, s.let(Halide::abs(s.sub(x, 2.0f)))), 0.0f, 1.0f));
  Expr b0 = s.let(Halide::clamp(s.sub(2.0f, s.let(Halide::abs(s.sub(x, 4.0f)))), 0.0f, 1.0f));
  Expr c = s.mul(s.sub(1.0f, s.let(Halide::abs(s.sub(s.mul(2.0f, hsl[2]), 1.0f)))), hsl[1]);
  return {
      s.let(Halide::clamp(s.add(s.mul(s.sub(r0, 0.5f), c), hsl[2]), 0.0f, 1.0f)),
      s.let(Halide::clamp(s.add(s.mul(s.sub(g0, 0.5f), c), hsl[2]), 0.0f, 1.0f)),
      s.let(Halide::clamp(s.add(s.mul(s.sub(b0, 0.5f), c), hsl[2]), 0.0f, 1.0f))};
}

inline RGB blend3(Stage &s, const RGB &color, Expr pos) {
  Expr is_neg = (pos < 0.0f);
  Expr is_pos = (pos > 0.0f);
  Stage s_neg;
  RGB neg_c = mix_rgb(s_neg, {Expr(0.0f), Expr(0.0f), Expr(0.0f)}, color, s_neg.add(pos, 1.0f));
  Stage s_pos;
  RGB pos_c = mix_rgb(s_pos, color, {Expr(1.0f), Expr(1.0f), Expr(1.0f)}, pos);
  s.valid = s.valid && Halide::select(is_neg, s_neg.seal(s_neg.valid),
                                      Halide::select(is_pos, s_pos.seal(s_pos.valid), Halide::cast<bool>(true)));
  RGB out;
  for (int k = 0; k < 3; ++k)
    out[k] = s.let(Halide::select(is_neg, s_neg.seal(neg_c[k]),
                                  Halide::select(is_pos, s_pos.seal(pos_c[k]), color[k])));
  return out;
}

inline Result finish(Stage &s, RGBA rgba) {
  for (auto &v : rgba) v = s.seal(v);
  return {rgba, s.seal(s.valid)};
}
} // namespace detail

// LBS_NormalizeAndGammaInv.frag:
// vec4 src_rgb = texture2D(s_src_tex, v_texcoordOut);
// vec4 src_rgb_org = texture2D(s_src_org_tex, v_texcoordOut);
// if (src_rgb.a > 0.0) {
//   dst = src_rgb.rgb / src_rgb.a;
//   vec3 idx_i = floor(dst);
//   vec3 idx_x = dst - idx_i;
//   idx_i = idx_i * fLutMaxValue;
//   dst.r = texture2D(s_lut_tex, vec2(idx_x.r, idx_i.r)).r;
//   dst.g = texture2D(s_lut_tex, vec2(idx_x.g, idx_i.g)).g;
//   dst.b = texture2D(s_lut_tex, vec2(idx_x.b, idx_i.b)).b;
// } else { dst = src_rgb_org.rgb; }
// gl_FragColor = vec4(dst, src_rgb_org.a);
inline Result lbs_normalize_and_gamma_inv(const Sampler &s_src_tex,
                                            const Sampler &s_src_org_tex,
                                            const Sampler &s_lut_tex,
                                            UVExpr uv_out,
                                            Expr fLutMaxValue) {
  if (!s_src_tex || !s_src_org_tex || !s_lut_tex)
    throw std::invalid_argument("missing LBS_NormalizeAndGammaInv sampler");
  uv_remap::detail::types(uv_out);
  uv_remap::detail::f32_type(fLutMaxValue);

  detail::Stage s;
  uv_out = s.inputs(uv_out);
  RGBA src_rgb = detail::sample(s, s_src_tex, uv_out, 0x8u);
  RGBA src_org = detail::sample(s, s_src_org_tex, uv_out, 0x8u);
  Expr pos_a = (src_rgb[3] > 0.0f);

  detail::Stage s_pos;
  Expr lut_max = s_pos.let(fLutMaxValue);
  RGB pos_dst;
  for (int k = 0; k < 3; ++k) {
    Expr d = s_pos.div(s_pos.let(src_rgb[k]), src_rgb[3]);
    Expr idx_i = s_pos.let(Halide::floor(d));
    Expr idx_x = s_pos.sub(d, idx_i);
    Expr idx_v = s_pos.mul(idx_i, lut_max);
    RGBA lut_c = detail::sample(s_pos, s_lut_tex, {idx_x, idx_v}, 1u << k);
    pos_dst[k] = lut_c[k];
  }

  detail::Stage s_neg;
  RGB neg_dst{s_neg.let(src_org[0]), s_neg.let(src_org[1]), s_neg.let(src_org[2])};

  s.valid = s.valid && Halide::select(pos_a, s_pos.seal(s_pos.valid), s_neg.seal(s_neg.valid));
  RGBA out;
  for (int k = 0; k < 3; ++k)
    out[k] = s.let(Halide::select(pos_a, s_pos.seal(pos_dst[k]), s_neg.seal(neg_dst[k])));
  out[3] = src_org[3];
  return detail::finish(s, out);
}

// ThresholdRGBGamma.frag:
// vec4 src_color = texture2D(s_texture, v_texcoord);
// for c in r,g,b: if (src_color.c < u_threshold) src_color.c = ((src_color.c / u_threshold) * src_color.c) * u_thresholdSmooth;
// if (u_gamma == 1) src_color = pow(src_color, vec4(u_gammaValue));
// gl_FragColor = src_color;
inline Result threshold_rgb_gamma(const Sampler &s_texture,
                                  UVExpr uv,
                                  Expr u_threshold,
                                  Expr u_thresholdSmooth,
                                  Expr u_gamma,
                                  Expr u_gammaValue) {
  uv_remap::detail::types(uv);
  uv_remap::detail::f32_type(u_threshold);
  uv_remap::detail::f32_type(u_thresholdSmooth);
  detail::i32_type(u_gamma);
  uv_remap::detail::f32_type(u_gammaValue);

  detail::Stage s;
  RGBA src = detail::sample(s, s_texture, uv, 0xfu);
  Expr thresh = s.let(u_threshold);
  Expr smooth = s.let(u_thresholdSmooth);

  RGBA ch;
  for (int k = 0; k < 3; ++k) {
    Expr lt = (src[k] < thresh);
    detail::Stage s_ch;
    Expr res = s_ch.mul(s_ch.mul(s_ch.div(src[k], thresh), src[k]), smooth);
    s.valid = s.valid && Halide::select(lt, s_ch.seal(s_ch.valid), Halide::cast<bool>(true));
    ch[k] = s.let(Halide::select(lt, s_ch.seal(res), src[k]));
  }
  ch[3] = src[3];

  Expr use_gam = (u_gamma == 1);
  detail::Stage s_gam;
  Expr gam_val = s_gam.let(u_gammaValue);
  RGBA gam;
  for (int k = 0; k < 4; ++k)
    gam[k] = detail::pow_f32(s_gam, ch[k], gam_val);

  s.valid = s.valid && Halide::select(use_gam, s_gam.seal(s_gam.valid), Halide::cast<bool>(true));
  RGBA out;
  for (int k = 0; k < 4; ++k)
    out[k] = s.let(Halide::select(use_gam, s_gam.seal(gam[k]), ch[k]));
  return detail::finish(s, out);
}

// Glow_OutherGlow.frag:
// if (is_new < 0.5):
//   outherGlow = pow(src.rgb, threshold);
//   luminosityMask = clamp(dot(src.rgb, vec3(0.298912, 0.586611, 0.114478)), 0.0, 1.0);
//   if (use_mask > 0.5) luminosityMask *= texture2D(user_mask, v_texcoordOut).r;
//   luminosityMask = pow(luminosityMask, threshold);
//   outherGlow = max(outherGlow * luminosityMask - Levels_min, 0.0) * (1.0 / (1.0 - Levels_min));
// else:
//   outherGlow = src.rgb * brightness_ratio;
// gl_FragColor = vec4(outherGlow, 1.0);
inline Result glow_outher_glow(const Sampler &rgb_img,
                               const Sampler &user_mask,
                               UVExpr uv_out,
                               Expr threshold,
                               Expr Levels_min,
                               Expr use_mask,
                               Expr is_new,
                               Expr brightness_ratio) {
  if (!rgb_img || !user_mask)
    throw std::invalid_argument("missing Glow_OutherGlow sampler");
  uv_remap::detail::types(uv_out);
  uv_remap::detail::f32_type(threshold);
  uv_remap::detail::f32_type(Levels_min);
  uv_remap::detail::f32_type(use_mask);
  uv_remap::detail::f32_type(is_new);
  uv_remap::detail::f32_type(brightness_ratio);

  detail::Stage s;
  uv_out = s.inputs(uv_out);
  RGBA src = detail::sample(s, rgb_img, uv_out, 0x7u);
  Expr inew = s.let(is_new);
  Expr is_old = (inew < 0.5f);

  detail::Stage s_old;
  Expr th = s_old.let(threshold);
  Expr lmin = s_old.let(Levels_min);
  Expr umask = s_old.let(use_mask);
  RGB og;
  for (int k = 0; k < 3; ++k) og[k] = detail::pow_f32(s_old, src[k], th);
  Expr gray0 = s_old.add(
      s_old.add(s_old.mul(src[0], 0.298912f), s_old.mul(src[1], 0.586611f)),
      s_old.mul(src[2], 0.114478f));
  Expr gray = s_old.let(Halide::clamp(gray0, 0.0f, 1.0f));
  Expr cond_um = (umask > 0.5f);
  detail::Stage s_um;
  RGBA um_samp = detail::sample(s_um, user_mask, uv_out, 0x1u);
  Expr lum_um = s_um.mul(gray, um_samp[0]);
  s_old.valid = s_old.valid && Halide::select(cond_um, s_um.seal(s_um.valid), Halide::cast<bool>(true));
  Expr lum = s_old.let(Halide::select(cond_um, s_um.seal(lum_um), gray));
  lum = detail::pow_f32(s_old, lum, th);
  Expr scale = s_old.div(1.0f, s_old.sub(1.0f, lmin));
  RGB old_out;
  for (int k = 0; k < 3; ++k) {
    Expr prod = s_old.mul(og[k], lum);
    Expr tmp = s_old.let(Halide::max(s_old.sub(prod, lmin), 0.0f));
    old_out[k] = s_old.mul(tmp, scale);
  }

  detail::Stage s_new;
  Expr br = s_new.let(brightness_ratio);
  RGB new_out{s_new.mul(src[0], br), s_new.mul(src[1], br), s_new.mul(src[2], br)};

  s.valid = s.valid && Halide::select(is_old, s_old.seal(s_old.valid), s_new.seal(s_new.valid));
  RGBA out;
  for (int k = 0; k < 3; ++k)
    out[k] = s.let(Halide::select(is_old, s_old.seal(old_out[k]), s_new.seal(new_out[k])));
  out[3] = Expr(1.0f);
  return detail::finish(s, out);
}

// Glow_ShowRange.frag:
// vec4 src_color = texture2D(rgb_img, v_texcoordOut);
// if (adjust.a <= 0.5) src_color.rgb = HueSaturation(src_color.rgb);
// else src_color.rgb = HueSaturationWithColorized(src_color.rgb);
// gl_FragColor = src_color;
inline Result glow_show_range(const Sampler &rgb_img,
                              UVExpr uv_out,
                              RGBA adjust) {
  uv_remap::detail::types(uv_out);
  uv_remap::detail::types(adjust);

  detail::Stage s;
  RGBA src = detail::sample(s, rgb_img, uv_out, 0xfu);
  RGBA adj = s.inputs(adjust);
  RGB color{src[0], src[1], src[2]};
  Expr is_hs = (adj[3] <= 0.5f);

  // Branch 1: HueSaturation
  detail::Stage s_hs;
  Expr delta_H = s_hs.div(adj[0], 360.0f);
  Expr delta_S = s_hs.div(adj[1], 100.0f);
  Expr delta_L = s_hs.div(adj[2], 100.0f);
  Expr dl_pos = (delta_L > 0.0f);
  detail::Stage s_dl_pos;
  RGB rgb_dl_pos;
  Expr omt_dl = s_dl_pos.sub(1.0f, delta_L);
  for (int k = 0; k < 3; ++k)
    rgb_dl_pos[k] = s_dl_pos.sub(1.0f, s_dl_pos.mul(s_dl_pos.sub(1.0f, color[k]), omt_dl));
  detail::Stage s_dl_neg;
  RGB rgb_dl_neg;
  Expr gray_neg = s_dl_neg.add(1.0f, delta_L);
  for (int k = 0; k < 3; ++k)
    rgb_dl_neg[k] = s_dl_neg.mul(color[k], gray_neg);
  s_hs.valid = s_hs.valid && Halide::select(dl_pos, s_dl_pos.seal(s_dl_pos.valid), s_dl_neg.seal(s_dl_neg.valid));
  RGB new_rgb;
  for (int k = 0; k < 3; ++k)
    new_rgb[k] = s_hs.let(Halide::select(dl_pos, s_dl_pos.seal(rgb_dl_pos[k]), s_dl_neg.seal(rgb_dl_neg[k])));

  RGB hsl_hs = detail::rgb_to_hsl(s_hs, new_rgb);
  Expr h_hs = s_hs.add(hsl_hs[0], delta_H);
  h_hs = s_hs.let(Halide::select(h_hs > 1.0f, s_hs.sub(h_hs, 1.0f), h_hs));
  h_hs = s_hs.let(Halide::select(h_hs < 0.0f, s_hs.add(h_hs, 1.0f), h_hs));

  Expr ds_nonneg = (delta_S >= 0.0f);
  detail::Stage s_ds_pos;
  Expr sat_pos = s_ds_pos.div(hsl_hs[1], s_ds_pos.sub(1.0f, delta_S));
  detail::Stage s_ds_neg;
  Expr sat_neg = s_ds_neg.mul(hsl_hs[1], s_ds_neg.add(1.0f, delta_S));
  s_hs.valid = s_hs.valid && Halide::select(ds_nonneg, s_ds_pos.seal(s_ds_pos.valid), s_ds_neg.seal(s_ds_neg.valid));
  Expr sat_hs = s_hs.let(Halide::select(ds_nonneg, s_ds_pos.seal(sat_pos), s_ds_neg.seal(sat_neg)));
  sat_hs = s_hs.let(Halide::min(Halide::max(sat_hs, 0.0f), 1.0f));
  RGB hs_out = detail::hsl_to_rgb(s_hs, {h_hs, sat_hs, hsl_hs[2]});

  // Branch 2: HueSaturationWithColorized
  detail::Stage s_col;
  RGB hsl_c = detail::rgb_to_hsl(s_col, color);
  Expr hue_c = s_col.div(adj[0], 360.0f);
  RGB hue_rgb = detail::hsl_to_rgb(s_col, {hue_c, Expr(1.0f), Expr(0.5f)});
  Expr alpha = s_col.div(adj[1], 100.0f);
  RGB mixed_rgb = detail::mix_rgb(s_col, {Expr(0.5f), Expr(0.5f), Expr(0.5f)}, hue_rgb, alpha);
  Expr factor = s_col.div(adj[2], 100.0f);
  Expr f_le_m1 = (factor <= -1.0f);
  Expr f_ge_p1 = (factor >= 1.0f);
  Expr f_ge_0 = (factor >= 0.0f);

  detail::Stage s_fpos;
  Expr fp = s_fpos.add(s_fpos.mul(s_fpos.mul(2.0f, s_fpos.sub(1.0f, factor)), s_fpos.sub(hsl_c[2], 1.0f)), 1.0f);
  RGB c_fpos = detail::blend3(s_fpos, mixed_rgb, fp);

  detail::Stage s_fneg;
  Expr fn = s_fneg.sub(s_fneg.mul(s_fneg.mul(2.0f, s_fneg.add(1.0f, factor)), hsl_c[2]), 1.0f);
  RGB c_fneg = detail::blend3(s_fneg, mixed_rgb, fn);

  s_col.valid = s_col.valid && Halide::select(
      f_le_m1 || f_ge_p1, Halide::cast<bool>(true),
      Halide::select(f_ge_0, s_fpos.seal(s_fpos.valid), s_fneg.seal(s_fneg.valid)));
  RGB col_out;
  for (int k = 0; k < 3; ++k) {
    Expr mid = Halide::select(f_ge_0, s_fpos.seal(c_fpos[k]), s_fneg.seal(c_fneg[k]));
    col_out[k] = s_col.let(Halide::select(f_le_m1, 0.0f, Halide::select(f_ge_p1, 1.0f, mid)));
  }

  s.valid = s.valid && Halide::select(is_hs, s_hs.seal(s_hs.valid), s_col.seal(s_col.valid));
  RGBA out;
  for (int k = 0; k < 3; ++k)
    out[k] = s.let(Halide::select(is_hs, s_hs.seal(hs_out[k]), s_col.seal(col_out[k])));
  out[3] = src[3];
  return detail::finish(s, out);
}
} // namespace pixelmaster::graph::glow_threshold_consumers
