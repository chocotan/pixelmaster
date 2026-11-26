#pragma once
#include "uv_remap.h"
#include <array>
#include <stdexcept>

// Exact provided-input bodies of glsl/Glow/Glow_BlurSigma.frag,
// glsl/Glow/Glow_Gamma.frag, glsl/Glow/Glow_GammaInv.frag and
// glsl/Glow/Glow_RadialBlur.frag.
// All samplers, varyings and scalar/int/vec uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::glow_blur_consumers {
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
    throw std::domain_error("glow_blur_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

// All four callback components must be scalar F32. Only components the shader
// reads are let, so an unused channel cannot poison validity.
// Coordinates passed to callback are Stage-bound Variables (never sealed).
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing glow/blur consumer sampler");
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

inline RGB hue_saturation_colorized(Stage &s, const RGB &color, const std::array<Expr, 3> &adj_rgb) {
  RGB hsl = rgb_to_hsl(s, color);
  Expr hue = s.div(adj_rgb[0], 360.0f);
  RGB hue_rgb = hsl_to_rgb(s, {hue, Expr(1.0f), Expr(0.5f)});
  Expr alpha = s.div(adj_rgb[1], 100.0f);
  RGB mixed_rgb = mix_rgb(s, {Expr(0.5f), Expr(0.5f), Expr(0.5f)}, hue_rgb, alpha);
  Expr factor = s.div(adj_rgb[2], 100.0f);
  Expr f_le_m1 = (factor <= -1.0f);
  Expr f_ge_p1 = (factor >= 1.0f);
  Expr f_ge_0 = (factor >= 0.0f);

  Stage s_fpos;
  Expr fp = s_fpos.add(s_fpos.mul(s_fpos.mul(2.0f, s_fpos.sub(1.0f, factor)), s_fpos.sub(hsl[2], 1.0f)), 1.0f);
  RGB c_fpos = blend3(s_fpos, mixed_rgb, fp);

  Stage s_fneg;
  Expr fn = s_fneg.sub(s_fneg.mul(s_fneg.mul(2.0f, s_fneg.add(1.0f, factor)), hsl[2]), 1.0f);
  RGB c_fneg = blend3(s_fneg, mixed_rgb, fn);

  s.valid = s.valid && Halide::select(
      f_le_m1 || f_ge_p1, Halide::cast<bool>(true),
      Halide::select(f_ge_0, s_fpos.seal(s_fpos.valid), s_fneg.seal(s_fneg.valid)));
  RGB out;
  for (int k = 0; k < 3; ++k) {
    Expr mid = Halide::select(f_ge_0, s_fpos.seal(c_fpos[k]), s_fneg.seal(c_fneg[k]));
    out[k] = s.let(Halide::select(f_le_m1, 0.0f, Halide::select(f_ge_p1, 1.0f, mid)));
  }
  return out;
}

inline Expr acr3_lookup(Stage &s, const Sampler &lut, Expr y, int channel) {
  Expr le0 = (y <= 0.0f);
  Expr ge1 = (y >= 1.0f);
  Stage s_mid;
  Expr idx = s_mid.let(Halide::floor(s_mid.mul(y, 65535.0f)));
  Expr row = s_mid.let(Halide::floor(s_mid.div(idx, 256.0f)));
  Expr col = s_mid.sub(idx, s_mid.mul(256.0f, Halide::floor(s_mid.div(idx, 256.0f))));
  Expr tx = s_mid.div(s_mid.add(col, 0.5f), 256.0f);
  Expr ty = s_mid.div(s_mid.add(row, 0.5f), 256.0f);
  RGBA t = sample(s_mid, lut, {tx, ty}, 1u << channel);
  s.valid = s.valid && Halide::select(le0 || ge1, Halide::cast<bool>(true), s_mid.seal(s_mid.valid));
  return s.let(Halide::select(le0, 0.0f, Halide::select(ge1, 1.0f, s_mid.seal(t[channel]))));
}

inline RGB rgb_tone_lut(Stage &s, const Sampler &lut, const RGB &in, int channel) {
  Expr r = in[0], g = in[1], b = in[2];
  auto interp = [&](Stage &st, int i_lg, int i_md, int i_sm) -> RGB {
    Expr lg = in[i_lg], md = in[i_md], sm = in[i_sm];
    Expr dst_lg = acr3_lookup(st, lut, lg, channel);
    Expr dst_sm = acr3_lookup(st, lut, sm, channel);
    Expr frac = st.div(st.mul(st.sub(dst_lg, dst_sm), st.sub(md, sm)), st.sub(lg, sm));
    Expr dst_md = st.add(dst_sm, frac);
    RGB out;
    out[i_lg] = dst_lg;
    out[i_md] = dst_md;
    out[i_sm] = dst_sm;
    return out;
  };

  Expr r_ge_g = (r >= g);
  Expr g_gt_b = (g > b);
  Expr b_gt_r = (b > r);
  Expr b_gt_g = (b > g);
  Expr r_ge_b = (r >= b);

  Stage s1; RGB c1 = interp(s1, 0, 1, 2); // r >= g > b
  Stage s2; RGB c2 = interp(s2, 2, 0, 1); // b > r >= g
  Stage s3; RGB c3 = interp(s3, 0, 2, 1); // r >= b > g
  Stage s4; Expr d4 = acr3_lookup(s4, lut, r, channel); RGB c4{d4, d4, d4}; // r == g == b
  Stage s5; RGB c5 = interp(s5, 1, 0, 2); // g > r >= b
  Stage s6; RGB c6 = interp(s6, 2, 1, 0); // b > g > r
  Stage s7; RGB c7 = interp(s7, 1, 2, 0); // g >= b > r

  Expr v_rge = Halide::select(g_gt_b, s1.seal(s1.valid),
               Halide::select(b_gt_r, s2.seal(s2.valid),
               Halide::select(b_gt_g, s3.seal(s3.valid), s4.seal(s4.valid))));
  Expr v_rlt = Halide::select(r_ge_b, s5.seal(s5.valid),
               Halide::select(b_gt_g, s6.seal(s6.valid), s7.seal(s7.valid)));
  s.valid = s.valid && Halide::select(r_ge_g, v_rge, v_rlt);

  RGB out;
  for (int k = 0; k < 3; ++k) {
    Expr o_rge = Halide::select(g_gt_b, s1.seal(c1[k]),
                 Halide::select(b_gt_r, s2.seal(c2[k]),
                 Halide::select(b_gt_g, s3.seal(c3[k]), s4.seal(c4[k]))));
    Expr o_rlt = Halide::select(r_ge_b, s5.seal(c5[k]),
                 Halide::select(b_gt_g, s6.seal(c6[k]), s7.seal(c7[k])));
    out[k] = s.let(Halide::select(r_ge_g, o_rge, o_rlt));
  }
  return out;
}

inline Expr srgb_to_linear(Stage &s, Expr srgb) {
  Expr low = (srgb <= 0.04045f);
  Stage s_low;
  Expr r_low = s_low.div(srgb, 12.92f);
  Stage s_hi;
  Expr r_hi = pow_f32(s_hi, s_hi.div(s_hi.add(srgb, 0.055f), 1.055f), Expr(2.4f));
  s.valid = s.valid && Halide::select(low, s_low.seal(s_low.valid), s_hi.seal(s_hi.valid));
  return s.let(Halide::select(low, s_low.seal(r_low), s_hi.seal(r_hi)));
}

inline Expr linear_to_srgb(Stage &s, Expr linear) {
  Expr low = (linear <= 0.0031308f);
  Stage s_low;
  Expr r_low = s_low.mul(linear, 12.92f);
  Stage s_hi;
  Expr r_hi = s_hi.sub(s_hi.mul(1.055f, pow_f32(s_hi, linear, s_hi.div(1.0f, 2.4f))), 0.055f);
  s.valid = s.valid && Halide::select(low, s_low.seal(s_low.valid), s_hi.seal(s_hi.valid));
  return s.let(Halide::select(low, s_low.seal(r_low), s_hi.seal(r_hi)));
}

// Column-major mat3 * vec3 matching GLSL: m[col][row].
inline RGB mat3_mul(Stage &s, const std::array<float, 9> &m, const RGB &v) {
  return {
      s.add(s.add(s.mul(Expr(m[0]), v[0]), s.mul(Expr(m[3]), v[1])), s.mul(Expr(m[6]), v[2])),
      s.add(s.add(s.mul(Expr(m[1]), v[0]), s.mul(Expr(m[4]), v[1])), s.mul(Expr(m[7]), v[2])),
      s.add(s.add(s.mul(Expr(m[2]), v[0]), s.mul(Expr(m[5]), v[1])), s.mul(Expr(m[8]), v[2]))};
}

inline Result finish(Stage &s, RGBA rgba) {
  for (auto &v : rgba) v = s.seal(v);
  return {rgba, s.seal(s.valid)};
}
} // namespace detail

// Glow_BlurSigma.frag:
// 1D symmetric Gaussian blur over i = 1..u_sample (with u_sample in [0, 12]),
// optional HueSaturationWithColorized when adjust.a > 0.5, scaled by
// intensity_ratio, preserving src_color.a bit-exactly.
inline Result glow_blur_sigma(const Sampler &s_texture,
                              UVExpr uv,
                              int u_sample,
                              Expr u_sigma,
                              UVExpr u_step,
                              RGBA adjust,
                              Expr intensity_ratio) {
  if (u_sample < 0 || u_sample > 12)
    throw std::invalid_argument("glow_blur_sigma requires u_sample in [0, 12]");
  uv_remap::detail::types(uv);
  uv_remap::detail::f32_type(u_sigma);
  uv_remap::detail::types(u_step);
  uv_remap::detail::types(adjust);
  uv_remap::detail::f32_type(intensity_ratio);

  detail::Stage s;
  uv = s.inputs(uv);
  Expr sigma = s.let(u_sigma);
  UVExpr step = s.inputs(u_step);
  Expr adj_a = s.let(adjust[3]);
  Expr ratio = s.let(intensity_ratio);

  RGBA src_color = detail::sample(s, s_texture, uv, 0xfu);
  Expr weight_sum = Expr(1.0f);
  RGB blur{src_color[0], src_color[1], src_color[2]};

  for (int i = 1; i <= u_sample; ++i) {
    float i_f = static_cast<float>(i);
    Expr weight = s.let(Halide::exp(s.mul(Expr(i_f * i_f), sigma)));
    Expr ox = s.mul(step[0], Expr(i_f));
    Expr oy = s.mul(step[1], Expr(i_f));
    RGBA neg_tap = detail::sample(s, s_texture, {s.sub(uv[0], ox), s.sub(uv[1], oy)}, 0x7u);
    RGBA pos_tap = detail::sample(s, s_texture, {s.add(uv[0], ox), s.add(uv[1], oy)}, 0x7u);
    for (int k = 0; k < 3; ++k) {
      blur[k] = s.add(blur[k], s.mul(neg_tap[k], weight));
      blur[k] = s.add(blur[k], s.mul(pos_tap[k], weight));
    }
    weight_sum = s.add(weight_sum, s.mul(2.0f, weight));
  }
  for (int k = 0; k < 3; ++k) blur[k] = s.div(blur[k], weight_sum);

  Expr do_col = (adj_a > 0.5f);
  detail::Stage s_col;
  RGB col_rgb = detail::hue_saturation_colorized(
      s_col, blur, {s_col.let(adjust[0]), s_col.let(adjust[1]), s_col.let(adjust[2])});
  s.valid = s.valid && Halide::select(do_col, s_col.seal(s_col.valid), Halide::cast<bool>(true));

  RGBA out;
  for (int k = 0; k < 3; ++k) {
    Expr rgb_k = s.let(Halide::select(do_col, s_col.seal(col_rgb[k]), blur[k]));
    out[k] = s.mul(rgb_k, ratio);
  }
  out[3] = src_color[3];
  return detail::finish(s, out);
}

// Glow_Gamma.frag:
// sRGB_to_Linear -> sRGB_to_ProPhoto mat3 -> RGBToneLUT(ACR3_Inverse .r), alpha = 1.0.
inline Result glow_gamma(const Sampler &rgb_img,
                         const Sampler &acr3_lut,
                         UVExpr uv_out) {
  if (!acr3_lut) throw std::invalid_argument("missing Glow_Gamma acr3_lut sampler");
  uv_remap::detail::types(uv_out);

  detail::Stage s;
  RGBA src = detail::sample(s, rgb_img, uv_out, 0x7u);
  RGB lin{
      detail::srgb_to_linear(s, src[0]),
      detail::srgb_to_linear(s, src[1]),
      detail::srgb_to_linear(s, src[2])};

  constexpr std::array<float, 9> kSRGBToProPhoto{
      0.5290189743f, 0.0982636809f, 0.0168586187f,
      0.3302165866f, 0.8732445240f, 0.1177721843f,
      0.1407644302f, 0.0284917951f, 0.8653692007f};
  RGB pro = detail::mat3_mul(s, kSRGBToProPhoto, lin);
  RGB dst = detail::rgb_tone_lut(s, acr3_lut, pro, 0);
  return detail::finish(s, {dst[0], dst[1], dst[2], Expr(1.0f)});
}

// Glow_GammaInv.frag:
// RGBToneLUT_Forward(ACR3_Forward .g) -> ProPhoto_to_sRGB mat3 -> clamp[0,1]
// -> Linear_to_sRGB, preserving src_color.a bit-exactly.
inline Result glow_gamma_inv(const Sampler &rgb_img,
                             const Sampler &acr3_lut_forward,
                             UVExpr uv_out) {
  if (!acr3_lut_forward) throw std::invalid_argument("missing Glow_GammaInv acr3_lut_forward sampler");
  uv_remap::detail::types(uv_out);

  detail::Stage s;
  RGBA src = detail::sample(s, rgb_img, uv_out, 0xfu);
  RGB acr = detail::rgb_tone_lut(s, acr3_lut_forward, {src[0], src[1], src[2]}, 1);

  constexpr std::array<float, 9> kProPhotoToSRGB{
      2.0342894558905487f, -0.22892475329199691f, -0.0084694439045312001f,
      -0.72730814868845073f, 1.2317165835073633f, -0.15332600054865642f,
      -0.30698130720209871f, -0.0027918302153664733f, 1.1617954444531875f};
  RGB lin_srgb = detail::mat3_mul(s, kProPhotoToSRGB, acr);
  for (int k = 0; k < 3; ++k)
    lin_srgb[k] = s.let(Halide::clamp(lin_srgb[k], 0.0f, 1.0f));

  return detail::finish(s, {
      detail::linear_to_srgb(s, lin_srgb[0]),
      detail::linear_to_srgb(s, lin_srgb[1]),
      detail::linear_to_srgb(s, lin_srgb[2]),
      src[3]});
}

// Glow_RadialBlur.frag:
// Radial blur with num_samples in [1, 16]; normalize(v_texcoord - 0.5) marks
// valid=false at (0.5, 0.5); output alpha is 1.0.
inline Result glow_radial_blur(const Sampler &s_texture,
                               UVExpr uv,
                               Expr degree,
                               int num_samples,
                               UVExpr size) {
  if (num_samples < 1 || num_samples > 16)
    throw std::invalid_argument("glow_radial_blur requires num_samples in [1, 16]");
  uv_remap::detail::types(uv);
  uv_remap::detail::f32_type(degree);
  uv_remap::detail::types(size);

  detail::Stage s;
  uv = s.inputs(uv);
  Expr deg = s.let(degree);
  UVExpr sz = s.inputs(size);
  Expr ns = Expr(static_cast<float>(num_samples));

  RGBA center = detail::sample(s, s_texture, uv, 0x7u);
  RGB all_color{
      s.div(center[0], ns),
      s.div(center[1], ns),
      s.div(center[2], ns)};
  Expr all_weight = s.div(1.0f, ns);

  Expr dx = s.sub(uv[0], 0.5f);
  Expr dy = s.sub(uv[1], 0.5f);
  Expr dot_d = s.add(s.mul(dx, dx), s.mul(dy, dy));
  s.valid = s.valid && (dot_d > 0.0f);
  Expr dis_ratio = s.let(Halide::sqrt(Halide::max(dot_d, 0.0f)));
  Expr dir_x = s.div(dx, dis_ratio);
  Expr dir_y = s.div(dy, dis_ratio);

  Expr ratio_x = s.mul(s.mul(s.mul(dir_x, sz[0]), dis_ratio), deg);
  Expr ratio_y = s.mul(s.mul(s.mul(dir_y, sz[1]), dis_ratio), deg);

  for (int i = 1; i <= num_samples; ++i) {
    Expr i_f = Expr(static_cast<float>(i));
    Expr weight = s.div(i_f, ns);
    Expr off_x = s.mul(ratio_x, i_f);
    Expr off_y = s.mul(ratio_y, i_f);
    Expr tx = s.let(Halide::clamp(s.sub(uv[0], off_x), 0.0f, 1.0f));
    Expr ty = s.let(Halide::clamp(s.sub(uv[1], off_y), 0.0f, 1.0f));
    RGBA tap = detail::sample(s, s_texture, {tx, ty}, 0x7u);
    for (int k = 0; k < 3; ++k)
      all_color[k] = s.add(all_color[k], s.mul(tap[k], weight));
    all_weight = s.add(all_weight, weight);
  }

  return detail::finish(s, {
      s.div(all_color[0], all_weight),
      s.div(all_color[1], all_weight),
      s.div(all_color[2], all_weight),
      Expr(1.0f)});
}
} // namespace pixelmaster::graph::glow_blur_consumers
