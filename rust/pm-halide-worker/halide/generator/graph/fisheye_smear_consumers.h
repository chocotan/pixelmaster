#pragma once
#include "uv_remap.h"
#include <array>
#include <stdexcept>

// Exact provided-input bodies of glsl/Fisheye/SphericalAberration.frag,
// glsl/Fisheye/LensRimShading.frag (Default and #define LIGHTSIZE),
// glsl/SpecialEffectBlur/BackgroundSmear.frag and
// glsl/SpecialEffectBlur/MotionBlur.frag.
// All samplers, varyings and scalar/int/vec2 uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::fisheye_smear_consumers {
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
    throw std::domain_error("fisheye_smear_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

inline void i32_type(const Expr &x) {
  if (!x.defined() || x.type() != Halide::Int(32))
    throw std::invalid_argument("fisheye_smear_consumers expects scalar Int32 uniform");
}

// All four callback components must be scalar F32. Only components the shader
// reads are let, so an unused channel cannot poison validity.
// Coordinates passed to callback are Stage-bound Variables (never sealed).
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing fisheye/smear consumer sampler");
  uv = s.inputs(uv);
  RGBA rgba = callback(uv[0], uv[1]);
  uv_remap::detail::types(rgba);
  for (int c = 0; c < 4; ++c)
    if (used & (1u << c)) rgba[c] = s.let(rgba[c]);
  return rgba;
}

inline Expr smoothstep_guarded(Stage &s, Expr edge0, Expr edge1, Expr x) {
  s.valid = s.valid && (edge0 < edge1);
  Expr span = s.sub(edge1, edge0);
  Expr t = s.let(Halide::clamp(s.div(s.sub(x, edge0), span), 0.0f, 1.0f));
  return s.mul(s.mul(t, t), s.sub(3.0f, s.mul(2.0f, t)));
}

inline Expr mix_f32(Stage &s, Expr a, Expr b, Expr t) {
  return s.add(s.mul(a, s.sub(1.0f, t)), s.mul(b, t));
}

inline UVExpr fix_aspect_ratio(Stage &s, UVExpr uv, Expr ratio, UVExpr center) {
  Expr gt1 = (ratio > 1.0f);
  Expr lt1 = (ratio < 1.0f);
  Stage s_gt;
  Expr y_gt = s_gt.add(s_gt.div(s_gt.sub(uv[1], center[1]), ratio), center[1]);
  Stage s_lt;
  Expr x_lt = s_lt.add(s_lt.mul(s_lt.sub(uv[0], center[0]), ratio), center[0]);
  s.valid = s.valid && Halide::select(gt1, s_gt.seal(s_gt.valid),
                                      Halide::select(lt1, s_lt.seal(s_lt.valid), Halide::cast<bool>(true)));
  return {
      s.let(Halide::select(lt1, s_lt.seal(x_lt), uv[0])),
      s.let(Halide::select(gt1, s_gt.seal(y_gt), uv[1]))};
}

inline UVExpr restore_aspect_ratio(Stage &s, UVExpr uv, Expr ratio, UVExpr center) {
  Expr gt1 = (ratio > 1.0f);
  Expr lt1 = (ratio < 1.0f);
  Stage s_gt;
  Expr y_gt = s_gt.add(s_gt.mul(s_gt.sub(uv[1], center[1]), ratio), center[1]);
  Stage s_lt;
  Expr x_lt = s_lt.add(s_lt.div(s_lt.sub(uv[0], center[0]), ratio), center[0]);
  s.valid = s.valid && Halide::select(gt1, s_gt.seal(s_gt.valid),
                                      Halide::select(lt1, s_lt.seal(s_lt.valid), Halide::cast<bool>(true)));
  return {
      s.let(Halide::select(lt1, s_lt.seal(x_lt), uv[0])),
      s.let(Halide::select(gt1, s_gt.seal(y_gt), uv[1]))};
}

inline Expr smear_gradient(Stage &s, UVExpr texcoord,
                           UVExpr sp1, UVExpr ep1,
                           UVExpr sp2, UVExpr ep2,
                           Expr aspect) {
  Expr ax = s.mul(sp1[0], aspect), ay = sp1[1];
  Expr bx = s.mul(ep1[0], aspect), by = ep1[1];
  Expr cx = s.mul(texcoord[0], aspect), cy = texcoord[1];
  Expr bax = s.sub(bx, ax), bay = s.sub(by, ay);
  Expr cax = s.sub(cx, ax), cay = s.sub(cy, ay);

  Expr dx = s.mul(sp2[0], aspect), dy = sp2[1];
  Expr ex = s.mul(ep2[0], aspect), ey = ep2[1];
  Expr edx = s.sub(ex, dx), edy = s.sub(ey, dy);
  Expr cdx = s.sub(cx, dx), cdy = s.sub(cy, dy);

  Expr len_ba = s.let(Halide::sqrt(Halide::max(s.add(s.mul(bax, bax), s.mul(bay, bay)), 0.0f)));
  Expr dot_ba_ca = s.add(s.mul(bax, cax), s.mul(bay, cay));
  Expr t = s.let(Halide::clamp(s.div(s.div(dot_ba_ca, len_ba), len_ba), 0.0f, 1.0f));

  Expr len_ed = s.let(Halide::sqrt(Halide::max(s.add(s.mul(edx, edx), s.mul(edy, edy)), 0.0f)));
  Expr dot_ed_cd = s.add(s.mul(edx, cdx), s.mul(edy, cdy));
  Expr t1 = s.let(Halide::clamp(s.div(s.div(dot_ed_cd, len_ed), len_ed), 0.0f, 1.0f));
  return s.let(Halide::max(t1, t));
}

inline Expr compute_blur_factor(Stage &s, UVExpr uv, Expr blur_amount,
                                Expr enable_grad, Expr grad_reverse,
                                UVExpr sp1, UVExpr ep1, UVExpr sp2, UVExpr ep2, Expr aspect) {
  Expr use_grad = (enable_grad > 0.5f);
  Stage s_g;
  Expr g = smear_gradient(s_g, uv, s_g.inputs(sp1), s_g.inputs(ep1),
                          s_g.inputs(sp2), s_g.inputs(ep2), s_g.let(aspect));
  Expr rev = (s_g.let(grad_reverse) > 0.5f);
  Expr gf = s_g.let(Halide::select(rev, s_g.sub(1.0f, g), g));
  Expr bf_g = s_g.mul(blur_amount, gf);
  s.valid = s.valid && Halide::select(use_grad, s_g.seal(s_g.valid), Halide::cast<bool>(true));
  return s.let(Halide::select(use_grad, s_g.seal(bf_g), blur_amount));
}

inline Result finish(Stage &s, RGBA rgba) {
  for (auto &v : rgba) v = s.seal(v);
  return {rgba, s.seal(s.valid)};
}
} // namespace detail

// SphericalAberration.frag:
// Aspect-fixed center protection feather + fisheye barrel/S-curve warp with
// OOB alpha zeroing and |adjustedValue| > 0.001 selection.
inline Result spherical_aberration(const Sampler &s_texture,
                                   UVExpr uv,
                                   Expr R,
                                   Expr value,
                                   Expr u_ratio,
                                   Expr circleSize,
                                   Expr protectRadius,
                                   Expr protectOpacity,
                                   Expr protectFeather,
                                   Expr boundary,
                                   UVExpr u_center) {
  uv_remap::detail::types(uv);
  uv_remap::detail::f32_type(R);
  uv_remap::detail::f32_type(value);
  uv_remap::detail::f32_type(u_ratio);
  uv_remap::detail::f32_type(circleSize);
  uv_remap::detail::f32_type(protectRadius);
  uv_remap::detail::f32_type(protectOpacity);
  uv_remap::detail::f32_type(protectFeather);
  uv_remap::detail::f32_type(boundary);
  uv_remap::detail::types(u_center);

  detail::Stage s;
  uv = s.inputs(uv);
  Expr r_v = s.let(R);
  Expr val = s.let(value);
  Expr ratio = s.let(u_ratio);
  Expr csize = s.let(circleSize);
  Expr prad = s.let(protectRadius);
  Expr popac = s.let(protectOpacity);
  Expr pf = s.let(protectFeather);
  Expr bnd = s.let(boundary);
  UVExpr center = s.inputs(u_center);

  UVExpr fixed_uv = detail::fix_aspect_ratio(s, uv, ratio, center);
  Expr fdx = s.sub(fixed_uv[0], center[0]);
  Expr fdy = s.sub(fixed_uv[1], center[1]);
  Expr dist = s.let(Halide::sqrt(Halide::max(s.add(s.mul(fdx, fdx), s.mul(fdy, fdy)), 0.0f)));
  Expr feather_half = s.mul(pf, 0.5f);
  Expr inner_edge = s.sub(prad, feather_half);
  Expr outer_edge = s.add(prad, feather_half);
  Expr sm = detail::smoothstep_guarded(s, inner_edge, outer_edge, dist);
  Expr distort_factor = detail::mix_f32(s, popac, Expr(1.0f), sm);
  Expr adjusted_value = s.mul(val, distort_factor);

  UVExpr uv_scaled{
      s.add(s.div(s.sub(fixed_uv[0], center[0]), csize), center[0]),
      s.add(s.div(s.sub(fixed_uv[1], center[1]), csize), center[1])};

  // ApplyFisheye(uv_scaled, R, adjusted_value)
  Expr dir_x = s.sub(uv_scaled[0], center[0]);
  Expr dir_y = s.sub(uv_scaled[1], center[1]);
  Expr dot_dir = s.add(s.mul(dir_x, dir_x), s.mul(dir_y, dir_y));
  Expr fdist = s.let(Halide::sqrt(Halide::max(dot_dir, 0.0f)));
  Expr active = (fdist <= r_v) && (Halide::abs(adjusted_value) >= 0.001f);

  detail::Stage s_fe;
  Expr abs_amt = s_fe.let(Halide::abs(adjusted_value));
  Expr power = s_fe.div(s_fe.mul(s_fe.div(3.1415926f, r_v), abs_amt), 10.0f);
  Expr pos_amt = (adjusted_value > 0.0f);

  detail::Stage s_pos;
  s_pos.valid = s_pos.valid && (dot_dir > 0.0f);
  Expr nx = s_pos.div(dir_x, fdist);
  Expr ny = s_pos.div(dir_y, fdist);
  Expr tan_d = s_pos.let(Halide::tan(s_pos.mul(fdist, power)));
  Expr tan_r = s_pos.let(Halide::tan(s_pos.mul(r_v, power)));
  Expr pos_scale = s_pos.div(s_pos.mul(tan_d, r_v), tan_r);
  UVExpr dist_pos{s_pos.mul(nx, pos_scale), s_pos.mul(ny, pos_scale)};

  detail::Stage s_neg;
  Expr t_neg = s_neg.div(fdist, r_v);
  Expr b_neg = s_neg.let(Halide::clamp(bnd, 0.001f, 0.999f));
  Expr f_neg = s_neg.let(Halide::select(
      t_neg < b_neg,
      s_neg.sub(1.0f, s_neg.div(t_neg, b_neg)),
      s_neg.div(s_neg.let(-s_neg.sub(t_neg, b_neg)), s_neg.sub(1.0f, b_neg))));
  Expr factor = s_neg.add(1.0f, s_neg.mul(abs_amt, f_neg));
  UVExpr dist_neg{s_neg.mul(dir_x, factor), s_neg.mul(dir_y, factor)};

  s_fe.valid = s_fe.valid && Halide::select(pos_amt, s_pos.seal(s_pos.valid), s_neg.seal(s_neg.valid));
  UVExpr fe_uv{
      s_fe.add(s_fe.let(Halide::select(pos_amt, s_pos.seal(dist_pos[0]), s_neg.seal(dist_neg[0]))), center[0]),
      s_fe.add(s_fe.let(Halide::select(pos_amt, s_pos.seal(dist_pos[1]), s_neg.seal(dist_neg[1]))), center[1])};

  s.valid = s.valid && Halide::select(active, s_fe.seal(s_fe.valid), Halide::cast<bool>(true));
  UVExpr uv_fish{
      s.let(Halide::select(active, s_fe.seal(fe_uv[0]), uv_scaled[0])),
      s.let(Halide::select(active, s_fe.seal(fe_uv[1]), uv_scaled[1]))};

  UVExpr uv_unscaled{
      s.add(s.mul(s.sub(uv_fish[0], center[0]), csize), center[0]),
      s.add(s.mul(s.sub(uv_fish[1], center[1]), csize), center[1])};
  UVExpr uv_final = detail::restore_aspect_ratio(s, uv_unscaled, ratio, center);

  RGBA input_color = detail::sample(s, s_texture, uv, 0xfu);
  RGBA distorted_color = detail::sample(s, s_texture, uv_final, 0xfu);
  Expr oob = (uv_final[0] < 0.0f) || (uv_final[0] > 1.0f) || (uv_final[1] < 0.0f) || (uv_final[1] > 1.0f);
  Expr dist_a = s.let(Halide::select(oob, 0.0f, distorted_color[3]));
  Expr use_dist = (Halide::abs(adjusted_value) > 0.001f);

  RGBA out;
  for (int k = 0; k < 3; ++k)
    out[k] = s.let(Halide::select(use_dist, distorted_color[k], input_color[k]));
  out[3] = s.let(Halide::select(use_dist, dist_a, input_color[3]));
  return detail::finish(s, out);
}

// LensRimShading.frag (Default and #define LIGHTSIZE):
// Aspect-normalized radial rim blur over 8 steps with 0.9 decay, preserving
// texture2D(s_texture, v_texcoord).a bit-exactly.
inline Result lens_rim_shading(const Sampler &s_texture,
                               UVExpr uv,
                               Expr texW,
                               Expr texH,
                               Expr blurSize,
                               Expr size,
                               Expr circleSize,
                               bool enable_light_size = false,
                               Expr lightSize = Expr(1.0f)) {
  uv_remap::detail::types(uv);
  detail::i32_type(texW);
  detail::i32_type(texH);
  uv_remap::detail::f32_type(blurSize);
  uv_remap::detail::f32_type(size);
  uv_remap::detail::f32_type(circleSize);
  uv_remap::detail::f32_type(lightSize);

  detail::Stage s;
  uv = s.inputs(uv);
  Expr tw = s.let(Halide::cast<float>(texW));
  Expr th = s.let(Halide::cast<float>(texH));
  Expr bsize = s.let(blurSize);
  (void)size; // declared in source, unused in main
  Expr csize = s.let(circleSize);
  Expr input_ratio = s.div(tw, th);
  UVExpr center{Expr(0.5f), Expr(0.5f)};

  UVExpr uv1 = detail::fix_aspect_ratio(s, uv, input_ratio, center);
  uv1 = {
      s.add(s.div(s.sub(uv1[0], 0.5f), csize), 0.5f),
      s.add(s.div(s.sub(uv1[1], 0.5f), csize), 0.5f)};
  Expr my_x = s.sub(uv1[0], 0.5f);
  Expr my_y = s.sub(uv1[1], 0.5f);
  Expr dot_my = s.add(s.mul(my_x, my_x), s.mul(my_y, my_y));
  s.valid = s.valid && (dot_my > 0.0f);
  Expr d = s.let(Halide::sqrt(Halide::max(dot_my, 0.0f)));
  Expr flag = detail::smoothstep_guarded(s, Expr(0.3f), Expr(0.5f), d);
  Expr newflag = detail::smoothstep_guarded(s, Expr(0.49f), Expr(0.5f), d);
  Expr max_dim = s.let(Halide::max(th, tw));
  UVExpr blur_step{
      s.div(s.div(my_x, d), max_dim),
      s.div(s.div(my_y, d), max_dim)};
  uv1 = {
      s.add(s.mul(s.sub(uv1[0], 0.5f), csize), 0.5f),
      s.add(s.mul(s.sub(uv1[1], 0.5f), csize), 0.5f)};

  if (enable_light_size) {
    Expr lsize = s.let(lightSize);
    UVExpr new_uv1{
        s.add(s.mul(s.sub(uv1[0], 0.5f), lsize), 0.5f),
        s.add(s.mul(s.sub(uv1[1], 0.5f), lsize), 0.5f)};
    uv1 = {
        detail::mix_f32(s, uv1[0], new_uv1[0], newflag),
        detail::mix_f32(s, uv1[1], new_uv1[1], newflag)};
    Expr step_mul = detail::mix_f32(s, bsize, Expr(-12.0f), newflag);
    blur_step = {s.mul(blur_step[0], step_mul), s.mul(blur_step[1], step_mul)};
  } else {
    blur_step = {s.mul(blur_step[0], bsize), s.mul(blur_step[1], bsize)};
  }

  RGB result_col{Expr(0.0f), Expr(0.0f), Expr(0.0f)};
  Expr all_weight = Expr(0.0f);
  Expr weight = Expr(1.0f);
  for (int i = 1; i <= 8; ++i) {
    Expr k_step = s.mul(s.mul(0.5f, Expr(static_cast<float>(i))), flag);
    UVExpr sample_in{
        s.add(uv1[0], s.mul(k_step, blur_step[0])),
        s.add(uv1[1], s.mul(k_step, blur_step[1]))};
    UVExpr tap_uv = detail::restore_aspect_ratio(s, sample_in, input_ratio, center);
    RGBA tap = detail::sample(s, s_texture, tap_uv, 0x7u);
    for (int k = 0; k < 3; ++k)
      result_col[k] = s.add(result_col[k], s.mul(tap[k], weight));
    all_weight = s.add(all_weight, weight);
    weight = s.mul(weight, 0.9f);
  }
  for (int k = 0; k < 3; ++k)
    result_col[k] = s.div(result_col[k], all_weight);
  RGBA center_alpha = detail::sample(s, s_texture, uv, 0x8u);
  return detail::finish(s, {result_col[0], result_col[1], result_col[2], center_alpha[3]});
}

// BackgroundSmear.frag:
// One-sided directional smear over i = 0 .. num_samples-1 (num_samples in [1, 16]),
// optional gradient mask when enablegradientmask > 0.5, mixed to vec4(rgb, 1.0).
inline Result background_smear(const Sampler &s_texture,
                               const Sampler &s_mainbodymask,
                               const Sampler &s_radialmask,
                               UVExpr uv,
                               Expr u_alpha,
                               Expr blurAmount,
                               UVExpr motionVector,
                               int num_samples,
                               Expr enablegradientmask,
                               Expr gradientmaskreverse,
                               UVExpr startPoint1,
                               UVExpr endPoint1,
                               UVExpr startPoint2,
                               UVExpr endPoint2,
                               Expr aspect) {
  if (num_samples < 1 || num_samples > 16)
    throw std::invalid_argument("background_smear requires num_samples in [1, 16]");
  uv_remap::detail::types(uv);
  uv_remap::detail::f32_type(u_alpha);
  uv_remap::detail::f32_type(blurAmount);
  uv_remap::detail::types(motionVector);
  uv_remap::detail::f32_type(enablegradientmask);
  uv_remap::detail::f32_type(gradientmaskreverse);
  uv_remap::detail::types(startPoint1);
  uv_remap::detail::types(endPoint1);
  uv_remap::detail::types(startPoint2);
  uv_remap::detail::types(endPoint2);
  uv_remap::detail::f32_type(aspect);

  detail::Stage s;
  uv = s.inputs(uv);
  Expr alpha = s.let(u_alpha);
  Expr bamount = s.let(blurAmount);
  UVExpr mvec = s.inputs(motionVector);
  Expr en_grad = s.let(enablegradientmask);

  RGBA src_color = detail::sample(s, s_texture, uv, 0xfu);
  RGBA mb_mask = detail::sample(s, s_mainbodymask, uv, 0x1u);
  RGBA rad_mask = detail::sample(s, s_radialmask, uv, 0x1u);
  Expr mask = s.let(Halide::clamp(s.add(mb_mask[0], rad_mask[0]), 0.0f, 1.0f));
  Expr blur_factor = detail::compute_blur_factor(
      s, uv, bamount, en_grad, gradientmaskreverse,
      startPoint1, endPoint1, startPoint2, endPoint2, aspect);

  Expr ns = Expr(static_cast<float>(num_samples));
  Expr total_weight = Expr(0.0f);
  RGB accum{Expr(0.0f), Expr(0.0f), Expr(0.0f)};
  for (int i = 0; i < num_samples; ++i) {
    Expr sample_weight = s.div(1.0f, ns);
    Expr fi = Expr(static_cast<float>(i));
    Expr off_x = s.div(s.mul(s.mul(mvec[0], fi), blur_factor), ns);
    Expr off_y = s.div(s.mul(s.mul(mvec[1], fi), blur_factor), ns);
    RGBA tap = detail::sample(s, s_texture, {s.add(uv[0], off_x), s.add(uv[1], off_y)}, 0x7u);
    for (int k = 0; k < 3; ++k)
      accum[k] = s.add(accum[k], s.mul(tap[k], sample_weight));
    total_weight = s.add(total_weight, sample_weight);
  }

  Expr mix_t = s.mul(alpha, s.sub(1.0f, mask));
  RGBA out;
  for (int k = 0; k < 3; ++k)
    out[k] = detail::mix_f32(s, src_color[k], s.div(accum[k], total_weight), mix_t);
  out[3] = detail::mix_f32(s, src_color[3], Expr(1.0f), mix_t);
  return detail::finish(s, out);
}

// MotionBlur.frag:
// Symmetric motion blur over i = -num_samples/2 .. num_samples/2 - 1 (even
// num_samples in [2, 16]), optional gradient mask, mixed to vec4(rgb, src_color.a).
inline Result motion_blur(const Sampler &s_texture,
                          const Sampler &s_mainbodymask,
                          const Sampler &s_radialmask,
                          UVExpr uv,
                          Expr u_alpha,
                          Expr blurAmount,
                          UVExpr motionVector,
                          int num_samples,
                          Expr enablegradientmask,
                          Expr gradientmaskreverse,
                          UVExpr startPoint1,
                          UVExpr endPoint1,
                          UVExpr startPoint2,
                          UVExpr endPoint2,
                          Expr aspect) {
  if (num_samples < 2 || num_samples > 16 || (num_samples % 2) != 0)
    throw std::invalid_argument("motion_blur requires even num_samples in [2, 16]");
  uv_remap::detail::types(uv);
  uv_remap::detail::f32_type(u_alpha);
  uv_remap::detail::f32_type(blurAmount);
  uv_remap::detail::types(motionVector);
  uv_remap::detail::f32_type(enablegradientmask);
  uv_remap::detail::f32_type(gradientmaskreverse);
  uv_remap::detail::types(startPoint1);
  uv_remap::detail::types(endPoint1);
  uv_remap::detail::types(startPoint2);
  uv_remap::detail::types(endPoint2);
  uv_remap::detail::f32_type(aspect);

  detail::Stage s;
  uv = s.inputs(uv);
  Expr alpha = s.let(u_alpha);
  Expr bamount = s.let(blurAmount);
  UVExpr mvec = s.inputs(motionVector);
  Expr en_grad = s.let(enablegradientmask);

  RGBA src_color = detail::sample(s, s_texture, uv, 0xfu);
  RGBA mb_mask = detail::sample(s, s_mainbodymask, uv, 0x1u);
  RGBA rad_mask = detail::sample(s, s_radialmask, uv, 0x1u);
  Expr mask = s.let(Halide::clamp(s.add(mb_mask[0], rad_mask[0]), 0.0f, 1.0f));
  Expr blur_factor = detail::compute_blur_factor(
      s, uv, bamount, en_grad, gradientmaskreverse,
      startPoint1, endPoint1, startPoint2, endPoint2, aspect);

  Expr ns = Expr(static_cast<float>(num_samples));
  Expr total_weight = Expr(0.0f);
  RGB accum{Expr(0.0f), Expr(0.0f), Expr(0.0f)};
  for (int i = -num_samples / 2; i < num_samples / 2; ++i) {
    Expr fi = Expr(static_cast<float>(i));
    Expr sample_weight = s.sub(1.0f, s.div(s.let(Halide::abs(fi)), ns));
    Expr off_x = s.div(s.mul(s.mul(mvec[0], fi), blur_factor), ns);
    Expr off_y = s.div(s.mul(s.mul(mvec[1], fi), blur_factor), ns);
    RGBA tap = detail::sample(s, s_texture, {s.add(uv[0], off_x), s.add(uv[1], off_y)}, 0x7u);
    for (int k = 0; k < 3; ++k)
      accum[k] = s.add(accum[k], s.mul(tap[k], sample_weight));
    total_weight = s.add(total_weight, sample_weight);
  }

  Expr mix_t = s.mul(alpha, s.sub(1.0f, mask));
  RGBA out;
  for (int k = 0; k < 3; ++k)
    out[k] = detail::mix_f32(s, src_color[k], s.div(accum[k], total_weight), mix_t);
  out[3] = detail::mix_f32(s, src_color[3], src_color[3], mix_t);
  return detail::finish(s, out);
}
} // namespace pixelmaster::graph::fisheye_smear_consumers
