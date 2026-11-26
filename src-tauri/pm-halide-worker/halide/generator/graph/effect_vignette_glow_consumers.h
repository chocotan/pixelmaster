#pragma once
#include "uv_remap.h"
#include <stdexcept>

// Exact provided-input bodies of glsl/SpecialEffect/PostCropVignetting.frag,
// glsl/SpecialEffectBlur/CircularBlur.frag (Default and LIGHTSOURCEBOKEH modes),
// glsl/Light/MultiDirectionalGlow.frag and glsl/glsl/PixCook/BgShadowAnchor.frag.
// All samplers, varyings, frag_coord and uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::effect_vignette_glow_consumers {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;

// Read `valid` and `discarded` on the host after device completion.
// Only BgShadowAnchor sets `discarded` dynamically (`dist > 0.0`).
struct Result { RGBA rgba; Expr valid; Expr discarded; };

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error("effect_vignette_glow_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;
using RGB = std::array<Expr, 3>;

// All four callback components must be scalar F32. Pass Stage-bound Variables
// uv[0], uv[1] directly to avoid exponential Let-tree duplication.
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing effect/vignette/glow consumer sampler");
  uv = s.inputs(uv);
  RGBA rgba = callback(uv[0], uv[1]);
  uv_remap::detail::types(rgba);
  for (int c = 0; c < 4; ++c)
    if (used & (1u << c)) rgba[c] = s.let(rgba[c]);
  return rgba;
}

inline Expr mix(Stage &s, Expr a, Expr b, Expr t) {
  return s.add(s.mul(a, s.sub(1.0f, t)), s.mul(b, t));
}

inline Expr pow_pos(Stage &s, Expr base, Expr exp) {
  base = s.let(base);
  exp = s.let(exp);
  Expr ok = (base > 0.0f) || ((base == 0.0f) && (exp > 0.0f));
  s.valid = s.valid && ok;
  Expr sb = Halide::select(ok, base, 1.0f);
  Expr se = Halide::select(ok, exp, 1.0f);
  return s.let(Halide::pow(sb, se));
}

inline Result finish(Stage &s, RGBA rgba, Expr discarded = Halide::cast<bool>(false)) {
  for (auto &v : rgba) v = s.seal(v);
  return {rgba, s.seal(s.valid), s.seal(discarded)};
}

inline Expr srgb_to_linear_scalar(Stage &s, Expr c) {
  Expr le = (c <= 0.04045f);
  Stage s_lo, s_hi;
  Expr lo = s_lo.div(c, 12.92f);
  Expr hi = pow_pos(s_hi, s_hi.div(s_hi.add(c, 0.055f), 1.055f), Expr(2.4f));
  s.valid = s.valid && Halide::select(le, s_lo.seal(s_lo.valid), s_hi.seal(s_hi.valid));
  return s.let(Halide::select(le, s_lo.seal(lo), s_hi.seal(hi)));
}

inline RGB srgb_to_linear_rgb(Stage &s, const RGB &c) {
  return {srgb_to_linear_scalar(s, c[0]), srgb_to_linear_scalar(s, c[1]), srgb_to_linear_scalar(s, c[2])};
}

inline RGB linear_to_srgb_rgb(Stage &s, const RGB &c) {
  RGB out;
  Expr inv24 = s.div(1.0f, 2.4f);
  for (int k = 0; k < 3; ++k) {
    Expr ck = s.let(Halide::max(c[k], 0.0f));
    Expr le = (ck <= 0.0031308f);
    Stage s_hi;
    Expr hi = s_hi.sub(s_hi.mul(1.055f, pow_pos(s_hi, ck, inv24)), 0.055f);
    s.valid = s.valid && Halide::select(le, Halide::cast<bool>(true), s_hi.seal(s_hi.valid));
    out[k] = s.let(Halide::select(le, s.mul(ck, 12.92f), s_hi.seal(hi)));
  }
  return out;
}

inline Expr acr3_lookup(Stage &s, const std::vector<Expr> &tbl, Expr x) {
  Expr t = s.mul(s.let(Halide::clamp(x, 0.0f, 1.0f)), 128.0f);
  Expr idx = Halide::min(Halide::cast<int32_t>(t), 127);
  Expr f = s.sub(t, s.let(Halide::cast<float>(idx)));
  Expr v0 = s.let(Halide::mux(idx, tbl));
  Expr v1 = s.let(Halide::mux(idx + 1, tbl));
  return s.add(s.mul(v0, s.sub(1.0f, f)), s.mul(v1, f));
}

inline Expr pcv_lut_value(Stage &s, Expr d2_clamped, Expr mN, Expr fN, Expr amount) {
  constexpr float kC = 0.25989318568658965f;
  constexpr float kE = 0.7071067811865476f;
  Expr v15 = s.add(s.mul(s.mul(s.add(s.mul(mN, 0.25f), 0.75f), s.sub(s.mul(2.0f, mN), 1.0f)), kC), kE);
  Expr v15_sq = s.mul(v15, v15);
  Expr tau = s.div(s.sub(1.0f, v15_sq), s.let(Halide::max(v15_sq, 1e-9f)));

  Expr v12 = s.div(s.mul(1.5f, fN), s.add(s.mul(0.5f, fN), 1.0f));
  Expr alpha = s.add(s.div(s.sub(1.0f, v12), 8.0f), v12);
  Expr v14 = s.div(1.0f, s.mul(alpha, alpha));

  Expr denom = s.let(Halide::max(s.add(s.mul(s.sub(tau, 1.0f), d2_clamped), 1.0f), 1e-9f));
  Expr d2w = s.div(s.mul(tau, d2_clamped), denom);
  Expr t = s.sub(s.mul(2.0f, d2w), 1.0f);

  Expr le0 = (t <= 0.0f), lt1 = (t < 1.0f);
  Stage s_le0, s_lt1;
  Expr raw_le0 = s_le0.mul(pow_pos(s_le0, s_le0.let(Halide::max(s_le0.add(1.0f, t), 1e-9f)), v14), 0.5f);
  Expr raw_lt1 = s_lt1.sub(1.0f, s_lt1.mul(pow_pos(s_lt1, s_lt1.let(Halide::max(s_lt1.sub(1.0f, t), 1e-9f)), v14), 0.5f));
  s.valid = s.valid && Halide::select(le0, s_le0.seal(s_le0.valid),
                                      Halide::select(lt1, s_lt1.seal(s_lt1.valid), Halide::cast<bool>(true)));
  Expr raw = s.let(Halide::select(le0, s_le0.seal(raw_le0),
                                  Halide::select(lt1, s_lt1.seal(raw_lt1), 1.0f)));

  Expr amt_ge0 = (amount >= 0.0f);
  Stage s_ge0, s_lt0;
  Expr out_ge0 = s_ge0.sub(1.0f, s_ge0.mul(srgb_to_linear_scalar(s_ge0, amount), srgb_to_linear_scalar(s_ge0, raw)));
  Expr v34 = srgb_to_linear_scalar(s_lt0, s_lt0.sub(1.0f, raw));
  Expr v22 = s_lt0.sub(1.0f, srgb_to_linear_scalar(s_lt0, s_lt0.add(amount, 1.0f)));
  Expr out_lt0 = s_lt0.sub(1.0f, s_lt0.mul(s_lt0.sub(1.0f, v34), v22));
  s.valid = s.valid && Halide::select(amt_ge0, s_ge0.seal(s_ge0.valid), s_lt0.seal(s_lt0.valid));
  return s.let(Halide::select(amt_ge0, s_ge0.seal(out_ge0), s_lt0.seal(out_lt0)));
}

inline Expr gradient_mask(Stage &s,
                          UVExpr texcoord,
                          UVExpr startPoint1, UVExpr endPoint1,
                          UVExpr startPoint2, UVExpr endPoint2,
                          Expr aspect) {
  Expr ax = s.mul(startPoint1[0], aspect), ay = startPoint1[1];
  Expr bx = s.mul(endPoint1[0], aspect), by = endPoint1[1];
  Expr cx = s.mul(texcoord[0], aspect), cy = texcoord[1];
  Expr bax = s.sub(bx, ax), bay = s.sub(by, ay);
  Expr cax = s.sub(cx, ax), cay = s.sub(cy, ay);

  Expr dx = s.mul(startPoint2[0], aspect), dy = startPoint2[1];
  Expr ex = s.mul(endPoint2[0], aspect), ey = endPoint2[1];
  Expr edx = s.sub(ex, dx), edy = s.sub(ey, dy);
  Expr cdx = s.sub(cx, dx), cdy = s.sub(cy, dy);

  Expr len_ba = s.let(Halide::sqrt(Halide::max(s.add(s.mul(bax, bax), s.mul(bay, bay)), 0.0f)));
  Expr t = s.div(s.add(s.mul(bax, cax), s.mul(bay, cay)), len_ba);
  Expr r_dx = s.sub(ax, bx), r_dy = s.sub(ay, by);
  Expr r = s.let(Halide::sqrt(Halide::max(s.add(s.mul(r_dx, r_dx), s.mul(r_dy, r_dy)), 0.0f)));
  t = s.let(Halide::clamp(s.div(t, r), 0.0f, 1.0f));

  Expr len_ed = s.let(Halide::sqrt(Halide::max(s.add(s.mul(edx, edx), s.mul(edy, edy)), 0.0f)));
  Expr t1 = s.div(s.add(s.mul(edx, cdx), s.mul(edy, cdy)), len_ed);
  Expr r1_dx = s.sub(ex, dx), r1_dy = s.sub(ey, dy);
  Expr r1 = s.let(Halide::sqrt(Halide::max(s.add(s.mul(r1_dx, r1_dx), s.mul(r1_dy, r1_dy)), 0.0f)));
  t1 = s.let(Halide::clamp(s.div(t1, r1), 0.0f, 1.0f));
  return s.let(Halide::max(t1, t));
}
} // namespace detail

// PostCropVignetting.frag:
// 129-entry ACR3 inv/fwd LUTs packed in vec4[33] (indices 0..128 read),
// optional convex-quad ROI inverse mapping, ProPhoto scene-linear vignette,
// preserving color.a bit-exactly.
inline Result post_crop_vignetting(const Sampler &s_texture,
                                   UVExpr v_texcoord,
                                   Expr u_pcv_amount,
                                   Expr u_pcv_midpoint,
                                   Expr u_pcv_roundness,
                                   Expr u_pcv_feather,
                                   Expr u_pcv_highlights,
                                   Expr u_pcv_aspect,
                                   Expr u_pcv_landscape,
                                   Expr u_pcv_use_roi,
                                   RGBA u_pcv_roi_p01,
                                   RGBA u_pcv_roi_p23,
                                   const std::array<RGBA, 33> &u_acr3_inv,
                                   const std::array<RGBA, 33> &u_acr3_fwd) {
  uv_remap::detail::types(v_texcoord);
  uv_remap::detail::f32_type(u_pcv_amount);
  uv_remap::detail::f32_type(u_pcv_midpoint);
  uv_remap::detail::f32_type(u_pcv_roundness);
  uv_remap::detail::f32_type(u_pcv_feather);
  uv_remap::detail::f32_type(u_pcv_highlights);
  uv_remap::detail::f32_type(u_pcv_aspect);
  uv_remap::detail::f32_type(u_pcv_landscape);
  uv_remap::detail::f32_type(u_pcv_use_roi);
  uv_remap::detail::types(u_pcv_roi_p01);
  uv_remap::detail::types(u_pcv_roi_p23);
  for (int i = 0; i < 33; ++i) {
    uv_remap::detail::types(u_acr3_inv[i]);
    uv_remap::detail::types(u_acr3_fwd[i]);
  }

  detail::Stage s;
  UVExpr uv = s.inputs(v_texcoord);
  Expr amount = s.let(u_pcv_amount);
  RGBA color = detail::sample(s, s_texture, uv, 0xfu);

  Expr active = (Halide::abs(amount) > 0.0001f);
  detail::Stage s_act;
  Expr mN = s_act.let(u_pcv_midpoint);
  Expr fN = s_act.let(u_pcv_feather);
  Expr rN = s_act.let(u_pcv_roundness);
  Expr hl = s_act.let(u_pcv_highlights);
  Expr aspect = s_act.let(Halide::max(s_act.let(u_pcv_aspect), 1.0f));
  Expr landscape = s_act.let(u_pcv_landscape);
  Expr use_roi = s_act.let(u_pcv_use_roi);

  Expr roi_on = (use_roi > 0.5f);
  detail::Stage s_roi;
  RGBA p01 = s_roi.inputs(u_pcv_roi_p01), p23 = s_roi.inputs(u_pcv_roi_p23);
  Expr p0x = p01[0], p0y = p01[1], p1x = p01[2], p1y = p01[3];
  Expr p2x = p23[0], p2y = p23[1], p3x = p23[2], p3y = p23[3];
  Expr c0 = s_roi.sub(s_roi.mul(s_roi.sub(p1x, p0x), s_roi.sub(uv[1], p0y)),
                      s_roi.mul(s_roi.sub(p1y, p0y), s_roi.sub(uv[0], p0x)));
  Expr c1 = s_roi.sub(s_roi.mul(s_roi.sub(p2x, p1x), s_roi.sub(uv[1], p1y)),
                      s_roi.mul(s_roi.sub(p2y, p1y), s_roi.sub(uv[0], p1x)));
  Expr c2 = s_roi.sub(s_roi.mul(s_roi.sub(p3x, p2x), s_roi.sub(uv[1], p2y)),
                      s_roi.mul(s_roi.sub(p3y, p2y), s_roi.sub(uv[0], p2x)));
  Expr c3 = s_roi.sub(s_roi.mul(s_roi.sub(p0x, p3x), s_roi.sub(uv[1], p3y)),
                      s_roi.mul(s_roi.sub(p0y, p3y), s_roi.sub(uv[0], p3x)));
  Expr all_neg = (c0 <= 0.0f) && (c1 <= 0.0f) && (c2 <= 0.0f) && (c3 <= 0.0f);
  Expr all_pos = (c0 >= 0.0f) && (c1 >= 0.0f) && (c2 >= 0.0f) && (c3 >= 0.0f);
  Expr inside_roi = all_neg || all_pos;

  detail::Stage s_quad;
  Expr vax = s_quad.sub(p1x, p0x), vay = s_quad.sub(p1y, p0y);
  Expr vbx = s_quad.sub(p3x, p0x), vby = s_quad.sub(p3y, p0y);
  Expr vcx = s_quad.sub(s_quad.add(s_quad.sub(p0x, p1x), p2x), p3x);
  Expr vcy = s_quad.sub(s_quad.add(s_quad.sub(p0y, p1y), p2y), p3y);
  Expr vqx = s_quad.sub(uv[0], p0x), vqy = s_quad.sub(uv[1], p0y);
  Expr A = s_quad.sub(s_quad.mul(vax, vcy), s_quad.mul(vay, vcx));
  Expr B = s_quad.add(s_quad.sub(s_quad.mul(vax, vby), s_quad.mul(vay, vbx)),
                      s_quad.sub(s_quad.mul(vcx, vqy), s_quad.mul(vcy, vqx)));
  Expr C = s_quad.sub(s_quad.mul(vbx, vqy), s_quad.mul(vby, vqx));
  Expr small_A = (Halide::abs(A) < 1e-7f);
  detail::Stage s_lin, s_qd;
  Expr small_B = (Halide::abs(B) < 1e-7f);
  detail::Stage s_lin_b;
  Expr s_lin_v = s_lin_b.div(-C, B);
  s_lin.valid = s_lin.valid && Halide::select(small_B, Halide::cast<bool>(true), s_lin_b.seal(s_lin_b.valid));
  Expr s_lin_out = s_lin.let(Halide::select(small_B, 0.0f, s_lin_b.seal(s_lin_v)));

  Expr disc = s_qd.let(Halide::max(s_qd.sub(s_qd.mul(B, B), s_qd.mul(s_qd.mul(4.0f, A), C)), 0.0f));
  Expr sq = s_qd.let(Halide::sqrt(disc));
  Expr twoA = s_qd.mul(2.0f, A);
  Expr s_a = s_qd.div(s_qd.add(-B, sq), twoA);
  Expr s_b = s_qd.div(s_qd.sub(-B, sq), twoA);
  Expr ok_a = (s_a >= -1e-4f) && (s_a <= 1.0f + 1e-4f);
  Expr s_qd_out = s_qd.let(Halide::select(ok_a, s_a, s_b));

  s_quad.valid = s_quad.valid && Halide::select(small_A, s_lin.seal(s_lin.valid), s_qd.seal(s_qd.valid));
  Expr q_s = s_quad.let(Halide::clamp(s_quad.let(Halide::select(small_A, s_lin.seal(s_lin_out), s_qd.seal(s_qd_out))), 0.0f, 1.0f));
  Expr denom_x = s_quad.add(vbx, s_quad.mul(q_s, vcx));
  Expr denom_y = s_quad.add(vby, s_quad.mul(q_s, vcy));
  Expr use_dx = (Halide::abs(denom_x) > Halide::abs(denom_y));
  Expr safe_dx = Halide::select(Halide::abs(denom_x) < 1e-7f, 1e-7f, denom_x);
  Expr safe_dy = Halide::select(Halide::abs(denom_y) < 1e-7f, 1e-7f, denom_y);
  Expr q_tx = s_quad.div(s_quad.sub(vqx, s_quad.mul(q_s, vax)), safe_dx);
  Expr q_ty = s_quad.div(s_quad.sub(vqy, s_quad.mul(q_s, vay)), safe_dy);
  Expr q_t = s_quad.let(Halide::clamp(s_quad.let(Halide::select(use_dx, q_tx, q_ty)), 0.0f, 1.0f));

  s_roi.valid = s_roi.valid && Halide::select(inside_roi, s_quad.seal(s_quad.valid), Halide::cast<bool>(true));
  Expr skip_roi = roi_on && !s_roi.seal(inside_roi);
  s_act.valid = s_act.valid && Halide::select(roi_on, s_roi.seal(s_roi.valid), Halide::cast<bool>(true));

  UVExpr uv_norm{
      s_act.let(Halide::select(roi_on, s_roi.seal(s_quad.seal(q_s)), uv[0])),
      s_act.let(Halide::select(roi_on, s_roi.seal(s_quad.seal(q_t)), uv[1]))};

  detail::Stage s_vig;
  std::vector<Expr> tbl_inv, tbl_fwd;
  tbl_inv.reserve(129);
  tbl_fwd.reserve(129);
  for (int i = 0; i < 129; ++i) {
    tbl_inv.push_back(s_vig.let(u_acr3_inv[i / 4][i % 4]));
    tbl_fwd.push_back(s_vig.let(u_acr3_fwd[i / 4][i % 4]));
  }
  UVExpr nuv{s_vig.sub(s_vig.mul(uv_norm[0], 2.0f), 1.0f),
             s_vig.sub(s_vig.mul(uv_norm[1], 2.0f), 1.0f)};
  Expr k_pow = detail::pow_pos(s_vig, aspect, s_vig.mul(-2.0f, rN));
  Expr one_plus_k = s_vig.add(1.0f, k_pow);
  Expr inv_1pk = s_vig.div(1.0f, one_plus_k);
  Expr k_1pk = s_vig.div(k_pow, one_plus_k);
  Expr is_land = (landscape > 0.5f);
  Expr Cx = s_vig.let(Halide::select(is_land, inv_1pk, k_1pk));
  Expr Cy = s_vig.let(Halide::select(is_land, k_1pk, inv_1pk));

  Expr rn_ge0 = (rN >= 0.0f);
  Expr d2_pos = s_vig.add(s_vig.mul(s_vig.mul(nuv[0], nuv[0]), Cx),
                          s_vig.mul(s_vig.mul(nuv[1], nuv[1]), Cy));
  Expr v12_neg = s_vig.add(0.5f, s_vig.mul(0.45f, rN));
  Expr inset_long = s_vig.let(Halide::max(0.0f, s_vig.sub(0.5f, s_vig.mul(v12_neg, aspect))));
  Expr inset_short = s_vig.mul(-0.45f, rN);
  Expr inset_x = s_vig.let(Halide::select(is_land, inset_short, inset_long));
  Expr inset_y = s_vig.let(Halide::select(is_land, inset_long, inset_short));
  Expr denom_ix = s_vig.let(Halide::max(s_vig.sub(0.5f, inset_x), 1e-6f));
  Expr denom_iy = s_vig.let(Halide::max(s_vig.sub(0.5f, inset_y), 1e-6f));
  Expr fx = s_vig.div(s_vig.let(Halide::max(0.0f, s_vig.sub(s_vig.mul(Halide::abs(nuv[0]), 0.5f), inset_x))), denom_ix);
  Expr fy = s_vig.div(s_vig.let(Halide::max(0.0f, s_vig.sub(s_vig.mul(Halide::abs(nuv[1]), 0.5f), inset_y))), denom_iy);
  Expr d2_neg = s_vig.mul(0.5f, s_vig.add(s_vig.mul(fx, fx), s_vig.mul(fy, fy)));
  Expr d2 = s_vig.let(Halide::clamp(s_vig.let(Halide::select(rn_ge0, d2_pos, d2_neg)), 0.0f, 1.0f));

  Expr LUT = detail::pcv_lut_value(s_vig, d2, mN, fN, amount);
  detail::RGB src_lin = detail::srgb_to_linear_rgb(s_vig, {color[0], color[1], color[2]});
  // GLSL column-major mat3 M_sRGB_to_ProPhoto * src_lin:
  detail::RGB src_pp{
      s_vig.add(s_vig.add(s_vig.mul(0.529360f, src_lin[0]), s_vig.mul(0.330103f, src_lin[1])), s_vig.mul(0.140661f, src_lin[2])),
      s_vig.add(s_vig.add(s_vig.mul(0.098388f, src_lin[0]), s_vig.mul(0.873463f, src_lin[1])), s_vig.mul(0.028098f, src_lin[2])),
      s_vig.add(s_vig.add(s_vig.mul(0.016851f, src_lin[0]), s_vig.mul(0.117711f, src_lin[1])), s_vig.mul(0.865681f, src_lin[2]))};
  detail::RGB src_scene{
      detail::acr3_lookup(s_vig, tbl_inv, src_pp[0]),
      detail::acr3_lookup(s_vig, tbl_inv, src_pp[1]),
      detail::acr3_lookup(s_vig, tbl_inv, src_pp[2])};

  Expr amt_ge0 = (amount >= 0.0f);
  Expr maxRGB = s_vig.let(Halide::max(src_scene[0], Halide::max(src_scene[1], src_scene[2])));
  Expr t_hl = s_vig.let(Halide::clamp(s_vig.div(s_vig.sub(maxRGB, 0.18f), 0.82f), 0.0f, 1.0f));
  Expr gain = s_vig.add(LUT, s_vig.mul(s_vig.mul(hl, t_hl), s_vig.sub(1.0f, LUT)));
  detail::RGB out_scene;
  for (int k = 0; k < 3; ++k) {
    Expr pos_sc = s_vig.sub(1.0f, s_vig.mul(s_vig.sub(1.0f, src_scene[k]), LUT));
    Expr neg_sc = s_vig.mul(src_scene[k], gain);
    out_scene[k] = s_vig.let(Halide::select(amt_ge0, pos_sc, neg_sc));
  }
  detail::RGB out_pp{
      detail::acr3_lookup(s_vig, tbl_fwd, out_scene[0]),
      detail::acr3_lookup(s_vig, tbl_fwd, out_scene[1]),
      detail::acr3_lookup(s_vig, tbl_fwd, out_scene[2])};
  // GLSL column-major mat3 M_ProPhoto_to_sRGB * out_pp:
  detail::RGB out_lin{
      s_vig.let(Halide::clamp(s_vig.add(s_vig.add(s_vig.mul(2.034030f, out_pp[0]), s_vig.mul(-0.727352f, out_pp[1])), s_vig.mul(-0.306893f, out_pp[2])), 0.0f, 1.0f)),
      s_vig.let(Halide::clamp(s_vig.add(s_vig.add(s_vig.mul(-0.228844f, out_pp[0]), s_vig.mul(1.231730f, out_pp[1])), s_vig.mul(-0.002795f, out_pp[2])), 0.0f, 1.0f)),
      s_vig.let(Halide::clamp(s_vig.add(s_vig.add(s_vig.mul(-0.008475f, out_pp[0]), s_vig.mul(-0.153327f, out_pp[1])), s_vig.mul(1.161514f, out_pp[2])), 0.0f, 1.0f))};
  detail::RGB out_srgb = detail::linear_to_srgb_rgb(s_vig, out_lin);

  s_act.valid = s_act.valid && Halide::select(skip_roi, Halide::cast<bool>(true), s_vig.seal(s_vig.valid));
  detail::RGB act_rgb;
  for (int k = 0; k < 3; ++k)
    act_rgb[k] = s_act.let(Halide::select(skip_roi, color[k], s_vig.seal(out_srgb[k])));

  s.valid = s.valid && Halide::select(active, s_act.seal(s_act.valid), Halide::cast<bool>(true));
  RGBA out;
  for (int k = 0; k < 3; ++k)
    out[k] = s.let(Halide::select(active, s_act.seal(act_rgb[k]), color[k]));
  out[3] = color[3];
  return detail::finish(s, out);
}

// CircularBlur.frag:
// Default and LIGHTSOURCEBOKEH modes. Bounds per-tier integer loop radius by `max_radius` in [1, 6].
inline Result circular_blur(const Sampler &s_texture,
                            UVExpr v_texcoord,
                            Expr radius,
                            Expr width,
                            Expr height,
                            int max_radius,
                            Expr enablegradientmask,
                            Expr gradientmaskreverse,
                            UVExpr startPoint1, UVExpr endPoint1,
                            UVExpr startPoint2, UVExpr endPoint2,
                            Expr aspect,
                            bool lightsource_bokeh = false,
                            const Sampler &s_halftexture = Sampler{},
                            const Sampler &s_onefourthtexture = Sampler{},
                            const Sampler &s_hightlightmask = Sampler{},
                            const Sampler &s_oneeighthtexture = Sampler{}) {
  if (max_radius < 1 || max_radius > 6)
    throw std::invalid_argument("CircularBlur max_radius must be in [1, 6]");
  if (lightsource_bokeh && (!s_halftexture || !s_onefourthtexture || !s_hightlightmask || !s_oneeighthtexture))
    throw std::invalid_argument("CircularBlur LIGHTSOURCEBOKEH requires half/onefourth/oneeighth/hightlightmask samplers");
  uv_remap::detail::types(v_texcoord);
  uv_remap::detail::f32_type(radius);
  uv_remap::detail::f32_type(width);
  uv_remap::detail::f32_type(height);
  uv_remap::detail::f32_type(enablegradientmask);
  uv_remap::detail::f32_type(gradientmaskreverse);
  uv_remap::detail::types(startPoint1);
  uv_remap::detail::types(endPoint1);
  uv_remap::detail::types(startPoint2);
  uv_remap::detail::types(endPoint2);
  uv_remap::detail::f32_type(aspect);

  detail::Stage s;
  UVExpr uv = s.inputs(v_texcoord);
  Expr rad = s.let(radius);
  Expr w = s.let(width), h = s.let(height);
  Expr en_gm = s.let(enablegradientmask), rev_gm = s.let(gradientmaskreverse);
  UVExpr sp1 = s.inputs(startPoint1), ep1 = s.inputs(endPoint1);
  UVExpr sp2 = s.inputs(startPoint2), ep2 = s.inputs(endPoint2);
  Expr asp = s.let(aspect);

  RGBA rescolor = detail::sample(s, s_texture, uv, 0xfu);
  Expr src_a = rescolor[3];

  Expr grad_on = (en_gm > 0.5f);
  detail::Stage s_gm;
  Expr g = detail::gradient_mask(s_gm, uv, sp1, ep1, sp2, ep2, asp);
  Expr g_rad = s_gm.mul(rad, Halide::select(rev_gm > 0.5f, s_gm.sub(1.0f, g), g));
  s.valid = s.valid && Halide::select(grad_on, s_gm.seal(s_gm.valid), Halide::cast<bool>(true));
  Expr gradientradius = s.let(Halide::select(grad_on, s_gm.seal(g_rad), rad));

  auto run_box = [&](detail::Stage &sb, const Sampler &tex, Expr scale_rad, Expr dim_div) -> std::pair<RGBA, Expr> {
    if (!tex) throw std::invalid_argument("missing circular_blur sampler");
    Expr w_s = sb.div(w, dim_div), h_s = sb.div(h, dim_div);
    Expr irad = Halide::cast<int32_t>(scale_rad);
    sb.valid = sb.valid && (irad <= max_radius);
    Expr r2 = sb.mul(scale_rad, scale_rad);
    RGBA sum{Expr(0.0f), Expr(0.0f), Expr(0.0f), Expr(0.0f)};
    Expr cnt = Expr(0);
    for (int ix = -max_radius; ix <= max_radius; ++ix) {
      for (int iy = -max_radius; iy <= max_radius; ++iy) {
        int dist_i = ix * ix + iy * iy;
        if (dist_i > max_radius * max_radius) continue;
        Expr dist = Expr(float(dist_i));
        Expr in_box = (Expr(ix) >= -irad) && (Expr(ix) <= irad) && (Expr(iy) >= -irad) && (Expr(iy) <= irad) && (dist <= r2);
        Expr ox = Halide::strict_float(Expr(float(ix)) / w_s);
        Expr oy = Halide::strict_float(Expr(float(iy)) / h_s);
        Expr su_raw = Halide::strict_float(uv[0] + ox);
        Expr sv_raw = Halide::strict_float(uv[1] + oy);
        Expr su = Halide::clamp(su_raw, 0.0f, 1.0f);
        Expr sv = Halide::clamp(sv_raw, 0.0f, 1.0f);
        RGBA tap = tex(su, sv);
        uv_remap::detail::types(tap);
        Expr coord_ok = !Halide::is_nan(ox) && !Halide::is_inf(ox) &&
                        !Halide::is_nan(oy) && !Halide::is_inf(oy) &&
                        !Halide::is_nan(su_raw) && !Halide::is_inf(su_raw) &&
                        !Halide::is_nan(sv_raw) && !Halide::is_inf(sv_raw);
        Expr tap_ok = Halide::cast<bool>(true);
        for (int c = 0; c < 4; ++c)
          tap_ok = tap_ok && !Halide::is_nan(tap[c]) && !Halide::is_inf(tap[c]);
        sb.valid = sb.valid && (!in_box || (coord_ok && tap_ok));
        for (int c = 0; c < 4; ++c)
          sum[c] = Halide::strict_float(sum[c] + Halide::select(in_box, tap[c], 0.0f));
        cnt = cnt + Halide::select(in_box, 1, 0);
      }
    }
    for (int c = 0; c < 4; ++c) {
      sb.valid = sb.valid && !Halide::is_nan(sum[c]) && !Halide::is_inf(sum[c]);
      sum[c] = sb.let(sum[c]);
    }
    return {sum, sb.seal(cnt)};
  };

  RGBA color_sum{Expr(0.0f), Expr(0.0f), Expr(0.0f), Expr(0.0f)};
  Expr sample_count = Expr(0);
  if (lightsource_bokeh) {
    Expr b8 = (gradientradius > 48.0f);
    Expr b4 = (!b8) && (gradientradius > 16.0f);
    Expr b2 = (!b8) && (!b4) && (gradientradius > 8.0f);
    Expr b1 = (!b8) && (!b4) && (!b2);
    detail::Stage s8, s4, s2, s1;
    auto [sum8, cnt8] = run_box(s8, s_oneeighthtexture, s8.div(gradientradius, 8.0f), Expr(8.0f));
    auto [sum4, cnt4] = run_box(s4, s_onefourthtexture, s4.div(gradientradius, 4.0f), Expr(4.0f));
    auto [sum2, cnt2] = run_box(s2, s_halftexture, s2.div(gradientradius, 2.0f), Expr(2.0f));
    auto [sum1, cnt1] = run_box(s1, s_texture, gradientradius, Expr(1.0f));
    s.valid = s.valid && Halide::select(b8, s8.seal(s8.valid),
                                        Halide::select(b4, s4.seal(s4.valid),
                                                       Halide::select(b2, s2.seal(s2.valid), s1.seal(s1.valid))));
    for (int c = 0; c < 4; ++c)
      color_sum[c] = s.let(Halide::select(b8, s8.seal(sum8[c]),
                                          Halide::select(b4, s4.seal(sum4[c]),
                                                         Halide::select(b2, s2.seal(sum2[c]), s1.seal(sum1[c])))));
    sample_count = Halide::select(b8, cnt8, Halide::select(b4, cnt4, Halide::select(b2, cnt2, cnt1)));
  } else {
    detail::Stage s0;
    auto [sum0, cnt0] = run_box(s0, s_texture, gradientradius, Expr(1.0f));
    s.valid = s.valid && s0.seal(s0.valid);
    for (int c = 0; c < 4; ++c) color_sum[c] = s0.seal(sum0[c]);
    sample_count = cnt0;
  }

  Expr low_cnt = (sample_count <= 1);
  if (lightsource_bokeh) {
    RGBA hm = detail::sample(s, s_hightlightmask, uv, 0x1u);
    Expr factor = hm[0];
    detail::Stage s_avg;
    Expr fcnt = s_avg.let(Halide::cast<float>(sample_count));
    RGBA avg;
    for (int c = 0; c < 3; ++c) {
      Expr q = s_avg.div(color_sum[c], fcnt);
      avg[c] = s_avg.let(Halide::clamp(s_avg.mul(q, factor), 0.0f, 1.0f));
    }
    avg[3] = s_avg.let(Halide::clamp(src_a, 0.0f, 1.0f));
    s.valid = s.valid && Halide::select(low_cnt, Halide::cast<bool>(true), s_avg.seal(s_avg.valid));
    RGBA out;
    for (int c = 0; c < 4; ++c)
      out[c] = s.let(Halide::select(low_cnt, rescolor[c], s_avg.seal(avg[c])));
    return detail::finish(s, out);
  }

  detail::Stage s_avg;
  Expr fcnt = s_avg.let(Halide::cast<float>(sample_count));
  RGBA avg;
  for (int c = 0; c < 4; ++c) avg[c] = s_avg.div(color_sum[c], fcnt);
  s.valid = s.valid && Halide::select(low_cnt, Halide::cast<bool>(true), s_avg.seal(s_avg.valid));
  RGBA out;
  for (int c = 0; c < 4; ++c)
    out[c] = s.let(Halide::select(low_cnt, rescolor[c], s_avg.seal(avg[c])));
  return detail::finish(s, out);
}

// MultiDirectionalGlow.frag:
// 8 directional Gaussian blurs + screenBlend, with `max_steps` in [1, 16] bounding `abs(u_strength * 0.25)`.
inline Result multi_directional_glow(const Sampler &inputTexture,
                                     UVExpr v_texcoord,
                                     Expr u_strength,
                                     Expr u_number,
                                     Expr u_angle,
                                     RGBA u_ScreenParams,
                                     const std::array<Expr, 8> &u_dirCoeffs,
                                     int max_steps) {
  if (max_steps < 1 || max_steps > 16)
    throw std::invalid_argument("MultiDirectionalGlow max_steps must be in [1, 16]");
  uv_remap::detail::types(v_texcoord);
  uv_remap::detail::f32_type(u_strength);
  uv_remap::detail::f32_type(u_number);
  uv_remap::detail::f32_type(u_angle);
  uv_remap::detail::types(u_ScreenParams);
  uv_remap::detail::types(u_dirCoeffs);

  constexpr float kPi = 3.1415926f;

  detail::Stage s;
  UVExpr uv = s.inputs(v_texcoord);
  Expr strength = s.let(u_strength);
  Expr number = s.let(u_number);
  Expr angle = s.let(u_angle);
  Expr sp_x = s.let(u_ScreenParams[0]), sp_y = s.let(u_ScreenParams[1]);
  std::array<Expr, 8> coeffs = s.inputs(u_dirCoeffs);

  Expr rescale = s.div(s.let(Halide::min(sp_x, sp_y)), 720.0f);
  UVExpr screenSize{s.div(sp_x, rescale), s.div(sp_y, rescale)};

  Expr theta = s.div(s.mul(angle, kPi), 180.0f);
  Expr cosT = s.let(Halide::cos(theta));
  Expr sinT = s.let(Halide::sin(theta));
  auto rot_dir = [&](float dx, float dy) -> UVExpr {
    // GLSL uv * mat2(cos, -sin, sin, cos)
    return {s.add(s.mul(dx, cosT), s.mul(dy, sinT)),
            s.add(s.mul(dx, s.let(-sinT)), s.mul(dy, cosT))};
  };

  auto normpdf = [](detail::Stage &sg, Expr x, Expr sigma) -> Expr {
    Expr x2 = sg.mul(x, x);
    Expr s2 = sg.mul(sigma, sigma);
    Expr arg = sg.div(sg.mul(-0.5f, x2), s2);
    return sg.div(sg.mul(0.4f, sg.let(Halide::exp(arg))), sigma);
  };

  Expr s_val = s.mul(strength, 0.25f);
  Expr abs_s = s.let(Halide::abs(s_val));
  s.valid = s.valid && (abs_s <= float(max_steps));

  auto gaussian_blur = [&](Expr coeff, float dx, float dy) -> RGBA {
    UVExpr r = rot_dir(dx, dy);
    UVExpr dir{s.div(s.mul(coeff, r[0]), screenSize[0]),
               s.div(s.mul(coeff, r[1]), screenSize[1])};
    Expr sigma = Expr(4.0f);
    Expr weight0 = normpdf(s, Expr(0.0f), sigma);
    UVExpr unit_uv{s.mul(dir[0], 4.0f), s.mul(dir[1], 4.0f)};
    RGBA cur = detail::sample(s, inputTexture, uv, 0xfu);
    RGBA center;
    for (int c = 0; c < 4; ++c) {
      Expr gc = detail::pow_pos(s, cur[c], Expr(1.0f));
      center[c] = s.mul(gc, weight0);
    }
    RGBA sum{Expr(0.0f), Expr(0.0f), Expr(0.0f), Expr(0.0f)};
    Expr sum_weight = weight0;
    for (int i = 1; i <= max_steps; ++i) {
      Expr take = (Expr(float(i)) <= abs_s);
      detail::Stage sl;
      UVExpr cur_uv{sl.add(uv[0], sl.mul(Expr(float(i)), unit_uv[0])),
                    sl.add(uv[1], sl.mul(Expr(float(i)), unit_uv[1]))};
      RGBA rc = detail::sample(sl, inputTexture, cur_uv, 0xfu);
      Expr w = normpdf(sl, sl.mul(sl.div(Expr(float(i)), s_val), 15.0f), sigma);
      s.valid = s.valid && Halide::select(take, sl.seal(sl.valid), Halide::cast<bool>(true));
      for (int c = 0; c < 4; ++c) {
        Expr rg = detail::pow_pos(sl, rc[c], Expr(1.0f));
        sum[c] = s.let(Halide::select(take, s.add(sum[c], sl.seal(sl.mul(rg, w))), sum[c]));
      }
      sum_weight = s.let(Halide::select(take, s.add(sum_weight, sl.seal(w)), sum_weight));
    }
    RGBA out;
    for (int c = 0; c < 4; ++c) {
      Expr g = s.div(s.add(center[c], sum[c]), sum_weight);
      out[c] = detail::pow_pos(s, g, Expr(1.0f));
    }
    return out;
  };

  auto screen_blend = [&](const RGBA &base, const RGBA &layer) -> RGBA {
    RGBA out;
    for (int c = 0; c < 4; ++c)
      out[c] = s.sub(1.0f, s.mul(s.sub(1.0f, base[c]), s.sub(1.0f, layer[c])));
    return out;
  };

  RGBA bL = gaussian_blur(coeffs[0],  1.0f,  0.0f);
  RGBA bR = gaussian_blur(coeffs[1], -1.0f,  0.0f);
  RGBA bD = gaussian_blur(coeffs[2],  0.0f,  1.0f);
  RGBA bU = gaussian_blur(coeffs[3],  0.0f, -1.0f);
  RGBA bUL = gaussian_blur(coeffs[4],  1.0f, -1.0f);
  RGBA bUR = gaussian_blur(coeffs[5], -1.0f, -1.0f);
  RGBA bDL = gaussian_blur(coeffs[6],  1.0f,  1.0f);
  RGBA bDR = gaussian_blur(coeffs[7], -1.0f,  1.0f);

  RGBA blurColor = screen_blend(screen_blend(screen_blend(bU, bD), bL), bR);
  RGBA blurColor1 = screen_blend(blurColor, bUL);
  blurColor1 = screen_blend(blurColor1, bUR);
  blurColor1 = screen_blend(blurColor1, bDL);
  blurColor1 = screen_blend(blurColor1, bDR);
  blurColor1 = screen_blend(blurColor1, detail::sample(s, inputTexture, uv, 0xfu));

  Expr stp = Halide::select(number < 0.5f, 0.0f, 1.0f);
  RGBA out;
  for (int c = 0; c < 4; ++c)
    out[c] = detail::mix(s, blurColor[c], blurColor1[c], stp);
  return detail::finish(s, out);
}

// BgShadowAnchor.frag:
// Aspect-normalized Chebyshev box around center; outputs vec4(1, 0, 0, 0.5) if dist <= 0, else discards.
inline Result bg_shadow_anchor(UVExpr frag_coord,
                               UVExpr center,
                               Expr radius,
                               Expr width,
                               Expr height) {
  uv_remap::detail::types(frag_coord);
  uv_remap::detail::types(center);
  uv_remap::detail::f32_type(radius);
  uv_remap::detail::f32_type(width);
  uv_remap::detail::f32_type(height);

  detail::Stage s;
  UVExpr fc = s.inputs(frag_coord);
  UVExpr ctr = s.inputs(center);
  Expr rad = s.let(radius);
  Expr w = s.let(width), h = s.let(height);

  Expr aspect = s.div(w, h);
  Expr px = s.div(fc[0], w);
  Expr py = s.div(s.div(fc[1], h), aspect);
  Expr ocx = ctr[0];
  Expr ocy = s.div(ctr[1], aspect);

  Expr half_r = s.mul(rad, 0.5f);
  Expr dx = s.sub(s.let(Halide::abs(s.sub(px, ocx))), half_r);
  Expr dy = s.sub(s.let(Halide::abs(s.sub(py, ocy))), half_r);
  Expr dist = s.let(Halide::max(dx, dy));
  Expr discarded = (dist > 0.0f);
  RGBA out{
      s.let(Halide::select(discarded, 0.0f, 1.0f)),
      Expr(0.0f),
      Expr(0.0f),
      s.let(Halide::select(discarded, 0.0f, 0.5f))};
  return detail::finish(s, out, discarded);
}
} // namespace pixelmaster::graph::effect_vignette_glow_consumers
