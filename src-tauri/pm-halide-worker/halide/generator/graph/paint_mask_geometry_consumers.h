#pragma once
#include "uv_remap.h"
#include <stdexcept>

// Exact provided-input bodies of glsl/glsl/Paint/AILensBlurMap.frag,
// glsl/glsl/Paint/SmartSelectBrushPreview.frag,
// glsl/glsl/Paint/MaskGeometry.frag and glsl/glsl/Paint/MaskGeometryV2.frag.
// All samplers, varyings, fragCoord, rotateMat and scalar/bool/int/vec/array uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::paint_mask_geometry_consumers {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Matrix2;
using uv_remap::Sampler;

enum class AILensBlurMode { Default, Add, Sub, Mask };
enum class EllipseFeatherBand { None, F0_2, F3_5, F5_9, F9_17, F17_25, F25_37, F37_50, F50_75, F75_100 };
enum class CircleFeatherBand { None, F0_9, F9_16, F16_25, F25_37, F37_50, F50_75, F75_100 };

// Read `valid` on the host after device completion. The source fragments have
// no discard and no device-side requirement.
struct Result { RGBA rgba; Expr valid; };

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error("paint_mask_geometry_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;
using RGB = std::array<Expr, 3>;

inline void i32_type(const Expr &x) {
  if (!x.defined() || x.type() != Halide::Int(32))
    throw std::invalid_argument("paint_mask_geometry_consumers expects scalar Int32 uniform");
}

inline void bool_type(const Expr &x) {
  if (!x.defined() || x.type() != Halide::Bool())
    throw std::invalid_argument("paint_mask_geometry_consumers expects scalar Bool uniform");
}

inline void validate(AILensBlurMode m) {
  if (m != AILensBlurMode::Default && m != AILensBlurMode::Add &&
      m != AILensBlurMode::Sub && m != AILensBlurMode::Mask)
    throw std::invalid_argument("invalid AILensBlurMode");
}

inline void validate(EllipseFeatherBand b) {
  if (int(b) < int(EllipseFeatherBand::None) || int(b) > int(EllipseFeatherBand::F75_100))
    throw std::invalid_argument("invalid EllipseFeatherBand");
}

inline void validate(CircleFeatherBand b) {
  if (int(b) < int(CircleFeatherBand::None) || int(b) > int(CircleFeatherBand::F75_100))
    throw std::invalid_argument("invalid CircleFeatherBand");
}

// All four callback components must be scalar F32. Pass Stage-bound Variables
// uv[0], uv[1] directly to avoid exponential Let-tree duplication.
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing paint/mask/geometry consumer sampler");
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

inline Expr smoothstep(Stage &s, Expr edge0, Expr edge1, Expr x) {
  Expr t = s.let(Halide::clamp(s.div(s.sub(x, edge0), s.sub(edge1, edge0)), 0.0f, 1.0f));
  return s.mul(s.mul(t, t), s.sub(3.0f, s.mul(2.0f, t)));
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

inline Expr sqrt_pos(Stage &s, Expr x) {
  Expr ux = s.let(x);
  s.valid = s.valid && (ux >= 0.0f);
  return s.let(Halide::sqrt(Halide::max(ux, 0.0f)));
}

inline Expr msign(Expr x) {
  return Halide::select(x < 0.0f, -1.0f, 1.0f);
}

inline Expr glsl_sign(Expr x) {
  return Halide::select(x > 0.0f, 1.0f, Halide::select(x < 0.0f, -1.0f, 0.0f));
}

inline UVExpr mat2_mul_vec2(Stage &s, const Matrix2 &m, const UVExpr &v) {
  // GLSL column-major mat2(m00, m10, m01, m11) * vec2(x, y)
  return {
      s.add(s.mul(m[0], v[0]), s.mul(m[2], v[1])),
      s.add(s.mul(m[1], v[0]), s.mul(m[3], v[1]))};
}

inline Expr sd_ellipse(Stage &s, UVExpr p_in, UVExpr ab_in) {
  Expr diff_ab = s.let(Halide::abs(s.sub(ab_in[0], ab_in[1])));
  Expr is_circ = (diff_ab < 0.00001f);

  Stage s_c;
  Expr circ_d = s_c.sub(s_c.let(Halide::sqrt(Halide::max(s_c.add(s_c.mul(p_in[0], p_in[0]), s_c.mul(p_in[1], p_in[1])), 0.0f))), ab_in[0]);

  Stage s_e;
  Expr px0 = s_e.let(Halide::abs(p_in[0])), py0 = s_e.let(Halide::abs(p_in[1]));
  Expr swap_xy = (px0 > py0);
  Expr px = s_e.let(Halide::select(swap_xy, py0, px0));
  Expr py = s_e.let(Halide::select(swap_xy, px0, py0));
  Expr abx = s_e.let(Halide::select(swap_xy, ab_in[1], ab_in[0]));
  Expr aby = s_e.let(Halide::select(swap_xy, ab_in[0], ab_in[1]));

  Expr l = s_e.sub(s_e.mul(aby, aby), s_e.mul(abx, abx));
  Expr m = s_e.div(s_e.mul(abx, px), l);
  Expr n = s_e.div(s_e.mul(aby, py), l);
  Expr m2 = s_e.mul(m, m), n2 = s_e.mul(n, n);
  Expr c = s_e.mul(s_e.sub(s_e.add(m2, n2), 1.0f), 0.3333333333f);
  Expr c3 = s_e.mul(s_e.mul(c, c), c);
  Expr d = s_e.add(c3, s_e.mul(m2, n2));
  Expr q = s_e.add(d, s_e.mul(m2, n2));
  Expr g = s_e.add(m, s_e.mul(m, n2));

  Expr d_neg = (d < 0.0f);
  Stage s_neg, s_pos;
  // d < 0 branch
  Expr q_c3 = s_neg.div(q, c3);
  Expr acos_arg = s_neg.let(Halide::min(q_c3, 1.0f));
  s_neg.valid = s_neg.valid && (acos_arg >= -1.0f);
  Expr h_neg = s_neg.mul(s_neg.let(Halide::acos(Halide::clamp(acos_arg, -1.0f, 1.0f))), 0.3333333333f);
  Expr sv = s_neg.add(s_neg.let(Halide::cos(h_neg)), 2.0f);
  Expr tv = s_neg.mul(s_neg.let(Halide::sin(h_neg)), 1.732051f);
  Expr rx_neg = sqrt_pos(s_neg, s_neg.sub(m2, s_neg.mul(c, s_neg.add(sv, tv))));
  Expr ry_neg = sqrt_pos(s_neg, s_neg.sub(m2, s_neg.mul(c, s_neg.sub(sv, tv))));
  Expr co_neg = s_neg.add(s_neg.add(ry_neg, s_neg.mul(glsl_sign(l), rx_neg)),
                          s_neg.div(s_neg.let(Halide::abs(g)), s_neg.mul(rx_neg, ry_neg)));

  // d >= 0 branch
  Expr h_pos = s_pos.mul(s_pos.mul(2.0f, m), s_pos.mul(n, sqrt_pos(s_pos, d)));
  Expr qph = s_pos.add(q, h_pos), qmh = s_pos.sub(q, h_pos);
  Expr sp = s_pos.mul(msign(qph), pow_pos(s_pos, s_pos.let(Halide::abs(qph)), Expr(0.3333333333f)));
  Expr tp = s_pos.mul(msign(qmh), pow_pos(s_pos, s_pos.let(Halide::abs(qmh)), Expr(0.3333333333f)));
  Expr rx_pos = s_pos.add(s_pos.sub(-s_pos.add(sp, tp), s_pos.mul(c, 4.0f)), s_pos.mul(2.0f, m2));
  Expr ry_pos = s_pos.mul(s_pos.sub(sp, tp), s_pos.let(Halide::sqrt(3.0f)));
  Expr rm = sqrt_pos(s_pos, s_pos.add(s_pos.mul(rx_pos, rx_pos), s_pos.mul(ry_pos, ry_pos)));
  Expr co_pos = s_pos.add(s_pos.div(ry_pos, sqrt_pos(s_pos, s_pos.sub(rm, rx_pos))),
                          s_pos.div(s_pos.mul(2.0f, g), rm));

  s_e.valid = s_e.valid && Halide::select(d_neg, s_neg.seal(s_neg.valid), s_pos.seal(s_pos.valid));
  Expr co0 = s_e.let(Halide::select(d_neg, s_neg.seal(co_neg), s_pos.seal(co_pos)));
  Expr co = s_e.mul(s_e.sub(co0, m), 0.5f);
  Expr si = sqrt_pos(s_e, s_e.let(Halide::max(s_e.sub(1.0f, s_e.mul(co, co)), 0.0f)));
  Expr rx_f = s_e.mul(abx, co), ry_f = s_e.mul(aby, si);
  Expr dx_f = s_e.sub(rx_f, px), dy_f = s_e.sub(ry_f, py);
  Expr len_rp = sqrt_pos(s_e, s_e.add(s_e.mul(dx_f, dx_f), s_e.mul(dy_f, dy_f)));
  Expr ell_d = s_e.mul(len_rp, msign(s_e.sub(py, ry_f)));

  s.valid = s.valid && Halide::select(is_circ, s_c.seal(s_c.valid), s_e.seal(s_e.valid));
  return s.let(Halide::select(is_circ, s_c.seal(circ_d), s_e.seal(ell_d)));
}

inline Result finish(Stage &s, RGBA rgba) {
  for (auto &v : rgba) v = s.seal(v);
  return {rgba, s.seal(s.valid)};
}
} // namespace detail

// AILensBlurMap.frag:
// Default, AILensBlur_Add, AILensBlur_Sub, AILensBlur_Mask modes.
inline Result ai_lens_blur_map(AILensBlurMode mode,
                               const Sampler &s_tempFrameTexture,
                               const Sampler &s_lastFrameTexture,
                               UVExpr v_texcoordSrc,
                               Expr u_leftFocus,
                               Expr u_rightFocus,
                               Expr u_alpha) {
  detail::validate(mode);
  uv_remap::detail::types(v_texcoordSrc);
  uv_remap::detail::f32_type(u_leftFocus);
  uv_remap::detail::f32_type(u_rightFocus);
  uv_remap::detail::f32_type(u_alpha);

  detail::Stage s;
  UVExpr uv = s.inputs(v_texcoordSrc);
  Expr lf = s.let(u_leftFocus);
  Expr rf = s.let(u_rightFocus);
  Expr alpha = s.let(u_alpha);

  unsigned temp_mask = (mode == AILensBlurMode::Mask) ? 0xfu : 0x1u;
  unsigned last_mask = (mode == AILensBlurMode::Mask) ? 0x1u : 0x3u;
  RGBA tempColor = detail::sample(s, s_tempFrameTexture, uv, temp_mask);
  RGBA lastColor = detail::sample(s, s_lastFrameTexture, uv, last_mask);

  if (mode == AILensBlurMode::Default) {
    return detail::finish(s, {Expr(0.0f), Expr(0.0f), Expr(0.0f), Expr(1.0f)});
  }

  Expr tempR = tempColor[0];
  Expr lastR = lastColor[0];
  Expr temp2 = s.div(s.add(lf, rf), 2.0f);

  if (mode == AILensBlurMode::Add) {
    Expr temp = s.mul(alpha, tempR);
    Expr one_minus_rf = s.sub(1.0f, rf);
    Expr temp_ge_05 = (temp >= 0.5f);

    detail::Stage s_ge05;
    Expr pow_t = detail::pow_pos(s_ge05, s_ge05.mul(s_ge05.sub(temp, 0.5f), s_ge05.div(1.0f, 0.5f)), Expr(3.0f));
    Expr br_lf_ge = s_ge05.sub(lf, s_ge05.mul(pow_t, lf));
    Expr br_rf_ge = s_ge05.add(rf, s_ge05.mul(pow_t, one_minus_rf));

    detail::Stage s_lt05;
    Expr br_lf_lt = s_lt05.sub(lastR, s_lt05.mul(s_lt05.div(temp, 0.5f), s_lt05.sub(lastR, lf)));
    Expr br_rf_lt = s_lt05.add(lastR, s_lt05.mul(s_lt05.div(temp, 0.5f), s_lt05.sub(rf, lastR)));

    s.valid = s.valid && Halide::select(temp_ge_05, s_ge05.seal(s_ge05.valid), s_lt05.seal(s_lt05.valid));
    Expr br_lf = s.let(Halide::select(temp_ge_05, s_ge05.seal(br_lf_ge), s_lt05.seal(br_lf_lt)));
    Expr br_rf = s.let(Halide::select(temp_ge_05, s_ge05.seal(br_rf_ge), s_lt05.seal(br_rf_lt)));

    Expr gt_branch = Halide::select(
        s.sub(lf, one_minus_rf) > 0.1f, br_lf,
        Halide::select(lastR < rf, br_rf, s.add(lastR, s.mul(temp, s.sub(1.0f, lastR)))));
    Expr le_branch = Halide::select(
        s.sub(one_minus_rf, lf) > 0.1f, br_rf,
        Halide::select(lastR > lf, br_lf, s.sub(lastR, s.mul(temp, lastR))));

    Expr raw_r = s.let(Halide::select(lastR > temp2, gt_branch, le_branch));
    Expr out_r = s.let(Halide::select(temp > 0.0f, raw_r, lastR));
    Expr out_g = s.let(Halide::max(lastColor[1], temp));
    return detail::finish(s, {out_r, out_g, Expr(0.0f), Expr(1.0f)});
  }

  if (mode == AILensBlurMode::Sub) {
    Expr temp = s.mul(alpha, tempR);
    Expr temp_ge_09 = (temp >= 0.9f);

    detail::Stage s_ge;
    Expr gt_ge = s_ge.sub(rf, s_ge.mul(s_ge.mul(s_ge.sub(temp, 0.9f), 10.0f), s_ge.sub(rf, temp2)));
    Expr le_ge = s_ge.add(lf, s_ge.mul(s_ge.mul(s_ge.sub(temp, 0.9f), 10.0f), s_ge.sub(temp2, lf)));
    Expr raw_ge = s_ge.let(Halide::select(lastR > temp2, gt_ge, le_ge));

    detail::Stage s_pow;
    Expr base_sub = s_pow.sub(1.0f, s_pow.div(temp, 0.9f));
    Expr p6 = detail::pow_pos(s_pow, base_sub, Expr(6.0f));
    Expr one_minus_p6 = s_pow.sub(1.0f, p6);
    Expr gt_lt = s_pow.sub(lastR, s_pow.mul(one_minus_p6, s_pow.sub(lastR, rf)));
    Expr le_lt = s_pow.add(lastR, s_pow.mul(one_minus_p6, s_pow.sub(lf, lastR)));
    Expr raw_lt = s_pow.let(Halide::select(lastR > temp2, gt_lt, le_lt));

    s.valid = s.valid && Halide::select(temp_ge_09, s_ge.seal(s_ge.valid), s_pow.seal(s_pow.valid));
    Expr raw_r = s.let(Halide::select(temp_ge_09, s_ge.seal(raw_ge), s_pow.seal(raw_lt)));
    Expr out_r = s.let(Halide::select(temp > 0.0f, raw_r, lastR));
    Expr out_g = s.let(Halide::max(lastColor[1], temp));
    return detail::finish(s, {out_r, out_g, Expr(0.0f), Expr(1.0f)});
  }

  // AILensBlur_Mask:
  Expr tr_m = s.add(0.60f, s.mul(0.06f, alpha));
  Expr t2_m = s.sub(2.0f, lastR);
  Expr t_m = s.let(Halide::min(1.0f, s.mul(lastR, t2_m)));
  Expr scale_gb = s.sub(0.25f, s.mul(t_m, 0.05f));
  detail::RGB lc_rgb{tr_m, s.mul(tempColor[1], scale_gb), s.mul(tempColor[2], scale_gb)};
  Expr pos_last = (lastR > 0.0f);
  RGBA out;
  for (int k = 0; k < 3; ++k) {
    Expr mixed = detail::mix(s, tempColor[k], lc_rgb[k], t_m);
    out[k] = s.let(Halide::select(pos_last, mixed, tempColor[k]));
  }
  out[3] = s.let(Halide::select(pos_last, 1.0f, tempColor[3]));
  return detail::finish(s, out);
}

// SmartSelectBrushPreview.frag:
inline Result smart_select_brush_preview(const Sampler &s_originalTexture,
                                         const Sampler &s_alphaMaskTexture,
                                         const Sampler &s_hoverMask,
                                         const Sampler &s_warp,
                                         const Sampler &s_drawingMask,
                                         UVExpr v_texcoordOutOriginal,
                                         Expr u_bDrawingMaskInvert,
                                         Expr u_bUseHover,
                                         Expr u_bUseWarp,
                                         Expr u_bShowMask,
                                         Expr u_nRenderKind,
                                         Expr u_bIsAdd,
                                         Expr u_bIsDraw) {
  if (!s_originalTexture || !s_alphaMaskTexture || !s_hoverMask || !s_warp || !s_drawingMask)
    throw std::invalid_argument("missing SmartSelectBrushPreview sampler");
  uv_remap::detail::types(v_texcoordOutOriginal);
  detail::bool_type(u_bDrawingMaskInvert);
  detail::bool_type(u_bUseHover);
  detail::bool_type(u_bUseWarp);
  detail::bool_type(u_bShowMask);
  detail::i32_type(u_nRenderKind);
  detail::bool_type(u_bIsAdd);
  detail::bool_type(u_bIsDraw);

  detail::Stage s;
  UVExpr uv = s.inputs(v_texcoordOutOriginal);
  RGBA bgColor = detail::sample(s, s_originalTexture, uv, 0xfu);

  detail::Stage s_wp;
  RGBA wp = detail::sample(s_wp, s_warp, uv, 0x3u);
  UVExpr wp_uv{s_wp.add(uv[0], wp[0]), s_wp.add(uv[1], wp[1])};
  s.valid = s.valid && Halide::select(u_bUseWarp, s_wp.seal(s_wp.valid), Halide::cast<bool>(true));
  UVExpr warpedUV{
      s.let(Halide::select(u_bUseWarp, s_wp.seal(wp_uv[0]), uv[0])),
      s.let(Halide::select(u_bUseWarp, s_wp.seal(wp_uv[1]), uv[1]))};

  detail::Stage s_mk;
  RGBA mk_s = detail::sample(s_mk, s_alphaMaskTexture, warpedUV, 0x1u);
  s.valid = s.valid && Halide::select(u_bShowMask, s_mk.seal(s_mk.valid), Halide::cast<bool>(true));
  Expr maskVal = s.let(Halide::select(u_bShowMask, s_mk.seal(mk_s[0]), 0.0f));

  detail::Stage s_hv;
  RGBA hv_s = detail::sample(s_hv, s_hoverMask, warpedUV, 0x1u);
  s.valid = s.valid && Halide::select(u_bUseHover, s_hv.seal(s_hv.valid), Halide::cast<bool>(true));
  Expr hoverVal = s.let(Halide::select(u_bUseHover, s_hv.seal(hv_s[0]), 0.0f));

  Expr diff_ad = (u_bIsAdd != u_bIsDraw);
  Expr hv_pos = (hoverVal > 0.0f);

  // Kind 0
  detail::Stage s_k0;
  Expr k0_alpha = s_k0.mul(maskVal, 0.53f);
  Expr wb = hoverVal;
  Expr wr = s_k0.mul(maskVal, s_k0.sub(1.0f, hoverVal));
  Expr wt = s_k0.add(hoverVal, wr);
  Expr wt_gt = (wt > 0.001f);
  detail::Stage s_wdiv;
  detail::RGB cmix_div{
      s_wdiv.div(s_wdiv.add(s_wdiv.mul(0.0235f, wb), s_wdiv.mul(1.0f, wr)), wt),
      s_wdiv.div(s_wdiv.mul(0.4275f, wb), wt),
      s_wdiv.div(s_wdiv.mul(0.8314f, wb), wt)};
  s_k0.valid = s_k0.valid && Halide::select(hv_pos && diff_ad && wt_gt, s_wdiv.seal(s_wdiv.valid), Halide::cast<bool>(true));
  RGBA k0_mask{
      s_k0.let(Halide::select(hv_pos && diff_ad,
                              Halide::select(wt_gt, s_wdiv.seal(cmix_div[0]), 1.0f), 1.0f)),
      s_k0.let(Halide::select(hv_pos && diff_ad,
                              Halide::select(wt_gt, s_wdiv.seal(cmix_div[1]), 0.0f), 0.0f)),
      s_k0.let(Halide::select(hv_pos && diff_ad,
                              Halide::select(wt_gt, s_wdiv.seal(cmix_div[2]), 0.0f), 0.0f)),
      Expr(1.0f)};
  Expr k0_a_diff = detail::mix(s_k0, k0_alpha, Expr(0.45f), hoverVal);
  Expr k0_a_same = s_k0.let(Halide::select(
      maskVal > 0.0f,
      s_k0.let(Halide::min(s_k0.add(k0_alpha, s_k0.mul(hoverVal, 0.25f)), 0.70f)),
      s_k0.mul(hoverVal, 0.25f)));
  Expr k0_ca = s_k0.let(Halide::select(hv_pos, Halide::select(diff_ad, k0_a_diff, k0_a_same), k0_alpha));
  RGBA k0_out;
  for (int c = 0; c < 4; ++c) k0_out[c] = detail::mix(s_k0, bgColor[c], k0_mask[c], k0_ca);

  // Kind 1
  detail::Stage s_k1;
  RGBA k1_mask{
      Halide::select(hv_pos && diff_ad, 0.0235f, 1.0f),
      Halide::select(hv_pos && diff_ad, 0.4275f, 0.0f),
      Halide::select(hv_pos && diff_ad, 0.8314f, 0.0f),
      Expr(1.0f)};
  Expr k1_a_same = s_k1.let(Halide::select(
      maskVal > 0.0f,
      detail::mix(s_k1, s_k1.mul(hoverVal, 0.25f), s_k1.mul(hoverVal, 0.53f), maskVal),
      s_k1.mul(hoverVal, 0.25f)));
  Expr k1_ca = s_k1.let(Halide::select(hv_pos, Halide::select(diff_ad, s_k1.mul(hoverVal, 0.45f), k1_a_same), 0.0f));
  RGBA k1_out;
  for (int c = 0; c < 4; ++c) k1_out[c] = detail::mix(s_k1, bgColor[c], k1_mask[c], k1_ca);

  // Kind 2
  detail::Stage s_k2;
  RGBA dw_s = detail::sample(s_k2, s_drawingMask, warpedUV, 0x1u);
  Expr dw = s_k2.let(Halide::select(u_bDrawingMaskInvert, s_k2.sub(1.0f, dw_s[0]), dw_s[0]));
  Expr dw_hv = s_k2.let(Halide::select(
      hv_pos,
      Halide::select(u_bIsDraw, s_k2.let(Halide::min(1.0f, s_k2.add(dw, hoverVal))),
                     s_k2.let(Halide::max(0.0f, s_k2.sub(dw, hoverVal)))),
      dw));
  Expr k2_ca = s_k2.let(Halide::select(
      u_bIsAdd,
      s_k2.let(Halide::min(0.53f, s_k2.mul(s_k2.add(maskVal, dw_hv), 0.53f))),
      s_k2.let(Halide::max(0.0f, s_k2.mul(s_k2.sub(maskVal, dw_hv), 0.53f)))));
  RGBA k2_mask{Expr(1.0f), Expr(0.0f), Expr(0.0f), Expr(1.0f)};
  RGBA k2_out;
  for (int c = 0; c < 4; ++c) k2_out[c] = detail::mix(s_k2, bgColor[c], k2_mask[c], k2_ca);

  // Kind 3
  detail::Stage s_k3;
  Expr k3_ca = s_k3.let(Halide::select(u_bUseHover, s_k3.mul(hoverVal, 0.53f), s_k3.mul(maskVal, 0.53f)));
  RGBA k3_out;
  for (int c = 0; c < 4; ++c) k3_out[c] = detail::mix(s_k3, bgColor[c], k2_mask[c], k3_ca);

  Expr is0 = (u_nRenderKind == 0), is1 = (u_nRenderKind == 1), is2 = (u_nRenderKind == 2), is3 = (u_nRenderKind == 3);
  s.valid = s.valid && Halide::select(is0, s_k0.seal(s_k0.valid),
                                      Halide::select(is1, s_k1.seal(s_k1.valid),
                                                     Halide::select(is2, s_k2.seal(s_k2.valid),
                                                                    Halide::select(is3, s_k3.seal(s_k3.valid), Halide::cast<bool>(true)))));
  RGBA out;
  for (int c = 0; c < 4; ++c)
    out[c] = s.let(Halide::select(is0, s_k0.seal(k0_out[c]),
                                  Halide::select(is1, s_k1.seal(k1_out[c]),
                                                 Halide::select(is2, s_k2.seal(k2_out[c]),
                                                                Halide::select(is3, s_k3.seal(k3_out[c]), bgColor[c])))));
  return detail::finish(s, out);
}

// MaskGeometry.frag:
// uGradientType 0 = ellipse SDF gradient, 1 = linear modifiedSmoothstep gradient.
inline Result mask_geometry(UVExpr fragCoord,
                            Matrix2 rotateMat,
                            UVExpr iResolution,
                            Expr uInvert,
                            Expr uGradientType,
                            Expr uXAxis1, Expr uYAxis1,
                            Expr uXAxis2, Expr uYAxis2,
                            UVExpr uCentralPoint,
                            UVExpr uGradientStartPoint,
                            UVExpr uGradientEndPoint,
                            Expr uGradientStart,
                            Expr uGradientEnd) {
  uv_remap::detail::types(fragCoord);
  uv_remap::detail::types(rotateMat);
  uv_remap::detail::types(iResolution);
  detail::i32_type(uInvert);
  detail::i32_type(uGradientType);
  uv_remap::detail::f32_type(uXAxis1);
  uv_remap::detail::f32_type(uYAxis1);
  uv_remap::detail::f32_type(uXAxis2);
  uv_remap::detail::f32_type(uYAxis2);
  uv_remap::detail::types(uCentralPoint);
  uv_remap::detail::types(uGradientStartPoint);
  uv_remap::detail::types(uGradientEndPoint);
  uv_remap::detail::f32_type(uGradientStart);
  uv_remap::detail::f32_type(uGradientEnd);

  detail::Stage s;
  UVExpr fc = s.inputs(fragCoord);
  Matrix2 rot = s.inputs(rotateMat);
  UVExpr res = s.inputs(iResolution);
  Expr aspect = s.div(res[0], res[1]);
  Expr inv_flag = (uInvert == 0);
  Expr is_ell = (uGradientType == 0);
  Expr is_lin = (uGradientType == 1);
  s.valid = s.valid && (is_ell || is_lin);

  // Ellipse branch
  detail::Stage s_e;
  UVExpr ctr = s_e.inputs(uCentralPoint);
  UVExpr uv_e0{
      s_e.sub(s_e.mul(s_e.sub(s_e.mul(fc[0], 2.0f), 1.0f), aspect), ctr[0]),
      s_e.sub(s_e.sub(s_e.mul(fc[1], 2.0f), 1.0f), ctr[1])};
  UVExpr uv_e = detail::mat2_mul_vec2(s_e, rot, uv_e0);
  Expr x1 = s_e.let(uXAxis1), y1 = s_e.let(uYAxis1), x2 = s_e.let(uXAxis2), y2 = s_e.let(uYAxis2);
  Expr scale_ra2 = s_e.sub(2.0f, s_e.div(x1, x2));
  UVExpr ra2{
      s_e.let(Halide::min(s_e.mul(x2, scale_ra2), s_e.mul(x2, 1.5f))),
      s_e.let(Halide::min(s_e.mul(y2, scale_ra2), s_e.mul(y2, 1.5f)))};
  Expr dInner = detail::sd_ellipse(s_e, uv_e, {x1, y1});
  Expr dOuter = detail::sd_ellipse(s_e, uv_e, ra2);

  Expr in_inner = (dInner < 0.0f);
  Expr in_outer = (!in_inner) && (dOuter < 0.0f);
  detail::Stage s_eo;
  Expr ratio_d = s_eo.div(dInner, s_eo.sub(dInner, dOuter));
  Expr t_ell = detail::smoothstep(s_eo, Expr(0.0f), Expr(1.0f), ratio_d);
  Expr col_eo = s_eo.sub(1.0f, t_ell);
  s_e.valid = s_e.valid && Halide::select(in_outer, s_eo.seal(s_eo.valid), Halide::cast<bool>(true));
  Expr col_ell = s_e.let(Halide::select(in_inner, 1.0f, Halide::select(in_outer, s_eo.seal(col_eo), 0.0f)));

  // Linear branch
  detail::Stage s_l;
  UVExpr uv_l0{s_l.mul(s_l.sub(s_l.mul(fc[0], 2.0f), 1.0f), aspect), s_l.sub(s_l.mul(fc[1], 2.0f), 1.0f)};
  UVExpr uv_l = detail::mat2_mul_vec2(s_l, rot, uv_l0);
  UVExpr sp = s_l.inputs(uGradientStartPoint), ep = s_l.inputs(uGradientEndPoint);
  Expr gs = s_l.let(uGradientStart), ge = s_l.let(uGradientEnd);
  Expr gvx = s_l.sub(ep[0], sp[0]), gvy = s_l.sub(ep[1], sp[1]);
  Expr px = s_l.sub(uv_l[0], sp[0]), py = s_l.sub(uv_l[1], sp[1]);
  Expr dot_gv = s_l.add(s_l.mul(gvx, gvx), s_l.mul(gvy, gvy));
  Expr t_lin = s_l.div(s_l.add(s_l.mul(px, gvx), s_l.mul(py, gvy)), dot_gv);
  Expr prop = s_l.let(Halide::clamp(t_lin, 0.0f, 1.0f));
  Expr ei = s_l.mul(gs, 3.0f), eo = s_l.mul(ge, 3.0f);
  Expr t_norm = s_l.let(Halide::clamp(prop, 0.0f, 1.0f));
  Expr t_ei = detail::pow_pos(s_l, t_norm, ei);
  Expr t_eo = detail::pow_pos(s_l, t_norm, eo);
  Expr mod_t = detail::mix(s_l, t_ei, t_eo, t_norm);
  Expr ss_lin = s_l.mul(s_l.mul(mod_t, mod_t), s_l.sub(3.0f, s_l.mul(2.0f, mod_t)));
  Expr col_lin = detail::mix(s_l, Expr(1.0f), Expr(0.0f), ss_lin);

  s.valid = s.valid && Halide::select(is_ell, s_e.seal(s_e.valid), s_l.seal(s_l.valid));
  Expr col = s.let(Halide::select(is_ell, s_e.seal(col_ell), s_l.seal(col_lin)));
  Expr out_c = s.let(Halide::select(inv_flag, col, s.sub(1.0f, col)));
  return detail::finish(s, {out_c, out_c, out_c, Expr(1.0f)});
}

// MaskGeometryV2.frag:
// uGradientType 0 = ellipse feather LUT, 1 = linear feather LUT, 2 = circle feather LUT.
inline Result mask_geometry_v2(EllipseFeatherBand ellipse_band,
                               CircleFeatherBand circle_band,
                               UVExpr fragCoord,
                               Matrix2 rotateMat,
                               UVExpr iResolution,
                               Expr uInvert,
                               Expr uGradientType,
                               Expr uXAxis2, Expr uYAxis2,
                               Expr ellipseFeather,
                               UVExpr uCentralPoint,
                               const std::array<Expr, 25> &ellipseUpperFeatherPixels,
                               const std::array<Expr, 25> &ellipseLowerFeatherPixels,
                               UVExpr uGradientStartPoint,
                               UVExpr uGradientEndPoint,
                               const std::array<Expr, 20> &linearFeatherPixels,
                               Expr centerWeight,
                               Expr radius,
                               UVExpr centerPos,
                               const std::array<Expr, 24> &circleUpperFeatherPixels,
                               const std::array<Expr, 24> &circleLowerFeatherPixels) {
  detail::validate(ellipse_band);
  detail::validate(circle_band);
  uv_remap::detail::types(fragCoord);
  uv_remap::detail::types(rotateMat);
  uv_remap::detail::types(iResolution);
  detail::i32_type(uInvert);
  detail::i32_type(uGradientType);
  uv_remap::detail::f32_type(uXAxis2);
  uv_remap::detail::f32_type(uYAxis2);
  uv_remap::detail::f32_type(ellipseFeather);
  uv_remap::detail::types(uCentralPoint);
  for (const auto &e : ellipseUpperFeatherPixels) detail::i32_type(e);
  for (const auto &e : ellipseLowerFeatherPixels) detail::i32_type(e);
  uv_remap::detail::types(uGradientStartPoint);
  uv_remap::detail::types(uGradientEndPoint);
  for (const auto &e : linearFeatherPixels) detail::i32_type(e);
  uv_remap::detail::f32_type(centerWeight);
  uv_remap::detail::f32_type(radius);
  uv_remap::detail::types(centerPos);
  for (const auto &e : circleUpperFeatherPixels) detail::i32_type(e);
  for (const auto &e : circleLowerFeatherPixels) detail::i32_type(e);

  constexpr float kOnePixel = 0.003921568627451f;

  detail::Stage s;
  UVExpr fc = s.inputs(fragCoord);
  Matrix2 rot = s.inputs(rotateMat);
  UVExpr res = s.inputs(iResolution);
  Expr aspect = s.div(res[0], res[1]);
  Expr inv_flag = (uInvert == 0);
  Expr is_ell = (uGradientType == 0), is_lin = (uGradientType == 1), is_cir = (uGradientType == 2);
  s.valid = s.valid && (is_ell || is_lin || is_cir);

  // Branch 0: Ellipse
  detail::Stage s_e;
  UVExpr ctr = s_e.inputs(uCentralPoint);
  UVExpr uv_e0{
      s_e.sub(s_e.mul(s_e.sub(s_e.mul(fc[0], 2.0f), 1.0f), aspect), ctr[0]),
      s_e.sub(s_e.sub(s_e.mul(fc[1], 2.0f), 1.0f), ctr[1])};
  UVExpr uv_e = detail::mat2_mul_vec2(s_e, rot, uv_e0);
  Expr ef = s_e.let(ellipseFeather);
  Expr e_scale = Expr(0.0f);
  Expr fw_e = Expr(0.0f);
  Expr eF = s_e.mul(ef, 100.0f);
  switch (ellipse_band) {
    case EllipseFeatherBand::None: break;
    case EllipseFeatherBand::F0_2:
      e_scale = detail::mix(s_e, Expr(1.00557f), Expr(1.00557f), s_e.mul(ef, 50.0f));
      fw_e = s_e.let(Halide::clamp(eF, 0.0f, 1.0f));
      break;
    case EllipseFeatherBand::F3_5:
      e_scale = detail::mix(s_e, Expr(1.00557f), Expr(1.035f), s_e.div(s_e.sub(ef, 0.02f), 0.03f));
      fw_e = s_e.mul(s_e.sub(eF, 3.0f), 0.3333333333f);
      break;
    case EllipseFeatherBand::F5_9:
      e_scale = detail::mix(s_e, Expr(1.035f), Expr(1.0555f), s_e.mul(s_e.sub(ef, 0.05f), 25.0f));
      fw_e = s_e.mul(s_e.sub(eF, 5.0f), 0.25f);
      break;
    case EllipseFeatherBand::F9_17:
      e_scale = s_e.let(Halide::select(
          ef <= 0.13f,
          detail::mix(s_e, Expr(1.0555f), Expr(1.0555f), s_e.mul(s_e.sub(ef, 0.09f), 25.0f)),
          detail::mix(s_e, Expr(1.0555f), Expr(1.113f), s_e.mul(s_e.sub(ef, 0.13f), 25.0f))));
      fw_e = s_e.mul(s_e.sub(eF, 9.0f), 0.125f);
      break;
    case EllipseFeatherBand::F17_25:
      e_scale = detail::mix(s_e, Expr(1.113f), Expr(1.157f), s_e.mul(s_e.sub(ef, 0.17f), 12.5f));
      fw_e = s_e.mul(s_e.sub(eF, 17.0f), 0.125f);
      break;
    case EllipseFeatherBand::F25_37:
      e_scale = detail::mix(s_e, Expr(1.157f), Expr(1.27f), s_e.sub(s_e.mul(ef, 4.0f), 1.0f));
      fw_e = s_e.mul(s_e.sub(eF, 25.0f), 0.08333333f);
      break;
    case EllipseFeatherBand::F37_50:
      e_scale = detail::mix(s_e, Expr(1.157f), Expr(1.27f), s_e.sub(s_e.mul(ef, 4.0f), 1.0f));
      fw_e = s_e.mul(s_e.sub(eF, 37.0f), 0.07692308f);
      break;
    case EllipseFeatherBand::F50_75:
      e_scale = detail::mix(s_e, Expr(1.27f), Expr(1.27f), s_e.sub(s_e.mul(ef, 4.0f), 2.0f));
      fw_e = s_e.mul(s_e.sub(eF, 50.0f), 0.04f);
      break;
    case EllipseFeatherBand::F75_100:
      e_scale = detail::mix(s_e, Expr(1.27f), Expr(1.23f), s_e.sub(s_e.mul(ef, 4.0f), 3.0f));
      fw_e = s_e.mul(s_e.sub(eF, 75.0f), 0.04f);
      break;
  }
  Expr ra1x = s_e.mul(s_e.let(uXAxis2), e_scale), ra1y = s_e.mul(s_e.let(uYAxis2), e_scale);
  Expr xs = s_e.div(uv_e[0], ra1x), ys = s_e.div(uv_e[1], ra1y);
  Expr dist_sq_e = s_e.add(s_e.mul(xs, xs), s_e.mul(ys, ys));
  Expr sdf = s_e.sub(1.0f, detail::sqrt_pos(s_e, dist_sq_e));
  Expr dp_e = s_e.sub(1.0f, sdf);

  Expr le85 = (dp_e <= 0.85f), le975 = (dp_e <= 0.975f), le985 = (dp_e <= 0.985f);
  Expr dp1000 = Halide::cast<int32_t>(s_e.mul(dp_e, 1000.0f));
  Expr low_85 = (dp1000 / 50) * 50;
  Expr low_975 = (dp1000 / 25) * 25;
  Expr low_dp_e = Halide::select(le85, low_85, Halide::select(le975, low_975, Halide::select(le985, 975, 985)));
  Expr up_dp_e = Halide::select(le85, Halide::min(850, low_85 + 50),
                                Halide::select(le975, Halide::min(975, low_975 + 25),
                                               Halide::select(le985, 985, 1000)));
  Expr mw_85 = s_e.sub(s_e.mul(20.0f, dp_e), s_e.let(Halide::cast<float>((low_85 * 2) / 100)));
  Expr mw_975 = s_e.mul(s_e.sub(dp_e, s_e.div(s_e.let(Halide::cast<float>(low_975)), 1000.0f)), 40.0f);
  Expr mw_985 = s_e.mul(s_e.sub(dp_e, 0.975f), 100.0f);
  Expr mw_hi = s_e.mul(s_e.sub(dp_e, 0.985f), 66.666666667f);
  Expr mw_e = s_e.let(Halide::select(le85, mw_85, Halide::select(le975, mw_975, Halide::select(le985, mw_985, mw_hi))));

  std::vector<Expr> eu_f, el_f;
  eu_f.reserve(25); el_f.reserve(25);
  for (int i = 0; i < 25; ++i) {
    eu_f.push_back(s_e.let(Halide::cast<float>(ellipseUpperFeatherPixels[i])));
    el_f.push_back(s_e.let(Halide::cast<float>(ellipseLowerFeatherPixels[i])));
  }
  auto get_ell_px = [&](Expr dp_i, bool upper) -> Expr {
    Expr idx = Halide::clamp(
        Halide::select(dp_i <= 850, dp_i / 50,
                       Halide::select(dp_i <= 975, (dp_i - 875) / 25 + 18,
                                      Halide::select(dp_i == 985, 23, 24))),
        0, 24);
    Expr px = s_e.let(Halide::mux(idx, upper ? eu_f : el_f));
    return s_e.mul(px, kOnePixel);
  };
  Expr pv1_e = detail::mix(s_e, get_ell_px(low_dp_e, false), get_ell_px(low_dp_e, true), fw_e);
  Expr pv2_e = detail::mix(s_e, get_ell_px(up_dp_e, false), get_ell_px(up_dp_e, true), fw_e);
  Expr base_e = detail::mix(s_e, pv1_e, pv2_e, mw_e);
  Expr col_e0 = s_e.let(Halide::select(sdf >= 0.0f, base_e, 0.0f));
  Expr col_e = s_e.let(Halide::select(inv_flag, col_e0, s_e.sub(1.0f, col_e0)));

  // Branch 1: Linear
  detail::Stage s_l;
  UVExpr uv_l0{s_l.mul(s_l.sub(s_l.mul(fc[0], 2.0f), 1.0f), aspect), s_l.sub(s_l.mul(fc[1], 2.0f), 1.0f)};
  UVExpr uv_l = detail::mat2_mul_vec2(s_l, rot, uv_l0);
  UVExpr sp = s_l.inputs(uGradientStartPoint), ep = s_l.inputs(uGradientEndPoint);
  Expr gvx = s_l.sub(ep[0], sp[0]), gvy = s_l.sub(ep[1], sp[1]);
  Expr px = s_l.sub(uv_l[0], sp[0]), py = s_l.sub(uv_l[1], sp[1]);
  Expr t_lin = s_l.div(s_l.add(s_l.mul(px, gvx), s_l.mul(py, gvy)),
                       s_l.add(s_l.mul(gvx, gvx), s_l.mul(gvy, gvy)));
  std::vector<Expr> lin_f;
  lin_f.reserve(20);
  for (int i = 0; i < 20; ++i) lin_f.push_back(s_l.let(Halide::cast<float>(linearFeatherPixels[i])));
  Expr le0_l = (t_lin <= 0.0f), gt1_l = (t_lin > 1.0f), ge09_l = (t_lin >= 0.9f);
  Expr mw_l_raw = s_l.mul(s_l.sub(t_lin, 0.9f), -20.0f);
  Expr pid1_raw = Halide::cast<int32_t>(mw_l_raw) + 1;
  Expr pid1 = Halide::clamp(Halide::select(ge09_l, 0, pid1_raw), 0, 19);
  Expr pid2 = Halide::clamp(Halide::select(ge09_l, 0, pid1_raw + 1), 0, 19);
  Expr mw_l = Halide::select(ge09_l, 0.0f, s_l.sub(mw_l_raw, s_l.sub(s_l.let(Halide::cast<float>(pid1_raw)), 1.0f)));
  Expr lp1 = s_l.mul(s_l.let(Halide::mux(pid1, lin_f)), kOnePixel);
  Expr lp2 = s_l.mul(s_l.let(Halide::mux(pid2, lin_f)), kOnePixel);
  Expr lin_mix = detail::mix(s_l, lp1, lp2, mw_l);
  Expr col_l = s_l.let(Halide::select(le0_l, 1.0f, Halide::select(gt1_l, 0.0f, lin_mix)));

  // Branch 2: Circle
  detail::Stage s_c;
  UVExpr uv_c{s_c.mul(s_c.sub(s_c.mul(fc[0], 2.0f), 1.0f), aspect), s_c.sub(s_c.mul(fc[1], 2.0f), 1.0f)};
  UVExpr cpos = s_c.inputs(centerPos);
  Expr rad = s_c.let(radius);
  Expr cw = s_c.let(centerWeight);
  Expr dcx = s_c.sub(cpos[0], uv_c[0]), dcy = s_c.sub(cpos[1], uv_c[1]);
  Expr dist_c = detail::sqrt_pos(s_c, s_c.add(s_c.mul(dcx, dcx), s_c.mul(dcy, dcy)));
  Expr out_c_flag = (dist_c > rad);

  detail::Stage s_ci;
  Expr fw_c = Expr(0.0f);
  switch (circle_band) {
    case CircleFeatherBand::None: break;
    case CircleFeatherBand::F0_9:
      fw_c = s_ci.div(s_ci.sub(cw, 1.0f), -0.256111f);
      break;
    case CircleFeatherBand::F9_16:
      fw_c = s_ci.let(Halide::clamp(s_ci.div(s_ci.sub(cw, 0.743889f), -0.166765f), 0.0f, 1.0f));
      break;
    case CircleFeatherBand::F16_25:
      fw_c = s_ci.let(Halide::clamp(s_ci.div(s_ci.sub(cw, 0.577124f), -0.161784f), 0.0f, 1.0f));
      break;
    case CircleFeatherBand::F25_37:
      fw_c = s_ci.let(Halide::clamp(s_ci.div(s_ci.sub(cw, 0.41534f), -0.143314f), 0.0f, 1.0f));
      break;
    case CircleFeatherBand::F37_50:
      fw_c = s_ci.let(Halide::clamp(s_ci.div(s_ci.sub(cw, 0.272026f), -0.110016f), 0.0f, 1.0f));
      break;
    case CircleFeatherBand::F50_75:
      fw_c = s_ci.let(Halide::clamp(s_ci.div(s_ci.sub(cw, 0.16201f), -0.112157f), 0.0f, 1.0f));
      break;
    case CircleFeatherBand::F75_100:
      fw_c = s_ci.let(Halide::clamp(s_ci.sub(1.0f, s_ci.div(cw, 0.049853f)), 0.0f, 1.0f));
      break;
  }
  Expr dp_c = s_ci.div(dist_c, rad);
  Expr le85_c = (dp_c <= 0.85f);
  Expr dpc1000 = Halide::cast<int32_t>(s_ci.mul(dp_c, 1000.0f));
  Expr lc_85 = (dpc1000 / 50) * 50, lc_hi = (dpc1000 / 25) * 25;
  Expr low_dp_c = Halide::select(le85_c, lc_85, lc_hi);
  Expr up_dp_c = Halide::select(le85_c, Halide::min(850, lc_85 + 50), Halide::min(1000, lc_hi + 25));
  Expr mwc_lo = s_ci.sub(s_ci.mul(20.0f, dp_c), s_ci.let(Halide::cast<float>((lc_85 * 2) / 100)));
  Expr mwc_hi = s_ci.mul(s_ci.sub(dp_c, s_ci.div(s_ci.let(Halide::cast<float>(lc_hi)), 1000.0f)), 40.0f);
  Expr mw_c = s_ci.let(Halide::clamp(s_ci.let(Halide::select(le85_c, mwc_lo, mwc_hi)), 0.0f, 1.0f));

  std::vector<Expr> cu_f, cl_f;
  cu_f.reserve(24); cl_f.reserve(24);
  for (int i = 0; i < 24; ++i) {
    cu_f.push_back(s_ci.let(Halide::cast<float>(circleUpperFeatherPixels[i])));
    cl_f.push_back(s_ci.let(Halide::cast<float>(circleLowerFeatherPixels[i])));
  }
  auto get_cir_px = [&](Expr dp_i, bool upper) -> Expr {
    Expr idx = Halide::clamp(Halide::select(dp_i <= 850, dp_i / 50, (dp_i - 850) / 25 + 17), 0, 23);
    Expr px = s_ci.let(Halide::mux(idx, upper ? cu_f : cl_f));
    return s_ci.mul(px, kOnePixel);
  };
  Expr pv1_c = detail::mix(s_ci, get_cir_px(low_dp_c, false), get_cir_px(low_dp_c, true), fw_c);
  Expr pv2_c = detail::mix(s_ci, get_cir_px(up_dp_c, false), get_cir_px(up_dp_c, true), fw_c);
  Expr col_ci = detail::mix(s_ci, pv1_c, pv2_c, mw_c);
  s_c.valid = s_c.valid && Halide::select(out_c_flag, Halide::cast<bool>(true), s_ci.seal(s_ci.valid));
  Expr col_c = s_c.let(Halide::select(out_c_flag, 0.0f, s_ci.seal(col_ci)));

  s.valid = s.valid && Halide::select(is_ell, s_e.seal(s_e.valid),
                                      Halide::select(is_lin, s_l.seal(s_l.valid), s_c.seal(s_c.valid)));
  Expr out_rgb = s.let(Halide::select(is_ell, s_e.seal(col_e),
                                      Halide::select(is_lin, s_l.seal(col_l), s_c.seal(col_c))));
  return detail::finish(s, {out_rgb, out_rgb, out_rgb, Expr(1.0f)});
}
} // namespace pixelmaster::graph::paint_mask_geometry_consumers
