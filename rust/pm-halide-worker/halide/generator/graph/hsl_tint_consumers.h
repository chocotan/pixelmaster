#pragma once
#include "uv_remap.h"
#include <array>
#include <stdexcept>

// Exact provided-input bodies of glsl/HSLTuner/HSLTuner.frag,
// glsl/TempTint/TempTint.frag, glsl/Glow/Glow_Fuse.frag and
// glsl/glsl/PixCook/BgReflectionMix.frag.
// All samplers, varyings and scalar/int/vec/array uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::hsl_tint_consumers {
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
    throw std::domain_error("hsl_tint_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

inline void i32_type(const Expr &x) {
  if (!x.defined() || x.type() != Halide::Int(32))
    throw std::invalid_argument("hsl_tint_consumers expects scalar Int32 uniform");
}

// All four callback components must be scalar F32. Only components the shader
// reads are let, so an unused channel cannot poison validity.
// Coordinates passed to callback are Stage-bound Variables (never sealed).
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing hsl/tint consumer sampler");
  uv = s.inputs(uv);
  RGBA rgba = callback(uv[0], uv[1]);
  uv_remap::detail::types(rgba);
  for (int c = 0; c < 4; ++c)
    if (used & (1u << c)) rgba[c] = s.let(rgba[c]);
  return rgba;
}

inline Expr mix_f32(Stage &s, Expr a, Expr b, Expr t) {
  return s.add(s.mul(a, s.sub(1.0f, t)), s.mul(b, t));
}

inline UVExpr lut256_coord(Stage &s, Expr val) {
  Expr cur_val = s.mul(val, 65535.0f);
  Expr y_row = s.let(Halide::max(Halide::min(256.0f, Halide::floor(s.div(Halide::floor(cur_val), 256.0f))), 0.0f));
  Expr y = s.div(y_row, 256.0f);
  Expr x_col = s.let(Halide::max(Halide::min(256.0f, s.sub(Halide::floor(cur_val), s.mul(y, 256.0f))), 0.0f));
  Expr x = s.div(x_col, 256.0f);
  return {x, y};
}

inline Expr sample_lut256(Stage &s, const Sampler &lut, Expr val) {
  return sample(s, lut, lut256_coord(s, val), 0x1u)[0];
}

inline Expr cal_middle_map_res(Stage &s, Expr max_val, Expr mid_val, Expr min_val,
                                Expr map_max_val, Expr map_min_val) {
  Expr diff_val = s.sub(max_val, min_val);
  Expr gt = (map_max_val > map_min_val);
  Expr res_gt = s.add(map_min_val, s.div(s.mul(s.sub(mid_val, min_val), s.sub(map_max_val, map_min_val)), diff_val));
  Expr res_le = s.add(map_max_val, s.div(s.mul(s.sub(mid_val, max_val), s.sub(map_min_val, map_max_val)), diff_val));
  return s.let(Halide::select(gt, res_gt, res_le));
}

inline RGB tone_map_lut256(Stage &s, const Sampler &lut, const RGB &in) {
  Expr r = in[0], g = in[1], b = in[2];
  Expr max_val = s.let(Halide::max(r, Halide::max(g, b)));
  Expr min_val = s.let(Halide::min(r, Halide::min(g, b)));
  Expr eq = (max_val == min_val);

  Stage s_eq;
  Expr rv = sample_lut256(s_eq, lut, min_val);

  Stage s_neq;
  Expr max_map = sample_lut256(s_neq, lut, max_val);
  Expr min_map = sample_lut256(s_neq, lut, min_val);

  auto branch = [&](int i_max, int i_mid, int i_min) {
    RGB out;
    out[i_max] = max_map;
    out[i_mid] = cal_middle_map_res(s_neq, max_val, in[i_mid], min_val, max_map, min_map);
    out[i_min] = min_map;
    return out;
  };
  RGB c_r_b = branch(0, 2, 1), c_r_g = branch(0, 1, 2);
  RGB c_g_b = branch(1, 2, 0), c_g_r = branch(1, 0, 2);
  RGB c_b_r = branch(2, 0, 1), c_b_g = branch(2, 1, 0);

  Expr is_rmax = (max_val == r), is_gmax = (max_val == g);
  Expr is_gmin = (min_val == g), is_rmin = (min_val == r);
  RGB neq_out;
  for (int k = 0; k < 3; ++k) {
    Expr br_r = Halide::select(is_gmin, c_r_b[k], c_r_g[k]);
    Expr br_g = Halide::select(is_rmin, c_g_b[k], c_g_r[k]);
    Expr br_b = Halide::select(is_gmin, c_b_r[k], c_b_g[k]);
    neq_out[k] = s_neq.let(Halide::select(is_rmax, br_r, Halide::select(is_gmax, br_g, br_b)));
  }

  s.valid = s.valid && Halide::select(eq, s_eq.seal(s_eq.valid), s_neq.seal(s_neq.valid));
  RGB out;
  for (int k = 0; k < 3; ++k)
    out[k] = s.let(Halide::select(eq, s_eq.seal(rv), s_neq.seal(neq_out[k])));
  return out;
}

inline RGB forward_prophoto_tone(Stage &s, const Sampler &gamma_map, const Sampler &inv_contrast, const RGB &org) {
  Expr gr = sample(s, gamma_map, {org[0], Expr(0.5f)}, 0x1u)[0];
  Expr gg = sample(s, gamma_map, {org[1], Expr(0.5f)}, 0x1u)[0];
  Expr gb = sample(s, gamma_map, {org[2], Expr(0.5f)}, 0x1u)[0];
  Expr raw_r = s.add(s.add(s.mul(gr, 0.529258310f), s.mul(gg, 0.33015621f)), s.mul(gb, 0.140585480f));
  Expr raw_g = s.add(s.add(s.mul(gr, 0.098386407f), s.mul(gg, 0.87345207f)), s.mul(gb, 0.028161526f));
  Expr raw_b = s.add(s.add(s.mul(gr, 0.016864598f), s.mul(gg, 0.11764175f)), s.mul(gb, 0.865493660f));
  return tone_map_lut256(s, inv_contrast, {raw_r, raw_g, raw_b});
}

inline RGB inverse_prophoto_tone(Stage &s, const Sampler &contrast, const Sampler &inv_gamma_map, const RGB &in) {
  RGB c = tone_map_lut256(s, contrast, in);
  Expr ir = s.add(s.add(s.mul(c[0], 2.03448720f), s.mul(c[1], -0.72769541f)), s.mul(c[2], -0.30679179f));
  Expr ig = s.add(s.add(s.mul(c[0], -0.22889137f), s.mul(c[1], 1.23179183f)), s.mul(c[2], -0.00290047f));
  Expr ib = s.add(s.add(s.mul(c[0], -0.00853112f), s.mul(c[1], -0.15325110f)), s.mul(c[2], 1.16178221f));
  return {
      sample_lut256(s, inv_gamma_map, ir),
      sample_lut256(s, inv_gamma_map, ig),
      sample_lut256(s, inv_gamma_map, ib)};
}

inline RGB rgb2hsl_tuner(Stage &s, const RGB &rgb) {
  Expr fMin = rgb[0], fMid = rgb[1], fMax = rgb[2];
  Expr g1 = (fMax > fMid);
  fMax = s.let(Halide::select(g1, rgb[2], rgb[1]));
  fMid = s.let(Halide::select(g1, rgb[1], rgb[2]));

  Expr g2 = (fMid > fMin);
  Expr tMin = s.let(Halide::select(g2, fMin, fMid));
  fMid = s.let(Halide::select(g2, fMid, fMin));
  fMin = tMin;

  Expr g3 = (fMax > fMid);
  Expr tMid = s.let(Halide::select(g3, fMid, fMax));
  fMax = s.let(Halide::select(g3, fMax, fMid));
  fMid = tMid;

  Expr eq = (fMax == fMin);
  Stage s_div;
  Expr r_div = s_div.div(s_div.sub(fMid, fMin), s_div.sub(fMax, fMin));
  s.valid = s.valid && Halide::select(eq, Halide::cast<bool>(true), s_div.seal(s_div.valid));
  Expr hue = s.let(Halide::select(eq, 0.0f, s_div.seal(r_div)));
  hue = s.let(Halide::select(g3, s.sub(2.0f, hue), hue));
  hue = s.let(Halide::select(g2, s.sub(4.0f, hue), hue));
  hue = s.let(Halide::select(g1, s.sub(6.0f, hue), hue));
  return {hue, fMax, fMin};
}

inline RGB hsl2rgb_tuner(Stage &s, const RGB &hsl) {
  Expr fMin = hsl[2], fMax = hsl[1], fHue = hsl[0];
  Expr wrap1 = (fHue > 6.0f);
  Expr h1 = s.let(Halide::select(wrap1, s.sub(fHue, 6.0f), fHue));
  fHue = s.let(Halide::select(wrap1 && (h1 > 6.0f), s.sub(h1, 6.0f), h1));

  Expr g1 = (fHue > 3.0f);
  fHue = s.let(Halide::select(g1, s.sub(6.0f, fHue), fHue));
  Expr g2 = (fHue > 2.0f);
  fHue = s.let(Halide::select(g2, s.sub(4.0f, fHue), fHue));
  Expr g3 = (fHue > 1.0f);
  fHue = s.let(Halide::select(g3, s.sub(2.0f, fHue), fHue));

  Expr fMid = s.add(s.mul(fHue, s.sub(fMax, fMin)), fMin);
  Expr tMax3 = s.let(Halide::select(g3, fMid, fMax));
  fMid = s.let(Halide::select(g3, fMax, fMid));
  fMax = tMax3;

  Expr tMax2 = s.let(Halide::select(g2, fMin, fMax));
  fMin = s.let(Halide::select(g2, fMax, fMin));
  fMax = tMax2;

  Expr tMin1 = s.let(Halide::select(g1, fMid, fMin));
  fMid = s.let(Halide::select(g1, fMin, fMid));
  fMin = tMin1;
  return {fMax, fMid, fMin};
}

inline Result finish(Stage &s, RGBA rgba) {
  for (auto &v : rgba) v = s.seal(v);
  return {rgba, s.seal(s.valid)};
}
} // namespace detail

// HSLTuner.frag:
// gamma_map -> 3x3 ProPhoto -> invconstrast 256x256 LUT -> rgb2hsl -> hsltuner
// (73-bin 1D hue/sat/luma LUTs) -> hsl2rgb -> constrast 256x256 LUT -> 3x3
// inverse -> invgamma_map 256x256 LUT, preserving org_color.a bit-exactly.
inline Result hsl_tuner(const Sampler &s_texture,
                        const Sampler &gamma_map_texture,
                        const Sampler &invconstrast_texture,
                        const Sampler &huelut_texture,
                        const Sampler &saturationlut_texture,
                        const Sampler &lumalut_texture,
                        const Sampler &constrast_texture,
                        const Sampler &invgamma_map_texture,
                        UVExpr uv) {
  if (!gamma_map_texture || !invconstrast_texture || !huelut_texture ||
      !saturationlut_texture || !lumalut_texture || !constrast_texture || !invgamma_map_texture)
    throw std::invalid_argument("missing HSLTuner LUT sampler");
  uv_remap::detail::types(uv);

  detail::Stage s;
  RGBA org = detail::sample(s, s_texture, uv, 0xfu);
  RGB res_color = detail::forward_prophoto_tone(s, gamma_map_texture, invconstrast_texture, {org[0], org[1], org[2]});
  RGB hsl = detail::rgb2hsl_tuner(s, res_color);

  Expr min_v = hsl[2], max_v = hsl[1];
  Expr diff_v = s.sub(max_v, min_v);
  Expr active = (diff_v != 0.0f);

  detail::Stage s_t;
  Expr coord_x = s_t.div(s_t.mul(hsl[0], 12.0f), 73.0f);
  Expr hue_map = detail::sample(s_t, huelut_texture, {coord_x, Expr(0.5f)}, 0x1u)[0];
  Expr sat_map = detail::sample(s_t, saturationlut_texture, {coord_x, Expr(0.5f)}, 0x1u)[0];
  Expr lum_map = detail::sample(s_t, lumalut_texture, {coord_x, Expr(0.5f)}, 0x1u)[0];

  Expr lum_active = (lum_map != 0.0f);
  detail::Stage s_lum;
  Expr inner = s_lum.mul(s_lum.sub(2.0f, diff_v), diff_v);
  Expr biquad = s_lum.mul(inner, s_lum.sub(2.0f, inner));
  Expr lmap = s_lum.mul(lum_map, s_lum.mul(biquad, s_lum.sub(2.0f, biquad)));
  Expr fmind = s_lum.mul(min_v, s_lum.add(s_lum.mul(s_lum.sub(1.0f, min_v), lmap), 1.0f));
  Expr fmaxd = s_lum.mul(max_v, s_lum.add(s_lum.mul(s_lum.sub(1.0f, max_v), lmap), 1.0f));
  Expr min_l = s_lum.mul(fmind, s_lum.add(s_lum.mul(lmap, s_lum.sub(1.0f, fmind)), 1.0f));
  Expr max_l = s_lum.mul(fmaxd, s_lum.add(s_lum.mul(lmap, s_lum.sub(1.0f, fmaxd)), 1.0f));
  s_t.valid = s_t.valid && Halide::select(lum_active, s_lum.seal(s_lum.valid), Halide::cast<bool>(true));
  Expr min1 = s_t.let(Halide::select(lum_active, s_lum.seal(min_l), min_v));
  Expr max1 = s_t.let(Halide::select(lum_active, s_lum.seal(max_l), max_v));

  Expr sat_pos = (sat_map > 0.0f);
  Expr sat_neg = (sat_map < 0.0f);
  detail::Stage s_sp;
  Expr sat_val = s_sp.div(s_sp.sub(max1, min1), max1);
  Expr mult_max = s_sp.let(Halide::min(s_sp.mul(max1, 16.0f), 1.0f));
  Expr m_term = s_sp.mul(s_sp.sub(2.0f, mult_max), mult_max);
  Expr s_term = s_sp.mul(s_sp.mul(s_sp.mul(s_sp.sub(1.0f, min1), s_sp.mul(sat_map, 0.83333331f)), m_term), s_sp.sub(1.0f, sat_val));
  Expr denom = s_sp.sub(1.0f, s_term);
  Expr min_sp = s_sp.sub(max1, s_sp.mul(s_sp.div(sat_val, denom), max1));

  detail::Stage s_sn;
  Expr avg_v = s_sn.mul(s_sn.add(min1, max1), 0.5f);
  Expr min_sn = s_sn.add(min1, s_sn.mul(s_sn.sub(min1, avg_v), sat_map));
  Expr max_sn = s_sn.add(max1, s_sn.mul(s_sn.sub(max1, avg_v), sat_map));

  s_t.valid = s_t.valid && Halide::select(sat_pos, s_sp.seal(s_sp.valid),
                                          Halide::select(sat_neg, s_sn.seal(s_sn.valid), Halide::cast<bool>(true)));
  Expr min2 = s_t.let(Halide::select(sat_pos, s_sp.seal(min_sp), Halide::select(sat_neg, s_sn.seal(min_sn), min1)));
  Expr max2 = s_t.let(Halide::select(sat_pos, max1, Halide::select(sat_neg, s_sn.seal(max_sn), max1)));

  s.valid = s.valid && Halide::select(active, s_t.seal(s_t.valid), Halide::cast<bool>(true));
  RGB tuner_hsl{
      s.let(Halide::select(active, s_t.seal(hue_map), hsl[0])),
      s.let(Halide::select(active, s_t.seal(max2), hsl[1])),
      s.let(Halide::select(active, s_t.seal(min2), hsl[2]))};

  RGB rgb_tuned = detail::hsl2rgb_tuner(s, tuner_hsl);
  RGB final_rgb = detail::inverse_prophoto_tone(s, constrast_texture, invgamma_map_texture, rgb_tuned);
  return detail::finish(s, {final_rgb[0], final_rgb[1], final_rgb[2], org[3]});
}

// TempTint.frag:
// gamma_map -> 3x3 ProPhoto -> invconstrast -> 4 RGB gain vectors x u_cmat[9]
// bilinearly blended by (u_temp, u_tint) -> constrast -> 3x3 inverse ->
// invgamma_map, preserving s_texture.a bit-exactly.
inline Result temp_tint(const Sampler &s_texture,
                        const Sampler &gamma_map_texture,
                        const Sampler &invconstrast_texture,
                        const Sampler &constrast_texture,
                        const Sampler &invgamma_map_texture,
                        UVExpr uv,
                        const std::array<Expr, 3> &gain1,
                        const std::array<Expr, 3> &gain2,
                        const std::array<Expr, 3> &gain3,
                        const std::array<Expr, 3> &gain4,
                        Expr u_temp,
                        Expr u_tint,
                        const std::array<Expr, 9> &u_cmat) {
  if (!gamma_map_texture || !invconstrast_texture || !constrast_texture || !invgamma_map_texture)
    throw std::invalid_argument("missing TempTint LUT sampler");
  uv_remap::detail::types(uv);
  uv_remap::detail::types(gain1);
  uv_remap::detail::types(gain2);
  uv_remap::detail::types(gain3);
  uv_remap::detail::types(gain4);
  uv_remap::detail::f32_type(u_temp);
  uv_remap::detail::f32_type(u_tint);
  uv_remap::detail::types(u_cmat);

  detail::Stage s;
  RGBA org = detail::sample(s, s_texture, uv, 0xfu);
  RGB rc = detail::forward_prophoto_tone(s, gamma_map_texture, invconstrast_texture, {org[0], org[1], org[2]});
  std::array<Expr, 9> cm = s.inputs(u_cmat);
  Expr temp = s.let(u_temp), tint = s.let(u_tint);

  auto apply_gain_cmat = [&](const std::array<Expr, 3> &g_in) -> RGB {
    std::array<Expr, 3> g = s.inputs(g_in);
    RGB sc{s.mul(rc[0], g[0]), s.mul(rc[1], g[1]), s.mul(rc[2], g[2])};
    return {
        s.add(s.add(s.mul(cm[0], sc[0]), s.mul(cm[1], sc[1])), s.mul(cm[2], sc[2])),
        s.add(s.add(s.mul(cm[3], sc[0]), s.mul(cm[4], sc[1])), s.mul(cm[5], sc[2])),
        s.add(s.add(s.mul(cm[6], sc[0]), s.mul(cm[7], sc[1])), s.mul(cm[8], sc[2]))};
  };
  RGB d1 = apply_gain_cmat(gain1);
  RGB d2 = apply_gain_cmat(gain2);
  RGB d3 = apply_gain_cmat(gain3);
  RGB d4 = apply_gain_cmat(gain4);

  Expr omt_temp = s.sub(1.0f, temp);
  Expr omt_tint = s.sub(1.0f, tint);
  Expr w1 = s.mul(omt_temp, omt_tint);
  Expr w2 = s.mul(omt_temp, tint);
  Expr w3 = s.mul(temp, omt_tint);
  Expr w4 = s.mul(temp, tint);
  RGB blended;
  for (int k = 0; k < 3; ++k) {
    blended[k] = s.add(
        s.add(s.add(s.mul(w1, d1[k]), s.mul(w2, d2[k])), s.mul(w3, d3[k])),
        s.mul(w4, d4[k]));
  }
  RGB final_rgb = detail::inverse_prophoto_tone(s, constrast_texture, invgamma_map_texture, blended);
  return detail::finish(s, {final_rgb[0], final_rgb[1], final_rgb[2], org[3]});
}

// Glow_Fuse.frag:
// coreGlow = BlackAndWhite(Exposure(core_img)) [* Exposure if br>1] * intensity;
// dodge_color = BlendColorDodge(outherGlow, coreGlow);
// outherGlow2 = mix(outherGlow, dodge_color, dodge_ratio);
// Note: source line 188 unconditionally overwrites gl_FragColor with vec4(outherGlow2, 1.0).
inline Result glow_fuse(const Sampler &core_img,
                        const Sampler &blur_img,
                        UVExpr uv,
                        Expr intensity,
                        Expr brightness_ratio,
                        RGBA ContrastBrightness,
                        Expr chromaticAberration,
                        Expr dodge_ratio) {
  if (!core_img || !blur_img) throw std::invalid_argument("missing Glow_Fuse sampler");
  uv_remap::detail::types(uv);
  uv_remap::detail::f32_type(intensity);
  uv_remap::detail::f32_type(brightness_ratio);
  uv_remap::detail::types(ContrastBrightness);
  uv_remap::detail::f32_type(chromaticAberration);
  uv_remap::detail::f32_type(dodge_ratio);

  detail::Stage s;
  uv = s.inputs(uv);
  Expr inten = s.let(intensity);
  Expr br = s.let(brightness_ratio);
  Expr dr = s.let(dodge_ratio);
  RGBA core = detail::sample(s, core_img, uv, 0x7u);
  RGBA blur = detail::sample(s, blur_img, uv, 0x7u);

  RGB cg;
  for (int k = 0; k < 3; ++k) cg[k] = s.let(Halide::min(s.mul(core[k], br), 1.0f));
  Expr gray = s.let(Halide::clamp(
      s.add(s.add(s.mul(cg[0], 0.298912f), s.mul(cg[1], 0.586611f)), s.mul(cg[2], 0.114478f)),
      0.0f, 1.0f));
  Expr br_gt1 = (br > 1.0f);
  detail::Stage s_ex2;
  Expr g2 = s_ex2.let(Halide::min(s_ex2.mul(gray, br), 1.0f));
  s.valid = s.valid && Halide::select(br_gt1, s_ex2.seal(s_ex2.valid), Halide::cast<bool>(true));
  Expr g_final = s.let(Halide::select(br_gt1, s_ex2.seal(g2), gray));

  RGBA out;
  for (int k = 0; k < 3; ++k) {
    Expr ck = s.mul(g_final, inten);
    Expr is1 = (ck == 1.0f);
    detail::Stage s_cd;
    Expr dodged = s_cd.let(Halide::min(s_cd.div(blur[k], s_cd.sub(1.0f, ck)), 1.0f));
    s.valid = s.valid && Halide::select(is1, Halide::cast<bool>(true), s_cd.seal(s_cd.valid));
    Expr d_k = s.let(Halide::select(is1, ck, s_cd.seal(dodged)));
    out[k] = detail::mix_f32(s, blur[k], d_k, dr);
  }
  out[3] = Expr(1.0f);
  return detail::finish(s, out);
}

// BgReflectionMix.frag:
// Mixes effect, portraitMask, reflection (optional convertToGray when IsMono==1)
// and origin; returns Porter-Duff CalcRgb when IsTransparent==1, else background
// mix when reflectionMask * (1 - portraitMask) > 0, else effect bit-exactly.
inline Result bg_reflection_mix(const Sampler &effectTexture,
                                const Sampler &portraitTexture,
                                const Sampler &reflectionTexture,
                                const Sampler &originTexture,
                                UVExpr uv_src,
                                Expr IsTransparent,
                                Expr IsMono) {
  if (!effectTexture || !portraitTexture || !reflectionTexture || !originTexture)
    throw std::invalid_argument("missing BgReflectionMix sampler");
  uv_remap::detail::types(uv_src);
  detail::i32_type(IsTransparent);
  detail::i32_type(IsMono);

  detail::Stage s;
  uv_src = s.inputs(uv_src);
  RGBA effect = detail::sample(s, effectTexture, uv_src, 0xfu);
  Expr pmask = detail::sample(s, portraitTexture, uv_src, 0x1u)[0];
  RGBA refl_raw = detail::sample(s, reflectionTexture, uv_src, 0xfu);
  Expr rmask = refl_raw[3];
  RGBA origin = detail::sample(s, originTexture, uv_src, 0xfu);

  Expr mono = (IsMono == 1);
  Expr gray = s.add(s.add(s.mul(refl_raw[0], 0.299f), s.mul(refl_raw[1], 0.587f)), s.mul(refl_raw[2], 0.114f));
  RGB refl_rgb;
  for (int k = 0; k < 3; ++k) refl_rgb[k] = s.let(Halide::select(mono, gray, refl_raw[k]));

  Expr is_trans = (IsTransparent == 1);
  detail::Stage s_tr;
  Expr one_minus_fg = s_tr.sub(1.0f, pmask);
  Expr one_minus_rm = s_tr.sub(1.0f, rmask);
  Expr second = s_tr.sub(1.0f, s_tr.mul(one_minus_fg, one_minus_rm));
  Expr denom = s_tr.let(Halide::max(second, 1e-5f));
  RGBA tr_out;
  for (int k = 0; k < 3; ++k) {
    Expr first = s_tr.add(s_tr.mul(pmask, effect[k]), s_tr.mul(s_tr.mul(rmask, refl_rgb[k]), one_minus_fg));
    tr_out[k] = s_tr.div(first, denom);
  }
  tr_out[3] = second;

  Expr active_mix = (s.mul(rmask, s.sub(1.0f, pmask)) > 0.0f);
  detail::Stage s_op;
  RGBA bg_mix;
  for (int k = 0; k < 3; ++k)
    bg_mix[k] = detail::mix_f32(s_op, s_op.mul(effect[k], effect[3]), refl_rgb[k], rmask);
  bg_mix[3] = detail::mix_f32(s_op, s_op.mul(effect[3], effect[3]), Expr(1.0f), rmask);
  Expr clamp_rgb = (rmask > 0.003922f);
  for (int k = 0; k < 3; ++k)
    bg_mix[k] = s_op.let(Halide::select(clamp_rgb, Halide::clamp(bg_mix[k], 0.0f, 1.0f), bg_mix[k]));
  RGBA op_mix_out;
  for (int k = 0; k < 4; ++k)
    op_mix_out[k] = detail::mix_f32(s_op, bg_mix[k], origin[k], pmask);

  s.valid = s.valid && Halide::select(
      is_trans, s_tr.seal(s_tr.valid),
      Halide::select(active_mix, s_op.seal(s_op.valid), Halide::cast<bool>(true)));
  RGBA out;
  for (int k = 0; k < 4; ++k) {
    Expr op_k = Halide::select(active_mix, s_op.seal(op_mix_out[k]), effect[k]);
    out[k] = s.let(Halide::select(is_trans, s_tr.seal(tr_out[k]), op_k));
  }
  return detail::finish(s, out);
}
} // namespace pixelmaster::graph::hsl_tint_consumers
