#pragma once
#include "uv_remap.h"
#include <array>
#include <stdexcept>
#include <vector>

// Exact provided-input bodies of:
//   - glsl/SpecialEffect/ASCIIArt.frag
//   - glsl/SpecialEffect/ASCIILab.frag
//   - glsl/SpecialEffect/ASCIILabSubject.frag
//   - glsl/SpecialEffect/EdgeStriations.frag
// All samplers, varyings (including caller-supplied gl_FragCoord.xy) and uniforms
// are caller-supplied. No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::ascii_edge_glow_consumers {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;
using Vec3 = std::array<Expr, 3>;

struct Result {
  RGBA rgba;
  Expr valid;
};

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error(
        "ascii_edge_glow_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

inline void check_f32_3(const Vec3 &v) { uv_remap::detail::types(v); }

// Pass Stage-bound Variables directly (never s.seal(uv[k])) to keep Let DAGs linear.
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback)
    throw std::invalid_argument("missing ascii_edge_glow sampler");
  uv = s.inputs(uv);
  RGBA rgba = callback(uv[0], uv[1]);
  uv_remap::detail::types(rgba);
  for (int c = 0; c < 4; ++c)
    if (used & (1u << c))
      rgba[c] = s.let(rgba[c]);
  return rgba;
}

inline Result finish(Stage &s, RGBA rgba) {
  for (auto &v : rgba)
    v = s.seal(v);
  return {rgba, s.seal(s.valid)};
}

inline Expr mix_f(Stage &s, Expr x, Expr y, Expr a) {
  return s.add(s.mul(x, s.sub(1.0f, a)), s.mul(y, a));
}

inline Expr fract_f(Stage &s, Expr x) {
  return s.sub(x, s.let(Halide::floor(x)));
}

inline UVExpr clamp_uv01(Stage &s, UVExpr uv) {
  return {s.let(Halide::clamp(uv[0], 0.0f, 1.0f)),
          s.let(Halide::clamp(uv[1], 0.0f, 1.0f))};
}

inline Expr sample_luma(Stage &s, const Sampler &tex, UVExpr uv) {
  RGBA c = sample(s, tex, clamp_uv01(s, uv), 0x7u);
  return s.add(s.add(s.mul(c[0], 0.299f), s.mul(c[1], 0.587f)), s.mul(c[2], 0.114f));
}

inline Expr hash21(Stage &s, UVExpr p_in) {
  UVExpr p{fract_f(s, s.mul(p_in[0], 123.34f)),
           fract_f(s, s.mul(p_in[1], 456.21f))};
  Expr d = s.add(s.mul(p[0], s.add(p[0], 45.32f)), s.mul(p[1], s.add(p[1], 45.32f)));
  UVExpr p2{s.add(p[0], d), s.add(p[1], d)};
  return fract_f(s, s.mul(p2[0], p2[1]));
}

inline Vec3 rgb_to_hsl(Stage &s, Vec3 c) {
  Expr mx = s.let(Halide::max(Halide::max(c[0], c[1]), c[2]));
  Expr mn = s.let(Halide::min(Halide::min(c[0], c[1]), c[2]));
  Expr l = s.mul(s.add(mx, mn), 0.5f);
  Expr d = s.sub(mx, mn);
  Expr has_d = (d > 1e-5f);

  Stage sd;
  Expr den_hi = sd.sub(sd.sub(2.0f, mx), mn);
  Expr den_lo = sd.add(mx, mn);
  Expr sat_hi = sd.div(d, Halide::select(l > 0.5f, den_hi, 1.0f));
  Expr sat_lo = sd.div(d, Halide::select(l > 0.5f, 1.0f, den_lo));
  sd.valid = sd.valid && Halide::select(l > 0.5f, den_hi != 0.0f, den_lo != 0.0f);
  Expr s_val = sd.let(Halide::select(l > 0.5f, sat_hi, sat_lo));

  Expr hr = sd.add(sd.div(sd.sub(c[1], c[2]), d), Halide::select(c[1] < c[2], 6.0f, 0.0f));
  Expr hg = sd.add(sd.div(sd.sub(c[2], c[0]), d), 2.0f);
  Expr hb = sd.add(sd.div(sd.sub(c[0], c[1]), d), 4.0f);
  Expr h0 = Halide::select(mx == c[0], hr, Halide::select(mx == c[1], hg, hb));
  Expr h_val = sd.div(h0, 6.0f);

  s.valid = s.valid && Halide::select(has_d, sd.seal(sd.valid), Halide::cast<bool>(true));
  return {s.let(Halide::select(has_d, sd.seal(h_val), 0.0f)),
          s.let(Halide::select(has_d, sd.seal(s_val), 0.0f)),
          l};
}

inline Expr hue_to_rgb(Stage &s, Expr p, Expr q, Expr t_in) {
  Expr t = s.let(Halide::select(t_in < 0.0f, s.add(t_in, 1.0f), t_in));
  t = s.let(Halide::select(t > 1.0f, s.sub(t, 1.0f), t));
  Expr c1 = (t < s.div(1.0f, 6.0f));
  Expr c2 = (t < 0.5f);
  Expr c3 = (t < s.div(2.0f, 3.0f));
  Expr v1 = s.add(p, s.mul(s.mul(s.sub(q, p), 6.0f), t));
  Expr v3 = s.add(p, s.mul(s.mul(s.sub(q, p), s.sub(s.div(2.0f, 3.0f), t)), 6.0f));
  return s.let(Halide::select(c1, v1, Halide::select(c2, q, Halide::select(c3, v3, p))));
}

inline Vec3 hsl_to_rgb(Stage &s, Vec3 hsl) {
  Expr h = hsl[0], sat = hsl[1], l = hsl[2];
  Expr has_s = !(sat < 1e-5f);
  Expr q = s.let(Halide::select(
      l < 0.5f, s.mul(l, s.add(1.0f, sat)), s.sub(s.add(l, sat), s.mul(l, sat))));
  Expr p = s.sub(s.mul(2.0f, l), q);
  Vec3 rgb{hue_to_rgb(s, p, q, s.add(h, s.div(1.0f, 3.0f))),
           hue_to_rgb(s, p, q, h),
           hue_to_rgb(s, p, q, s.sub(h, s.div(1.0f, 3.0f)))};
  return {s.let(Halide::select(has_s, rgb[0], l)),
          s.let(Halide::select(has_s, rgb[1], l)),
          s.let(Halide::select(has_s, rgb[2], l))};
}

inline Vec3 blend_overlay(Stage &s, const Vec3 &base, const Vec3 &tint) {
  Vec3 out;
  for (int c = 0; c < 3; ++c) {
    Expr mul_v = s.mul(s.mul(2.0f, base[c]), tint[c]);
    Expr scr_v = s.sub(1.0f, s.mul(s.mul(2.0f, s.sub(1.0f, base[c])), s.sub(1.0f, tint[c])));
    out[c] = s.let(Halide::select(base[c] >= 0.5f, scr_v, mul_v));
  }
  return out;
}

inline Vec3 blend_soft_light(Stage &s, const Vec3 &base, const Vec3 &tint) {
  Vec3 out;
  for (int c = 0; c < 3; ++c) {
    Expr b = base[c], t = tint[c];
    Expr poly = s.mul(s.add(s.mul(s.sub(s.mul(16.0f, b), 12.0f), b), 4.0f), b);
    Expr use_poly = (b <= 0.25f);
    Expr d = s.let(Halide::select(use_poly, poly, Halide::sqrt(Halide::select(use_poly, 0.25f, b))));
    Expr lo = s.sub(b, s.mul(s.mul(s.sub(1.0f, s.mul(2.0f, t)), b), s.sub(1.0f, b)));
    Expr hi = s.add(b, s.mul(s.sub(s.mul(2.0f, t), 1.0f), s.sub(d, b)));
    out[c] = s.let(Halide::select(t >= 0.5f, hi, lo));
  }
  return out;
}

inline Vec3 apply_tint_blend(Stage &s, const Vec3 &base, const Vec3 &tint, Expr mode) {
  Vec3 scr{s.sub(1.0f, s.mul(s.sub(1.0f, base[0]), s.sub(1.0f, tint[0]))),
           s.sub(1.0f, s.mul(s.sub(1.0f, base[1]), s.sub(1.0f, tint[1]))),
           s.sub(1.0f, s.mul(s.sub(1.0f, base[2]), s.sub(1.0f, tint[2])))};
  Vec3 ov = blend_overlay(s, base, tint);
  Vec3 sl = blend_soft_light(s, base, tint);
  Vec3 hl = blend_overlay(s, tint, base);

  Expr use_hsl = !(mode < 5.5f);
  Stage shsl;
  Vec3 baseHSL = rgb_to_hsl(shsl, base);
  Vec3 tintHSL = rgb_to_hsl(shsl, tint);
  Vec3 hsl_arg{
      Halide::select(mode < 7.5f, tintHSL[0], baseHSL[0]),
      Halide::select(mode < 6.5f || (mode >= 7.5f && mode < 8.5f), tintHSL[1], baseHSL[1]),
      Halide::select(mode < 8.5f, baseHSL[2], tintHSL[2])};
  Vec3 hsl_out = hsl_to_rgb(shsl, hsl_arg);
  s.valid = s.valid && Halide::select(use_hsl, shsl.seal(shsl.valid), Halide::cast<bool>(true));

  Vec3 out;
  for (int c = 0; c < 3; ++c) {
    Expr mul_c = s.mul(base[c], tint[c]);
    Expr h_c = shsl.seal(hsl_out[c]);
    out[c] = s.let(Halide::select(
        mode < 0.5f, tint[c],
        Halide::select(mode < 1.5f, mul_c,
        Halide::select(mode < 2.5f, scr[c],
        Halide::select(mode < 3.5f, ov[c],
        Halide::select(mode < 4.5f, sl[c],
        Halide::select(mode < 5.5f, hl[c], h_c)))))));
  }
  return out;
}
} // namespace detail

// -----------------------------------------------------------------------------
// glsl/SpecialEffect/ASCIIArt.frag
// -----------------------------------------------------------------------------
inline Result ascii_art(const Sampler &s_texture,
                        const Sampler &s_char_atlas,
                        UVExpr uv,
                        UVExpr frag_coord,
                        UVExpr u_canvas_size,
                        Expr u_font_size,
                        Expr u_char_count,
                        Expr u_edge_emphasis,
                        Expr u_invert,
                        Expr u_coverage,
                        Expr u_char_brightness,
                        Expr u_char_contrast,
                        Expr u_char_opacity,
                        Vec3 u_bg_color,
                        Expr u_bg_opacity,
                        Expr u_bg_blur,
                        Vec3 u_color_tint,
                        Expr u_color_tint_opacity,
                        Expr u_color_tint_blend,
                        Expr u_char_hue,
                        Expr u_degree) {
  if (!s_texture || !s_char_atlas)
    throw std::invalid_argument("missing ASCIIArt sampler");
  uv_remap::detail::types(uv);
  uv_remap::detail::types(frag_coord);
  uv_remap::detail::types(u_canvas_size);
  uv_remap::detail::f32_type(u_font_size);
  uv_remap::detail::f32_type(u_char_count);
  uv_remap::detail::f32_type(u_edge_emphasis);
  uv_remap::detail::f32_type(u_invert);
  uv_remap::detail::f32_type(u_coverage);
  uv_remap::detail::f32_type(u_char_brightness);
  uv_remap::detail::f32_type(u_char_contrast);
  uv_remap::detail::f32_type(u_char_opacity);
  detail::check_f32_3(u_bg_color);
  uv_remap::detail::f32_type(u_bg_opacity);
  uv_remap::detail::f32_type(u_bg_blur);
  detail::check_f32_3(u_color_tint);
  uv_remap::detail::f32_type(u_color_tint_opacity);
  uv_remap::detail::f32_type(u_color_tint_blend);
  uv_remap::detail::f32_type(u_char_hue);
  uv_remap::detail::f32_type(u_degree);

  detail::Stage s;
  uv = s.inputs(uv);
  frag_coord = s.inputs(frag_coord);
  u_canvas_size = s.inputs(u_canvas_size);
  u_font_size = s.let(u_font_size);
  u_char_count = s.let(u_char_count);
  u_edge_emphasis = s.let(u_edge_emphasis);
  u_invert = s.let(u_invert);
  u_coverage = s.let(u_coverage);
  u_char_brightness = s.let(u_char_brightness);
  u_char_contrast = s.let(u_char_contrast);
  u_char_opacity = s.let(u_char_opacity);
  u_bg_color = s.inputs(u_bg_color);
  u_bg_opacity = s.let(u_bg_opacity);
  u_bg_blur = s.let(u_bg_blur);
  u_color_tint = s.inputs(u_color_tint);
  u_color_tint_opacity = s.let(u_color_tint_opacity);
  u_color_tint_blend = s.let(u_color_tint_blend);
  u_char_hue = s.let(u_char_hue);
  u_degree = s.let(u_degree);

  s.valid = s.valid && (u_char_count >= 1.0f);

  RGBA origSample = detail::sample(s, s_texture, uv, 0xFu);
  Vec3 origRGB{origSample[0], origSample[1], origSample[2]};

  Expr fontPx = s.let(Halide::max(5.0f, u_font_size));
  UVExpr cellSize{s.mul(fontPx, 0.62f), s.mul(fontPx, 1.15f)};
  UVExpr cellOrigin{s.mul(s.let(Halide::floor(s.div(frag_coord[0], cellSize[0]))), cellSize[0]),
                    s.mul(s.let(Halide::floor(s.div(frag_coord[1], cellSize[1]))), cellSize[1])};
  UVExpr cellCenter{s.add(cellOrigin[0], s.mul(cellSize[0], 0.5f)),
                    s.add(cellOrigin[1], s.mul(cellSize[1], 0.5f))};
  UVExpr cellCenterUV{s.div(cellCenter[0], u_canvas_size[0]),
                      s.div(cellCenter[1], u_canvas_size[1])};

  RGBA srcRGB_s = detail::sample(s, s_texture, cellCenterUV, 0x7u);
  Vec3 srcRGB{srcRGB_s[0], srcRGB_s[1], srcRGB_s[2]};
  Expr luma = s.add(s.add(s.mul(srcRGB[0], 0.299f), s.mul(srcRGB[1], 0.587f)),
                    s.mul(srcRGB[2], 0.114f));

  UVExpr texStep{s.div(1.0f, u_canvas_size[0]), s.div(1.0f, u_canvas_size[1])};
  Expr l_tl = detail::sample_luma(s, s_texture, {s.sub(cellCenterUV[0], texStep[0]), s.sub(cellCenterUV[1], texStep[1])});
  Expr l_t  = detail::sample_luma(s, s_texture, {cellCenterUV[0], s.sub(cellCenterUV[1], texStep[1])});
  Expr l_tr = detail::sample_luma(s, s_texture, {s.add(cellCenterUV[0], texStep[0]), s.sub(cellCenterUV[1], texStep[1])});
  Expr l_l  = detail::sample_luma(s, s_texture, {s.sub(cellCenterUV[0], texStep[0]), cellCenterUV[1]});
  Expr l_r  = detail::sample_luma(s, s_texture, {s.add(cellCenterUV[0], texStep[0]), cellCenterUV[1]});
  Expr l_bl = detail::sample_luma(s, s_texture, {s.sub(cellCenterUV[0], texStep[0]), s.add(cellCenterUV[1], texStep[1])});
  Expr l_b  = detail::sample_luma(s, s_texture, {cellCenterUV[0], s.add(cellCenterUV[1], texStep[1])});
  Expr l_br = detail::sample_luma(s, s_texture, {s.add(cellCenterUV[0], texStep[0]), s.add(cellCenterUV[1], texStep[1])});

  Expr gx = s.add(s.add(s.sub(s.sub(s.sub(0.0f, l_tl), s.mul(2.0f, l_l)), l_bl), l_tr),
                  s.add(s.mul(2.0f, l_r), l_br));
  Expr gy = s.add(s.add(s.sub(s.sub(s.sub(0.0f, l_tl), s.mul(2.0f, l_t)), l_tr), l_bl),
                  s.add(s.mul(2.0f, l_b), l_br));
  Expr edge = s.let(Halide::clamp(s.let(Halide::sqrt(s.add(s.mul(gx, gx), s.mul(gy, gy)))), 0.0f, 1.0f));

  Expr P0 = detail::mix_f(s, luma, s.sub(1.0f, luma), u_invert);
  Expr P = s.let(Halide::clamp(s.mul(P0, s.sub(1.0f, s.mul(u_edge_emphasis, edge))), 0.0f, 1.0f));

  Expr cm1 = s.sub(u_char_count, 1.0f);
  Expr idx = s.let(Halide::clamp(s.let(Halide::floor(s.mul(P, cm1))), 0.0f, cm1));

  UVExpr local{s.let(Halide::clamp(s.div(s.sub(frag_coord[0], cellOrigin[0]), cellSize[0]), 0.0f, 1.0f)),
               s.let(Halide::clamp(s.div(s.sub(frag_coord[1], cellOrigin[1]), cellSize[1]), 0.0f, 1.0f))};
  UVExpr atlasUV{s.div(s.add(idx, local[0]), u_char_count), local[1]};
  Expr charMask = detail::sample(s, s_char_atlas, atlasUV, 0x1u)[0];
  Expr coverageGate = Halide::select(u_coverage >= luma, 1.0f, 0.0f);
  charMask = s.mul(charMask, coverageGate);

  Expr cK_pos = s.add(1.0f, u_char_contrast);
  Expr cK_neg = s.div(1.0f, s.let(Halide::max(s.sub(1.0f, u_char_contrast), 0.0001f)));
  Expr cK = s.let(Halide::select(u_char_contrast >= 0.0f, cK_pos, cK_neg));
  Expr cb_off = s.mul(u_char_brightness, 0.5f);
  Vec3 charColor;
  for (int c = 0; c < 3; ++c) {
    Expr v0 = s.add(s.mul(s.sub(s.add(srcRGB[c], cb_off), 0.5f), cK), 0.5f);
    charColor[c] = s.let(Halide::clamp(v0, 0.0f, 1.0f));
  }

  Expr use_hue = (u_char_hue > 0.0001f);
  Expr hueL = s.add(s.add(s.mul(charColor[0], 0.299f), s.mul(charColor[1], 0.587f)),
                    s.mul(charColor[2], 0.114f));
  std::array<float, 3> h_off{0.0f, 2.0f / 3.0f, 1.0f / 3.0f};
  for (int c = 0; c < 3; ++c) {
    Expr hp = s.let(Halide::abs(s.sub(s.mul(detail::fract_f(s, s.add(u_char_hue, h_off[c])), 6.0f), 3.0f)));
    Expr hueRGB = s.let(Halide::clamp(s.sub(hp, 1.0f), 0.0f, 1.0f));
    Expr hc = s.let(Halide::clamp(s.mul(s.mul(hueRGB, hueL), 2.0f), 0.0f, 1.0f));
    charColor[c] = s.let(Halide::select(use_hue, hc, charColor[c]));
  }

  Expr use_blur = !(u_bg_blur < 0.5f);
  detail::Stage sbl;
  UVExpr btexel{sbl.div(u_bg_blur, u_canvas_size[0]), sbl.div(u_bg_blur, u_canvas_size[1])};
  Vec3 bsum{Expr(0.0f), Expr(0.0f), Expr(0.0f)};
  Expr bwsum = Expr(0.0f);
  for (int iy = -2; iy <= 2; ++iy) {
    for (int ix = -2; ix <= 2; ++ix) {
      Expr ox = float(ix) * 0.5f, oy = float(iy) * 0.5f;
      Expr w = sbl.let(Halide::exp(-0.5f * (ox * ox + oy * oy)));
      UVExpr buv = detail::clamp_uv01(sbl, {sbl.add(uv[0], sbl.mul(ox, btexel[0])),
                                            sbl.add(uv[1], sbl.mul(oy, btexel[1]))});
      RGBA bt = detail::sample(sbl, s_texture, buv, 0x7u);
      for (int c = 0; c < 3; ++c) bsum[c] = sbl.add(bsum[c], sbl.mul(bt[c], w));
      bwsum = sbl.add(bwsum, w);
    }
  }
  Vec3 blurred_yes{sbl.div(bsum[0], bwsum), sbl.div(bsum[1], bwsum), sbl.div(bsum[2], bwsum)};
  s.valid = s.valid && Halide::select(use_blur, sbl.seal(sbl.valid), Halide::cast<bool>(true));
  Vec3 blurredSrc{s.let(Halide::select(use_blur, sbl.seal(blurred_yes[0]), origSample[0])),
                  s.let(Halide::select(use_blur, sbl.seal(blurred_yes[1]), origSample[1])),
                  s.let(Halide::select(use_blur, sbl.seal(blurred_yes[2]), origSample[2]))};

  Vec3 baseBG;
  for (int c = 0; c < 3; ++c) baseBG[c] = detail::mix_f(s, u_bg_color[c], blurredSrc[c], u_bg_opacity);
  Expr cm_op = s.let(Halide::clamp(s.mul(charMask, u_char_opacity), 0.0f, 1.0f));
  Vec3 finalColor;
  for (int c = 0; c < 3; ++c) finalColor[c] = detail::mix_f(s, baseBG[c], charColor[c], cm_op);

  Vec3 tinted = detail::apply_tint_blend(s, finalColor, u_color_tint, u_color_tint_blend);
  for (int c = 0; c < 3; ++c) {
    finalColor[c] = detail::mix_f(s, finalColor[c], tinted[c], u_color_tint_opacity);
    finalColor[c] = detail::mix_f(s, origRGB[c], finalColor[c], u_degree);
  }

  return detail::finish(s, {finalColor[0], finalColor[1], finalColor[2], origSample[3]});
}

// -----------------------------------------------------------------------------
// Shared helper for ASCIILab.frag & ASCIILabSubject.frag
// -----------------------------------------------------------------------------
namespace detail {
inline void validate_indices(const std::vector<Halide::Var> &indices) {
  if (indices.empty() || indices.size() > 2)
    throw std::invalid_argument("ascii_edge_glow_consumers requires 1 or 2 pixel Vars");
}

inline void schedule_func1(Halide::Func f,
                           const std::vector<Halide::Var> &indices,
                           const Halide::Target &target) {
  f.compute_root();
  if (target.has_gpu_feature()) {
    Halide::Var bx, by, tx, ty;
    if (indices.size() == 1)
      f.gpu_tile(indices[0], bx, tx, 32, Halide::TailStrategy::GuardWithIf);
    else
      f.gpu_tile(indices[0], indices[1], bx, by, tx, ty, 8, 8, Halide::TailStrategy::GuardWithIf);
  } else {
    f.vectorize(indices[0], 8, Halide::TailStrategy::GuardWithIf);
  }
}

inline void schedule_func2d(Halide::Func f,
                            const Halide::RDom &r,
                            const std::vector<Halide::Var> &indices,
                            const Halide::Target &target) {
  f.compute_root();
  if (target.has_gpu_feature()) {
    Halide::Var bx, by, tx, ty;
    if (indices.size() == 1) {
      f.gpu_tile(indices[0], bx, tx, 32, Halide::TailStrategy::GuardWithIf);
      f.update().gpu_tile(indices[0], bx, tx, 32, Halide::TailStrategy::GuardWithIf).reorder(r.x, r.y, tx, bx);
    } else {
      f.gpu_tile(indices[0], indices[1], bx, by, tx, ty, 8, 8, Halide::TailStrategy::GuardWithIf);
      f.update().gpu_tile(indices[0], indices[1], bx, by, tx, ty, 8, 8, Halide::TailStrategy::GuardWithIf).reorder(r.x, r.y, tx, ty, bx, by);
    }
  } else {
    f.vectorize(indices[0], 8, Halide::TailStrategy::GuardWithIf);
    if (indices.size() == 1)
      f.update().reorder(r.x, r.y, indices[0]);
    else
      f.update().reorder(r.x, r.y, indices[0], indices[1]);
    f.update().vectorize(indices[0], 8, Halide::TailStrategy::GuardWithIf);
  }
}

inline Result ascii_lab_impl(const Sampler &s_texture,
                             const Sampler &s_char_atlas,
                             const Sampler &s_mask,
                             bool has_subject,
                             UVExpr uv,
                             UVExpr frag_coord,
                             UVExpr u_canvas_size,
                             Expr u_font_size,
                             Expr u_stride,
                             Expr u_char_count,
                             Expr u_contrast,
                             Expr u_img_color_mix,
                             Expr u_ascii_opacity,
                             Expr u_img_opacity,
                             Expr u_mapping_mode,
                             Expr u_overlay_mode,
                             Vec3 u_ascii_color,
                             Vec3 u_bg_color,
                             Expr u_bg_opacity,
                             Expr u_degree,
                             const std::vector<Halide::Var> &indices,
                             const Halide::Target &target) {
  validate_indices(indices);
  std::vector<Expr> args(indices.begin(), indices.end());

  Halide::Func init_func("ascii_lab_init");
  {
    detail::Stage sp;
    UVExpr p_uv = sp.inputs(uv);
    Expr p_fs = sp.let(u_font_size);
    Expr p_st = sp.let(u_stride);
    Expr p_cc = sp.let(u_char_count);
    sp.valid = sp.valid && (p_cc >= 1.0f);
    RGBA origSample = detail::sample(sp, s_texture, p_uv, 0xFu);
    UVExpr p_fc = sp.inputs(frag_coord);
    Expr stridePx = sp.let(Halide::max(2.0f, p_st));
    Expr fontPx = sp.let(Halide::max(4.0f, p_fs));
    Expr glyphWPx = sp.mul(fontPx, 0.5f);
    UVExpr ownOrigin{sp.mul(sp.let(Halide::floor(sp.div(p_fc[0], stridePx))), stridePx),
                     sp.mul(sp.let(Halide::floor(sp.div(p_fc[1], stridePx))), stridePx)};
    Expr half_stride = sp.let(Halide::floor(sp.mul(stridePx, 0.5f)));
    Expr max_gx = sp.let(Halide::max(glyphWPx, 0.0001f));
    Expr max_fp = sp.let(Halide::max(fontPx, 0.0001f));
    Expr cm1 = sp.sub(p_cc, 1.0f);
    init_func(indices) = Halide::Tuple(
        sp.seal(sp.valid),
        sp.seal(origSample[0]), sp.seal(origSample[1]), sp.seal(origSample[2]), sp.seal(origSample[3]),
        sp.seal(stridePx), sp.seal(fontPx), sp.seal(glyphWPx),
        sp.seal(ownOrigin[0]), sp.seal(ownOrigin[1]),
        sp.seal(half_stride), sp.seal(max_gx), sp.seal(max_fp), sp.seal(cm1));
  }
  schedule_func1(init_func, indices, target);

  Halide::Func accum("ascii_lab_accum");
  accum(indices) = Halide::Tuple(
      init_func(args)[0],
      Expr(0.0f),
      init_func(args)[1], init_func(args)[2], init_func(args)[3],
      Expr(0.0f));

  // Search grid: dx in [0..5], dy in [0..11], dy outer, dx inner.
  Halide::RDom r(0, 6, 0, 12);
  {
    Expr pv = accum(args)[0];
    Expr pcm = accum(args)[1];
    Expr psr = accum(args)[2], psg = accum(args)[3], psb = accum(args)[4];
    Expr pfound = accum(args)[5];

    Expr stridePx = init_func(args)[5];
    Expr fontPx = init_func(args)[6];
    Expr glyphWPx = init_func(args)[7];
    Expr ownOriginX = init_func(args)[8];
    Expr ownOriginY = init_func(args)[9];
    Expr half_stride = init_func(args)[10];
    Expr max_gx = init_func(args)[11];
    Expr max_fp = init_func(args)[12];
    Expr cm1 = init_func(args)[13];

    detail::Stage sc;
    UVExpr l_fc = sc.inputs(frag_coord);
    UVExpr l_cs = sc.inputs(u_canvas_size);
    Expr dx_f = Halide::cast<float>(r.x);
    Expr dy_f = Halide::cast<float>(r.y);
    Expr y_ok = (sc.mul(dy_f, stridePx) < fontPx);
    Expr x_ok = (sc.mul(dx_f, stridePx) < glyphWPx);

    UVExpr candOrigin{sc.sub(ownOriginX, sc.mul(dx_f, stridePx)),
                      sc.sub(ownOriginY, sc.mul(dy_f, stridePx))};
    Expr orig_ok = (candOrigin[0] >= sc.sub(0.0f, stridePx)) && (candOrigin[1] >= sc.sub(0.0f, stridePx));
    UVExpr gl{sc.div(sc.sub(l_fc[0], candOrigin[0]), max_gx),
              sc.div(sc.sub(l_fc[1], candOrigin[1]), max_fp)};
    Expr gl_ok = (gl[0] >= 0.0f) && (gl[0] <= 1.0f) && (gl[1] >= 0.0f) && (gl[1] <= 1.0f);

    UVExpr candCenterPx{sc.add(sc.add(candOrigin[0], half_stride), 0.5f),
                        sc.add(sc.add(candOrigin[1], half_stride), 0.5f)};
    UVExpr candCenterUV{sc.div(candCenterPx[0], l_cs[0]),
                        sc.div(candCenterPx[1], l_cs[1])};

    Expr subj_ok = Halide::cast<bool>(true);
    if (has_subject) {
      Expr subj = sc.let(Halide::clamp(
          detail::sample(sc, s_mask, detail::clamp_uv01(sc, candCenterUV), 0x1u)[0], 0.0f, 1.0f));
      subj_ok = !(subj < 0.5f);
    }

    Expr active = (pfound < 0.5f) && y_ok && x_ok && orig_ok && gl_ok && subj_ok;

    detail::Stage sm;
    Expr l_con = sm.let(u_contrast);
    Expr l_cc = sm.let(u_char_count);
    Expr l_mm = sm.let(u_mapping_mode);
    Expr l_om = sm.let(u_overlay_mode);
    RGBA candSrc = detail::sample(sm, s_texture, detail::clamp_uv01(sm, candCenterUV), 0x7u);
    Expr candLuma = sm.add(sm.add(sm.mul(candSrc[0], 0.299f), sm.mul(candSrc[1], 0.587f)),
                           sm.mul(candSrc[2], 0.114f));
    Expr candLAdj = sm.let(Halide::clamp(sm.add(sm.mul(sm.sub(candLuma, 0.5f), l_con), 0.5f), 0.0f, 1.0f));

    // Mode 2 (Edge)
    detail::Stage se;
    Expr edgePx = se.let(Halide::max(1.0f, se.mul(stridePx, 0.125f)));
    UVExpr ts{se.div(edgePx, l_cs[0]), se.div(edgePx, l_cs[1])};
    Expr l_tl = detail::sample_luma(se, s_texture, {se.sub(candCenterUV[0], ts[0]), se.sub(candCenterUV[1], ts[1])});
    Expr l_t  = detail::sample_luma(se, s_texture, {candCenterUV[0], se.sub(candCenterUV[1], ts[1])});
    Expr l_tr = detail::sample_luma(se, s_texture, {se.add(candCenterUV[0], ts[0]), se.sub(candCenterUV[1], ts[1])});
    Expr l_l  = detail::sample_luma(se, s_texture, {se.sub(candCenterUV[0], ts[0]), candCenterUV[1]});
    Expr l_r  = detail::sample_luma(se, s_texture, {se.add(candCenterUV[0], ts[0]), candCenterUV[1]});
    Expr l_bl = detail::sample_luma(se, s_texture, {se.sub(candCenterUV[0], ts[0]), se.add(candCenterUV[1], ts[1])});
    Expr l_b  = detail::sample_luma(se, s_texture, {candCenterUV[0], se.add(candCenterUV[1], ts[1])});
    Expr l_br = detail::sample_luma(se, s_texture, {se.add(candCenterUV[0], ts[0]), se.add(candCenterUV[1], ts[1])});
    Expr gxm = se.add(se.add(se.sub(se.sub(se.sub(0.0f, l_tl), se.mul(2.0f, l_l)), l_bl), l_tr),
                      se.add(se.mul(2.0f, l_r), l_br));
    Expr gym = se.add(se.add(se.sub(se.sub(se.sub(0.0f, l_tl), se.mul(2.0f, l_t)), l_tr), l_bl),
                      se.add(se.mul(2.0f, l_b), l_br));
    Expr edgeMag = se.let(Halide::clamp(se.let(Halide::sqrt(se.add(se.mul(gxm, gxm), se.mul(gym, gym)))), 0.0f, 1.0f));
    Expr idx_m2 = se.let(Halide::floor(se.mul(edgeMag, cm1)));
    Expr skip_m2 = Halide::select(idx_m2 < 1.0f, 1.0f, 0.0f);

    // Mode 3 (Scatter)
    detail::Stage ss;
    Expr r1 = detail::hash21(ss, candOrigin);
    Expr r2 = detail::hash21(ss, {ss.add(candOrigin[0], 17.1f), ss.add(candOrigin[1], 33.7f)});
    Expr skip_m3 = Halide::select(r1 > candLAdj, 1.0f, 0.0f);
    Expr idx_m3 = ss.add(1.0f, ss.let(Halide::floor(ss.mul(r2, cm1))));

    Expr m0 = (l_mm < 0.5f);
    Expr m1 = (l_mm < 1.5f);
    Expr m2 = (l_mm < 2.5f);
    sm.valid = sm.valid && Halide::select(!m1 && m2, se.seal(se.valid),
                                          Halide::select(!m1 && !m2, ss.seal(ss.valid), Halide::cast<bool>(true)));

    Expr idx_m0 = sm.let(Halide::floor(sm.mul(candLAdj, cm1)));
    Expr idx_m1 = sm.let(Halide::floor(sm.mul(sm.sub(1.0f, candLAdj), cm1)));
    Expr candIdx = Halide::select(m0, idx_m0, Halide::select(m1, idx_m1,
                                  Halide::select(m2, se.seal(idx_m2), ss.seal(idx_m3))));
    Expr candSkip = Halide::select(m1, 0.0f, Halide::select(m2, se.seal(skip_m2), ss.seal(skip_m3)));

    candIdx = sm.let(Halide::clamp(candIdx, 0.0f, cm1));
    candIdx = sm.let(Halide::select((l_om > 2.5f) && (candIdx < 0.5f),
                                    sm.let(Halide::min(1.0f, cm1)), candIdx));
    UVExpr atlasUV{sm.div(sm.add(candIdx, gl[0]), l_cc), gl[1]};
    Expr mask = detail::sample(sm, s_char_atlas, detail::clamp_uv01(sm, atlasUV), 0x1u)[0];
    mask = Halide::select(candSkip > 0.5f, 0.0f, mask);

    Expr sm_v = sm.seal(sm.valid);
    Expr sm_mask = sm.seal(mask);
    Expr cs0 = sm.seal(candSrc[0]), cs1 = sm.seal(candSrc[1]), cs2 = sm.seal(candSrc[2]);
    Expr hit = active && (sm_mask > 0.01f);
    Expr step_ok = sc.seal(Halide::select(active, sc.valid && sm_v, Halide::cast<bool>(true)));
    accum(args) = Halide::Tuple(
        pv && step_ok,
        sc.seal(Halide::select(hit, sm_mask, pcm)),
        sc.seal(Halide::select(hit, cs0, psr)),
        sc.seal(Halide::select(hit, cs1, psg)),
        sc.seal(Halide::select(hit, cs2, psb)),
        sc.seal(Halide::select(hit, Expr(1.0f), pfound)));
  }
  schedule_func2d(accum, r, indices, target);

  detail::Stage s;
  s.valid = s.valid && accum(args)[0];
  Expr finalCharMask = s.let(accum(args)[1]);
  Vec3 origRGB{s.let(init_func(args)[1]), s.let(init_func(args)[2]), s.let(init_func(args)[3])};
  Expr origA = s.let(init_func(args)[4]);
  Vec3 finalSrcRGB{s.let(accum(args)[2]), s.let(accum(args)[3]), s.let(accum(args)[4])};

  u_img_color_mix = s.let(u_img_color_mix);
  u_ascii_opacity = s.let(u_ascii_opacity);
  if (!has_subject) u_img_opacity = s.let(u_img_opacity);
  u_overlay_mode = s.let(u_overlay_mode);
  u_ascii_color = s.inputs(u_ascii_color);
  if (has_subject) {
    u_bg_color = s.inputs(u_bg_color);
    u_bg_opacity = s.let(u_bg_opacity);
  }
  u_degree = s.let(u_degree);

  Expr invert_ov = (u_overlay_mode > 2.5f);
  Expr cmix = s.let(Halide::clamp(u_img_color_mix, 0.0f, 1.0f));
  Vec3 charRGB;
  for (int c = 0; c < 3; ++c)
    charRGB[c] = s.let(Halide::select(invert_ov, finalSrcRGB[c], detail::mix_f(s, u_ascii_color[c], finalSrcRGB[c], cmix)));

  Vec3 bgRGB;
  if (!has_subject) {
    Expr show_img = (u_overlay_mode < 0.5f) || ((u_overlay_mode >= 1.5f) && (u_overlay_mode < 2.5f));
    for (int c = 0; c < 3; ++c)
      bgRGB[c] = s.let(Halide::select(show_img, detail::mix_f(s, 0.0f, origRGB[c], u_img_opacity), 0.0f));
  } else {
    Expr bgo = s.let(Halide::clamp(u_bg_opacity, 0.0f, 1.0f));
    for (int c = 0; c < 3; ++c) bgRGB[c] = detail::mix_f(s, origRGB[c], u_bg_color[c], bgo);
  }

  Expr alpha = s.let(Halide::clamp(s.mul(finalCharMask, u_ascii_opacity), 0.0f, 1.0f));
  Vec3 out;
  for (int c = 0; c < 3; ++c) {
    Expr fc = detail::mix_f(s, bgRGB[c], charRGB[c], alpha);
    out[c] = detail::mix_f(s, origRGB[c], fc, u_degree);
  }
  return detail::finish(s, {out[0], out[1], out[2], origA});
}
} // namespace detail

// -----------------------------------------------------------------------------
// glsl/SpecialEffect/ASCIILab.frag
// -----------------------------------------------------------------------------
inline Result ascii_lab(const Sampler &s_texture,
                        const Sampler &s_char_atlas,
                        UVExpr uv,
                        UVExpr frag_coord,
                        UVExpr u_canvas_size,
                        Expr u_font_size,
                        Expr u_stride,
                        Expr u_char_count,
                        Expr u_contrast,
                        Expr u_img_color_mix,
                        Expr u_ascii_opacity,
                        Expr u_img_opacity,
                        Expr u_mapping_mode,
                        Expr u_overlay_mode,
                        Vec3 u_ascii_color,
                        Expr u_degree,
                        const std::vector<Halide::Var> &indices,
                        const Halide::Target &target) {
  if (!s_texture || !s_char_atlas)
    throw std::invalid_argument("missing ASCIILab sampler");
  uv_remap::detail::types(uv);
  uv_remap::detail::types(frag_coord);
  uv_remap::detail::types(u_canvas_size);
  uv_remap::detail::f32_type(u_font_size);
  uv_remap::detail::f32_type(u_stride);
  uv_remap::detail::f32_type(u_char_count);
  uv_remap::detail::f32_type(u_contrast);
  uv_remap::detail::f32_type(u_img_color_mix);
  uv_remap::detail::f32_type(u_ascii_opacity);
  uv_remap::detail::f32_type(u_img_opacity);
  uv_remap::detail::f32_type(u_mapping_mode);
  uv_remap::detail::f32_type(u_overlay_mode);
  detail::check_f32_3(u_ascii_color);
  uv_remap::detail::f32_type(u_degree);
  return detail::ascii_lab_impl(
      s_texture, s_char_atlas, Sampler{}, false, uv, frag_coord, u_canvas_size,
      u_font_size, u_stride, u_char_count, u_contrast, u_img_color_mix,
      u_ascii_opacity, u_img_opacity, u_mapping_mode, u_overlay_mode,
      u_ascii_color, {Expr(0.f), Expr(0.f), Expr(0.f)}, Expr(0.f), u_degree,
      indices, target);
}

// -----------------------------------------------------------------------------
// glsl/SpecialEffect/ASCIILabSubject.frag
// -----------------------------------------------------------------------------
inline Result ascii_lab_subject(const Sampler &s_texture,
                                const Sampler &s_char_atlas,
                                const Sampler &s_mask,
                                UVExpr uv,
                                UVExpr frag_coord,
                                UVExpr u_canvas_size,
                                Expr u_font_size,
                                Expr u_stride,
                                Expr u_char_count,
                                Expr u_contrast,
                                Expr u_img_color_mix,
                                Expr u_ascii_opacity,
                                Expr u_mapping_mode,
                                Expr u_overlay_mode,
                                Vec3 u_ascii_color,
                                Vec3 u_bg_color,
                                Expr u_bg_opacity,
                                Expr u_degree,
                                const std::vector<Halide::Var> &indices,
                                const Halide::Target &target) {
  if (!s_texture || !s_char_atlas || !s_mask)
    throw std::invalid_argument("missing ASCIILabSubject sampler");
  uv_remap::detail::types(uv);
  uv_remap::detail::types(frag_coord);
  uv_remap::detail::types(u_canvas_size);
  uv_remap::detail::f32_type(u_font_size);
  uv_remap::detail::f32_type(u_stride);
  uv_remap::detail::f32_type(u_char_count);
  uv_remap::detail::f32_type(u_contrast);
  uv_remap::detail::f32_type(u_img_color_mix);
  uv_remap::detail::f32_type(u_ascii_opacity);
  uv_remap::detail::f32_type(u_mapping_mode);
  uv_remap::detail::f32_type(u_overlay_mode);
  detail::check_f32_3(u_ascii_color);
  detail::check_f32_3(u_bg_color);
  uv_remap::detail::f32_type(u_bg_opacity);
  uv_remap::detail::f32_type(u_degree);
  return detail::ascii_lab_impl(
      s_texture, s_char_atlas, s_mask, true, uv, frag_coord, u_canvas_size,
      u_font_size, u_stride, u_char_count, u_contrast, u_img_color_mix,
      u_ascii_opacity, Expr(0.f), u_mapping_mode, u_overlay_mode,
      u_ascii_color, u_bg_color, u_bg_opacity, u_degree, indices, target);
}

// -----------------------------------------------------------------------------
// glsl/SpecialEffect/EdgeStriations.frag
// -----------------------------------------------------------------------------
inline Result edge_striations(const Sampler &s_texture,
                              const Sampler &s_mask,
                              UVExpr uv,
                              Expr u_band,
                              Expr u_factor,
                              Expr u_imageheight) {
  if (!s_texture || !s_mask)
    throw std::invalid_argument("missing EdgeStriations sampler");
  uv_remap::detail::types(uv);
  uv_remap::detail::f32_type(u_band);
  uv_remap::detail::f32_type(u_factor);
  uv_remap::detail::f32_type(u_imageheight);

  detail::Stage s;
  uv = s.inputs(uv);
  u_band = s.let(u_band);
  u_factor = s.let(u_factor);
  u_imageheight = s.let(u_imageheight);

  RGBA src_color = detail::sample(s, s_texture, uv, 0xFu);
  Expr yh = s.mul(uv[1], u_imageheight);
  Expr fy = s.let(Halide::floor(yh));
  Expr band2 = s.mul(u_band, 2.0f);
  Expr q = s.let(Halide::floor(s.div(fy, band2)));
  Expr mval = s.sub(fy, s.mul(band2, q));
  Expr in_band = (mval < u_band);

  detail::Stage sb;
  Expr dotv = sb.add(sb.mul(yh, 23.14069f), sb.mul(yh, 2.665144f));
  Expr rnd = detail::fract_f(sb, sb.mul(sb.let(Halide::cos(dotv)), 12345.6789f));
  Expr mask_r = detail::sample(sb, s_mask, uv, 0x1u)[0];
  Expr m_random = sb.mul(rnd, mask_r);
  UVExpr uv1{sb.add(uv[0], sb.mul(sb.mul(0.01f, m_random), u_factor)), uv[1]};
  RGBA shifted = detail::sample(sb, s_texture, uv1, 0x7u);

  s.valid = s.valid && Halide::select(in_band, sb.seal(sb.valid), Halide::cast<bool>(true));
  Vec3 out{s.let(Halide::select(in_band, sb.seal(shifted[0]), src_color[0])),
           s.let(Halide::select(in_band, sb.seal(shifted[1]), src_color[1])),
           s.let(Halide::select(in_band, sb.seal(shifted[2]), src_color[2]))};

  return detail::finish(s, {out[0], out[1], out[2], src_color[3]});
}

} // namespace pixelmaster::graph::ascii_edge_glow_consumers
