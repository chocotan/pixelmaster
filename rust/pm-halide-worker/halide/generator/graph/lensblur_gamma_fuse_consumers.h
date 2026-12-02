#pragma once
#include "uv_remap.h"
#include <array>
#include <stdexcept>

// Exact provided-input bodies of:
//   - glsl/LensBlur/LB_Fuse.frag
//   - glsl/LensBlur/LB_Gamma.frag
//   - glsl/LensBlur/LB_GammaInv.frag
//   - glsl/LensBlur/LB_SrcGamma.frag
// All samplers, varyings and uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::lensblur_gamma_fuse_consumers {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;
using Vec3 = std::array<Expr, 3>;
using Vec4 = std::array<Expr, 4>;
using Mat4 = std::array<Expr, 16>; // GLSL column-major mat4: col*4 + row

struct Result {
  RGBA rgba;
  Expr valid;
};

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error(
        "lensblur_gamma_fuse_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

inline void check_f32_3(const Vec3 &v) { uv_remap::detail::types(v); }
inline void check_f32_4(const Vec4 &v) { uv_remap::detail::types(v); }
inline void check_f32_16(const Mat4 &m) { uv_remap::detail::types(m); }

// Pass Stage-bound Variables directly (never s.seal(uv[k])) to keep Let DAGs linear.
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback)
    throw std::invalid_argument("missing lensblur_gamma_fuse sampler");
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

inline Expr pow_pos(Stage &s, Expr base, Expr exp) {
  Expr b = s.let(base);
  Expr e = s.let(exp);
  s.valid = s.valid && (b >= 0.0f) && ((b > 0.0f) || (e > 0.0f));
  Expr safe_b = Halide::select(b > 0.0f, b, 1.0f);
  Expr p = Halide::select(b > 0.0f, Halide::pow(safe_b, e),
                          Halide::select(e > 0.0f, 0.0f, 1.0f));
  return s.let(p);
}

inline Expr sqrt_nonneg(Stage &s, Expr x) {
  Expr v = s.let(x);
  s.valid = s.valid && (v >= 0.0f);
  return s.let(Halide::sqrt(Halide::select(v >= 0.0f, v, 0.0f)));
}

inline Expr sign_f(Stage &s, Expr x) {
  return s.let(Halide::select(x > 0.0f, 1.0f, Halide::select(x < 0.0f, -1.0f, 0.0f)));
}

inline Expr mod_f(Stage &s, Expr a, Expr b) {
  Expr q = s.let(Halide::floor(s.div(a, b)));
  return s.sub(a, s.mul(b, q));
}

// Column-major mat4 * vec4
inline Vec4 mat4_mul_vec4(Stage &s, const Mat4 &m, const Vec4 &v) {
  Vec4 out;
  for (int r = 0; r < 4; ++r) {
    Expr t0 = s.mul(m[0 * 4 + r], v[0]);
    Expr t1 = s.mul(m[1 * 4 + r], v[1]);
    Expr t2 = s.mul(m[2 * 4 + r], v[2]);
    Expr t3 = s.mul(m[3 * 4 + r], v[3]);
    out[r] = s.add(s.add(t0, t1), s.add(t2, t3));
  }
  return out;
}
} // namespace detail

// -----------------------------------------------------------------------------
// glsl/LensBlur/LB_Fuse.frag
// -----------------------------------------------------------------------------
inline Result lb_fuse(const Sampler &fg_img,
                      const Sampler &bg_img,
                      const Sampler &org_img,
                      const Sampler &hp_mask_depth_img,
                      const Sampler &depth_paint_img,
                      const Sampler &p_hsm,
                      const Sampler &pNoiseTex,
                      const Sampler &alpha_img,
                      UVExpr uv_out,
                      UVExpr dst_size,
                      UVExpr ratio_width_height,
                      UVExpr new_width_height,
                      Vec3 strength_rgb,
                      Vec4 depth_para,
                      Expr fNoise,
                      UVExpr radius_min_ratio,
                      Vec3 up_para) {
  if (!fg_img || !bg_img || !org_img || !hp_mask_depth_img ||
      !depth_paint_img || !p_hsm || !pNoiseTex || !alpha_img)
    throw std::invalid_argument("missing LB_Fuse sampler");
  uv_remap::detail::types(uv_out);
  uv_remap::detail::types(dst_size);
  uv_remap::detail::types(ratio_width_height);
  uv_remap::detail::types(new_width_height);
  detail::check_f32_3(strength_rgb);
  detail::check_f32_4(depth_para);
  uv_remap::detail::f32_type(fNoise);
  uv_remap::detail::types(radius_min_ratio);
  detail::check_f32_3(up_para);

  detail::Stage s;
  uv_out = s.inputs(uv_out);
  dst_size = s.inputs(dst_size);
  ratio_width_height = s.inputs(ratio_width_height);
  new_width_height = s.inputs(new_width_height);
  strength_rgb = s.inputs(strength_rgb);
  depth_para = s.inputs(depth_para);
  fNoise = s.let(fNoise);
  radius_min_ratio = s.inputs(radius_min_ratio);
  up_para = s.inputs(up_para);

  Expr depth_min = depth_para[0];
  Expr depth_max = depth_para[1];
  Expr depth_mid = s.mul(s.add(depth_min, depth_max), 0.5f);
  Expr depth_base = depth_para[2];
  Expr depth_ratio = depth_para[3];

  RGBA fg_color_small = detail::sample(s, fg_img, uv_out, 0xFu);
  RGBA bg_color_small = detail::sample(s, bg_img, uv_out, 0x7u);
  RGBA org_color = detail::sample(s, org_img, uv_out, 0x7u);
  RGBA hp_mask_depth = detail::sample(s, hp_mask_depth_img, uv_out, 0x7u);
  RGBA depth_paint = detail::sample(s, depth_paint_img, uv_out, 0x3u);
  RGBA alpha_tex = detail::sample(s, alpha_img, uv_out, 0x1u);

  Expr hp_depth = s.mul(hp_mask_depth[1], 255.0f);
  Expr depth = depth_paint[0];
  Expr paint_weight = depth_paint[1];

  Expr mask = hp_mask_depth[0];
  Expr mw0 = s.let(Halide::min(s.mul(mask, 1.1f), 1.0f));
  Expr mask_weight = s.mul(s.mul(s.sub(s.sub(3.0f, mw0), mw0), mw0), mw0);

  // UpImg(0.0, depth * 255.0, hp_mask_depth.b, fg_color_small, org_color)
  // UpImg(1.0, depth * 255.0, hp_mask_depth.b, bg_color_small, org_color)
  Expr depth255 = s.mul(depth, 255.0f);
  Expr depth_diff = s.let(Halide::abs(s.sub(depth255, up_para[0])));
  Expr base_up_alpha =
      s.let(Halide::clamp(s.mul(s.sub(depth_diff, up_para[1]), up_para[2]), 0.0f, 1.0f));

  Expr fg_alpha_tap = Halide::select(alpha_tex[0] > 0.0f, 1.0f, 0.0f);
  Expr up_alpha_fg = s.let(Halide::max(base_up_alpha, fg_alpha_tap));
  Vec3 fg_color_rgb;
  for (int c = 0; c < 3; ++c)
    fg_color_rgb[c] =
        s.let(Halide::clamp(detail::mix_f(s, org_color[c], fg_color_small[c], up_alpha_fg),
                            0.0f, 1.0f));
  Expr fg_color_a0 = fg_color_small[3];

  Expr up_alpha_bg = s.let(Halide::max(base_up_alpha, hp_mask_depth[2]));
  Vec3 bg_color_rgb;
  for (int c = 0; c < 3; ++c)
    bg_color_rgb[c] =
        s.let(Halide::clamp(detail::mix_f(s, org_color[c], bg_color_small[c], up_alpha_bg),
                            0.0f, 1.0f));

  Expr fg_color_a = s.mul(s.mul(s.sub(s.sub(3.0f, fg_color_a0), fg_color_a0), fg_color_a0),
                          fg_color_a0);
  Expr cond_fga = (fg_color_a > 0.0f);
  Expr abs_hp = s.let(Halide::abs(s.sub(hp_depth, depth_mid)));
  Expr ratio2 = s.let(Halide::clamp(s.mul(s.sub(abs_hp, depth_base), depth_ratio), 0.0f, 1.0f));
  Expr mw_fg = s.add(s.mul(mask_weight, s.sub(1.0f, ratio2)), s.mul(fg_color_a, ratio2));
  mask_weight = s.let(Halide::select(cond_fga, mw_fg, mask_weight));
  mask_weight = s.let(Halide::max(mask_weight, paint_weight));

  Expr ratio = s.let(
      Halide::clamp(s.mul(s.sub(s.sub(hp_depth, depth_mid), depth_base), depth_ratio),
                    0.0f, 1.0f));

  Vec3 dst_color;
  for (int c = 0; c < 3; ++c) {
    Expr new_c = detail::mix_f(s, bg_color_rgb[c], fg_color_rgb[c], mask_weight);
    dst_color[c] =
        s.let(Halide::clamp(detail::mix_f(s, new_c, fg_color_rgb[c], ratio), 0.0f, 1.0f));
  }

  Expr use_noise = (fNoise > 0.0f);
  detail::Stage sn;
  sn.valid = sn.valid && (new_width_height[0] >= 1.0f) && (new_width_height[1] >= 1.0f);
  Expr ra_abs = sn.let(Halide::abs(sn.sub(depth255, depth_mid)));
  Expr radius_alpha = sn.let(Halide::clamp(
      sn.mul(sn.sub(ra_abs, radius_min_ratio[0]), radius_min_ratio[1]), 0.0f, 1.0f));
  radius_alpha = sn.let(
      Halide::select(depth < depth_min, sn.mul(radius_alpha, 0.5f), radius_alpha));
  Expr px = sn.mul(uv_out[0], dst_size[0]);
  Expr py = sn.mul(uv_out[1], dst_size[1]);

  Expr Y = sn.add(sn.add(sn.mul(0.257f, dst_color[0]), sn.mul(0.504f, dst_color[1])),
                  sn.mul(0.098f, dst_color[2]));
  Expr V = sn.sub(sn.sub(sn.mul(0.439f, dst_color[0]), sn.mul(0.368f, dst_color[1])),
                  sn.mul(0.071f, dst_color[2]));
  Expr U = sn.add(sn.sub(sn.mul(-0.148f, dst_color[0]), sn.mul(0.291f, dst_color[1])),
                  sn.mul(0.439f, dst_color[2]));

  Expr hsm_index_f = sn.let(Halide::clamp(sn.div(Y, sn.div(219.0f, 255.0f)), 0.0f, 1.0f));
  RGBA hsm_weight = detail::sample(sn, p_hsm, {hsm_index_f, Expr(0.5f)}, 0x7u);

  Expr noise_x = sn.let(
      Halide::clamp(sn.mul(px, ratio_width_height[0]), 0.0f, sn.sub(new_width_height[0], 1.0f)));
  Expr noise_y = sn.let(
      Halide::clamp(sn.mul(py, ratio_width_height[1]), 0.0f, sn.sub(new_width_height[1], 1.0f)));
  noise_x = detail::mod_f(sn, noise_x, Expr(1024.0f));
  noise_y = detail::mod_f(sn, noise_y, Expr(1024.0f));
  RGBA noise_rgb = detail::sample(
      sn, pNoiseTex, {sn.div(noise_x, 1024.0f), sn.div(noise_y, 1024.0f)}, 0x7u);

  Expr nr = sn.mul(sn.mul(sn.mul(sn.sub(noise_rgb[0], 0.5f), strength_rgb[0]), radius_alpha),
                   hsm_weight[0]);
  Expr ng = sn.mul(sn.mul(sn.mul(sn.sub(noise_rgb[1], 0.5f), strength_rgb[1]), radius_alpha),
                   hsm_weight[1]);
  Expr nb = sn.mul(sn.mul(sn.mul(sn.sub(noise_rgb[2], 0.5f), strength_rgb[2]), radius_alpha),
                   hsm_weight[2]);

  Expr Y2 = sn.let(Halide::clamp(sn.add(Y, nr), 0.0f, sn.div(219.06f, 255.0f)));
  Expr V2 = sn.let(
      Halide::clamp(sn.add(V, ng), sn.div(-111.96f, 255.0f), sn.div(111.96f, 255.0f)));
  Expr U2 = sn.let(
      Halide::clamp(sn.add(U, nb), sn.div(-111.92f, 255.0f), sn.div(111.92f, 255.0f)));

  Expr out_r = sn.let(Halide::clamp(sn.add(sn.mul(1.164f, Y2), sn.mul(1.596f, V2)), 0.0f, 1.0f));
  Expr out_g = sn.let(Halide::clamp(
      sn.sub(sn.sub(sn.mul(1.164f, Y2), sn.mul(0.813f, V2)), sn.mul(0.391f, U2)), 0.0f, 1.0f));
  Expr out_b = sn.let(Halide::clamp(sn.add(sn.mul(1.164f, Y2), sn.mul(2.018f, U2)), 0.0f, 1.0f));

  s.valid = s.valid && Halide::select(use_noise, sn.seal(sn.valid), Halide::cast<bool>(true));
  dst_color[0] = s.let(Halide::select(use_noise, sn.seal(out_r), dst_color[0]));
  dst_color[1] = s.let(Halide::select(use_noise, sn.seal(out_g), dst_color[1]));
  dst_color[2] = s.let(Halide::select(use_noise, sn.seal(out_b), dst_color[2]));

  return detail::finish(s, {dst_color[0], dst_color[1], dst_color[2], Expr(1.0f)});
}

// -----------------------------------------------------------------------------
// glsl/LensBlur/LB_Gamma.frag
// -----------------------------------------------------------------------------
inline Result lb_gamma(const Sampler &s_texture,
                       const Sampler &depth_texture,
                       UVExpr uv_src,
                       Vec3 gamma_degree1,
                       Vec3 gamma_degree2,
                       Vec3 gamma_degree3) {
  if (!s_texture || !depth_texture)
    throw std::invalid_argument("missing LB_Gamma sampler");
  uv_remap::detail::types(uv_src);
  detail::check_f32_3(gamma_degree1);
  detail::check_f32_3(gamma_degree2);
  detail::check_f32_3(gamma_degree3);

  detail::Stage s;
  uv_src = s.inputs(uv_src);
  gamma_degree1 = s.inputs(gamma_degree1);
  gamma_degree2 = s.inputs(gamma_degree2);
  gamma_degree3 = s.inputs(gamma_degree3);

  RGBA color = detail::sample(s, s_texture, uv_src, 0x7u);
  RGBA depth_s = detail::sample(s, depth_texture, uv_src, 0x1u);
  (void)depth_s; // Note: saturation_func in raw LB_Gamma.frag is immediately overwritten by pow(color.rgb, gamma_degree1.r).

  Vec3 dst{color[0], color[1], color[2]};

  Expr en1 = (gamma_degree1[2] > 0.5f);
  detail::Stage s1;
  Vec3 d1;
  for (int c = 0; c < 3; ++c)
    d1[c] = detail::pow_pos(s1, color[c], gamma_degree1[0]);
  s.valid = s.valid && Halide::select(en1, s1.seal(s1.valid), Halide::cast<bool>(true));
  for (int c = 0; c < 3; ++c)
    dst[c] = s.let(Halide::select(en1, s1.seal(d1[c]), dst[c]));

  Expr en2 = (gamma_degree2[2] > 0.5f);
  detail::Stage s2;
  Vec3 d2;
  for (int c = 0; c < 3; ++c) {
    Expr denom = s2.add(s2.mul(gamma_degree2[0], s2.sub(1.0f, dst[c])), gamma_degree2[1]);
    d2[c] = s2.div(dst[c], denom);
  }
  s.valid = s.valid && Halide::select(en2, s2.seal(s2.valid), Halide::cast<bool>(true));
  for (int c = 0; c < 3; ++c)
    dst[c] = s.let(Halide::select(en2, s2.seal(d2[c]), dst[c]));

  Expr en3 = (gamma_degree3[2] > 0.5f);
  detail::Stage s3;
  Vec3 d3;
  for (int c = 0; c < 3; ++c)
    d3[c] = detail::pow_pos(s3, dst[c], gamma_degree3[0]);
  Expr th = s3.add(s3.mul(s3.sub(1.0f, gamma_degree3[1]), 0.45f), 0.4f);
  Expr denom3 = s3.sub(1.0f, th);
  for (int c = 0; c < 3; ++c) {
    Expr tmp = s3.let(Halide::clamp(s3.div(s3.sub(d3[c], th), denom3), 0.0f, 1.0f));
    Expr ratio = s3.mul(s3.mul(s3.mul(gamma_degree3[1], tmp), tmp), 5.0f);
    d3[c] = s3.add(d3[c], ratio);
  }
  s.valid = s.valid && Halide::select(en3, s3.seal(s3.valid), Halide::cast<bool>(true));
  for (int c = 0; c < 3; ++c)
    dst[c] = s.let(Halide::select(en3, s3.seal(d3[c]), dst[c]));

  return detail::finish(s, {dst[0], dst[1], dst[2], Expr(1.0f)});
}

// -----------------------------------------------------------------------------
// glsl/LensBlur/LB_GammaInv.frag
// -----------------------------------------------------------------------------
namespace detail {
inline Vec3 bokeh_inv_channel_group(Stage &s,
                                    const Vec3 &color_rgb,
                                    const Vec3 &dst_rgb,
                                    const Vec3 &g1,
                                    const Vec3 &g2,
                                    const Vec3 &g3) {
  Vec3 dst = dst_rgb;

  Expr en3 = (g3[2] > 0.5f);
  Stage s3;
  Vec3 d3 = dst;
  Expr nz_deg = (g3[1] != 0.0f);
  Stage s_hw;
  Expr th = s_hw.add(s_hw.mul(s_hw.sub(1.0f, g3[1]), 0.45f), 0.4f);
  Expr bt = s_hw.div(s_hw.mul(s_hw.sub(1.0f, th), s_hw.sub(1.0f, th)), s_hw.mul(g3[1], 5.0f));
  Vec3 hw_out;
  for (int c = 0; c < 3; ++c) {
    Expr rad = s_hw.add(s_hw.mul(bt, s_hw.sub(color_rgb[c], th)), s_hw.mul(s_hw.mul(0.25f, bt), bt));
    Expr take = (d3[c] > th);
    s_hw.valid = s_hw.valid && Halide::select(take, rad >= 0.0f, Halide::cast<bool>(true));
    Expr sq = s_hw.let(Halide::sqrt(Halide::select(rad >= 0.0f, rad, 0.0f)));
    Expr val = s_hw.add(s_hw.sub(th, s_hw.mul(0.5f, bt)), sq);
    hw_out[c] = s_hw.let(Halide::select(take, val, color_rgb[c]));
  }
  s3.valid = s3.valid && Halide::select(nz_deg, s_hw.seal(s_hw.valid), Halide::cast<bool>(true));
  for (int c = 0; c < 3; ++c)
    d3[c] = s3.let(Halide::select(nz_deg, s_hw.seal(hw_out[c]), color_rgb[c]));
  for (int c = 0; c < 3; ++c)
    d3[c] = pow_pos(s3, d3[c], g3[0]);
  s.valid = s.valid && Halide::select(en3, s3.seal(s3.valid), Halide::cast<bool>(true));
  for (int c = 0; c < 3; ++c)
    dst[c] = s.let(Halide::select(en3, s3.seal(d3[c]), dst[c]));

  Expr en2 = (g2[2] > 0.5f);
  Stage s2;
  Vec3 d2;
  Expr g2_sum = s2.add(g2[0], g2[2]);
  for (int c = 0; c < 3; ++c) {
    Expr num = s2.mul(g2_sum, dst[c]);
    Expr den = s2.add(1.0f, s2.mul(g2[0], dst[c]));
    d2[c] = s2.div(num, den);
  }
  s.valid = s.valid && Halide::select(en2, s2.seal(s2.valid), Halide::cast<bool>(true));
  for (int c = 0; c < 3; ++c)
    dst[c] = s.let(Halide::select(en2, s2.seal(d2[c]), dst[c]));

  Expr en1 = (g1[2] > 0.5f);
  Stage s1;
  Vec3 d1;
  for (int c = 0; c < 3; ++c)
    d1[c] = pow_pos(s1, dst[c], g1[0]);
  s.valid = s.valid && Halide::select(en1, s1.seal(s1.valid), Halide::cast<bool>(true));
  for (int c = 0; c < 3; ++c)
    dst[c] = s.let(Halide::select(en1, s1.seal(d1[c]), dst[c]));

  return dst;
}
} // namespace detail

inline Result lb_gamma_inv(const Sampler &s_texture,
                           const Sampler &s_radius_image_tex,
                           UVExpr uv_src,
                           Vec3 gamma_degree1,
                           Vec3 gamma_degree2,
                           Vec3 gamma_degree3,
                           Expr xTransverse,
                           Expr yTransverse,
                           Expr ca_max_offset,
                           Expr distortion,
                           UVExpr viewportSize) {
  if (!s_texture || !s_radius_image_tex)
    throw std::invalid_argument("missing LB_GammaInv sampler");
  uv_remap::detail::types(uv_src);
  detail::check_f32_3(gamma_degree1);
  detail::check_f32_3(gamma_degree2);
  detail::check_f32_3(gamma_degree3);
  uv_remap::detail::f32_type(xTransverse);
  uv_remap::detail::f32_type(yTransverse);
  uv_remap::detail::f32_type(ca_max_offset);
  uv_remap::detail::f32_type(distortion);
  uv_remap::detail::types(viewportSize);

  detail::Stage s;
  uv_src = s.inputs(uv_src);
  gamma_degree1 = s.inputs(gamma_degree1);
  gamma_degree2 = s.inputs(gamma_degree2);
  gamma_degree3 = s.inputs(gamma_degree3);
  xTransverse = s.let(xTransverse);
  yTransverse = s.let(yTransverse);
  ca_max_offset = s.let(ca_max_offset);
  distortion = s.let(distortion);
  viewportSize = s.inputs(viewportSize);

  Expr has_dist = (distortion != 0.0f);
  detail::Stage sf;
  UVExpr dif{sf.mul(sf.sub(uv_src[0], 0.5f), 2.0f), sf.mul(sf.sub(uv_src[1], 0.5f), 2.0f)};
  // distortion >= 0.0: sign(dif) * ff(abs(dif), distortion / 5.0)
  UVExpr abs_dif{sf.let(Halide::abs(dif[0])), sf.let(Halide::abs(dif[1]))};
  Expr dis_pos = sf.let(
      Halide::sqrt(sf.add(sf.mul(abs_dif[0], abs_dif[0]), sf.mul(abs_dif[1], abs_dif[1]))));
  Expr i_pos = sf.div(distortion, 5.0f);
  UVExpr uv_pos{
      sf.mul(detail::sign_f(sf, dif[0]),
             sf.sub(abs_dif[0], sf.mul(sf.div(abs_dif[0], sf.add(dis_pos, 1.0f)), i_pos))),
      sf.mul(detail::sign_f(sf, dif[1]),
             sf.sub(abs_dif[1], sf.mul(sf.div(abs_dif[1], sf.add(dis_pos, 1.0f)), i_pos)))};
  // distortion < 0.0: ff2(dif, -distortion / 20.0)
  Expr dis_neg = sf.let(Halide::sqrt(sf.add(sf.mul(dif[0], dif[0]), sf.mul(dif[1], dif[1]))));
  Expr i_neg = sf.div(sf.sub(0.0f, distortion), 20.0f);
  UVExpr uv_neg{sf.sub(dif[0], sf.mul(sf.mul(sf.mul(dif[0], dis_neg), dis_neg), i_neg)),
                sf.sub(dif[1], sf.mul(sf.mul(sf.mul(dif[1], dis_neg), dis_neg), i_neg))};
  Expr ge0 = (distortion >= 0.0f);
  UVExpr uv_dist{sf.add(sf.div(Halide::select(ge0, uv_pos[0], uv_neg[0]), 2.0f), 0.5f),
                 sf.add(sf.div(Halide::select(ge0, uv_pos[1], uv_neg[1]), 2.0f), 0.5f)};
  s.valid = s.valid && Halide::select(has_dist, sf.seal(sf.valid), Halide::cast<bool>(true));
  UVExpr uv{s.let(Halide::select(has_dist, sf.seal(uv_dist[0]), uv_src[0])),
            s.let(Halide::select(has_dist, sf.seal(uv_dist[1]), uv_src[1]))};

  RGBA color = detail::sample(s, s_texture, uv, 0xFu);
  Vec3 color_rgb{color[0], color[1], color[2]};

  Expr has_ca = (xTransverse > 0.0f) || (yTransverse > 0.0f);
  detail::Stage sca;
  RGBA rad_s = detail::sample(sca, s_radius_image_tex, uv, 0x2u);
  Expr focus = sca.let(Halide::abs(rad_s[1]));
  Expr limit = sca.mul(ca_max_offset, focus);
  Expr ox = sca.mul(xTransverse, limit);
  Expr oy = sca.mul(yTransverse, limit);
  UVExpr uv_px{sca.mul(uv[0], viewportSize[0]), sca.mul(uv[1], viewportSize[1])};
  UVExpr rUV{sca.let(Halide::clamp(sca.div(sca.add(uv_px[0], ox), viewportSize[0]), 0.0f, 1.0f)),
             sca.let(Halide::clamp(sca.div(sca.add(uv_px[1], oy), viewportSize[1]), 0.0f, 1.0f))};
  UVExpr gUV{sca.let(Halide::clamp(sca.div(sca.add(uv_px[0], sca.sub(0.0f, ox)), viewportSize[0]), 0.0f, 1.0f)),
             sca.let(Halide::clamp(sca.div(sca.add(uv_px[1], sca.sub(0.0f, oy)), viewportSize[1]), 0.0f, 1.0f))};
  RGBA r_tap = detail::sample(sca, s_texture, rUV, 0x7u);
  RGBA g_tap = detail::sample(sca, s_texture, gUV, 0x7u);
  Vec3 r_bokeh = detail::bokeh_inv_channel_group(
      sca, color_rgb, {r_tap[0], r_tap[1], r_tap[2]}, gamma_degree1, gamma_degree2, gamma_degree3);
  Vec3 g_bokeh = detail::bokeh_inv_channel_group(
      sca, color_rgb, {g_tap[0], g_tap[1], g_tap[2]}, gamma_degree1, gamma_degree2, gamma_degree3);
  Vec3 b_bokeh = detail::bokeh_inv_channel_group(
      sca, color_rgb, color_rgb, gamma_degree1, gamma_degree2, gamma_degree3);

  detail::Stage snoca;
  Vec3 plain_bokeh = detail::bokeh_inv_channel_group(
      snoca, color_rgb, color_rgb, gamma_degree1, gamma_degree2, gamma_degree3);

  s.valid = s.valid && Halide::select(has_ca, sca.seal(sca.valid), snoca.seal(snoca.valid));
  Vec3 dst{
      s.let(Halide::select(has_ca, sca.seal(r_bokeh[0]), snoca.seal(plain_bokeh[0]))),
      s.let(Halide::select(has_ca, sca.seal(g_bokeh[1]), snoca.seal(plain_bokeh[1]))),
      s.let(Halide::select(has_ca, sca.seal(b_bokeh[2]), snoca.seal(plain_bokeh[2])))};

  return detail::finish(s, {dst[0], dst[1], dst[2], color[3]});
}

// -----------------------------------------------------------------------------
// glsl/LensBlur/LB_SrcGamma.frag
// -----------------------------------------------------------------------------
namespace detail {
inline UVExpr src_gamma_coor(Stage &s, Expr pos) {
  Expr idx = s.mul(s.let(Halide::clamp(pos, 0.0f, 1.0f)), 65535.0f);
  Expr y = s.let(Halide::floor(s.div(idx, 256.0f)));
  Expr x = s.let(Halide::floor(s.sub(idx, s.mul(y, 256.0f))));
  return {s.div(s.add(x, 0.5f), 256.0f), s.div(s.add(y, 0.5f), 256.0f)};
}

// Channel bit: 1 for .g (LUT1), 3 for .a (LUT2)
inline Vec3 cpu_rgb_tone_lut(Stage &s, const Sampler &curve_img, const Vec3 &c, int ch) {
  unsigned mask = (ch == 1) ? 0x2u : 0x8u;
  Expr r = c[0], g = c[1], b = c[2];
  Expr c1 = (r >= g) && (g > b);
  Expr c2 = (r >= g) && !(g > b) && (b > r);
  Expr c3 = (r >= g) && !(g > b) && !(b > r) && (b > g);
  Expr c4 = (r >= g) && !(g > b) && !(b > r) && !(b > g);
  Expr c5 = !(r >= g) && (r >= b);
  Expr c6 = !(r >= g) && !(r >= b) && (b > g);
  // c7: otherwise (g >= b > r)

  // Case 4 (r == g == b): no division!
  Stage s_eq;
  Expr d4_r = sample(s_eq, curve_img, src_gamma_coor(s_eq, r), mask)[ch];
  Expr d4_g = sample(s_eq, curve_img, src_gamma_coor(s_eq, g), mask)[ch];
  Expr d4_b = d4_g;
  s.valid = s.valid && Halide::select(c4, s_eq.seal(s_eq.valid), Halide::cast<bool>(true));

  // Non-equal 6 cases: lg > sm strictly holds
  Stage s_neq;
  Expr lg = Halide::select(c1 || c3, r, Halide::select(c2 || c6, b, g));
  Expr md = Halide::select(c1 || c6, g, Halide::select(c2 || c5, r, b));
  Expr sm = Halide::select(c1 || c5, b, Halide::select(c2 || c3, g, r));
  Expr dst_lg = sample(s_neq, curve_img, src_gamma_coor(s_neq, lg), mask)[ch];
  Expr dst_sm = sample(s_neq, curve_img, src_gamma_coor(s_neq, sm), mask)[ch];
  Expr dst_md = s_neq.add(
      dst_sm, s_neq.div(s_neq.mul(s_neq.sub(dst_lg, dst_sm), s_neq.sub(md, sm)),
                        s_neq.sub(lg, sm)));
  Expr dn_r = Halide::select(c1 || c3, dst_lg, Halide::select(c2 || c5, dst_md, dst_sm));
  Expr dn_g = Halide::select(c5 || (!c1 && !c2 && !c3 && !c6), dst_lg,
                             Halide::select(c1 || c6, dst_md, dst_sm));
  Expr dn_b = Halide::select(c2 || c6, dst_lg, Halide::select(c1 || c5, dst_sm, dst_md));
  s.valid = s.valid && Halide::select(!c4, s_neq.seal(s_neq.valid), Halide::cast<bool>(true));

  return {s.let(Halide::select(c4, s_eq.seal(d4_r), s_neq.seal(dn_r))),
          s.let(Halide::select(c4, s_eq.seal(d4_g), s_neq.seal(dn_g))),
          s.let(Halide::select(c4, s_eq.seal(d4_b), s_neq.seal(dn_b)))};
}
} // namespace detail

inline Result lb_src_gamma(const Sampler &org_img,
                           const Sampler &curve_img,
                           const Sampler &hp_mask_depth_img,
                           UVExpr uv_out,
                           Mat4 m_gamma,
                           Mat4 m_gamma_inv,
                           Expr degree) {
  if (!org_img || !curve_img || !hp_mask_depth_img)
    throw std::invalid_argument("missing LB_SrcGamma sampler");
  uv_remap::detail::types(uv_out);
  detail::check_f32_16(m_gamma);
  detail::check_f32_16(m_gamma_inv);
  uv_remap::detail::f32_type(degree);

  detail::Stage s;
  uv_out = s.inputs(uv_out);
  m_gamma = s.inputs(m_gamma);
  m_gamma_inv = s.inputs(m_gamma_inv);
  degree = s.let(degree);

  Expr mask = detail::sample(s, hp_mask_depth_img, uv_out, 0x1u)[0];
  RGBA org_color = detail::sample(s, org_img, uv_out, 0x7u);

  // gamma(org_color)
  Vec4 gc{
      detail::sample(s, curve_img, detail::src_gamma_coor(s, org_color[0]), 0x1u)[0],
      detail::sample(s, curve_img, detail::src_gamma_coor(s, org_color[1]), 0x1u)[0],
      detail::sample(s, curve_img, detail::src_gamma_coor(s, org_color[2]), 0x1u)[0],
      Expr(1.0f)};
  Vec4 gc2 = detail::mat4_mul_vec4(s, m_gamma, gc);
  Vec3 lut1 = detail::cpu_rgb_tone_lut(s, curve_img, {gc2[0], gc2[1], gc2[2]}, 1);
  Vec3 gamma_rgb{s.let(Halide::clamp(lut1[0], 0.0f, 1.0f)),
                         s.let(Halide::clamp(lut1[1], 0.0f, 1.0f)),
                         s.let(Halide::clamp(lut1[2], 0.0f, 1.0f))};

  // boost(gamma_color, mask)
  Expr gray = s.add(s.add(s.mul(0.299f, gamma_rgb[0]), s.mul(0.587f, gamma_rgb[1])),
                    s.mul(0.114f, gamma_rgb[2]));
  Expr th = s.add(s.mul(s.sub(1.0f, degree), 0.45f), 0.4f);
  Expr cw0 = s.let(Halide::clamp(s.div(s.sub(gray, th), s.sub(1.0f, th)), 0.0f, 1.0f));
  Expr color_weight = s.mul(s.mul(s.sub(s.sub(3.0f, cw0), cw0), cw0), cw0);
  Expr mask_weight = s.sub(1.0f, mask);
  Expr weight =
      s.add(s.mul(s.mul(s.mul(s.mul(color_weight, 1.0f), mask_weight), degree), 5.0f), 1.0f);
  Vec3 boost_rgb{s.mul(gamma_rgb[0], weight),
                         s.mul(gamma_rgb[1], weight),
                         s.mul(gamma_rgb[2], weight)};

  // gamma_inv(boost_color)
  Vec3 clamped_boost{s.let(Halide::clamp(boost_rgb[0], 0.0f, 1.0f)),
                             s.let(Halide::clamp(boost_rgb[1], 0.0f, 1.0f)),
                             s.let(Halide::clamp(boost_rgb[2], 0.0f, 1.0f))};
  Vec3 dst2 = detail::cpu_rgb_tone_lut(s, curve_img, clamped_boost, 3);
  Vec4 inv2 = detail::mat4_mul_vec4(s, m_gamma_inv, {dst2[0], dst2[1], dst2[2], Expr(1.0f)});
  Vec3 out_rgb{
      s.let(Halide::clamp(
          detail::sample(s, curve_img, detail::src_gamma_coor(s, inv2[0]), 0x4u)[2], 0.0f, 1.0f)),
      s.let(Halide::clamp(
          detail::sample(s, curve_img, detail::src_gamma_coor(s, inv2[1]), 0x4u)[2], 0.0f, 1.0f)),
      s.let(Halide::clamp(
          detail::sample(s, curve_img, detail::src_gamma_coor(s, inv2[2]), 0x4u)[2], 0.0f, 1.0f))};

  return detail::finish(s, {out_rgb[0], out_rgb[1], out_rgb[2], Expr(1.0f)});
}
} // namespace pixelmaster::graph::lensblur_gamma_fuse_consumers
