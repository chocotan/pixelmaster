#pragma once
#include "uv_remap.h"
#include <array>
#include <stdexcept>

// Exact provided-input bodies of:
//   - glsl/LensBlur/LB_Portrait.frag (with compile-time max_radius in [1, 6])
//   - glsl/LensBlur/LB_ShowBokeh1.frag
//   - glsl/PaintFX/KuwaharaGeneralized.frag (with compile-time max_radius in [1, 6])
//   - glsl/PaintFX/KuwaharaAnisotropic.frag (with compile-time max_radius in [1, 6])
// All samplers, varyings and uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::lensblur_portrait_kuwahara_consumers {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;
using Vec3 = std::array<Expr, 3>;
using Vec4 = std::array<Expr, 4>;

struct Result {
  RGBA rgba;
  Expr valid;
};

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error(
        "lensblur_portrait_kuwahara_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

inline void check_f32_3(const Vec3 &v) { uv_remap::detail::types(v); }
inline void check_f32_4(const Vec4 &v) { uv_remap::detail::types(v); }

inline void validate_max_radius(int max_radius) {
  if (max_radius < 1 || max_radius > 6)
    throw std::invalid_argument(
        "lensblur_portrait_kuwahara_consumers max_radius must be in [1, 6]");
}

// Pass Stage-bound Variables directly (never s.seal(uv[k])) to keep Let DAGs linear.
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback)
    throw std::invalid_argument("missing lensblur_portrait_kuwahara sampler");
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

inline Expr pow_pos(Stage &s, Expr base, Expr exp) {
  Expr b = s.let(base);
  Expr e = s.let(exp);
  s.valid = s.valid && (b >= 0.0f) && ((b > 0.0f) || (e > 0.0f));
  Expr safe_b = Halide::select(b > 0.0f, b, 1.0f);
  Expr p = Halide::select(b > 0.0f, Halide::pow(safe_b, e),
                          Halide::select(e > 0.0f, 0.0f, 1.0f));
  return s.let(p);
}

inline Expr smoothstep_f(Stage &s, Expr edge0, Expr edge1, Expr x) {
  Expr t = s.let(Halide::clamp(s.div(s.sub(x, edge0), s.sub(edge1, edge0)), 0.0f, 1.0f));
  return s.mul(s.mul(t, t), s.sub(3.0f, s.mul(2.0f, t)));
}

inline Vec3 normalize3(Stage &s, Vec3 v) {
  Expr n2 = s.add(s.add(s.mul(v[0], v[0]), s.mul(v[1], v[1])), s.mul(v[2], v[2]));
  Expr len = s.let(Halide::sqrt(n2));
  return {s.div(v[0], len), s.div(v[1], len), s.div(v[2], len)};
}

inline Expr fold_and(std::vector<Expr> checks) {
  if (checks.empty()) return Halide::cast<bool>(true);
  while (checks.size() > 1) {
    std::vector<Expr> next;
    next.reserve((checks.size() + 1) / 2);
    for (size_t i = 0; i + 1 < checks.size(); i += 2)
      next.push_back(checks[i] && checks[i + 1]);
    if (checks.size() % 2 == 1)
      next.push_back(checks.back());
    checks = std::move(next);
  }
  return checks[0];
}

struct BalAcc {
  Expr val = Expr(0.0f);
  std::vector<std::pair<std::string, Expr>> lets;
  std::vector<Expr> checks;
  void add_if(Expr cond, Expr term) {
    Expr t = Halide::select(cond, term, 0.0f);
    std::string nd = Halide::Internal::unique_name("kd");
    lets.emplace_back(nd, uv_rounding::wide(val) + uv_rounding::wide(t));
    Expr dv = Halide::Internal::Variable::make(Halide::Float(64), nd);
    std::string n = Halide::Internal::unique_name("kuw");
    lets.emplace_back(n, uv_rounding::f32(dv));
    val = Halide::Internal::Variable::make(Halide::Float(32), n);
    checks.push_back(!Halide::is_nan(val) && !Halide::is_inf(val));
  }
  Expr finish_val(Stage &s) const {
    Expr v = val;
    for (auto it = lets.rbegin(); it != lets.rend(); ++it)
      v = Halide::Internal::Let::make(it->first, it->second, v);
    if (!checks.empty()) {
      Expr chk = fold_and(checks);
      for (auto it = lets.rbegin(); it != lets.rend(); ++it)
        chk = Halide::Internal::Let::make(it->first, it->second, chk);
      s.valid = s.valid && chk;
    }
    return s.let(v);
  }
};
} // namespace detail

// -----------------------------------------------------------------------------
// glsl/LensBlur/LB_Portrait.frag
// -----------------------------------------------------------------------------
inline Result lb_portrait(const Sampler &s_texture,
                          const Sampler &s_radius_image_tex,
                          const Sampler &s_kernel_tex,
                          const Sampler &s_hp_mask_tex,
                          UVExpr uv_out,
                          UVExpr uv_src,
                          Expr fMaxRadius,
                          Vec4 img_size,
                          Expr degree,
                          Expr is_portrait,
                          Expr hight_light_degree,
                          Expr kernel_level_num,
                          Expr image_scale_ratio,
                          Vec3 gamma_degree,
                          Vec4 debug_para,
                          int max_radius = 4) {
  if (!s_texture || !s_radius_image_tex || !s_kernel_tex || !s_hp_mask_tex)
    throw std::invalid_argument("missing LB_Portrait sampler");
  detail::validate_max_radius(max_radius);
  uv_remap::detail::types(uv_out);
  uv_remap::detail::types(uv_src);
  uv_remap::detail::f32_type(fMaxRadius);
  detail::check_f32_4(img_size);
  uv_remap::detail::f32_type(degree);
  uv_remap::detail::f32_type(is_portrait);
  uv_remap::detail::f32_type(hight_light_degree);
  uv_remap::detail::f32_type(kernel_level_num);
  uv_remap::detail::f32_type(image_scale_ratio);
  detail::check_f32_3(gamma_degree);
  detail::check_f32_4(debug_para);

  detail::Stage s;
  uv_out = s.inputs(uv_out);
  uv_src = s.inputs(uv_src);
  fMaxRadius = s.let(fMaxRadius);
  img_size = s.inputs(img_size);
  degree = s.let(degree);
  is_portrait = s.let(is_portrait);
  hight_light_degree = s.let(hight_light_degree);
  gamma_degree = s.inputs(gamma_degree);
  // kernel_level_num (level-0 mip), image_scale_ratio (dead helper), debug_para (overwritten by dst.a = 0.0)
  (void)kernel_level_num;
  (void)image_scale_ratio;
  (void)debug_para;

  RGBA src = detail::sample(s, s_texture, uv_src, 0x7u);
  RGBA rad_p_s = detail::sample(s, s_radius_image_tex, uv_out, 0x4u);
  Expr radius_p = rad_p_s[2];

  Expr search_radius = s.let(Halide::select(is_portrait < 0.5f, radius_p, fMaxRadius));
  s.valid = s.valid && (search_radius <= float(max_radius));

  Expr dst_a = Expr(0.0f);
  Vec3 sum_rgb{Expr(0.0f), Expr(0.0f), Expr(0.0f)};
  Vec3 sum_weight{Expr(0.0f), Expr(0.0f), Expr(0.0f)};

  s.valid = s.valid && (img_size[0] != 0.0f) && (img_size[1] != 0.0f);
  Expr safe_w = Halide::select(img_size[0] != 0.0f, img_size[0], 1.0f);
  Expr safe_h = Halide::select(img_size[1] != 0.0f, img_size[1], 1.0f);

  std::vector<Expr> tap_checks;
  tap_checks.reserve(81 * 2);
  auto finite_check = [](Expr e) { return !Halide::is_nan(e) && !Halide::is_inf(e); };

  Expr use_hp = (is_portrait > 0.5f);
  Expr local_y = s.sub(0.0f, search_radius);
  for (int ky = 0; ky <= 2 * max_radius; ++ky) {
    Expr cond_y = (local_y <= search_radius);
    Expr local_x = Halide::strict_float(0.0f - search_radius);
    for (int kx = 0; kx <= 2 * max_radius; ++kx) {
      Expr cond_xy = cond_y && (local_x <= search_radius);
      Expr lcoord_x = Halide::strict_float(uv_src[0] + Halide::strict_float(local_x / safe_w));
      Expr lcoord_y = Halide::strict_float(uv_src[1] + Halide::strict_float(local_y / safe_h));
      Expr hp_u = Halide::select(cond_xy, lcoord_x, uv_src[0]);
      Expr hp_v = Halide::select(cond_xy, lcoord_y, uv_src[1]);
      RGBA hp_s = s_hp_mask_tex(hp_u, hp_v);
      uv_remap::detail::types(hp_s);
      Expr hp_mask = s.let(Halide::select(use_hp, hp_s[0], 1.0f));
      Expr pass_hp = cond_xy && (hp_mask > 0.0f);
      tap_checks.push_back(!cond_xy || !use_hp || finite_check(hp_s[0]));

      Expr au = s.let(Halide::select(pass_hp, lcoord_x, uv_src[0]));
      Expr av = s.let(Halide::select(pass_hp, lcoord_y, uv_src[1]));
      Expr lx_eff = Halide::select(pass_hp, local_x, 0.0f);
      Expr ly_eff = Halide::select(pass_hp, local_y, 0.0f);

      RGBA rad_q_s = s_radius_image_tex(au, av);
      uv_remap::detail::types(rad_q_s);
      Expr radius_q = s.let(Halide::abs(rad_q_s[2]));
      Expr dis = Halide::sqrt(Halide::strict_float(
          Halide::strict_float(lx_eff * lx_eff) + Halide::strict_float(ly_eff * ly_eff)));
      Expr width = Halide::strict_float(Halide::strict_float(radius_q * 2.0f) + 1.0f);
      Expr ss_exp = Halide::exp(Halide::strict_float(
          Halide::strict_float(Halide::strict_float(radius_q - dis) - 1.0f) * -3.0f));
      Expr soft_step = Halide::strict_float(0.1f / Halide::strict_float(0.1f + ss_exp));
      Expr dis_w = s.let(Halide::strict_float(soft_step / Halide::strict_float(width * width)));
      Expr pass_dis = pass_hp && (dis_w > 0.0f);

      Expr ku = Halide::strict_float(Halide::strict_float(radius_q - lx_eff) / width);
      Expr kv = Halide::strict_float(Halide::strict_float(radius_q - ly_eff) / width);
      RGBA kernel_val = s_kernel_tex(ku, kv);
      uv_remap::detail::types(kernel_val);
      Expr weight = s.let(Halide::strict_float(
          Halide::strict_float(Halide::strict_float(degree * hp_mask) * dis_w) * 1.0f));
      RGBA tap_rgb = s_texture(au, av);
      uv_remap::detail::types(tap_rgb);

      tap_checks.push_back(!pass_hp || (finite_check(lcoord_x) && finite_check(lcoord_y) &&
                                        finite_check(rad_q_s[2]) && finite_check(dis) &&
                                        finite_check(ku) && finite_check(kv) &&
                                        finite_check(kernel_val[0]) && finite_check(kernel_val[1]) &&
                                        finite_check(kernel_val[2]) && finite_check(tap_rgb[0]) &&
                                        finite_check(tap_rgb[1]) && finite_check(tap_rgb[2])));

      dst_a = Halide::strict_float(dst_a + Halide::select(pass_hp, 1.0f, 0.0f));
      for (int c = 0; c < 3; ++c) {
        Expr w_c = Halide::strict_float(weight * kernel_val[c]);
        sum_rgb[c] = Halide::strict_float(
            sum_rgb[c] + Halide::select(pass_dis, Halide::strict_float(tap_rgb[c] * w_c), 0.0f));
        sum_weight[c] = Halide::strict_float(
            sum_weight[c] + Halide::select(pass_dis, w_c, 0.0f));
      }
      local_x = Halide::strict_float(local_x + 1.0f);
    }
    local_y = Halide::strict_float(local_y + 1.0f);
  }
  s.valid = s.valid && detail::fold_and(std::move(tap_checks));
  dst_a = s.let(dst_a);
  for (int c = 0; c < 3; ++c) {
    sum_rgb[c] = s.let(sum_rgb[c]);
    sum_weight[c] = s.let(sum_weight[c]);
  }

  Vec3 dst{src[0], src[1], src[2]};
  for (int c = 0; c < 3; ++c) {
    Expr has_w = (sum_weight[c] > 0.0f);
    detail::Stage sd;
    Expr q = sd.div(sum_rgb[c], sum_weight[c]);
    s.valid = s.valid && Halide::select(has_w, sd.seal(sd.valid), Halide::cast<bool>(true));
    dst[c] = s.let(Halide::select(has_w, sd.seal(q), dst[c]));
  }

  Expr en_gd = (gamma_degree[2] > 0.5f);
  detail::Stage sgd;
  Vec3 gd_out;
  Expr g_num_scale = sgd.add(gamma_degree[0], gamma_degree[2]);
  for (int c = 0; c < 3; ++c) {
    Expr num = sgd.mul(g_num_scale, dst[c]);
    Expr den = sgd.add(1.0f, sgd.mul(gamma_degree[0], dst[c]));
    gd_out[c] = sgd.div(num, den);
  }
  s.valid = s.valid && Halide::select(en_gd, sgd.seal(sgd.valid), Halide::cast<bool>(true));
  for (int c = 0; c < 3; ++c)
    dst[c] = s.let(Halide::select(en_gd, sgd.seal(gd_out[c]), dst[c]));

  Expr en_hl = (Halide::abs(s.sub(hight_light_degree, 1.0f)) > 0.0001f);
  detail::Stage shl;
  Vec3 hl_out;
  for (int c = 0; c < 3; ++c)
    hl_out[c] = detail::pow_pos(shl, dst[c], hight_light_degree);
  s.valid = s.valid && Halide::select(en_hl, shl.seal(shl.valid), Halide::cast<bool>(true));
  for (int c = 0; c < 3; ++c)
    dst[c] = s.let(Halide::select(en_hl, shl.seal(hl_out[c]), dst[c]));

  Expr out_a = s.mul(Halide::select(dst_a >= 0.5f, 1.0f, 0.0f),
                     detail::smoothstep_f(s, Expr(0.0f), Expr(1.0f), radius_p));

  return detail::finish(s, {dst[0], dst[1], dst[2], out_a});
}

// -----------------------------------------------------------------------------
// glsl/LensBlur/LB_ShowBokeh1.frag
// -----------------------------------------------------------------------------
inline Result lb_show_bokeh1(const Sampler &s_texture,
                             UVExpr uv_out,
                             Vec4 viewSize,
                             Vec4 processSize,
                             Expr fBlurAmount,
                             Expr field,
                             UVExpr astigmatism,
                             Vec4 CA_Longitudinal,
                             UVExpr CA_Longitudinal_Front,
                             Expr vignetting,
                             Expr focus_points,
                             Vec4 fTiltShift) {
  if (!s_texture)
    throw std::invalid_argument("missing LB_ShowBokeh1 sampler");
  uv_remap::detail::types(uv_out);
  detail::check_f32_4(viewSize);
  detail::check_f32_4(processSize);
  uv_remap::detail::f32_type(fBlurAmount);
  uv_remap::detail::f32_type(field);
  uv_remap::detail::types(astigmatism);
  detail::check_f32_4(CA_Longitudinal);
  uv_remap::detail::types(CA_Longitudinal_Front);
  uv_remap::detail::f32_type(vignetting);
  uv_remap::detail::f32_type(focus_points);
  detail::check_f32_4(fTiltShift);

  detail::Stage s;
  uv_out = s.inputs(uv_out);
  viewSize = s.inputs(viewSize);
  processSize = s.inputs(processSize);
  fBlurAmount = s.let(fBlurAmount);
  field = s.let(field);
  astigmatism = s.inputs(astigmatism);
  CA_Longitudinal = s.inputs(CA_Longitudinal);
  CA_Longitudinal_Front = s.inputs(CA_Longitudinal_Front);
  vignetting = s.let(vignetting);
  focus_points = s.let(focus_points);
  fTiltShift = s.inputs(fTiltShift);

  Expr gx0 = Halide::cast<int>(s.mul(uv_out[0], viewSize[0]));
  Expr gy0 = Halide::cast<int>(s.mul(uv_out[1], viewSize[1]));
  Expr in_bounds =
      (gx0 > Halide::cast<int>(viewSize[2])) &&
      (gx0 < Halide::cast<int>(s.sub(viewSize[0], viewSize[2]))) &&
      (gy0 > Halide::cast<int>(viewSize[3])) &&
      (gy0 < Halide::cast<int>(s.sub(viewSize[1], viewSize[3])));

  detail::Stage sb;
  Expr gx = Halide::cast<int>(sb.mul(sb.div(sb.sub(Halide::cast<float>(gx0), viewSize[2]), viewSize[0]), processSize[0]));
  Expr gy = Halide::cast<int>(sb.mul(sb.div(sb.sub(Halide::cast<float>(gy0), viewSize[3]), viewSize[1]), processSize[1]));
  Expr tw = Halide::cast<int>(processSize[2]);
  sb.valid = sb.valid && (tw != 0);
  Expr stw = Halide::select(tw != 0, tw, 1);

  Expr lcx = (gx / stw) * tw + (tw / 2);
  Expr lcy = (gy / stw) * tw + (tw / 2);
  Expr gcx = sb.sub(sb.mul(sb.div(Halide::cast<float>(lcx), processSize[0]), 2.0f), 1.0f);
  Expr gcy = sb.sub(sb.mul(sb.div(Halide::cast<float>(lcy), processSize[1]), 2.0f), 1.0f);
  Expr dis_center = sb.let(Halide::sqrt(sb.add(sb.mul(gcx, gcx), sb.mul(gcy, gcy))));
  Expr lqx = sb.sub(sb.mul(uv_out[0], 2.0f), 1.0f);
  Expr lqy = sb.sub(sb.mul(uv_out[1], 2.0f), 1.0f);

  Expr lx = gx - stw * (gx / stw);
  Expr ly = gy - stw * (gy / stw);
  UVExpr lxy_f{sb.div(Halide::cast<float>(lx), Halide::cast<float>(stw)),
               sb.div(Halide::cast<float>(ly), Halide::cast<float>(stw))};

  Expr focus = focus_points;
  Expr has_field = (field > 0.0f);
  Expr dis_f = sb.let(Halide::clamp(sb.sub(0.7071f, sb.mul(dis_center, 0.5f)), 0.0f, 1.0f));
  Expr focus_f = sb.mul(focus, sb.sub(1.0f, sb.mul(sb.mul(field, dis_f), dis_f)));
  focus = sb.let(Halide::select(has_field, focus_f, focus));

  lxy_f = {sb.sub(sb.mul(lxy_f[0], 2.0f), 1.0f), sb.sub(sb.mul(lxy_f[1], 2.0f), 1.0f)};
  UVExpr lxy_f_01 = lxy_f;

  // AstigmatismProcess(lxy_f, vec2(global_xy), processSize.rg)
  Expr has_ast = (astigmatism[0] > 0.0f) || (astigmatism[1] > 0.0f);
  detail::Stage sa;
  Expr ax = sa.sub(Halide::cast<float>(gx), sa.div(processSize[0], 2.0f));
  Expr ay = sa.sub(Halide::cast<float>(gy), sa.div(processSize[1], 2.0f));
  Expr y_sign = sa.div(ay, sa.let(Halide::abs(ay)));
  Vec3 rotateAxis = detail::normalize3(
      sa, {sa.mul(-1.0f, y_sign), sa.mul(sa.div(ax, ay), y_sign), Expr(0.0f)});
  Vec3 radiateAxis = detail::normalize3(sa, {ax, ay, Expr(0.0f)});
  Expr maxRadian = Expr(3.1415926f);
  Expr nx_sz = sa.div(ax, processSize[0]);
  Expr ny_sz = sa.div(ay, processSize[1]);
  Expr dist_ast = sa.let(Halide::sqrt(sa.add(sa.mul(nx_sz, nx_sz), sa.mul(ny_sz, ny_sz))));
  Expr rotateT = sa.mul(maxRadian, astigmatism[0]);
  Expr radiateT = sa.mul(maxRadian, astigmatism[1]);
  Vec3 rot_mix{
      sa.add(sa.mul(rotateAxis[0], rotateT), sa.mul(radiateAxis[0], radiateT)),
      sa.add(sa.mul(rotateAxis[1], rotateT), sa.mul(radiateAxis[1], radiateT)),
      sa.add(sa.mul(rotateAxis[2], rotateT), sa.mul(radiateAxis[2], radiateT))};
  Vec3 rotate_axis = detail::normalize3(sa, rot_mix);
  Expr angle = sa.mul(sa.let(Halide::min(sa.add(rotateT, radiateT), maxRadian)), dist_ast);
  // mir_rotate(rotate_axis, angle): normalize again to match GLSL
  Vec3 unitAxis = detail::normalize3(sa, rotate_axis);
  Expr ct = sa.let(Halide::cos(angle));
  Expr st = sa.let(Halide::sin(angle));
  Expr ci = sa.sub(1.0f, ct);
  Expr ux = unitAxis[0], uy = unitAxis[1], uz = unitAxis[2];
  // Column 0 & column 1 rows 0,1 of mat4 r * vec4(lxy_f.x, lxy_f.y, 0.0, 1.0)
  Expr r00 = sa.add(ct, sa.mul(sa.mul(ux, ux), ci));
  Expr r10 = sa.add(sa.mul(sa.mul(uy, ux), ci), sa.mul(uz, st));
  Expr r01 = sa.sub(sa.mul(sa.mul(ux, uy), ci), sa.mul(uz, st));
  Expr r11 = sa.add(ct, sa.mul(sa.mul(uy, uy), ci));
  Expr rx_out = sa.add(sa.mul(r00, lxy_f[0]), sa.mul(r01, lxy_f[1]));
  Expr ry_out = sa.add(sa.mul(r10, lxy_f[0]), sa.mul(r11, lxy_f[1]));
  UVExpr ast_out{sa.sub(sa.mul(2.0f, lxy_f[0]), rx_out),
                 sa.sub(sa.mul(2.0f, lxy_f[1]), ry_out)};
  sb.valid = sb.valid && Halide::select(has_ast, sa.seal(sa.valid), Halide::cast<bool>(true));
  lxy_f = {sb.let(Halide::select(has_ast, sa.seal(ast_out[0]), lxy_f[0])),
           sb.let(Halide::select(has_ast, sa.seal(ast_out[1]), lxy_f[1]))};

  lxy_f = {sb.div(lxy_f[0], fBlurAmount), sb.div(lxy_f[1], fBlurAmount)};

  Expr tsx = (fTiltShift[0] != 0.0f);
  Expr tsy = (fTiltShift[2] != 0.0f);
  lxy_f[0] = sb.let(Halide::select(
      tsx, sb.mul(lxy_f[0], sb.add(sb.mul(sb.let(Halide::abs(lqx)), fTiltShift[0]), fTiltShift[1])),
      lxy_f[0]));
  lxy_f[1] = sb.let(Halide::select(
      tsy, sb.mul(lxy_f[1], sb.add(sb.mul(sb.let(Halide::abs(lqy)), fTiltShift[2]), fTiltShift[3])),
      lxy_f[1]));

  Expr use_ca = (CA_Longitudinal[0] != 0.0f);

  detail::Stage sca;
  Expr is_back = Halide::select(focus >= 0.0f, 1.0f, 0.0f);
  Expr fr0 = sca.add(focus, sca.mul(CA_Longitudinal[0],
                                    sca.add(1.0f, sca.mul(CA_Longitudinal_Front[0], sca.sub(1.0f, is_back)))));
  Expr fr1 = sca.let(Halide::abs(
      sca.mul(fr0, sca.add(1.0f, sca.mul(sca.mul(sca.let(Halide::abs(fr0)), CA_Longitudinal[1]), is_back)))));
  Expr fg1 = sca.let(Halide::abs(focus));
  Expr fb0 = sca.add(focus, CA_Longitudinal[2]);
  Expr fb1 = sca.let(Halide::abs(
      sca.mul(fb0, sca.add(1.0f, sca.mul(sca.mul(sca.let(Halide::abs(fb0)), CA_Longitudinal[3]), is_back)))));
  Expr fmax = sca.let(Halide::max(fr1, Halide::max(fg1, fb1)));
  Expr over1 = (fmax > 1.0f);
  Expr sfmax = Halide::select(over1, fmax, 1.0f);
  Expr fr2 = sca.let(Halide::select(over1, sca.div(fr1, sfmax), fr1));
  Expr fg2 = sca.let(Halide::select(over1, sca.div(fg1, sfmax), fg1));
  Expr fb2 = sca.let(Halide::select(over1, sca.div(fb1, sfmax), fb1));
  Expr swap_rb = (focus < 0.0f) && (CA_Longitudinal_Front[1] < 0.5f);
  Expr focus_r = sca.let(Halide::select(swap_rb, fb2, fr2));
  Expr focus_g = fg2;
  Expr focus_b = sca.let(Halide::select(swap_rb, fr2, fb2));
  UVExpr coord_r{sca.mul(sca.add(sca.div(lxy_f[0], focus_r), 1.0f), 0.5f),
                 sca.mul(sca.add(sca.div(lxy_f[1], focus_r), 1.0f), 0.5f)};
  UVExpr coord_g{sca.mul(sca.add(sca.div(lxy_f[0], focus_g), 1.0f), 0.5f),
                 sca.mul(sca.add(sca.div(lxy_f[1], focus_g), 1.0f), 0.5f)};
  UVExpr coord_b{sca.mul(sca.add(sca.div(lxy_f[0], focus_b), 1.0f), 0.5f),
                 sca.mul(sca.add(sca.div(lxy_f[1], focus_b), 1.0f), 0.5f)};
  Vec3 ca_rgb{detail::sample(sca, s_texture, coord_r, 0x1u)[0],
                      detail::sample(sca, s_texture, coord_g, 0x2u)[1],
                      detail::sample(sca, s_texture, coord_b, 0x4u)[2]};

  detail::Stage snc;
  Expr abs_focus = snc.let(Halide::abs(focus));
  UVExpr nocoord{snc.mul(snc.add(snc.div(lxy_f[0], abs_focus), 1.0f), 0.5f),
                 snc.mul(snc.add(snc.div(lxy_f[1], abs_focus), 1.0f), 0.5f)};
  RGBA nc_tap = detail::sample(snc, s_texture, nocoord, 0x7u);

  sb.valid = sb.valid && Halide::select(use_ca, sca.seal(sca.valid), snc.seal(snc.valid));
  Vec3 color_b{sb.let(Halide::select(use_ca, sca.seal(ca_rgb[0]), snc.seal(nc_tap[0]))),
                       sb.let(Halide::select(use_ca, sca.seal(ca_rgb[1]), snc.seal(nc_tap[1]))),
                       sb.let(Halide::select(use_ca, sca.seal(ca_rgb[2]), snc.seal(nc_tap[2])))};

  Expr has_vig = (vignetting > 0.0f);
  Expr vq_x = sb.mul(sb.mul(lqx, vignetting), 1.414f);
  Expr vq_y = sb.mul(sb.mul(lqy, vignetting), 1.414f);
  Expr dvx = sb.sub(vq_x, lxy_f_01[0]);
  Expr dvy = sb.sub(vq_y, lxy_f_01[1]);
  Expr vdis = sb.let(Halide::clamp(sb.let(Halide::sqrt(sb.add(sb.mul(dvx, dvx), sb.mul(dvy, dvy)))),
                                   0.0f, 1.0f));
  Expr w_vig = sb.sub(1.0f, detail::smoothstep_f(sb, Expr(1.414f - 0.4f), Expr(1.414f), vdis));
  Expr weight = sb.let(Halide::select(has_vig, w_vig, 1.0f));
  Vec3 out_b{sb.mul(color_b[0], weight),
                     sb.mul(color_b[1], weight),
                     sb.mul(color_b[2], weight)};

  s.valid = s.valid && Halide::select(in_bounds, sb.seal(sb.valid), Halide::cast<bool>(true));
  Vec3 color_out{
      s.let(Halide::select(in_bounds, sb.seal(out_b[0]), 0.0f)),
      s.let(Halide::select(in_bounds, sb.seal(out_b[1]), 0.0f)),
      s.let(Halide::select(in_bounds, sb.seal(out_b[2]), 0.0f))};

  return detail::finish(s, {color_out[0], color_out[1], color_out[2], Expr(1.0f)});
}

// -----------------------------------------------------------------------------
// glsl/PaintFX/KuwaharaGeneralized.frag
// -----------------------------------------------------------------------------
inline Result kuwahara_generalized(const Sampler &s_texture,
                                   UVExpr uv_out,
                                   UVExpr u_texelSize,
                                   Expr u_radius,
                                   Expr u_sharpness,
                                   int max_radius = 4) {
  if (!s_texture)
    throw std::invalid_argument("missing KuwaharaGeneralized sampler");
  detail::validate_max_radius(max_radius);
  uv_remap::detail::types(uv_out);
  uv_remap::detail::types(u_texelSize);
  uv_remap::detail::f32_type(u_radius);
  uv_remap::detail::f32_type(u_sharpness);

  detail::Stage s;
  uv_out = s.inputs(uv_out);
  u_texelSize = s.inputs(u_texelSize);
  u_radius = s.let(u_radius);
  u_sharpness = s.let(u_sharpness);

  const float TWO_PI = 6.2831853f;
  const float SECTOR_ANGLE = 0.7853982f;
  Expr radius = Halide::clamp(Halide::cast<int>(s.add(u_radius, 0.5f)), 1, 12);
  s.valid = s.valid && (radius <= max_radius);
  Expr fr = s.let(Halide::cast<float>(radius));
  Expr sigma2 = s.mul(s.mul(fr, fr), 0.25f);
  Expr denom2 = s.mul(2.0f, sigma2);

  Expr fr2 = Halide::strict_float(fr * fr);
  std::array<Vec3, 8> m, sq;
  std::array<Expr, 8> wsum;
  for (int k = 0; k < 8; ++k) {
    m[k] = {Expr(0.0f), Expr(0.0f), Expr(0.0f)};
    sq[k] = {Expr(0.0f), Expr(0.0f), Expr(0.0f)};
    wsum[k] = Expr(0.0f);
  }
  std::vector<Expr> tap_checks;
  tap_checks.reserve(81 + 56);
  auto finite_check = [](Expr e) { return !Halide::is_nan(e) && !Halide::is_inf(e); };

  for (int j = -max_radius; j <= max_radius; ++j) {
    Expr active_j = (j >= -radius) && (j <= radius);
    Expr dj = Expr(float(j));
    for (int i = -max_radius; i <= max_radius; ++i) {
      Expr di = Expr(float(i));
      Expr r2 = Expr(float(i * i + j * j));
      Expr active = active_j && (i >= -radius) && (i <= radius) && (r2 <= fr2);

      Expr tu = Halide::strict_float(uv_out[0] + Halide::strict_float(di * u_texelSize[0]));
      Expr tv = Halide::strict_float(uv_out[1] + Halide::strict_float(dj * u_texelSize[1]));
      RGBA c = s_texture(tu, tv);
      uv_remap::detail::types(c);
      Expr w = Halide::exp(Halide::strict_float(Halide::strict_float(0.0f - r2) / denom2));

      Expr ang0 = Halide::atan2(dj, di);
      Expr ang = Halide::select(ang0 < 0.0f, Halide::strict_float(ang0 + TWO_PI), ang0);
      Expr sec0 = Halide::cast<int>(Halide::floor(Halide::strict_float(ang / Expr(SECTOR_ANGLE))));
      Expr sec = Halide::select(sec0 >= 8, 7, sec0);

      Vec3 cw, ccw;
      for (int ch = 0; ch < 3; ++ch) {
        cw[ch] = Halide::strict_float(c[ch] * w);
        ccw[ch] = Halide::strict_float(Halide::strict_float(c[ch] * c[ch]) * w);
      }
      tap_checks.push_back(finite_check(tu) && finite_check(tv) &&
                           finite_check(c[0]) && finite_check(c[1]) && finite_check(c[2]) &&
                           finite_check(w) && finite_check(cw[0]) && finite_check(cw[1]) &&
                           finite_check(cw[2]) && finite_check(ccw[0]) && finite_check(ccw[1]) &&
                           finite_check(ccw[2]));

      for (int k = 0; k < 8; ++k) {
        Expr hit = active && (sec == k);
        for (int ch = 0; ch < 3; ++ch) {
          m[k][ch] = Halide::strict_float(m[k][ch] + Halide::select(hit, cw[ch], 0.0f));
          sq[k][ch] = Halide::strict_float(sq[k][ch] + Halide::select(hit, ccw[ch], 0.0f));
        }
        wsum[k] = Halide::strict_float(wsum[k] + Halide::select(hit, w, 0.0f));
      }
    }
  }
  for (int k = 0; k < 8; ++k) {
    for (int ch = 0; ch < 3; ++ch) {
      tap_checks.push_back(finite_check(m[k][ch]) && finite_check(sq[k][ch]));
      m[k][ch] = s.let(m[k][ch]);
      sq[k][ch] = s.let(sq[k][ch]);
    }
    tap_checks.push_back(finite_check(wsum[k]));
    wsum[k] = s.let(wsum[k]);
  }
  s.valid = s.valid && detail::fold_and(std::move(tap_checks));

  Vec3 result_color{Expr(0.0f), Expr(0.0f), Expr(0.0f)};
  Expr weight_acc = Expr(0.0f);
  for (int k = 0; k < 8; ++k) {
    Expr has_k = (wsum[k] > 0.0f);
    detail::Stage sk;
    Vec3 mean;
    Vec3 var;
    for (int ch = 0; ch < 3; ++ch) {
      mean[ch] = sk.div(m[k][ch], wsum[k]);
      var[ch] = sk.let(Halide::max(sk.sub(sk.div(sq[k][ch], wsum[k]), sk.mul(mean[ch], mean[ch])), 0.0f));
    }
    Expr std_v = sk.let(Halide::sqrt(sk.add(sk.add(var[0], var[1]), var[2])));
    Expr wk = sk.div(1.0f, sk.add(1.0f, detail::pow_pos(sk, std_v, u_sharpness)));

    s.valid = s.valid && Halide::select(has_k, sk.seal(sk.valid), Halide::cast<bool>(true));
    Expr wk_s = sk.seal(wk);
    for (int ch = 0; ch < 3; ++ch) {
      Expr mk_s = sk.seal(mean[ch]);
      result_color[ch] = s.let(Halide::select(has_k, s.add(result_color[ch], s.mul(mk_s, wk_s)), result_color[ch]));
    }
    weight_acc = s.let(Halide::select(has_k, s.add(weight_acc, wk_s), weight_acc));
  }

  RGBA center = detail::sample(s, s_texture, uv_out, 0xFu);
  Expr has_acc = (weight_acc > 0.0f);
  detail::Stage sfin;
  Vec3 norm_c{sfin.div(result_color[0], weight_acc),
                      sfin.div(result_color[1], weight_acc),
                      sfin.div(result_color[2], weight_acc)};
  s.valid = s.valid && Halide::select(has_acc, sfin.seal(sfin.valid), Halide::cast<bool>(true));
  for (int ch = 0; ch < 3; ++ch)
    result_color[ch] = s.let(Halide::select(has_acc, sfin.seal(norm_c[ch]), center[ch]));

  return detail::finish(s, {result_color[0], result_color[1], result_color[2], center[3]});
}

// -----------------------------------------------------------------------------
// glsl/PaintFX/KuwaharaAnisotropic.frag
// -----------------------------------------------------------------------------
inline Result kuwahara_anisotropic(const Sampler &s_texture,
                                   const Sampler &s_tensor,
                                   UVExpr uv_out,
                                   UVExpr u_texelSize,
                                   Expr u_radius,
                                   Expr u_sharpness,
                                   Expr u_alpha,
                                   int max_radius = 4) {
  if (!s_texture || !s_tensor)
    throw std::invalid_argument("missing KuwaharaAnisotropic sampler");
  detail::validate_max_radius(max_radius);
  uv_remap::detail::types(uv_out);
  uv_remap::detail::types(u_texelSize);
  uv_remap::detail::f32_type(u_radius);
  uv_remap::detail::f32_type(u_sharpness);
  uv_remap::detail::f32_type(u_alpha);

  detail::Stage s;
  uv_out = s.inputs(uv_out);
  u_texelSize = s.inputs(u_texelSize);
  u_radius = s.let(u_radius);
  u_sharpness = s.let(u_sharpness);
  u_alpha = s.let(u_alpha);

  const float TWO_PI = 6.2831853f;
  const float HALF_PI = 1.5707963f;
  const float SECTOR_ANGLE = 0.7853982f;

  RGBA tEnc = detail::sample(s, s_tensor, uv_out, 0x7u);
  Expr E = tEnc[0];
  Expr F = s.sub(s.mul(tEnc[1], 2.0f), 1.0f);
  Expr G = tEnc[2];

  Expr traceHalf = s.mul(s.add(E, G), 0.5f);
  Expr disc_arg = s.let(Halide::max(s.sub(s.mul(traceHalf, traceHalf), s.sub(s.mul(E, G), s.mul(F, F))), 0.0f));
  Expr disc = s.let(Halide::sqrt(disc_arg));
  Expr lambda1 = s.add(traceHalf, disc);
  Expr lambda2 = s.sub(traceHalf, disc);

  Expr gradAngle = s.mul(0.5f, s.let(Halide::atan2(s.mul(2.0f, F), s.sub(E, G))));
  Expr edgeAngle = s.add(gradAngle, HALF_PI);

  Expr sum_l = s.add(lambda1, lambda2);
  Expr has_l = (sum_l > 1e-6f);
  detail::Stage san;
  Expr a_val = san.div(san.sub(lambda1, lambda2), sum_l);
  s.valid = s.valid && Halide::select(has_l, san.seal(san.valid), Halide::cast<bool>(true));
  Expr A = s.let(Halide::select(has_l, san.seal(a_val), 0.0f));

  Expr alpha = s.let(Halide::max(u_alpha, 1e-3f));
  Expr aAxis = s.div(alpha, s.add(alpha, A));
  Expr bAxis = s.div(s.add(alpha, A), alpha);

  Expr ce = s.let(Halide::cos(edgeAngle));
  Expr se = s.let(Halide::sin(edgeAngle));
  UVExpr edgeDir{ce, se};
  UVExpr gradDir{s.sub(0.0f, se), ce};

  Expr radius = Halide::clamp(Halide::cast<int>(s.add(u_radius, 0.5f)), 1, 12);
  s.valid = s.valid && (radius <= max_radius);
  Expr fr = s.let(Halide::cast<float>(radius));
  Expr sigma2 = s.mul(s.mul(fr, fr), 0.25f);
  Expr denom2 = s.mul(2.0f, sigma2);
  Expr fr2 = Halide::strict_float(fr * fr);
  Expr bAxis_ed0 = s.mul(bAxis, edgeDir[0]);
  Expr aAxis_gd0 = s.mul(aAxis, gradDir[0]);
  Expr bAxis_ed1 = s.mul(bAxis, edgeDir[1]);
  Expr aAxis_gd1 = s.mul(aAxis, gradDir[1]);

  std::array<Vec3, 8> m, s2;
  std::array<Expr, 8> wsum;
  for (int k = 0; k < 8; ++k) {
    m[k] = {Expr(0.0f), Expr(0.0f), Expr(0.0f)};
    s2[k] = {Expr(0.0f), Expr(0.0f), Expr(0.0f)};
    wsum[k] = Expr(0.0f);
  }
  std::vector<Expr> tap_checks;
  tap_checks.reserve(81 + 56);
  auto finite_check = [](Expr e) { return !Halide::is_nan(e) && !Halide::is_inf(e); };

  for (int j = -max_radius; j <= max_radius; ++j) {
    Expr active_j = (j >= -radius) && (j <= radius);
    Expr lj = Expr(float(j));
    for (int i = -max_radius; i <= max_radius; ++i) {
      Expr li = Expr(float(i));
      Expr r2 = Expr(float(i * i + j * j));
      Expr active = active_j && (i >= -radius) && (i <= radius) && (r2 <= fr2);

      Expr ang0 = Halide::atan2(lj, li);
      Expr ang = Halide::select(ang0 < 0.0f, Halide::strict_float(ang0 + TWO_PI), ang0);
      Expr sec0 = Halide::cast<int>(Halide::floor(Halide::strict_float(ang / Expr(SECTOR_ANGLE))));
      Expr sec = Halide::select(sec0 >= 8, 7, sec0);

      Expr off_x = Halide::strict_float(Halide::strict_float(li * bAxis_ed0) +
                                        Halide::strict_float(lj * aAxis_gd0));
      Expr off_y = Halide::strict_float(Halide::strict_float(li * bAxis_ed1) +
                                        Halide::strict_float(lj * aAxis_gd1));
      Expr tu = Halide::strict_float(uv_out[0] + Halide::strict_float(off_x * u_texelSize[0]));
      Expr tv = Halide::strict_float(uv_out[1] + Halide::strict_float(off_y * u_texelSize[1]));
      RGBA c = s_texture(tu, tv);
      uv_remap::detail::types(c);
      Expr w = Halide::exp(Halide::strict_float(Halide::strict_float(0.0f - r2) / denom2));

      Vec3 cw, ccw;
      for (int ch = 0; ch < 3; ++ch) {
        cw[ch] = Halide::strict_float(c[ch] * w);
        ccw[ch] = Halide::strict_float(Halide::strict_float(c[ch] * c[ch]) * w);
      }
      tap_checks.push_back(finite_check(tu) && finite_check(tv) &&
                           finite_check(c[0]) && finite_check(c[1]) && finite_check(c[2]) &&
                           finite_check(w) && finite_check(cw[0]) && finite_check(cw[1]) &&
                           finite_check(cw[2]) && finite_check(ccw[0]) && finite_check(ccw[1]) &&
                           finite_check(ccw[2]));

      for (int k = 0; k < 8; ++k) {
        Expr hit = active && (sec == k);
        for (int ch = 0; ch < 3; ++ch) {
          m[k][ch] = Halide::strict_float(m[k][ch] + Halide::select(hit, cw[ch], 0.0f));
          s2[k][ch] = Halide::strict_float(s2[k][ch] + Halide::select(hit, ccw[ch], 0.0f));
        }
        wsum[k] = Halide::strict_float(wsum[k] + Halide::select(hit, w, 0.0f));
      }
    }
  }
  for (int k = 0; k < 8; ++k) {
    for (int ch = 0; ch < 3; ++ch) {
      tap_checks.push_back(finite_check(m[k][ch]) && finite_check(s2[k][ch]));
      m[k][ch] = s.let(m[k][ch]);
      s2[k][ch] = s.let(s2[k][ch]);
    }
    tap_checks.push_back(finite_check(wsum[k]));
    wsum[k] = s.let(wsum[k]);
  }
  s.valid = s.valid && detail::fold_and(std::move(tap_checks));

  Vec3 result_color{Expr(0.0f), Expr(0.0f), Expr(0.0f)};
  Expr weight_acc = Expr(0.0f);
  for (int k = 0; k < 8; ++k) {
    Expr has_k = (wsum[k] > 0.0f);
    detail::Stage sk;
    Vec3 mean;
    Vec3 var;
    for (int ch = 0; ch < 3; ++ch) {
      mean[ch] = sk.div(m[k][ch], wsum[k]);
      var[ch] = sk.let(Halide::max(sk.sub(sk.div(s2[k][ch], wsum[k]), sk.mul(mean[ch], mean[ch])), 0.0f));
    }
    Expr std_v = sk.let(Halide::sqrt(sk.add(sk.add(var[0], var[1]), var[2])));
    Expr wk = sk.div(1.0f, sk.add(1.0f, detail::pow_pos(sk, std_v, u_sharpness)));

    s.valid = s.valid && Halide::select(has_k, sk.seal(sk.valid), Halide::cast<bool>(true));
    Expr wk_s = sk.seal(wk);
    for (int ch = 0; ch < 3; ++ch) {
      Expr mk_s = sk.seal(mean[ch]);
      result_color[ch] = s.let(Halide::select(has_k, s.add(result_color[ch], s.mul(mk_s, wk_s)), result_color[ch]));
    }
    weight_acc = s.let(Halide::select(has_k, s.add(weight_acc, wk_s), weight_acc));
  }

  RGBA center = detail::sample(s, s_texture, uv_out, 0xFu);
  Expr has_acc = (weight_acc > 0.0f);
  detail::Stage sfin;
  Vec3 norm_c{sfin.div(result_color[0], weight_acc),
                      sfin.div(result_color[1], weight_acc),
                      sfin.div(result_color[2], weight_acc)};
  s.valid = s.valid && Halide::select(has_acc, sfin.seal(sfin.valid), Halide::cast<bool>(true));
  for (int ch = 0; ch < 3; ++ch)
    result_color[ch] = s.let(Halide::select(has_acc, sfin.seal(norm_c[ch]), center[ch]));

  return detail::finish(s, {result_color[0], result_color[1], result_color[2], center[3]});
}
} // namespace pixelmaster::graph::lensblur_portrait_kuwahara_consumers
