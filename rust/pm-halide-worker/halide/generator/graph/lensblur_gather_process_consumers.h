#pragma once
#include "uv_remap.h"
#include <array>
#include <stdexcept>
#include <vector>

// Exact provided-input bodies of glsl/LensBlur/LB_Gather.frag,
// glsl/LensBlur/LB_PyGather.frag, glsl/LensBlur/LB_Py_Process.frag and
// glsl/LensBlur/LB_Visualise.frag.
// All samplers, varyings and scalar/vec uniforms are caller-supplied.
// Variable gather loops execute serially via 2D RDom bounded by caller
// max_radius in [0, 8].
// Note on LB_Visualise.frag: when show_in_focus > 0.5, the raw shader calls
// smoothstep(focal_min - focal_offset, focal_min, depth) *
// smoothstep(focal_max + focal_offset, focal_max, depth); per GLSL spec 8.3
// edge0 >= edge1 is undefined behavior (enforced by smoothstep_guarded -> valid=false
// whenever show_in_focus > 0.5 and either term has edge0 >= edge1).
namespace pixelmaster::graph::lensblur_gather_process_consumers {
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
    throw std::domain_error("lensblur_gather_process_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

inline void validate_indices(const std::vector<Halide::Var> &indices) {
  if (indices.empty() || indices.size() > 2)
    throw std::invalid_argument("lensblur_gather_process_consumers requires 1 or 2 pixel Vars");
}

// All four callback components must be scalar F32. Only components read by the
// shader are let, so unused channels cannot poison validity.
// Coordinates passed to callback are Stage-bound Variables (never sealed).
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing lensblur gather/process sampler");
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

inline Expr smoothstep_guarded(Stage &s, Expr edge0, Expr edge1, Expr x) {
  s.valid = s.valid && (edge0 < edge1);
  Expr span = s.sub(edge1, edge0);
  Expr t = s.let(Halide::clamp(s.div(s.sub(x, edge0), span), 0.0f, 1.0f));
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

inline RGB apply_gamma_and_highlight(Stage &s,
                                     RGB dst,
                                     const RGB &gamma_degree,
                                     Expr hight_light_degree) {
  Expr gb_gt = (gamma_degree[2] > 0.5f);
  Stage s_gam;
  Expr num_scale = s_gam.add(gamma_degree[0], gamma_degree[2]);
  RGB gam_rgb;
  for (int c = 0; c < 3; ++c) {
    Expr num = s_gam.mul(num_scale, dst[c]);
    Expr den = s_gam.add(1.0f, s_gam.mul(gamma_degree[0], dst[c]));
    gam_rgb[c] = s_gam.div(num, den);
  }
  s.valid = s.valid && Halide::select(gb_gt, s_gam.seal(s_gam.valid), Halide::cast<bool>(true));
  for (int c = 0; c < 3; ++c)
    dst[c] = s.let(Halide::select(gb_gt, s_gam.seal(gam_rgb[c]), dst[c]));

  Expr hl_on = (s.let(Halide::abs(s.sub(hight_light_degree, 1.0f))) > 0.0001f);
  Stage s_hl;
  RGB hl_rgb;
  for (int c = 0; c < 3; ++c)
    hl_rgb[c] = pow_pos(s_hl, dst[c], hight_light_degree);
  s.valid = s.valid && Halide::select(hl_on, s_hl.seal(s_hl.valid), Halide::cast<bool>(true));
  for (int c = 0; c < 3; ++c)
    dst[c] = s.let(Halide::select(hl_on, s_hl.seal(hl_rgb[c]), dst[c]));
  return dst;
}

inline void schedule_func2d(Halide::Func f,
                            bool is_reduction,
                            const Halide::RDom *r,
                            const std::vector<Halide::Var> &indices,
                            const Halide::Target &target) {
  f.compute_root();
  if (target.has_gpu_feature()) {
    Halide::Var bx, by, tx, ty;
    if (indices.size() == 1) {
      f.gpu_tile(indices[0], bx, tx, 32, Halide::TailStrategy::GuardWithIf);
      if (is_reduction && r)
        f.update().gpu_tile(indices[0], bx, tx, 32, Halide::TailStrategy::GuardWithIf).reorder(r->x, r->y, tx, bx);
    } else {
      f.gpu_tile(indices[0], indices[1], bx, by, tx, ty, 8, 8, Halide::TailStrategy::GuardWithIf);
      if (is_reduction && r)
        f.update().gpu_tile(indices[0], indices[1], bx, by, tx, ty, 8, 8, Halide::TailStrategy::GuardWithIf).reorder(r->x, r->y, tx, ty, bx, by);
    }
  } else {
    f.vectorize(indices[0], 8, Halide::TailStrategy::GuardWithIf);
    if (is_reduction && r) {
      if (indices.size() == 1)
        f.update().reorder(r->x, r->y, indices[0]);
      else
        f.update().reorder(r->x, r->y, indices[0], indices[1]);
      f.update().vectorize(indices[0], 8, Halide::TailStrategy::GuardWithIf);
    }
  }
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

inline Expr seal_accum_step(Stage &s_iter, Stage &s1, Stage &s2, Stage &s3,
                            const Expr &active, const Expr &alive1,
                            const Expr &alive2, const Expr &alive3,
                            const Expr &cur, const Expr &prev) {
  Expr e3 = Halide::select(alive3, s3.seal(cur), prev);
  Expr e2 = Halide::select(alive2, s2.seal(e3), prev);
  Expr e1 = Halide::select(alive1, s1.seal(e2), prev);
  return s_iter.seal(Halide::select(active, e1, prev));
}
} // namespace detail

// LB_Gather.frag:
inline Result lb_gather(const Sampler &s_texture,
                        const Sampler &s_radius_image_tex,
                        const Sampler &s_kernel_tex,
                        UVExpr v_texcoordOut,
                        UVExpr v_src_coord,
                        Expr fMaxRadius,
                        RGBA img_size,
                        Expr degree,
                        Expr kernel_level_num,
                        Expr image_scale_ratio,
                        Expr rotate,
                        Expr vignetting,
                        UVExpr smoothing,
                        Expr softFocus,
                        Expr offset_rotate,
                        Expr offset_radiation,
                        RGBA debug_para,
                        int max_radius,
                        const std::vector<Halide::Var> &indices,
                        const Halide::Target &target) {
  if (max_radius < 0 || max_radius > 8)
    throw std::invalid_argument("lb_gather requires max_radius in [0, 8]");
  if (!s_radius_image_tex || !s_kernel_tex)
    throw std::invalid_argument("missing LB_Gather sampler");
  uv_remap::detail::types(v_texcoordOut);
  uv_remap::detail::types(v_src_coord);
  uv_remap::detail::f32_type(fMaxRadius);
  uv_remap::detail::types(img_size);
  uv_remap::detail::f32_type(degree);
  uv_remap::detail::f32_type(kernel_level_num);
  uv_remap::detail::f32_type(image_scale_ratio);
  uv_remap::detail::f32_type(rotate);
  uv_remap::detail::f32_type(vignetting);
  uv_remap::detail::types(smoothing);
  uv_remap::detail::f32_type(softFocus);
  uv_remap::detail::f32_type(offset_rotate);
  uv_remap::detail::f32_type(offset_radiation);
  uv_remap::detail::types(debug_para);
  detail::validate_indices(indices);

  std::vector<Expr> args(indices.begin(), indices.end());

  Halide::Func init_func;
  {
    detail::Stage s_pre;
    UVExpr uvo = s_pre.inputs(v_texcoordOut);
    UVExpr uvs = s_pre.inputs(v_src_coord);
    RGBA src = detail::sample(s_pre, s_texture, uvs, 0xfu);
    RGBA rad_p = detail::sample(s_pre, s_radius_image_tex, uvo, 0x7u);
    Expr mr = s_pre.let(fMaxRadius);
    s_pre.valid = s_pre.valid && (mr <= Expr(static_cast<float>(max_radius)));
    (void)s_pre.let(image_scale_ratio);
    (void)s_pre.let(kernel_level_num);
    (void)s_pre.let(offset_rotate);
    (void)s_pre.let(offset_radiation);
    init_func(indices) = Halide::Tuple(
        s_pre.seal(s_pre.valid),
        s_pre.seal(src[0]),
        s_pre.seal(src[1]),
        s_pre.seal(src[2]),
        s_pre.seal(rad_p[0]));
  }
  detail::schedule_func1(init_func, indices, target);

  Halide::Func accum;
  accum(indices) = Halide::Tuple(
      init_func(args)[0],
      Expr(0.0f), Expr(0.0f), Expr(0.0f),
      Expr(0.0f), Expr(0.0f), Expr(0.0f));

  Halide::RDom r(0, 2 * max_radius + 1, 0, 2 * max_radius + 1);
  {
    Expr pv = accum(args)[0];
    Expr pr = accum(args)[1], pg = accum(args)[2], pb = accum(args)[3];
    Expr pwr = accum(args)[4], pwg = accum(args)[5], pwb = accum(args)[6];

    detail::Stage s_iter;
    UVExpr uvs = s_iter.inputs(v_src_coord);
    Expr iw = s_iter.let(img_size[0]), ih = s_iter.let(img_size[1]);
    Expr mr = s_iter.let(fMaxRadius);
    Expr lx = s_iter.add(s_iter.let(-mr), Halide::cast<float>(r.x));
    Expr ly = s_iter.add(s_iter.let(-mr), Halide::cast<float>(r.y));
    Expr active = (mr >= 0.0f) && (lx <= mr) && (ly <= mr);

    Expr lc_x = s_iter.div(s_iter.add(s_iter.mul(uvs[0], iw), lx), iw);
    Expr lc_y = s_iter.div(s_iter.add(s_iter.mul(uvs[1], ih), ly), ih);
    RGBA rad_q = detail::sample(s_iter, s_radius_image_tex, {lc_x, lc_y}, 0x7u);
    Expr depth_p = s_iter.let(init_func(args)[4]);
    Expr depth_q = rad_q[0];
    Expr radius_q = s_iter.let(Halide::abs(rad_q[2]));
    Expr kernel_len = s_iter.add(s_iter.mul(radius_q, 2.0f), 1.0f);
    Expr w0 = s_iter.let(degree);

    Expr alive1 = active && (w0 > 0.0f);
    detail::Stage s1;
    Expr sm0 = s1.let(smoothing[0]), sm1 = s1.let(smoothing[1]);
    Expr sm_on = (sm0 > 0.0f);
    detail::Stage s_sm;
    Expr sw = detail::smoothstep_guarded(s_sm, Expr(-0.001f), s_sm.add(s_sm.mul(sm0, 0.9f), 0.1f), w0);
    Expr pw = detail::pow_pos(s_sm, s_sm.sub(1.001f, w0), s_sm.mul(sm1, 4.0f));
    sw = s_sm.mul(sw, s_sm.let(Halide::max(pw, 0.1f)));
    Expr w_after_sm = s_sm.mul(w0, sw);
    s1.valid = s1.valid && Halide::select(sm_on, s_sm.seal(s_sm.valid), Halide::cast<bool>(true));
    Expr w1 = s1.let(Halide::select(sm_on, s_sm.seal(w_after_sm), w0));
    // Note GLSL lines 228-238 compute occlusion_weight then overwrite with 1.0.
    Expr alive2 = alive1 && (w1 > 0.0f);

    detail::Stage s2;
    Expr vig = s2.let(vignetting);
    Expr vig_on = (vig != 0.0f);
    detail::Stage s_vig;
    Expr vscale = s_vig.mul(s_vig.mul(2.0f, 1.414f), vig);
    Expr lqx = s_vig.mul(s_vig.sub(lc_x, 0.5f), vscale);
    Expr lqy = s_vig.mul(s_vig.sub(lc_y, 0.5f), vscale);
    Expr lpx = s_vig.div(s_vig.let(-lx), kernel_len);
    Expr lpy = s_vig.div(s_vig.let(-ly), kernel_len);
    Expr dx = s_vig.sub(lqx, lpx), dy = s_vig.sub(lqy, lpy);
    Expr dist = s_vig.let(Halide::sqrt(s_vig.add(s_vig.mul(dx, dx), s_vig.mul(dy, dy))));
    Expr v_factor = s_vig.sub(1.0f, detail::smoothstep_guarded(s_vig, Expr(1.414f - 0.1f), Expr(1.414f), dist));
    Expr w_after_vig = s_vig.mul(w1, v_factor);
    s2.valid = s2.valid && Halide::select(vig_on, s_vig.seal(s_vig.valid), Halide::cast<bool>(true));
    Expr w2 = s2.let(Halide::select(vig_on, s_vig.seal(w_after_vig), w1));

    Expr alive3 = alive2 && (w2 > 0.0f);
    detail::Stage s3;
    Expr dbg_r = s3.let(debug_para[0]);
    Expr dbg_on = (dbg_r > 0.5f);
    Expr dbg_w = s3.mul(w2, s3.div(0.001f, s3.add(s3.let(Halide::abs(s3.sub(depth_p, depth_q))), 0.3f)));
    Expr w3 = s3.let(Halide::select(dbg_on, dbg_w, w2));

    Expr kcx = s3.div(s3.sub(radius_q, lx), kernel_len);
    Expr kcy = s3.div(s3.sub(radius_q, ly), kernel_len);
    Expr rot = s3.let(rotate);
    Expr rot_on = (rot != 0.0f);
    detail::Stage s_rot;
    Expr rux = s_rot.sub(kcx, 0.5f), ruy = s_rot.sub(kcy, 0.5f);
    Expr theta = s_rot.mul(s_rot.mul(2.0f, 3.1415926f), rot);
    Expr ct = s_rot.let(Halide::cos(theta)), st = s_rot.let(Halide::sin(theta));
    Expr rkx = s_rot.add(s_rot.add(s_rot.mul(ct, rux), s_rot.mul(st, ruy)), 0.5f);
    Expr rky = s_rot.add(s_rot.add(s_rot.mul(s_rot.let(-st), rux), s_rot.mul(ct, ruy)), 0.5f);
    s3.valid = s3.valid && Halide::select(rot_on, s_rot.seal(s_rot.valid), Halide::cast<bool>(true));
    Expr sh_x = s3.let(Halide::select(rot_on, s_rot.seal(rkx), kcx));
    Expr sh_y = s3.let(Halide::select(rot_on, s_rot.seal(rky), kcy));

    RGBA kv = detail::sample(s3, s_kernel_tex, {sh_x, sh_y}, 0x7u);
    RGBA tx = detail::sample(s3, s_texture, {lc_x, lc_y}, 0x7u);
    Expr sf = s3.let(softFocus);
    Expr sf_on = (sf > 0.0f);
    RGB src_rgb{init_func(args)[1], init_func(args)[2], init_func(args)[3]};
    detail::Stage s_sf;
    Expr sf_edge1 = s_sf.add(s_sf.mul(sf, 1.25f), 0.001f);
    RGB sf_rgb;
    for (int c = 0; c < 3; ++c) {
      Expr st_v = detail::smoothstep_guarded(s_sf, Expr(0.0f), sf_edge1, kv[c]);
      Expr tmp = detail::mix_f32(s_sf, src_rgb[c], tx[c], st_v);
      sf_rgb[c] = detail::mix_f32(s_sf, tx[c], tmp, sf);
    }
    s3.valid = s3.valid && Halide::select(sf_on, s_sf.seal(s_sf.valid), Halide::cast<bool>(true));

    Expr nr = pr, ng = pg, nb = pb, nwr = pwr, nwg = pwg, nwb = pwb;
    RGB final_rgb, w_rgb;
    for (int c = 0; c < 3; ++c) {
      final_rgb[c] = s3.let(Halide::select(sf_on, s_sf.seal(sf_rgb[c]), tx[c]));
      w_rgb[c] = s3.mul(w3, kv[c]);
    }
    nr = s3.add(pr, s3.mul(final_rgb[0], w_rgb[0]));
    ng = s3.add(pg, s3.mul(final_rgb[1], w_rgb[1]));
    nb = s3.add(pb, s3.mul(final_rgb[2], w_rgb[2]));
    nwr = s3.add(pwr, w_rgb[0]);
    nwg = s3.add(pwg, w_rgb[1]);
    nwb = s3.add(pwb, w_rgb[2]);

    s2.valid = s2.valid && Halide::select(alive3, s3.seal(s3.valid), Halide::cast<bool>(true));
    s1.valid = s1.valid && Halide::select(alive2, s2.seal(s2.valid), Halide::cast<bool>(true));
    s_iter.valid = s_iter.valid && Halide::select(alive1, s1.seal(s1.valid), Halide::cast<bool>(true));

    auto pick = [&](Expr cur, Expr prev) {
      return detail::seal_accum_step(s_iter, s1, s2, s3, active, alive1, alive2, alive3, cur, prev);
    };
    Expr step_ok = s_iter.seal(Halide::select(active, s_iter.valid, Halide::cast<bool>(true)));
    accum(args) = Halide::Tuple(
        pv && step_ok,
        pick(nr, pr), pick(ng, pg), pick(nb, pb),
        pick(nwr, pwr), pick(nwg, pwg), pick(nwb, pwb));
  }
  detail::schedule_func2d(accum, true, &r, indices, target);

  detail::Stage s_post;
  s_post.valid = s_post.valid && accum(args)[0];
  RGBA out;
  for (int c = 0; c < 3; ++c) {
    Expr sr = s_post.let(accum(args)[1 + c]);
    Expr sw = s_post.let(accum(args)[4 + c]);
    Expr pos = (sw > 0.0f);
    detail::Stage s_div;
    Expr q = s_div.div(sr, sw);
    s_post.valid = s_post.valid && Halide::select(pos, s_div.seal(s_div.valid), Halide::cast<bool>(true));
    out[c] = s_post.seal(Halide::select(pos, s_div.seal(q), init_func(args)[1 + c]));
  }
  out[3] = Expr(1.0f);
  return {out, s_post.seal(s_post.valid)};
}

// LB_PyGather.frag:
inline Result lb_py_gather(const Sampler &s_texture,
                           const Sampler &s_max_radius_tex,
                           const Sampler &s_radius_image_tex,
                           const Sampler &s_kernel_tex,
                           const Sampler &s_mask_tex,
                           UVExpr v_texcoordOut,
                           UVExpr v_src_coord,
                           Expr fMaxRadius,
                           RGBA img_size,
                           Expr degree,
                           Expr hight_light_degree,
                           Expr kernel_level_num,
                           Expr image_scale_ratio,
                           RGB gamma_degree,
                           RGBA debug_para,
                           int max_radius,
                           const std::vector<Halide::Var> &indices,
                           const Halide::Target &target) {
  if (max_radius < 0 || max_radius > 8)
    throw std::invalid_argument("lb_py_gather requires max_radius in [0, 8]");
  if (!s_max_radius_tex || !s_radius_image_tex || !s_kernel_tex || !s_mask_tex)
    throw std::invalid_argument("missing LB_PyGather sampler");
  uv_remap::detail::types(v_texcoordOut);
  uv_remap::detail::types(v_src_coord);
  uv_remap::detail::f32_type(fMaxRadius);
  uv_remap::detail::types(img_size);
  uv_remap::detail::f32_type(degree);
  uv_remap::detail::f32_type(hight_light_degree);
  uv_remap::detail::f32_type(kernel_level_num);
  uv_remap::detail::f32_type(image_scale_ratio);
  uv_remap::detail::types(gamma_degree);
  uv_remap::detail::types(debug_para);
  detail::validate_indices(indices);

  std::vector<Expr> args(indices.begin(), indices.end());

  Halide::Func init_func;
  {
    detail::Stage s_pre;
    UVExpr uvs = s_pre.inputs(v_src_coord);
    (void)s_pre.inputs(v_texcoordOut);
    (void)detail::sample(s_pre, s_texture, uvs, 0xfu);
    (void)detail::sample(s_pre, s_radius_image_tex, uvs, 0xau);
    RGBA mr_tex_p = detail::sample(s_pre, s_max_radius_tex, uvs, 0xfu);
    (void)s_pre.let(fMaxRadius);
    (void)s_pre.let(image_scale_ratio);
    (void)s_pre.let(degree);
    (void)s_pre.let(kernel_level_num);
    Expr mr_trunc = Halide::select(mr_tex_p[0] >= 0.0f, Halide::floor(mr_tex_p[0]), Halide::ceil(mr_tex_p[0]));
    s_pre.valid = s_pre.valid && (mr_trunc <= Expr(static_cast<float>(max_radius)));
    Expr sr_i = Halide::cast<int32_t>(Halide::clamp(mr_trunc, -1.0f, static_cast<float>(max_radius)));
    init_func(indices) = Halide::Tuple(
        s_pre.seal(s_pre.valid),
        s_pre.seal(sr_i),
        s_pre.seal(mr_tex_p[1]));
  }
  detail::schedule_func1(init_func, indices, target);

  Halide::Func accum;
  accum(indices) = Halide::Tuple(
      init_func(args)[0],
      Expr(0.0f), Expr(0.0f), Expr(0.0f),
      Expr(0.0f), Expr(0.0f), Expr(0.0f));

  Halide::RDom r(-max_radius, 2 * max_radius + 1, -max_radius, 2 * max_radius + 1);
  {
    Expr pv = accum(args)[0];
    Expr pr = accum(args)[1], pg = accum(args)[2], pb = accum(args)[3];
    Expr pwr = accum(args)[4], pwg = accum(args)[5], pwb = accum(args)[6];
    Expr sr_i = init_func(args)[1];
    Expr active = (r.y >= -sr_i) && (r.y <= sr_i) && (r.x >= -sr_i) && (r.x <= sr_i);

    detail::Stage s_iter;
    UVExpr uvs = s_iter.inputs(v_src_coord);
    Expr iw = s_iter.let(img_size[0]), ih = s_iter.let(img_size[1]);
    Expr lx = Halide::cast<float>(r.x);
    Expr ly = Halide::cast<float>(r.y);
    Expr lc_x = s_iter.add(uvs[0], s_iter.div(lx, iw));
    Expr lc_y = s_iter.add(uvs[1], s_iter.div(ly, ih));

    RGBA rad_q = detail::sample(s_iter, s_radius_image_tex, {lc_x, lc_y}, 0xau);
    (void)detail::sample(s_iter, s_max_radius_tex, {lc_x, lc_y}, 0xfu);
    Expr deg_q = rad_q[1], rad_qa = rad_q[3];

    Expr dis = s_iter.let(Halide::sqrt(s_iter.add(s_iter.mul(lx, lx), s_iter.mul(ly, ly))));
    Expr dis_pos = (dis > 0.0f);
    detail::Stage s_dw;
    Expr dw_v = s_dw.sub(1.0f, detail::smoothstep_guarded(s_dw, s_dw.mul(rad_qa, 0.9f), rad_qa, dis));
    s_iter.valid = s_iter.valid && Halide::select(dis_pos, s_dw.seal(s_dw.valid), Halide::cast<bool>(true));
    Expr w1 = s_iter.let(Halide::select(dis_pos, s_dw.seal(dw_v), Expr(1.0f)));

    Expr alive1 = active && (w1 > 0.0f);
    detail::Stage s1;
    Expr hp_mask = detail::sample(s1, s_mask_tex, {lc_x, lc_y}, 0x1u)[0];
    Expr w2 = s1.mul(w1, hp_mask);

    Expr alive2 = alive1 && (w2 > 0.0f);
    detail::Stage s2;
    Expr dbg_lt = (s2.let(debug_para[0]) < 0.5f);
    Expr min_deg_p = s2.let(init_func(args)[2]);
    detail::Stage s_lay;
    Expr off_end = s_lay.add(min_deg_p, 0.1f);
    Expr off_ok = (min_deg_p < off_end);
    detail::Stage s_lsub;
    Expr lw1 = s_lsub.sub(1.0f, detail::smoothstep_guarded(s_lsub, min_deg_p, off_end, deg_q));
    Expr st0 = s_lsub.let(Halide::select(lw1 < 0.0f, 0.0f, 1.0f));
    Expr lw2 = s_lsub.mul(s_lsub.sub(1.0f, st0),
                          s_lsub.sub(1.0f, detail::smoothstep_guarded(s_lsub, off_end, s_lsub.add(off_end, 0.05f), deg_q)));
    (void)lw2;
    s_lay.valid = s_lay.valid && Halide::select(off_ok, s_lsub.seal(s_lsub.valid), Halide::cast<bool>(true));
    Expr w_lay = s_lay.let(Halide::select(off_ok, s_lsub.seal(lw1), Expr(1.0f)));
    s2.valid = s2.valid && Halide::select(dbg_lt, s_lay.seal(s_lay.valid), Halide::cast<bool>(true));
    Expr w3 = s2.let(Halide::select(dbg_lt, s_lay.seal(w_lay), Expr(1.0f)));

    Expr alive3 = alive2 && (w3 > 0.0f);
    detail::Stage s3;
    Expr klen = s3.add(s3.mul(rad_qa, 2.0f), 1.0f);
    Expr kcx = s3.div(s3.sub(rad_qa, lx), klen);
    Expr kcy = s3.div(s3.sub(rad_qa, ly), klen);
    RGBA kv = detail::sample(s3, s_kernel_tex, {kcx, kcy}, 0x7u);
    RGBA tx = detail::sample(s3, s_texture, {lc_x, lc_y}, 0x7u);
    RGB w_rgb;
    for (int c = 0; c < 3; ++c) w_rgb[c] = s3.mul(kv[c], w3);
    Expr nr = s3.add(pr, s3.mul(tx[0], w_rgb[0]));
    Expr ng = s3.add(pg, s3.mul(tx[1], w_rgb[1]));
    Expr nb = s3.add(pb, s3.mul(tx[2], w_rgb[2]));
    Expr nwr = s3.add(pwr, w_rgb[0]);
    Expr nwg = s3.add(pwg, w_rgb[1]);
    Expr nwb = s3.add(pwb, w_rgb[2]);

    s2.valid = s2.valid && Halide::select(alive3, s3.seal(s3.valid), Halide::cast<bool>(true));
    s1.valid = s1.valid && Halide::select(alive2, s2.seal(s2.valid), Halide::cast<bool>(true));
    s_iter.valid = s_iter.valid && Halide::select(alive1, s1.seal(s1.valid), Halide::cast<bool>(true));

    auto pick = [&](Expr cur, Expr prev) {
      return detail::seal_accum_step(s_iter, s1, s2, s3, active, alive1, alive2, alive3, cur, prev);
    };
    Expr step_ok = s_iter.seal(Halide::select(active, s_iter.valid, Halide::cast<bool>(true)));
    accum(args) = Halide::Tuple(
        pv && step_ok,
        pick(nr, pr), pick(ng, pg), pick(nb, pb),
        pick(nwr, pwr), pick(nwg, pwg), pick(nwb, pwb));
  }
  detail::schedule_func2d(accum, true, &r, indices, target);

  detail::Stage s_post;
  s_post.valid = s_post.valid && accum(args)[0];
  RGB gam{s_post.let(gamma_degree[0]), s_post.let(gamma_degree[1]), s_post.let(gamma_degree[2])};
  Expr hld = s_post.let(hight_light_degree);
  RGB dst;
  for (int c = 0; c < 3; ++c) {
    Expr sr = s_post.let(accum(args)[1 + c]);
    Expr sw = s_post.let(accum(args)[4 + c]);
    Expr pos = (sw > 0.0f);
    detail::Stage s_div;
    Expr q = s_div.div(sr, sw);
    s_post.valid = s_post.valid && Halide::select(pos, s_div.seal(s_div.valid), Halide::cast<bool>(true));
    dst[c] = s_post.let(Halide::select(pos, s_div.seal(q), Expr(0.0f)));
  }
  dst = detail::apply_gamma_and_highlight(s_post, dst, gam, hld);
  RGBA out{s_post.seal(dst[0]), s_post.seal(dst[1]), s_post.seal(dst[2]), Expr(1.0f)};
  return {out, s_post.seal(s_post.valid)};
}

// LB_Py_Process.frag:
inline Result lb_py_process(const Sampler &s_texture,
                            const Sampler &s_radius_image_tex,
                            const Sampler &s_kernel_tex,
                            const Sampler &s_hp_mask_tex,
                            const Sampler &s_max_radius_tex,
                            const Sampler &s_pre_dst_tex,
                            UVExpr v_texcoordOut,
                            UVExpr v_src_coord,
                            Expr fMaxRadius,
                            RGBA img_size,
                            Expr degree,
                            Expr is_portrait,
                            Expr hight_light_degree,
                            Expr kernel_level_num,
                            Expr image_scale_ratio,
                            Expr py_scale,
                            RGBA radius_range,
                            RGB gamma_degree,
                            RGBA debug_para,
                            UVExpr PyState,
                            int max_radius,
                            const std::vector<Halide::Var> &indices,
                            const Halide::Target &target) {
  if (max_radius < 0 || max_radius > 8)
    throw std::invalid_argument("lb_py_process requires max_radius in [0, 8]");
  if (!s_radius_image_tex || !s_kernel_tex || !s_hp_mask_tex || !s_max_radius_tex || !s_pre_dst_tex)
    throw std::invalid_argument("missing LB_Py_Process sampler");
  uv_remap::detail::types(v_texcoordOut);
  uv_remap::detail::types(v_src_coord);
  uv_remap::detail::f32_type(fMaxRadius);
  uv_remap::detail::types(img_size);
  uv_remap::detail::f32_type(degree);
  uv_remap::detail::f32_type(is_portrait);
  uv_remap::detail::f32_type(hight_light_degree);
  uv_remap::detail::f32_type(kernel_level_num);
  uv_remap::detail::f32_type(image_scale_ratio);
  uv_remap::detail::f32_type(py_scale);
  uv_remap::detail::types(radius_range);
  uv_remap::detail::types(gamma_degree);
  uv_remap::detail::types(debug_para);
  uv_remap::detail::types(PyState);
  detail::validate_indices(indices);

  std::vector<Expr> args(indices.begin(), indices.end());

  Halide::Func init_func;
  {
    detail::Stage s_pre;
    UVExpr uvo = s_pre.inputs(v_texcoordOut);
    UVExpr uvs = s_pre.inputs(v_src_coord);
    Expr cur_mr = detail::sample(s_pre, s_max_radius_tex, uvo, 0x1u)[0];
    Expr pyr = s_pre.let(PyState[0]);
    Expr py_r_on = (pyr > 0.5f);
    detail::Stage s_pd;
    RGBA pd_sample = detail::sample(s_pd, s_pre_dst_tex, uvo, 0xfu);
    s_pre.valid = s_pre.valid && Halide::select(py_r_on, s_pd.seal(s_pd.valid), Halide::cast<bool>(true));
    RGBA pre_dst;
    for (int c = 0; c < 4; ++c)
      pre_dst[c] = s_pre.let(Halide::select(py_r_on, s_pd.seal(pd_sample[c]), Expr(0.0f)));

    Expr rr0 = s_pre.let(radius_range[0]), rr1 = s_pre.let(radius_range[1]);
    Expr active_main = ((cur_mr >= rr0) && (cur_mr <= rr1)) || ((pre_dst[3] > 0.0f) && (pre_dst[3] < 1.0f));

    detail::Stage s_main;
    RGBA src = detail::sample(s_main, s_texture, uvs, 0x7u);
    RGBA rad_p = detail::sample(s_main, s_radius_image_tex, uvo, 0x7u);
    Expr ps = s_main.let(py_scale);
    Expr fmr = s_main.let(fMaxRadius);
    Expr ip = s_main.let(is_portrait);
    (void)s_main.let(image_scale_ratio);
    (void)s_main.let(debug_para[0]);
    Expr rp = s_main.mul(rad_p[2], ps);
    Expr in_focal = s_main.sub(1.0f, s_main.let(Halide::exp(s_main.mul(s_main.mul(s_main.let(-rp), rp), 3.0f))));
    Expr sr = s_main.let(Halide::select(ip < 0.5f, rp, fmr));
    s_main.valid = s_main.valid && (sr <= Expr(static_cast<float>(max_radius)));

    s_pre.valid = s_pre.valid && Halide::select(active_main, s_main.seal(s_main.valid), Halide::cast<bool>(true));
    auto pick_m = [&](Expr e, Expr fb) { return s_pre.seal(Halide::select(active_main, s_main.seal(e), fb)); };
    init_func(indices) = Halide::Tuple(
        s_pre.seal(s_pre.valid),
        s_pre.seal(Halide::cast<float>(active_main)),
        pick_m(src[0], 0.0f), pick_m(src[1], 0.0f), pick_m(src[2], 0.0f),
        pick_m(rad_p[0], 0.0f), pick_m(rad_p[2], 0.0f),
        pick_m(in_focal, 0.0f), pick_m(sr, 0.0f),
        s_pre.seal(pre_dst[0]), s_pre.seal(pre_dst[1]),
        s_pre.seal(pre_dst[2]), s_pre.seal(pre_dst[3]));
  }
  detail::schedule_func1(init_func, indices, target);

  Halide::Func accum;
  accum(indices) = Halide::Tuple(
      init_func(args)[0],
      Expr(0.0f), Expr(0.0f), Expr(0.0f),
      Expr(0.0f), Expr(0.0f), Expr(0.0f));

  Halide::RDom r(0, 2 * max_radius + 1, 0, 2 * max_radius + 1);
  {
    Expr pv = accum(args)[0];
    Expr pr = accum(args)[1], pg = accum(args)[2], pb = accum(args)[3];
    Expr pwr = accum(args)[4], pwg = accum(args)[5], pwb = accum(args)[6];
    Expr active_main = (init_func(args)[1] > 0.5f);
    Expr sr = init_func(args)[8];

    detail::Stage s_iter;
    UVExpr uvs = s_iter.inputs(v_src_coord);
    Expr iw = s_iter.let(img_size[0]), ih = s_iter.let(img_size[1]);
    Expr lx = s_iter.add(s_iter.let(-sr), Halide::cast<float>(r.x));
    Expr ly = s_iter.add(s_iter.let(-sr), Halide::cast<float>(r.y));
    Expr active = active_main && (sr >= 0.0f) && (lx <= sr) && (ly <= sr);

    Expr lc_x = s_iter.add(uvs[0], s_iter.div(lx, iw));
    Expr lc_y = s_iter.add(uvs[1], s_iter.div(ly, ih));
    Expr ip = s_iter.let(is_portrait);
    Expr hp_on = (ip > 0.5f);
    detail::Stage s_hp;
    Expr hp_val = detail::sample(s_hp, s_hp_mask_tex, {lc_x, lc_y}, 0x1u)[0];
    s_iter.valid = s_iter.valid && Halide::select(hp_on, s_hp.seal(s_hp.valid), Halide::cast<bool>(true));
    Expr hp_mask = s_iter.let(Halide::select(hp_on, s_hp.seal(hp_val), Expr(1.0f)));

    Expr alive1 = active && (hp_mask > 0.0f);
    detail::Stage s1;
    RGBA rad_q = detail::sample(s1, s_radius_image_tex, {lc_x, lc_y}, 0x5u);
    Expr depth_p = s1.let(init_func(args)[5]);
    Expr in_focal = s1.let(init_func(args)[7]);
    Expr ps = s1.let(py_scale);
    Expr depth_q = rad_q[0], radius_q = s1.mul(rad_q[2], ps);
    Expr dis = s1.let(Halide::sqrt(s1.add(s1.mul(lx, lx), s1.mul(ly, ly))));
    Expr width = s1.add(s1.mul(radius_q, 2.0f), 1.0f);
    Expr exp_arg = s1.mul(s1.let(-s1.sub(s1.sub(radius_q, dis), 1.0f)), 3.0f);
    Expr soft_step = s1.div(0.1f, s1.add(0.1f, s1.let(Halide::exp(exp_arg))));
    Expr dis_w = s1.div(soft_step, s1.mul(width, width));

    Expr alive2 = alive1 && (dis_w > 0.0f);
    detail::Stage s2;
    Expr not_center = (ly != 0.0f) || (lx != 0.0f);
    Expr diff_depth = s2.sub(depth_q, depth_p);
    Expr rel_occ = s2.add(0.5f, s2.mul(0.5f, s2.let(Halide::tanh(s2.mul(10.0f, s2.sub(diff_depth, 0.1f))))));
    Expr occ_nc = s2.add(s2.mul(s2.sub(1.0f, in_focal), rel_occ), in_focal);
    Expr occ_w = s2.let(Halide::select(not_center, occ_nc, depth_q));

    Expr alive3 = alive2 && (occ_w > 0.0f);
    detail::Stage s3;
    Expr klen = s3.add(s3.mul(radius_q, 2.0f), 1.0f);
    s3.valid = s3.valid && (klen > 0.0f);
    Expr safe_klen = Halide::select(klen > 0.0f, klen, 1.0f);
    Expr kln = s3.let(kernel_level_num);
    Expr lod_idx = s3.sub(kln, s3.mul(s3.let(Halide::log(safe_klen)), 1.4426950408889634f));
    (void)lod_idx;
    Expr kcx = s3.div(s3.sub(radius_q, lx), klen);
    Expr kcy = s3.div(s3.sub(radius_q, ly), klen);
    RGBA kv = detail::sample(s3, s_kernel_tex, {kcx, kcy}, 0x7u);
    Expr deg = s3.let(degree);
    Expr weight = s3.mul(s3.mul(s3.mul(deg, hp_mask), dis_w), occ_w);
    RGB w_rgb;
    for (int c = 0; c < 3; ++c) w_rgb[c] = s3.mul(weight, kv[c]);
    RGBA tx = detail::sample(s3, s_texture, {lc_x, lc_y}, 0x7u);
    Expr nwr = s3.add(pwr, w_rgb[0]);
    Expr nwg = s3.add(pwg, w_rgb[1]);
    Expr nwb = s3.add(pwb, w_rgb[2]);
    Expr nr = s3.add(pr, s3.mul(tx[0], w_rgb[0]));
    Expr ng = s3.add(pg, s3.mul(tx[1], w_rgb[1]));
    Expr nb = s3.add(pb, s3.mul(tx[2], w_rgb[2]));

    s2.valid = s2.valid && Halide::select(alive3, s3.seal(s3.valid), Halide::cast<bool>(true));
    s1.valid = s1.valid && Halide::select(alive2, s2.seal(s2.valid), Halide::cast<bool>(true));
    s_iter.valid = s_iter.valid && Halide::select(alive1, s1.seal(s1.valid), Halide::cast<bool>(true));

    auto pick = [&](Expr cur, Expr prev) {
      return detail::seal_accum_step(s_iter, s1, s2, s3, active, alive1, alive2, alive3, cur, prev);
    };
    Expr step_ok = s_iter.seal(Halide::select(active, s_iter.valid, Halide::cast<bool>(true)));
    accum(args) = Halide::Tuple(
        pv && step_ok,
        pick(nr, pr), pick(ng, pg), pick(nb, pb),
        pick(nwr, pwr), pick(nwg, pwg), pick(nwb, pwb));
  }
  detail::schedule_func2d(accum, true, &r, indices, target);

  detail::Stage s_post;
  s_post.valid = s_post.valid && accum(args)[0];
  UVExpr uvs = s_post.inputs(v_src_coord);
  Expr active_main = (init_func(args)[1] > 0.5f);
  RGB gam{s_post.let(gamma_degree[0]), s_post.let(gamma_degree[1]), s_post.let(gamma_degree[2])};
  Expr hld = s_post.let(hight_light_degree);

  detail::Stage s_mend;
  RGB mdst;
  for (int c = 0; c < 3; ++c) {
    Expr sr = s_mend.let(accum(args)[1 + c]);
    Expr sw = s_mend.let(accum(args)[4 + c]);
    Expr pos = (sw > 0.0f);
    detail::Stage s_div;
    Expr q = s_div.div(sr, sw);
    s_mend.valid = s_mend.valid && Halide::select(pos, s_div.seal(s_div.valid), Halide::cast<bool>(true));
    mdst[c] = s_mend.let(Halide::select(pos, s_div.seal(q), init_func(args)[2 + c]));
  }
  mdst = detail::apply_gamma_and_highlight(s_mend, mdst, gam, hld);
  s_post.valid = s_post.valid && Halide::select(active_main, s_mend.seal(s_mend.valid), Halide::cast<bool>(true));

  RGBA dst{
      s_post.let(Halide::select(active_main, s_mend.seal(mdst[0]), Expr(0.0f))),
      s_post.let(Halide::select(active_main, s_mend.seal(mdst[1]), Expr(0.0f))),
      s_post.let(Halide::select(active_main, s_mend.seal(mdst[2]), Expr(0.0f))),
      s_post.let(Halide::select(active_main, Expr(1.0f), Expr(0.0f)))};

  Expr py_r_on = (s_post.let(PyState[0]) > 0.5f);
  Expr py_g_on = (s_post.let(PyState[1]) > 0.5f);
  RGBA pd{init_func(args)[9], init_func(args)[10], init_func(args)[11], init_func(args)[12]};
  Expr ba = s_post.let(Halide::select(pd[3] < 0.99f, 0.0f, 1.0f));
  for (int c = 0; c < 4; ++c) {
    Expr mixed = detail::mix_f32(s_post, dst[c], pd[c], ba);
    dst[c] = s_post.let(Halide::select(py_r_on, mixed, dst[c]));
  }

  detail::Stage s_pyg;
  Expr need_fallback = (dst[3] < 1.0f);
  detail::Stage s_fb;
  RGBA src2 = detail::sample(s_fb, s_texture, uvs, 0x7u);
  RGB fb_rgb = detail::apply_gamma_and_highlight(s_fb, {src2[0], src2[1], src2[2]}, gam, hld);
  s_pyg.valid = s_pyg.valid && Halide::select(need_fallback, s_fb.seal(s_fb.valid), Halide::cast<bool>(true));
  RGBA pyg_dst;
  for (int c = 0; c < 3; ++c)
    pyg_dst[c] = s_pyg.let(Halide::select(need_fallback, s_fb.seal(fb_rgb[c]), dst[c]));
  pyg_dst[3] = detail::smoothstep_guarded(s_pyg, Expr(0.0f), Expr(3.0f), s_pyg.let(init_func(args)[6]));
  s_post.valid = s_post.valid && Halide::select(py_g_on, s_pyg.seal(s_pyg.valid), Halide::cast<bool>(true));

  RGBA out;
  for (int c = 0; c < 4; ++c)
    out[c] = s_post.seal(Halide::select(py_g_on, s_pyg.seal(pyg_dst[c]), dst[c]));
  return {out, s_post.seal(s_post.valid)};
}

// LB_Visualise.frag:
inline Result lb_visualise(const Sampler &s_texture,
                           const Sampler &s_depth_tex,
                           const Sampler &s_color_tex,
                           UVExpr v_texcoordOut,
                           UVExpr v_src_coord,
                           Expr blend_alpha,
                           RGBA focal_val) {
  if (!s_depth_tex || !s_color_tex)
    throw std::invalid_argument("missing LB_Visualise sampler");
  uv_remap::detail::types(v_texcoordOut);
  uv_remap::detail::types(v_src_coord);
  uv_remap::detail::f32_type(blend_alpha);
  uv_remap::detail::types(focal_val);

  detail::Stage s;
  RGBA rgba = detail::sample(s, s_texture, v_src_coord, 0x7u);
  Expr depth = detail::sample(s, s_depth_tex, v_texcoordOut, 0x1u)[0];
  RGBA ncol = detail::sample(s, s_color_tex, {depth, Expr(0.5f)}, 0x7u);
  Expr show = s.let(focal_val[0]);
  Expr fmin = s.let(focal_val[1]);
  Expr fmax = s.let(focal_val[2]);
  Expr foff = s.let(focal_val[3]);
  Expr ba = s.let(blend_alpha);

  Expr in_focus = (show > 0.5f);
  detail::Stage s_if;
  Expr w1 = detail::smoothstep_guarded(s_if, s_if.sub(fmin, foff), fmin, depth);
  Expr w2 = detail::smoothstep_guarded(s_if, s_if.add(fmax, foff), fmax, depth);
  Expr wa = s_if.mul(w1, w2);
  RGB focus_c{
      detail::mix_f32(s_if, ncol[0], Expr(1.0f), wa),
      detail::mix_f32(s_if, ncol[1], Expr(1.0f), wa),
      detail::mix_f32(s_if, ncol[2], Expr(1.0f), wa)};
  s.valid = s.valid && Halide::select(in_focus, s_if.seal(s_if.valid), Halide::cast<bool>(true));

  Expr gray = s.add(s.add(s.mul(rgba[0], 0.299f), s.mul(rgba[1], 0.587f)), s.mul(rgba[2], 0.114f));
  RGBA out;
  for (int c = 0; c < 3; ++c) {
    Expr nc = s.let(Halide::select(in_focus, s_if.seal(focus_c[c]), ncol[c]));
    out[c] = s.seal(detail::mix_f32(s, gray, nc, ba));
  }
  out[3] = Expr(1.0f);
  return {out, s.seal(s.valid)};
}
} // namespace pixelmaster::graph::lensblur_gather_process_consumers
