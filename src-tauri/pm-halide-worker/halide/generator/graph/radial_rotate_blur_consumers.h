#pragma once
#include "uv_remap.h"
#include <stdexcept>

// Exact provided-input bodies of glsl/SpecialEffectBlur/RadialBlur.frag,
// glsl/SpecialEffectBlur/RotateBlur.frag (Default, LINEARBLUR, PERFECTCIRCLE),
// glsl/SpecialEffect/CheckerboardGrid.frag and
// glsl/SpecialEffect/GlitchBlockMask.frag.
// All samplers, varyings, frag_coord and scalar/vec2/int uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::radial_rotate_blur_consumers {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;

// Read `valid` on the host after device completion. The source fragments have
// no discard and no device-side requirement.
struct Result { RGBA rgba; Expr valid; };

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error("radial_rotate_blur_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

// All four callback components must be scalar F32. Pass Stage-bound Variables
// uv[0], uv[1] directly to avoid exponential Let-tree duplication.
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing radial/rotate blur consumer sampler");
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

inline Expr fract(Stage &s, Expr x) {
  return s.sub(x, s.let(Halide::floor(x)));
}

inline Expr dist2(Stage &s, UVExpr a, UVExpr b) {
  Expr dx = s.sub(a[0], b[0]);
  Expr dy = s.sub(a[1], b[1]);
  return s.let(Halide::sqrt(Halide::max(s.add(s.mul(dx, dx), s.mul(dy, dy)), 0.0f)));
}

inline Expr aspect_correct(Stage &s, UVExpr &re_tc, UVExpr &re_ctr, Expr aspect) {
  Expr gt1 = (aspect > 1.0f);
  Stage s_le;
  Expr tc_y_le = s_le.div(re_tc[1], aspect);
  Expr ctr_y_le = s_le.div(re_ctr[1], aspect);
  s.valid = s.valid && Halide::select(gt1, Halide::cast<bool>(true), s_le.seal(s_le.valid));
  re_tc = {
      s.let(Halide::select(gt1, s.mul(re_tc[0], aspect), re_tc[0])),
      s.let(Halide::select(gt1, re_tc[1], s_le.seal(tc_y_le)))};
  re_ctr = {
      s.let(Halide::select(gt1, s.mul(re_ctr[0], aspect), re_ctr[0])),
      s.let(Halide::select(gt1, re_ctr[1], s_le.seal(ctr_y_le)))};
  return gt1;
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
  Expr dot_ba_ca = s.add(s.mul(bax, cax), s.mul(bay, cay));
  Expr t = s.div(dot_ba_ca, len_ba);
  Expr r = dist2(s, {ax, ay}, {bx, by});
  t = s.let(Halide::clamp(s.div(t, r), 0.0f, 1.0f));

  Expr len_ed = s.let(Halide::sqrt(Halide::max(s.add(s.mul(edx, edx), s.mul(edy, edy)), 0.0f)));
  Expr dot_ed_cd = s.add(s.mul(edx, cdx), s.mul(edy, cdy));
  Expr t1 = s.div(dot_ed_cd, len_ed);
  Expr r1 = dist2(s, {ex, ey}, {dx, dy});
  t1 = s.let(Halide::clamp(s.div(t1, r1), 0.0f, 1.0f));
  return s.let(Halide::max(t1, t));
}

inline Expr compute_blurfactor(Stage &s,
                               Expr blurAmount,
                               Expr enablegradientmask,
                               Expr gradientmaskreverse,
                               UVExpr texcoord,
                               UVExpr startPoint1, UVExpr endPoint1,
                               UVExpr startPoint2, UVExpr endPoint2,
                               Expr aspect) {
  Expr en = (enablegradientmask > 0.5f);
  Stage s_g;
  Expr g = gradient_mask(s_g, texcoord, startPoint1, endPoint1, startPoint2, endPoint2, aspect);
  Expr rev = (gradientmaskreverse > 0.5f);
  Expr factor_g = s_g.mul(blurAmount, Halide::select(rev, s_g.sub(1.0f, g), g));
  s.valid = s.valid && Halide::select(en, s_g.seal(s_g.valid), Halide::cast<bool>(true));
  return s.let(Halide::select(en, s_g.seal(factor_g), blurAmount));
}

inline Expr hash21(Stage &s, UVExpr p, Expr seed) {
  Expr p3x = fract(s, s.mul(p[0], 0.1031f));
  Expr p3y = fract(s, s.mul(p[1], 0.1030f));
  Expr p3z = fract(s, s.mul(p[0], 0.0973f));
  Expr d = s.add(
      s.add(s.mul(p3x, s.add(s.add(p3y, seed), 33.33f)),
            s.mul(p3y, s.add(s.add(p3z, seed), 33.33f))),
      s.mul(p3z, s.add(s.add(p3x, seed), 33.33f)));
  Expr qx = s.add(p3x, d);
  Expr qy = s.add(p3y, d);
  Expr qz = s.add(p3z, d);
  return fract(s, s.mul(s.add(qx, qy), qz));
}

inline Result finish(Stage &s, RGBA rgba) {
  for (auto &v : rgba) v = s.seal(v);
  return {rgba, s.seal(s.valid)};
}
} // namespace detail

// RadialBlur.frag:
// num_samples in [1, 16]; distanceToCenter <= 0.0 copies s_texture(v_texcoord) bit-exactly;
// else normalizes offset (requiring offset != (0,0)) and samples clamped radial offsets.
inline Result radial_blur(const Sampler &s_texture,
                          const Sampler &s_mainbodymask,
                          const Sampler &s_radialmask,
                          UVExpr v_texcoord,
                          Expr u_alpha,
                          Expr blurAmount,
                          int num_samples,
                          UVExpr center,
                          Expr radius,
                          Expr enablegradientmask,
                          Expr gradientmaskreverse,
                          UVExpr startPoint1, UVExpr endPoint1,
                          UVExpr startPoint2, UVExpr endPoint2,
                          Expr aspect) {
  if (num_samples < 1 || num_samples > 16)
    throw std::invalid_argument("RadialBlur num_samples must be in [1, 16]");
  uv_remap::detail::types(v_texcoord);
  uv_remap::detail::f32_type(u_alpha);
  uv_remap::detail::f32_type(blurAmount);
  uv_remap::detail::types(center);
  uv_remap::detail::f32_type(radius);
  uv_remap::detail::f32_type(enablegradientmask);
  uv_remap::detail::f32_type(gradientmaskreverse);
  uv_remap::detail::types(startPoint1);
  uv_remap::detail::types(endPoint1);
  uv_remap::detail::types(startPoint2);
  uv_remap::detail::types(endPoint2);
  uv_remap::detail::f32_type(aspect);

  detail::Stage s;
  UVExpr uv = s.inputs(v_texcoord);
  Expr alpha = s.let(u_alpha);
  Expr ba = s.let(blurAmount);
  UVExpr ctr = s.inputs(center);
  Expr rad = s.let(radius);
  Expr en_gm = s.let(enablegradientmask);
  Expr rev_gm = s.let(gradientmaskreverse);
  UVExpr sp1 = s.inputs(startPoint1), ep1 = s.inputs(endPoint1);
  UVExpr sp2 = s.inputs(startPoint2), ep2 = s.inputs(endPoint2);
  Expr asp = s.let(aspect);

  RGBA mb = detail::sample(s, s_mainbodymask, uv, 0x1u);
  RGBA rm = detail::sample(s, s_radialmask, uv, 0x1u);
  Expr mask = s.let(Halide::clamp(s.add(mb[0], rm[0]), 0.0f, 1.0f));
  RGBA src_color = detail::sample(s, s_texture, uv, 0xfu);

  Expr off_x = s.sub(uv[0], ctr[0]);
  Expr off_y = s.sub(uv[1], ctr[1]);
  UVExpr re_tc = uv, re_ctr = ctr;
  detail::aspect_correct(s, re_tc, re_ctr, asp);
  Expr distanceToCenter = s.sub(detail::dist2(s, re_tc, re_ctr), rad);

  Expr early = (distanceToCenter <= 0.0f);
  detail::Stage s_blur;
  Expr off_len = s_blur.let(Halide::sqrt(Halide::max(s_blur.add(s_blur.mul(off_x, off_x), s_blur.mul(off_y, off_y)), 0.0f)));
  Expr dir_x = s_blur.div(off_x, off_len);
  Expr dir_y = s_blur.div(off_y, off_len);
  Expr blurfactor = detail::compute_blurfactor(s_blur, ba, en_gm, rev_gm, uv, sp1, ep1, sp2, ep2, asp);

  Expr nf = Expr(float(num_samples));
  std::array<Expr, 3> acc{Expr(0.0f), Expr(0.0f), Expr(0.0f)};
  Expr totalWeight = Expr(0.0f);
  for (int i = 0; i < num_samples; ++i) {
    Expr weight = s_blur.div(1.0f, nf);
    Expr scale = s_blur.div(s_blur.mul(s_blur.mul(distanceToCenter, Expr(float(i))), blurfactor), nf);
    Expr sox = s_blur.mul(dir_x, scale);
    Expr soy = s_blur.mul(dir_y, scale);
    UVExpr suv{
        s_blur.let(Halide::clamp(s_blur.sub(uv[0], sox), 0.0f, 1.0f)),
        s_blur.let(Halide::clamp(s_blur.sub(uv[1], soy), 0.0f, 1.0f))};
    RGBA tap = detail::sample(s_blur, s_texture, suv, 0x7u);
    for (int k = 0; k < 3; ++k)
      acc[k] = s_blur.add(acc[k], s_blur.mul(tap[k], weight));
    totalWeight = s_blur.add(totalWeight, weight);
  }

  Expr mix_t = s_blur.mul(alpha, s_blur.sub(1.0f, mask));
  RGBA blur_out;
  for (int k = 0; k < 3; ++k)
    blur_out[k] = detail::mix(s_blur, src_color[k], s_blur.div(acc[k], totalWeight), mix_t);
  blur_out[3] = detail::mix(s_blur, src_color[3], Expr(1.0f), mix_t);

  s.valid = s.valid && Halide::select(early, Halide::cast<bool>(true), s_blur.seal(s_blur.valid));
  RGBA out;
  for (int k = 0; k < 4; ++k)
    out[k] = s.let(Halide::select(early, src_color[k], s_blur.seal(blur_out[k])));
  return detail::finish(s, out);
}

// RotateBlur.frag:
// num_samples in [1, 16]; linear_blur (#define LINEARBLUR), perfect_circle (#define PERFECTCIRCLE).
inline Result rotate_blur(const Sampler &s_texture,
                          const Sampler &s_mainbodymask,
                          const Sampler &s_radialmask,
                          UVExpr v_texcoord,
                          Expr u_alpha,
                          Expr blurAmount,
                          int num_samples,
                          UVExpr center,
                          Expr radius,
                          Expr enablegradientmask,
                          Expr gradientmaskreverse,
                          UVExpr startPoint1, UVExpr endPoint1,
                          UVExpr startPoint2, UVExpr endPoint2,
                          Expr aspect,
                          bool linear_blur = false,
                          bool perfect_circle = false) {
  if (num_samples < 1 || num_samples > 16)
    throw std::invalid_argument("RotateBlur num_samples must be in [1, 16]");
  uv_remap::detail::types(v_texcoord);
  uv_remap::detail::f32_type(u_alpha);
  uv_remap::detail::f32_type(blurAmount);
  uv_remap::detail::types(center);
  uv_remap::detail::f32_type(radius);
  uv_remap::detail::f32_type(enablegradientmask);
  uv_remap::detail::f32_type(gradientmaskreverse);
  uv_remap::detail::types(startPoint1);
  uv_remap::detail::types(endPoint1);
  uv_remap::detail::types(startPoint2);
  uv_remap::detail::types(endPoint2);
  uv_remap::detail::f32_type(aspect);

  detail::Stage s;
  UVExpr uv = s.inputs(v_texcoord);
  Expr alpha = s.let(u_alpha);
  Expr ba = s.let(blurAmount);
  UVExpr ctr = s.inputs(center);
  Expr rad = s.let(radius);
  Expr en_gm = s.let(enablegradientmask);
  Expr rev_gm = s.let(gradientmaskreverse);
  UVExpr sp1 = s.inputs(startPoint1), ep1 = s.inputs(endPoint1);
  UVExpr sp2 = s.inputs(startPoint2), ep2 = s.inputs(endPoint2);
  Expr asp = s.let(aspect);

  RGBA src_color = detail::sample(s, s_texture, uv, 0xfu);
  RGBA mb = detail::sample(s, s_mainbodymask, uv, 0x1u);
  RGBA rm = detail::sample(s, s_radialmask, uv, 0x1u);
  Expr mask = s.let(Halide::clamp(s.add(mb[0], rm[0]), 0.0f, 1.0f));

  UVExpr re_tc = uv, re_ctr = ctr;
  Expr asp_gt1 = detail::aspect_correct(s, re_tc, re_ctr, asp);
  Expr radiusToCenter = detail::dist2(s, re_tc, re_ctr);
  Expr distanceToCenter = s.sub(radiusToCenter, rad);

  Expr blurfactor = detail::compute_blurfactor(s, ba, en_gm, rev_gm, uv, sp1, ep1, sp2, ep2, asp);
  Expr do_rot = (distanceToCenter >= 0.0f);

  detail::Stage s_rot;
  Expr nf = Expr(float(num_samples));
  Expr angleStep = linear_blur
      ? s_rot.div(s_rot.mul(blurfactor, distanceToCenter),
                  s_rot.mul(s_rot.let(Halide::max(radiusToCenter, 1e-5f)), nf))
      : s_rot.div(s_rot.mul(blurfactor, distanceToCenter), nf);

  UVExpr offset = perfect_circle
      ? UVExpr{s_rot.sub(re_tc[0], re_ctr[0]), s_rot.sub(re_tc[1], re_ctr[1])}
      : UVExpr{s_rot.sub(uv[0], ctr[0]), s_rot.sub(uv[1], ctr[1])};

  std::array<Expr, 3> acc_rot{Expr(0.0f), Expr(0.0f), Expr(0.0f)};
  Expr tw_rot = Expr(0.0f);
  for (int i = 0; i < num_samples; ++i) {
    Expr angle = s_rot.mul(Expr(float(i)), angleStep);
    Expr cosT = s_rot.let(Halide::cos(angle));
    Expr sinT = s_rot.let(Halide::sin(angle));
    Expr rx_off = s_rot.sub(s_rot.mul(cosT, offset[0]), s_rot.mul(sinT, offset[1]));
    Expr ry_off = s_rot.add(s_rot.mul(sinT, offset[0]), s_rot.mul(cosT, offset[1]));
    UVExpr suv;
    if (perfect_circle) {
      Expr rtx = s_rot.add(re_ctr[0], rx_off);
      Expr rty = s_rot.add(re_ctr[1], ry_off);
      // Note asp_gt1 guarantees aspect > 1.0f (so != 0) when dividing.
      detail::Stage s_pc_div;
      Expr rtx_div = s_pc_div.div(rtx, asp);
      s_rot.valid = s_rot.valid && Halide::select(asp_gt1, s_pc_div.seal(s_pc_div.valid), Halide::cast<bool>(true));
      suv = {
          s_rot.let(Halide::select(asp_gt1, s_pc_div.seal(rtx_div), rtx)),
          s_rot.let(Halide::select(asp_gt1, rty, s_rot.mul(rty, asp)))};
    } else {
      suv = {s_rot.add(ctr[0], rx_off), s_rot.add(ctr[1], ry_off)};
    }
    Expr weight = s_rot.div(1.0f, nf);
    RGBA tap = detail::sample(s_rot, s_texture, suv, 0x7u);
    for (int k = 0; k < 3; ++k)
      acc_rot[k] = s_rot.add(acc_rot[k], s_rot.mul(tap[k], weight));
    tw_rot = s_rot.add(tw_rot, weight);
  }

  s.valid = s.valid && Halide::select(do_rot, s_rot.seal(s_rot.valid), Halide::cast<bool>(true));
  std::array<Expr, 3> acc;
  for (int k = 0; k < 3; ++k)
    acc[k] = s.let(Halide::select(do_rot, s_rot.seal(acc_rot[k]), src_color[k]));
  Expr totalWeight = s.let(Halide::select(do_rot, s_rot.seal(tw_rot), 1.0f));

  Expr mix_t = s.mul(alpha, s.sub(1.0f, mask));
  RGBA out;
  for (int k = 0; k < 3; ++k)
    out[k] = detail::mix(s, src_color[k], s.div(acc[k], totalWeight), mix_t);
  out[3] = detail::mix(s, src_color[3], src_color[3], mix_t);
  return detail::finish(s, out);
}

// CheckerboardGrid.frag:
// Exact cos(cellPos.x * 3.14159f) * cos(cellPos.y * 3.14159f), smoothstep, mix.
inline Result checkerboard_grid(const Sampler &s_texture,
                                UVExpr v_texcoord,
                                UVExpr frag_coord,
                                Expr u_degree,
                                Expr u_grid_cell_size,
                                Expr u_grid_opacity,
                                Expr u_grid_gradient) {
  uv_remap::detail::types(v_texcoord);
  uv_remap::detail::types(frag_coord);
  uv_remap::detail::f32_type(u_degree);
  uv_remap::detail::f32_type(u_grid_cell_size);
  uv_remap::detail::f32_type(u_grid_opacity);
  uv_remap::detail::f32_type(u_grid_gradient);

  detail::Stage s;
  UVExpr uv = s.inputs(v_texcoord);
  UVExpr fc = s.inputs(frag_coord);
  Expr deg = s.let(u_degree);
  Expr cell_size = s.let(u_grid_cell_size);
  Expr opacity = s.let(u_grid_opacity);
  Expr grad = s.let(u_grid_gradient);

  RGBA color = detail::sample(s, s_texture, uv, 0xfu);
  Expr active = (opacity > 0.0f) && (cell_size > 0.0f);

  detail::Stage s_grid;
  UVExpr cellPos{s_grid.div(fc[0], cell_size), s_grid.div(fc[1], cell_size)};
  Expr cx = s_grid.let(Halide::cos(s_grid.mul(cellPos[0], 3.14159f)));
  Expr cy = s_grid.let(Halide::cos(s_grid.mul(cellPos[1], 3.14159f)));
  Expr pattern = s_grid.mul(cx, cy);
  Expr halfW = detail::mix(s_grid, Expr(0.001f), Expr(0.9f), grad);
  Expr darkFactor = s_grid.sub(1.0f, detail::smoothstep(s_grid, s_grid.sub(0.15f, halfW), s_grid.add(0.15f, halfW), pattern));
  Expr darken = s_grid.sub(1.0f, s_grid.mul(opacity, darkFactor));
  std::array<Expr, 3> grid_rgb;
  for (int k = 0; k < 3; ++k) grid_rgb[k] = s_grid.mul(color[k], darken);

  s.valid = s.valid && Halide::select(active, s_grid.seal(s_grid.valid), Halide::cast<bool>(true));
  RGBA mod_col;
  for (int k = 0; k < 3; ++k)
    mod_col[k] = s.let(Halide::select(active, s_grid.seal(grid_rgb[k]), color[k]));
  mod_col[3] = color[3];

  RGBA out;
  for (int k = 0; k < 4; ++k)
    out[k] = detail::mix(s, color[k], mod_col[k], deg);
  return detail::finish(s, out);
}
} // namespace pixelmaster::graph::radial_rotate_blur_consumers
