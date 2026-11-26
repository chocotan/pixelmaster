#pragma once
#include "uv_remap.h"
#include <stdexcept>

// Exact provided-input bodies of glsl/KIRA/KIRAAlphaBoxDownsample.frag,
// glsl/Basic.frag (Default and DEF_CATMULL_ROM modes),
// glsl/Fisheye/Fisheye.frag and glsl/Fisheye/FisheyeReverse.frag.
// All samplers, varyings and scalar/int/vec2 uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::kira_fisheye_consumers {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;

enum class BasicMode { Default, CatmullRom };

// Read `valid` on the host after device completion. The source fragments have
// no discard and no device-side requirement.
struct Result { RGBA rgba; Expr valid; };

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error("kira_fisheye_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

inline void i32_type(const Expr &x) {
  if (!x.defined() || x.type() != Halide::Int(32))
    throw std::invalid_argument("kira_fisheye_consumers expects scalar Int32 uniform");
}

inline void validate(BasicMode m) {
  if (m != BasicMode::Default && m != BasicMode::CatmullRom)
    throw std::invalid_argument("invalid BasicMode");
}

// All four callback components must be scalar F32. Pass Stage-bound Variables
// uv[0], uv[1] directly to avoid exponential Let-tree duplication.
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing kira/fisheye consumer sampler");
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

// GLSL pow(base, exp) is undefined when base < 0 or (base == 0 && exp <= 0).
inline Expr pow_pos(Stage &s, Expr base, Expr exp) {
  base = s.let(base);
  exp = s.let(exp);
  Expr ok = (base > 0.0f) || ((base == 0.0f) && (exp > 0.0f));
  s.valid = s.valid && ok;
  Expr sb = Halide::select(ok, base, 1.0f);
  Expr se = Halide::select(ok, exp, 1.0f);
  return s.let(Halide::pow(sb, se));
}

inline Result finish(Stage &s, RGBA rgba) {
  for (auto &v : rgba) v = s.seal(v);
  return {rgba, s.seal(s.valid)};
}
} // namespace detail

// KIRAAlphaBoxDownsample.frag:
// 2x2 box downsample outputting premultiplied RGB and mean alpha.
inline Result kira_alpha_box_downsample(const Sampler &s_texture,
                                        UVExpr v_texcoord,
                                        UVExpr u_coord_offset,
                                        Expr u_src_premult) {
  uv_remap::detail::types(v_texcoord);
  uv_remap::detail::types(u_coord_offset);
  uv_remap::detail::f32_type(u_src_premult);

  detail::Stage s;
  UVExpr uv = s.inputs(v_texcoord);
  UVExpr off = s.inputs(u_coord_offset);
  Expr premult = s.let(u_src_premult);

  Expr nx = s.let(-off[0]);
  Expr ny = s.let(-off[1]);
  RGBA c0 = detail::sample(s, s_texture, {s.add(uv[0], nx), s.add(uv[1], ny)}, 0xfu);
  RGBA c1 = detail::sample(s, s_texture, {s.add(uv[0], off[0]), s.add(uv[1], ny)}, 0xfu);
  RGBA c2 = detail::sample(s, s_texture, {s.add(uv[0], nx), s.add(uv[1], off[1])}, 0xfu);
  RGBA c3 = detail::sample(s, s_texture, {s.add(uv[0], off[0]), s.add(uv[1], off[1])}, 0xfu);

  Expr w0 = detail::mix(s, c0[3], Expr(1.0f), premult);
  Expr w1 = detail::mix(s, c1[3], Expr(1.0f), premult);
  Expr w2 = detail::mix(s, c2[3], Expr(1.0f), premult);
  Expr w3 = detail::mix(s, c3[3], Expr(1.0f), premult);

  RGBA out;
  for (int k = 0; k < 3; ++k) {
    Expr sum_rgb = s.add(s.add(s.add(s.mul(c0[k], w0), s.mul(c1[k], w1)),
                               s.mul(c2[k], w2)),
                         s.mul(c3[k], w3));
    out[k] = s.mul(0.25f, sum_rgb);
  }
  Expr sum_a = s.add(s.add(s.add(c0[3], c1[3]), c2[3]), c3[3]);
  out[3] = s.mul(0.25f, sum_a);
  return detail::finish(s, out);
}

// Basic.frag: Default direct tap OR DEF_CATMULL_ROM 9-tap bicubic filter.
inline Result basic(BasicMode mode,
                    const Sampler &s_texture,
                    UVExpr v_texcoordOut,
                    Expr u_Width = Expr(1.0f),
                    Expr u_Height = Expr(1.0f)) {
  detail::validate(mode);
  uv_remap::detail::types(v_texcoordOut);
  uv_remap::detail::f32_type(u_Width);
  uv_remap::detail::f32_type(u_Height);

  detail::Stage s;
  UVExpr uv = s.inputs(v_texcoordOut);
  if (mode == BasicMode::Default) {
    return detail::finish(s, detail::sample(s, s_texture, uv, 0xfu));
  }

  UVExpr tex_size{s.let(u_Width), s.let(u_Height)};
  std::array<std::array<Expr, 3>, 2> pos, weight;
  for (int k = 0; k < 2; ++k) {
    Expr samplePos = s.mul(uv[k], tex_size[k]);
    Expr texPos1 = s.add(s.let(Halide::floor(s.sub(samplePos, 0.5f))), 0.5f);
    Expr f = s.sub(samplePos, texPos1);
    Expr w0 = s.mul(f, s.add(-0.5f, s.mul(f, s.sub(1.0f, s.mul(0.5f, f)))));
    Expr w1 = s.add(1.0f, s.mul(s.mul(f, f), s.add(-2.5f, s.mul(1.5f, f))));
    Expr w2 = s.mul(f, s.add(0.5f, s.mul(f, s.sub(2.0f, s.mul(1.5f, f)))));
    Expr w3 = s.mul(s.mul(f, f), s.add(-0.5f, s.mul(0.5f, f)));
    Expr w12 = s.add(w1, w2);
    Expr offset12 = s.div(w2, w12);
    Expr texPos0 = s.div(s.sub(texPos1, 1.0f), tex_size[k]);
    Expr texPos3 = s.div(s.add(texPos1, 2.0f), tex_size[k]);
    Expr texPos12 = s.div(s.add(texPos1, offset12), tex_size[k]);
    pos[k] = {texPos0, texPos12, texPos3};
    weight[k] = {w0, w12, w3};
  }
  RGBA result{Expr(0.0f), Expr(0.0f), Expr(0.0f), Expr(0.0f)};
  for (int y = 0; y < 3; ++y) {
    for (int x = 0; x < 3; ++x) {
      RGBA t = detail::sample(s, s_texture, {pos[0][x], pos[1][y]}, 0xfu);
      for (int c = 0; c < 4; ++c) {
        result[c] = s.add(result[c], s.mul(s.mul(t[c], weight[0][x]), weight[1][y]));
      }
    }
  }
  return detail::finish(s, result);
}

// Fisheye.frag:
// Exact #define PI 3.1415926f, aspect-ratio compensation (first block: >1 y/=, <1 x*=;
// second block: >1 y/=, <1 x/=), radial tan distortion, pow/smoothstep mix,
// [0, 1] out-of-bounds alpha=0 override when value*p > 0.0001f, and aa edge vignette.
inline Result fisheye(const Sampler &s_texture,
                      UVExpr v_texcoord,
                      Expr R,
                      Expr value,
                      Expr p,
                      Expr distortion,
                      Expr circleSize,
                      Expr texW,
                      Expr texH) {
  uv_remap::detail::types(v_texcoord);
  uv_remap::detail::f32_type(R);
  uv_remap::detail::f32_type(value);
  uv_remap::detail::f32_type(p);
  uv_remap::detail::f32_type(distortion);
  uv_remap::detail::f32_type(circleSize);
  detail::i32_type(texW);
  detail::i32_type(texH);

  constexpr float kPi = 3.1415926f;

  detail::Stage s;
  UVExpr uv_orig = s.inputs(v_texcoord);
  Expr r_u = s.let(R);
  Expr val = s.let(value);
  Expr pp = s.let(p);
  Expr disto = s.let(distortion);
  Expr cs = s.let(circleSize);
  Expr f_tw = s.let(Halide::cast<float>(texW));
  Expr f_th = s.let(Halide::cast<float>(texH));
  Expr inputRatio = s.div(f_tw, f_th);

  UVExpr uv1 = uv_orig;
  Expr gt1 = (inputRatio > 1.0f);
  Expr lt1 = (inputRatio < 1.0f);
  {
    detail::Stage s_gt;
    Expr y_gt = s_gt.add(s_gt.div(s_gt.sub(uv1[1], 0.5f), inputRatio), 0.5f);
    s.valid = s.valid && Halide::select(gt1, s_gt.seal(s_gt.valid), Halide::cast<bool>(true));
    uv1[1] = s.let(Halide::select(gt1, s_gt.seal(y_gt), uv1[1]));
  }
  {
    detail::Stage s_lt;
    Expr x_lt = s_lt.add(s_lt.mul(s_lt.sub(uv1[0], 0.5f), inputRatio), 0.5f);
    s.valid = s.valid && Halide::select(lt1, s_lt.seal(s_lt.valid), Halide::cast<bool>(true));
    uv1[0] = s.let(Halide::select(lt1, s_lt.seal(x_lt), uv1[0]));
  }

  uv1[0] = s.add(s.div(s.sub(uv1[0], 0.5f), cs), 0.5f);
  uv1[1] = s.add(s.div(s.sub(uv1[1], 0.5f), cs), 0.5f);
  UVExpr uv2 = uv1;

  Expr n = s.mul(r_u, s.sub(1.0f, s.div(pp, 2.0f)));
  Expr dx = s.sub(uv1[0], 0.5f);
  Expr dy = s.sub(uv1[1], 0.5f);
  Expr dist_c = s.let(Halide::sqrt(Halide::max(s.add(s.mul(dx, dx), s.mul(dy, dy)), 0.0f)));
  Expr in_circle = (dist_c <= n);
  {
    detail::Stage s_fe;
    Expr fishEyeRate = s_fe.mul(val, pp);
    Expr rate_active = (fishEyeRate > 0.001f);
    detail::Stage s_tan;
    Expr radius = dist_c;
    Expr power = s_tan.div(s_tan.mul(s_tan.div(kPi, n), fishEyeRate), 10.0f);
    Expr norm_x = s_tan.div(dx, radius);
    Expr norm_y = s_tan.div(dy, radius);
    Expr tan_rp = s_tan.let(Halide::tan(s_tan.mul(radius, power)));
    Expr tan_np = s_tan.let(Halide::tan(s_tan.mul(n, power)));
    Expr fe_x = s_tan.add(s_tan.div(s_tan.mul(s_tan.mul(norm_x, tan_rp), n), tan_np), 0.5f);
    Expr fe_y = s_tan.add(s_tan.div(s_tan.mul(s_tan.mul(norm_y, tan_rp), n), tan_np), 0.5f);

    s_fe.valid = s_fe.valid && Halide::select(rate_active, s_tan.seal(s_tan.valid), Halide::cast<bool>(true));
    Expr out_fe_x = s_fe.let(Halide::select(rate_active, s_tan.seal(fe_x), uv_orig[0]));
    Expr out_fe_y = s_fe.let(Halide::select(rate_active, s_tan.seal(fe_y), uv_orig[1]));

    s.valid = s.valid && Halide::select(in_circle, s_fe.seal(s_fe.valid), Halide::cast<bool>(true));
    uv1[0] = s.let(Halide::select(in_circle, s_fe.seal(out_fe_x), uv1[0]));
    uv1[1] = s.let(Halide::select(in_circle, s_fe.seal(out_fe_y), uv1[1]));
  }

  Expr l_dx = s.sub(uv2[0], 0.5f);
  Expr l_dy = s.sub(uv2[1], 0.5f);
  Expr l = s.let(Halide::sqrt(Halide::max(s.add(s.mul(l_dx, l_dx), s.mul(l_dy, l_dy)), 0.0f)));
  Expr ss_l = detail::smoothstep(s, Expr(0.0f), Expr(1.0f), s.div(l, 0.5f));
  Expr w_dist = detail::pow_pos(s, ss_l, disto);
  uv1[0] = detail::mix(s, uv2[0], uv1[0], w_dist);
  uv1[1] = detail::mix(s, uv2[1], uv1[1], w_dist);

  uv1[0] = s.add(s.mul(s.sub(uv1[0], 0.5f), cs), 0.5f);
  uv1[1] = s.add(s.mul(s.sub(uv1[1], 0.5f), cs), 0.5f);
  {
    detail::Stage s_gt2;
    Expr y_gt = s_gt2.add(s_gt2.mul(s_gt2.sub(uv1[1], 0.5f), inputRatio), 0.5f);
    s.valid = s.valid && Halide::select(gt1, s_gt2.seal(s_gt2.valid), Halide::cast<bool>(true));
    uv1[1] = s.let(Halide::select(gt1, s_gt2.seal(y_gt), uv1[1]));
  }
  {
    detail::Stage s_lt2;
    Expr x_lt = s_lt2.add(s_lt2.div(s_lt2.sub(uv1[0], 0.5f), inputRatio), 0.5f);
    s.valid = s.valid && Halide::select(lt1, s_lt2.seal(s_lt2.valid), Halide::cast<bool>(true));
    uv1[0] = s.let(Halide::select(lt1, s_lt2.seal(x_lt), uv1[0]));
  }

  RGBA cutColor = detail::sample(s, s_texture, uv1, 0xfu);
  RGBA inputColor = detail::sample(s, s_texture, uv_orig, 0xfu);
  Expr use_cut = (s.mul(val, pp) > 0.0001f);
  Expr oob = (uv1[0] < 0.0f) || (uv1[0] > 1.0f) || (uv1[1] < 0.0f) || (uv1[1] > 1.0f);
  Expr cut_a = Halide::select(oob, 0.0f, cutColor[3]);
  RGBA out;
  for (int k = 0; k < 3; ++k)
    out[k] = s.let(Halide::select(use_cut, cutColor[k], inputColor[k]));
  out[3] = s.let(Halide::select(use_cut, cut_a, inputColor[3]));

  Expr edge = s.mul(1.0f, s.sub(1.0f, s.div(pp, 2.0f)));
  Expr k1_val = s.mul(detail::pow_pos(s, Halide::max(s.sub(edge, l), 0.0f), Expr(0.2f)), 1.2f);
  Expr min_dim = s.let(Halide::min(f_tw, f_th));
  Expr aa = s.let(Halide::clamp(s.div(1.5f, s.mul(cs, min_dim)), 0.0f, 0.05f));
  Expr vig_ss = detail::smoothstep(s, s.sub(edge, aa), s.add(edge, aa), l);
  Expr vig_mul = detail::mix(s, Expr(1.0f), k1_val, vig_ss);
  for (int k = 0; k < 3; ++k) out[k] = s.mul(out[k], vig_mul);

  return detail::finish(s, out);
}

// FisheyeReverse.frag:
// Early return when value < 0.001 || dist < 0.0001 || R < 0.0001;
// sb = -1.5f and two cubic Hermite pieces around b.
inline Result fisheye_reverse(const Sampler &s_texture,
                              UVExpr v_texcoord,
                              Expr value,
                              Expr boundary,
                              UVExpr u_center) {
  uv_remap::detail::types(v_texcoord);
  uv_remap::detail::f32_type(value);
  uv_remap::detail::f32_type(boundary);
  uv_remap::detail::types(u_center);

  detail::Stage s;
  UVExpr uv_orig = s.inputs(v_texcoord);
  Expr val = s.let(value);
  Expr bnd = s.let(boundary);
  UVExpr center = s.inputs(u_center);

  Expr dir_x = s.sub(uv_orig[0], center[0]);
  Expr dir_y = s.sub(uv_orig[1], center[1]);
  Expr dist = s.let(Halide::sqrt(Halide::max(s.add(s.mul(dir_x, dir_x), s.mul(dir_y, dir_y)), 0.0f)));
  RGBA srcColor = detail::sample(s, s_texture, uv_orig, 0xfu);

  Expr early1 = (val < 0.001f) || (dist < 0.0001f);
  detail::Stage s_work;
  Expr far_x = s_work.let(Halide::max(center[0], s_work.sub(1.0f, center[0])));
  Expr far_y = s_work.let(Halide::max(center[1], s_work.sub(1.0f, center[1])));
  Expr R = s_work.let(Halide::sqrt(Halide::max(s_work.add(s_work.mul(far_x, far_x), s_work.mul(far_y, far_y)), 0.0f)));
  Expr early2 = (R < 0.0001f);

  detail::Stage s_warp;
  Expr t = s_warp.let(Halide::clamp(s_warp.div(dist, R), 0.0f, 1.0f));
  Expr dmin = s_warp.let(Halide::min(Halide::min(center[0], s_warp.sub(1.0f, center[0])),
                                     Halide::min(center[1], s_warp.sub(1.0f, center[1]))));
  Expr safeMax = s_warp.let(Halide::max(s_warp.sub(s_warp.div(dmin, R), 0.001f), 0.002f));
  Expr b = s_warp.let(Halide::max(s_warp.mul(bnd, safeMax), 0.001f));

  constexpr float sb = -1.5f;
  Expr lo_branch = (t < b);
  detail::Stage s_lo;
  Expr u_lo = s_lo.div(t, b);
  Expr u_lo2 = s_lo.mul(u_lo, u_lo);
  Expr q_lo = s_lo.mul(u_lo2, s_lo.sub(s_lo.mul(2.0f, u_lo), 3.0f));
  Expr p_lo = s_lo.add(q_lo, u_lo);
  Expr f_lo = s_lo.add(s_lo.add(q_lo, 1.0f), s_lo.mul(s_lo.mul(sb, b), p_lo));

  detail::Stage s_hi;
  Expr one_minus_b = s_hi.sub(1.0f, b);
  Expr u_hi = s_hi.div(s_hi.sub(t, b), one_minus_b);
  Expr u_hi2 = s_hi.mul(u_hi, u_hi);
  Expr q_hi = s_hi.mul(u_hi2, s_hi.sub(s_hi.mul(2.0f, u_hi), 3.0f));
  Expr p_hi = s_hi.add(q_hi, u_hi);
  Expr f_hi = s_hi.add(q_hi, s_hi.mul(s_hi.mul(sb, one_minus_b), p_hi));

  s_warp.valid = s_warp.valid && Halide::select(lo_branch, s_lo.seal(s_lo.valid), s_hi.seal(s_hi.valid));
  Expr f = s_warp.let(Halide::select(lo_branch, s_lo.seal(f_lo), s_hi.seal(f_hi)));
  Expr factor = s_warp.add(1.0f, s_warp.mul(val, f));
  UVExpr warp_uv{s_warp.add(s_warp.mul(dir_x, factor), center[0]),
                 s_warp.add(s_warp.mul(dir_y, factor), center[1])};
  RGBA warped = detail::sample(s_warp, s_texture, warp_uv, 0xfu);

  s_work.valid = s_work.valid && Halide::select(early2, Halide::cast<bool>(true), s_warp.seal(s_warp.valid));
  RGBA work_out;
  for (int k = 0; k < 4; ++k)
    work_out[k] = s_work.let(Halide::select(early2, srcColor[k], s_warp.seal(warped[k])));

  s.valid = s.valid && Halide::select(early1, Halide::cast<bool>(true), s_work.seal(s_work.valid));
  RGBA out;
  for (int k = 0; k < 4; ++k)
    out[k] = s.let(Halide::select(early1, srcColor[k], s_work.seal(work_out[k])));
  return detail::finish(s, out);
}
} // namespace pixelmaster::graph::kira_fisheye_consumers
