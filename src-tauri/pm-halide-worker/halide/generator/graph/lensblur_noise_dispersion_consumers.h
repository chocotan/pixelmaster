#pragma once
#include "uv_remap.h"
#include <array>
#include <stdexcept>

// Exact provided-input bodies of glsl/LensBlur/LB_LF_Noise.frag (commented-out
// body math; raw GLSL source fails compile/link due to missing main),
// glsl/LensBlur/LB_MaxRadius.frag, glsl/LensBlur/LB_LayerSum.frag and
// glsl/Fisheye/CircleDispersion.frag (all 29 #ifdef blend modes + #else).
// All samplers, varyings and scalar/vec uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::lensblur_noise_dispersion_consumers {
using Halide::Expr;
using RGB = std::array<Expr, 3>;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;

enum class BlendMode {
  Normal, Darken, Multiply, ColorBurn, LinearBurn, Lighten, Screen,
  ColorDodge, LinearDodge, Add, Overlay, SoftLight, HardLight,
  VividLight, LinearLight, PinLight, HardMix, Difference, Exclusion,
  Subtract, Hue, Saturation, Color, Luminosity, Average, Negation,
  HardReflect, HardGlow, HardPhoenix, Default
};

// Read `valid` on the host after device completion. The source fragments have
// no discard and no device-side requirement.
struct Result { RGBA rgba; Expr valid; };

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error("lensblur_noise_dispersion_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

// All four callback components must be scalar F32. Only components the shader
// reads are let, so an unused channel cannot poison validity.
// Coordinates passed to callback are Stage-bound Variables (never sealed).
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing lensblur/dispersion consumer sampler");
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

inline RGB rgb_to_hcv(Stage &s, const RGB &rgb) {
  constexpr float eps = 1e-7f;
  Expr gb_lt = (rgb[1] < rgb[2]);
  Expr p0 = s.let(Halide::select(gb_lt, rgb[2], rgb[1]));
  Expr p1 = s.let(Halide::select(gb_lt, rgb[1], rgb[2]));
  Expr p2 = s.let(Halide::select(gb_lt, -1.0f, 0.0f));
  Expr p3 = s.let(Halide::select(gb_lt, 2.0f / 3.0f, -1.0f / 3.0f));
  Expr r_lt = (rgb[0] < p0);
  Expr q0 = s.let(Halide::select(r_lt, p0, rgb[0]));
  Expr q1 = p1;
  Expr q2 = s.let(Halide::select(r_lt, p3, p2));
  Expr q3 = s.let(Halide::select(r_lt, rgb[0], p0));
  Expr c = s.sub(q0, s.let(Halide::min(q3, q1)));
  Expr h = s.let(Halide::abs(s.add(s.div(s.sub(q3, q1), s.add(s.mul(6.0f, c), eps)), q2)));
  return {h, c, q0};
}

inline RGB rgb_to_hsl(Stage &s, const RGB &rgb) {
  constexpr float eps = 1e-7f;
  RGB hcv = rgb_to_hcv(s, rgb);
  Expr lum = s.sub(hcv[2], s.mul(hcv[1], 0.5f));
  Expr sat = s.div(hcv[1], s.add(s.sub(1.0f, s.let(Halide::abs(s.sub(s.mul(2.0f, lum), 1.0f)))), eps));
  return {hcv[0], sat, lum};
}

inline RGB hsl_to_rgb(Stage &s, const RGB &hsl) {
  Expr x = s.mul(6.0f, hsl[0]);
  Expr r0 = s.let(Halide::clamp(s.sub(s.let(Halide::abs(s.sub(x, 3.0f))), 1.0f), 0.0f, 1.0f));
  Expr g0 = s.let(Halide::clamp(s.sub(2.0f, s.let(Halide::abs(s.sub(x, 2.0f)))), 0.0f, 1.0f));
  Expr b0 = s.let(Halide::clamp(s.sub(2.0f, s.let(Halide::abs(s.sub(x, 4.0f)))), 0.0f, 1.0f));
  Expr c = s.mul(s.sub(1.0f, s.let(Halide::abs(s.sub(s.mul(2.0f, hsl[2]), 1.0f)))), hsl[1]);
  return {
      s.add(s.mul(s.sub(r0, 0.5f), c), hsl[2]),
      s.add(s.mul(s.sub(g0, 0.5f), c), hsl[2]),
      s.add(s.mul(s.sub(b0, 0.5f), c), hsl[2])};
}

inline Expr blend_color_dodge_f(Stage &s, Expr base, Expr blend) {
  Expr is1 = (blend == 1.0f);
  Stage s_div;
  Expr d = s_div.let(Halide::min(s_div.div(base, s_div.sub(1.0f, blend)), 1.0f));
  s.valid = s.valid && Halide::select(is1, Halide::cast<bool>(true), s_div.seal(s_div.valid));
  return s.let(Halide::select(is1, blend, s_div.seal(d)));
}

inline Expr blend_color_burn_f(Stage &s, Expr base, Expr blend) {
  Expr is0 = (blend == 0.0f);
  Stage s_div;
  Expr d = s_div.let(Halide::max(s_div.sub(1.0f, s_div.div(s_div.sub(1.0f, base), blend)), 0.0f));
  s.valid = s.valid && Halide::select(is0, Halide::cast<bool>(true), s_div.seal(s_div.valid));
  return s.let(Halide::select(is0, blend, s_div.seal(d)));
}

inline Expr blend_vivid_light_f(Stage &s, Expr base, Expr blend) {
  Expr lt = (blend < 0.5f);
  Stage s_lo; Expr lo = blend_color_burn_f(s_lo, base, s_lo.mul(2.0f, blend));
  Stage s_hi; Expr hi = blend_color_dodge_f(s_hi, base, s_hi.mul(2.0f, s_hi.sub(blend, 0.5f)));
  s.valid = s.valid && Halide::select(lt, s_lo.seal(s_lo.valid), s_hi.seal(s_hi.valid));
  return s.let(Halide::select(lt, s_lo.seal(lo), s_hi.seal(hi)));
}

inline Expr blend_reflect_f(Stage &s, Expr base, Expr blend) {
  Expr is1 = (blend == 1.0f);
  Stage s_div;
  Expr d = s_div.let(Halide::min(s_div.div(s_div.mul(base, base), s_div.sub(1.0f, blend)), 1.0f));
  s.valid = s.valid && Halide::select(is1, Halide::cast<bool>(true), s_div.seal(s_div.valid));
  return s.let(Halide::select(is1, blend, s_div.seal(d)));
}

inline Expr blend_channel(Stage &s, Expr base, Expr blend, BlendMode mode) {
  switch (mode) {
    case BlendMode::Normal:
    case BlendMode::Default:
      return blend;
    case BlendMode::Darken:
      return s.let(Halide::min(blend, base));
    case BlendMode::Multiply:
      return s.mul(base, blend);
    case BlendMode::ColorBurn:
      return blend_color_burn_f(s, base, blend);
    case BlendMode::LinearBurn:
    case BlendMode::Subtract:
      return s.let(Halide::max(s.sub(s.add(base, blend), 1.0f), 0.0f));
    case BlendMode::Lighten:
      return s.let(Halide::max(blend, base));
    case BlendMode::Screen:
      return s.sub(1.0f, s.mul(s.sub(1.0f, base), s.sub(1.0f, blend)));
    case BlendMode::ColorDodge:
      return blend_color_dodge_f(s, base, blend);
    case BlendMode::LinearDodge:
    case BlendMode::Add:
      return s.let(Halide::min(s.add(base, blend), 1.0f));
    case BlendMode::Overlay: {
      Expr lo = s.mul(s.mul(2.0f, base), blend);
      Expr hi = s.sub(1.0f, s.mul(s.mul(2.0f, s.sub(1.0f, base)), s.sub(1.0f, blend)));
      return s.let(Halide::select(base < 0.5f, lo, hi));
    }
    case BlendMode::SoftLight: {
      Expr lt = (blend < 0.5f);
      Expr t1 = s.mul(s.mul(2.0f, base), blend);
      Expr t2 = s.mul(s.mul(base, base), s.sub(1.0f, s.mul(2.0f, blend)));
      Expr lo = s.add(t1, t2);
      Stage s_hi;
      s_hi.valid = s_hi.valid && (base >= 0.0f);
      Expr sb = s_hi.let(Halide::sqrt(Halide::max(base, 0.0f)));
      Expr h1 = s_hi.mul(sb, s_hi.sub(s_hi.mul(2.0f, blend), 1.0f));
      Expr h2 = s_hi.mul(s_hi.mul(2.0f, base), s_hi.sub(1.0f, blend));
      Expr hi = s_hi.add(h1, h2);
      s.valid = s.valid && Halide::select(lt, Halide::cast<bool>(true), s_hi.seal(s_hi.valid));
      return s.let(Halide::select(lt, lo, s_hi.seal(hi)));
    }
    case BlendMode::HardLight: {
      Expr lo = s.mul(s.mul(2.0f, blend), base);
      Expr hi = s.sub(1.0f, s.mul(s.mul(2.0f, s.sub(1.0f, blend)), s.sub(1.0f, base)));
      return s.let(Halide::select(blend < 0.5f, lo, hi));
    }
    case BlendMode::VividLight:
      return blend_vivid_light_f(s, base, blend);
    case BlendMode::LinearLight: {
      Expr lo = s.let(Halide::max(s.sub(s.add(base, s.mul(2.0f, blend)), 1.0f), 0.0f));
      Expr hi = s.let(Halide::min(s.add(base, s.mul(2.0f, s.sub(blend, 0.5f))), 1.0f));
      return s.let(Halide::select(blend < 0.5f, lo, hi));
    }
    case BlendMode::PinLight: {
      Expr lo = s.let(Halide::min(s.mul(2.0f, blend), base));
      Expr hi = s.let(Halide::max(s.mul(2.0f, s.sub(blend, 0.5f)), base));
      return s.let(Halide::select(blend < 0.5f, lo, hi));
    }
    case BlendMode::HardMix:
      return s.let(Halide::select(blend_vivid_light_f(s, base, blend) < 0.5f, 0.0f, 1.0f));
    case BlendMode::Difference:
      return s.let(Halide::abs(s.sub(base, blend)));
    case BlendMode::Exclusion:
      return s.sub(s.add(base, blend), s.mul(s.mul(2.0f, base), blend));
    case BlendMode::Average:
      return s.div(s.add(base, blend), 2.0f);
    case BlendMode::Negation:
      return s.sub(1.0f, s.let(Halide::abs(s.sub(s.sub(1.0f, base), blend))));
    case BlendMode::HardReflect:
      return blend_reflect_f(s, base, blend);
    case BlendMode::HardGlow:
      return blend_reflect_f(s, blend, base);
    case BlendMode::HardPhoenix:
      return s.add(s.sub(s.let(Halide::min(base, blend)), s.let(Halide::max(base, blend))), 1.0f);
    default:
      throw std::invalid_argument("unexpected scalar BlendMode");
  }
}

inline Result finish(Stage &s, RGBA rgba) {
  for (auto &v : rgba) v = s.seal(v);
  return {rgba, s.seal(s.valid)};
}
} // namespace detail

// LB_LF_Noise.frag (raw file in pixcake_2.zip is fully //-commented out and
// fails raw GL compilation due to missing main(); this implements its commented-out
// body math faithfully):
// depth = s_depth_tex(uv_out).r; new_color = s_color_tex(vec2(depth, 0.5)).rgb;
// if (focal_val.r > 0.5):
//   white_alpha = smoothstep(focal_min - focal_offset, focal_min, depth) *
//                 smoothstep(focal_max + focal_offset, focal_max, depth);
//   new_color = mix(new_color, vec3(1.0), white_alpha);
// gl_FragColor = vec4(mix(rgba.rgb, new_color, blend_alpha), rgba.a);
inline Result lb_lf_noise(const Sampler &s_texture,
                          const Sampler &s_depth_tex,
                          const Sampler &s_color_tex,
                          UVExpr uv_out,
                          UVExpr uv_src,
                          Expr blend_alpha,
                          RGBA focal_val) {
  if (!s_depth_tex || !s_color_tex)
    throw std::invalid_argument("missing LB_LF_Noise sampler");
  uv_remap::detail::types(uv_out);
  uv_remap::detail::types(uv_src);
  uv_remap::detail::f32_type(blend_alpha);
  uv_remap::detail::types(focal_val);

  detail::Stage s;
  RGBA rgba = detail::sample(s, s_texture, uv_src, 0xfu);
  Expr depth = detail::sample(s, s_depth_tex, uv_out, 0x1u)[0];
  RGBA ncol = detail::sample(s, s_color_tex, {depth, Expr(0.5f)}, 0x7u);
  Expr ba = s.let(blend_alpha);
  Expr show = s.let(focal_val[0]);
  Expr fmin = s.let(focal_val[1]);
  Expr fmax = s.let(focal_val[2]);
  Expr foff = s.let(focal_val[3]);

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

  RGBA out;
  for (int k = 0; k < 3; ++k) {
    Expr nc = s.let(Halide::select(in_focus, s_if.seal(focus_c[k]), ncol[k]));
    out[k] = detail::mix_f32(s, rgba[k], nc, ba);
  }
  out[3] = rgba[3];
  return detail::finish(s, out);
}

// LB_MaxRadius.frag:
// Neighborhood search over [-search_radius, search_radius]^2 (search_radius in [0, 8]),
// tracking max_radius, min_degree, max_degree where dis <= radius_q,
// outputting vec4(max_radius, min_degree, max(0.0, max_degree - min_degree), degree_p).
inline Result lb_max_radius(const Sampler &s_radius_image_tex,
                            UVExpr uv_src,
                            RGBA img_size,
                            int search_radius) {
  if (search_radius < 0 || search_radius > 8)
    throw std::invalid_argument("lb_max_radius requires search_radius in [0, 8]");
  uv_remap::detail::types(uv_src);
  uv_remap::detail::types(img_size);

  detail::Stage s;
  uv_src = s.inputs(uv_src);
  Expr iw = s.let(img_size[0]);
  Expr ih = s.let(img_size[1]);
  Expr degree_p = detail::sample(s, s_radius_image_tex, uv_src, 0x2u)[1];

  Expr max_radius = Expr(0.0f);
  Expr min_degree = degree_p;
  Expr max_degree = degree_p;
  for (int ly_i = -search_radius; ly_i <= search_radius; ++ly_i) {
    for (int lx_i = -search_radius; lx_i <= search_radius; ++lx_i) {
      float lx = static_cast<float>(lx_i);
      float ly = static_cast<float>(ly_i);
      Expr tx = s.add(uv_src[0], s.div(Expr(lx), iw));
      Expr ty = s.add(uv_src[1], s.div(Expr(ly), ih));
      RGBA q = detail::sample(s, s_radius_image_tex, {tx, ty}, 0xau);
      Expr dq = q[1], rq = q[3];
      Expr dis = s.let(Halide::sqrt(s.add(s.mul(Expr(lx), Expr(lx)), s.mul(Expr(ly), Expr(ly)))));
      Expr cond = (dis <= rq);
      max_radius = s.let(Halide::select(cond && (max_radius < rq), rq, max_radius));
      min_degree = s.let(Halide::select(cond && (dq < min_degree), dq, min_degree));
      max_degree = s.let(Halide::select(cond && (max_degree < dq), dq, max_degree));
    }
  }
  Expr degree_range = s.let(Halide::max(0.0f, s.sub(max_degree, min_degree)));
  return detail::finish(s, {max_radius, min_degree, degree_range, degree_p});
}

// LB_LayerSum.frag:
// Box-averaged mask blend alpha = min(sum_mask / ((2*sr+1)^2), 1.0) over
// sr = int(s_radius_tex(uv_out).b) bounded by max_radius in [0, 8],
// outputting mix(rgba2, rgba1, alpha).
inline Result lb_layer_sum(const Sampler &s_pre_sum_tex,
                           const Sampler &s_new_tex,
                           const Sampler &s_mask_tex,
                           const Sampler &s_radius_tex,
                           UVExpr uv_out,
                           UVExpr uv_src,
                           UVExpr img_size,
                           int max_radius = 4) {
  if (max_radius < 0 || max_radius > 8)
    throw std::invalid_argument("lb_layer_sum requires max_radius in [0, 8]");
  if (!s_pre_sum_tex || !s_new_tex || !s_mask_tex || !s_radius_tex)
    throw std::invalid_argument("missing LB_LayerSum sampler");
  uv_remap::detail::types(uv_out);
  uv_remap::detail::types(uv_src);
  uv_remap::detail::types(img_size);

  detail::Stage s;
  uv_out = s.inputs(uv_out);
  uv_src = s.inputs(uv_src);
  UVExpr sz = s.inputs(img_size);
  RGBA rgba1 = detail::sample(s, s_pre_sum_tex, uv_src, 0xfu);
  RGBA rgba2 = detail::sample(s, s_new_tex, uv_src, 0xfu);
  Expr radius = detail::sample(s, s_radius_tex, uv_out, 0x4u)[2];
  Expr rad_floor = Halide::floor(radius);
  s.valid = s.valid && (radius >= 0.0f) && (rad_floor <= Expr(static_cast<float>(max_radius)));
  Expr sr = Halide::clamp(Halide::cast<int32_t>(rad_floor), 0, max_radius);

  Expr sum_mask = Expr(0.0f);
  for (int ly = -max_radius; ly <= max_radius; ++ly) {
    for (int lx = -max_radius; lx <= max_radius; ++lx) {
      Expr active = (Expr(ly) >= -sr) && (Expr(ly) <= sr) && (Expr(lx) >= -sr) && (Expr(lx) <= sr);
      Expr tx = s.add(uv_out[0], s.div(Expr(static_cast<float>(lx)), sz[0]));
      Expr ty = s.add(uv_out[1], s.div(Expr(static_cast<float>(ly)), sz[1]));
      RGBA tap = detail::sample(s, s_mask_tex, {tx, ty}, 0x0u);
      sum_mask = s.add(sum_mask, s.let(Halide::select(active, tap[0], 0.0f)));
    }
  }
  Expr lens = s.add(s.mul(Halide::cast<float>(sr), 2.0f), 1.0f);
  Expr alpha = s.let(Halide::min(s.div(sum_mask, s.mul(lens, lens)), 1.0f));
  RGBA out;
  for (int k = 0; k < 4; ++k)
    out[k] = detail::mix_f32(s, rgba2[k], rgba1[k], alpha);
  return detail::finish(s, out);
}

// CircleDispersion.frag:
// Scales sucaiUV around (0.5, 0.5) by 1/circleSize, blends baseColor and
// sucaiColor using one of the 30 compile-time BlendMode branches, mixes by
// sucaiCol.a, and preserves s_texture(v_texcoord).a bit-exactly.
inline Result circle_dispersion(const Sampler &s_texture,
                                const Sampler &sucaiTexture,
                                UVExpr uv,
                                UVExpr sucaiUV,
                                Expr circleSize,
                                BlendMode mode) {
  if (mode < BlendMode::Normal || mode > BlendMode::Default)
    throw std::invalid_argument("invalid CircleDispersion BlendMode");
  if (!sucaiTexture)
    throw std::invalid_argument("missing CircleDispersion sucaiTexture sampler");
  uv_remap::detail::types(uv);
  uv_remap::detail::types(sucaiUV);
  uv_remap::detail::f32_type(circleSize);

  detail::Stage s;
  sucaiUV = s.inputs(sucaiUV);
  Expr csize = s.let(circleSize);
  RGBA result_col = detail::sample(s, s_texture, uv, 0xfu);
  UVExpr new_sucai_uv{
      s.add(s.div(s.sub(sucaiUV[0], 0.5f), csize), 0.5f),
      s.add(s.div(s.sub(sucaiUV[1], 0.5f), csize), 0.5f)};
  RGBA sucai_col = detail::sample(s, sucaiTexture, new_sucai_uv, 0xfu);

  RGB base{result_col[0], result_col[1], result_col[2]};
  RGB blend{sucai_col[0], sucai_col[1], sucai_col[2]};
  RGB ref;
  if (mode == BlendMode::Hue) {
    RGB bh = detail::rgb_to_hsl(s, base);
    RGB sh = detail::rgb_to_hsl(s, blend);
    ref = detail::hsl_to_rgb(s, {sh[0], bh[1], bh[2]});
  } else if (mode == BlendMode::Saturation) {
    RGB bh = detail::rgb_to_hsl(s, base);
    RGB sh = detail::rgb_to_hsl(s, blend);
    ref = detail::hsl_to_rgb(s, {bh[0], sh[1], bh[2]});
  } else if (mode == BlendMode::Color) {
    RGB sh = detail::rgb_to_hsl(s, blend);
    RGB bh = detail::rgb_to_hsl(s, base);
    ref = detail::hsl_to_rgb(s, {sh[0], sh[1], bh[2]});
  } else if (mode == BlendMode::Luminosity) {
    RGB bh = detail::rgb_to_hsl(s, base);
    RGB sh = detail::rgb_to_hsl(s, blend);
    ref = detail::hsl_to_rgb(s, {bh[0], bh[1], sh[2]});
  } else {
    for (int k = 0; k < 3; ++k)
      ref[k] = detail::blend_channel(s, base[k], blend[k], mode);
  }

  RGBA out;
  for (int k = 0; k < 3; ++k)
    out[k] = detail::mix_f32(s, result_col[k], ref[k], sucai_col[3]);
  out[3] = result_col[3];
  return detail::finish(s, out);
}
} // namespace pixelmaster::graph::lensblur_noise_dispersion_consumers
