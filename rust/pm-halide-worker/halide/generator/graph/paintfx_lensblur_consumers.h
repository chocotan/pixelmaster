#pragma once
#include "uv_remap.h"
#include <array>
#include <map>
#include <stdexcept>

// Exact provided-input bodies of glsl/PaintFX/TensorGaussian.frag,
// glsl/PaintFX/USM.frag, glsl/SpecialEffectBlur/Desharpen.frag and
// glsl/LensBlur/LB_HumanParsingMaskBox.frag.
// All samplers, varyings and scalar/vec2 uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::paintfx_lensblur_consumers {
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
    throw std::domain_error("paintfx_lensblur_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

// All four callback components must be scalar F32. Only components the shader
// reads are let, so an unused channel cannot poison validity.
// Coordinates passed to callback are Stage-bound Variables (never sealed).
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing paintfx/lensblur consumer sampler");
  uv = s.inputs(uv);
  RGBA rgba = callback(uv[0], uv[1]);
  uv_remap::detail::types(rgba);
  for (int c = 0; c < 4; ++c)
    if (used & (1u << c)) rgba[c] = s.let(rgba[c]);
  return rgba;
}

inline Result finish(Stage &s, RGBA rgba) {
  for (auto &v : rgba) v = s.seal(v);
  return {rgba, s.seal(s.valid)};
}
} // namespace detail

// TensorGaussian.frag:
// 9x9 Gaussian blur of structure tensor (E, Fenc, G, _), decoding F = t.g*2-1
// and re-encoding avg.g*0.5+0.5, output alpha = 1.0.
inline Result tensor_gaussian(const Sampler &s_texture,
                              UVExpr uv,
                              UVExpr u_texelSize,
                              Expr u_sigma) {
  uv_remap::detail::types(uv);
  uv_remap::detail::types(u_texelSize);
  uv_remap::detail::f32_type(u_sigma);

  detail::Stage s;
  uv = s.inputs(uv);
  UVExpr ts = s.inputs(u_texelSize);
  Expr sigma = s.let(Halide::max(s.let(u_sigma), 0.5f));
  Expr inv2s2 = s.div(1.0f, s.mul(s.mul(2.0f, sigma), sigma));

  RGB acc{Expr(0.0f), Expr(0.0f), Expr(0.0f)};
  Expr wsum = Expr(0.0f);
  for (int j = -4; j <= 4; ++j) {
    for (int i = -4; i <= 4; ++i) {
      float r2 = static_cast<float>(i * i + j * j);
      Expr w = s.let(Halide::exp(s.mul(Expr(-r2), inv2s2)));
      Expr tx = s.add(uv[0], s.mul(Expr(static_cast<float>(i)), ts[0]));
      Expr ty = s.add(uv[1], s.mul(Expr(static_cast<float>(j)), ts[1]));
      RGBA t = detail::sample(s, s_texture, {tx, ty}, 0x7u);
      Expr F = s.sub(s.mul(t[1], 2.0f), 1.0f);
      acc[0] = s.add(acc[0], s.mul(t[0], w));
      acc[1] = s.add(acc[1], s.mul(F, w));
      acc[2] = s.add(acc[2], s.mul(t[2], w));
      wsum = s.add(wsum, w);
    }
  }
  Expr avg_r = s.div(acc[0], wsum);
  Expr avg_g = s.div(acc[1], wsum);
  Expr avg_b = s.div(acc[2], wsum);
  return detail::finish(s, {avg_r, s.add(s.mul(avg_g, 0.5f), 0.5f), avg_b, Expr(1.0f)});
}

// USM.frag:
// Unsharp Mask = clamp(orig + u_amount * (orig - blurred), 0.0, 1.0),
// using s_blurTex when u_useExternalBlur > 0.5 else circular 2D Gaussian up
// to R in [1, 12] (or optional explicit radius <= 12); preserves src.a bit-exactly.
inline Result usm(const Sampler &s_texture,
                  const Sampler &s_blurTex,
                  UVExpr uv,
                  UVExpr u_texelSize,
                  Expr u_radius,
                  Expr u_amount,
                  Expr u_useExternalBlur) {
  if (!s_blurTex) throw std::invalid_argument("missing USM s_blurTex sampler");
  uv_remap::detail::types(uv);
  uv_remap::detail::types(u_texelSize);
  uv_remap::detail::f32_type(u_radius);
  uv_remap::detail::f32_type(u_amount);
  uv_remap::detail::f32_type(u_useExternalBlur);

  detail::Stage s;
  uv = s.inputs(uv);
  RGBA orig = detail::sample(s, s_texture, uv, 0xfu);
  Expr amount = s.let(u_amount);
  Expr use_ext = (s.let(u_useExternalBlur) > 0.5f);

  detail::Stage s_ext;
  RGBA ext_b = detail::sample(s_ext, s_blurTex, uv, 0x7u);

  detail::Stage s_in;
  UVExpr ts = s_in.inputs(u_texelSize);
  Expr rad_f = s_in.let(u_radius);
  Expr rad_clamped = Halide::clamp(s_in.add(rad_f, 0.5f), 0.0f, 13.0f);
  Expr R_expr = Halide::clamp(Halide::cast<int32_t>(Halide::floor(rad_clamped)), 1, 12);
  Expr sigma = Halide::cast<float>(R_expr);
  Expr inv2s2 = s_in.div(1.0f, s_in.mul(s_in.mul(2.0f, sigma), sigma));
  Expr rsq = s_in.mul(sigma, sigma);
  std::map<int, Expr> w_by_r2;
  for (int j = 0; j <= 12; ++j) {
    for (int i = 0; i <= 12; ++i) {
      int r2_i = i * i + j * j;
      if (r2_i > 144 || w_by_r2.count(r2_i)) continue;
      float r2 = static_cast<float>(r2_i);
      w_by_r2[r2_i] = s_in.let(Halide::select(Expr(r2) > rsq, 0.0f, Halide::exp(s_in.mul(Expr(-r2), inv2s2))));
    }
  }

  RGB acc{Expr(0.0f), Expr(0.0f), Expr(0.0f)};
  Expr wsum = Expr(0.0f);
  for (int j = -12; j <= 12; ++j) {
    for (int i = -12; i <= 12; ++i) {
      int r2_i = i * i + j * j;
      if (r2_i > 144) continue;
      Expr active = (Expr(j) >= -R_expr) && (Expr(j) <= R_expr) &&
                    (Expr(i) >= -R_expr) && (Expr(i) <= R_expr) &&
                    (Expr(static_cast<float>(r2_i)) <= rsq);
      Expr w = w_by_r2.at(r2_i);
      Expr tx = Halide::strict_float(uv[0] + Halide::strict_float(Expr(static_cast<float>(i)) * ts[0]));
      Expr ty = Halide::strict_float(uv[1] + Halide::strict_float(Expr(static_cast<float>(j)) * ts[1]));
      RGBA tap = detail::sample(s_in, s_texture, {tx, ty}, 0x0u);
      for (int k = 0; k < 3; ++k) {
        s_in.valid = s_in.valid && (!active || (!Halide::is_nan(tap[k]) && !Halide::is_inf(tap[k])));
        Expr ck = Halide::select(active, tap[k], 0.0f);
        Expr term = Halide::strict_float(ck * Halide::select(active, w, 0.0f));
        acc[k] = Halide::strict_float(acc[k] + term);
      }
      wsum = Halide::strict_float(wsum + Halide::select(active, w, 0.0f));
    }
  }
  s_in.valid = s_in.valid && !Halide::is_nan(wsum) && !Halide::is_inf(wsum);
  for (int k = 0; k < 3; ++k)
    s_in.valid = s_in.valid && !Halide::is_nan(acc[k]) && !Halide::is_inf(acc[k]);
  wsum = s_in.let(wsum);
  RGB in_b{s_in.div(s_in.let(acc[0]), wsum),
           s_in.div(s_in.let(acc[1]), wsum),
           s_in.div(s_in.let(acc[2]), wsum)};
  s.valid = s.valid && Halide::select(use_ext, s_ext.seal(s_ext.valid), s_in.seal(s_in.valid));
  RGBA out;
  for (int k = 0; k < 3; ++k) {
    Expr bk = s.let(Halide::select(use_ext, s_ext.seal(ext_b[k]), s_in.seal(in_b[k])));
    Expr res = s.add(orig[k], s.mul(amount, s.sub(orig[k], bk)));
    out[k] = s.let(Halide::clamp(res, 0.0f, 1.0f));
  }
  out[3] = orig[3];
  return detail::finish(s, out);
}

// Desharpen.frag:
// Single-pass dual-Gaussian blur (sigma = R, sigma2 = R * sqrt(2)), R in [1, 8],
// desh = 2*blur1 - blur2, result = mix(orig, desh, u_amount), preserving src.a bit-exactly.
inline Result desharpen(const Sampler &s_texture,
                        UVExpr uv,
                        UVExpr u_texelSize,
                        Expr u_radius,
                        Expr u_amount) {
  uv_remap::detail::types(uv);
  uv_remap::detail::types(u_texelSize);
  uv_remap::detail::f32_type(u_radius);
  uv_remap::detail::f32_type(u_amount);

  detail::Stage s;
  uv = s.inputs(uv);
  UVExpr ts = s.inputs(u_texelSize);
  Expr rad_f = s.let(u_radius);
  Expr amt = s.let(u_amount);
  Expr rad_clamped = Halide::clamp(s.add(rad_f, 0.5f), 0.0f, 9.0f);
  Expr R_expr = Halide::clamp(Halide::cast<int32_t>(Halide::floor(rad_clamped)), 1, 8);
  Expr sigma1 = Halide::cast<float>(R_expr);
  Expr sigma2 = s.mul(sigma1, 1.41421356f);
  Expr inv2s1 = s.div(1.0f, s.mul(s.mul(2.0f, sigma1), sigma1));
  Expr inv2s2 = s.div(1.0f, s.mul(s.mul(2.0f, sigma2), sigma2));
  Expr r1sq = s.mul(sigma1, sigma1);
  Expr r2sq = s.mul(2.0f, r1sq);

  std::map<int, std::pair<Expr, Expr>> w_by_r2;
  for (int j = 0; j <= 12; ++j) {
    for (int i = 0; i <= 12; ++i) {
      int r2_i = i * i + j * j;
      if (r2_i > 128 || w_by_r2.count(r2_i)) continue;
      float r2 = static_cast<float>(r2_i);
      Expr w1 = s.let(Halide::select(Expr(r2) > r1sq, 0.0f, Halide::exp(s.mul(Expr(-r2), inv2s1))));
      Expr w2 = s.let(Halide::select(Expr(r2) > r2sq, 0.0f, Halide::exp(s.mul(Expr(-r2), inv2s2))));
      w_by_r2.emplace(r2_i, std::make_pair(w1, w2));
    }
  }

  RGB sum1{Expr(0.0f), Expr(0.0f), Expr(0.0f)};
  RGB sum2{Expr(0.0f), Expr(0.0f), Expr(0.0f)};
  Expr w1sum = Expr(0.0f);
  Expr w2sum = Expr(0.0f);
  for (int j = -12; j <= 12; ++j) {
    for (int i = -12; i <= 12; ++i) {
      int r2_i = i * i + j * j;
      if (r2_i > 128) continue;
      auto [w1, w2] = w_by_r2.at(r2_i);
      Expr active = (Halide::strict_float(w1 + w2) != 0.0f);
      Expr tx = Halide::strict_float(uv[0] + Halide::strict_float(Expr(static_cast<float>(i)) * ts[0]));
      Expr ty = Halide::strict_float(uv[1] + Halide::strict_float(Expr(static_cast<float>(j)) * ts[1]));
      RGBA tap = detail::sample(s, s_texture, {tx, ty}, 0x0u);
      for (int k = 0; k < 3; ++k) {
        s.valid = s.valid && (!active || (!Halide::is_nan(tap[k]) && !Halide::is_inf(tap[k])));
        Expr ck = Halide::select(active, tap[k], 0.0f);
        sum1[k] = Halide::strict_float(sum1[k] + Halide::strict_float(ck * w1));
        sum2[k] = Halide::strict_float(sum2[k] + Halide::strict_float(ck * w2));
      }
      w1sum = Halide::strict_float(w1sum + w1);
      w2sum = Halide::strict_float(w2sum + w2);
    }
  }
  s.valid = s.valid && !Halide::is_nan(w1sum) && !Halide::is_inf(w1sum) &&
            !Halide::is_nan(w2sum) && !Halide::is_inf(w2sum);
  for (int k = 0; k < 3; ++k) {
    s.valid = s.valid && !Halide::is_nan(sum1[k]) && !Halide::is_inf(sum1[k]) &&
              !Halide::is_nan(sum2[k]) && !Halide::is_inf(sum2[k]);
  }
  w1sum = s.let(w1sum);
  w2sum = s.let(w2sum);
  RGBA orig = detail::sample(s, s_texture, uv, 0xfu);
  Expr omt = s.sub(1.0f, amt);
  RGBA out;
  for (int k = 0; k < 3; ++k) {
    Expr b1 = s.div(s.let(sum1[k]), w1sum);
    Expr b2 = s.div(s.let(sum2[k]), w2sum);
    Expr desh = s.sub(s.mul(2.0f, b1), b2);
    out[k] = s.add(s.mul(orig[k], omt), s.mul(desh, amt));
  }
  out[3] = orig[3];
  return detail::finish(s, out);
}

// LB_HumanParsingMaskBox.frag:
// Box filter over s_mask_tex.r with radius = s_radius_image_tex(uv_out).b,
// step = img_size (texel step in source), bounded by max_radius in [0, 8].
inline Result lb_human_parsing_mask_box(const Sampler &s_radius_image_tex,
                                          const Sampler &s_mask_tex,
                                          UVExpr uv_out,
                                          UVExpr uv_src,
                                          UVExpr img_size,
                                          int max_radius = 4) {
  if (max_radius < 0 || max_radius > 8)
    throw std::invalid_argument("lb_human_parsing_mask_box requires max_radius in [0, 8]");
  uv_remap::detail::types(uv_out);
  uv_remap::detail::types(uv_src);
  uv_remap::detail::types(img_size);

  detail::Stage s;
  uv_out = s.inputs(uv_out);
  uv_src = s.inputs(uv_src);
  UVExpr step = s.inputs(img_size);
  Expr radius = detail::sample(s, s_radius_image_tex, uv_out, 0x4u)[2];
  (void)detail::sample(s, s_mask_tex, uv_src, 0x1u); // cur_mask in source
  s.valid = s.valid && (radius <= Expr(static_cast<float>(max_radius)));

  Expr sum_mask = Expr(0.0f);
  for (int ky = 0; ky <= 2 * max_radius; ++ky) {
    Expr ly = s.add(s.let(-radius), Expr(static_cast<float>(ky)));
    Expr ay = (ly <= radius);
    for (int kx = 0; kx <= 2 * max_radius; ++kx) {
      Expr lx = s.add(s.let(-radius), Expr(static_cast<float>(kx)));
      Expr active = ay && (lx <= radius);
      Expr tx = s.add(uv_src[0], s.mul(lx, step[0]));
      Expr ty = s.add(uv_src[1], s.mul(ly, step[1]));
      RGBA tap = detail::sample(s, s_mask_tex, {tx, ty}, 0x0u);
      Expr m = s.let(Halide::select(active, tap[0], 0.0f));
      sum_mask = s.add(sum_mask, m);
    }
  }
  Expr lens = s.add(s.mul(radius, 2.0f), 1.0f);
  Expr avg = s.div(sum_mask, s.mul(lens, lens));
  return detail::finish(s, {avg, avg, avg, Expr(1.0f)});
}
} // namespace pixelmaster::graph::paintfx_lensblur_consumers
