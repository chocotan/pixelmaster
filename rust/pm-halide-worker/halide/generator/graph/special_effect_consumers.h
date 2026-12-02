#pragma once
#include "uv_remap.h"
#include <stdexcept>

// Exact provided-input bodies of glsl/SpecialEffect/RowShift.frag,
// glsl/SpecialEffect/GlitchBlockDisplace.frag,
// glsl/SpecialEffectBlur/Pixelated.frag and
// glsl/SpecialEffectBlur/MoveAndBlur.frag.
// All samplers, varyings and scalar/vec2/int uniforms are caller-supplied.
// No producer, model, geometry or native binding is inferred.
namespace pixelmaster::graph::special_effect_consumers {
using Halide::Expr;
using uv_remap::RGBA;
using uv_remap::UVExpr;
using uv_remap::Sampler;

// Read `valid` on the host after device completion. The source fragments have
// no discard and no device-side requirement.
struct Result { RGBA rgba; Expr valid; };

inline void check_valid(bool valid) {
  if (!valid)
    throw std::domain_error("special_effect_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

// All four callback components must be scalar F32. Pass Stage-bound Variables
// uv[0], uv[1] directly to avoid exponential Let-tree duplication.
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback) throw std::invalid_argument("missing special effect consumer sampler");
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

inline Expr mod2(Stage &s, Expr x) {
  Expr half_floor = s.let(Halide::floor(s.mul(x, 0.5f)));
  return s.sub(x, s.mul(2.0f, half_floor));
}

inline Expr fract(Stage &s, Expr x) {
  return s.sub(x, s.let(Halide::floor(x)));
}

inline Result finish(Stage &s, RGBA rgba) {
  for (auto &v : rgba) v = s.seal(v);
  return {rgba, s.seal(s.valid)};
}
} // namespace detail

// RowShift.frag:
// float row = floor(uv.y * u_height);
// float isOdd = mod(row, 2.0);
// vec4 mask_color = texture2D(s_mask, v_texcoord);
// float maskVal = clamp(mask_color.r + mask_color.g + mask_color.b + mask_color.a, 0.0, 1.0);
// float factor = mix(1.0, u_fade, maskVal);
// float offset = mix(-u_shift, u_shift, isOdd) * factor;
// uv.x = clamp(uv.x + offset, 0.0, 1.0);
// gl_FragColor = texture2D(s_texture, uv);
inline Result row_shift(const Sampler &s_texture,
                        const Sampler &s_mask,
                        UVExpr v_texcoord,
                        Expr u_shift,
                        Expr u_height,
                        Expr u_fade) {
  uv_remap::detail::types(v_texcoord);
  uv_remap::detail::f32_type(u_shift);
  uv_remap::detail::f32_type(u_height);
  uv_remap::detail::f32_type(u_fade);

  detail::Stage s;
  UVExpr uv = s.inputs(v_texcoord);
  Expr shift = s.let(u_shift);
  Expr height = s.let(u_height);
  Expr fade = s.let(u_fade);

  Expr row = s.let(Halide::floor(s.mul(uv[1], height)));
  Expr is_odd = detail::mod2(s, row);

  RGBA mask_color = detail::sample(s, s_mask, uv, 0xfu);
  Expr mask_sum = s.add(s.add(s.add(mask_color[0], mask_color[1]), mask_color[2]), mask_color[3]);
  Expr mask_val = s.let(Halide::clamp(mask_sum, 0.0f, 1.0f));
  Expr factor = detail::mix(s, Expr(1.0f), fade, mask_val);

  Expr neg_shift = s.let(-shift);
  Expr offset = s.mul(detail::mix(s, neg_shift, shift, is_odd), factor);
  Expr uv_x = s.let(Halide::clamp(s.add(uv[0], offset), 0.0f, 1.0f));
  return detail::finish(s, detail::sample(s, s_texture, {uv_x, uv[1]}, 0xfu));
}

// GlitchBlockDisplace.frag:
// texture2Dmirror: uv = mod(uv, 2.0); uv = mix(uv, 2.0 - uv, step(1.0, uv)); sample(fract(uv)).
// overColor(base, src): src + base * (1.0 - src.a).
// Restores base.a = baseAlpha after conditional over composite.
inline Result glitch_block_displace(const Sampler &s_texture,
                                    const Sampler &s_soft_mask,
                                    UVExpr v_texcoord,
                                    Expr u_degree,
                                    Expr u_displace_strength) {
  uv_remap::detail::types(v_texcoord);
  uv_remap::detail::f32_type(u_degree);
  uv_remap::detail::f32_type(u_displace_strength);

  detail::Stage s;
  UVExpr uv = s.inputs(v_texcoord);
  Expr degree = s.let(u_degree);
  Expr strength = s.let(u_displace_strength);

  RGBA base = detail::sample(s, s_texture, uv, 0xfu);
  Expr base_alpha = base[3];
  RGBA soft_mask = detail::sample(s, s_soft_mask, uv, 0x1u);
  Expr mask_alpha = s.mul(soft_mask[0], degree);

  Expr active = (mask_alpha > 0.001f);
  detail::Stage s_act;
  Expr disp = s_act.mul(mask_alpha, strength);
  UVExpr muv{s_act.add(uv[0], s_act.mul(0.5f, disp)),
             s_act.add(uv[1], s_act.mul(-0.4f, disp))};
  UVExpr frac_uv;
  for (int k = 0; k < 2; ++k) {
    Expr m = detail::mod2(s_act, muv[k]);
    Expr stp = Halide::select(m < 1.0f, 0.0f, 1.0f);
    Expr mir = detail::mix(s_act, m, s_act.sub(2.0f, m), stp);
    frac_uv[k] = detail::fract(s_act, mir);
  }
  RGBA src2 = detail::sample(s_act, s_texture, frac_uv, 0xfu);
  Expr oma = s_act.sub(1.0f, src2[3]);
  std::array<Expr, 3> over_rgb;
  for (int k = 0; k < 3; ++k)
    over_rgb[k] = s_act.add(src2[k], s_act.mul(base[k], oma));

  s.valid = s.valid && Halide::select(active, s_act.seal(s_act.valid), Halide::cast<bool>(true));
  RGBA out;
  for (int k = 0; k < 3; ++k)
    out[k] = s.let(Halide::select(active, s_act.seal(over_rgb[k]), base[k]));
  out[3] = base_alpha;
  return detail::finish(s, out);
}

// Pixelated.frag:
// vec2 blockUV = (floor(v_texcoord * u_blocksize) + 0.5) / u_blocksize;
// gl_FragColor = texture2D(s_texture, blockUV);
// Requires u_blocksize != 0 in valid domain.
inline Result pixelated(const Sampler &s_texture,
                        UVExpr v_texcoord,
                        Expr u_blocksize) {
  uv_remap::detail::types(v_texcoord);
  uv_remap::detail::f32_type(u_blocksize);

  detail::Stage s;
  UVExpr uv = s.inputs(v_texcoord);
  Expr bs = s.let(u_blocksize);
  UVExpr block_uv{
      s.div(s.add(s.let(Halide::floor(s.mul(uv[0], bs))), 0.5f), bs),
      s.div(s.add(s.let(Halide::floor(s.mul(uv[1], bs))), 0.5f), bs)};
  return detail::finish(s, detail::sample(s, s_texture, block_uv, 0xfu));
}

// MoveAndBlur.frag:
// Exact loop i=0..num_samples-1 with totalWeight += 4.0 * sampleWeight as in original source,
// gray = acc.r * 0.2989 + acc.g * 0.5870 + acc.b * 0.1140,
// gl_FragColor = mix(acc, vec4(gray / totalWeight, ..., 1.0), u_alpha).
// Accepts int num_samples in [1, 16], throwing std::invalid_argument if out of range.
inline Result move_and_blur(const Sampler &s_texture,
                            UVExpr v_texcoord,
                            Expr blurAmount,
                            UVExpr motionVector,
                            Expr u_alpha,
                            int num_samples) {
  if (num_samples < 1 || num_samples > 16)
    throw std::invalid_argument("MoveAndBlur num_samples must be in [1, 16]");
  if (!s_texture) throw std::invalid_argument("missing MoveAndBlur sampler");
  uv_remap::detail::types(v_texcoord);
  uv_remap::detail::f32_type(blurAmount);
  uv_remap::detail::types(motionVector);
  uv_remap::detail::f32_type(u_alpha);

  detail::Stage s;
  UVExpr uv = s.inputs(v_texcoord);
  Expr ba = s.let(blurAmount);
  UVExpr mv = s.inputs(motionVector);
  Expr alpha = s.let(u_alpha);

  Expr total_weight = Expr(0.0f);
  RGBA acc{Expr(0.0f), Expr(0.0f), Expr(0.0f), Expr(0.0f)};
  Expr n_f = Expr(float(num_samples));
  Expr base_x = s.mul(mv[0], ba);
  Expr base_y = s.mul(mv[1], ba);

  for (int i = 0; i < num_samples; ++i) {
    Expr sample_weight = s.div(1.0f, n_f);
    Expr ratio = s.div(Expr(float(i)), n_f);
    Expr step_x = s.mul(s.mul(ratio, mv[0]), 0.01f);
    Expr step_y = s.mul(s.mul(ratio, mv[1]), 0.01f);
    UVExpr off1{s.add(base_x, step_x), s.add(base_y, step_y)};
    UVExpr off2{s.sub(base_x, step_x), s.sub(base_y, step_y)};

    RGBA c1 = detail::sample(s, s_texture, {s.add(uv[0], off1[0]), s.add(uv[1], off1[1])}, 0xfu);
    for (int k = 0; k < 4; ++k) acc[k] = s.add(acc[k], s.mul(c1[k], sample_weight));

    RGBA c2 = detail::sample(s, s_texture, {s.add(uv[0], off2[0]), s.add(uv[1], off2[1])}, 0xfu);
    for (int k = 0; k < 4; ++k) acc[k] = s.add(acc[k], s.mul(c2[k], sample_weight));

    total_weight = s.add(total_weight, s.mul(4.0f, sample_weight));
  }

  Expr gray = s.add(s.add(s.mul(acc[0], 0.2989f), s.mul(acc[1], 0.5870f)), s.mul(acc[2], 0.1140f));
  Expr gray_norm = s.div(gray, total_weight);
  RGBA out;
  for (int k = 0; k < 3; ++k)
    out[k] = detail::mix(s, acc[k], gray_norm, alpha);
  out[3] = detail::mix(s, acc[3], Expr(1.0f), alpha);
  return detail::finish(s, out);
}
} // namespace pixelmaster::graph::special_effect_consumers
