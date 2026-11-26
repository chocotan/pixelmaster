#pragma once
#include "uv_remap.h"
#include <array>
#include <stdexcept>

// Exact provided-input bodies of:
//   - glsl/LensBlur/LB_PyMask.frag
//   - glsl/LensBlur/LB_UpSampleBlend.frag
// Plus clean semantic Halide consumers for the two unambiguous type-mismatch raw rejections:
//   - glsl/glsl/PixCook/BgReflection.frag
//       Raw source defect (line 25 & 41): `vec4 maskAlpha = texture2D(...).r;` and
//       `float * vec4` product. Implemented here with scalar `.r` maskAlpha.
//   - glsl/Light/GlowBlendRibbon.frag
//       Raw source defect (line 40): `vec3 glowColor = texture2D(s_ribbon, ...);`
//       assigning vec4 to vec3. Implemented here with `.rgb` ribbon sample.
// Note: glsl/LensBlur/LB_PySum.frag (`vec4 * vec2` ambiguity on line 24) is quarantined.
// All samplers, varyings and uniforms are caller-supplied.
namespace pixelmaster::graph::lensblur_py_blend_consumers {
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
        "lensblur_py_blend_consumers selected arithmetic is outside its finite F32 source domain");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

inline void check_f32_4(const Vec4 &v) { uv_remap::detail::types(v); }

// Pass Stage-bound Variables directly (never s.seal(uv[k])) to keep Let DAGs linear.
inline RGBA sample(Stage &s, const Sampler &callback, UVExpr uv, unsigned used) {
  if (!callback)
    throw std::invalid_argument("missing lensblur_py_blend sampler");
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

inline Expr pow_pos(Stage &s, Expr base, Expr exp) {
  Expr b = s.let(base);
  Expr e = s.let(exp);
  s.valid = s.valid && (b >= 0.0f) && ((b > 0.0f) || (e > 0.0f));
  Expr safe_b = Halide::select(b > 0.0f, b, 1.0f);
  Expr p = Halide::select(b > 0.0f, Halide::pow(safe_b, e),
                          Halide::select(e > 0.0f, 0.0f, 1.0f));
  return s.let(p);
}
} // namespace detail

// -----------------------------------------------------------------------------
// glsl/LensBlur/LB_PyMask.frag
// -----------------------------------------------------------------------------
inline Result lb_py_mask(const Sampler &s_radius_tex,
                         UVExpr uv_src,
                         Vec4 focal_range) {
  if (!s_radius_tex)
    throw std::invalid_argument("missing LB_PyMask sampler");
  uv_remap::detail::types(uv_src);
  detail::check_f32_4(focal_range);
  (void)focal_range; // dead-written to mask before final gl_FragColor = vec4(-radius, 0.0, 0.0, 1.0)

  detail::Stage s;
  uv_src = s.inputs(uv_src);
  RGBA rtex = detail::sample(s, s_radius_tex, uv_src, 0x6u);
  Expr degree = rtex[1];
  Expr radius = rtex[2];
  radius = s.let(Halide::select(degree < 0.0f, s.sub(0.0f, radius), radius));
  Expr neg_radius = s.sub(0.0f, radius);
  return detail::finish(s, {neg_radius, Expr(0.0f), Expr(0.0f), Expr(1.0f)});
}

// -----------------------------------------------------------------------------
// glsl/LensBlur/LB_UpSampleBlend.frag
// -----------------------------------------------------------------------------
inline Result lb_up_sample_blend(const Sampler &s_small_tex,
                                 const Sampler &s_big_tex,
                                 UVExpr uv_out,
                                 Expr show_alpha) {
  if (!s_small_tex || !s_big_tex)
    throw std::invalid_argument("missing LB_UpSampleBlend sampler");
  uv_remap::detail::types(uv_out);
  uv_remap::detail::f32_type(show_alpha);
  (void)s_big_tex;  // dead after line 31 gl_FragColor = vec4(small_rgba.rgb, 1.0) overwrite
  (void)show_alpha; // dead after line 31 overwrite

  detail::Stage s;
  uv_out = s.inputs(uv_out);
  RGBA small_rgba = detail::sample(s, s_small_tex, uv_out, 0x7u);
  return detail::finish(s, {small_rgba[0], small_rgba[1], small_rgba[2], Expr(1.0f)});
}

// -----------------------------------------------------------------------------
// glsl/glsl/PixCook/BgReflection.frag (clean scalar-.r maskAlpha variant)
// -----------------------------------------------------------------------------
inline Result bg_reflection(const Sampler &reflectionMaskTexture,
                            const Sampler &reflectionTexture,
                            UVExpr uv_src,
                            Expr beginY,
                            Expr endY,
                            Expr alpha,
                            Expr graduality) {
  if (!reflectionMaskTexture || !reflectionTexture)
    throw std::invalid_argument("missing BgReflection sampler");
  uv_remap::detail::types(uv_src);
  uv_remap::detail::f32_type(beginY);
  uv_remap::detail::f32_type(endY);
  uv_remap::detail::f32_type(alpha);
  uv_remap::detail::f32_type(graduality);

  detail::Stage s;
  uv_src = s.inputs(uv_src);
  beginY = s.let(beginY);
  endY = s.let(endY);
  alpha = s.let(alpha);
  graduality = s.let(graduality);

  Expr maskAlpha = detail::sample(s, reflectionMaskTexture, uv_src, 0x1u)[0];
  RGBA reflection = detail::sample(s, reflectionTexture, uv_src, 0xFu);

  Expr has_grad = (graduality > 0.0f);
  detail::Stage sg;
  Expr span = sg.let(Halide::max(1e-5f, sg.sub(endY, beginY)));
  Expr transYNorm = sg.let(Halide::clamp(sg.div(sg.sub(uv_src[1], beginY), span), 0.0f, 1.0f));
  Expr filpY = sg.add(sg.mul(transYNorm, 0.5f), 0.25f);
  Expr halfY = sg.sub(1.0f, sg.mul(graduality, 0.8f));
  Expr denom = sg.let(Halide::max(1e-5f, halfY));
  Expr ratio = sg.div(filpY, denom);
  Expr expv = sg.div(1.0f, 2.2f);
  Expr curve = sg.let(Halide::min(1.0f, detail::pow_pos(sg, ratio, expv)));
  Expr gradientRatio = detail::mix_f(sg, graduality, Expr(1.0f), curve);
  Expr g_out = sg.mul(sg.sub(1.0f, gradientRatio), 4.0f);

  s.valid = s.valid && Halide::select(has_grad, sg.seal(sg.valid), Halide::cast<bool>(true));
  Expr gradAlpha = s.let(Halide::select(has_grad, sg.seal(g_out), 1.0f));
  Expr cg = s.let(Halide::clamp(gradAlpha, 0.0f, 1.0f));
  Expr resultAlpha = s.mul(s.mul(s.mul(cg, alpha), maskAlpha), reflection[3]);

  return detail::finish(s, {reflection[0], reflection[1], reflection[2], resultAlpha});
}

// -----------------------------------------------------------------------------
// glsl/Light/GlowBlendRibbon.frag (clean .rgb s_ribbon variant)
// -----------------------------------------------------------------------------
namespace detail {
inline Expr ribbon_hash(Stage &s, UVExpr p_in) {
  UVExpr p{fract_f(s, s.mul(p_in[0], 123.34f)),
           fract_f(s, s.mul(p_in[1], 345.45f))};
  Expr d = s.add(s.mul(p[0], s.add(p[0], 34.345f)), s.mul(p[1], s.add(p[1], 34.345f)));
  UVExpr p2{s.add(p[0], d), s.add(p[1], d)};
  return fract_f(s, s.mul(p2[0], p2[1]));
}

inline Expr rand_tri(Stage &s, UVExpr p) {
  Expr r = ribbon_hash(s, p);
  return s.sub(s.let(Halide::floor(s.mul(r, 3.0f))), 1.0f);
}

inline Expr blend_soft_light_f(Stage &s, Expr base, Expr blend) {
  Expr lo = s.mul(s.mul(2.0f, base), blend);
  Expr hi = s.sub(1.0f, s.mul(s.mul(2.0f, s.sub(1.0f, base)), s.sub(1.0f, blend)));
  return s.let(Halide::select(base < 0.5f, lo, hi));
}
} // namespace detail

inline Result glow_blend_ribbon(const Sampler &s_texture,
                                const Sampler &s_glowtexture,
                                const Sampler &s_ribbon,
                                UVExpr uv,
                                Expr u_ribbon_position) {
  if (!s_texture || !s_glowtexture || !s_ribbon)
    throw std::invalid_argument("missing GlowBlendRibbon sampler");
  uv_remap::detail::types(uv);
  uv_remap::detail::f32_type(u_ribbon_position);

  detail::Stage s;
  uv = s.inputs(uv);
  u_ribbon_position = s.let(u_ribbon_position);

  RGBA src_color = detail::sample(s, s_texture, uv, 0xFu);
  RGBA glowColor = detail::sample(s, s_ribbon, {u_ribbon_position, Expr(0.5f)}, 0x7u);
  Expr v1 = s.div(detail::rand_tri(s, uv), 255.0f);
  Expr v2 = s.div(detail::rand_tri(s, uv), 255.0f);
  Expr v3 = s.div(detail::rand_tri(s, uv), 255.0f);
  RGBA glow_color = detail::sample(s, s_glowtexture, uv, 0x7u);
  Vec3 g{s.add(glow_color[0], v1), s.add(glow_color[1], v2), s.add(glow_color[2], v3)};
  Vec3 blended;
  for (int c = 0; c < 3; ++c) {
    Expr tinted = detail::blend_soft_light_f(s, g[c], glowColor[c]);
    Expr gc = detail::mix_f(s, g[c], tinted, Expr(1.0f));
    Expr gb = s.sub(s.add(src_color[c], gc), s.mul(src_color[c], gc));
    blended[c] = s.let(Halide::clamp(gb, 0.0f, 1.0f));
  }
  return detail::finish(s, {blended[0], blended[1], blended[2], src_color[3]});
}
} // namespace pixelmaster::graph::lensblur_py_blend_consumers
