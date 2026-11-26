#pragma once
#include "uv_remap.h"
#include <array>
#include <stdexcept>

namespace pixelmaster::graph::mask_blend_consumers {
using Halide::Expr;
using RGBA = uv_remap::RGBA;
using UV = uv_remap::UVExpr;
using Sampler = uv_remap::Sampler;

// One host macro per mode; Default is the source #else fallback.
enum class Mode {
  Normal, Multiply, Screen, Darken, Lighten, TextureSoftLight, ColorSoftLight,
  SkyBgReplace, BgReplace, Default
};

// used_uv holds the exact coordinate expression handed to each sampler in call
// order (original, effect, mask, ori); entries past used_count are literal zero.
struct Result {
  RGBA rgba;
  Expr valid;
  std::array<UV, 4> used_uv;
  int used_count;
};

inline void check_valid(bool valid) {
  if (!valid) throw std::domain_error("mask_blend_consumers selected finite F32 domain violation");
}

namespace detail {
using Stage = uv_remap::detail::Stage;

// Texture fetch: the whole RGBA is returned; only components the branch reads
// are let, so an unread channel never affects validity.
inline RGBA fetch(const Sampler &fn, UV at) {
  RGBA c = fn(at[0], at[1]);
  uv_remap::detail::types(c);
  return c;
}
inline RGBA hold(Stage &s, const RGBA &c, int channels = 4) {
  RGBA v{Expr(0.f), Expr(0.f), Expr(0.f), Expr(0.f)};
  for (int k = 0; k < channels; ++k) v[k] = s.let(c[k]);
  return v;
}
inline Expr finite(Stage &s, Expr x) {
  s.valid = s.valid && Halide::is_finite(x);
  return x;
}
// GLSL mix(x, y, a) = x * (1 - a) + y * a.
inline Expr blend(Stage &s, Expr x, Expr y, Expr a) {
  return s.add(s.mul(x, s.sub(1.f, a)), s.mul(y, a));
}
// vec4 softlight composite, shared verbatim by Texture and Color profiles.
inline RGBA soft_light(Stage &s, const RGBA &orig, const RGBA &overlay) {
  RGBA q, out;
  for (int k = 0; k < 4; ++k) q[k] = s.div(orig[k], orig[3]); // undefined at a == 0
  for (int k = 0; k < 4; ++k) {
    Expr inner = s.add(s.mul(overlay[3], q[k]),
                       s.mul(s.mul(2.f, overlay[k]), s.sub(1.f, q[k])));
    Expr first = s.mul(orig[k], inner);
    Expr second = s.mul(overlay[k], s.sub(1.f, orig[3]));
    Expr third = s.mul(orig[k], s.sub(1.f, overlay[3]));
    out[k] = s.add(s.add(first, second), third);
  }
  return out;
}
inline Result finish(Stage &s, const RGBA &out, const std::array<UV, 4> &used, int count) {
  RGBA v;
  for (int k = 0; k < 4; ++k) v[k] = s.seal(out[k]);
  return {v, s.seal(s.valid), used, count};
}
} // namespace detail

// Complete provided-input body of MaskBlendToEffect.frag. Supplied UVs are
// passed to the samplers unchanged; original/mask share the source UV, effect
// uses the background-mask UV. The source has no bounds guard, so UVs are only
// required finite.
inline Result mask_blend(const Sampler &original, const Sampler &effect, const Sampler &mask,
                         const Sampler &ori, UV uv, UV effect_uv,
                         const RGBA &soft_light_base, Expr blend_degree,
                         Expr reverse_alpha, Mode mode) {
  uv_remap::detail::types(uv);
  uv_remap::detail::types(effect_uv);
  uv_remap::detail::types(soft_light_base);
  uv_remap::detail::f32_type(blend_degree);
  if (!reverse_alpha.defined() || reverse_alpha.type() != Halide::Int(32))
    throw std::invalid_argument("mask_blend_consumers reverse flag must be scalar Int32");
  if (!original || !effect || !mask)
    throw std::invalid_argument("mask_blend_consumers requires original, effect and mask samplers");
  if (int(mode) < 0 || int(mode) > int(Mode::Default))
    throw std::invalid_argument("invalid mask_blend_consumers mode");
  const bool needs_ori = mode == Mode::BgReplace;
  if (needs_ori && !ori)
    throw std::invalid_argument("mask_blend_consumers BgReplace requires the ori sampler");

  detail::Stage s;
  for (int k = 0; k < 2; ++k) {
    detail::finite(s, uv[k]);
    detail::finite(s, effect_uv[k]);
  }
  RGBA orig = detail::fetch(original, uv);
  RGBA eff = detail::fetch(effect, effect_uv);
  RGBA msk = detail::fetch(mask, uv);
  RGBA ori_c;
  if (needs_ori) ori_c = detail::fetch(ori, uv);
  const std::array<UV, 4> used{uv, effect_uv, uv,
                               needs_ori ? uv : UV{Expr(0.f), Expr(0.f)}};
  const int used_count = needs_ori ? 4 : 3;

  Expr raw_mask = s.let(msk[0]);
  // u_isReverseAlpha == 1 is an exact integer compare; only one branch is selected.
  Expr m = s.let(Halide::select(reverse_alpha == 1, s.sub(1.f, raw_mask), raw_mask));
  const bool soft = mode == Mode::TextureSoftLight || mode == Mode::ColorSoftLight;
  // u_blendDegree only exists outside the two softlight macros; ColorSoftLight
  // takes u_softLightBase instead.
  // Keep degree out of the outer validity: SkyBg's mask<1 branch and
  // BgReplace's mask==0 branch never read it. Each branch owns its degree let.
  Expr degree = (soft || mode == Mode::SkyBgReplace || mode == Mode::BgReplace)
                    ? Expr() : s.let(blend_degree);

  if (mode == Mode::Normal || mode == Mode::Multiply || mode == Mode::Screen ||
      mode == Mode::Darken || mode == Mode::Lighten) {
    RGBA o = detail::hold(s, orig);
    RGBA e = detail::hold(s, eff, 3);
    Expr a = s.mul(m, degree);
    RGBA out;
    for (int k = 0; k < 3; ++k) {
      Expr base = e[k];
      if (mode == Mode::Multiply) base = s.mul(o[k], e[k]);
      if (mode == Mode::Screen) base = s.sub(1.f, s.mul(s.sub(1.f, e[k]), s.sub(1.f, o[k])));
      if (mode == Mode::Darken) base = s.let(Halide::min(o[k], e[k]));
      if (mode == Mode::Lighten) base = s.let(Halide::max(o[k], e[k]));
      out[k] = detail::blend(s, o[k], base, a);
    }
    out[3] = o[3]; // original alpha is copied unchanged
    return detail::finish(s, out, used, used_count);
  }

  if (soft) {
    RGBA o = detail::hold(s, orig);
    RGBA overlay;
    if (mode == Mode::TextureSoftLight) {
      RGBA e = detail::hold(s, eff);
      Expr deg = s.let(blend_degree); // this macro has its own uniform
      for (int k = 0; k < 4; ++k) overlay[k] = s.mul(s.mul(e[k], m), deg);
    } else {
      RGBA base = detail::hold(s, soft_light_base);
      for (int k = 0; k < 4; ++k) overlay[k] = s.mul(m, base[k]);
    }
    return detail::finish(s, detail::soft_light(s, o, overlay), used, used_count);
  }

  if (mode == Mode::SkyBgReplace) {
    detail::Stage lo, hi;
    RGBA o_lo = detail::hold(lo, orig, 3), e_lo = detail::hold(lo, eff, 3);
    Expr inv = lo.sub(1.f, m);
    RGBA out_lo;
    for (int k = 0; k < 3; ++k)
      out_lo[k] = lo.add(lo.mul(o_lo[k], inv), lo.mul(m, e_lo[k]));
    out_lo[3] = Expr(1.f);
    RGBA o_hi = detail::hold(hi, orig, 3), e_hi = detail::hold(hi, eff, 3);
    Expr deg_hi = hi.let(blend_degree);
    Expr a_hi = hi.mul(m, deg_hi);
    RGBA out_hi;
    for (int k = 0; k < 3; ++k) out_hi[k] = detail::blend(hi, o_hi[k], e_hi[k], a_hi);
    out_hi[3] = Expr(1.f);
    Expr cond = m < 1.f; // strict: exactly 1 takes the else branch
    RGBA out;
    for (int k = 0; k < 4; ++k)
      out[k] = s.let(Halide::select(cond, lo.seal(out_lo[k]), hi.seal(out_hi[k])));
    s.valid = s.valid && Halide::select(cond, lo.seal(lo.valid), hi.seal(hi.valid));
    return detail::finish(s, out, used, used_count);
  }

  if (mode == Mode::BgReplace) {
    RGBA orb = detail::hold(s, ori_c, 3); // ori RGB is read by every branch
    detail::Stage copy, one, many, flag;
    Expr copy_a = copy.let(ori_c[3]);
    // The source only reads effect alpha after the exact mask == 0 branch.
    Expr eff_a = flag.let(eff[3]);
    RGBA e1 = detail::hold(one, eff, 3);
    Expr deg_one = one.let(blend_degree);
    Expr f1 = one.mul(deg_one, eff_a);
    RGBA e2 = detail::hold(many, eff, 3);
    Expr deg_many = many.let(blend_degree);
    Expr f2 = many.mul(many.mul(m, deg_many), eff_a);
    Expr c0 = m == 0.f, c1 = m == 1.f, ea0 = eff_a == 0.f; // exact comparisons
    RGBA out;
    for (int k = 0; k < 3; ++k) {
      Expr mixed_hi = one.seal(detail::blend(one, orb[k], e1[k], f1));
      Expr mixed_lo = many.seal(detail::blend(many, orb[k], e2[k], f2));
      out[k] = s.let(flag.seal(Halide::select(c0, orb[k],
          Halide::select(c1, Halide::select(ea0, orb[k], mixed_hi),
                         Halide::select(ea0, orb[k], mixed_lo)))));
    }
    // mask == 0 writes vec4(ori.rgb, 1.0): a literal 1 alpha that never reads ori
    // alpha. Only the exact effect-alpha == 0 branches copy oriColor including A.
    out[3] = s.let(flag.seal(Halide::select(c0, Expr(1.f),
        Halide::select(ea0, copy.seal(copy_a), Expr(1.f)))));
    Expr v_copy = copy.seal(copy.valid);
    Expr v = Halide::select(ea0, v_copy,
                            Halide::select(c1, one.seal(one.valid), many.seal(many.valid)));
    // effect alpha only enters the domain outside the exact mask == 0 branch
    s.valid = s.valid && Halide::select(c0, Halide::cast<bool>(true), flag.seal(flag.valid && v));
    return detail::finish(s, out, used, used_count);
  }

  RGBA o = detail::hold(s, orig, 3); // documented default: no original alpha read
  Expr a = s.mul(m, degree);
  RGBA out;
  for (int k = 0; k < 3; ++k) out[k] = detail::blend(s, o[k], Expr(k == 0 ? 1.f : 0.f), a);
  out[3] = Expr(1.f);
  return detail::finish(s, out, used, used_count);
}
} // namespace pixelmaster::graph::mask_blend_consumers
