#pragma once

#include "Halide.h"
#include "face_highlight.h"

#include <array>
#include <functional>
#include <stdexcept>
#include <string>

namespace pixelmaster::graph::lut_curves {

using Halide::Expr;
using RGB = std::array<Expr, 3>;
using RGBA = std::array<Expr, 4>;

// One host-selected source mask macro per texture. Bits are R,G,B,A so a
// selection adds components in the original source order. Default is the
// original no-macro fallback, which returns mask_color.r.
enum class Mask {
  Default = 0, R = 1, G = 2, B = 4, A = 8,
  RG = 3, RB = 5, RA = 9, GB = 6, GA = 10, BA = 12,
  RGB = 7, RGA = 11, RBA = 13, GBA = 14, RGBA = 15
};

// One original texture2D(...) sample: the returned array is the RGBA texel.
// u and v are passed through unchanged, so callers keep the source UVs:
//   LUT  : vec2(src.<c>, 0.5) from the fragment
//   mask : v_mask_texcoord_out / v_extra_mask_texcoord_out
// Component selection (.r/.g/.b) is performed by this header, as in the source.
using SampleTexture = std::function<RGBA(Expr u, Expr v)>;

// s_lut_texture is shared by all three gray channels; RGB curves use three
// separate LUT textures. The caller owns the texture objects and addressing.
struct Samplers {
  SampleTexture lut;                  // s_lut_texture        (Gray family)
  SampleTexture r_lut, g_lut, b_lut;  // s_r_/s_g_/s_b_lut_texture (RGB family)
  SampleTexture mask;                 // s_mask_texture
  SampleTexture extra_mask;           // s_extra_mask_texture
};

namespace detail {

inline void require_f32(const Expr &value, const char *what) {
  if (!value.defined() || value.type() != Halide::Float(32)) {
    throw std::invalid_argument(std::string("lut_curves ") + what +
                                " must be scalar F32");
  }
}

inline void require_f32(const RGBA &value, const char *what) {
  for (const Expr &e : value) require_f32(e, what);
}

inline RGBA sample(const SampleTexture &texture, const char *what,
                   Expr u, Expr v) {
  if (!texture) {
    throw std::invalid_argument(std::string("lut_curves ") + what +
                                " sampler is required");
  }
  require_f32(u, what);
  require_f32(v, what);
  RGBA texel = texture(u, v);
  require_f32(texel, what);
  return texel;
}

// Original GetMaskWeight / GetExtralMaskWeight bodies. One texture2D call, then
// R,G,B,A order additions. A single channel is returned raw (unclamped); only
// multi-channel sums are clamped to [0,1]. Default selects R.
inline Expr mask_weight(const SampleTexture &texture, const char *what,
                        Mask channels, Expr u, Expr v) {
  const int bits = static_cast<int>(channels);
  if (bits < 0 || bits > 15) {
    throw std::invalid_argument("invalid lut_curves mask flag");
  }
  const RGBA texel = sample(texture, what, u, v);
  const int selected = bits == 0 ? 1 : bits;
  Expr sum;
  int count = 0;
  for (int c = 0; c < 4; ++c) {
    if (selected & (1 << c)) {
      sum = count++ == 0 ? texel[c] : Halide::strict_float(sum + texel[c]);
    }
  }
  return count == 1 ? sum : Halide::strict_float(Halide::clamp(sum, 0.f, 1.f));
}

// LUT_GrayCurve*: one shared LUT, sampled at each channel's own coordinate and
// read from the same component. This is not a grayscale/luminance conversion.
inline RGB gray_curves(const RGBA &src, const Samplers &s) {
  RGB ref;
  for (int c = 0; c < 3; ++c) {
    ref[c] = detail::sample(s.lut, "gray LUT", src[c], 0.5f)[c];
  }
  return ref;
}

// LUT_RGBCurves*: s_r_lut_texture at src.r/.r, s_g_lut_texture at src.g/.g,
// s_b_lut_texture at src.b/.b, in that fixed order.
inline RGB rgb_curves(const RGBA &src, const Samplers &s) {
  const SampleTexture *const lut[3] = {&s.r_lut, &s.g_lut, &s.b_lut};
  RGB ref;
  for (int c = 0; c < 3; ++c) {
    ref[c] = detail::sample(*lut[c], "RGB LUT", src[c], 0.5f)[c];
  }
  return ref;
}

// The clamp/mix/alpha-copy tail is exactly face_highlight::apply_sampled, which
// takes resolved curve samples and multiplies the two supplied weights.
inline RGBA finish(const RGBA &src, const RGB &sampled_curve, Expr weight,
                   Expr extra_weight, Expr alpha) {
  return pixelmaster::graph::face_highlight::apply_sampled(
      src, sampled_curve, weight, extra_weight, alpha);
}

} // namespace detail

// LUT_GrayCurve.frag: res = clamp(src + (lut - src) * u_alpha, 0, 1).
inline RGBA apply_gray(const RGBA &src, const Samplers &s, Expr alpha) {
  detail::require_f32(src, "source");
  detail::require_f32(alpha, "u_alpha");
  return detail::finish(src, detail::gray_curves(src, s), 1.f, 1.f, alpha);
}

// LUT_GrayCurveWithMask.frag: mix(src, res, GetMaskWeight()).
inline RGBA apply_gray_with_mask(const RGBA &src, const Samplers &s, Expr alpha,
                                 Mask mask, Expr mask_u, Expr mask_v) {
  detail::require_f32(src, "source");
  detail::require_f32(alpha, "u_alpha");
  const Expr weight =
      detail::mask_weight(s.mask, "mask", mask, mask_u, mask_v);
  return detail::finish(src, detail::gray_curves(src, s), weight, 1.f, alpha);
}

// LUT_GrayCurveWithTwoMask.frag: mix(src, res, GetMaskWeight() * GetExtralMaskWeight()).
inline RGBA apply_gray_with_two_mask(
    const RGBA &src, const Samplers &s, Expr alpha,
    Mask mask, Expr mask_u, Expr mask_v,
    Mask extra_mask, Expr extra_u, Expr extra_v) {
  detail::require_f32(src, "source");
  detail::require_f32(alpha, "u_alpha");
  const Expr weight =
      detail::mask_weight(s.mask, "mask", mask, mask_u, mask_v);
  const Expr extra =
      detail::mask_weight(s.extra_mask, "extra mask", extra_mask, extra_u, extra_v);
  return detail::finish(src, detail::gray_curves(src, s), weight, extra, alpha);
}

// LUT_RGBCurves.frag: three per-channel curves, no mask.
inline RGBA apply_rgb_curves(const RGBA &src, const Samplers &s, Expr alpha) {
  detail::require_f32(src, "source");
  detail::require_f32(alpha, "u_alpha");
  return detail::finish(src, detail::rgb_curves(src, s), 1.f, 1.f, alpha);
}

// LUT_RGBCurvesWithMask.frag: three curves, one mask.
inline RGBA apply_rgb_curves_with_mask(const RGBA &src, const Samplers &s,
                                       Expr alpha, Mask mask,
                                       Expr mask_u, Expr mask_v) {
  detail::require_f32(src, "source");
  detail::require_f32(alpha, "u_alpha");
  const Expr weight =
      detail::mask_weight(s.mask, "mask", mask, mask_u, mask_v);
  return detail::finish(src, detail::rgb_curves(src, s), weight, 1.f, alpha);
}

// LUT_RGBCurvesWithTwoMask.frag: three curves, primary * extra mask.
inline RGBA apply_rgb_curves_with_two_mask(
    const RGBA &src, const Samplers &s, Expr alpha,
    Mask mask, Expr mask_u, Expr mask_v,
    Mask extra_mask, Expr extra_u, Expr extra_v) {
  detail::require_f32(src, "source");
  detail::require_f32(alpha, "u_alpha");
  const Expr weight =
      detail::mask_weight(s.mask, "mask", mask, mask_u, mask_v);
  const Expr extra =
      detail::mask_weight(s.extra_mask, "extra mask", extra_mask, extra_u, extra_v);
  return detail::finish(src, detail::rgb_curves(src, s), weight, extra, alpha);
}

} // namespace pixelmaster::graph::lut_curves
