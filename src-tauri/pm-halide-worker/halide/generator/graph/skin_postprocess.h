#pragma once
#include <Halide.h>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pixelmaster::graph::skin_postprocess {
using Halide::Expr;
using RGBA = std::array<Expr, 4>;
using RGB = std::array<Expr, 3>;

// Fields mirror the used uniforms; every field is scalar F32.
struct FillLight {
  Expr blendDegree = 1.f, diffAVG = 0.f, diffSD = 0.f, pointDiff = 0.f;
};
struct SoftLight {
  Expr blendDegree = 1.f, softlight_alpha = 1.f;
};
struct Spotless {
  Expr dist_factor = 1.f, dist_threshold = 0.f, degree = 1.f;
  Expr dark_diff_min_threshold = 0.f, dark_diff_max_threshold = 1.f;
  Expr white_diff_factor = 1.f;
};

namespace detail {

inline void require(const Expr &x) {
  if (!x.defined() || x.type() != Halide::Float(32))
    throw std::invalid_argument("skin_postprocess requires scalar F32");
}
template<std::size_t N> inline void require(const std::array<Expr, N> &a) {
  for (const auto &x : a) require(x);
}
inline void require(const FillLight &p) {
  require(p.blendDegree); require(p.diffAVG); require(p.diffSD); require(p.pointDiff);
}
inline void require(const SoftLight &p) { require(p.blendDegree); require(p.softlight_alpha); }
inline void require(const Spotless &p) {
  require(p.dist_factor); require(p.dist_threshold); require(p.degree);
  require(p.dark_diff_min_threshold); require(p.dark_diff_max_threshold);
  require(p.white_diff_factor);
}

// Shares F32 intermediates as Lets so each output is a DAG, not a tree.
struct Stage {
  std::vector<std::pair<std::string, Expr>> lets;
  Expr operator()(Expr e) {
    require(e);
    const auto name = Halide::Internal::unique_name("skin_f32");
    lets.emplace_back(name, Halide::strict_float(e));
    return Halide::Internal::Variable::make(Halide::Float(32), name);
  }
  template<class Fn> Expr sample(Fn &fn, Expr x, float y, int c) {
    Expr v = fn(x, Expr(y), c);
    require(v);
    return (*this)(v);
  }
  RGBA finish(const RGB &v, Expr alpha) {
    require(alpha);
    RGBA out;
    for (int c = 0; c < 3; ++c) {
      out[c] = v[c];
      for (auto i = lets.rbegin(); i != lets.rend(); ++i)
        out[c] = Halide::Internal::Let::make(i->first, i->second, out[c]);
    }
    out[3] = alpha;
    return out;
  }
};

inline RGB rgb(const RGBA &s) { return {s[0], s[1], s[2]}; }
inline Expr mix(Expr a, Expr b, Expr t) { return a * (1.f - t) + b * t; }
inline RGB mix(Stage &s, const RGB &a, const RGB &b, Expr t) {
  RGB out;
  for (int c = 0; c < 3; ++c) out[c] = s(mix(a[c], b[c], t));
  return out;
}
inline RGB choose(Expr condition, const RGB &a, const RGB &b) {
  RGB out;
  for (int c = 0; c < 3; ++c) out[c] = Halide::select(condition, a[c], b[c]);
  return out;
}
inline Expr length3(Stage &s, const RGB &v) {
  return s(Halide::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
}

// rgb2hsv of SpotlessProcessNormal, saturation kept at the source literal 0.0.
// step(edge,x)=x<edge?0:1 and mix=a*(1-t)+b*t are transcribed as arithmetic.
struct HueValue { Expr hue, value; };
inline HueValue hsv_hue_value(Stage &s, const RGB &c) {
  const Expr kx = 0.f, ky = -1.f / 3.f, kz = 2.f / 3.f, kw = -1.f;
  const Expr swap = s(Halide::select(c[1] < c[2], 0.f, 1.f));   // step(c.b, c.g)
  const Expr px = s(mix(c[2], c[1], swap));
  const Expr py = s(mix(c[1], c[2], swap));
  const Expr pz = s(mix(kw, kx, swap));
  const Expr pw = s(mix(kz, ky, swap));
  const Expr swap2 = s(Halide::select(c[0] < px, 0.f, 1.f));   // step(p.x, c.r)
  const Expr qx = s(mix(px, c[0], swap2));
  const Expr qy = py;                                          // mix(p.y, p.y, t)
  const Expr qz = s(mix(pw, pz, swap2));
  const Expr qw = s(mix(c[0], px, swap2));
  const Expr d = s(qx - Halide::min(qw, qy));
  const Expr e = 1.0e-10f;
  const Expr hue = s(Halide::abs(qz + (qw - qy) / (6.f * d + e)));
  return {hue, qx};
}

inline Expr skin_value(Stage &s, const RGB &c) {
  const auto hv = hsv_hue_value(s, c);
  const Expr h = hv.hue, v = hv.value;
  const Expr nonskin = (0.18f <= h && h <= 0.89f) || v <= 0.2f;
  const Expr ramp = s(Halide::select(0.16f < h && h < 0.18f,
      Halide::min(1.f, (0.18f - h) * 50.f),
      Halide::select(0.89f < h && h < 0.91f,
        Halide::min(1.f, 1.f - (0.91f - h) * 50.f),
        Halide::select(0.2f < v && h < 0.3f,
          Halide::min(1.f, 1.f - (0.3f - v) * 10.f), 1.f))));
  return s(Halide::select(nonskin, 0.f, ramp));
}

template<class SkinValue>
RGBA spotless(const RGBA &src, const RGBA &blur, const RGBA &face_mask,
              const Spotless &p, SkinValue skin_value_of) {
  require(src); require(blur); require(face_mask); require(p);
  Stage s;
  const RGB sc = rgb(src), bc = rgb(blur);
  const Expr fm = s(face_mask[0]);
  const Expr sv = s(skin_value_of(s, sc));
  const Expr factor = s(Halide::min(1.f, Halide::max(0.f, s(s(fm * sv) * p.degree))));
  RGB up{}, down{};
  for (int c = 0; c < 3; ++c) {
    up[c] = s(Halide::max(bc[c] - sc[c], 0.f));
    down[c] = s(Halide::max(sc[c] - bc[c], 0.f));
  }
  const Expr dist = s(length3(s, up) * p.dist_factor);
  const Expr inv = s(length3(s, down) * p.dist_factor);
  RGB dark{}, white{};
  for (int c = 0; c < 3; ++c) {
    // GLSL clamp expands to min(max(x, lo), hi); Halide reverses that order.
    dark[c] = s(Halide::min(s(Halide::max(bc[c] - sc[c], p.dark_diff_min_threshold)),
                            p.dark_diff_max_threshold));
    dark[c] = s(Halide::min(s(sc[c] + dark[c]), 1.f));
  }
  const RGB darkres = mix(s, sc, dark, factor);
  for (int c = 0; c < 3; ++c) {
    const Expr diff = s(sc[c] - bc[c]);
    white[c] = s(bc[c] + s(diff * p.white_diff_factor));
  }
  const RGB whiteres = mix(s, sc, white, factor);
  const RGB res = choose(dist > p.dist_threshold, darkres,
    choose(inv > p.dist_threshold, whiteres, sc));
  const RGB out = choose(fm > 0.f, choose(factor > 0.f, res, sc), sc);
  return s.finish(out, src[3]);
}

} // namespace detail

// SkinRetuneBrightness.frag. HaveBrightness/HaveContrast/HaveFaceMask mirror the
// original HAVE_*_VALUE_ONLY / HAVE_BRIGHTNESS_AND_CONTRAST_VALUES /
// HAVE_FACE_PARSING_MASK_TEXTURE compile switches. LUT callbacks receive
// (channel_value, 0.5f, 0) at the original coordinates; both are always
// required, and each is only sampled when its switch is on.
template<bool HaveBrightness, bool HaveContrast, bool HaveFaceMask,
         class Brightness, class Contrast>
RGBA skin_retune_brightness(const RGBA &src, const RGBA &mask,
                            const RGBA &fp_mask, const RGBA &face_mask,
                            Brightness brightness, Contrast contrast) {
  using namespace detail;
  require(src); require(mask); require(fp_mask); require(face_mask);
  (void)brightness; (void)contrast;
  Stage s;
  Expr m = mask[0];
  if (HaveFaceMask) {
    m = s(fp_mask[3] * .39f);
    m = s(m + s(fp_mask[1] * .39f));
    m = s(m + s(fp_mask[2] * .39f));
    m = s(m + s(face_mask[1] * .39f));
    m = s(m + mask[0]);
    m = s(Halide::clamp(m, 0.f, 1.f));
  }
  const RGB sc = rgb(src);
  const Expr w = s(Halide::clamp(1.f - (Halide::max(Halide::max(sc[0], sc[1]), sc[2]) +
      Halide::min(Halide::min(sc[0], sc[1]), sc[2])) * .5f, 0.f, 1.f));
  RGB dst = sc;
  if (HaveBrightness) for (int c = 0; c < 3; ++c) dst[c] = s.sample(brightness, dst[c], .5f, 0);
  if (HaveContrast) for (int c = 0; c < 3; ++c) dst[c] = s.sample(contrast, dst[c], .5f, 0);
  const RGB inner = mix(s, sc, dst, w);
  const RGB outer = mix(s, sc, inner, m);
  return s.finish(choose(m > .001f, outer, sc), src[3]);
}

// AIFillLightPostProcess.frag
inline RGBA ai_fill_light(const RGBA &src, const RGBA &white, const FillLight &p) {
  using namespace detail;
  require(src); require(white); require(p);
  Stage s;
  const Expr intensity = s(Halide::clamp(p.blendDegree, 0.f, 1.f));
  const RGB gains{p.diffAVG, p.diffSD, p.pointDiff};
  RGB value;
  for (int c = 0; c < 3; ++c)
    value[c] = s(src[c] + s((white[c] - src[c]) * s(gains[c] * intensity)));
  for (auto &v : value) v = s(Halide::clamp(v, 0.f, 1.f));
  return s.finish(value, 1.f);
}

// AISoftLightPostProcess.frag
inline RGBA ai_soft_light(const RGBA &orig, const RGBA &soft_float,
                          const RGBA &blur_orig, const RGBA &blur_soft,
                          const SoftLight &p) {
  using namespace detail;
  require(orig); require(soft_float); require(blur_orig); require(blur_soft); require(p);
  Stage s;
  const Expr slider = s(Halide::clamp(p.blendDegree, 0.f, 1.f));
  const Expr sq = s(slider * slider);
  RGB relight{};
  for (int c = 0; c < 3; ++c) {
    const Expr detail = s(s(orig[c] - blur_orig[c]) * p.softlight_alpha);
    const Expr lowfreq = s(mix(blur_orig[c], blur_soft[c], sq));
    relight[c] = s(detail + lowfreq);
  }
  const Expr t = s(Halide::clamp(s(slider - .8f) / .2f, 0.f, 1.f));
  for (int c = 0; c < 3; ++c)
    relight[c] = s(Halide::clamp(mix(relight[c], soft_float[c], t), 0.f, 1.f));
  return s.finish(relight, 1.f);
}

// SpotlessProcessNormal.frag; source sample is caller-resolved (s_texture or
// framebuffer fetch).
inline RGBA spotless_process_normal(const RGBA &src, const RGBA &blur,
                                    const RGBA &face_mask, const Spotless &p) {
  return detail::spotless(src, blur, face_mask, p,
    [](detail::Stage &st, const RGB &c) { return detail::skin_value(st, c); });
}

// SpotlessProcessWithSkinMask.frag
inline RGBA spotless_process_with_skin_mask(const RGBA &src, const RGBA &blur,
                                            const RGBA &face_mask,
                                            const RGBA &skin_mask,
                                            const Spotless &p) {
  detail::require(skin_mask);
  return detail::spotless(src, blur, face_mask, p,
    [&skin_mask](detail::Stage &, const RGB &) { return skin_mask[0]; });
}

} // namespace pixelmaster::graph::skin_postprocess
