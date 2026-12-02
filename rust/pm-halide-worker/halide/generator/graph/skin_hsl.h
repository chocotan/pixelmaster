#pragma once

#include "Halide.h"

#include <array>
#include <stdexcept>

namespace pixelmaster::graph::skin_hsl {

using Halide::Expr;
using Halide::strict_float;
using RGB = std::array<Expr, 3>;
using HueMaxMin = std::array<Expr, 3>;

// Finite scalar F32 on a StrictFloat target; RGB in [0,1], hue in [0,6],
// 0 <= min <= max <= 1. This is hue/max/min, not standard HSL.
inline void require_f32(const std::array<Expr, 3> &values) {
  for (const Expr &v : values)
    if (!v.defined() || v.type() != Halide::Float(32))
      throw std::invalid_argument("skin-hsl requires scalar F32");
}

inline HueMaxMin to_hue_max_min(const RGB &rgb) {
  require_f32(rgb);
  const Expr r = rgb[0], g = rgb[1], b = rgb[2];
  const Expr hi = Halide::max(Halide::max(r, g), b);
  const Expr lo = Halide::min(Halide::min(r, g), b);
  const Expr diff = strict_float(hi - lo);
  // select may evaluate both arms; only the gray dead arm uses this denominator.
  const Expr denom = Halide::select(hi == lo, 1.f, diff);
  const Expr rh = strict_float(strict_float(g - b) / denom);
  const Expr gh = strict_float(strict_float(strict_float(b - r) / denom) + 2.f);
  const Expr bh = strict_float(strict_float(strict_float(r - g) / denom) + 4.f);
  const Expr hue = Halide::select(hi == lo, 0.f, hi == r, rh, hi == g, gh, bh);
  return {Halide::select(hue < 0.f, strict_float(hue + 6.f), hue), hi, lo};
}

inline RGB from_hue_max_min(const HueMaxMin &hmm) {
  require_f32(hmm);
  const Expr h = hmm[0], hi = hmm[1], lo = hmm[2];
  const Expr diff = strict_float(hi - lo);
  const Expr h2 = strict_float(strict_float(h - 2.f) * diff);
  const Expr h4 = strict_float(strict_float(h - 4.f) * diff);
  const Expr h6 = strict_float(strict_float(h - 6.f) * diff);
  const Expr blue = (h >= 3.f) && (h <= 5.f);
  const Expr green = (h >= 1.f) && (h < 3.f);
  const RGB blue_rgb{Halide::select(h <= 4.f, lo, strict_float(lo + h4)),
                     Halide::select(h <= 4.f, strict_float(lo - h4), lo), hi};
  const RGB green_rgb{Halide::select(h <= 2.f, strict_float(lo - h2), lo), hi,
                      Halide::select(h <= 2.f, lo, strict_float(lo + h2))};
  const RGB red_rgb{hi, Halide::select(h > 5.f, lo, strict_float(lo + strict_float(h * diff))),
                    Halide::select(h > 5.f, strict_float(lo - h6), lo)};
  RGB result;
  for (int c = 0; c < 3; ++c)
    result[c] = Halide::select(blue, blue_rgb[c], green, green_rgb[c], red_rgb[c]);
  return result;
}

// Maps are HUE, SATURATION, LIGHTNESS: defined 1D single-output F32 Funcs.
// Caller supplies bins 0..73, finite hue outputs [0,6], sat/light [-1,1],
// finite intermediates and nonzero k in the selected positive-saturation branch.
inline HueMaxMin tune_hue_max_min(const HueMaxMin &hmm,
                                  const std::array<Halide::Func, 3> &maps) {
  require_f32(hmm);
  for (const auto &map : maps)
    if (!map.defined() || map.dimensions() != 1 || map.outputs() != 1 ||
        map.types()[0] != Halide::Float(32))
      throw std::invalid_argument("skin-hsl maps must be defined 1D single-output F32");
  const Expr diff = strict_float(hmm[1] - hmm[2]);
  const Expr hue12 = strict_float(hmm[0] * 12.f);
  // Qualified hue [0,6] gives n [0,72]; expose this bound to Halide.
  const Expr n = Halide::clamp(Halide::cast<int32_t>(hue12), 0, 72);
  const Expr fraction = strict_float(hue12 - Halide::cast<float>(n));
  auto lookup = [&](int m) {
    const Expr a = maps[m](n), b = maps[m](n + 1);
    return strict_float(a + strict_float(fraction * strict_float(b - a)));
  };
  const Expr hue = lookup(0), light = lookup(2), sat = lookup(1);
  const Expr d = strict_float(strict_float(2.f - diff) * diff);
  const Expr biquadratic = strict_float(d * strict_float(2.f - d));
  const Expr weighted_light = strict_float(light * strict_float(
      biquadratic * strict_float(2.f - biquadratic)));
  auto light_step = [&](Expr v) {
    const Expr scale = strict_float(strict_float(strict_float(1.f - v) * weighted_light) + 1.f);
    return strict_float(v * scale);
  };
  const Expr lo = Halide::select(light != 0.f, light_step(light_step(hmm[2])), hmm[2]);
  const Expr hi = Halide::select(light != 0.f, light_step(light_step(hmm[1])), hmm[1]);
  const Expr positive = (diff != 0.f) && (sat > 0.f);
  const Expr satur = strict_float(strict_float(hi - lo) / Halide::select(positive, hi, 1.f));
  const Expr mult = Halide::min(strict_float(hi * 16.f), 1.f);
  const Expr a = strict_float(strict_float(1.f - lo) * strict_float(sat * 0.83333331f));
  const Expr b = strict_float(a * strict_float(strict_float(2.f - mult) * mult));
  const Expr k = strict_float(1.f - strict_float(b * strict_float(1.f - satur)));
  const Expr positive_lo = strict_float(hi - strict_float(
      strict_float(satur / Halide::select(positive, k, 1.f)) * hi));
  const Expr avg = strict_float(strict_float(lo + hi) * .5f);
  const Expr negative_lo = strict_float(lo + strict_float(strict_float(lo - avg) * sat));
  const Expr negative_hi = strict_float(hi + strict_float(strict_float(hi - avg) * sat));
  return {Halide::select(diff != 0.f, hue, hmm[0]),
          Halide::select(diff != 0.f, Halide::select(sat > 0.f, hi, negative_hi), hmm[1]),
          Halide::select(diff != 0.f, Halide::select(sat > 0.f, positive_lo, negative_lo), hmm[2])};
}

} // namespace pixelmaster::graph::skin_hsl
