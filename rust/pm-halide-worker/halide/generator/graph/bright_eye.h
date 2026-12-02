#pragma once

#include "Halide.h"

#include <array>
#include <cstdint>
#include <stdexcept>

namespace pixelmaster::graph::bright_eye {

using Halide::Expr;
using RGB = std::array<Expr, 3>;
using RGBA = std::array<Expr, 4>;
using Neighbors = std::array<RGB, 8>;

struct PupilUniforms {
  Expr alpha, white_alpha, other_alpha, highlight_alpha, sat_alpha;
  Expr sharp_alpha, sharp_threshold, sharp_factor;
};

inline Expr mix(Expr a, Expr b, Expr t) { return a * (1.0f - t) + b * t; }

// Radius is a caller-supplied pixel offset; no ROI or scale is inferred.
inline std::array<std::array<Expr, 2>, 8> sharp_coordinates(Expr x, Expr y, Expr dx,
                                                            Expr dy) {
  return {{{x - dx, y},
           {x + dx, y},
           {x, y - dy},
           {x, y + dy},
           {x + dx, y + dy},
           {x - dx, y - dy},
           {x - dx, y + dy},
           {x + dx, y - dy}}};
}

inline RGB sharpen(const RGB &src, const RGB &base, const Neighbors &neighbors,
                   Expr threshold, Expr factor) {
  using namespace Halide;
  RGB result;
  for (int c = 0; c < 3; ++c) {
    Expr blur = 0.25f * src[c];
    for (int k = 0; k < 8; ++k) {
      blur += (k < 4 ? 0.125f : 0.0625f) * neighbors[k][c];
    }
    Expr d = src[c] - blur;
    Expr neg = max(-d - threshold, 0.0f);
    Expr pos = max(d - threshold, 0.0f);
    result[c] = clamp(base[c] + factor * (pos - neg), 0.0f, 1.0f);
  }
  return result;
}

// The caller chooses the original HIGHLIGHT_SCREEN compile variant explicitly.
inline Expr highlight_weight(Expr pupil_r, Expr highlight_r, bool highlight_screen,
                             Expr screen_r) {
  return highlight_screen ? highlight_r * screen_r
                          : Halide::select(pupil_r < 0.5f, 0.0f, highlight_r);
}

inline RGB pupil_before_sat(const RGB &src, const RGB &other_curve,
                            const RGB &highlight_curve, const Neighbors &neighbors,
                            Expr highlight_mask, const PupilUniforms &u) {
  using namespace Halide;
  RGB sharp = sharpen(src, other_curve, neighbors, u.sharp_threshold, u.sharp_factor);
  RGB result;
  for (int c = 0; c < 3; ++c) {
    Expr other = select(u.sharp_alpha > 0.0f,
                        mix(other_curve[c], sharp[c], u.sharp_alpha), other_curve[c]);
    other = select(u.other_alpha > 0.0f, mix(src[c], other, u.other_alpha), src[c]);
    Expr highlight = select(
        highlight_mask > 0.0f && u.highlight_alpha > 0.0f,
        clamp(mix(src[c], highlight_curve[c], u.highlight_alpha), 0.0f, 1.0f), src[c]);
    result[c] = mix(other, highlight, highlight_mask);
  }
  return result;
}

struct AtlasCoordinates {
  std::array<Expr, 2> low, high;
  Expr fraction;
};

// The atlas must be sampled from pupil_before_sat, not the source color.
inline AtlasCoordinates atlas_coordinates(const RGB &color) {
  using namespace Halide;
  Expr blue = color[2] * 63.0f;
  Expr lo = floor(blue), hi = ceil(blue);
  Expr ly = floor(lo / 8.0f), hy = floor(hi / 8.0f);
  Expr lx = lo - ly * 8.0f, hx = hi - hy * 8.0f;
  return {{{lx * 0.125f + 0.0009765625f + (0.125f - 0.001953125f) * color[0],
            ly * 0.125f + 0.0009765625f + (0.125f - 0.001953125f) * color[1]}},
          {{hx * 0.125f + 0.0009765625f + (0.125f - 0.001953125f) * color[0],
            hy * 0.125f + 0.0009765625f + (0.125f - 0.001953125f) * color[1]}},
          blue - lo};
}

inline RGB atlas_finish(const RGB &low_sample, const RGB &high_sample, Expr fraction) {
  using namespace Halide;
  RGB result;
  for (int c = 0; c < 3; ++c) {
    result[c] = clamp(mix(clamp(low_sample[c], 0.0f, 1.0f),
                          clamp(high_sample[c], 0.0f, 1.0f), fraction),
                      0.0f, 1.0f);
  }
  return result;
}

inline RGBA pupil_finish(const RGBA &src, const RGB &white_curve, const RGB &before_sat,
                         const RGB &sampled_sat_lut, Expr eye_r, Expr eye_g, Expr pupil_r,
                         const PupilUniforms &u) {
  using namespace Halide;
  Expr active = pupil_r > 0.0f && (u.other_alpha > 0.0f || u.highlight_alpha > 0.0f);
  RGBA result;
  for (int c = 0; c < 3; ++c) {
    Expr white =
        select(u.white_alpha > 0.0f, mix(src[c], white_curve[c], u.white_alpha), src[c]);
    Expr pupil =
        select(u.sat_alpha > 0.0f, mix(before_sat[c], sampled_sat_lut[c], u.sat_alpha),
               before_sat[c]);
    pupil = select(active, pupil, src[c]);
    Expr combined = mix(white, pupil, pupil_r);
    result[c] = select(eye_r > 0.05f, mix(src[c], combined, u.alpha * eye_g), src[c]);
  }
  result[3] = src[3];
  return result;
}

// Pixel coordinates implement normalized GL linear/clamp after u*width-0.5.
// Source is a zero-based 3D Func; width and height must be positive.
inline Expr sample_linear_clamp(const Halide::Func &source, Expr xx, Expr yy,
                                Expr channel, Expr width, Expr height) {
  using namespace Halide;
  Expr ix = cast<int32_t>(floor(xx)), iy = cast<int32_t>(floor(yy));
  Expr tx = xx - floor(xx), ty = yy - floor(yy);
  auto at = [&](Expr x, Expr y) {
    return cast<float>(source(clamp(x, 0, width - 1), clamp(y, 0, height - 1), channel));
  };
  return lerp(lerp(at(ix, iy), at(ix + 1, iy), tx),
              lerp(at(ix, iy + 1), at(ix + 1, iy + 1), tx), ty);
}

// The caller supplies a zero-based, one-dimensional 256-byte curve (apply checks it).
inline Expr lookup_curve(const Halide::Buffer<uint8_t> &lut, Expr value) {
  using namespace Halide;
  Expr x = value * 256.0f - 0.5f;
  Expr ix = cast<int32_t>(floor(x));
  return lerp(cast<float>(lut(clamp(ix, 0, 255))),
              cast<float>(lut(clamp(ix + 1, 0, 255))), x - floor(x)) /
         255.0f;
}

// WithPupil / WithPupilAndExtraMask arithmetic and explicit linear/clamp samples.
// All image Funcs are zero-based 3D normalized floats; extra_mask is an already
// sampled 2D weight. The caller supplies positive dimensions, ROI/grid/masks,
// LUT bytes and upload state. No original asset or host binding is inferred.
inline Halide::Func apply(const Halide::Func &source, const Halide::Func &eye_mask,
                          const Halide::Func &pupil_mask,
                          const Halide::Func &highlight_mask, const Halide::Func &screen,
                          int width, int height,
                          const Halide::Buffer<uint8_t> &white_curve,
                          const Halide::Buffer<uint8_t> &other_curve,
                          const Halide::Buffer<uint8_t> &highlight_curve,
                          const Halide::Buffer<uint8_t> &saturation,
                          PupilUniforms uniforms, Expr sharp_radius_x,
                          Expr sharp_radius_y, bool screen_enabled,
                          const Halide::Func &extra_mask = Halide::Func()) {
  using namespace Halide;
  if (width <= 0 || height <= 0) {
    throw std::invalid_argument("bright-eye image dimensions must be positive");
  }
  for (const auto *curve : {&white_curve, &other_curve, &highlight_curve}) {
    if (!curve->defined() || curve->dimensions() != 1 || curve->dim(0).min() != 0 ||
        curve->dim(0).extent() != 256) {
      throw std::invalid_argument(
          "bright-eye curves must be zero-based 256-byte buffers");
    }
  }
  if (!saturation.defined() || saturation.dimensions() != 3 ||
      saturation.dim(0).min() != 0 || saturation.dim(1).min() != 0 ||
      saturation.dim(2).min() != 0 || saturation.dim(0).extent() != 512 ||
      saturation.dim(1).extent() != 512 || saturation.dim(2).extent() != 3) {
    throw std::invalid_argument(
        "bright-eye saturation atlas must be zero-based 512x512x3");
  }
  Var x, y, c;
  Expr extra_weight = extra_mask.defined() ? extra_mask(x, y) : Expr(1.0f);
  RGBA rgba;
  RGB src, white, other, highlight;
  for (int k = 0; k < 3; ++k) {
    src[k] = source(x, y, k);
    rgba[k] = src[k];
    white[k] = lookup_curve(white_curve, src[k]);
    other[k] = lookup_curve(other_curve, src[k]);
    highlight[k] = lookup_curve(highlight_curve, src[k]);
  }
  rgba[3] = source(x, y, 3);
  auto coordinates =
      sharp_coordinates(cast<float>(x), cast<float>(y), sharp_radius_x, sharp_radius_y);
  Neighbors neighbors;
  for (int i = 0; i < 8; ++i) {
    for (int k = 0; k < 3; ++k) {
      neighbors[i][k] = sample_linear_clamp(source, coordinates[i][0], coordinates[i][1],
                                            k, width, height);
    }
  }
  Expr pupil = pupil_mask(x, y, 0);
  Expr high = highlight_weight(pupil, highlight_mask(x, y, 0), screen_enabled,
                               screen_enabled ? screen(x, y, 0) : Expr(1.0f));
  RGB before = pupil_before_sat(src, other, highlight, neighbors, high, uniforms);
  auto atlas = atlas_coordinates(before);
  Func atlas_values;
  atlas_values(x, y, c) = saturation(x, y, c);
  RGB low, upper;
  for (int k = 0; k < 3; ++k) {
    low[k] = sample_linear_clamp(atlas_values, atlas.low[0] * 512.0f - 0.5f,
                                 atlas.low[1] * 512.0f - 0.5f, k, 512, 512) /
             255.0f;
    upper[k] = sample_linear_clamp(atlas_values, atlas.high[0] * 512.0f - 0.5f,
                                   atlas.high[1] * 512.0f - 0.5f, k, 512, 512) /
               255.0f;
  }
  RGB sat = atlas_finish(low, upper, atlas.fraction);
  uniforms.alpha = uniforms.alpha * extra_weight;
  RGBA result = pupil_finish(rgba, white, before, sat,
                             select(extra_weight > 0.0f, eye_mask(x, y, 0), 0.0f),
                             eye_mask(x, y, 1), pupil, uniforms);
  Func output;
  output(x, y, c) =
      select(c == 0, result[0], c == 1, result[1], c == 2, result[2], result[3]);
  return output;
}

// Original mode11 byte grayscale; arguments are R/G/B bytes, alpha is excluded.
inline Expr grayscale_u8(Expr red, Expr green, Expr blue) {
  using namespace Halide;
  return cast<uint8_t>((cast<uint32_t>(red) * 9798 + cast<uint32_t>(green) * 19235 +
                        cast<uint32_t>(blue) * 3735 + 16384) >>
                       15);
}

// One synchronous 8-connected dilation clipped by mask, with repeated edges.
// Caller owns the seed, ping-pong buffers, convergence check and schedule.
inline Halide::Func reconstruct8_step(const Halide::Func &mask,
                                      const Halide::Func &current, Expr width,
                                      Expr height) {
  using namespace Halide;
  Var x, y;
  auto at = [&](int dx, int dy) {
    return current(clamp(x + dx, 0, width - 1), clamp(y + dy, 0, height - 1));
  };
  Expr value = at(0, 0);
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      value = max(value, at(dx, dy));
    }
  }
  Func next;
  next(x, y) = min(mask(x, y), value);
  return next;
}

inline Expr highlight_residual(Expr gray, Expr reconstruction, Expr threshold) {
  using namespace Halide;
  return cast<uint8_t>(
      select(cast<int32_t>(gray) - cast<int32_t>(reconstruction) >= threshold, 255, 0));
}

} // namespace pixelmaster::graph::bright_eye
