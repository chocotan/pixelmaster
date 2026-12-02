#pragma once

#include "Halide.h"

#include <vector>

namespace pixelmaster::graph::hlfreq {

struct Lowpass {
  Halide::Func horizontal, blurred;
};

inline Halide::Expr lowpass_radius(Halide::Expr level, Halide::Expr width,
                                   Halide::Expr height) {
  return Halide::min(level, ((Halide::min(width, height) >> 1) - 1) >> 1);
}

// 0x14232ec10 -> 0x1423336c0/0x142333dc0: triangular weighted sums,
// not median ranks. Both passes store a truncated byte before the next pass.
inline Lowpass triangular_lowpass(const Halide::Func &source,
                                  Halide::Expr width, Halide::Expr height,
                                  Halide::Expr radius) {
  using namespace Halide;
  Var x, y, c;
  RDom tap(-radius, 2 * radius + 1);
  Expr divisor = (radius + 1) * (radius + 1);
  Expr weight = radius + 1 - abs(tap.x);
  Lowpass result;
  result.horizontal(x, y, c) = cast<uint8_t>(
      sum(weight * cast<int32_t>(source(clamp(x + tap.x, 0, width - 1), y, c))) /
      divisor);
  result.blurred(x, y, c) = cast<uint8_t>(
      sum(weight * cast<int32_t>(result.horizontal(
                       x, clamp(y + tap.x, 0, height - 1), c))) / divisor);
  return result;
}

// interpolation=1 at 0x141f3c661/0x141f47820, including the mode3 dispatch
// for exact 2x2 shrinking at 0x141f59580/0x141f59850.
inline Halide::Func resize_u8(const Halide::Func &source,
                                      Halide::Expr source_width,
                                      Halide::Expr source_height,
                                      Halide::Expr width, Halide::Expr height) {
  using namespace Halide;
  auto d = [](double value) { return Internal::make_const(Float(64), value); };
  Var x, y, c;
  Expr px = cast<float>(strict_float((cast<double>(x) + d(0.5)) *
      (cast<double>(source_width) / cast<double>(width)) - d(0.5)));
  Expr py = cast<float>(strict_float((cast<double>(y) + d(0.5)) *
      (cast<double>(source_height) / cast<double>(height)) - d(0.5)));
  Expr ix = cast<int32_t>(floor(px)), iy = cast<int32_t>(floor(py));
  Expr fx = select(ix < 0 || ix >= source_width - 1, 0.0f, px - ix);
  Expr fy = py - iy;
  // shortcut: CVTSS2SI assumes ordinary nearest-even MXCSR, verify the native
  // process floating-point environment before claiming all-runtime equivalence.
  auto coefficient = [](Expr value) {
    return cast<int32_t>(round(strict_float(value * 2048.0f)));
  };
  Expr a0 = coefficient(1.0f - fx), a1 = coefficient(fx);
  Expr b0 = coefficient(1.0f - fy), b1 = coefficient(fy);
  Expr left = clamp(ix, 0, source_width - 1);
  auto horizontal = [&](Expr row) {
    Expr yy = clamp(row, 0, source_height - 1);
    return cast<int32_t>(source(left, yy, c)) * a0 +
           cast<int32_t>(source(min(left + 1, source_width - 1), yy, c)) * a1;
  };
  Expr v0 = ((horizontal(iy) >> 4) * b0) >> 16;
  Expr v1 = ((horizontal(iy + 1) >> 4) * b1) >> 16;
  auto twice_at = [&](int dx, int dy) {
    return cast<int32_t>(source(clamp(2 * x + dx, 0, source_width - 1),
                                clamp(2 * y + dy, 0, source_height - 1), c));
  };
  Expr sum4 = twice_at(0, 0) + twice_at(1, 0) + twice_at(0, 1) + twice_at(1, 1);
  Func resized;
  resized(x, y, c) = cast<uint8_t>(select(
      source_width == 2 * width && source_height == 2 * height,
      (sum4 + 2) >> 2, (v0 + v1 + 2) >> 2));
  return resized;
}

struct SplitLayers {
  Halide::Expr work_width, work_height;
  Halide::Func low, high;
  std::vector<Halide::Func> stages;
};

// GetSplitLayerImage 0x1476115f0 always resizes through even dimensions +2,
// including small images; the requested level is not rescaled with the image.
inline SplitLayers split_layers(const Halide::Func &source, Halide::Expr width,
                                 Halide::Expr height, Halide::Expr level) {
  using namespace Halide;
  auto d = [](double value) { return Internal::make_const(Float(64), value); };
  Expr large = cast<int64_t>(width) * height > 9000000;
  Expr aspect = cast<double>(width) / cast<double>(height);
  Expr h0 = select(large, cast<int32_t>(sqrt(d(9000000.0) / aspect)), height);
  Expr w0 = select(large, cast<int32_t>(cast<double>(h0) * aspect + d(0.5)), width);
  SplitLayers result;
  result.work_width = 2 * (w0 >> 1) + 2;
  result.work_height = 2 * (h0 >> 1) + 2;
  Func work = resize_u8(source, width, height, result.work_width, result.work_height);
  Lowpass filtered = triangular_lowpass(
      work, result.work_width, result.work_height,
      lowpass_radius(level, result.work_width, result.work_height));
  result.low = resize_u8(filtered.blurred, result.work_width, result.work_height,
                         width, height);
  Var x, y, c;
  result.high(x, y, c) = cast<uint8_t>(clamp(cast<int32_t>(
      0.5f * (cast<float>(source(x, y, c)) - cast<float>(result.low(x, y, c))) +
      128.0f), 0, 255));
  result.stages = {work, filtered.horizontal, filtered.blurred, result.low, result.high};
  return result;
}

struct SurfaceBlur {
  Halide::Func histogram, accumulated, blurred;
};

// 0x147616240 and 0x147617490; sigma is a positive native integer parameter.
// shortcut: histogram work is per pixel; use a sliding-window schedule before
// integrating this recovery kernel into full-resolution production rendering.
inline SurfaceBlur surface_blur(const Halide::Func &source, Halide::Expr width,
                                 Halide::Expr height, Halide::Expr radius,
                                 Halide::Expr sigma) {
  using namespace Halide;
  Var x, y, c, value;
  SurfaceBlur result;
  RDom window(-radius, 2 * radius + 1, -radius, 2 * radius + 1);
  Expr neighbor = source(clamp(x + window.x, 0, width - 1),
                         clamp(y + window.y, 0, height - 1), c);
  result.histogram(x, y, c, value) = sum(select(neighbor == value, 1, 0));
  Expr center = cast<int32_t>(source(x, y, c));
  Expr k = (5 * sigma) / 2;
  Expr lo = max(center - k, 0), hi = min(center + k, 255);
  RDom bin(0, 256);
  Expr count = result.histogram(x, y, c, bin.x);
  Expr scale = strict_float(255.0f / (2.5f * cast<float>(sigma)));
  Expr weight = max(0.0f, strict_float(1.0f +
      (cast<float>(abs(center - bin.x)) * (-1.0f / 255.0f)) * scale));
  Expr weighted_count = select(bin.x >= lo && bin.x <= hi,
      strict_float(cast<float>(count) * weight), 0.0f);
  result.accumulated(x, y, c) = Tuple(0.0f, 0.0f);
  result.accumulated(x, y, c) = Tuple(
      strict_float(result.accumulated(x, y, c)[0] + weighted_count),
      strict_float(result.accumulated(x, y, c)[1] +
                   cast<float>(bin.x) * weighted_count));
  Expr denominator = result.accumulated(x, y, c)[0];
  Expr numerator = result.accumulated(x, y, c)[1];
  Expr mean = cast<int32_t>(strict_float(numerator /
      select(denominator != 0.0f, denominator, 1.0f)));
  result.blurred(x, y, c) = cast<uint8_t>(select(
      denominator != 0.0f, clamp(mean, 0, 255), center));
  return result;
}

// 0x1476176e0/0x1476180e0: three-point natural spline, not a linear gain.
inline Halide::Expr brightness_lut(Halide::Expr new_mean,
                                   Halide::Expr boosted_old_mean,
                                   Halide::Expr index) {
  using namespace Halide;
  auto d = [](double value) { return Internal::make_const(Float(64), value); };
  Expr valid = new_mean > 0 && new_mean < 255;
  Expr x = cast<double>(cast<float>(select(valid, new_mean, 128)) / 255.0f);
  Expr y = cast<double>(cast<float>(boosted_old_mean) / 255.0f);
  Expr h = d(1.0) - x;
  Expr s0 = y / x, s1 = (d(1.0) - y) / h;
  Expr b = (s1 - s0) * d(1.5);
  Expr a0 = (b * d(0x1.5555555555555p-2)) / x;
  Expr a1 = ((d(0.0) - b) * d(0x1.5555555555555p-2)) / h;
  Expr c0 = ((b * d(-0x1.5555555555555p-2)) * x) + s0;
  Expr c1 = (((b + b) * d(-0x1.5555555555555p-2)) * h) + s1;
  Expr c2 = (((a1 * d(3.0)) * h) * h + (b + b) * h) + c1;
  // The binary constant is 23 ULP above binary64 1/255, so index 255
  // uses tangent extrapolation; forcing the last LUT entry to 255 is wrong.
  Expr u = cast<double>(index) * d(0x1.0101010101027p-8);
  Expr t = u - x, e = u - d(1.0);
  Expr value = select(u <= x,
                      (((a0 * u + d(0.0)) * u + c0) * u + d(0.0)),
                      u <= d(1.0), (((a1 * t + b) * t + c1) * t + y),
                      (d(0.0) * e + c2) * e + d(1.0));
  Expr integer = cast<int32_t>(strict_float(value * d(255.0)));
  return select(valid, integer, cast<int32_t>(index));
}

inline Halide::Expr main_degree(Halide::Expr amount) {
  using namespace Halide;
  Expr m = clamp(amount, 0.0f, 1.0f);
  return select(m <= 0.3f, m / 0.3f * 0.5f,
                0.5f + (m - 0.3f) / (1.0f - 0.3f) * 0.5f);
}

// HLfreqRetouchResult::apply, 0x146900cf0: the intermediate byte truncation
// before mask blending is observable and cannot be folded into one lerp.
inline Halide::Expr apply(Halide::Expr original, Halide::Expr low,
                          Halide::Expr high, Halide::Expr mask,
                          Halide::Expr amount, Halide::Expr high_degree,
                          Halide::Expr area_gain) {
  using namespace Halide;
  Expr gain = 1.0f + (2.0f * high_degree - 1.0f) * area_gain;
  Expr target = clamp(cast<int32_t>(strict_float(
      cast<float>(low) + 2.0f * (cast<float>(high) - 128.0f) * gain)), 0, 255);
  Expr a = main_degree(amount);
  Expr mixed = cast<int32_t>(strict_float(cast<float>(target) * a +
                                         cast<float>(original) * (1.0f - a)));
  Expr coverage = cast<float>(mask) * (1.0f / 255.0f);
  Expr adjusted = cast<uint8_t>(cast<int32_t>(strict_float(
      cast<float>(mixed) * coverage + cast<float>(original) * (1.0f - coverage))));
  return select(a <= 0.0f || mask == 0, cast<uint8_t>(original), adjusted);
}

// 0x147613a00 skips only when all three channel means match. Otherwise even
// unchanged channels map their new mean to min(old+2,255), then keep LOW8.
inline Halide::Func brightness_reduction(const Halide::Func &source,
                                          const Halide::Tuple &old_means,
                                          const Halide::Tuple &new_means) {
  using namespace Halide;
  Var x, y, c;
  Expr unchanged = old_means[0] == new_means[0] &&
                   old_means[1] == new_means[1] &&
                   old_means[2] == new_means[2];
  Expr old_mean = select(c == 0, old_means[0], c == 1, old_means[1], old_means[2]);
  Expr new_mean = select(c == 0, new_means[0], c == 1, new_means[1], new_means[2]);
  Expr original = source(x, y, c);
  Func corrected;
  corrected(x, y, c) = select(
      unchanged, original,
      cast<uint8_t>(brightness_lut(new_mean, clamp(old_mean + 2, 0, 255), original)));
  return corrected;
}

} // namespace pixelmaster::graph::hlfreq
