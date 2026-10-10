#pragma once

#include "common.h"

namespace pixelmaster::graph::portrait {

inline constexpr int kBlemishRadius = 5;
inline constexpr int kFeatureProtectionRadius = 8;

inline Halide::Expr expanded_protection(const Halide::Func &protection,
                                        Halide::Expr x, Halide::Expr y) {
  constexpr int r = kFeatureProtectionRadius;
  return Halide::max(
      protection(x, y),
      Halide::max(
          Halide::max(protection(x - r, y), protection(x + r, y)),
          Halide::max(
              Halide::max(protection(x, y - r), protection(x, y + r)),
              Halide::max(
                  Halide::max(protection(x - r, y - r),
                              protection(x + r, y - r)),
                  Halide::max(protection(x - r, y + r),
                              protection(x + r, y + r))))));
}

inline Halide::Expr neighborhood_average(const Halide::Func &color,
                                          Halide::Expr x, Halide::Expr y,
                                          Halide::Expr channel) {
  constexpr int r = kBlemishRadius;
  return (color(x - r, y, channel) + color(x + r, y, channel) +
          color(x, y - r, channel) + color(x, y + r, channel)) /
         4.0f;
}

inline Halide::Expr isolated_difference(const Halide::Func &color,
                                        Halide::Expr x, Halide::Expr y,
                                        Halide::Expr channel) {
  constexpr int r = kBlemishRadius;
  Halide::Expr center = color(x, y, channel);
  return Halide::min(
      Halide::min(Halide::abs(center - color(x - r, y, channel)),
                  Halide::abs(center - color(x + r, y, channel))),
      Halide::min(Halide::abs(center - color(x, y - r, channel)),
                  Halide::abs(center - color(x, y + r, channel))));
}

inline Halide::Expr interior_coverage(const Halide::Func &coverage,
                                      Halide::Expr x, Halide::Expr y) {
  constexpr int r = kBlemishRadius;
  return Halide::min(
      coverage(x, y),
      Halide::min(
          Halide::min(coverage(x - r, y), coverage(x + r, y)),
          Halide::min(coverage(x, y - r), coverage(x, y + r))));
}

inline Halide::Expr blemish_mix(Halide::Expr difference,
                                Halide::Expr coverage,
                                Halide::Expr amount) {
  Halide::Expr strength = Halide::clamp(amount / 100.0f, 0.0f, 1.0f);
  Halide::Expr anomaly = smooth_unit((difference - 0.025f) / 0.080f);
  return Halide::clamp(strength * anomaly * coverage * 0.90f, 0.0f, 0.90f);
}

// 瑕疵频带基底：像素与 3~6px 环形邻域平均。这个频带正好覆盖痘印、
// 斑点、细纹；鼻梁/颧骨等光影结构的尺度更大，留在基底里不被拉平。
inline Halide::Expr ring_average_luma(const Halide::Func &luma,
                                      Halide::Expr x, Halide::Expr y) {
  return (luma(x - 5, y) + luma(x + 5, y) + luma(x, y - 5) +
          luma(x, y + 5) + luma(x - 5, y - 5) + luma(x + 5, y - 5) +
          luma(x - 5, y + 5) + luma(x + 5, y + 5) + luma(x - 2, y - 2) +
          luma(x + 2, y + 2) + luma(x - 2, y + 2) + luma(x + 2, y - 2)) /
         12.0f;
}

// 频率分离式磨皮：只衰减瑕疵频带。amount 是磨皮强度，keep_texture
// 提供保留下限；光影立体感由基底频带天然保留，不再向代理 guide 拉平。
inline Halide::Expr blemish_band_delta(Halide::Expr source_luma,
                                       Halide::Expr ring_base_luma,
                                       Halide::Expr coverage,
                                       Halide::Expr amount,
                                       Halide::Expr keep_texture) {
  Halide::Expr difference = ring_base_luma - source_luma;
  Halide::Expr magnitude = Halide::abs(difference);
  // 瑕疵频带 0.004..0.30 luma：上限提到 0.30，让中等色斑（0.1~0.25）
  // 也进入门控；阴影/轮廓（>0.3 的结构差）仍然不碰。
  Halide::Expr blemish_band = smooth_unit((magnitude - 0.004f) / 0.012f) *
                              (1.0f - smooth_unit((magnitude - 0.22f) / 0.10f));
  Halide::Expr midtone = smooth_unit((source_luma - 0.04f) / 0.15f) *
                         (1.0f - smooth_unit((source_luma - 0.85f) / 0.12f));
  // 主强度曲线：keep_texture 是保留下限（非线性：keep=50 → 70% 磨皮），
  // keep=0 → 100% 拉平，keep=100 → 15% 弱磨皮。默认 50 时磨皮 100
  // 对小瑕疵消掍 70%，色斑（0.15+）消掍 50% 左右。
  Halide::Expr strength = Halide::clamp(amount / 100.0f, 0.0f, 1.0f) *
                          (1.0f - 0.85f * pow(Halide::clamp(keep_texture / 100.0f, 0.0f, 1.0f), 1.5f));
  return Halide::clamp(difference, -0.10f, 0.10f) * blemish_band * midtone *
         coverage * strength;
}

inline Halide::Expr watery_mix(Halide::Expr neighborhood_difference,
                               Halide::Expr coverage,
                               Halide::Expr amount) {
  Halide::Expr edge_guard =
      1.0f - smooth_unit((neighborhood_difference - 0.08f) / 0.18f);
  Halide::Expr strength = Halide::clamp(amount / 100.0f, 0.0f, 1.0f);
  return Halide::clamp(strength * coverage * edge_guard * 0.42f, 0.0f, 0.42f);
}

inline Halide::Expr watery_glow(Halide::Expr luma, Halide::Expr coverage,
                                Halide::Expr amount) {
  Halide::Expr midtone = smooth_unit((luma - 0.12f) / 0.32f) *
                         (1.0f - smooth_unit((luma - 0.72f) / 0.22f));
  Halide::Expr strength = Halide::clamp(amount / 100.0f, 0.0f, 1.0f);
  return midtone * coverage * strength * (1.0f - Halide::clamp(luma, 0.0f, 1.0f)) *
         0.025f;
}

inline Halide::Expr adjusted_channel(
    Halide::Expr processed, Halide::Expr source, Halide::Expr source_reference,
    Halide::Expr source_luma, Halide::Expr ring_base_luma,
    Halide::Expr neighborhood_difference, Halide::Expr coverage,
    Halide::Expr isolated_difference, Halide::Expr blemish_amount,
    Halide::Expr smooth_amount, Halide::Expr keep_texture_amount,
    Halide::Expr watery_amount) {
  Halide::Expr repaired =
      processed + (source_reference - source) *
                      blemish_mix(isolated_difference, coverage, blemish_amount);
  Halide::Expr neutral =
      repaired + blemish_band_delta(source_luma, ring_base_luma, coverage,
                                    smooth_amount, keep_texture_amount);
  Halide::Expr hydrated =
      neutral + (source_reference - source) *
                    watery_mix(neighborhood_difference, coverage, watery_amount) +
      watery_glow(source_luma, coverage, watery_amount);
  return finite_or_zero(Halide::max(hydrated, 0.0f));
}

} // namespace pixelmaster::graph::portrait
