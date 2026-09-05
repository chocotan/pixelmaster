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

inline Halide::Expr neutral_gray_delta(Halide::Expr source_luma,
                                       Halide::Expr guide_luma,
                                       Halide::Expr coverage,
                                       Halide::Expr amount) {
  Halide::Expr difference = guide_luma - source_luma;
  Halide::Expr magnitude = Halide::abs(difference);
  Halide::Expr uneven_tone = smooth_unit((magnitude - 0.004f) / 0.035f) *
                             (1.0f - smooth_unit((magnitude - 0.16f) / 0.10f));
  Halide::Expr midtone = smooth_unit((source_luma - 0.06f) / 0.22f) *
                         (1.0f - smooth_unit((source_luma - 0.82f) / 0.16f));
  Halide::Expr strength = Halide::clamp(amount / 100.0f, 0.0f, 1.0f);
  return Halide::clamp(difference, -0.08f, 0.08f) * uneven_tone * midtone *
         coverage * strength * 0.80f;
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
    Halide::Expr source_luma, Halide::Expr guide_luma,
    Halide::Expr neighborhood_difference, Halide::Expr coverage,
    Halide::Expr isolated_difference, Halide::Expr blemish_amount,
    Halide::Expr neutral_gray_amount, Halide::Expr watery_amount) {
  Halide::Expr repaired =
      processed + (source_reference - source) *
                      blemish_mix(isolated_difference, coverage, blemish_amount);
  Halide::Expr neutral =
      repaired + neutral_gray_delta(source_luma, guide_luma, coverage,
                                    neutral_gray_amount);
  Halide::Expr hydrated =
      neutral + (source_reference - source) *
                    watery_mix(neighborhood_difference, coverage, watery_amount) +
      watery_glow(source_luma, coverage, watery_amount);
  return finite_or_zero(Halide::max(hydrated, 0.0f));
}

} // namespace pixelmaster::graph::portrait
