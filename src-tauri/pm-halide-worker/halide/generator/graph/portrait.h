#pragma once

#include "common.h"

namespace pixelmaster::graph::portrait {

inline constexpr int kPortraitSupportRadius = 1;

inline Halide::Expr masked_mix(Halide::Expr original, Halide::Expr adjusted,
                               Halide::Expr coverage) {
  return Halide::lerp(original, adjusted, Halide::clamp(coverage, 0.0f, 1.0f));
}

inline Halide::Expr preserve_outside_mask(Halide::Expr original,
                                          Halide::Expr adjusted,
                                          Halide::Expr coverage) {
  return masked_mix(original, adjusted, coverage);
}

inline Halide::Expr adjusted_skin_channel(
    Halide::Expr original, Halide::Expr center_luma, Halide::Expr low_luma,
    Halide::Expr reference_channel, Halide::Expr reference_luma,
    Halide::Expr channel, Halide::Expr coverage, Halide::Expr skin_smooth,
    Halide::Expr blemish, Halide::Expr keep_texture, Halide::Expr deoil,
    Halide::Expr skin_texture, Halide::Expr skin_glow, Halide::Expr skin_whiten,
    Halide::Expr skin_ruddy, Halide::Expr face_bright,
    Halide::Expr face_skin_uniform) {
  Halide::Expr smooth_amount = Halide::clamp(skin_smooth / 100.0f, 0.0f, 1.0f);
  Halide::Expr blemish_amount = Halide::clamp(blemish / 100.0f, 0.0f, 1.0f);
  Halide::Expr texture_retention =
      Halide::clamp(keep_texture / 100.0f, 0.0f, 1.0f);
  Halide::Expr deoil_amount = Halide::clamp(deoil / 100.0f, 0.0f, 1.0f);
  Halide::Expr texture_amount =
      Halide::clamp(skin_texture / 100.0f, -1.0f, 1.0f);
  Halide::Expr glow_amount = Halide::clamp(skin_glow / 100.0f, 0.0f, 1.0f);
  Halide::Expr whiten_amount = Halide::clamp(skin_whiten / 100.0f, 0.0f, 1.0f);
  Halide::Expr ruddy_amount = Halide::clamp(skin_ruddy / 100.0f, 0.0f, 1.0f);
  Halide::Expr bright_amount = Halide::clamp(face_bright / 100.0f, 0.0f, 1.0f);
  Halide::Expr uniform_amount =
      Halide::clamp(face_skin_uniform / 100.0f, 0.0f, 1.0f);

  Halide::Expr low_channel = original + low_luma - center_luma;
  Halide::Expr residual = original - low_channel;
  Halide::Expr texture_floor = Halide::lerp(0.25f, 0.70f, texture_retention);
  Halide::Expr residual_gain =
      Halide::lerp(1.0f, texture_floor, smooth_amount) *
      Halide::max(0.0f, 1.0f + texture_amount * 0.65f);
  Halide::Expr adjusted = low_channel + residual * residual_gain;

  Halide::Expr dark_detail = Halide::max(low_luma - center_luma, 0.0f);
  Halide::Expr shadow_protection =
      texture_retention * (1.0f - smooth_unit((center_luma - 0.14f) / 0.34f));
  adjusted += dark_detail * blemish_amount * (1.0f - shadow_protection) * 0.55f;

  Halide::Expr bright_detail = Halide::max(center_luma - low_luma, 0.0f);
  adjusted -= bright_detail * deoil_amount * 0.65f;
  Halide::Expr highlight = smooth_unit((center_luma - 0.62f) / 0.32f);
  adjusted -= highlight * deoil_amount * 0.10f;
  adjusted += highlight * glow_amount * 0.08f;

  Halide::Expr current_chroma = original - center_luma;
  Halide::Expr reference_chroma = reference_channel - reference_luma;
  adjusted += Halide::clamp(reference_chroma - current_chroma, -0.10f, 0.10f) *
              uniform_amount * 0.45f;

  Halide::Expr bounded_luma = Halide::clamp(center_luma, 0.0f, 1.0f);
  Halide::Expr lifted_luma =
      1.0f - Halide::pow(Halide::max(1.0f - bounded_luma, 1e-4f),
                         1.0f + bright_amount * 0.50f);
  Halide::Expr bright_ratio =
      Halide::select(center_luma > 1e-4f, lifted_luma / center_luma, 1.0f);
  adjusted *= Halide::lerp(1.0f, bright_ratio, bright_amount);

  Halide::Expr whiten_bias =
      Halide::select(channel == 0, 0.065f, channel == 1, 0.070f, 0.082f);
  adjusted += whiten_amount * whiten_bias * (1.0f - bounded_luma);
  Halide::Expr midtone = smooth_unit((bounded_luma - 0.12f) / 0.32f) *
                         (1.0f - smooth_unit((bounded_luma - 0.70f) / 0.25f));
  Halide::Expr ruddy_bias =
      Halide::select(channel == 0, 0.055f, channel == 1, -0.004f, -0.012f);
  adjusted += ruddy_amount * midtone * ruddy_bias;

  Halide::Expr enabled = Halide::max(
      smooth_amount,
      Halide::max(
          blemish_amount,
          Halide::max(
              deoil_amount,
              Halide::max(
                  Halide::abs(texture_amount),
                  Halide::max(
                      glow_amount,
                      Halide::max(
                          whiten_amount,
                          Halide::max(
                              ruddy_amount,
                              Halide::max(bright_amount, uniform_amount))))))));
  Halide::Expr mix_coverage = Halide::clamp(coverage, 0.0f, 1.0f) *
                              Halide::select(enabled > 1e-6f, 1.0f, 0.0f);
  return finite_or_zero(preserve_outside_mask(
      original, Halide::max(finite_or_zero(adjusted), 0.0f), mix_coverage));
}

} // namespace pixelmaster::graph::portrait
