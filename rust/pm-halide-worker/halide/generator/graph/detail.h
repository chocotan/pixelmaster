#pragma once

#include "common.h"

namespace pixelmaster::graph::detail {

struct NeighborhoodSupport {
  int radius_x;
  int radius_y;
  bool parameter_independent_guide;
};

inline constexpr NeighborhoodSupport kFineSupport{1, 1, false};
inline constexpr NeighborhoodSupport kMediumSupport{2, 2, false};
inline constexpr NeighborhoodSupport kSharedSourceSupport{5, 5, false};
inline constexpr NeighborhoodSupport kDehazeGuideSupport{1, 1, true};
inline constexpr int kMaximumPipelineHalo = 192;
inline constexpr int kDetailGuideMaxExtent = 512;
inline constexpr int kDetailGuideChannels = 2;

constexpr bool fits_pipeline_halo(NeighborhoodSupport support) {
  return support.radius_x >= 0 && support.radius_y >= 0 &&
         support.radius_x <= kMaximumPipelineHalo &&
         support.radius_y <= kMaximumPipelineHalo;
}

static_assert(fits_pipeline_halo(kFineSupport));
static_assert(fits_pipeline_halo(kMediumSupport));
static_assert(fits_pipeline_halo(kSharedSourceSupport));
static_assert(fits_pipeline_halo(kDehazeGuideSupport));
static_assert(kDetailGuideChannels == 2);

inline Halide::Expr luma(const Halide::Func &color, Halide::Expr x,
                         Halide::Expr y) {
  return color(x, y, 0) * 0.2126f + color(x, y, 1) * 0.7152f +
         color(x, y, 2) * 0.0722f;
}

inline Halide::Expr cross_blur_luma(const Halide::Func &luma, Halide::Expr x,
                                    Halide::Expr y, int radius) {
  return (luma(x, y) * 4.0f + luma(x - radius, y) + luma(x + radius, y) +
          luma(x, y - radius) + luma(x, y + radius)) /
         8.0f;
}

inline Halide::Expr cardinal_average(const Halide::Func &color, Halide::Expr x,
                                     Halide::Expr y, Halide::Expr channel) {
  return (color(x - 1, y, channel) + color(x + 1, y, channel) +
          color(x, y - 1, channel) + color(x, y + 1, channel)) /
         4.0f;
}

inline Halide::Expr cardinal_average_luma(const Halide::Func &luma,
                                          Halide::Expr x, Halide::Expr y) {
  return (luma(x - 1, y) + luma(x + 1, y) + luma(x, y - 1) + luma(x, y + 1)) /
         4.0f;
}

inline Halide::Expr
denoised_channel(const Halide::Func &source, const Halide::Func &source_luma,
                 const Halide::Func &fine_luma,
                 const Halide::Func &chroma_reference,
                 const Halide::Func &chroma_reference_luma, Halide::Expr x,
                 Halide::Expr y, Halide::Expr channel,
                 Halide::Expr luminance_amount, Halide::Expr chroma_amount,
                 Halide::Expr luminance_detail=50.0f, Halide::Expr luminance_contrast=0.0f,
                 Halide::Expr color_detail=50.0f, Halide::Expr color_smoothness=50.0f) {
  Halide::Expr center_luma = source_luma(x, y);
  Halide::Expr smoothed_luma = fine_luma(x, y);
  Halide::Expr edge = Halide::abs(center_luma - smoothed_luma);
  Halide::Expr edge_gate =
      1.0f - pixelmaster::graph::smooth_unit((edge - 0.012f) /
          (0.080f*(1.5f-Halide::clamp(luminance_detail/100.0f,0.0f,1.0f))));
  Halide::Expr luma_mix =
      Halide::clamp(luminance_amount / 100.0f, 0.0f, 1.0f) * 0.85f * edge_gate *
      (1.0f-Halide::clamp(luminance_contrast/100.0f,0.0f,1.0f)*
          pixelmaster::graph::smooth_unit(edge/0.080f));
  Halide::Expr denoised_luma =
      Halide::lerp(center_luma, smoothed_luma, luma_mix);
  Halide::Expr center_chroma = source(x, y, channel) - center_luma;
  Halide::Expr reference_chroma =
      chroma_reference(x, y, channel) - chroma_reference_luma(x, y);
  Halide::Expr chroma_mix =
      Halide::clamp(chroma_amount / 100.0f, 0.0f, 1.0f) * 0.90f *
      (0.5f+Halide::min(color_smoothness/100.0f,0.5f));
  chroma_mix=Halide::clamp(chroma_mix*(1.0f+(0.5f-color_detail/100.0f)*
      pixelmaster::graph::smooth_unit(Halide::abs(center_chroma-reference_chroma)/0.10f)),0.0f,1.0f);
  return Halide::max(
      pixelmaster::graph::finite_or_zero(
          denoised_luma +
          Halide::lerp(center_chroma, reference_chroma, chroma_mix)),
      0.0f);
}

inline Halide::Expr dehazed_luma(Halide::Expr luma, Halide::Expr minimum_rgb,
                                 Halide::Expr dark_ratio, Halide::Expr amount,
                                 Halide::Expr scene_median_ev) {
  Halide::Expr normalized = Halide::clamp(amount / 100.0f, -1.0f, 1.0f);
  constexpr float kMaximumTransmissionRecovery = 0.85f;
  Halide::Expr transmission = Halide::clamp(
      1.0f - kMaximumTransmissionRecovery * Halide::abs(normalized) *
                 Halide::clamp(dark_ratio, 0.0f, 1.0f),
      0.12f, 1.0f);
  Halide::Expr nonnegative_floor =
      Halide::clamp(1.001f - minimum_rgb, 0.12f, 1.0f);
  transmission = Halide::max(transmission, nonnegative_floor);
  // Reconstruct only luminance, then let the caller apply one RGB gain. This
  // is independently implemented; RawTherapee's color-preserving branch
  // motivates the separation of luminance recovery from RGB reconstruction.
  Halide::Expr removed = (luma - (1.0f - transmission)) / transmission;
  Halide::Expr added = luma * transmission + (1.0f - transmission);
  Halide::Expr pivot =
      Halide::pow(2.0f, Halide::clamp(scene_median_ev, -16.0f, 8.0f));
  constexpr float kMaximumContrastSlopeChange = 0.30f;
  Halide::Expr contrast_slope = 1.0f + normalized * kMaximumContrastSlopeChange;
  auto restore_contrast = [&](Halide::Expr value) {
    Halide::Expr finite =
        Halide::max(pixelmaster::graph::finite_or_zero(value), 0.0f);
    return Halide::select(
        finite <= 1.0f / 65536.0f, finite,
        Halide::max(pivot + (finite - pivot) * contrast_slope, 0.0f));
  };
  removed = restore_contrast(removed);
  added = restore_contrast(added);
  return Halide::select(
      Halide::abs(normalized) <= 0.00001f, luma, normalized > 0.0f,
      Halide::max(pixelmaster::graph::finite_or_zero(removed), 0.0f),
      Halide::max(pixelmaster::graph::finite_or_zero(added), 0.0f));
}

inline Halide::Expr structure_correction_ev(
    Halide::Expr center_luma, Halide::Expr fine_luma, Halide::Expr guide_luma,
    Halide::Expr guide_base_luma, Halide::Expr post_tone_luma,
    Halide::Expr texture_response, Halide::Expr clarity_response,
    Halide::Expr sharpen, Halide::Expr sharpen_radius,
    Halide::Expr sharpen_detail) {
  Halide::Expr fine_detail_ev = pixelmaster::graph::positive_log2(center_luma) -
                                pixelmaster::graph::positive_log2(fine_luma);
  Halide::Expr medium_detail_ev =
      pixelmaster::graph::positive_log2(guide_luma) -
      pixelmaster::graph::positive_log2(guide_base_luma);
  Halide::Expr anti_halo = 1.0f / (1.0f + Halide::abs(medium_detail_ev) * 2.5f);
  // Texture amplifies the fine (pixel-band) luma residual. Lightroom's
  // texture is plainly visible at full travel, so the gain must be well
  // above the typical +/-0.2 EV residual magnitude.
  Halide::Expr texture_ev =
      fine_detail_ev * texture_response * 1.25f * anti_halo;
  Halide::Expr midtone_weight =
      pixelmaster::graph::smooth_unit(post_tone_luma / 0.18f) *
      (1.0f -
       pixelmaster::graph::smooth_unit((post_tone_luma - 0.55f) / 0.45f));
  Halide::Expr clarity_ev =
      medium_detail_ev * clarity_response * 1.0f * midtone_weight * anti_halo;
  Halide::Expr radius_mix =
      Halide::clamp((sharpen_radius - 0.5f) / 2.5f, 0.0f, 1.0f);
  Halide::Expr sharpen_detail_value =
      Halide::lerp(fine_detail_ev, medium_detail_ev, radius_mix);
  Halide::Expr threshold =
      (1.0f - Halide::clamp(sharpen_detail / 100.0f, 0.0f, 1.0f)) * 0.12f;
  Halide::Expr keep = pixelmaster::graph::smooth_unit(
      (Halide::abs(sharpen_detail_value) - threshold) /
      Halide::max(threshold * 1.5f, 0.01f));
  Halide::Expr sharpen_ev = sharpen_detail_value * keep *
                            Halide::clamp(sharpen / 150.0f, 0.0f, 1.0f) *
                            0.75f * anti_halo;
  return Halide::clamp(
      pixelmaster::graph::finite_or_zero(texture_ev + clarity_ev + sharpen_ev),
      -2.0f, 2.0f);
}

} // namespace pixelmaster::graph::detail
