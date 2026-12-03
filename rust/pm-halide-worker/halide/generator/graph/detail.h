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
  // Smooth atmospheric dark-channel transmission matching PixCake/Tuling LrDehaze:
  // Positive dehaze: t = max(0.25, 1 - 0.72 * w * D_srgb) (clean contrast without halo oversharpening).
  // Negative dehaze: atmospheric veil lerp alpha = clamp(|w| * 0.55 * (0.35 + 0.65 * D_srgb), 0, 0.75)
  // expressed as denom = 1 / (1 - alpha) so (c - A)/denom + A == lerp(c, A, alpha).
  (void)luma;
  (void)minimum_rgb;
  (void)scene_median_ev;
  Halide::Expr w = Halide::clamp(amount / 100.0f, -1.0f, 1.0f);
  Halide::Expr dark_srgb = pixelmaster::graph::linear_to_srgb(
      Halide::clamp(pixelmaster::graph::finite_or_zero(dark_ratio), 0.0f, 1.0f));
  Halide::Expr pos_t = Halide::max(0.25f, 1.0f - 0.72f * w * dark_srgb);
  Halide::Expr haze_alpha =
      Halide::clamp((-w) * 0.55f * (0.35f + 0.65f * dark_srgb), 0.0f, 0.75f);
  Halide::Expr neg_denom = 1.0f / Halide::max(1.0f - haze_alpha, 0.25f);
  return Halide::select(Halide::abs(w) <= 1e-5f, 1.0f, w > 0.0f, pos_t, neg_denom);
}

inline Halide::Expr pixcake_dehaze_channel(Halide::Expr linear_value,
                                           Halide::Expr denom,
                                           Halide::Expr amount,
                                           Halide::Expr high_ev) {
  Halide::Expr w = Halide::clamp(amount / 100.0f, -1.0f, 1.0f);
  Halide::Expr airlight = Halide::clamp(
      pixelmaster::graph::linear_to_srgb(
          Halide::pow(2.0f, Halide::clamp(high_ev, -8.0f, 4.0f))),
      0.72f, 0.96f);
  Halide::Expr v = Halide::max(pixelmaster::graph::finite_or_zero(linear_value), 0.0f);
  Halide::Expr encoded = pixelmaster::graph::linear_to_srgb(Halide::clamp(v, 0.0f, 1.0f));
  Halide::Expr recovered =
      Halide::clamp((encoded - airlight) / Halide::max(denom, 0.25f) + airlight,
                    0.0f, 1.0f);
  Halide::Expr out_lin =
      Halide::select(v > 1.0f, v, pixelmaster::graph::srgb_to_linear(recovered));
  return Halide::select(Halide::abs(w) <= 1e-5f, v,
                        Halide::max(pixelmaster::graph::finite_or_zero(out_lin), 0.0f));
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
  Halide::Expr micro_detail_ev =
      pixelmaster::graph::positive_log2(center_luma) -
      pixelmaster::graph::positive_log2(guide_luma);
  Halide::Expr anti_halo = 1.0f / (1.0f + Halide::abs(medium_detail_ev) * 2.5f);
  // Texture amplifies the fine (pixel-band) luma residual. Lightroom's
  // texture is plainly visible at full travel, so the gain must be well
  // above the typical +/-0.2 EV residual magnitude.
  Halide::Expr texture_ev =
      fine_detail_ev * texture_response * 1.25f * anti_halo;
  // Multi-scale midtone local contrast in log-luminance with smooth (1 - u^8)
  // endpoint protection so highlights do not clip and shadows do not crush.
  Halide::Expr u = pixelmaster::graph::linear_to_srgb(
      Halide::clamp(pixelmaster::graph::finite_or_zero(post_tone_luma), 0.0f, 1.0f));
  Halide::Expr u2 = u * u;
  Halide::Expr u4 = u2 * u2;
  Halide::Expr u8 = u4 * u4;
  Halide::Expr iu = 1.0f - u;
  Halide::Expr iu2 = iu * iu;
  Halide::Expr iu4 = iu2 * iu2;
  Halide::Expr iu8 = iu4 * iu4;
  Halide::Expr clarity_window = (1.0f - u8) * (1.0f - iu8);
  Halide::Expr clarity_band = medium_detail_ev * 0.72f + micro_detail_ev * 0.28f;
  Halide::Expr clarity_halo = 1.0f / (1.0f + Halide::abs(clarity_band) * 1.8f);
  Halide::Expr clarity_ev =
      clarity_band * clarity_response * 1.45f * clarity_window * clarity_halo;
  // Exact PixCake SharpnessRawCompose.frag multi-scale perceptual luminance detail boost:
  // d = clamp((d1 * b1_w + d2 * b2_w + sign(d1) * min(|d1|, 0.06)/0.06 * db_detail) * 0.25, -0.20, 0.20) * strength.
  Halide::Expr y_srgb = pixelmaster::graph::linear_to_srgb(
      Halide::clamp(pixelmaster::graph::finite_or_zero(center_luma), 0.0f, 1.0f));
  Halide::Expr b1_srgb = pixelmaster::graph::linear_to_srgb(
      Halide::clamp(pixelmaster::graph::finite_or_zero(fine_luma), 0.0f, 1.0f));
  Halide::Expr b2_srgb = pixelmaster::graph::linear_to_srgb(
      Halide::clamp(pixelmaster::graph::finite_or_zero(guide_luma), 0.0f, 1.0f));
  Halide::Expr d1 = y_srgb - b1_srgb;
  Halide::Expr d2 = y_srgb - b2_srgb;
  Halide::Expr radius_mix =
      Halide::clamp((sharpen_radius - 0.5f) / 2.5f, 0.0f, 1.0f);
  Halide::Expr db_detail =
      0.08f * Halide::clamp(sharpen_detail / 100.0f, 0.0f, 1.0f);
  Halide::Expr d1_sign = Halide::select(d1 >= 0.0f, 1.0f, -1.0f);
  Halide::Expr detail_val =
      d1_sign * (Halide::min(Halide::abs(d1), 0.06f) / 0.06f) * db_detail;
  Halide::Expr raw_d =
      (d1 * Halide::lerp(3.4f, 2.2f, radius_mix) +
       d2 * Halide::lerp(0.8f, 2.2f, radius_mix) + detail_val) *
      0.25f;
  Halide::Expr sh_strength =
      Halide::clamp(sharpen / 100.0f, 0.0f, 1.5f) * 1.6f;
  Halide::Expr sh_delta = Halide::clamp(raw_d, -0.20f, 0.20f) * sh_strength;
  Halide::Expr sh_y_out = Halide::clamp(y_srgb + sh_delta, 0.0f, 1.0f);
  Halide::Expr sh_lin_out = pixelmaster::graph::srgb_to_linear(sh_y_out);
  Halide::Expr sharpen_ev = Halide::select(
      sharpen > 1e-4f,
      pixelmaster::graph::positive_log2(sh_lin_out) -
          pixelmaster::graph::positive_log2(center_luma),
      0.0f);
  return Halide::clamp(
      pixelmaster::graph::finite_or_zero(texture_ev + clarity_ev + sharpen_ev),
      -2.0f, 2.0f);
}

} // namespace pixelmaster::graph::detail
