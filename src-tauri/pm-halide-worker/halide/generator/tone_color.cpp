#include "../schedule/export.h"
#include "../schedule/preview.h"
#include "Halide.h"

using namespace Halide;

namespace {

constexpr int kRenderParameterFloats = 160;
constexpr int kExposure = 0;
constexpr int kContrast = 1;
constexpr int kHighlights = 2;
constexpr int kShadows = 3;
constexpr int kWhites = 4;
constexpr int kBlacks = 5;
constexpr int kKelvin = 6;
constexpr int kTemperature = 7;
constexpr int kTint = 8;
constexpr int kLevelsInBlack = 9;
constexpr int kBrightness = 14;
constexpr int kSaturation = 15;
constexpr int kVibrance = 16;
constexpr int kApplyCurve = 17;
constexpr int kLocalMask = 18;
constexpr int kLocalExposure = 19;
constexpr int kLocalContrast = 20;
constexpr int kLocalHighlights = 21;
constexpr int kLocalShadows = 22;
constexpr int kLocalWhites = 23;
constexpr int kLocalBlacks = 24;
constexpr int kLocalBrightness = 25;
constexpr int kLocalVibrance = 26;
constexpr int kLocalSaturation = 27;
constexpr int kGradingBase = 28;
constexpr int kCalibrationBase = 39;
constexpr int kHslBase = 45;
constexpr int kColorEditorBase = 69;
constexpr int kColorEditorShowMask = 117;
constexpr int kRgbLevelsBase = 118;
constexpr int kCalibrationMatrixBase = 133;
constexpr int kCalibrationMatrixEnabled = 142;

Expr finite_or_zero(Expr value) {
  return select(is_nan(value) || abs(value) > 65504.0f, 0.0f, value);
}

Expr linear_to_srgb(Expr value) {
  value = max(value, 0.0f);
  return select(value <= 0.0031308f, value * 12.92f,
                1.055f * pow(value, 1.0f / 2.4f) - 0.055f);
}

Expr smooth_unit(Expr value) {
  Expr t = clamp(value, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

Expr wrap_unit(Expr value) { return value - floor(value); }

Expr hsl_to_rgb_channel(Expr hue, Expr saturation, Expr lightness,
                        Expr channel) {
  hue = wrap_unit(hue);
  saturation = clamp(saturation, 0.0f, 1.0f);
  lightness = clamp(lightness, 0.0f, 1.0f);
  Expr offset = select(channel == 0, 0.0f, channel == 1, 8.0f, 4.0f);
  Expr k = offset + hue * 12.0f;
  k = k - floor(k / 12.0f) * 12.0f;
  Expr a = saturation * min(lightness, 1.0f - lightness);
  Expr shape = max(-1.0f, min(min(k - 3.0f, 9.0f - k), 1.0f));
  return lightness - a * shape;
}

Expr monotone_tangent(Expr left, Expr right) {
  return select(left <= 0.0f || right <= 0.0f, 0.0f,
                2.0f * left * right / (left + right));
}

Expr monotone_segment(Expr value, float x0, float x1, Expr y0, Expr y1, Expr m0,
                      Expr m1) {
  const float width = x1 - x0;
  Expr t = clamp((value - x0) / width, 0.0f, 1.0f);
  Expr t2 = t * t;
  Expr t3 = t2 * t;
  return (2.0f * t3 - 3.0f * t2 + 1.0f) * y0 +
         (t3 - 2.0f * t2 + t) * width * m0 + (-2.0f * t3 + 3.0f * t2) * y1 +
         (t3 - t2) * width * m1;
}

Expr bounded_highlight_shoulder(Expr value, Expr strength) {
  constexpr float knee = 0.60f;
  constexpr float headroom = 1.0f - knee;
  Expr distance = max(value - knee, 0.0f);
  Expr shoulder = select(value <= knee, max(value, 0.0f),
                         knee + headroom * (1.0f - exp(-distance / headroom)));
  return lerp(clamp(value, 0.0f, 1.0f), shoulder, clamp(strength, 0.0f, 1.0f));
}

Expr exposure_highlight_rolloff(Expr value, Expr gain) {
  Expr rolloff_gain = max(gain, 1.0f);
  Expr baseline = clamp(value / rolloff_gain, 0.0f, 1.0f);
  Expr compressed = 1.0f - (1.0f - baseline) / rolloff_gain;
  return min(max(value, 0.0f), clamp(compressed, 0.0f, 1.0f));
}

class RenderToneColor : public Generator<RenderToneColor> {
public:
  GeneratorParam<bool> export_schedule{"export_schedule", false};
  Input<Buffer<float, 3>> source{"source"};
  Input<Buffer<float, 3>> warp{"warp"};
  Input<Buffer<float, 3>> local_masks{"local_masks"};
  Input<Buffer<float, 1>> curves{"curves"};
  Input<int32_t> curve_samples{"curve_samples"};
  Input<Buffer<float, 1>> color_editor{"color_editor"};
  Input<int32_t> color_selection_count{"color_selection_count"};
  Input<Buffer<float, 1>> params{"params"};
  Input<int32_t> source_full_width{"source_full_width"};
  Input<int32_t> source_full_height{"source_full_height"};
  Input<int32_t> canvas_width{"canvas_width"};
  Input<int32_t> canvas_height{"canvas_height"};
  Input<int32_t> tile_origin_x{"tile_origin_x"};
  Input<int32_t> tile_origin_y{"tile_origin_y"};
  Output<Buffer<uint32_t, 2>> frame{"frame"};

  void generate() {
    Var x{"x"}, y{"y"}, c{"c"};
    Func bounded_source = BoundaryConditions::repeat_edge(source);
    Func bounded_warp = BoundaryConditions::repeat_edge(warp);
    Func bounded_masks = BoundaryConditions::repeat_edge(local_masks);
    auto p = [&](Expr index) { return finite_or_zero(params(index)); };

    Expr global_x = cast<float>(tile_origin_x + x) + 0.5f;
    Expr global_y = cast<float>(tile_origin_y + y) + 0.5f;
    Expr base_x =
        global_x * cast<float>(source_full_width) / cast<float>(canvas_width) -
        0.5f;
    Expr base_y = global_y * cast<float>(source_full_height) /
                      cast<float>(canvas_height) -
                  0.5f;
    Expr warp_x = (base_x + 0.5f) * cast<float>(warp.dim(0).extent()) /
                      cast<float>(source_full_width) -
                  0.5f;
    Expr warp_y = (base_y + 0.5f) * cast<float>(warp.dim(1).extent()) /
                      cast<float>(source_full_height) -
                  0.5f;
    Expr warp_x0 = cast<int>(floor(warp_x));
    Expr warp_y0 = cast<int>(floor(warp_y));
    Expr warp_tx = warp_x - floor(warp_x);
    Expr warp_ty = warp_y - floor(warp_y);
    auto warp_sample = [&](int channel) {
      Expr top = lerp(bounded_warp(warp_x0, warp_y0, channel),
                      bounded_warp(warp_x0 + 1, warp_y0, channel), warp_tx);
      Expr bottom =
          lerp(bounded_warp(warp_x0, warp_y0 + 1, channel),
               bounded_warp(warp_x0 + 1, warp_y0 + 1, channel), warp_tx);
      return finite_or_zero(lerp(top, bottom, warp_ty));
    };

    Expr full_x = base_x + warp_sample(0);
    Expr full_y = base_y + warp_sample(1);
    Expr sample_x = (full_x + 0.5f) * cast<float>(source.dim(0).extent()) /
                        cast<float>(source_full_width) -
                    0.5f;
    Expr sample_y = (full_y + 0.5f) * cast<float>(source.dim(1).extent()) /
                        cast<float>(source_full_height) -
                    0.5f;
    Expr sample_x0 = cast<int>(floor(sample_x));
    Expr sample_y0 = cast<int>(floor(sample_y));
    Expr sample_tx = sample_x - floor(sample_x);
    Expr sample_ty = sample_y - floor(sample_y);
    auto source_sample = [&](Expr channel) {
      Expr top =
          lerp(bounded_source(sample_x0, sample_y0, channel),
               bounded_source(sample_x0 + 1, sample_y0, channel), sample_tx);
      Expr bottom = lerp(bounded_source(sample_x0, sample_y0 + 1, channel),
                         bounded_source(sample_x0 + 1, sample_y0 + 1, channel),
                         sample_tx);
      return finite_or_zero(lerp(top, bottom, sample_ty));
    };

    // Every stage below is explicitly scheduled inside the output tile. These
    // are lowering boundaries, not extra GPU kernels.
    Func sampled{"u5_sampled"};
    sampled(x, y, c) = source_sample(c);

    Expr exposure_gain = pow(2.0f, clamp(p(kExposure), -5.0f, 5.0f));
    Expr kelvin_shift = select(
        p(kKelvin) > 0.0f, clamp((p(kKelvin) - 6500.0f) / 6500.0f, -0.7f, 0.7f),
        clamp(p(kTemperature) / 100.0f, -1.0f, 1.0f));
    Expr tint = clamp(p(kTint) / 100.0f, -1.0f, 1.0f);
    Expr red = max(sampled(x, y, 0), 0.0f) * exposure_gain *
               pow(2.0f, kelvin_shift * 0.55f + tint * 0.12f);
    Expr green =
        max(sampled(x, y, 1), 0.0f) * exposure_gain * pow(2.0f, -tint * 0.30f);
    Expr blue = max(sampled(x, y, 2), 0.0f) * exposure_gain *
                pow(2.0f, -kelvin_shift * 0.55f + tint * 0.12f);
    Expr calibration_enabled = p(kCalibrationMatrixEnabled) > 0.5f;
    Expr calibrated_value = red * p(kCalibrationMatrixBase + c * 3) +
                            green * p(kCalibrationMatrixBase + c * 3 + 1) +
                            blue * p(kCalibrationMatrixBase + c * 3 + 2);
    Func calibrated{"u5_calibrated"};
    calibrated(x, y, c) =
        max(finite_or_zero(select(calibration_enabled, calibrated_value,
                                  select(c == 0, red, c == 1, green, blue))),
            0.0f);

    auto tone_channel = [&](Func color, Expr channel, int contrast_index,
                            int highlights_index, int shadows_index,
                            int whites_index, int blacks_index,
                            int brightness_index) {
      Expr luma = color(x, y, 0) * 0.2126f + color(x, y, 1) * 0.7152f +
                  color(x, y, 2) * 0.0722f;
      Expr zone_highlights = clamp(p(highlights_index) / 100.0f, -1.0f, 1.0f);
      Expr zone_shadows = clamp(p(shadows_index) / 100.0f, -1.0f, 1.0f);
      Expr zone_whites = clamp(p(whites_index) / 100.0f, -1.0f, 1.0f);
      Expr zone_blacks = clamp(p(blacks_index) / 100.0f, -1.0f, 1.0f);
      Expr y0 = max(0.0f, zone_blacks * 0.04f);
      Expr y1 =
          max(y0 + 0.002f, 0.18f + zone_blacks * 0.10f + zone_shadows * 0.10f);
      Expr y2 = max(y1 + 0.002f,
                    0.50f + zone_shadows * 0.04f + zone_highlights * 0.04f);
      Expr y3 = max(y2 + 0.002f,
                    0.82f + zone_highlights * 0.10f + zone_whites * 0.10f);
      Expr y4 = max(y3 + 0.002f, 1.0f + zone_whites * 0.04f);
      Expr d0 = (y1 - y0) / 0.18f;
      Expr d1 = (y2 - y1) / 0.32f;
      Expr d2 = (y3 - y2) / 0.32f;
      Expr d3 = (y4 - y3) / 0.18f;
      Expr m1 = monotone_tangent(d0, d1);
      Expr m2 = monotone_tangent(d1, d2);
      Expr m3 = monotone_tangent(d2, d3);
      Expr nonnegative_luma = max(luma, 0.0f);
      Expr mapped_luma = select(
          nonnegative_luma < 0.18f,
          monotone_segment(nonnegative_luma, 0.0f, 0.18f, y0, y1, d0, m1),
          nonnegative_luma < 0.50f,
          monotone_segment(nonnegative_luma, 0.18f, 0.50f, y1, y2, m1, m2),
          nonnegative_luma < 0.82f,
          monotone_segment(nonnegative_luma, 0.50f, 0.82f, y2, y3, m2, m3),
          nonnegative_luma <= 1.0f,
          monotone_segment(nonnegative_luma, 0.82f, 1.0f, y3, y4, m3, d3),
          y4 + (nonnegative_luma - 1.0f) * d3);
      Expr brightness = clamp(p(brightness_index) / 100.0f, -1.0f, 1.0f);
      Expr brightness_exponent = select(
          brightness >= 0.0f, 1.0f / (1.0f + brightness), 1.0f - brightness);
      mapped_luma = pow(max(mapped_luma, 0.0f), brightness_exponent);
      Expr contrast_exponent =
          clamp(1.0f + p(contrast_index) / 100.0f * 0.45f, 0.55f, 1.45f);
      constexpr float contrast_pivot = 0.18f;
      mapped_luma =
          pow(max(mapped_luma, 1e-6f) / contrast_pivot, contrast_exponent) *
          contrast_pivot;
      Expr ratio = select(luma > 1e-6f, mapped_luma / luma, 0.0f);
      return max(
          select(luma > 1e-6f, color(x, y, channel) * ratio, mapped_luma),
          0.0f);
    };

    Func global_tone{"u5_global_tone"};
    global_tone(x, y, c) =
        tone_channel(calibrated, c, kContrast, kHighlights, kShadows, kWhites,
                     kBlacks, kBrightness);

    Expr mask_x = global_x * cast<float>(local_masks.dim(0).extent()) /
                      cast<float>(canvas_width) -
                  0.5f;
    Expr mask_y = global_y * cast<float>(local_masks.dim(1).extent()) /
                      cast<float>(canvas_height) -
                  0.5f;
    Expr mask_channel = select(p(kLocalMask) >= 1.5f, 1, 0);
    Func local_coverage{"u5_local_coverage"};
    local_coverage(x, y) =
        select(p(kLocalMask) > 0.5f,
               clamp(bounded_masks(cast<int>(round(mask_x)),
                                   cast<int>(round(mask_y)), mask_channel),
                     0.0f, 1.0f),
               0.0f);
    Expr local_exposure_gain = pow(2.0f, clamp(p(kLocalExposure), -5.0f, 5.0f));
    Func local_exposed{"u5_local_exposed"};
    local_exposed(x, y, c) = global_tone(x, y, c) * local_exposure_gain;
    Func local_tone{"u5_local_tone"};
    local_tone(x, y, c) = tone_channel(
        local_exposed, c, kLocalContrast, kLocalHighlights, kLocalShadows,
        kLocalWhites, kLocalBlacks, kLocalBrightness);
    Expr local_luma = local_tone(x, y, 0) * 0.2126f +
                      local_tone(x, y, 1) * 0.7152f +
                      local_tone(x, y, 2) * 0.0722f;
    Expr local_chroma =
        max(local_tone(x, y, 0),
            max(local_tone(x, y, 1), local_tone(x, y, 2))) -
        min(local_tone(x, y, 0), min(local_tone(x, y, 1), local_tone(x, y, 2)));
    Expr local_factor =
        max(0.0f, 1.0f + clamp(p(kLocalSaturation) / 100.0f, -1.0f, 1.0f) +
                      clamp(p(kLocalVibrance) / 100.0f, -1.0f, 1.0f) *
                          (1.0f - local_chroma));
    Expr local_adjusted =
        local_luma + (local_tone(x, y, c) - local_luma) * local_factor;
    Func display_rgb{"u5_display_rgb"};
    Expr global_shoulder_strength =
        max(clamp(p(kContrast) / 100.0f, 0.0f, 1.0f),
            max(clamp(p(kHighlights) / 100.0f, 0.0f, 1.0f),
                max(clamp(p(kWhites) / 100.0f, 0.0f, 1.0f),
                    clamp(p(kBrightness) / 100.0f, 0.0f, 1.0f))));
    Expr local_shoulder_strength =
        max(clamp(p(kLocalContrast) / 100.0f, 0.0f, 1.0f),
            max(clamp(p(kLocalHighlights) / 100.0f, 0.0f, 1.0f),
                max(clamp(p(kLocalWhites) / 100.0f, 0.0f, 1.0f),
                    clamp(p(kLocalBrightness) / 100.0f, 0.0f, 1.0f))));
    Expr local_mix = local_coverage(x, y);
    Expr shoulder_strength =
        max(global_shoulder_strength, local_shoulder_strength * local_mix);
    Expr blended_linear = lerp(global_tone(x, y, c), local_adjusted, local_mix);
    Expr effective_exposure_gain =
        exposure_gain * lerp(1.0f, local_exposure_gain, local_mix);
    Expr exposure_rolled =
        exposure_highlight_rolloff(blended_linear, effective_exposure_gain);
    display_rgb(x, y, c) = clamp(linear_to_srgb(bounded_highlight_shoulder(
                                     exposure_rolled, shoulder_strength)),
                                 0.0f, 1.0f);

    auto apply_levels = [&](Expr value, Expr base) {
      Expr input_black = clamp(p(base), 0.0f, 0.999f);
      Expr input_white = clamp(p(base + 1), input_black + 0.001f, 1.0f);
      Expr gamma = clamp(p(base + 2), 0.2f, 5.0f);
      Expr output_black = clamp(p(base + 3), 0.0f, 1.0f);
      Expr output_white = clamp(p(base + 4), output_black, 1.0f);
      Expr normalized = clamp(
          (value - input_black) / (input_white - input_black), 0.0f, 1.0f);
      return lerp(output_black, output_white, pow(normalized, 1.0f / gamma));
    };
    auto curve_sample = [&](Expr value, Expr channel) {
      Expr last = max(curve_samples - 1, 0);
      Expr scaled =
          clamp(value, 0.0f, 1.0f) * cast<float>(max(curve_samples - 1, 1));
      Expr lower = clamp(cast<int>(floor(scaled)), 0, last);
      Expr upper = clamp(lower + 1, 0, last);
      Expr sampled_curve =
          lerp(curves(lower * 4 + channel), curves(upper * 4 + channel),
               scaled - floor(scaled));
      return select(curve_samples >= 2 && p(kApplyCurve) > 0.5f,
                    clamp(finite_or_zero(sampled_curve), 0.0f, 1.0f), value);
    };
    Expr leveled = apply_levels(display_rgb(x, y, c), kLevelsInBlack);
    leveled = apply_levels(leveled, kRgbLevelsBase + c * 5);
    Expr master_curve = curve_sample(leveled, 0);
    Func curved{"u5_curved"};
    curved(x, y, c) = curve_sample(master_curve, c + 1);

    Expr curved_max =
        max(curved(x, y, 0), max(curved(x, y, 1), curved(x, y, 2)));
    Expr curved_min =
        min(curved(x, y, 0), min(curved(x, y, 1), curved(x, y, 2)));
    Expr curved_chroma = curved_max - curved_min;
    Expr curved_lightness = (curved_max + curved_min) * 0.5f;
    Expr curved_saturation = select(
        curved_chroma <= 1e-6f, 0.0f,
        curved_chroma / max(1.0f - abs(curved_lightness * 2.0f - 1.0f), 1e-6f));
    Expr curved_hue =
        atan2(1.7320508f * (curved(x, y, 1) - curved(x, y, 2)),
              2.0f * curved(x, y, 0) - curved(x, y, 1) - curved(x, y, 2)) /
        6.2831853f;
    curved_hue = select(curved_hue < 0.0f, curved_hue + 1.0f, curved_hue);
    Expr hsl_hue_shift = 0.0f;
    Expr hsl_saturation = 1.0f;
    Expr hsl_lightness = 0.0f;
    constexpr float hsl_sector_centers_degrees[8] = {
        0.0f, 30.0f, 60.0f, 120.0f, 180.0f, 240.0f, 275.0f, 320.0f};
    for (int sector = 0; sector < 8; ++sector) {
      Expr center = hsl_sector_centers_degrees[sector] / 360.0f;
      Expr distance = abs(curved_hue - center);
      distance = min(distance, 1.0f - distance);
      Expr weight = clamp(1.0f - distance * 8.0f, 0.0f, 1.0f);
      weight = weight * weight * (3.0f - 2.0f * weight);
      hsl_hue_shift += weight *
                       clamp(p(kHslBase + sector * 3), -100.0f, 100.0f) *
                       0.35f / 360.0f;
      hsl_saturation += weight *
                        clamp(p(kHslBase + sector * 3 + 1), -100.0f, 100.0f) /
                        100.0f;
      hsl_lightness += weight *
                       clamp(p(kHslBase + sector * 3 + 2), -100.0f, 100.0f) /
                       100.0f * 0.25f;
    }
    Func hsl_controls{"u5_hsl_controls"};
    hsl_controls(x, y, c) = select(c == 0, hsl_hue_shift, c == 1,
                                   max(hsl_saturation, 0.0f), hsl_lightness);
    Expr adjusted_hsl_hue = wrap_unit(curved_hue + hsl_controls(x, y, 0));
    Expr adjusted_hsl_saturation =
        clamp(curved_saturation * hsl_controls(x, y, 1), 0.0f, 1.0f);
    Expr adjusted_hsl_lightness = clamp(
        curved_lightness + hsl_controls(x, y, 2) *
                               (1.0f - abs(curved_lightness * 2.0f - 1.0f)),
        0.0f, 1.0f);
    Func hsl_rgb{"u5_hsl_rgb"};
    hsl_rgb(x, y, c) = hsl_to_rgb_channel(
        adjusted_hsl_hue, adjusted_hsl_saturation, adjusted_hsl_lightness, c);

    Expr editor_max =
        max(hsl_rgb(x, y, 0), max(hsl_rgb(x, y, 1), hsl_rgb(x, y, 2)));
    Expr editor_min =
        min(hsl_rgb(x, y, 0), min(hsl_rgb(x, y, 1), hsl_rgb(x, y, 2)));
    Expr editor_chroma = editor_max - editor_min;
    Expr editor_lightness = (editor_max + editor_min) * 0.5f;
    Expr editor_saturation = select(
        editor_chroma <= 1e-6f, 0.0f,
        editor_chroma / max(1.0f - abs(editor_lightness * 2.0f - 1.0f), 1e-6f));
    Expr editor_hue =
        atan2(1.7320508f * (hsl_rgb(x, y, 1) - hsl_rgb(x, y, 2)),
              2.0f * hsl_rgb(x, y, 0) - hsl_rgb(x, y, 1) - hsl_rgb(x, y, 2)) /
        6.2831853f;
    editor_hue = select(editor_hue < 0.0f, editor_hue + 1.0f, editor_hue);
    Expr selection_union = 0.0f;
    Expr selection_hue_shift = 0.0f;
    Expr selection_saturation = 0.0f;
    Expr selection_lightness = 0.0f;
    Expr uniform_weight = 0.0f;
    Expr uniform_hue_delta = 0.0f;
    Expr uniform_saturation = 0.0f;
    for (int selection = 0; selection < 4; ++selection) {
      auto selection_value = [&](int component) {
        Expr sidecar = finite_or_zero(color_editor(selection * 12 + component));
        return select(selection < color_selection_count, sidecar,
                      p(kColorEditorBase + selection * 12 + component));
      };
      Expr active = clamp(selection_value(0), 0.0f, 1.0f);
      Expr center_hue = selection_value(1) / 360.0f;
      center_hue = center_hue - floor(center_hue);
      Expr center_saturation = clamp(selection_value(2) / 100.0f, 0.0f, 1.0f);
      Expr center_lightness = clamp(selection_value(3) / 100.0f, 0.0f, 1.0f);
      Expr hue_distance = abs(editor_hue - center_hue);
      hue_distance = min(hue_distance, 1.0f - hue_distance);
      Expr hue_inner = clamp(selection_value(4), 0.0f, 180.0f) / 360.0f;
      Expr hue_outer =
          hue_inner + max(clamp(selection_value(5) / 100.0f, 0.0f, 1.0f) / 6.0f,
                          1.0f / 360.0f);
      Expr hue_weight =
          1.0f - smooth_unit((hue_distance - hue_inner) /
                             max(hue_outer - hue_inner, 1.0f / 360.0f));
      Expr light_distance = abs(editor_lightness - center_lightness);
      Expr light_inner = clamp(selection_value(6) / 100.0f, 0.0f, 1.0f);
      Expr light_outer =
          light_inner +
          max(clamp(selection_value(7) / 100.0f, 0.0f, 1.0f) * 0.25f, 0.005f);
      Expr light_weight =
          1.0f - smooth_unit((light_distance - light_inner) /
                             max(light_outer - light_inner, 0.005f));
      Expr saturation_distance = abs(editor_saturation - center_saturation);
      Expr saturated_weight =
          1.0f - smooth_unit((saturation_distance - 0.12f) / 0.23f);
      saturated_weight =
          select(center_saturation > 0.25f,
                 min(saturated_weight,
                     smooth_unit((editor_saturation - 0.04f) / 0.10f)),
                 saturated_weight);
      Expr gray_weight =
          1.0f - smooth_unit((center_saturation - 0.15f) / 0.10f);
      Expr saturation_weight =
          select(editor_saturation < 0.04f, gray_weight, saturated_weight);
      Expr weight = active * hue_weight * light_weight * saturation_weight;
      selection_union = max(selection_union, weight);
      selection_hue_shift +=
          weight * clamp(selection_value(8), -100.0f, 100.0f) * 0.35f / 360.0f;
      selection_saturation +=
          weight * clamp(selection_value(9), -100.0f, 100.0f) / 100.0f;
      selection_lightness +=
          weight * clamp(selection_value(10), -100.0f, 100.0f) / 100.0f * 0.25f;
      Expr this_uniform =
          weight * clamp(selection_value(11) / 100.0f, 0.0f, 1.0f);
      uniform_weight += this_uniform;
      Expr center_hue_delta = center_hue - editor_hue;
      center_hue_delta = center_hue_delta - floor(center_hue_delta + 0.5f);
      uniform_hue_delta += this_uniform * center_hue_delta;
      uniform_saturation += this_uniform * center_saturation;
    }
    Expr uniform_mix = clamp(uniform_weight, 0.0f, 1.0f);
    uniform_hue_delta = uniform_hue_delta / max(uniform_weight, 1e-6f);
    Expr uniform_target_saturation =
        uniform_saturation / max(uniform_weight, 1e-6f);
    Func editor_controls{"u5_editor_controls"};
    editor_controls(x, y, c) =
        select(c == 0, selection_union, c == 1,
               selection_hue_shift + uniform_hue_delta * uniform_mix, c == 2,
               selection_saturation, c == 3, selection_lightness,
               select(uniform_weight > 1e-6f, uniform_target_saturation,
                      editor_saturation));
    Expr adjusted_editor_hue = wrap_unit(editor_hue + editor_controls(x, y, 1));
    Expr shifted_editor_saturation =
        clamp(editor_saturation * max(1.0f + editor_controls(x, y, 2), 0.0f),
              0.0f, 1.0f);
    Expr adjusted_editor_saturation =
        lerp(shifted_editor_saturation, editor_controls(x, y, 4), uniform_mix);
    Expr adjusted_editor_lightness = clamp(
        editor_lightness + editor_controls(x, y, 3) *
                               (1.0f - abs(editor_lightness * 2.0f - 1.0f)),
        0.0f, 1.0f);
    Func editor_rgb{"u5_editor_rgb"};
    editor_rgb(x, y, c) =
        hsl_to_rgb_channel(adjusted_editor_hue, adjusted_editor_saturation,
                           adjusted_editor_lightness, c);

    Expr grading_luma =
        clamp(editor_rgb(x, y, 0) * 0.2126f + editor_rgb(x, y, 1) * 0.7152f +
                  editor_rgb(x, y, 2) * 0.0722f,
              0.0f, 1.0f);
    Expr balance = clamp(p(kGradingBase + 10) / 100.0f, -1.0f, 1.0f);
    Expr blend = clamp(p(kGradingBase + 9) / 100.0f, 0.0f, 1.0f);
    Expr grading_pivot = clamp(0.5f + balance * 0.25f, 0.2f, 0.8f);
    Expr edge_sigma = 0.18f + blend * 0.25f;
    Expr middle_sigma = 0.22f + blend * 0.30f;
    Expr shadow_weight =
        exp(-(grading_luma * grading_luma) / (2.0f * edge_sigma * edge_sigma));
    Expr highlight_distance = 1.0f - grading_luma;
    Expr highlight_weight = exp(-(highlight_distance * highlight_distance) /
                                (2.0f * edge_sigma * edge_sigma));
    Expr middle_distance = grading_luma - grading_pivot;
    Expr mid_weight = exp(-(middle_distance * middle_distance) /
                          (2.0f * middle_sigma * middle_sigma));
    Expr grading_tint = 0.0f;
    for (int wheel = 0; wheel < 3; ++wheel) {
      int base = kGradingBase + wheel * 3;
      Expr wheel_weight = wheel == 0
                              ? shadow_weight
                              : (wheel == 1 ? mid_weight : highlight_weight);
      Expr wheel_hue = p(base) / 360.0f;
      Expr wheel_sat =
          clamp(p(base + 1) / 100.0f, 0.0f, 1.0f) * wheel_weight * 0.44f;
      Expr wheel_color = hsl_to_rgb_channel(wheel_hue, 1.0f, 0.5f, c) - 0.5f;
      grading_tint += wheel_sat * wheel_color;
      grading_tint +=
          clamp(p(base + 2) / 100.0f, -1.0f, 1.0f) * wheel_weight * 0.15f;
    }
    Func graded_rgb{"u5_graded_rgb"};
    graded_rgb(x, y, c) = editor_rgb(x, y, c) + grading_tint;

    Expr final_luma = graded_rgb(x, y, 0) * 0.2126f +
                      graded_rgb(x, y, 1) * 0.7152f +
                      graded_rgb(x, y, 2) * 0.0722f;
    Expr final_chroma =
        max(graded_rgb(x, y, 0),
            max(graded_rgb(x, y, 1), graded_rgb(x, y, 2))) -
        min(graded_rgb(x, y, 0), min(graded_rgb(x, y, 1), graded_rgb(x, y, 2)));
    Expr saturation = clamp(p(kSaturation) / 100.0f, -1.0f, 1.0f);
    Expr vibrance = clamp(p(kVibrance) / 100.0f, -1.0f, 1.0f);
    Expr color_factor =
        max(0.0f, 1.0f + saturation + vibrance * (1.0f - final_chroma));
    Expr saturated =
        select(saturation <= -0.999f, final_luma,
               final_luma + (graded_rgb(x, y, c) - final_luma) * color_factor);
    Func final_rgb{"u5_final_rgb"};
    final_rgb(x, y, c) =
        select(p(kColorEditorShowMask) > 0.5f, editor_controls(x, y, 0),
               clamp(finite_or_zero(saturated), 0.0f, 1.0f));

    Expr red8 = cast<uint32_t>(final_rgb(x, y, 0) * 255.0f + 0.5f);
    Expr green8 = cast<uint32_t>(final_rgb(x, y, 1) * 255.0f + 0.5f);
    Expr blue8 = cast<uint32_t>(final_rgb(x, y, 2) * 255.0f + 0.5f);
    Expr alpha8 =
        cast<uint32_t>(clamp(sampled(x, y, 3), 0.0f, 1.0f) * 255.0f + 0.5f);
    frame(x, y) = red8 | (green8 << 8) | (blue8 << 16) | (alpha8 << 24);

    source.dim(2).set_bounds(0, 4).set_stride(1);
    source.dim(0).set_stride(4);
    warp.dim(2).set_bounds(0, 2).set_stride(1);
    warp.dim(0).set_stride(2);
    local_masks.dim(2).set_bounds(0, 2).set_stride(1);
    local_masks.dim(0).set_stride(2);
    params.dim(0).set_bounds(0, kRenderParameterFloats);
    source.set_estimates({{0, 1024}, {0, 768}, {0, 4}});
    warp.set_estimates({{0, 512}, {0, 512}, {0, 2}});
    local_masks.set_estimates({{0, 512}, {0, 512}, {0, 2}});
    curves.set_estimates({{0, 1024}});
    color_editor.set_estimates({{0, 48}});
    params.set_estimates({{0, kRenderParameterFloats}});
    frame.set_estimates({{0, 1024}, {0, 768}});

    if (get_target().has_gpu_feature()) {
      Var xo{"xo"}, yo{"yo"}, xi{"xi"}, yi{"yi"};
      int tile_width = export_schedule
                           ? pixelmaster::schedule::kExportTileWidth
                           : pixelmaster::schedule::kPreviewTileWidth;
      int tile_height = export_schedule
                            ? pixelmaster::schedule::kExportTileHeight
                            : pixelmaster::schedule::kPreviewTileHeight;
      frame.gpu_tile(x, y, xo, yo, xi, yi, tile_width, tile_height,
                     TailStrategy::GuardWithIf);
      sampled.compute_at(frame, xi).bound(c, 0, 4).unroll(c);
      calibrated.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      global_tone.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      local_coverage.compute_at(frame, xi);
      local_exposed.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      local_tone.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      display_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      curved.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      hsl_controls.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      hsl_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      editor_controls.compute_at(frame, xi).bound(c, 0, 5).unroll(c);
      editor_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      graded_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
      final_rgb.compute_at(frame, xi).bound(c, 0, 3).unroll(c);
    } else {
      frame.vectorize(x, 8).parallel(y);
      sampled.compute_at(frame, y).bound(c, 0, 4).vectorize(x, 8).unroll(c);
      calibrated.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      global_tone.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      local_coverage.compute_at(frame, y).vectorize(x, 8);
      local_exposed.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(
          c);
      local_tone.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      display_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      curved.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      hsl_controls.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(
          c);
      hsl_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      editor_controls.compute_at(frame, y)
          .bound(c, 0, 5)
          .vectorize(x, 8)
          .unroll(c);
      editor_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      graded_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
      final_rgb.compute_at(frame, y).bound(c, 0, 3).vectorize(x, 8).unroll(c);
    }
  }
};

} // namespace

HALIDE_REGISTER_GENERATOR(RenderToneColor, pm_u5_render)
