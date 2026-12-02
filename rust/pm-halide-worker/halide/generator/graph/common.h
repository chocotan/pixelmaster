#pragma once

#include "Halide.h"

namespace pixelmaster::graph {

using namespace Halide;

inline constexpr int kRenderParameterFloats = 1792;
inline constexpr int kExposure = 0;
inline constexpr int kContrast = 1;
inline constexpr int kHighlights = 2;
inline constexpr int kShadows = 3;
inline constexpr int kWhites = 4;
inline constexpr int kBlacks = 5;
inline constexpr int kKelvin = 6;
inline constexpr int kTemperature = 7;
inline constexpr int kTint = 8;
inline constexpr int kLevelsInBlack = 9;
inline constexpr int kBrightness = 14;
inline constexpr int kSaturation = 15;
inline constexpr int kVibrance = 16;
inline constexpr int kApplyCurve = 17;
inline constexpr int kLocalMask = 18;
inline constexpr int kLocalExposure = 19;
inline constexpr int kLocalContrast = 20;
inline constexpr int kLocalHighlights = 21;
inline constexpr int kLocalShadows = 22;
inline constexpr int kLocalWhites = 23;
inline constexpr int kLocalBlacks = 24;
inline constexpr int kLocalBrightness = 25;
inline constexpr int kLocalVibrance = 26;
inline constexpr int kLocalSaturation = 27;
inline constexpr int kGradingBase = 28;
inline constexpr int kCalibrationBase = 39;
inline constexpr int kHslBase = 45;
inline constexpr int kColorEditorBase = 69;
inline constexpr int kColorEditorShowMask = 117;
inline constexpr int kRgbLevelsBase = 118;
inline constexpr int kCalibrationMatrixBase = 133;
inline constexpr int kCalibrationMatrixEnabled = 142;
inline constexpr int kTexture = 143;
inline constexpr int kClarity = 144;
inline constexpr int kDehaze = 145;
inline constexpr int kSharpen = 146;
inline constexpr int kNoiseReduction = 147;
inline constexpr int kSharpenRadius = 148;
inline constexpr int kSharpenDetail = 149;
inline constexpr int kColorNoise = 150;
inline constexpr int kLocalTexture = 151;
inline constexpr int kLocalClarity = 152;
inline constexpr int kLocalDehaze = 153;
inline constexpr int kSkinSmooth = 154;
inline constexpr int kBlemish = 155;
inline constexpr int kKeepTexture = 156;
inline constexpr int kDeoil = 157;
inline constexpr int kSkinTexture = 158;
inline constexpr int kSkinGlow = 159;
inline constexpr int kSkinWhiten = 160;
inline constexpr int kSkinRuddy = 161;
inline constexpr int kFaceBright = 162;
inline constexpr int kFaceSkinUniform = 163;
inline constexpr int kGrainAmount = 164;
inline constexpr int kGrainSize = 165;
inline constexpr int kVignette = 166;
inline constexpr int kVignetteMid = 167;
inline constexpr int kToneLowEv = 168;
inline constexpr int kToneMedianEv = 169;
inline constexpr int kToneHighEv = 170;
inline constexpr int kLocalSemantic = 171;
inline constexpr int kSourceRawDefaults = 172;
inline constexpr int kRawDefaultGain = 173;
inline constexpr int kLocalAdjustmentCount = 174;
inline constexpr int kLocalAdjustmentBank = 175;
inline constexpr int kLocalAdjustmentSemantics = 17;
inline constexpr int kLocalAdjustmentAiRecords = 102;
inline constexpr int kLocalAdjustmentMaxRecords = 110;
inline constexpr int kLocalToneChannels = 68;
inline constexpr int kLocalAdjustmentRecordValues = 13;
inline constexpr int kLocalAdjustmentValues = 12;
inline constexpr int kBodySkinUniform = 1605;
inline constexpr int kDarkCircle = 1606;
inline constexpr int kTeethWhite = 1607;
inline constexpr int kEyeBright = 1608;
inline constexpr int kEyeRed = 1609;
inline constexpr int kNeutralGrayStereoscopic = 1742;
inline constexpr int kTeethBrightness = 1743;
inline constexpr int kTeethDesaturation = 1744;
inline constexpr int kSkinTemperature = 1745;
inline constexpr int kSkinTint = 1746;
inline constexpr int kSilkworm = 1747;
inline constexpr int kBodySlim = 1748;
inline constexpr int kLongLegs = 1749;
inline constexpr int kFade = 1750;
inline constexpr int kSoftGlow = 1751;
inline constexpr int kPortraitBlur = 1752;
inline constexpr int kColorDispersion = 1753;
inline constexpr int kRadialBlur = 1754;
inline constexpr int kDistortion = 1755;
inline constexpr int kChromaticAberration = 1756;
inline constexpr int kKeystoneV = 1757;
inline constexpr int kKeystoneH = 1758;

inline Expr finite_or_zero(Expr value) {
  return select(is_nan(value) || abs(value) > 65504.0f, 0.0f, value);
}

inline Expr linear_to_srgb(Expr value) {
  value = max(value, 0.0f);
  return select(value <= 0.0031308f, value * 12.92f,
                1.055f * pow(value, 1.0f / 2.4f) - 0.055f);
}

inline Expr smooth_unit(Expr value) {
  Expr t = clamp(value, 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
}

inline Expr wrap_unit(Expr value) { return value - floor(value); }

inline Expr hsl_to_rgb_channel(Expr hue, Expr saturation, Expr lightness,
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

inline Expr monotone_tangent(Expr left, Expr right) {
  return select(left <= 0.0f || right <= 0.0f, 0.0f,
                2.0f * left * right / (left + right));
}

inline Expr monotone_segment(Expr value, float x0, float x1, Expr y0, Expr y1,
                             Expr m0, Expr m1) {
  const float width = x1 - x0;
  Expr t = clamp((value - x0) / width, 0.0f, 1.0f);
  Expr t2 = t * t;
  Expr t3 = t2 * t;
  return (2.0f * t3 - 3.0f * t2 + 1.0f) * y0 +
         (t3 - 2.0f * t2 + t) * width * m0 + (-2.0f * t3 + 3.0f * t2) * y1 +
         (t3 - t2) * width * m1;
}

inline Expr slider_response(Expr value) {
  Expr normalized = clamp(value / 100.0f, -1.0f, 1.0f);
  return normalized * (0.65f + 0.35f * abs(normalized));
}

inline Expr positive_log2(Expr value) {
  constexpr float inverse_ln_two = 1.4426950408889634f;
  return log(max(finite_or_zero(value), 1.0f / 65536.0f)) * inverse_ln_two;
}

inline Expr white_point_x(Expr kelvin) {
  Expr k = clamp(kelvin, 1667.0f, 25000.0f);
  return select(k < 4000.0f,
                -0.2661239e9f / (k * k * k) - 0.2343589e6f / (k * k) +
                    0.8776956e3f / k + 0.179910f,
                k <= 7000.0f,
                -4.6070e9f / (k * k * k) + 2.9678e6f / (k * k) +
                    0.09911e3f / k + 0.244063f,
                -2.0064e9f / (k * k * k) + 1.9018e6f / (k * k) +
                    0.24748e3f / k + 0.237040f);
}

inline Expr white_point_y(Expr kelvin, Expr x) {
  Expr k = clamp(kelvin, 1667.0f, 25000.0f);
  return select(k < 4000.0f,
                -1.1063814f * x * x * x - 1.34811020f * x * x +
                    2.18555832f * x - 0.20219683f,
                -3.0f * x * x + 2.87f * x - 0.275f);
}

inline Expr white_balance_channel(Expr red, Expr green, Expr blue, Expr channel,
                                  Expr kelvin, Expr temperature,
                                  Expr tint_value) {
  Expr raw_kelvin = kelvin > 0.0f;
  Expr reference_kelvin = select(raw_kelvin, 6500.0f, 5250.0f);
  Expr relative_kelvin =
      1000000.0f /
      (1000000.0f / 5250.0f - 80.0f * clamp(temperature / 100.0f, -1.0f, 1.0f));
  Expr source_kelvin =
      select(raw_kelvin, clamp(kelvin, 1667.0f, 25000.0f), relative_kelvin);
  Expr tint = clamp(tint_value / 100.0f, -1.0f, 1.0f);

  Expr source_x = white_point_x(source_kelvin) - tint * 0.02f;
  Expr source_y =
      white_point_y(source_kelvin, white_point_x(source_kelvin)) + tint * 0.05f;
  Expr destination_x = white_point_x(reference_kelvin);
  Expr destination_y = white_point_y(reference_kelvin, destination_x);
  Expr source_white_x = source_x / source_y;
  Expr source_white_z = (1.0f - source_x - source_y) / source_y;
  Expr destination_white_x = destination_x / destination_y;
  Expr destination_white_z =
      (1.0f - destination_x - destination_y) / destination_y;

  Expr source_l =
      0.401288f * source_white_x + 0.650173f - 0.051461f * source_white_z;
  Expr source_m =
      -0.250268f * source_white_x + 1.204414f + 0.045854f * source_white_z;
  Expr source_s =
      -0.002079f * source_white_x + 0.048952f + 0.953127f * source_white_z;
  Expr destination_l = 0.401288f * destination_white_x + 0.650173f -
                       0.051461f * destination_white_z;
  Expr destination_m = -0.250268f * destination_white_x + 1.204414f +
                       0.045854f * destination_white_z;
  Expr destination_s = -0.002079f * destination_white_x + 0.048952f +
                       0.953127f * destination_white_z;

  Expr xyz_x = 0.4124564f * red + 0.3575761f * green + 0.1804375f * blue;
  Expr xyz_y = 0.2126729f * red + 0.7151522f * green + 0.0721750f * blue;
  Expr xyz_z = 0.0193339f * red + 0.1191920f * green + 0.9503041f * blue;
  Expr cone_l = 0.401288f * xyz_x + 0.650173f * xyz_y - 0.051461f * xyz_z;
  Expr cone_m = -0.250268f * xyz_x + 1.204414f * xyz_y + 0.045854f * xyz_z;
  Expr cone_s = -0.002079f * xyz_x + 0.048952f * xyz_y + 0.953127f * xyz_z;
  cone_l *= destination_l / source_l;
  cone_m *= destination_m / source_m;
  cone_s *= destination_s / source_s;

  Expr adapted_x =
      1.8620679f * cone_l - 1.0112546f * cone_m + 0.1491868f * cone_s;
  Expr adapted_y =
      0.3875265f * cone_l + 0.6214474f * cone_m - 0.0089740f * cone_s;
  Expr adapted_z =
      -0.0158415f * cone_l - 0.0341229f * cone_m + 1.0499644f * cone_s;
  Expr output_red =
      3.2404542f * adapted_x - 1.5371385f * adapted_y - 0.4985314f * adapted_z;
  Expr output_green =
      -0.9692660f * adapted_x + 1.8760108f * adapted_y + 0.0415560f * adapted_z;
  Expr output_blue =
      0.0556434f * adapted_x - 0.2040259f * adapted_y + 1.0572252f * adapted_z;
  return max(finite_or_zero(select(channel == 0, output_red, channel == 1,
                                   output_green, output_blue)),
             0.0f);
}

inline Expr tone_zone_correction_ev(Expr guide_luma, Expr low_ev,
                                    Expr median_ev, Expr high_ev,
                                    Expr highlights, Expr shadows, Expr whites,
                                    Expr blacks) {
  Expr low_anchor = min(low_ev, median_ev - 2.0f);
  Expr high_anchor = max(high_ev, median_ev + 2.0f);
  Expr low_span = median_ev - low_anchor;
  Expr high_span = high_anchor - median_ev;
  Expr guide_ev = positive_log2(guide_luma);
  Expr position = select(
      guide_ev <= median_ev,
      0.5f * clamp((guide_ev - low_anchor) / low_span, 0.0f, 1.0f),
      0.5f + 0.5f * clamp((guide_ev - median_ev) / high_span, 0.0f, 1.0f));

  constexpr float x0 = 0.00f;
  constexpr float x1 = 0.12f;
  constexpr float x2 = 0.28f;
  constexpr float x3 = 0.50f;
  constexpr float x4 = 0.72f;
  constexpr float x5 = 0.88f;
  constexpr float x6 = 1.00f;
  Expr black_response = slider_response(blacks);
  Expr shadow_response = slider_response(shadows);
  Expr highlight_response = slider_response(highlights);
  Expr white_response = slider_response(whites);

  // Each basic-tone control bends several neighboring EV anchors. This keeps
  // the Lightroom-style endpoint distinction (shadows/highlights do not move
  // pure black/white). Darktable's smooth, overlapping EV neighborhoods
  // motivate the semantics; the spline and constants here are independent.
  // Full-scale slider travel now maps near darktable toneequal node strength
  // (up to ~2 EV at the owned anchor) instead of the earlier ~0.6 EV.
  Expr y0 = x0 + black_response * 0.200f;
  Expr y1 = x1 + black_response * 0.153f + shadow_response * 0.100f;
  Expr y2 = x2 + black_response * 0.070f + shadow_response * 0.250f;
  Expr y3 = x3 + black_response * 0.017f + shadow_response * 0.112f +
            highlight_response * 0.158f + white_response * 0.015f;
  Expr y4 = x4 + shadow_response * 0.020f + highlight_response * 0.350f +
            white_response * 0.050f;
  Expr y5 = x5 + highlight_response * 0.140f + white_response * 0.100f;
  Expr y6 = x6 + white_response * 0.160f;
  // Opposing zone sliders (e.g. shadows up + highlights down) can invert
  // anchor order before the spline runs. Enforce non-decreasing anchors with
  // a forward running maximum; identity input keeps every anchor unchanged,
  // and single-zone inputs never invert because each zone decays monoton
  // toward its neighbors. (independently derived; isotonic-style guard)
  y1 = max(y1, y0);
  y2 = max(y2, y1);
  y3 = max(y3, y2);
  y4 = max(y4, y3);
  y5 = max(y5, y4);
  y6 = max(y6, y5);
  Expr d0 = (y1 - y0) / (x1 - x0);
  Expr d1 = (y2 - y1) / (x2 - x1);
  Expr d2 = (y3 - y2) / (x3 - x2);
  Expr d3 = (y4 - y3) / (x4 - x3);
  Expr d4 = (y5 - y4) / (x5 - x4);
  Expr d5 = (y6 - y5) / (x6 - x5);
  Expr m1 = monotone_tangent(d0, d1);
  Expr m2 = monotone_tangent(d1, d2);
  Expr m3 = monotone_tangent(d2, d3);
  Expr m4 = monotone_tangent(d3, d4);
  Expr m5 = monotone_tangent(d4, d5);
  Expr mapped =
      select(position < x1, monotone_segment(position, x0, x1, y0, y1, d0, m1),
             position < x2, monotone_segment(position, x1, x2, y1, y2, m1, m2),
             position < x3, monotone_segment(position, x2, x3, y2, y3, m2, m3),
             position < x4, monotone_segment(position, x3, x4, y3, y4, m3, m4),
             position < x5, monotone_segment(position, x4, x5, y4, y5, m4, m5),
             monotone_segment(position, x5, x6, y5, y6, m5, d5));
  auto position_ev = [&](Expr normalized_position) {
    Expr centered = (normalized_position - 0.5f) * 2.0f;
    return median_ev + select(normalized_position < 0.5f, centered * low_span,
                              centered * high_span);
  };
  return clamp(position_ev(mapped) - position_ev(position), -2.0f, 2.0f);
}

inline Expr raw_default_mapped_luma(Expr luma, Expr gain) {
  // Scene-referred RAW view transform matching darktable's defaults: the
  // exposure module's reload_defaults (src/iop/exposure.c) applies +0.7 EV
  // plus the camera BaselineExposure compensation (dng_levels in LibRaw,
  // passed in via the `gain` parameter = 2^(0.7+bias)) before sigmoid
  // (src/iop/sigmoid.c: middle grey 0.1845, contrast 1.5, skew 0, white
  // target 100%, black target 0.0152%). film_fog and paper_exposure are the
  // closed-form constants darktable's commit_params derives from those
  // presets. RGB ratios are restored by the caller.
  constexpr float film_power = 1.5f;
  constexpr float paper_power = 1.0f;
  constexpr float film_fog = 0.0014263709f;
  constexpr float paper_exposure = 0.35435542f;
  constexpr float exposure_black = -0.000244140625f; // exposure.c default
  // darktable exposure.c: out = (in - black) / (white - black),
  // white = 2^(-exposure). `gain` carries that white level.
  Expr applied_white = select(gain > 0.01f, gain, 0.61557221f); // 2^(-0.7)
  Expr scene = max(finite_or_zero(luma) - exposure_black, 0.0f) /
               max(applied_white - exposure_black, 1.0f / 65536.0f);
  Expr film_response = pow(film_fog + scene, film_power);
  return clamp(pow(film_response / (paper_exposure + film_response),
                   paper_power),
               0.0f, 1.0f);
}

inline Expr brightness_mapped_luma(Expr luma, Expr brightness) {
  // darktable colorbalancergb "global luminance" semantics: an ADDITIVE
  // offset anchored to middle grey. This is deliberately not exposure's
  // multiplicative EV gain - lifting blacks produces a fade and whites
  // compress into the display rolloff instead of scaling uniformly.
  Expr normalized = clamp(brightness / 100.0f, -1.0f, 1.0f);
  return max(finite_or_zero(luma) + normalized * 0.1845f, 0.0f);
}

inline Expr contrast_mapped_luma(Expr luma, Expr contrast) {
  constexpr float pivot = 0.1845f;
  Expr exponent = pow(2.0f, slider_response(contrast) * 0.70f);
  return pivot * pow(max(luma, 1.0f / 65536.0f) / pivot, exponent);
}

inline Expr lightcraft_display_shoulder(Expr luma) {
  // LightCraft ToneMap::display_hdr SDR shoulder (MIT, b70ae174).
  // Copyright (c) 2026 ArtCraft Team and the LightCraft contributors.
  Expr value = max(finite_or_zero(luma), 0.0f);
  Expr d = clamp(value - 0.95f, 0.0f, 0.1f);
  Expr shoulder = 0.95f + d - d * d / 0.2f;
  return clamp(select(value > 0.95f, shoulder, value), 0.0f, 1.0f);
}

inline Expr exposure_highlight_luma(Expr luma, Expr gain) {
  // Keep source-white separation through positive exposure, then apply the
  // upstream shoulder with its white endpoint normalized back to 1. Neutral
  // exposure remains identity; applying the short SDR shoulder to unbounded
  // exposed luminance alone would clip every source highlight above 1.05.
  Expr rolloff_gain = max(gain, 1.0f);
  Expr baseline = clamp(luma / rolloff_gain, 0.0f, 1.0f);
  Expr compressed = 1.0f - (1.0f - baseline) / rolloff_gain;
  Expr value = min(max(luma, 0.0f), clamp(compressed, 0.0f, 1.0f));
  Expr shaped = clamp(lightcraft_display_shoulder(value) / 0.9875f, 0.0f, 1.0f);
  // Fade the endpoint-normalized shoulder in continuously at EV=0.
  return lerp(value, shaped, clamp(gain - 1.0f, 0.0f, 1.0f));
}

} // namespace pixelmaster::graph
