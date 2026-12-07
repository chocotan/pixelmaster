#pragma once

#include "Halide.h"

namespace pixelmaster::graph {

using namespace Halide;

inline constexpr int kRenderParameterFloats = 1920;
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
inline constexpr int kPixCakeWbMatrixBase = 1759;
inline constexpr int kPixCakeWbEnabled = 1768;
inline constexpr int kSkinClarity = 1792;
inline constexpr int kSkinTranslucency = 1793;
inline constexpr int kSkinTonePreset = 1794;
inline constexpr int kSkinTonePresetAmount = 1795;
inline constexpr int kFaceHLSmooth = 1796;
inline constexpr int kFaceHLHigh = 1797;
inline constexpr int kFaceHLLow = 1798;
inline constexpr int kFaceMoisturize = 1799;
inline constexpr int kBodyMoisturize = 1800;
inline constexpr int kStereoHighlight = 1801;
inline constexpr int kStereoShadow = 1802;
inline constexpr int kBrowEnhance = 1803;
inline constexpr int kEyeMakeupEnhance = 1804;
inline constexpr int kEyeMakeupSat = 1805;
inline constexpr int kEyeMakeupLuma = 1806;
inline constexpr int kEyeMakeupStereo = 1807;
inline constexpr int kLipEnhance = 1808;
inline constexpr int kLipSat = 1809;
inline constexpr int kLipLuma = 1810;
inline constexpr int kLipStereo = 1811;
inline constexpr int kEyeBrightWhite = 1812;
inline constexpr int kEyeBrightHighlight = 1813;
inline constexpr int kEyeBrightPupil = 1814;
inline constexpr int kBodyHLSmooth = 1815;
inline constexpr int kBodyHLHigh = 1816;
inline constexpr int kBodyHLLow = 1817;
// Internal host-computed slots inside the 1920-float parameter block
// (populated by source_bridge.cpp; never part of external ABI).
inline constexpr int kInternalSkinMeanLuma = 1820;
inline constexpr int kInternalSkipClarity = 1821;
// 5 x 4 floats (4 person slots + 1 global fallback): {dL, da, db, conf} in CIELAB.
inline constexpr int kInternalBodyUnifyBase = 1824;
// 4 x 7 floats (per-person inverse affine into canonical 1000x1500 face template):
// {a00, a01, a02, a10, a11, a12, valid} mapping normalized image (nx, ny) -> (sx, sy).
inline constexpr int kInternalFacePoseBase = 1848;

inline Expr finite_or_zero(Expr value) {
  return select(is_nan(value) || abs(value) > 65504.0f, 0.0f, value);
}

inline Expr linear_to_srgb(Expr value) {
  value = max(value, 0.0f);
  return select(value <= 0.0031308f, value * 12.92f,
                1.055f * pow(value, 1.0f / 2.4f) - 0.055f);
}

inline Expr srgb_to_linear(Expr value) {
  value = clamp(value, 0.0f, 1.0f);
  return select(value <= 0.04045f, value / 12.92f,
                pow(max((value + 0.055f) / 1.055f, 0.0f), 2.4f));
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

// Hue-preserving RGB tone mapping helper returning 3 channel Exprs from a single
// scalar curve so max/min evaluations are never duplicated across R/G/B.
template <typename MapFn>
inline std::array<Expr, 3> pixcake_hue_preserve_rgb(Expr r, Expr g, Expr b,
                                                    MapFn &&map_scalar) {
  Expr cr = max(finite_or_zero(r), 0.0f);
  Expr cg = max(finite_or_zero(g), 0.0f);
  Expr cb = max(finite_or_zero(b), 0.0f);
  Expr mx = max(cr, max(cg, cb));
  Expr mn = min(cr, min(cg, cb));
  Expr mx1 = map_scalar(mx);
  Expr mn1 = map_scalar(mn);
  Expr span = mx - mn;
  Expr slope = select(span > 1e-6f, (mx1 - mn1) / max(span, 1e-6f), 0.0f);
  Expr r1 = max(finite_or_zero(select(span > 1e-6f, mn1 + (cr - mn) * slope, mx1)), 0.0f);
  Expr g1 = max(finite_or_zero(select(span > 1e-6f, mn1 + (cg - mn) * slope, mx1)), 0.0f);
  Expr b1 = max(finite_or_zero(select(span > 1e-6f, mn1 + (cb - mn) * slope, mx1)), 0.0f);
  return {r1, g1, b1};
}

// Linear Let-binding builder so closed-form tone curve helpers remain small DAGs
// instead of duplicating parameter subtrees inside Halide Simplifier / PTX codegen.
struct GraphLets {
  std::vector<std::pair<std::string, Expr>> defs;
  Expr bind(Expr e, const char *prefix = "pm_let") {
    std::string name = Internal::unique_name(prefix);
    Type ty = e.type();
    defs.emplace_back(std::move(name), std::move(e));
    return Internal::Variable::make(ty, defs.back().first);
  }
  Expr finish(Expr e) const {
    for (auto it = defs.rbegin(); it != defs.rend(); ++it) {
      e = Internal::Let::make(it->first, it->second, e);
    }
    return e;
  }
};

// Single 0..2 EV PixCake SIMDExposure Hermite shoulder pass in ProPhoto ei space.
inline Expr pixcake_hermite_2ev_pass(Expr x, Expr seg_ev) {
  GraphLets lets;
  Expr xc = lets.bind(clamp(finite_or_zero(x), 0.0f, 1.0f), "h2_x");
  Expr ev = lets.bind(clamp(seg_ev, 0.0f, 2.0f), "h2_ev");
  Expr g = lets.bind(pow(1.37035096f, ev), "h2_g");
  Expr xk = lets.bind(0.5f / max(g, 1.0f), "h2_xk");
  Expr dx = lets.bind(max(1.0f - xk, 1e-4f), "h2_dx");
  Expr s_end = max(0.10f, 1.0f / (1.0f + 12.0f * (g - 1.0f)));
  Expr u = lets.bind(pow(xc, 0.45454544f), "h2_u");
  Expr t = lets.bind(clamp((u - xk) / dx, 0.0f, 1.0f), "h2_t");
  Expr omt = lets.bind(1.0f - t, "h2_omt");
  Expr h = omt * omt * (0.5f * (1.0f + 2.0f * t) + g * dx * t) +
           t * t * ((3.0f - 2.0f * t) - s_end * dx * omt);
  Expr yg = select(u <= xk, g * u, h);
  Expr mapped = pow(clamp(yg, 0.0f, 1.0f), 2.2f);
  return lets.finish(select(ev <= 1e-5f, xc, mapped));
}

// Exact PixCake SIMDExposure (0x14671fef0 & 0x1453d4100) in ProPhoto ei space:
// positive EV chains up to three 2-EV Hermite shoulder passes; negative EV inverts
// up to 1 EV of the Hermite curve via 4 Newton steps followed by linear 2^-(|ev|-1).
inline Expr pixcake_exposure_scalar(Expr x, Expr ev) {
  GraphLets lets;
  Expr x_in = lets.bind(max(finite_or_zero(x), 0.0f), "exp_x");
  Expr xc = lets.bind(clamp(x_in, 0.0f, 1.0f), "exp_xc");
  Expr cev = lets.bind(clamp(ev, -5.0f, 5.0f), "exp_cev");
  // Positive EV: chained 2-EV Hermite shoulder passes (exact 0x14671fef0).
  Expr s1 = clamp(cev, 0.0f, 2.0f);
  Expr s2 = clamp(cev - 2.0f, 0.0f, 2.0f);
  Expr s3 = clamp(cev - 4.0f, 0.0f, 2.0f);
  Expr p1 = lets.bind(pixcake_hermite_2ev_pass(xc, s1), "exp_p1");
  Expr p2 = lets.bind(select(s2 > 1e-5f, pixcake_hermite_2ev_pass(p1, s2), p1), "exp_p2");
  Expr pos_val = select(s3 > 1e-5f, pixcake_hermite_2ev_pass(p2, s3), p2);
  // Negative EV: invert Hermite pass for min(1, -ev), then linear scale for remainder.
  Expr abs_neg = lets.bind(max(-cev, 0.0f), "exp_an");
  Expr inv_seg = lets.bind(min(abs_neg, 1.0f), "exp_is");
  Expr lin_seg = max(abs_neg - 1.0f, 0.0f);
  Expr g_inv = pow(1.37035096f, inv_seg);
  Expr y = lets.bind(clamp(xc / max(pow(g_inv, 2.2f), 1.0f), 0.0f, 1.0f), "exp_y0");
  for (int it = 0; it < 4; ++it) {
    Expr fy = lets.bind(pixcake_hermite_2ev_pass(y, inv_seg), "exp_fy");
    Expr y_hi = lets.bind(min(y + 1e-4f, 1.0f), "exp_yh");
    Expr fy_hi = pixcake_hermite_2ev_pass(y_hi, inv_seg);
    Expr df = max((fy_hi - fy) / max(y_hi - y, 1e-6f), 0.05f);
    y = lets.bind(clamp(y - (fy - xc) / df, 0.0f, 1.0f), "exp_yn");
  }
  Expr neg_val = y * pow(2.0f, -lin_seg);
  return lets.finish(
      select(abs(cev) <= 1e-5f, x_in, cev > 0.0f, pos_val, neg_val));
}

// Exact PixCake / Tuling Whites curve in ProPhoto ei space:
// negative whites: p = sqrt(3)^(-2w), y = x + (x^p - x) * x;
// positive whites: white-point stretch y = clamp(x * (1 + 1.25 * w * x^0.80), 0, 1).
inline Expr pixcake_whites_scalar(Expr x, Expr whites) {
  GraphLets lets;
  Expr x_in = lets.bind(max(finite_or_zero(x), 0.0f), "wh_x");
  Expr w = lets.bind(clamp(whites / 100.0f, -1.0f, 1.0f), "wh_w");
  Expr xc = lets.bind(clamp(x_in, 0.0f, 1.0f), "wh_xc");
  Expr p_neg = pow(1.7320508f, max(-2.0f * w, 0.0f));
  Expr y_neg = xc + (pow(max(xc, 1e-7f), p_neg) - xc) * xc;
  Expr y_pos =
      clamp(xc * (1.0f + 1.25f * max(w, 0.0f) * pow(max(xc, 1e-7f), 0.80f)),
            0.0f, 1.0f);
  Expr mapped = select(w < 0.0f, y_neg, y_pos);
  return lets.finish(select(abs(w) <= 1e-5f || x_in > 1.0f, x_in, mapped));
}

// Exact PixCake (0x14671fdad) / Tuling (p610_1 LrPreProcess) Blacks curve in ProPhoto ei:
// positive blacks: exp2 rational shadow lift; negative blacks: C1 quadratic toe (t = 0.04*|b|).
inline Expr pixcake_blacks_scalar(Expr x, Expr blacks) {
  GraphLets lets;
  Expr x_in = lets.bind(max(finite_or_zero(x), 0.0f), "bk_x");
  Expr bk = lets.bind(clamp(blacks / 100.0f, -1.0f, 1.0f), "bk_n");
  Expr xc = lets.bind(clamp(x_in, 0.0f, 1.0f), "bk_xc");
  Expr t_pos = lets.bind(max(bk, 0.0f), "bk_tp");
  Expr bp = min(3.0f, 4.0f - 2.0f * t_pos);
  Expr p = pow(2.0f, -bp);
  Expr q = pow(2.0f, -(4.0f * t_pos + bp));
  Expr r = ((xc + p) / (1.0f + p)) / max((xc + q) / (1.0f + q), 1e-6f) * xc;
  Expr y_pos = r + (xc - r) * xc;
  Expr bn = lets.bind(max(-bk, 0.0f), "bk_bn");
  Expr t_neg = lets.bind(0.04f * bn, "bk_tn");
  Expr m_neg = lets.bind(min(t_neg, 0.05f), "bk_mn");
  Expr s_neg = lets.bind(max(1.0f - t_neg, 1e-4f), "bk_sn");
  Expr k_neg = 1.0f / (4.0f * max(m_neg, 0.0004f) * s_neg);
  Expr pivot = 2.0f * m_neg;
  Expr y_neg = select(xc >= pivot, max((xc - t_neg) / s_neg, 0.0f),
                      k_neg * xc * xc);
  Expr mapped = clamp(select(bk > 0.0f, y_pos, y_neg), 0.0f, 1.0f);
  return lets.finish(select(abs(bk) <= 1e-5f || x_in > 1.0f, x_in, mapped));
}

inline Expr pixcake_contrast_scalar(Expr x, Expr contrast) {
  GraphLets lets;
  Expr x_in = lets.bind(x, "con_x");
  Expr c = lets.bind(clamp(contrast / 100.0f, -1.0f, 1.0f), "con_c");
  // Pivot 0.18 middle gray: gamma_mid = -ln(2)/ln(0.18), inv_gamma_mid = 1/gamma_mid.
  constexpr float kGammaMid = 0.40421566f;
  constexpr float kInvGammaMid = 2.4739269f;
  Expr xc = clamp(x_in, 0.0f, 1.0f);
  Expr u = lets.bind(pow(max(xc, 0.0f), kGammaMid), "con_u");
  Expr lo_half = lets.bind(u <= 0.5f, "con_lo");
  // Positive contrast: C1 piecewise quadratic S-curve locked at 0, 0.5, 1.
  Expr d_quad = select(lo_half, 4.0f * (u - 0.25f), 4.0f * (u - 0.75f));
  Expr s_quad = select(lo_half, d_quad * d_quad - 1.0f, 1.0f - d_quad * d_quad);
  Expr u_pos = u + 0.095f * c * s_quad;
  // Negative contrast: hyperbolic compression toward 0.5 pivot locked at 0, 0.5, 1.
  Expr a = lets.bind(exp(min(c, 0.0f)), "con_a");
  Expr du = lets.bind(select(lo_half, u, u - 0.5f), "con_du");
  Expr base = select(lo_half, 0.0f, 0.5f);
  Expr num = select(lo_half, 0.5f, 0.5f * a) * du;
  Expr den =
      select(lo_half, 0.5f * a - (a - 1.0f) * du, (a - 1.0f) * du + 0.5f);
  Expr u_neg = base + num / max(den, 1e-5f);
  Expr u_out = clamp(select(c > 0.0f, u_pos, u_neg), 0.0f, 1.0f);
  Expr mapped = pow(u_out, kInvGammaMid);
  return lets.finish(select(abs(c) <= 1e-5f || x_in > 1.0f, x_in, mapped));
}

// Endpoint-locked Möbius brightness in display-encoded space with HSV
// saturation preservation (75% mapped saturation + 25% original saturation).
inline std::array<Expr, 3> pixcake_brightness_rgb(Expr r, Expr g, Expr b,
                                                  Expr brightness) {
  GraphLets lets;
  Expr r_in = lets.bind(r, "br_r");
  Expr g_in = lets.bind(g, "br_g");
  Expr b_in = lets.bind(b, "br_b");
  Expr b_norm = lets.bind(clamp(brightness / 100.0f, -1.0f, 1.0f), "br_bn");
  Expr active = lets.bind(abs(b_norm) > 1e-5f, "br_act");
  Expr k = lets.bind(exp(b_norm * 1.8f), "br_k");
  Expr km1 = lets.bind(k - 1.0f, "br_km1");
  Expr sr = lets.bind(linear_to_srgb(clamp(r_in, 0.0f, 1.0f)), "br_sr");
  Expr sg = lets.bind(linear_to_srgb(clamp(g_in, 0.0f, 1.0f)), "br_sg");
  Expr sb = lets.bind(linear_to_srgb(clamp(b_in, 0.0f, 1.0f)), "br_sb");
  Expr r1 = lets.bind((k * sr) / max(km1 * sr + 1.0f, 1e-5f), "br_r1");
  Expr g1 = lets.bind((k * sg) / max(km1 * sg + 1.0f, 1e-5f), "br_g1");
  Expr b1 = lets.bind((k * sb) / max(km1 * sb + 1.0f, 1e-5f), "br_b1");
  Expr mx0 = lets.bind(max(sr, max(sg, sb)), "br_mx0");
  Expr mn0 = min(sr, min(sg, sb));
  Expr mx1 = lets.bind(max(r1, max(g1, b1)), "br_mx1");
  Expr mn1 = min(r1, min(g1, b1));
  Expr sat0 = 1.0f - mn0 / (mx0 + 1e-6f);
  Expr sat1 = 1.0f - mn1 / (mx1 + 1e-6f);
  Expr sat_out = lets.bind(0.75f * sat1 + 0.25f * sat0, "br_sat");
  Expr span0 = lets.bind(mx0 - mn0, "br_sp0");
  auto finish_ch = [&](Expr orig_c, Expr sc) {
    Expr out_s = clamp(
        select(span0 > 1e-6f,
               mx1 * (1.0f - sat_out * (mx0 - sc) / max(span0, 1e-6f)), mx1),
        0.0f, 1.0f);
    Expr out_lin = select(orig_c > 1.0f, orig_c, srgb_to_linear(out_s));
    return lets.finish(
        select(active, max(finite_or_zero(out_lin), 0.0f), orig_c));
  };
  return {finish_ch(r_in, sr), finish_ch(g_in, sg), finish_ch(b_in, sb)};
}

// Log-luminance Highlights and Shadows mapping with soft boundary rolloff
// near black/white, matching live WebGL2 preview curves cleanly without halos.
inline Expr pixcake_tonemap_hl_sh_luma(Expr luma, Expr guide_luma,
                                       Expr guide_base_luma, Expr low_ev,
                                       Expr median_ev, Expr high_ev,
                                       Expr highlights, Expr shadows) {
  (void)guide_base_luma;
  GraphLets lets;
  Expr l_in = lets.bind(luma, "hl_l");
  Expr h = lets.bind(clamp(highlights / 100.0f, -1.0f, 1.0f), "hl_h");
  Expr s = lets.bind(clamp(shadows / 100.0f, -1.0f, 1.0f), "hl_s");
  constexpr float kEps = 1.0f / 4096.0f;
  constexpr float kLn2 = 0.69314718056f;
  Expr log_l = lets.bind(log(max(finite_or_zero(l_in), 0.0f) + kEps), "hl_ll");
  Expr log_g =
      lets.bind(log(max(finite_or_zero(guide_luma), 0.0f) + kEps), "hl_lg");

  Expr low_a = min(low_ev, median_ev - 2.0f) * kLn2;
  Expr med_a = lets.bind(median_ev * kLn2, "hl_ma");
  Expr high_a = max(high_ev, median_ev + 2.0f) * kLn2;
  Expr u = lets.bind(
      select(log_g <= med_a,
             0.5f * clamp((log_g - low_a) / max(med_a - low_a, 1e-4f), 0.0f,
                          1.0f),
             0.5f + 0.5f * clamp((log_g - med_a) / max(high_a - med_a, 1e-4f),
                                 0.0f, 1.0f)),
      "hl_u");
  Expr u2 = lets.bind(u * u, "hl_u2");
  Expr u4 = u2 * u2;
  Expr u8 = u4 * u4;
  Expr iu = lets.bind(1.0f - u, "hl_iu");
  Expr iu2 = lets.bind(iu * iu, "hl_iu2");
  Expr iu3 = lets.bind(iu * iu2, "hl_iu3");
  Expr iu4 = iu2 * iu2;
  Expr iu8 = iu4 * iu4;

  Expr w_hi = lets.bind(select(h < 0.0f, u2 * (1.0f - 0.35f * u8), u2), "hl_wh");
  Expr w_sh =
      lets.bind(select(s > 0.0f, iu3 * (0.5f + 0.5f * (1.0f - iu8)), iu3),
                "hl_ws");
  Expr delta = lets.bind(h * 0.95f * w_hi + s * 1.35f * w_sh, "hl_d");

  // Soft log-space boundary damping near logL=0 (white) and logL=-12 (black).
  Expr pos_t =
      clamp((log_l + 1.35f * delta) / max(1.35f * delta, 1e-5f), 0.0f, 1.0f);
  Expr neg_t = clamp(
      (-12.0f - 1.35f * delta - log_l) / max(-1.35f * delta, 1e-5f), 0.0f, 1.0f);
  Expr damped = select(delta > 0.0f && log_l > -1.35f * delta,
                       delta * (1.0f - pos_t * pos_t),
                       delta < 0.0f && log_l < -12.0f - 1.35f * delta,
                       delta * (1.0f - neg_t * neg_t), delta);
  Expr mapped = max(exp(log_l + damped) - kEps, 0.0f);
  return lets.finish(
      select(abs(h) <= 1e-5f && abs(s) <= 1e-5f, l_in, mapped));
}

} // namespace pixelmaster::graph
