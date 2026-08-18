#pragma once

#include "Halide.h"

namespace pixelmaster::graph {

using namespace Halide;

inline constexpr int kRenderParameterFloats = 256;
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

  Expr source_l = 0.8951f * source_white_x + 0.2664f - 0.1614f * source_white_z;
  Expr source_m =
      -0.7502f * source_white_x + 1.7135f + 0.0367f * source_white_z;
  Expr source_s = 0.0389f * source_white_x - 0.0685f + 1.0296f * source_white_z;
  Expr destination_l =
      0.8951f * destination_white_x + 0.2664f - 0.1614f * destination_white_z;
  Expr destination_m =
      -0.7502f * destination_white_x + 1.7135f + 0.0367f * destination_white_z;
  Expr destination_s =
      0.0389f * destination_white_x - 0.0685f + 1.0296f * destination_white_z;

  Expr xyz_x = 0.4124564f * red + 0.3575761f * green + 0.1804375f * blue;
  Expr xyz_y = 0.2126729f * red + 0.7151522f * green + 0.0721750f * blue;
  Expr xyz_z = 0.0193339f * red + 0.1191920f * green + 0.9503041f * blue;
  Expr cone_l = 0.8951f * xyz_x + 0.2664f * xyz_y - 0.1614f * xyz_z;
  Expr cone_m = -0.7502f * xyz_x + 1.7135f * xyz_y + 0.0367f * xyz_z;
  Expr cone_s = 0.0389f * xyz_x - 0.0685f * xyz_y + 1.0296f * xyz_z;
  cone_l *= destination_l / source_l;
  cone_m *= destination_m / source_m;
  cone_s *= destination_s / source_s;

  Expr adapted_x =
      0.9869929f * cone_l - 0.1470543f * cone_m + 0.1599627f * cone_s;
  Expr adapted_y =
      0.4323053f * cone_l + 0.5183603f * cone_m + 0.0492912f * cone_s;
  Expr adapted_z =
      -0.0085287f * cone_l + 0.0400428f * cone_m + 0.9684867f * cone_s;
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

inline Expr raw_default_mapped_luma(Expr luma) {
  // Scene-linear RAW view transform. The anchors are independent clean-room
  // calibration against the paired PixelCake and darktable default exports:
  // darken lifted low shadows, place the subject midtones, then roll bright
  // scene values into the display range. Raster sources bypass this function.
  // All coordinates are linear-light equivalents of display-sRGB anchors.
  constexpr float x0 = 0.00000000f, y0 = 0.00000000f;
  constexpr float x1 = 0.00367142f, y1 = 0.00147059f;
  constexpr float x2 = 0.00575395f, y2 = 0.00255418f;
  constexpr float x3 = 0.01065485f, y3 = 0.00564232f;
  constexpr float x4 = 0.01983697f, y4 = 0.01825751f;
  constexpr float x5 = 0.03373134f, y5 = 0.04658303f;
  constexpr float x6 = 0.09811617f, y6 = 0.12939102f;
  constexpr float x7 = 0.13998490f, y7 = 0.40779508f;
  constexpr float x8 = 0.28029409f, y8 = 0.68840608f;
  constexpr float x9 = 0.40376253f, y9 = 0.80333592f;
  constexpr float x10 = 1.00000000f, y10 = 1.00000000f;
  constexpr float d0 = 0.40055074f, d9 = 0.32984187f;
  constexpr float m1 = 0.45264817f, m2 = 0.56998129f;
  constexpr float m3 = 0.86397968f, m4 = 1.64151456f;
  constexpr float m5 = 1.57723192f, m6 = 2.15538633f;
  constexpr float m7 = 3.07502361f, m8 = 1.27040011f;
  constexpr float m9 = 0.48708615f;
  Expr value = clamp(finite_or_zero(luma), 0.0f, 1.0f);
  return select(
      value < x1, monotone_segment(value, x0, x1, y0, y1, d0, m1),
      value < x2, monotone_segment(value, x1, x2, y1, y2, m1, m2),
      value < x3, monotone_segment(value, x2, x3, y2, y3, m2, m3),
      value < x4, monotone_segment(value, x3, x4, y3, y4, m3, m4),
      value < x5, monotone_segment(value, x4, x5, y4, y5, m4, m5),
      value < x6, monotone_segment(value, x5, x6, y5, y6, m5, m6),
      value < x7, monotone_segment(value, x6, x7, y6, y7, m6, m7),
      value < x8, monotone_segment(value, x7, x8, y7, y8, m7, m8),
      value < x9, monotone_segment(value, x8, x9, y8, y9, m8, m9),
      monotone_segment(value, x9, x10, y9, y10, m9, d9));
}

inline Expr brightness_mapped_luma(Expr luma, Expr brightness) {
  Expr normalized = clamp(brightness / 100.0f, -1.0f, 1.0f);
  Expr magnitude = abs(normalized) * 2.0f;
  Expr gamma =
      select(normalized >= 0.0f, 1.0f / (1.0f + magnitude), 1.0f + magnitude);
  Expr bounded = max(luma, 0.0f);
  Expr mapped = select(bounded <= 1.0f, pow(bounded, gamma), bounded);
  return select(abs(normalized) < 1e-6f, bounded, mapped);
}

inline Expr contrast_mapped_luma(Expr luma, Expr contrast) {
  constexpr float pivot = 0.1845f;
  Expr exponent = pow(2.0f, slider_response(contrast) * 0.70f);
  return pivot * pow(max(luma, 1.0f / 65536.0f) / pivot, exponent);
}

inline Expr exposure_highlight_luma(Expr luma, Expr gain) {
  Expr rolloff_gain = max(gain, 1.0f);
  Expr baseline = clamp(luma / rolloff_gain, 0.0f, 1.0f);
  Expr compressed = 1.0f - (1.0f - baseline) / rolloff_gain;
  return min(max(luma, 0.0f), clamp(compressed, 0.0f, 1.0f));
}

} // namespace pixelmaster::graph
