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

inline Expr bounded_highlight_shoulder(Expr value, Expr strength) {
  constexpr float knee = 0.60f;
  constexpr float headroom = 1.0f - knee;
  Expr distance = max(value - knee, 0.0f);
  Expr shoulder = select(value <= knee, max(value, 0.0f),
                         knee + headroom * (1.0f - exp(-distance / headroom)));
  return lerp(clamp(value, 0.0f, 1.0f), shoulder, clamp(strength, 0.0f, 1.0f));
}

inline Expr exposure_highlight_rolloff(Expr value, Expr gain) {
  Expr rolloff_gain = max(gain, 1.0f);
  Expr baseline = clamp(value / rolloff_gain, 0.0f, 1.0f);
  Expr compressed = 1.0f - (1.0f - baseline) / rolloff_gain;
  return min(max(value, 0.0f), clamp(compressed, 0.0f, 1.0f));
}

} // namespace pixelmaster::graph
