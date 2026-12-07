#pragma once

// Named parameter slot constants for the 1920-float Halide render parameter block.
// Kept in 1:1 parity with `generator/graph/common.h` and `pm-render-contract` so
// `source_bridge.cpp` never embeds raw numeric slot indices.
namespace pixelmaster::runtime::slots {

inline constexpr int kRenderParameterFloats = 1920;

// Local adjustment bank geometry
inline constexpr int kLocalAdjustmentSemantics = 17;
inline constexpr int kLocalAdjustmentRecords = 110;
inline constexpr int kLocalAdjustmentAiRecords = 102;
inline constexpr int kLocalToneChannels = 68;
inline constexpr int kLocalAdjustmentRecordValues = 13;

// Legacy single-record local adjustment slots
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
inline constexpr int kLocalTexture = 151;
inline constexpr int kLocalClarity = 152;
inline constexpr int kLocalDehaze = 153;
inline constexpr int kLocalSemantic = 171;
inline constexpr int kLocalAdjustmentCount = 174;
inline constexpr int kLocalAdjustmentBank = 175;

// Tone statistics & global detail/noise slots
inline constexpr int kDehaze = 145;
inline constexpr int kNoiseReduction = 147;
inline constexpr int kColorNoise = 150;
inline constexpr int kToneLowEv = 168;
inline constexpr int kToneMedianEv = 169;
inline constexpr int kToneHighEv = 170;

// Portrait beauty & retouch slots
inline constexpr int kSkinSmooth = 154;
inline constexpr int kBlemish = 155;
inline constexpr int kKeepTexture = 156;
inline constexpr int kDeoil = 157;
inline constexpr int kSkinTexture = 158;
inline constexpr int kSkinGlow = 159;
inline constexpr int kFaceBright = 162;
inline constexpr int kFaceSkinUniform = 163;
inline constexpr int kBodySkinUniform = 1605;
inline constexpr int kDarkCircle = 1606;
inline constexpr int kEyeBright = 1608;
inline constexpr int kEyeRed = 1609;

// Denoise, HDR & lens/composition upstream slots
inline constexpr int kCropLeft = 1727;
inline constexpr int kCropTop = 1728;
inline constexpr int kCropRight = 1729;
inline constexpr int kCropBottom = 1730;
inline constexpr int kAiDenoiseAmount = 1732;
inline constexpr int kHdrAuthorized = 1733;
inline constexpr int kHdrOutputEnabled = 1741;
inline constexpr int kNeutralGrayStereoscopic = 1742;
inline constexpr int kLongLegs = 1749;
inline constexpr int kPortraitBlur = 1752;
inline constexpr int kColorDispersion = 1753;
inline constexpr int kRadialBlur = 1754;
inline constexpr int kGeomExtra0 = 1770;
inline constexpr int kGeomExtra1 = 1771;
inline constexpr int kGeomExtra2 = 1772;
inline constexpr int kGeomExtra3 = 1773;
inline constexpr int kGeomExtra4 = 1774;
inline constexpr int kGeomExtra5 = 1775;
inline constexpr int kGeomExtra6 = 1776;

// Extended portrait beauty & makeup slots
inline constexpr int kSkinClarity = 1792;
inline constexpr int kSkinTranslucency = 1793;
inline constexpr int kFaceHLSmooth = 1796;
inline constexpr int kFaceHLHigh = 1797;
inline constexpr int kFaceHLLow = 1798;
inline constexpr int kFaceMoisturize = 1799;
inline constexpr int kBodyMoisturize = 1800;
inline constexpr int kStereoHighlight = 1801;
inline constexpr int kStereoShadow = 1802;
inline constexpr int kEyeMakeupEnhance = 1804;
inline constexpr int kEyeMakeupSat = 1805;
inline constexpr int kEyeMakeupLuma = 1806;
inline constexpr int kEyeMakeupStereo = 1807;
inline constexpr int kBodyHLSmooth = 1815;
inline constexpr int kBodyHLHigh = 1816;
inline constexpr int kBodyHLLow = 1817;

// Internal host-computed slots inside the 1920-float parameter block
// (populated by source_bridge.cpp; never part of external ABI).
inline constexpr int kInternalSkinMeanLuma = 1820;
inline constexpr int kInternalSkipClarity = 1821;
inline constexpr int kInternalBodyUnifyBase = 1824;
inline constexpr int kInternalFacePoseBase = 1848;

} // namespace pixelmaster::runtime::slots
