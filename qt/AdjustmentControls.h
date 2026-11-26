#pragma once

#include "pm_engine.h"

#include <array>

struct ExtendedAdjustmentControl {
    int field;
    const char *label;
    const char *json_key;
    int array_index; // -1 scalar, 0..3 parametric, 0..7 bwMix, 0..11 colorGrading (w*3+c)
    int array_kind;  // 0 scalar, 1 parametricRegions, 2 bwMix, 3 colorGrading
    float PmAdjustments::*scalar_member;
    int minimum;
    int maximum;
    int default_value;
    float scale; // slider / scale -> stored float value (e.g. 10.0 for sharpen_radius, 25.0 for grain_size)
    int group;   // 0=effects, 1=detail, 2=parametric, 3=bw, 4=grading, 5=calib, 6=lens
};

inline constexpr int kBaseAdjustmentCount = 14;

inline constexpr std::array<ExtendedAdjustmentControl, 61> kExtendedAdjustmentControls = {{
    // Group 0: Effects & Film (14..26)
    {14, "胶片褪色", "fade", -1, 0, &PmAdjustments::fade, 0, 100, 0, 1.0f, 0},
    {15, "梦幻柔光", "softGlow", -1, 0, &PmAdjustments::soft_glow, 0, 100, 0, 1.0f, 0},
    {16, "人像虚化", "portraitBlur", -1, 0, &PmAdjustments::portrait_blur, 0, 100, 0, 1.0f, 0},
    {17, "光学色散", "colorDispersion", -1, 0, &PmAdjustments::color_dispersion, 0, 100, 0, 1.0f, 0},
    {18, "径向模糊", "radialBlur", -1, 0, &PmAdjustments::radial_blur, 0, 100, 0, 1.0f, 0},
    {19, "暗角数量", "vignette", -1, 0, &PmAdjustments::vignette, -100, 100, 0, 1.0f, 0},
    {20, "暗角中点", "vignetteMid", -1, 0, &PmAdjustments::vignette_mid, 0, 100, 50, 1.0f, 0},
    {21, "暗角羽化", "vignetteFeather", -1, 0, &PmAdjustments::vignette_feather, 0, 100, 50, 1.0f, 0},
    {22, "暗角圆度", "vignetteRoundness", -1, 0, &PmAdjustments::vignette_roundness, 0, 100, 0, 1.0f, 0},
    {23, "暗角高光", "vignetteHighlights", -1, 0, &PmAdjustments::vignette_highlights, 0, 100, 0, 1.0f, 0},
    {24, "颗粒数量", "grainAmount", -1, 0, &PmAdjustments::grain_amount, 0, 100, 0, 1.0f, 0},
    {25, "颗粒大小", "grainSize", -1, 0, &PmAdjustments::grain_size, 0, 100, 25, 25.0f, 0},
    {26, "颗粒粗糙度", "grainRoughness", -1, 0, &PmAdjustments::grain_roughness, 0, 100, 50, 1.0f, 0},
    // Group 1: Sharpen & Denoise (27..37)
    {27, "锐化数量", "sharpen", -1, 0, &PmAdjustments::sharpen, 0, 150, 0, 1.0f, 1},
    {28, "锐化半径", "sharpenRadius", -1, 0, &PmAdjustments::sharpen_radius, 5, 30, 10, 10.0f, 1},
    {29, "锐化细节", "sharpenDetail", -1, 0, &PmAdjustments::sharpen_detail, 0, 100, 25, 1.0f, 1},
    {30, "锐化蒙版", "sharpenMasking", -1, 0, &PmAdjustments::sharpen_masking, 0, 100, 0, 1.0f, 1},
    {31, "明亮度降噪", "noiseReduction", -1, 0, &PmAdjustments::noise_reduction, 0, 100, 0, 1.0f, 1},
    {32, "明亮度细节", "noiseReductionDetail", -1, 0, &PmAdjustments::noise_reduction_detail, 0, 100, 50, 1.0f, 1},
    {33, "明亮度对比", "noiseReductionContrast", -1, 0, &PmAdjustments::noise_reduction_contrast, 0, 100, 0, 1.0f, 1},
    {34, "颜色降噪", "colorNoise", -1, 0, &PmAdjustments::color_noise, 0, 100, 0, 1.0f, 1},
    {35, "杂色细节", "colorNoiseDetail", -1, 0, &PmAdjustments::color_noise_detail, 0, 100, 50, 1.0f, 1},
    {36, "杂色平滑", "colorNoiseSmoothness", -1, 0, &PmAdjustments::color_noise_smoothness, 0, 100, 50, 1.0f, 1},
    {37, "AI 降噪", "aiDenoiseAmount", -1, 0, &PmAdjustments::ai_denoise_amount, 0, 100, 0, 1.0f, 1},
    // Group 2: Parametric Tone Regions (38..41)
    {38, "曲线高光", "parametricRegions", 3, 1, nullptr, -100, 100, 0, 1.0f, 2},
    {39, "曲线亮调", "parametricRegions", 2, 1, nullptr, -100, 100, 0, 1.0f, 2},
    {40, "曲线暗调", "parametricRegions", 1, 1, nullptr, -100, 100, 0, 1.0f, 2},
    {41, "曲线阴影", "parametricRegions", 0, 1, nullptr, -100, 100, 0, 1.0f, 2},
    // Group 3: Black & White Mixer (42..50)
    {42, "黑白转换", "bwEnabled", -1, 0, &PmAdjustments::bw_enabled, 0, 1, 0, 1.0f, 3},
    {43, "黑白·红", "bwMix", 0, 2, nullptr, -100, 100, 0, 1.0f, 3},
    {44, "黑白·橙", "bwMix", 1, 2, nullptr, -100, 100, 0, 1.0f, 3},
    {45, "黑白·黄", "bwMix", 2, 2, nullptr, -100, 100, 0, 1.0f, 3},
    {46, "黑白·绿", "bwMix", 3, 2, nullptr, -100, 100, 0, 1.0f, 3},
    {47, "黑白·青", "bwMix", 4, 2, nullptr, -100, 100, 0, 1.0f, 3},
    {48, "黑白·蓝", "bwMix", 5, 2, nullptr, -100, 100, 0, 1.0f, 3},
    {49, "黑白·紫", "bwMix", 6, 2, nullptr, -100, 100, 0, 1.0f, 3},
    {50, "黑白·洋红", "bwMix", 7, 2, nullptr, -100, 100, 0, 1.0f, 3},
    // Group 4: Color Grading (51..64)
    {51, "阴影色相", "colorGrading", 0, 3, nullptr, 0, 360, 0, 1.0f, 4},
    {52, "阴影饱和度", "colorGrading", 1, 3, nullptr, 0, 100, 0, 1.0f, 4},
    {53, "阴影明度", "colorGrading", 2, 3, nullptr, -100, 100, 0, 1.0f, 4},
    {54, "中间调色相", "colorGrading", 3, 3, nullptr, 0, 360, 0, 1.0f, 4},
    {55, "中间调饱和度", "colorGrading", 4, 3, nullptr, 0, 100, 0, 1.0f, 4},
    {56, "中间调明度", "colorGrading", 5, 3, nullptr, -100, 100, 0, 1.0f, 4},
    {57, "高光色相", "colorGrading", 6, 3, nullptr, 0, 360, 0, 1.0f, 4},
    {58, "高光饱和度", "colorGrading", 7, 3, nullptr, 0, 100, 0, 1.0f, 4},
    {59, "高光明度", "colorGrading", 8, 3, nullptr, -100, 100, 0, 1.0f, 4},
    {60, "全局色相", "colorGrading", 9, 3, nullptr, 0, 360, 0, 1.0f, 4},
    {61, "全局饱和度", "colorGrading", 10, 3, nullptr, 0, 100, 0, 1.0f, 4},
    {62, "全局明度", "colorGrading", 11, 3, nullptr, -100, 100, 0, 1.0f, 4},
    {63, "分级混合", "gradingBlending", -1, 0, &PmAdjustments::grading_blending, 0, 100, 50, 1.0f, 4},
    {64, "分级平衡", "gradingBalance", -1, 0, &PmAdjustments::grading_balance, -100, 100, 0, 1.0f, 4},
    // Group 5: Camera Calibration (65..70)
    {65, "红原色色相", "calibRh", -1, 0, &PmAdjustments::calib_rh, -100, 100, 0, 1.0f, 5},
    {66, "红原色饱和", "calibRs", -1, 0, &PmAdjustments::calib_rs, -100, 100, 0, 1.0f, 5},
    {67, "绿原色色相", "calibGh", -1, 0, &PmAdjustments::calib_gh, -100, 100, 0, 1.0f, 5},
    {68, "绿原色饱和", "calibGs", -1, 0, &PmAdjustments::calib_gs, -100, 100, 0, 1.0f, 5},
    {69, "蓝原色色相", "calibBh", -1, 0, &PmAdjustments::calib_bh, -100, 100, 0, 1.0f, 5},
    {70, "蓝原色饱和", "calibBs", -1, 0, &PmAdjustments::calib_bs, -100, 100, 0, 1.0f, 5},
    // Group 6: Lens & Keystone Optics (71..74)
    {71, "镜头畸变", "distortion", -1, 0, &PmAdjustments::distortion, -100, 100, 0, 1.0f, 6},
    {72, "镜头色差", "chromaticAberration", -1, 0, &PmAdjustments::chromatic_aberration, -100, 100, 0, 1.0f, 6},
    {73, "垂直透视", "keystoneV", -1, 0, &PmAdjustments::keystone_v, -100, 100, 0, 1.0f, 6},
    {74, "水平透视", "keystoneH", -1, 0, &PmAdjustments::keystone_h, -100, 100, 0, 1.0f, 6},
}};

inline constexpr int kTotalAdjustmentFields = kBaseAdjustmentCount + int(kExtendedAdjustmentControls.size());

inline float readExtendedAdjustment(const PmAdjustments &adj, const ExtendedAdjustmentControl &spec) {
    switch (spec.array_kind) {
    case 1: return adj.parametric_regions[spec.array_index];
    case 2: return adj.bw_mix[spec.array_index];
    case 3: return adj.color_grading[spec.array_index];
    default: return adj.*(spec.scalar_member);
    }
}

inline void writeExtendedAdjustment(PmAdjustments &adj, const ExtendedAdjustmentControl &spec, float value) {
    switch (spec.array_kind) {
    case 1: adj.parametric_regions[spec.array_index] = value; break;
    case 2: adj.bw_mix[spec.array_index] = value; break;
    case 3: adj.color_grading[spec.array_index] = value; break;
    default: adj.*(spec.scalar_member) = value; break;
    }
}
