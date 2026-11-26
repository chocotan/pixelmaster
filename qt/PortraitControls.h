#pragma once

#include "pm_engine.h"

#include <array>

struct PortraitControl {
    const char *label;
    const char *key;
    float PmAdjustments::*member;
    int minimum;
    int maximum;
    int group;
    int default_value = 0;
};

// Same parameter keys as the current Rust editor; wired across Qt, GPUI, and Halide.
inline constexpr std::array<PortraitControl, 33> kPortraitControls = {{
    {"中性灰平整", "skinSmooth", &PmAdjustments::skin_smooth, 0, 100, 1},
    {"祛斑祛痘", "blemish", &PmAdjustments::blemish, 0, 100, 0},
    {"中性灰立体", "neutralGrayStereoscopic", &PmAdjustments::neutral_gray_stereoscopic, 0, 100, 1},
    {"祛油光", "deoil", &PmAdjustments::deoil, 0, 100, 0},
    {"皮肤纹理", "skinTexture", &PmAdjustments::skin_texture, -100, 100, 1},
    {"水润磨皮", "skinGlow", &PmAdjustments::skin_glow, 0, 100, 1},
    {"肤色美白", "skinWhiten", &PmAdjustments::skin_whiten, 0, 100, 1},
    {"皮肤红润", "skinRuddy", &PmAdjustments::skin_ruddy, 0, 100, 1},
    {"肤色透亮", "faceBright", &PmAdjustments::face_bright, 0, 100, 1},
    {"面部肤色统一", "faceSkinUniform", &PmAdjustments::face_skin_uniform, 0, 100, 1},
    {"身体肤色统一", "bodySkinUniform", &PmAdjustments::body_skin_uniform, 0, 100, 1},
    {"祛黑眼圈", "darkCircle", &PmAdjustments::dark_circle, 0, 100, 2},
    {"牙齿美白", "teethWhite", &PmAdjustments::teeth_white, 0, 100, 2},
    {"亮眼", "eyeBright", &PmAdjustments::eye_bright, 0, 100, 2},
    {"祛红眼", "eyeRed", &PmAdjustments::eye_red, 0, 100, 2},
    {"瘦脸", "faceSlim", &PmAdjustments::face_slim, -100, 100, 3},
    {"小脸", "faceSmall", &PmAdjustments::face_small, -100, 100, 3},
    {"V 脸", "vFace", &PmAdjustments::v_face, -100, 100, 3},
    {"下巴长短", "chinLen", &PmAdjustments::chin_len, -100, 100, 3},
    {"尖下巴", "chinSharp", &PmAdjustments::chin_sharp, -100, 100, 3},
    {"眼睛大小", "eyeSize", &PmAdjustments::eye_size, -100, 100, 3},
    {"眼距", "eyeDist", &PmAdjustments::eye_dist, -100, 100, 3},
    {"鼻子大小", "noseSize", &PmAdjustments::nose_size, -100, 100, 3},
    {"嘴巴大小", "mouthSize", &PmAdjustments::mouth_size, -100, 100, 3},
    {"嘴巴宽度", "mouthWidth", &PmAdjustments::mouth_width, -100, 100, 3},
    {"牙齿明度", "teethBrightness", &PmAdjustments::teeth_brightness, 0, 100, 2, 70},
    {"牙齿祛黄", "teethDesaturation", &PmAdjustments::teeth_desaturation, 0, 100, 2, 70},
    {"皮肤冷暖", "skinTemperature", &PmAdjustments::skin_temperature, -100, 100, 1},
    {"皮肤色调", "skinTint", &PmAdjustments::skin_tint, -100, 100, 1},
    {"质感保留", "keepTexture", &PmAdjustments::keep_texture, 0, 100, 1, 50},
    {"卧蚕提亮", "silkworm", &PmAdjustments::silkworm, 0, 100, 2},
    {"AI 瘦身", "bodySlim", &PmAdjustments::body_slim, -100, 100, 3},
    {"大长腿", "longLegs", &PmAdjustments::long_legs, -100, 100, 3},
}};
