use std::sync::Arc;

use gpui_kit::{
    component::{
        input::{Input, InputEvent, InputState},
        slider::{Slider, SliderEvent, SliderScale, SliderState, SliderValue},
    },
    div, px, AppContext, Context, Entity, Focusable, InteractiveElement, IntoElement,
    MouseDownEvent, ParentElement, Render, StatefulInteractiveElement, Styled, Window,
};
use pm_engine::AdjustParams;

use crate::{
    bridge::RenderBridge,
    state::{EditorState, ProjectState},
    theme,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamField {
    Exposure,
    Contrast,
    Brightness,
    Highlights,
    Shadows,
    Whites,
    Blacks,
    Kelvin,
    Tint,
    Vibrance,
    Saturation,
    Texture,
    Clarity,
    Dehaze,
    Distortion,
    ChromaticAberration,
    KeystoneV,
    KeystoneH,
    Rotate,
    Zoom,
    Sharpen,
    SharpenRadius,
    SharpenDetail,
    NoiseReduction,
    ColorNoise,
    GrainAmount,
    GrainSize,
    Vignette,
    VignetteMid,
    VignetteFeather,
    VignetteRoundness,
    VignetteHighlights,
    GrainRoughness,
    Parametric { index: u8 },
    NoiseDetail { index: u8 },
    AiDenoiseAmount,
    Hdr {index:u8},
    BwMix { sector: u8 },
    BwEnabled,
    Grading { wheel: u8, component: u8 },
    GradingBlending,
    GradingBalance,
    ProfileAmount,
    PointColor { index: u8, component: u8 },
    CalibRh,
    CalibRs,
    CalibGh,
    CalibGs,
    CalibBh,
    CalibBs,
    SkinSmooth,
    Blemish,
    KeepTexture,
    NeutralGrayStereoscopic,
    Deoil,
    SkinTexture,
    SkinGlow,
    SkinWhiten,
    SkinRuddy,
    SkinTemperature,
    SkinTint,
    FaceBright,
    FaceSkinUniform,
    BodySkinUniform,
    DarkCircle,
    TeethWhite,
    TeethBrightness,
    TeethDesaturation,
    EyeBright,
    EyeRed,
    Silkworm,
    FaceSlim,
    FaceSmall,
    VFace,
    ChinLen,
    ChinSharp,
    EyeSize,
    EyeDist,
    NoseSize,
    MouthSize,
    MouthWidth,
    BodySlim,
    LongLegs,
    Fade,
    SoftGlow,
    PortraitBlur,
    ColorDispersion,
    RadialBlur,
    Hsl { sector: u8, component: u8 },
    Local { record: u8, index: u8 },
}

impl ParamField {
    pub const fn label(self) -> &'static str {
        match self {
            Self::AiDenoiseAmount=>"AI 降噪数量",
            Self::Hdr {index}=>match index {0=>"HDR 高光余量（EV）",1=>"SDR 亮度",2=>"SDR 对比度",3=>"SDR 高光",4=>"SDR 阴影",5=>"SDR 白色",_=>"SDR 清晰度"},
            Self::NoiseDetail { index } => match index {
                0=>"明亮度细节",1=>"明亮度对比度",2=>"杂色细节",3=>"杂色平滑度",_=>"锐化蒙版",
            },
            Self::Parametric { index } => match index {
                0=>"曲线阴影",1=>"曲线暗调",2=>"曲线亮调",3=>"曲线高光",
                4=>"阴影分割点",5=>"中间调分割点",_=>"高光分割点",
            },
            Self::Exposure => "曝光",
            Self::Contrast => "对比度",
            Self::Brightness => "亮度",
            Self::Highlights => "高光",
            Self::Shadows => "阴影",
            Self::Whites => "白色",
            Self::Blacks => "黑色",
            Self::Kelvin => "色温",
            Self::Tint => "色调",
            Self::Vibrance => "自然饱和度",
            Self::Saturation => "饱和度",
            Self::Texture => "纹理",
            Self::Clarity => "清晰度",
            Self::Dehaze => "去雾",
            Self::Distortion => "镜头畸变",
            Self::ChromaticAberration => "色差",
            Self::KeystoneV => "垂直透视",
            Self::KeystoneH => "水平透视",
            Self::Rotate => "旋转",
            Self::Zoom => "缩放",
            Self::Sharpen => "锐化数量",
            Self::SharpenRadius => "锐化半径",
            Self::SharpenDetail => "锐化细节",
            Self::NoiseReduction => "明亮度降噪",
            Self::ColorNoise => "颜色降噪",
            Self::GrainAmount => "颗粒数量",
            Self::GrainSize => "颗粒大小",
            Self::Vignette => "暗角数量",
            Self::VignetteMid => "暗角中点",
            Self::VignetteFeather => "暗角羽化",
            Self::VignetteRoundness => "暗角圆度",
            Self::VignetteHighlights => "暗角高光保护",
            Self::GrainRoughness => "颗粒粗糙度",
            Self::BwMix { sector } => [
                "红色", "橙色", "黄色", "绿色", "青色", "蓝色", "紫色", "洋红",
            ][sector as usize],
            Self::BwEnabled => "黑白转换",
            Self::Grading { component: 0, .. } => "色相",
            Self::Grading { component: 1, .. } => "饱和度",
            Self::Grading {wheel:0,..} => "阴影",
            Self::Grading {wheel:1,..} => "中间调",
            Self::Grading { .. } => "高光",
            Self::GradingBlending => "混合",
            Self::GradingBalance => "平衡",
            Self::ProfileAmount => "配置文件数量",
            Self::PointColor { component: 0, .. } => "色相偏移",
            Self::PointColor { component: 1, .. } => "饱和度偏移",
            Self::PointColor { component: 2, .. } => "亮度偏移",
            Self::PointColor { component: 3, .. } => "变化",
            Self::PointColor { component: 4, .. } => "范围",
            Self::PointColor { component: 5, .. } => "色相范围",
            Self::PointColor { component: 6, .. } => "饱和度范围",
            Self::PointColor { .. } => "亮度范围",
            Self::CalibRh => "红色色相",
            Self::CalibRs => "红色饱和",
            Self::CalibGh => "绿色色相",
            Self::CalibGs => "绿色饱和",
            Self::CalibBh => "蓝色色相",
            Self::CalibBs => "蓝色饱和",
            Self::SkinSmooth => "中性灰平整",
            Self::Blemish => "祛斑祛痘",
            Self::KeepTexture => "质感保留",
            Self::NeutralGrayStereoscopic => "中性灰立体",
            Self::Deoil => "祛油光",
            Self::SkinTexture => "皮肤纹理",
            Self::SkinGlow => "水润磨皮",
            Self::SkinWhiten => "美白",
            Self::SkinRuddy => "红润",
            Self::SkinTemperature => "皮肤冷暖",
            Self::SkinTint => "皮肤色调",
            Self::FaceBright => "面部提亮",
            Self::FaceSkinUniform => "面部肤色统一",
            Self::BodySkinUniform => "身体肤色统一",
            Self::DarkCircle => "祛黑眼圈",
            Self::TeethWhite => "牙齿美白",
            Self::TeethBrightness => "牙齿明度",
            Self::TeethDesaturation => "牙齿祛黄",
            Self::EyeBright => "亮眼",
            Self::EyeRed => "祛红血丝",
            Self::Silkworm => "卧蚕提亮",
            Self::FaceSlim => "瘦脸",
            Self::FaceSmall => "小脸",
            Self::VFace => "V脸",
            Self::ChinLen => "下巴长短",
            Self::ChinSharp => "尖下巴",
            Self::EyeSize => "大眼",
            Self::EyeDist => "眼距",
            Self::NoseSize => "鼻子大小",
            Self::MouthSize => "嘴巴大小",
            Self::MouthWidth => "嘴宽",
            Self::BodySlim => "AI 瘦身",
            Self::LongLegs => "大长腿",
            Self::Fade => "胶片褪色",
            Self::SoftGlow => "梦幻柔光",
            Self::PortraitBlur => "人像虚化",
            Self::ColorDispersion => "光学色散",
            Self::RadialBlur => "径向模糊",
            Self::Hsl { sector, .. } => [
                "红色",
                "橙色",
                "黄色",
                "绿色",
                "浅绿色",
                "蓝色",
                "紫色",
                "洋红色",
            ][sector as usize],
            Self::Local { index: 0, .. } => "曝光",
            Self::Local { index: 1, .. } => "对比度",
            Self::Local { index: 2, .. } => "亮度",
            Self::Local { index: 3, .. } => "高光",
            Self::Local { index: 4, .. } => "阴影",
            Self::Local { index: 5, .. } => "白色",
            Self::Local { index: 6, .. } => "黑色",
            Self::Local { index: 7, .. } => "纹理",
            Self::Local { index: 8, .. } => "清晰度",
            Self::Local { index: 9, .. } => "祛雾",
            Self::Local { index: 10, .. } => "自然饱和度",
            Self::Local { index: 11, .. } => "饱和度",
            Self::Local { .. } => "局部调整",
        }
    }

    pub const fn range(self) -> (f32, f32, f32) {
        match self {
            Self::BwEnabled => (0.0, 1.0, 1.0),
            Self::AiDenoiseAmount=>(0.0,100.0,1.0),
            Self::Hdr {index:0}=>(0.0,5.0,0.1),
            Self::NoiseDetail { .. } => (0.0,100.0,1.0),
            Self::Parametric { index:4..=6 } => (10.0,90.0,1.0),
            Self::Exposure => (-5.0, 5.0, 0.01),
            Self::Zoom => (0.05, 8.0, 0.01),
            Self::Rotate => ((-45.0), 45.0, 0.01),
            Self::ProfileAmount => (0.0, 200.0, 1.0),
            Self::PointColor {
                component: 4..=7, ..
            } => (0.0, 100.0, 1.0),
            Self::Grading { component: 0, .. } => (0.0, 360.0, 1.0),
            Self::Grading { component: 1, .. } | Self::GradingBlending => (0.0, 100.0, 1.0),
            Self::Sharpen => (0.0, 150.0, 1.0),
            Self::SharpenRadius => (0.5, 3.0, 0.1),
            Self::GrainSize => (0.0, 100.0, 1.0),
            Self::VignetteFeather | Self::VignetteHighlights | Self::GrainRoughness => {
                (0.0, 100.0, 1.0)
            }
            Self::SharpenDetail
            | Self::NoiseReduction
            | Self::ColorNoise
            | Self::GrainAmount
            | Self::VignetteMid
            | Self::Silkworm
            | Self::Fade
            | Self::SoftGlow
            | Self::PortraitBlur
            | Self::ColorDispersion
            | Self::RadialBlur => (0.0, 100.0, 1.0),
            Self::SkinSmooth
            | Self::Blemish
            | Self::KeepTexture
            | Self::NeutralGrayStereoscopic
            | Self::Deoil
            | Self::SkinGlow
            | Self::SkinWhiten
            | Self::SkinRuddy
            | Self::FaceBright
            | Self::FaceSkinUniform
            | Self::BodySkinUniform
            | Self::DarkCircle
            | Self::TeethWhite
            | Self::TeethBrightness
            | Self::TeethDesaturation
            | Self::EyeBright
            | Self::EyeRed => (0.0, 100.0, 1.0),
            Self::Local { index: 0, .. } => (-5.0, 5.0, 0.01),
            Self::Local { .. } => (-100.0, 100.0, 1.0),
            // Log scale so the visual center is 5000 K: sqrt(2000 * 12500) = 5000.
            Self::Kelvin => (2000.0, 12500.0, 50.0),
            _ => (-100.0, 100.0, 1.0),
        }
    }

    pub fn get(self, p: &AdjustParams) -> f32 {
        match self {
            Self::AiDenoiseAmount=>p.ai_denoise_amount,
            Self::Hdr {index}=>[p.hdr_max_ev,p.sdr_brightness,p.sdr_contrast,p.sdr_highlights,p.sdr_shadows,p.sdr_whites,p.sdr_clarity][index as usize],
            Self::NoiseDetail { index } => [p.noise_reduction_detail,p.noise_reduction_contrast,p.color_noise_detail,p.color_noise_smoothness,p.sharpen_masking][index as usize],
            Self::Parametric { index } => if index<4 { p.parametric_regions[index as usize] } else { p.parametric_splits[index as usize-4] },
            Self::Exposure => p.exposure,
            Self::Contrast => p.contrast,
            Self::Brightness => p.brightness,
            Self::Highlights => p.highlights,
            Self::Shadows => p.shadows,
            Self::Whites => p.whites,
            Self::Blacks => p.blacks,
            Self::Kelvin => p.kelvin,
            Self::Tint => p.tint,
            Self::Vibrance => p.vibrance,
            Self::Saturation => p.saturation,
            Self::Texture => p.texture,
            Self::Clarity => p.clarity,
            Self::Dehaze => p.dehaze,
            Self::Distortion => p.distortion,
            Self::ChromaticAberration => p.chromatic_aberration,
            Self::KeystoneV => p.keystone_v,
            Self::KeystoneH => p.keystone_h,
            Self::Rotate => p.rotate,
            Self::Zoom => p.zoom,
            Self::Sharpen => p.sharpen,
            Self::SharpenRadius => p.sharpen_radius,
            Self::SharpenDetail => p.sharpen_detail,
            Self::NoiseReduction => p.noise_reduction,
            Self::ColorNoise => p.color_noise,
            Self::GrainAmount => p.grain_amount,
            Self::GrainSize => p.grain_size,
            Self::Vignette => p.vignette,
            Self::VignetteMid => p.vignette_mid,
            Self::VignetteFeather => p.vignette_feather,
            Self::VignetteRoundness => p.vignette_roundness,
            Self::VignetteHighlights => p.vignette_highlights,
            Self::GrainRoughness => p.grain_roughness,
            Self::BwMix { sector } => p.bw_mix[sector as usize],
            Self::BwEnabled => p.bw_enabled,
            Self::Grading { wheel, component } => {
                p.color_grading[wheel as usize][component as usize]
            }
            Self::GradingBlending => p.grading_blending,
            Self::GradingBalance => p.grading_balance,
            Self::ProfileAmount => p.profile_amount,
            Self::PointColor { index, component } => {
                let point = p.point_colors[index as usize];
                match component {
                    0 => point.hue_shift,
                    1 => point.sat_shift,
                    2 => point.lum_shift,
                    3 => point.variance,
                    4 => point.range,
                    5 => point.hue_range,
                    6 => point.sat_range,
                    _ => point.lum_range,
                }
            }
            Self::CalibRh => p.calib_rh,
            Self::CalibRs => p.calib_rs,
            Self::CalibGh => p.calib_gh,
            Self::CalibGs => p.calib_gs,
            Self::CalibBh => p.calib_bh,
            Self::CalibBs => p.calib_bs,
            Self::SkinSmooth => p.skin_smooth,
            Self::Blemish => p.blemish,
            Self::KeepTexture => p.keep_texture,
            Self::NeutralGrayStereoscopic => p.neutral_gray_stereoscopic,
            Self::Deoil => p.deoil,
            Self::SkinTexture => p.skin_texture,
            Self::SkinGlow => p.skin_glow,
            Self::SkinWhiten => p.skin_whiten,
            Self::SkinRuddy => p.skin_ruddy,
            Self::SkinTemperature => p.skin_temperature,
            Self::SkinTint => p.skin_tint,
            Self::FaceBright => p.face_bright,
            Self::FaceSkinUniform => p.face_skin_uniform,
            Self::BodySkinUniform => p.body_skin_uniform,
            Self::DarkCircle => p.dark_circle,
            Self::TeethWhite => p.teeth_white,
            Self::TeethBrightness => p.teeth_brightness,
            Self::TeethDesaturation => p.teeth_desaturation,
            Self::EyeBright => p.eye_bright,
            Self::EyeRed => p.eye_red,
            Self::Silkworm => p.silkworm,
            Self::FaceSlim => p.face_slim,
            Self::FaceSmall => p.face_small,
            Self::VFace => p.v_face,
            Self::ChinLen => p.chin_len,
            Self::ChinSharp => p.chin_sharp,
            Self::EyeSize => p.eye_size,
            Self::EyeDist => p.eye_dist,
            Self::NoseSize => p.nose_size,
            Self::MouthSize => p.mouth_size,
            Self::MouthWidth => p.mouth_width,
            Self::BodySlim => p.body_slim,
            Self::LongLegs => p.long_legs,
            Self::Fade => p.fade,
            Self::SoftGlow => p.soft_glow,
            Self::PortraitBlur => p.portrait_blur,
            Self::ColorDispersion => p.color_dispersion,
            Self::RadialBlur => p.radial_blur,
            Self::Hsl { sector, component } => p.hsl[sector as usize][component as usize],
            Self::Local { record, index } => {
                p.lt_adjustment_bank[record as usize * 12 + index as usize]
            }
        }
    }

    pub fn set(self, p: &mut AdjustParams, value: f32) {
        match self {
            Self::AiDenoiseAmount=>p.ai_denoise_amount=value.clamp(0.0,100.0),
            Self::Hdr {index}=>match index {0=>p.hdr_max_ev=value,1=>p.sdr_brightness=value,2=>p.sdr_contrast=value,
                3=>p.sdr_highlights=value,4=>p.sdr_shadows=value,5=>p.sdr_whites=value,_=>p.sdr_clarity=value},
            Self::NoiseDetail { index } => {
                let value=value.clamp(0.0,100.0);
                match index {
                    0=>p.noise_reduction_detail=value,1=>p.noise_reduction_contrast=value,
                    2=>p.color_noise_detail=value,3=>p.color_noise_smoothness=value,_=>p.sharpen_masking=value,
                }
            }
            Self::Parametric { index } => {
                if index<4 { p.parametric_regions[index as usize]=value.clamp(-100.0,100.0); }
                else {
                    let index=index as usize-4;
                    let low=if index==0 {10.0} else {p.parametric_splits[index-1]+1.0};
                    let high=if index==2 {90.0} else {p.parametric_splits[index+1]-1.0};
                    p.parametric_splits[index]=value.clamp(low,high);
                }
            }
            Self::Exposure => p.exposure = value,
            Self::Contrast => p.contrast = value,
            Self::Brightness => p.brightness = value,
            Self::Highlights => p.highlights = value,
            Self::Shadows => p.shadows = value,
            Self::Whites => p.whites = value,
            Self::Blacks => p.blacks = value,
            Self::Kelvin => p.kelvin = value,
            Self::Tint => p.tint = value,
            Self::Vibrance => p.vibrance = value,
            Self::Saturation => p.saturation = value,
            Self::Texture => p.texture = value,
            Self::Clarity => p.clarity = value,
            Self::Dehaze => p.dehaze = value,
            Self::Distortion => p.distortion = value,
            Self::ChromaticAberration => p.chromatic_aberration = value,
            Self::KeystoneV => p.keystone_v = value,
            Self::KeystoneH => p.keystone_h = value,
            Self::Rotate => p.rotate = value,
            Self::Zoom => p.zoom = value,
            Self::Sharpen => p.sharpen = value,
            Self::SharpenRadius => p.sharpen_radius = value,
            Self::SharpenDetail => p.sharpen_detail = value,
            Self::NoiseReduction => p.noise_reduction = value,
            Self::ColorNoise => p.color_noise = value,
            Self::GrainAmount => p.grain_amount = value,
            Self::GrainSize => p.grain_size = value,
            Self::Vignette => p.vignette = value,
            Self::VignetteMid => p.vignette_mid = value,
            Self::VignetteFeather => p.vignette_feather = value,
            Self::VignetteRoundness => p.vignette_roundness = value,
            Self::VignetteHighlights => p.vignette_highlights = value,
            Self::GrainRoughness => p.grain_roughness = value,
            Self::BwMix { sector } => p.bw_mix[sector as usize] = value,
            Self::BwEnabled => p.bw_enabled = if value >= 0.5 { 1.0 } else { 0.0 },
            Self::Grading { wheel, component } => {
                p.color_grading[wheel as usize][component as usize] = value
            }
            Self::GradingBlending => p.grading_blending = value,
            Self::GradingBalance => p.grading_balance = value,
            Self::ProfileAmount => p.profile_amount = value,
            Self::PointColor { index, component } => {
                let point = &mut p.point_colors[index as usize];
                match component {
                    0 => point.hue_shift = value,
                    1 => point.sat_shift = value,
                    2 => point.lum_shift = value,
                    3 => point.variance = value,
                    4 => point.range = value,
                    5 => point.hue_range = value,
                    6 => point.sat_range = value,
                    _ => point.lum_range = value,
                }
            }
            Self::CalibRh => p.calib_rh = value,
            Self::CalibRs => p.calib_rs = value,
            Self::CalibGh => p.calib_gh = value,
            Self::CalibGs => p.calib_gs = value,
            Self::CalibBh => p.calib_bh = value,
            Self::CalibBs => p.calib_bs = value,
            Self::SkinSmooth => p.skin_smooth = value,
            Self::Blemish => p.blemish = value,
            Self::KeepTexture => p.keep_texture = value,
            Self::NeutralGrayStereoscopic => p.neutral_gray_stereoscopic = value,
            Self::Deoil => p.deoil = value,
            Self::SkinTexture => p.skin_texture = value,
            Self::SkinGlow => p.skin_glow = value,
            Self::SkinWhiten => p.skin_whiten = value,
            Self::SkinRuddy => p.skin_ruddy = value,
            Self::SkinTemperature => p.skin_temperature = value,
            Self::SkinTint => p.skin_tint = value,
            Self::FaceBright => p.face_bright = value,
            Self::FaceSkinUniform => p.face_skin_uniform = value,
            Self::BodySkinUniform => p.body_skin_uniform = value,
            Self::DarkCircle => p.dark_circle = value,
            Self::TeethWhite => p.teeth_white = value,
            Self::TeethBrightness => p.teeth_brightness = value,
            Self::TeethDesaturation => p.teeth_desaturation = value,
            Self::EyeBright => p.eye_bright = value,
            Self::EyeRed => p.eye_red = value,
            Self::Silkworm => p.silkworm = value.clamp(0.0, 100.0),
            Self::FaceSlim => p.face_slim = value,
            Self::FaceSmall => p.face_small = value,
            Self::VFace => p.v_face = value,
            Self::ChinLen => p.chin_len = value,
            Self::ChinSharp => p.chin_sharp = value,
            Self::EyeSize => p.eye_size = value,
            Self::EyeDist => p.eye_dist = value,
            Self::NoseSize => p.nose_size = value,
            Self::MouthSize => p.mouth_size = value,
            Self::MouthWidth => p.mouth_width = value,
            Self::BodySlim => p.body_slim = value.clamp(-100.0, 100.0),
            Self::LongLegs => p.long_legs = value.clamp(-100.0, 100.0),
            Self::Fade => p.fade = value.clamp(0.0, 100.0),
            Self::SoftGlow => p.soft_glow = value.clamp(0.0, 100.0),
            Self::PortraitBlur => p.portrait_blur = value.clamp(0.0, 100.0),
            Self::ColorDispersion => p.color_dispersion = value.clamp(0.0, 100.0),
            Self::RadialBlur => p.radial_blur = value.clamp(0.0, 100.0),
            Self::Hsl { sector, component } => p.hsl[sector as usize][component as usize] = value,
            Self::Local { record, index } => {
                p.lt_adjustment_bank[record as usize * 12 + index as usize] = value
            }
        }
    }

    pub const fn is_geometry(self) -> bool {
        matches!(
            self,
            Self::FaceSlim
                | Self::FaceSmall
                | Self::VFace
                | Self::ChinLen
                | Self::ChinSharp
                | Self::EyeSize
                | Self::EyeDist
                | Self::NoseSize
                | Self::MouthSize
                | Self::MouthWidth
                | Self::BodySlim
        )
    }
    pub const fn is_ai(self) -> bool {
        matches!(
            self,
            Self::SkinSmooth
                | Self::Blemish
                | Self::KeepTexture
                | Self::NeutralGrayStereoscopic
                | Self::Deoil
                | Self::SkinTexture
                | Self::SkinGlow
                | Self::SkinWhiten
                | Self::SkinRuddy
                | Self::SkinTemperature
                | Self::SkinTint
                | Self::FaceBright
                | Self::FaceSkinUniform
                | Self::BodySkinUniform
                | Self::DarkCircle
                | Self::TeethWhite
                | Self::TeethBrightness
                | Self::TeethDesaturation
                | Self::EyeBright
                | Self::EyeRed
                | Self::Silkworm
                | Self::FaceSlim
                | Self::FaceSmall
                | Self::VFace
                | Self::ChinLen
                | Self::ChinSharp
                | Self::EyeSize
                | Self::EyeDist
                | Self::NoseSize
                | Self::MouthSize
                | Self::MouthWidth
                | Self::BodySlim
        )
    }

    pub fn set_ui(self, p: &mut AdjustParams, value: f32) {
        if self == Self::GrainSize {
            p.grain_size = value / 25.0;
            return;
        }
        // A slider edit is an explicit absolute Kelvin choice. As-shot is restored
        // by the row reset, just like Lightroom's WB reset.
        self.set(p, value);
    }

    pub const fn default(self) -> f32 {
        match self {
            Self::TeethBrightness | Self::TeethDesaturation => 70.0,
            Self::Hdr {index:0}=>3.0,
            Self::Parametric { index:4 } =>25.0,
            Self::Parametric { index:5 } =>50.0,
            Self::Parametric { index:6 } =>75.0,
            Self::NoiseDetail { index:0|2|3 } =>50.0,
            Self::Exposure => 0.0,
            Self::Zoom => 1.0,
            Self::KeepTexture => 50.0,
            Self::SharpenRadius | Self::GrainSize => 1.0,
            Self::SharpenDetail => 25.0,
            Self::VignetteMid => 50.0,
            Self::VignetteFeather | Self::GrainRoughness => 50.0,
            Self::GradingBlending => 50.0,
            Self::ProfileAmount => 100.0,
            Self::PointColor {
                component: 4..=7, ..
            } => 50.0,
            _ => 0.0,
        }
    }

    /// Physical slider value for fields with a sentinel zero (kelvin = "as shot").
    pub fn slider_value(self, p: &AdjustParams, as_shot_kelvin: Option<f32>) -> f32 {
        match self {
            Self::GrainSize => p.grain_size * 25.0,
            Self::Kelvin if p.kelvin == 0.0 => as_shot_kelvin.unwrap_or(6500.0),
            _ => self.get(p),
        }
    }
}

fn parse_slider_value(text: &str) -> Option<f32> {
    text.trim()
        .trim_end_matches(['K', 'k'])
        .trim()
        .trim_start_matches('+')
        .parse::<f32>()
        .ok()
        .filter(|value| value.is_finite())
}

// UI track colours ported from LightCraft widgets.rs::track_stops at b70ae174
// (MIT, ArtCraft Team and contributors). These never process photo pixels.
fn mixer_track_colors(sector:u8,component:u8)->Vec<u32> {
    const BANDS:[u32;8]=[0xaa0000,0xbb6600,0xaaaa00,0x009900,0x00aaaa,0x0044cc,0x7722aa,0xaa0077];
    fn blend(a:u32,b:u32,t:f32)->u32 {
        [16,8,0].into_iter().fold(0,|out,shift|{
            let x=((a>>shift)&255) as f32;let y=((b>>shift)&255) as f32;
            out|((x+(y-x)*t).round() as u32)<<shift
        })
    }
    let i=usize::from(sector).min(7);let color=BANDS[i];
    match component {
        0=>{let previous=BANDS[(i+7)%8];let next=BANDS[(i+1)%8];
            [previous,blend(previous,color,0.5),color,blend(color,next,0.5),next].map(|value|blend(0,value,0.7)).to_vec()},
        1=>vec![0x454343,blend(0x454343,color,0.6),color],
        _=>vec![blend(0,color,0.2),blend(0,color,0.55),blend(color,0xffffff,0.35),blend(color,0xffffff,0.6)],
    }
}

pub struct ResetSlider {
    pub field: ParamField,
    project: Entity<ProjectState>,
    editor: Entity<EditorState>,
    bridge: Arc<RenderBridge>,
    slider: Entity<SliderState>,
    pending_value: Option<f32>,
    input: Option<Entity<InputState>>,
    input_subscription: Option<gpui_kit::Subscription>,
    editing: bool,
    _subscriptions: Vec<gpui_kit::Subscription>,
}

impl ResetSlider {
    pub fn new(
        cx: &mut Context<Self>,
        project: Entity<ProjectState>,
        editor: Entity<EditorState>,
        bridge: Arc<RenderBridge>,
        field: ParamField,
    ) -> Self {
        let (min, max, step) = field.range();
        let initial = field.slider_value(
            &editor.read(cx).params,
            editor.read(cx).source_as_shot_kelvin,
        );
        if field == ParamField::KeepTexture {
            eprintln!(
                "[pixelmaster] slider init label={} value={initial:.0}",
                field.label()
            );
        }
        let slider = cx.new(|_| {
            let state = SliderState::new()
                .max(max)
                .min(min)
                .step(step)
                .default_value(initial);
            if field == ParamField::Kelvin {
                state.scale(SliderScale::Logarithmic)
            } else {
                state
            }
        });
        let editor_for_slider = editor.clone();
        let project_for_slider = project.clone();
        let bridge_for_slider = bridge.clone();
        let editor_for_observe = editor.clone();
        let observe = cx.observe(&editor_for_observe, move |view, editor, cx| {
            let value = field.slider_value(
                &editor.read(cx).params,
                editor.read(cx).source_as_shot_kelvin,
            );
            if (view.slider.read(cx).value().end() - value).abs() > field.range().2 * 0.5 {
                view.pending_value = Some(value);
                cx.notify();
            }
        });
        let subscription = cx.subscribe(&slider, move |_slider, _, event, cx| {
            if matches!(event, SliderEvent::Release(_)) {
                project_for_slider.update(cx, |project, _| project.end_history_gesture());
                return;
            }
            let SliderEvent::Change(SliderValue::Single(value)) = event else {
                return;
            };
            editor_for_slider.update(cx, |state, cx| {
                field.set_ui(&mut state.params, *value);
                cx.notify();
            });
            let params = editor_for_slider.read(cx).params;
            if let Err(error) = bridge_for_slider.submit_render(params, 1536, 1024) {
                eprintln!("[pixelmaster] {} submit failed: {error}", field.label());
            }
            if field.is_geometry() {
                if let Err(error) = bridge_for_slider.refresh_geometry(params) {
                    eprintln!("[pixelmaster] geometry submit failed: {error}");
                }
            }
            Self::persist(&project_for_slider, &editor_for_slider, cx);
        });
        Self {
            field,
            project,
            editor,
            bridge,
            slider,
            pending_value: None,
            input: None,
            input_subscription: None,
            editing: false,
            _subscriptions: vec![subscription, observe],
        }
    }

    fn persist(
        project: &Entity<ProjectState>,
        editor: &Entity<EditorState>,
        cx: &mut Context<Self>,
    ) {
        project.update(cx, |state, cx| {
            if let Some(index) = state.current {
                state.sync_from_editor(index, &editor.read(cx));
                cx.notify();
            }
        });
    }

    fn reset(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        self.editing = false;
        self.editor.update(cx, |state, cx| {
            self.field.set(&mut state.params, self.field.default());
            cx.notify();
        });
        let value = {
            let state = self.editor.read(cx);
            self.field
                .slider_value(&state.params, state.source_as_shot_kelvin)
        };
        self.slider
            .update(cx, |slider, cx| slider.set_value(value, window, cx));
        eprintln!(
            "[pixelmaster] slider reset label={} value={:+.2}",
            self.field.label(),
            self.field.default()
        );
        let params = self.editor.read(cx).params;
        if self.field.is_geometry() {
            let _ = self.bridge.refresh_geometry(params);
        }
        let _ = self.bridge.submit_render(params, 1536, 1024);
        Self::persist(&self.project.clone(), &self.editor.clone(), cx);
    }

    fn apply_value(&mut self, value: f32, window: &mut Window, cx: &mut Context<Self>) {
        let (min, max, _) = self.field.range();
        let value = value.clamp(min, max);
        self.slider
            .update(cx, |slider, cx| slider.set_value(value, window, cx));
        self.editor.update(cx, |state, cx| {
            self.field.set_ui(&mut state.params, value);
            eprintln!(
                "[pixelmaster] param applied field={} value={value:.2}",
                self.field.label()
            );
            cx.notify();
        });
        if self.field.is_geometry() {
            let _ = self.bridge.refresh_geometry(self.editor.read(cx).params);
        }
        if let Err(error) = self
            .bridge
            .submit_render(self.editor.read(cx).params, 1536, 1024)
        {
            eprintln!(
                "[pixelmaster] {} submit failed: {error}",
                self.field.label()
            );
        }
        Self::persist(&self.project, &self.editor, cx);
    }

    fn begin_edit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        eprintln!(
            "[pixelmaster] slider begin edit label={}",
            self.field.label()
        );
        let Some(input) = self.input.clone() else {
            return;
        };
        let value = self.edit_value(cx);
        input.update(cx, |input, cx| input.set_value(value, window, cx));
        self.editing = true;
        input.read(cx).focus_handle(cx).focus(window, cx);
        cx.notify();
    }

    fn commit_input(&mut self, text: &str, window: &mut Window, cx: &mut Context<Self>) {
        if !self.editing {
            return;
        }
        self.editing = false;
        if let Some(value) = parse_slider_value(text) {
            self.apply_value(value, window, cx);
        } else {
            cx.notify();
        }
    }

    fn cancel_input(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.editing {
            return;
        }
        self.editing = false;
        window.blur(cx);
        let value = self.edit_value(cx);
        if let Some(input) = self.input.clone() {
            input.update(cx, |input, cx| input.set_value(value, window, cx));
        }
        cx.notify();
    }

    fn edit_value(&self, cx: &Context<Self>) -> String {
        let value = self.slider.read(cx).value().end();
        match self.field {
            ParamField::Exposure | ParamField::Local { index: 0, .. } => format!("{value:+.2}"),
            ParamField::Kelvin => format!("{value:.0}"),
            ParamField::SharpenRadius | ParamField::GrainSize => format!("{value:.1}"),
            _ => format!("{value:+.0}"),
        }
    }

    fn ensure_input(&mut self, window: &mut Window, cx: &mut Context<Self>) -> Entity<InputState> {
        if let Some(input) = self.input.clone() {
            return input;
        }
        let input = cx.new(|cx| InputState::new(window, cx));
        let subscription = cx.subscribe_in(
            &input,
            window,
            move |view, input, event: &InputEvent, window, cx| match event {
                InputEvent::Focus => {
                    view.editing = true;
                    cx.notify();
                }
                InputEvent::PressEnter {
                    secondary: false, ..
                } => {
                    let text = input.read(cx).value();
                    view.commit_input(&text, window, cx);
                    window.blur(cx);
                }
                InputEvent::Blur => {
                    let text = input.read(cx).value();
                    view.commit_input(&text, window, cx);
                }
                _ => {}
            },
        );
        self.input = Some(input.clone());
        self.input_subscription = Some(subscription);
        input
    }
}

impl Render for ResetSlider {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if let Some(value) = self.pending_value.take() {
            if (self.slider.read(cx).value().end() - value).abs() > self.field.range().2 * 0.5 {
                self.slider
                    .update(cx, |slider, cx| slider.set_value(value, window, cx));
            }
        }
        let view = cx.entity();
        let input = self.ensure_input(window, cx);
        let current_value = self.slider.read(cx).value().end();
        let edit_value = self.edit_value(cx);
        if !self.editing && input.read(cx).value() != edit_value {
            input.update(cx, |input, cx| {
                input.set_value(edit_value.clone(), window, cx)
            });
        }
        let as_shot = self.field == ParamField::Kelvin && self.editor.read(cx).params.kelvin == 0.0;
        let (min, max, _) = self.field.range();
        let value = match self.field {
            ParamField::Exposure | ParamField::Local { index: 0, .. } => {
                format!("{current_value:+.2}")
            }
            ParamField::Kelvin if as_shot => format!("{current_value:.0}"),
            ParamField::Kelvin => format!("{current_value:.0}"),
            ParamField::SharpenRadius | ParamField::GrainSize => format!("{current_value:.1}"),
            _ if current_value == 0.0 => "0".into(),
            _ => format!("{current_value:+.0}"),
        };
        let min_max = if self.field == ParamField::Kelvin {
            Some((min, max))
        } else {
            None
        };
        let view_for_edit = view.clone();
        let view_for_reset = view.clone();
        let view_for_keys = view.clone();
        let (track_start, track_end) = match self.field {
            ParamField::Kelvin | ParamField::SkinTemperature => (0x3274BD, 0xC6AD42),
            ParamField::Tint | ParamField::SkinTint => (0x5A945C, 0xAA4DA3),
            ParamField::Vibrance => (0x727272, 0xD75680),
            ParamField::Saturation => (0x727272, 0xD26251),
            _ => (0x5E5E5E, 0x939393),
        };
        let track_colors=match self.field {
            ParamField::Hsl {sector,component}=>mixer_track_colors(sector,component),
            _=>vec![track_start,track_end],
        };
        let is_modified = if self.field == ParamField::Kelvin {
            !as_shot
        } else {
            (current_value - self.field.default()).abs() > 1e-3
        };
        let value_color = if is_modified {
            theme::ACCENT
        } else {
            theme::TEXT_PRIMARY
        };
        let always_input = matches!(self.field, ParamField::Kelvin | ParamField::Tint);
        let value_width = if always_input { 64.0 } else { 84.0 };
        let value_element = if self.editing || always_input {
            Input::new(&input)
                .appearance(always_input)
                .bordered(always_input)
                .focus_bordered(always_input)
                .text_color(theme::rgb(value_color))
                .font_family("monospace")
                .text_size(px(13.0))
                .w(px(value_width))
                .flex_shrink_0()
                .into_any_element()
        } else {
            div()
                .id("slider-value")
                .w(px(value_width))
                .flex_shrink_0()
                .text_right()
                .text_color(theme::rgb(value_color))
                .font_family("monospace")
                .text_size(px(13.0))
                .whitespace_nowrap()
                .cursor_text()
                .child(value)
                .on_click(move |_, window, cx| {
                    view_for_edit.update(cx, |slider, cx| slider.begin_edit(window, cx));
                })
                .into_any_element()
        };
        div()
            .h(px(theme::ROW_H))
            .flex_shrink_0()
            .text_color(theme::rgb(theme::TEXT_PRIMARY))
            .flex()
            .flex_col()
            .justify_center()
            .capture_any_mouse_down(move |event: &MouseDownEvent, window, cx| {
                view_for_reset.update(cx, |slider, cx| {
                    slider.project.update(cx, |project, _| {
                        if event.click_count < 2 {
                            project.begin_history_gesture();
                        } else {
                            project.end_history_gesture();
                        }
                    });
                });
                if event.click_count >= 2 {
                    view_for_reset.update(cx, |slider, cx| slider.reset(window, cx));
                    cx.stop_propagation();
                }
            })
            .on_key_down(move |event, window, cx| {
                if event.keystroke.key == "escape" {
                    view_for_keys.update(cx, |slider, cx| slider.cancel_input(window, cx));
                    cx.stop_propagation();
                }
            })
            .child(
                div()
                    .h(px(22.0))
                    .flex_shrink_0()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .items_center()
                            .gap_1()
                            .child(
                                div()
                                    .whitespace_nowrap()
                                    .text_color(theme::rgb(theme::TEXT_SECONDARY))
                                    .text_size(px(12.0))
                                    .child(self.field.label()),
                            )
                            .children(as_shot.then(|| {
                                div()
                                    .text_size(px(10.0))
                                    .text_color(theme::rgb(theme::TEXT_DISABLED))
                                    .child("原照")
                            })),
                    )
                    .child(value_element),
            )
            .child(
                div()
                    .h(px(18.0))
                    .w_full()
                    .relative()
                    .flex()
                    .flex_col()
                    .child(
                        div()
                            .absolute()
                            .top(px(6.0))
                            .left_0()
                            .w_full()
                            .h(px(if matches!(self.field,ParamField::Hsl {..}) {4.0} else {2.0}))
                            .flex()
                            .children(track_colors.windows(2).map(|colors|div().flex_1().h_full()
                                .bg(gpui_kit::linear_gradient(90.0,
                                    gpui_kit::linear_color_stop(theme::rgb(colors[0]),0.0),
                                    gpui_kit::linear_color_stop(theme::rgb(colors[1]),1.0))))),
                    )
                    .child(
                        Slider::new(&self.slider)
                            .h(px(14.0))
                            .w_full()
                            .bg(gpui_kit::rgba(0x00000000))
                            .text_color(theme::rgb(theme::TEXT_PRIMARY)),
                    )
                    .children(min_max.map(|(min, max)| {
                        div()
                            .h(px(4.0))
                            .flex()
                            .justify_between()
                            .text_size(px(8.0))
                            .text_color(theme::rgb(theme::TEXT_DISABLED))
                            .child(format!("{min:.0} K"))
                            .child(format!("{max:.0} K"))
                    })),
            )
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn skin_color_controls_are_signed_independent_and_reset_to_zero() {
        use super::ParamField::{SkinTemperature, SkinTint};
        let mut params = pm_engine::AdjustParams::default();
        for (field, label) in [(SkinTemperature, "皮肤冷暖"), (SkinTint, "皮肤色调")] {
            assert_eq!(field.label(), label);
            assert_eq!(field.range(), (-100.0, 100.0, 1.0));
            assert_eq!(field.default(), 0.0);
            assert!(field.is_ai());
            assert!(!field.is_geometry());
            for value in [-100.0, 100.0] {
                field.set_ui(&mut params, value);
                assert_eq!(field.get(&params), value);
                let other = if field == SkinTemperature { SkinTint } else { SkinTemperature };
                assert_eq!(other.get(&params), 0.0);
            }
            field.set(&mut params, field.default());
            assert_eq!(field.get(&params), 0.0);
        }
    }

    #[test]
    fn numeric_input_rejects_non_finite_values() {
        assert_eq!(super::parse_slider_value(" 0.75 "), Some(0.75));
        assert_eq!(super::parse_slider_value("5000K"), Some(5000.0));
        assert_eq!(super::parse_slider_value("+12"), Some(12.0));
        for value in ["NaN", "inf", "-inf", "1e99", "text"] {
            assert_eq!(super::parse_slider_value(value), None);
        }
    }

    #[test]
    fn neutral_gray_controls_use_independent_saved_values() {
        let mut params = pm_engine::AdjustParams::default();
        super::ParamField::NeutralGrayStereoscopic.set(&mut params, 35.0);
        assert_eq!(super::ParamField::NeutralGrayStereoscopic.get(&params), 35.0);
        assert!(super::ParamField::NeutralGrayStereoscopic.is_ai());
    }

    #[test]
    fn kelvin_slider_center_is_5000k() {
        use super::ParamField::Kelvin;
        let (min, max, _) = Kelvin.range();
        assert_eq!((min, max), (2000.0, 12500.0));
        let center = (min * max).sqrt();
        assert!((center - 5000.0).abs() < 1e-3);
    }

    #[test]
    fn kelvin_slider_switches_between_as_shot_and_absolute() {
        use super::ParamField::Kelvin;
        use pm_engine::AdjustParams;
        let mut p = AdjustParams::default();
        assert_eq!(Kelvin.range(), (2000.0, 12500.0, 50.0));
        assert_eq!(Kelvin.slider_value(&p, Some(5600.0)), 5600.0);
        Kelvin.set_ui(&mut p, 4200.0);
        assert_eq!(p.kelvin, 4200.0);
        assert_eq!(Kelvin.slider_value(&p, Some(5600.0)), 4200.0);
        Kelvin.set_ui(&mut p, 12500.0);
        assert_eq!(p.kelvin, 12500.0);
    }

    #[test]
    fn extended_and_newly_wired_fields_map_independently() {
        use super::ParamField;
        let mut p = pm_engine::AdjustParams::default();
        for (field, val) in [
            (ParamField::Silkworm, 42.0),
            (ParamField::BodySlim, 33.0),
            (ParamField::LongLegs, -25.0),
            (ParamField::Fade, 55.0),
            (ParamField::SoftGlow, 48.0),
            (ParamField::PortraitBlur, 64.0),
            (ParamField::ColorDispersion, 37.0),
            (ParamField::RadialBlur, 28.0),
            (ParamField::Sharpen, 60.0),
            (ParamField::Vignette, -30.0),
            (ParamField::GrainAmount, 45.0),
            (ParamField::CalibRh, -15.0),
            (ParamField::Distortion, 12.0),
        ] {
            field.set_ui(&mut p, val);
            assert_eq!(field.get(&p), val);
            let def = field.default();
            field.set(&mut p, def);
            assert_eq!(field.get(&p), def);
        }
        assert!(ParamField::BodySlim.is_geometry());
        assert!(!ParamField::LongLegs.is_geometry());
        assert!(ParamField::Silkworm.is_ai());
        ParamField::BwEnabled.set_ui(&mut p, 1.0);
        assert_eq!(p.bw_enabled, 1.0);
    }
}
