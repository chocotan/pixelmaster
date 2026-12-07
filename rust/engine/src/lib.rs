//! PixelMaster render engine — Halide product path.
//!
//! Deterministic preview/export pixels are owned by the sealed Halide worker
//! through `ProductHalideEngine` / `HalideEngine`. LibRaw decoding, JPEG
//! transport encoding, and non-pixel AI/tensor helpers remain in this crate.
//! The retired wgpu/WGSL adjustment DAG has been deleted in U7.

use anyhow::Result;

pub const LOCAL_ADJUSTMENT_MASKS: usize = 6;
pub const LOCAL_ADJUSTMENT_SEMANTICS: usize = 17;
pub const LOCAL_ADJUSTMENT_RECORDS: usize = 110;
pub const LOCAL_ADJUSTMENT_VALUES: usize = 12;
pub const LOCAL_ADJUSTMENT_BANK_LEN: usize = LOCAL_ADJUSTMENT_RECORDS * LOCAL_ADJUSTMENT_VALUES;
pub const LOCAL_HSL_BANK_LEN: usize = LOCAL_ADJUSTMENT_RECORDS * 24;
pub const LOCAL_CURVE_ACTIVE_LEN: usize = LOCAL_ADJUSTMENT_RECORDS;
pub const LOCAL_CURVE_SAMPLES: usize = pm_render_contract::LOCAL_CURVE_SAMPLES;
pub const LOCAL_CURVE_FLOATS: usize = pm_render_contract::LOCAL_CURVE_FLOATS;
pub const PM_LOCAL_ADJUSTMENT_SEMANTICS: usize = 17;
pub const PM_LOCAL_ADJUSTMENT_PERSON_SLOTS: usize = 4;
pub const PM_LOCAL_ADJUSTMENT_RECORDS: usize = 110;
pub const PM_LOCAL_ADJUSTMENT_VALUES: usize = 12;
pub const PM_LOCAL_ADJUSTMENT_HSL_VALUES: usize = 24;

const _: () = assert!(LOCAL_ADJUSTMENT_SEMANTICS == pm_render_contract::LOCAL_ADJUSTMENT_SEMANTICS);
const _: () = assert!(LOCAL_ADJUSTMENT_RECORDS == pm_render_contract::LOCAL_ADJUSTMENT_RECORDS);
const _: () = assert!(PM_LOCAL_ADJUSTMENT_VALUES == LOCAL_ADJUSTMENT_VALUES);

mod serde_local_adjustment_bank {
    use super::{LOCAL_ADJUSTMENT_BANK_LEN, LOCAL_ADJUSTMENT_SEMANTICS, LOCAL_ADJUSTMENT_VALUES};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(
        value: &[f32; LOCAL_ADJUSTMENT_BANK_LEN],
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        value.as_slice().serialize(serializer)
    }

    pub fn deserialize<'de, D>(
        deserializer: D,
    ) -> Result<[f32; LOCAL_ADJUSTMENT_BANK_LEN], D::Error>
    where
        D: Deserializer<'de>,
    {
        let values = Vec::<f32>::deserialize(deserializer)?;
        let values = if values.len() == 74 * LOCAL_ADJUSTMENT_VALUES {
            let mut migrated = vec![0.0; LOCAL_ADJUSTMENT_BANK_LEN];
            for mask in 0..6 {
                for semantic in 0..11 {
                    let old = (mask * 11 + semantic) * LOCAL_ADJUSTMENT_VALUES;
                    let new =
                        (mask * LOCAL_ADJUSTMENT_SEMANTICS + semantic) * LOCAL_ADJUSTMENT_VALUES;
                    migrated[new..new + LOCAL_ADJUSTMENT_VALUES]
                        .copy_from_slice(&values[old..old + LOCAL_ADJUSTMENT_VALUES]);
                }
            }
            for custom in 0..8 {
                let old = (66 + custom) * LOCAL_ADJUSTMENT_VALUES;
                let new = (102 + custom) * LOCAL_ADJUSTMENT_VALUES;
                migrated[new..new + LOCAL_ADJUSTMENT_VALUES]
                    .copy_from_slice(&values[old..old + LOCAL_ADJUSTMENT_VALUES]);
            }
            migrated
        } else {
            values
        };
        values.try_into().map_err(|values: Vec<f32>| {
            serde::de::Error::custom(format!(
                "expected {LOCAL_ADJUSTMENT_BANK_LEN} local adjustment values, got {}",
                values.len()
            ))
        })
    }
}

mod serde_local_hsl_bank {
    use super::{LOCAL_ADJUSTMENT_SEMANTICS, LOCAL_HSL_BANK_LEN};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(value: &[f32; LOCAL_HSL_BANK_LEN], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        value.as_slice().serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<[f32; LOCAL_HSL_BANK_LEN], D::Error>
    where
        D: Deserializer<'de>,
    {
        let values = Vec::<f32>::deserialize(deserializer)?;
        let values = if values.len() == 74 * 24 {
            let mut migrated = vec![0.0; LOCAL_HSL_BANK_LEN];
            for mask in 0..6 {
                for semantic in 0..11 {
                    let old = (mask * 11 + semantic) * 24;
                    let new = (mask * LOCAL_ADJUSTMENT_SEMANTICS + semantic) * 24;
                    migrated[new..new + 24].copy_from_slice(&values[old..old + 24]);
                }
            }
            for custom in 0..8 {
                let old = (66 + custom) * 24;
                let new = (102 + custom) * 24;
                migrated[new..new + 24].copy_from_slice(&values[old..old + 24]);
            }
            migrated
        } else {
            values
        };
        values.try_into().map_err(|values: Vec<f32>| {
            serde::de::Error::custom(format!(
                "expected {LOCAL_HSL_BANK_LEN} local HSL values, got {}",
                values.len()
            ))
        })
    }
}

mod serde_point_colors {
    use super::point_color::{PointColor, MAX_POINTS};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(
        value: &[PointColor; MAX_POINTS],
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        value.as_slice().serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<[PointColor; MAX_POINTS], D::Error>
    where
        D: Deserializer<'de>,
    {
        let mut values = Vec::<PointColor>::deserialize(deserializer)?;
        values.truncate(MAX_POINTS);
        while values.len() < MAX_POINTS {
            values.push(PointColor::default());
        }
        values
            .try_into()
            .map_err(|_| serde::de::Error::custom("expected 8 point color slots"))
    }
}

mod serde_local_curve_active {
    use super::{LOCAL_ADJUSTMENT_SEMANTICS, LOCAL_CURVE_ACTIVE_LEN};
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(
        value: &[u8; LOCAL_CURVE_ACTIVE_LEN],
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        value.as_slice().serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<[u8; LOCAL_CURVE_ACTIVE_LEN], D::Error>
    where
        D: Deserializer<'de>,
    {
        let values = Vec::<u8>::deserialize(deserializer)?;
        let values = if values.len() == 74 {
            let mut migrated = vec![0; LOCAL_CURVE_ACTIVE_LEN];
            for mask in 0..6 {
                for semantic in 0..11 {
                    migrated[mask * LOCAL_ADJUSTMENT_SEMANTICS + semantic] =
                        values[mask * 11 + semantic];
                }
            }
            migrated[102..110].copy_from_slice(&values[66..74]);
            migrated
        } else {
            values
        };
        values.try_into().map_err(|values: Vec<u8>| {
            serde::de::Error::custom(format!(
                "expected {LOCAL_CURVE_ACTIVE_LEN} local curve flags, got {}",
                values.len()
            ))
        })
    }
}

#[cfg(feature = "native-capi")]
pub mod capi;
#[cfg(feature = "native-capi")]
pub mod edit_capi;
#[cfg(feature = "native-capi")]
pub mod crop_capi;

// Fixed 64-bit native ABI; Qt headers assert these layouts independently.
pub const PM_FRAME_SIZE: usize = 32;
pub const PM_BYTES_SIZE: usize = 16;
pub const PM_ADJUSTMENTS_SIZE: usize = 16548;
pub const PM_ADJUSTMENTS_LT_ADJUSTMENT_BANK_OFFSET: usize = 220;
pub const PM_ADJUSTMENTS_LT_HSL_BANK_OFFSET: usize = 5500;
pub const PM_ADJUSTMENTS_LT_CURVE_ACTIVE_OFFSET: usize = 16060;
pub const PM_ADJUSTMENTS_NEUTRAL_GRAY_STEREOSCOPIC_OFFSET: usize = 16256;

pub mod backend_selection;
pub mod crop;
pub mod dcp;
pub mod project;
pub mod presets;
mod parameter_document;
pub mod decode;
pub mod halide_client;
pub mod halide_engine;
pub mod halide_params;
pub mod pixcake_wb_tables;
pub mod hdr;
pub mod product_halide;
pub mod profiles;
pub mod point_color;
pub mod auto_geometry;
pub mod raw;
pub mod visual_regression;

pub use backend_selection::{HalideBackend, PinnedWorkerExecutable, ResolvedHalideWorker};
pub use halide_client::{
    HalideAiArtifact, HalideAiArtifactPayload, HalideAiRetryRequired, HalideClient,
    PreparedAiInput, ShutdownOutcome,
};
pub use halide_engine::HalideEngine;
pub use halide_params::{
    HalideParameterSnapshot, HalideSidecarDescriptor, HALIDE_PARAMETER_SCHEMA_REVISION,
};
pub use pm_render_contract::{RendererState, SourceRgbStatistics, SourceRgbStatisticsRegion};
pub use product_halide::{ProductExportTilePlan, ProductHalideEngine, PRODUCT_EXPORT_TILE_EDGE};

pub use decode::{
    decode_file, decode_file_with_route, linear_to_srgb, read_source_orientation,
    source_decoder_route, srgb_to_linear, thumbnail, DecodedImage, ExifInfo, SourceEncoding,
    SOURCE_DECODER_REVISION,
};
pub use raw::AsShotWb;

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct AdjustParams {
    /// Source-relative non-destructive crop/rotate transaction.
    pub crop: crop::CropSettings,
    pub exposure: f32,         // EV stops, -5..5
    pub hdr_enabled:bool,
    pub hdr_max_ev:f32,
    pub sdr_brightness:f32,
    pub sdr_contrast:f32,
    pub sdr_highlights:f32,
    pub sdr_shadows:f32,
    pub sdr_whites:f32,
    pub sdr_clarity:f32,
    pub contrast: f32,         // -100..100
    pub saturation: f32,       // -100..100
    pub vibrance: f32,         // -100..100 (protects saturated pixels)
    pub highlights: f32,       // -100..100
    pub shadows: f32,          // -100..100
    pub whites: f32,           // -100..100
    pub blacks: f32,           // -100..100
    pub kelvin: f32,           // 2000..12000, 0 = use relative temperature instead
    pub temperature: f32,      // -100..100 (raster WB)
    pub tint: f32,             // -100..100 green/magenta
    pub levels_in_black: f32,  // 0..1
    pub levels_in_white: f32,  // 0..1
    pub levels_gamma: f32,     // 0.2..5
    pub levels_out_black: f32, // 0..1
    pub levels_out_white: f32, // 0..1
    pub brightness: f32,       // -100..100 亮度（gamma 枢轴，端点不动）
    pub texture: f32,          // -100..100 纹理（细尺度细节）
    pub clarity: f32,          // -100..100 清晰度（中尺度局部对比）
    pub dehaze: f32,           // -100..100 祛雾（去灰纱+饱和联动）
    // ---- 校准（LR Calibration：三原色色度调整）----
    pub calib_rh: f32, // 红原色色相 -100..100（绕白点旋转 ±30°）
    pub calib_rs: f32, // 红原色饱和 -100..100
    pub calib_gh: f32,
    pub calib_gs: f32,
    pub calib_bh: f32,
    pub calib_bs: f32,
    // ---- 局部影调（实例 x 语义蒙版内的影调链）----
    pub lt_mask: f32,     // 0=off 1=all people 2=background 3..6=person slot 0..3
    pub lt_semantic: f32, // 0=whole person 1=face skin 2=all skin 3=clothes 4=hair
    pub lt_exposure: f32, // -5..5
    pub lt_contrast: f32, // -100..100
    pub lt_brightness: f32,
    pub lt_highlights: f32,
    pub lt_shadows: f32,
    pub lt_whites: f32,
    pub lt_blacks: f32,
    pub lt_texture: f32,
    pub lt_clarity: f32,
    pub lt_dehaze: f32,
    pub lt_vibrance: f32,
    pub lt_saturation: f32,
    /// Independent local controls: mask 1..6 x semantic 0..14 x 12 values.
    #[serde(with = "serde_local_adjustment_bank")]
    pub lt_adjustment_bank: [f32; LOCAL_ADJUSTMENT_BANK_LEN],
    /// Per-record local HSL controls, canonical record-major, 8 sectors x 3.
    #[serde(with = "serde_local_hsl_bank")]
    pub lt_hsl_bank: [f32; LOCAL_HSL_BANK_LEN],
    /// Explicitly enables a local curve record even when its LUT is identity.
    #[serde(with = "serde_local_curve_active")]
    pub lt_curve_active: [u8; LOCAL_CURVE_ACTIVE_LEN],
    pub sharpen: f32,              // 0..150 (LR 量程)
    pub noise_reduction: f32,      // 0..100 噪点消除（亮度）
    pub sharpen_radius: f32,       // 0.5..3 锐化半径
    pub sharpen_detail: f32,       // 0..100 细节（低=只锐化强边缘）
    pub color_noise: f32,          // 0..100 减少杂色（色度降噪）
    pub grain_amount: f32,         // 0..100
    pub grain_size: f32,           // 0.2..4
    pub vignette: f32,             // -100..100
    pub vignette_mid: f32,         // 0..100
    pub distortion: f32,           // -100..100
    pub chromatic_aberration: f32, // -100..100
    pub keystone_v: f32,           // -100..100
    pub keystone_h: f32,           // -100..100
    pub rotate: f32,               // degrees
    pub zoom: f32,                 // >= 0.05
    pub pan_x: f32,                // UV offset, source fraction (-0.5..0.5 useful)
    pub pan_y: f32,
    pub apply_curve: f32,  // 1=apply tone curves, 0=skip (reference underlay)
    pub skin_smooth: f32,  // 0..100 磨皮（频分，脸区蒙版）
    pub active_face: f32,  // -1 = all faces, else face index
    pub blemish: f32,      // 0..100 祛斑祛痘（负向高频抑制）
    pub keep_texture: f32, // 0..100 旧工程质感保留参数
    pub neutral_gray_stereoscopic: f32, // 0..100 中性灰立体
    pub deoil: f32,        // 0..100 祛油光（正向高频+高光收敛）
    pub skin_texture: f32, // -100..100 纹理度（高频增益）
    pub skin_glow: f32,    // 0..100 光泽度
    // SDK AI retouch endpoints; independent from the legacy Halide beauty controls.
    pub retouch_textured: f32,
    pub retouch_neutral_gray: f32,
    pub retouch_blemish: f32,
    pub retouch_acne: f32,            // 0..100 祛痘子项（默认100）
    pub retouch_spot: f32,            // 0..100 祛斑子项（默认100）
    pub retouch_blemish_texture: f32, // 0..100 祛斑祛痘质感保留（默认0）
    pub retouch_flw: f32,
    pub retouch_face_skin_unify: f32,
    #[serde(rename = "retouchBodyHLSmooth")]
    pub retouch_body_hlsmooth: f32,
    pub retouch_body_neutral_gray: f32,
    pub retouch_eye_hxs: f32,
    pub retouch_body_blemish: f32,      // 0..100 身体祛瑕疵
    pub retouch_body_blemish_deep: f32, // 0..100 深度身体祛瑕疵
    pub retouch_quzhi: f32,             // 0 or 100 祛痣
    pub makeup_protect: f32,            // 0 or 100 妆容保护（眼影/腮红/眉眼唇）
    pub retouch_ttw: f32,               // 0..100 祛抬头纹
    pub retouch_yzw: f32,               // 0..100 祛眼周纹
    pub retouch_qyd: f32,               // 0..100 祛眼袋
    pub retouch_wocan_keep: f32,        // 0..100 卧蚕保留
    pub retouch_cw: f32,                // 0..100 唇纹修整
    pub retouch_jw: f32,                // 0..100 祛颈纹
    pub retouch_sxb: f32,               // 0..100 祛双下巴
    pub retouch_sxb_cd: f32,            // 0..100 双下巴祛除程度
    pub retouch_sxb_yy: f32,            // 0..100 双下巴阴影程度
    pub retouch_huxu: f32,              // 0..100 祛胡须
    pub retouch_qhq: f32,               // 0..100 祛胡青
    pub retouch_qhz: f32,               // 0..100 祛胡渣
    pub retouch_mow: f32,               // 0..100 祛木偶纹
    pub retouch_czw: f32,               // 0..100 祛川字纹
    pub retouch_furu: f32,              // 0..100 祛副乳
    // Batch 2 AI retouch endpoints: 3D lighting, teeth, hair suite, clothes wrinkle
    pub retouch_wg: f32,                 // 0..100 五官光影
    pub retouch_lk: f32,                 // 0..100 轮廓光影
    pub retouch_ycxc: f32,               // 0..100 牙齿祛瑕疵/修复
    pub retouch_ycby: f32,               // 0..100 牙齿边缘补齐
    pub retouch_qsf: f32,                // 0..100 祛背景碎发
    pub retouch_hair_smooth: f32,        // 0..100 头发柔顺
    pub retouch_hair_gloss: f32,         // 0..100 头发光泽
    pub retouch_hair_gray: f32,          // 0..100 祛白发
    pub retouch_hair_part: f32,          // 0..100 发缝填充
    pub retouch_hair_strand: f32,        // 0..100 祛人物碎发 / 发丝调整
    pub retouch_hair_color_unify: f32,   // -100..100 发色统一 (+: Pos / -: Neg)
    pub retouch_clothes_detail: f32,     // 0..100 衣服祛细褶皱
    pub retouch_clothes_coarse: f32,     // 0..100 衣服祛粗褶皱
    // Batch 3 AI retouch endpoints: Hand veins & hand neutral gray (deoil -> qyg)
    pub retouch_hand_veins: f32,         // 0..100 手部祛青筋
    pub retouch_hand_neutral: f32,       // 0..100 手部中性灰
    pub skin_whiten: f32,  // 0..100 美白
    pub skin_ruddy: f32,   // 0..100 红润
    pub skin_temperature: f32, // -100..100 负冷正暖
    pub skin_tint: f32,    // -100..100 负绿正洋红
    pub face_bright: f32,  // 0..100 面部提亮（高光保护）
    pub face_skin_uniform: f32, // 0..100 面部肤色统一
    pub body_skin_uniform: f32, // 0..100 身体肤色统一
    pub dark_circle: f32,  // 0..100 祛黑眼圈
    pub teeth_white: f32,  // 0..100 牙齿美白
    pub teeth_brightness: f32, // 0..100 LUT明度，默认70
    pub teeth_desaturation: f32, // 0..100 LUT祛黄，默认70
    pub eye_bright: f32,   // 0..100 亮眼
    pub eye_red: f32,      // 0..100 祛红血丝
    pub face_slim: f32,    // -100..100 瘦脸
    #[serde(default)]
    pub face_slim_left: f32, // -100..100 左脸独立瘦脸偏移
    #[serde(default)]
    pub face_slim_right: f32, // -100..100 右脸独立瘦脸偏移
    #[serde(default)]
    pub face_fluency: f32, // 0..100 面部流畅度
    pub face_small: f32,   // -100..100 小脸
    pub v_face: f32,       // -100..100 V脸
    pub chin_len: f32,     // -100..100 下巴长短
    pub chin_sharp: f32,   // -100..100 尖下巴
    pub eye_size: f32,     // -100..100 大眼
    pub eye_dist: f32,     // -100..100 眼距
    pub nose_size: f32,    // -100..100 鼻子大小
    pub mouth_size: f32,   // -100..100 嘴巴大小
    pub mouth_width: f32,  // -100..100 嘴宽
    // Extended pure-geometry facial reshaping controls (-100..100 or 0..100)
    pub quangu: f32,         // -100..100 颧骨
    pub hegu: f32,           // -100..100 颌骨
    pub face_width: f32,     // -100..100 脸宽
    pub temple: f32,         // -100..100 太阳穴
    pub dianxiaba: f32,      // -100..100 垫下巴
    pub shouxiaba: f32,      // -100..100 瘦下巴
    pub eye_width: f32,      // -100..100 眼宽
    pub eye_height: f32,     // -100..100 眼高
    pub eye_tilt: f32,       // -100..100 眼倾斜
    pub eye_corner_in: f32,  // 0..100 开眼角
    pub eye_corner_out: f32, // 0..100 开眼尾
    pub eye_lid_down: f32,   // 0..100 眼睑下至
    pub nose_len: f32,       // -100..100 鼻长短
    pub nose_tip: f32,       // -100..100 鼻尖大小
    pub nose_wing: f32,      // -100..100 鼻翼宽度
    pub nose_bridge: f32,    // -100..100 鼻梁宽度
    pub nose_root: f32,      // -100..100 瘦山根
    pub mouth_pos: f32,      // -100..100 嘴高低
    pub upper_lip: f32,      // -100..100 丰上唇
    pub lower_lip: f32,      // -100..100 丰下唇
    pub brow_height: f32,    // -100..100 眉高度
    pub brow_thick: f32,     // -100..100 眉粗细
    pub brow_len: f32,       // -100..100 眉长短
    pub brow_tilt: f32,      // -100..100 眉倾斜
    pub brow_tail: f32,      // -100..100 提眉尾
    pub hairline: f32,       // -100..100 发际线
    pub hair_crown: f32,     // 0..100 颅顶
    pub sym_liquify: f32,    // 0..100 对称液化
    pub smile: f32,          // 0..100 微笑嘴角
    // Extended pure-geometry body reshaping controls
    pub body_slim_inc: f32,    // 0..100 瘦身程度增强
    pub body_height: f32,      // 0..100 身高
    pub little_head: f32,      // -100..100 小头
    pub neck_len: f32,         // -100..100 脖子长度
    pub slim_neck: f32,        // 0..100 瘦脖子
    pub swan_neck: f32,        // 0..100 天鹅颈
    pub right_shoulder: f32,   // 0..100 直角肩
    pub slim_arm: f32,         // -100..100 瘦手臂
    pub slim_waist: f32,       // 0..100 瘦腰
    pub hips: f32,             // 0..100 美臀
    pub thigh: f32,            // 0..100 大腿
    pub calf: f32,             // 0..100 小腿
    pub pregnant_protect: f32, // 0..100 孕肚保护
    /// 8 hue sectors (red, orange, yellow, green, aqua, blue, purple, magenta)
    /// x: hue shift -100..100, y: saturation -100..100, z: luminance -100..100
    pub hsl: [[f32; 3]; 8],
    pub bw_enabled: f32,
    pub bw_mix: [f32; 8],
    /// Shadows/midtones/highlights/global: hue degrees, saturation, luminance.
    pub color_grading: [[f32; 3]; 4],
    pub grading_blending: f32,
    pub grading_balance: f32,
    pub profile_id: f32,
    pub profile_amount: f32,
    pub point_count: f32,
    #[serde(with = "serde_point_colors")]
    pub point_colors: [point_color::PointColor;point_color::MAX_POINTS],
    pub vignette_style:f32,
    pub vignette_feather:f32,
    pub vignette_roundness:f32,
    pub vignette_highlights:f32,
    pub grain_roughness:f32,
    /// LightCraft encoded-domain region curve: shadows/darks/lights/highlights.
    pub parametric_regions: [f32;4],
    pub parametric_splits: [f32;3],
    pub noise_reduction_detail: f32,
    pub noise_reduction_contrast: f32,
    pub color_noise_detail: f32,
    pub color_noise_smoothness: f32,
    pub sharpen_masking: f32,
    pub ai_denoise_amount:f32,
    pub silkworm: f32,
    pub body_slim: f32,
    pub long_legs: f32,
    pub fade: f32,
    pub soft_glow: f32,
    pub portrait_blur: f32,
    pub color_dispersion: f32,
    pub radial_blur: f32,
    // ---- Track A: Skin, Eye & Makeup Halide extensions ----
    pub skin_clarity: f32,           // -100..100 皮肤质感-清晰度
    pub skin_translucency: f32,      // 0..100 肤色透亮
    pub skin_tone_preset: f32,       // 0..8 肤色选择 (0=无, 1..8=粉白皮..冷棕古铜)
    pub skin_tone_preset_amount: f32, // 0..100 肤色选择程度
    pub face_hl_smooth: f32,         // 0..100 高低频磨皮（脸部）
    pub face_hl_high: f32,           // 0..100 高低频磨皮-高频 (default 55)
    pub face_hl_low: f32,            // 0..100 高低频磨皮-低频 (default 50)
    pub face_moisturize: f32,        // 0..100 水润磨皮（脸部）
    pub body_moisturize: f32,        // 0..100 水润磨皮（身体）
    pub stereo_highlight: f32,       // 0..100 高光立体
    pub stereo_shadow: f32,          // 0..100 阴影立体
    pub brow_enhance: f32,           // 0..100 眉毛增强
    pub eye_makeup_enhance: f32,     // 0..100 眼妆增强
    pub eye_makeup_sat: f32,         // -100..100 眼妆-饱和度
    pub eye_makeup_luma: f32,        // -100..100 眼妆-明度
    pub eye_makeup_stereo: f32,      // 0..100 眼妆-立体
    pub lip_enhance: f32,            // 0..100 唇妆增强
    pub lip_sat: f32,                // -100..100 唇妆-饱和度
    pub lip_luma: f32,               // -100..100 唇妆-明度
    pub lip_stereo: f32,             // 0..100 唇妆-立体
    pub eye_bright_white: f32,       // 0..100 亮眼-眼白提亮 (default 100)
    pub eye_bright_highlight: f32,   // 0..100 亮眼-眼神光 (default 100)
    pub eye_bright_pupil: f32,       // 0..100 亮眼-瞳孔增强 (default 100)
    // ---- Track B: Face Reshape left/right splits & extended face/body warps ----
    pub v_face_left: f32,
    pub v_face_right: f32,
    pub temple_left: f32,
    pub temple_right: f32,
    pub face_width_left: f32,
    pub face_width_right: f32,
    pub quangu_left: f32,
    pub quangu_right: f32,
    pub hegu_left: f32,
    pub hegu_right: f32,
    pub chin_sharp_left: f32,
    pub chin_sharp_right: f32,
    pub short_face: f32,             // 0..100 短脸
    pub chin_tuck: f32,              // 0..100 收下巴
    pub philtrum: f32,               // -100..100 人中
    pub mid_face: f32,               // -100..100 中庭
    pub lower_face: f32,             // -100..100 下庭
    pub forehead_width: f32,         // -100..100 额宽
    pub forehead_height: f32,        // -100..100 额高
    pub pupil_size: f32,             // 0..100 放大瞳孔
    pub eye_pos: f32,                // -100..100 眼高低
    pub nose_shift: f32,             // -100..100 鼻子偏移
    pub mouth_shift: f32,            // -100..100 嘴部偏移
    pub mouth_m: f32,                // 0..100 M唇
    pub mouth_tilt: f32,             // -100..100 嘴部倾斜
    pub brow_dist: f32,              // -100..100 眉间距
    pub brow_shape: f32,             // -100..100 眉型
    pub body_fluency: f32,           // 0..100 体态流畅
    pub chest_enlarge: f32,          // -100..100 丰胸
    pub chest_lift: f32,             // 0..100 挺胸
    pub shoulder_width: f32,         // -100..100 肩宽
    pub waist_len: f32,              // -100..100 腰长
    pub upper_body_len: f32,         // -100..100 上半身长
    pub long_legs_thigh: f32,        // -100..100 拉大腿
    pub long_legs_calf: f32,         // -100..100 拉小腿
    // ---- Track C: AI Retouch extensions (Batch-4) ----
    pub retouch_bbw: f32,            // 0..100 祛鼻背纹
    pub retouch_ljw: f32,            // 0..100 祛脸颊纹
    pub retouch_zzw: f32,            // 0..100 祛嘴周纹
    pub retouch_yjfg: f32,           // 0..100 眼镜祛反光
    pub retouch_sypt: f32,           // 0..100 祛双眼皮贴
    // ---- Track D: Body HLF sub-sliders, Retouch L/R splits & Beard protection, Eye/Brow L/R splits ----
    pub body_hl_high: f32,           // 0..100 身体高低频-高频 (default 55)
    pub body_hl_low: f32,            // 0..100 身体高低频-低频 (default 50)
    pub retouch_flw_left: f32,       // 0..100 祛法令纹-左
    pub retouch_flw_right: f32,      // 0..100 祛法令纹-右
    pub retouch_sypt_left: f32,      // 0..100 祛双眼皮贴-左
    pub retouch_sypt_right: f32,     // 0..100 祛双眼皮贴-右
    pub retouch_huxu_protect: f32,   // 0..100 胡型保护开关
    pub eye_size_left: f32,
    pub eye_size_right: f32,
    pub pupil_size_left: f32,
    pub pupil_size_right: f32,
    pub eye_height_left: f32,
    pub eye_height_right: f32,
    pub eye_width_left: f32,
    pub eye_width_right: f32,
    pub eye_pos_left: f32,
    pub eye_pos_right: f32,
    pub eye_corner_in_left: f32,
    pub eye_corner_in_right: f32,
    pub eye_corner_out_left: f32,
    pub eye_corner_out_right: f32,
    pub eye_lid_down_left: f32,
    pub eye_lid_down_right: f32,
    pub eye_tilt_left: f32,
    pub eye_tilt_right: f32,
    pub brow_thick_left: f32,
    pub brow_thick_right: f32,
    pub brow_tilt_left: f32,
    pub brow_tilt_right: f32,
    pub brow_height_left: f32,
    pub brow_height_right: f32,
    pub brow_shape_left: f32,
    pub brow_shape_right: f32,
    pub brow_len_left: f32,
    pub brow_len_right: f32,
    pub brow_tail_left: f32,
    pub brow_tail_right: f32,
    // ---- Track E (#84a): Upper/lower garment independent crease removal ----
    pub retouch_clothes_top_coarse: f32,
    pub retouch_clothes_top_detail: f32,
    pub retouch_clothes_bottom_coarse: f32,
    pub retouch_clothes_bottom_detail: f32,
    // ---- Track F (#76a): Lateral Hair Volume (master + L/R) ----
    pub hair_volume: f32,            // -100..100 发量调整
    pub hair_volume_left: f32,       // -100..100 发量调整-左
    pub hair_volume_right: f32,      // -100..100 发量调整-右
    // ---- Track G (#58b/#68a): Gum Reduction L/R & Eye Symmetry ----
    pub gum_reduce: f32,             // 0..100 露龈调整
    pub gum_reduce_left: f32,        // 0..100 露龈调整-左
    pub gum_reduce_right: f32,       // 0..100 露龈调整-右
    pub eye_sym: f32,                // 0..100 眼睛对称总开关/强度
    pub eye_sym_hori: f32,           // 0..100 水平对称 (default 100)
    pub eye_sym_size: f32,           // 0..100 大小对称 (default 100)
    pub eye_sym_ref: f32,            // 0=自动 / 1=参考左眼 / 2=参考右眼
    // ---- Track H (#76b/#68d/#37c): Hair Color 13 presets, Catchlight 12 overlays, Skin Picker ----
    pub hair_color_preset: f32,      // 0=原色, 1..13 13套发色
    pub hair_color_amount: f32,      // 0..100 发色浓度
    pub eyelight_preset: f32,        // 0=无, 1..12 12套眼神光
    pub eyelight_amount: f32,        // 0..100 眼神光总强度
    pub eyelight_left: f32,          // 0..100 左眼眼神光强度 (default 100)
    pub eyelight_right: f32,         // 0..100 右眼眼神光强度 (default 100)
    pub eyelight_rotation: f32,      // -90..90 旋转角度
    pub eyelight_offset_x: f32,      // -50..50 水平偏移
    pub eyelight_offset_y: f32,      // -50..50 垂直偏移
    pub eyelight_flip: f32,          // 0/100 水平翻转
    pub skin_picker_amount: f32,     // 0..100 肤色吸管目标统一强度
    pub skin_picker_r: f32,          // 0..255 目标肤色 R
    pub skin_picker_g: f32,          // 0..255 目标肤色 G
    pub skin_picker_b: f32,          // 0..255 目标肤色 B
    // ---- Track I (#58c/#62d/#42a): 3D Face Reshape, 3D Smile & Cosmetic Makeup Library ----
    pub face3d_pitch: f32,           // -100..100 3D塑颜-上下仰俯
    pub face3d_yaw: f32,             // -100..100 3D塑颜-左右转向
    pub face3d_roll: f32,            // -100..100 3D塑颜-倾斜
    pub smile_3d: f32,               // 0..100 3D微笑嘴角
    pub makeup_lip_color: f32,       // 0=原色, 1..10 口红色号
    pub makeup_lip_amount: f32,      // 0..100 口红浓度
    pub makeup_blush_color: f32,     // 0=无, 1..8 腮红色号
    pub makeup_blush_amount: f32,    // 0..100 腮红浓度
    pub makeup_contact_preset: f32,  // 0=无, 1..8 美瞳色号
    pub makeup_contact_amount: f32,  // 0..100 美瞳浓度
    pub makeup_theme: f32,           // 0=无, 1..7 主题妆容套装
    pub makeup_theme_amount: f32,    // 0..100 主题妆容总浓度
    // ---- Track J (Phase 2 AI Models): Foot Veins, Stretch Marks, Tooth Repair, Eyelid, Makeup Removal, Clavicle, Plump ----
    pub retouch_foot_veins: f32,     // 0..100 #79b 脚部祛青筋
    pub retouch_stretch_marks: f32,  // 0..100 #20b 祛妊娠纹
    pub retouch_tooth_repair: f32,   // 0..100 #62b 牙齿修复
    pub retouch_eyelid: f32,         // 0..100 #68c 双眼皮生成
    pub retouch_makeup_removal: f32, // 0..100 #42b 妆容减淡
    pub retouch_clavicle: f32,       // 0..100 #37a 锁骨增强
    pub retouch_plump: f32,          // 0..100 #58e 面部丰盈
    pub retouch_jawline: f32,        // 0..100 #20a 下颌线增强
    pub retouch_tattoo_remove: f32,  // 0..100 #20e AI 祛纹身
}

impl Default for AdjustParams {
    fn default() -> Self {
        Self {
            crop: crop::CropSettings::default(),
            parametric_regions: [0.0;4],
            parametric_splits: [25.0,50.0,75.0],
            noise_reduction_detail:50.0,
            noise_reduction_contrast:0.0,
            color_noise_detail:50.0,
            color_noise_smoothness:50.0,
            sharpen_masking:0.0,
            ai_denoise_amount:0.0,
            exposure: 0.0,
            hdr_enabled:false,hdr_max_ev:3.0,
            sdr_brightness:0.0,sdr_contrast:0.0,sdr_highlights:0.0,sdr_shadows:0.0,sdr_whites:0.0,sdr_clarity:0.0,
            contrast: 0.0,
            saturation: 0.0,
            vibrance: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            kelvin: 0.0,
            temperature: 0.0,
            tint: 0.0,
            levels_in_black: 0.0,
            levels_in_white: 1.0,
            levels_gamma: 1.0,
            levels_out_black: 0.0,
            levels_out_white: 1.0,
            brightness: 0.0,
            texture: 0.0,
            clarity: 0.0,
            dehaze: 0.0,
            calib_rh: 0.0,
            calib_rs: 0.0,
            calib_gh: 0.0,
            calib_gs: 0.0,
            calib_bh: 0.0,
            calib_bs: 0.0,
            lt_mask: 0.0,
            lt_semantic: 0.0,
            lt_exposure: 0.0,
            lt_contrast: 0.0,
            lt_brightness: 0.0,
            lt_highlights: 0.0,
            lt_shadows: 0.0,
            lt_whites: 0.0,
            lt_blacks: 0.0,
            lt_texture: 0.0,
            lt_clarity: 0.0,
            lt_dehaze: 0.0,
            lt_vibrance: 0.0,
            lt_saturation: 0.0,
            lt_adjustment_bank: [0.0; LOCAL_ADJUSTMENT_BANK_LEN],
            lt_hsl_bank: [0.0; LOCAL_HSL_BANK_LEN],
            lt_curve_active: [0; LOCAL_CURVE_ACTIVE_LEN],
            sharpen: 0.0,
            noise_reduction: 0.0,
            sharpen_radius: 1.0,
            sharpen_detail: 25.0,
            color_noise: 0.0,
            grain_amount: 0.0,
            grain_size: 1.0,
            vignette: 0.0,
            vignette_mid: 50.0,
            distortion: 0.0,
            chromatic_aberration: 0.0,
            keystone_v: 0.0,
            keystone_h: 0.0,
            rotate: 0.0,
            zoom: 1.0,
            pan_x: 0.0,
            pan_y: 0.0,
            apply_curve: 1.0,
            skin_smooth: 0.0,
            active_face: -1.0,
            blemish: 0.0,
            keep_texture: 50.0,
            neutral_gray_stereoscopic: 0.0,
            deoil: 0.0,
            skin_texture: 0.0,
            skin_glow: 0.0,
            retouch_textured: 0.0,
            retouch_neutral_gray: 0.0,
            retouch_blemish: 0.0,
            retouch_acne: 100.0,
            retouch_spot: 100.0,
            retouch_blemish_texture: 0.0,
            retouch_flw: 0.0,
            retouch_face_skin_unify: 0.0,
            retouch_body_hlsmooth: 0.0,
            retouch_body_neutral_gray: 0.0,
            retouch_eye_hxs: 0.0,
            retouch_body_blemish: 0.0,
            retouch_body_blemish_deep: 0.0,
            retouch_quzhi: 0.0,
            makeup_protect: 0.0,
            retouch_ttw: 0.0,
            retouch_yzw: 0.0,
            retouch_qyd: 0.0,
            retouch_wocan_keep: 0.0,
            retouch_cw: 0.0,
            retouch_jw: 0.0,
            retouch_sxb: 0.0,
            retouch_sxb_cd: 0.0,
            retouch_sxb_yy: 0.0,
            retouch_huxu: 0.0,
            retouch_qhq: 0.0,
            retouch_qhz: 0.0,
            retouch_mow: 0.0,
            retouch_czw: 0.0,
            retouch_furu: 0.0,
            retouch_wg: 0.0,
            retouch_lk: 0.0,
            retouch_ycxc: 0.0,
            retouch_ycby: 0.0,
            retouch_qsf: 0.0,
            retouch_hair_smooth: 0.0,
            retouch_hair_gloss: 0.0,
            retouch_hair_gray: 0.0,
            retouch_hair_part: 0.0,
            retouch_hair_strand: 0.0,
            retouch_hair_color_unify: 0.0,
            retouch_clothes_detail: 0.0,
            retouch_clothes_coarse: 0.0,
            retouch_hand_veins: 0.0,
            retouch_hand_neutral: 0.0,
            skin_whiten: 0.0,
            skin_ruddy: 0.0,
            skin_temperature: 0.0,
            skin_tint: 0.0,
            face_bright: 0.0,
            face_skin_uniform: 0.0,
            body_skin_uniform: 0.0,
            dark_circle: 0.0,
            teeth_white: 0.0,
            teeth_brightness: 70.0,
            teeth_desaturation: 70.0,
            eye_bright: 0.0,
            eye_red: 0.0,
            face_slim: 0.0,
            face_slim_left: 0.0,
            face_slim_right: 0.0,
            face_fluency: 0.0,
            face_small: 0.0,
            v_face: 0.0,
            chin_len: 0.0,
            chin_sharp: 0.0,
            eye_size: 0.0,
            eye_dist: 0.0,
            nose_size: 0.0,
            mouth_size: 0.0,
            mouth_width: 0.0,
            quangu: 0.0,
            hegu: 0.0,
            face_width: 0.0,
            temple: 0.0,
            dianxiaba: 0.0,
            shouxiaba: 0.0,
            eye_width: 0.0,
            eye_height: 0.0,
            eye_tilt: 0.0,
            eye_corner_in: 0.0,
            eye_corner_out: 0.0,
            eye_lid_down: 0.0,
            nose_len: 0.0,
            nose_tip: 0.0,
            nose_wing: 0.0,
            nose_bridge: 0.0,
            nose_root: 0.0,
            mouth_pos: 0.0,
            upper_lip: 0.0,
            lower_lip: 0.0,
            brow_height: 0.0,
            brow_thick: 0.0,
            brow_len: 0.0,
            brow_tilt: 0.0,
            brow_tail: 0.0,
            hairline: 0.0,
            hair_crown: 0.0,
            sym_liquify: 0.0,
            smile: 0.0,
            body_slim_inc: 0.0,
            body_height: 0.0,
            little_head: 0.0,
            neck_len: 0.0,
            slim_neck: 0.0,
            swan_neck: 0.0,
            right_shoulder: 0.0,
            slim_arm: 0.0,
            slim_waist: 0.0,
            hips: 0.0,
            thigh: 0.0,
            calf: 0.0,
            pregnant_protect: 0.0,
            hsl: [[0.0; 3]; 8],
            bw_enabled: 0.0,
            bw_mix: [0.0; 8],
            color_grading: [[0.0; 3]; 4],
            grading_blending: 50.0,
            grading_balance: 0.0,
            profile_id: 0.0,
            profile_amount: 100.0,
            point_count: 0.0,
            point_colors: [point_color::PointColor::default();point_color::MAX_POINTS],
            vignette_style:0.0,
            vignette_feather:50.0,
            vignette_roundness:0.0,
            vignette_highlights:0.0,
            grain_roughness:50.0,
            silkworm: 0.0,
            body_slim: 0.0,
            long_legs: 0.0,
            fade: 0.0,
            soft_glow: 0.0,
            portrait_blur: 0.0,
            color_dispersion: 0.0,
            radial_blur: 0.0,
            skin_clarity: 0.0,
            skin_translucency: 0.0,
            skin_tone_preset: 0.0,
            skin_tone_preset_amount: 0.0,
            face_hl_smooth: 0.0,
            face_hl_high: 55.0,
            face_hl_low: 50.0,
            face_moisturize: 0.0,
            body_moisturize: 0.0,
            stereo_highlight: 0.0,
            stereo_shadow: 0.0,
            brow_enhance: 0.0,
            eye_makeup_enhance: 0.0,
            eye_makeup_sat: 0.0,
            eye_makeup_luma: 0.0,
            eye_makeup_stereo: 0.0,
            lip_enhance: 0.0,
            lip_sat: 0.0,
            lip_luma: 0.0,
            lip_stereo: 0.0,
            eye_bright_white: 80.0,
            eye_bright_highlight: 80.0,
            eye_bright_pupil: 100.0,
            v_face_left: 0.0,
            v_face_right: 0.0,
            temple_left: 0.0,
            temple_right: 0.0,
            face_width_left: 0.0,
            face_width_right: 0.0,
            quangu_left: 0.0,
            quangu_right: 0.0,
            hegu_left: 0.0,
            hegu_right: 0.0,
            chin_sharp_left: 0.0,
            chin_sharp_right: 0.0,
            short_face: 0.0,
            chin_tuck: 0.0,
            philtrum: 0.0,
            mid_face: 0.0,
            lower_face: 0.0,
            forehead_width: 0.0,
            forehead_height: 0.0,
            pupil_size: 0.0,
            eye_pos: 0.0,
            nose_shift: 0.0,
            mouth_shift: 0.0,
            mouth_m: 0.0,
            mouth_tilt: 0.0,
            brow_dist: 0.0,
            brow_shape: 0.0,
            body_fluency: 0.0,
            chest_enlarge: 0.0,
            chest_lift: 0.0,
            shoulder_width: 0.0,
            waist_len: 0.0,
            upper_body_len: 0.0,
            long_legs_thigh: 0.0,
            long_legs_calf: 0.0,
            retouch_bbw: 0.0,
            retouch_ljw: 0.0,
            retouch_zzw: 0.0,
            retouch_yjfg: 0.0,
            retouch_sypt: 0.0,
            body_hl_high: 55.0,
            body_hl_low: 50.0,
            retouch_flw_left: 0.0,
            retouch_flw_right: 0.0,
            retouch_sypt_left: 0.0,
            retouch_sypt_right: 0.0,
            retouch_huxu_protect: 0.0,
            eye_size_left: 0.0,
            eye_size_right: 0.0,
            pupil_size_left: 0.0,
            pupil_size_right: 0.0,
            eye_height_left: 0.0,
            eye_height_right: 0.0,
            eye_width_left: 0.0,
            eye_width_right: 0.0,
            eye_pos_left: 0.0,
            eye_pos_right: 0.0,
            eye_corner_in_left: 0.0,
            eye_corner_in_right: 0.0,
            eye_corner_out_left: 0.0,
            eye_corner_out_right: 0.0,
            eye_lid_down_left: 0.0,
            eye_lid_down_right: 0.0,
            eye_tilt_left: 0.0,
            eye_tilt_right: 0.0,
            brow_thick_left: 0.0,
            brow_thick_right: 0.0,
            brow_tilt_left: 0.0,
            brow_tilt_right: 0.0,
            brow_height_left: 0.0,
            brow_height_right: 0.0,
            brow_shape_left: 0.0,
            brow_shape_right: 0.0,
            brow_len_left: 0.0,
            brow_len_right: 0.0,
            brow_tail_left: 0.0,
            brow_tail_right: 0.0,
            retouch_clothes_top_coarse: 0.0,
            retouch_clothes_top_detail: 0.0,
            retouch_clothes_bottom_coarse: 0.0,
            retouch_clothes_bottom_detail: 0.0,
            hair_volume: 0.0,
            hair_volume_left: 0.0,
            hair_volume_right: 0.0,
            gum_reduce: 0.0,
            gum_reduce_left: 0.0,
            gum_reduce_right: 0.0,
            eye_sym: 0.0,
            eye_sym_hori: 100.0,
            eye_sym_size: 100.0,
            eye_sym_ref: 0.0,
            hair_color_preset: 0.0,
            hair_color_amount: 0.0,
            eyelight_preset: 0.0,
            eyelight_amount: 0.0,
            eyelight_left: 100.0,
            eyelight_right: 100.0,
            eyelight_rotation: 0.0,
            eyelight_offset_x: 0.0,
            eyelight_offset_y: 0.0,
            eyelight_flip: 0.0,
            skin_picker_amount: 0.0,
            skin_picker_r: 226.0,
            skin_picker_g: 184.0,
            skin_picker_b: 162.0,
            face3d_pitch: 0.0,
            face3d_yaw: 0.0,
            face3d_roll: 0.0,
            smile_3d: 0.0,
            makeup_lip_color: 0.0,
            makeup_lip_amount: 0.0,
            makeup_blush_color: 0.0,
            makeup_blush_amount: 0.0,
            makeup_contact_preset: 0.0,
            makeup_contact_amount: 0.0,
            makeup_theme: 0.0,
            makeup_theme_amount: 0.0,
            retouch_foot_veins: 0.0,
            retouch_stretch_marks: 0.0,
            retouch_tooth_repair: 0.0,
            retouch_eyelid: 0.0,
            retouch_makeup_removal: 0.0,
            retouch_clavicle: 0.0,
            retouch_plump: 0.0,
            retouch_jawline: 0.0,
            retouch_tattoo_remove: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub enum CurvePreset {
    #[default]
    Linear,
    SCurve,
    Fade,
}

impl CurvePreset {
    pub fn from_str(s: &str) -> Self {
        match s {
            "s" | "scurve" => Self::SCurve,
            "fade" => Self::Fade,
            _ => Self::Linear,
        }
    }
}

pub struct Frame {
    pub rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// wall time of render + final RGBA8 readback, milliseconds
    pub gpu_ms: f64,
    /// mipmap level used for this render (0 = full resolution)
    pub mip: u32,
}

/// Pure-Rust JPEG encode (default). Adequate for M0; the SIMD turbo path
/// stays available behind the `turbo` cargo feature if ever needed.
pub fn encode_jpeg(frame: &Frame, quality: u8) -> Result<(Vec<u8>, f64)> {
    let t0 = std::time::Instant::now();
    let mut buf = Vec::new();
    let encoder = jpeg_encoder::Encoder::new(&mut buf, quality);
    encoder.encode(
        &frame.rgba,
        frame.width as u16,
        frame.height as u16,
        jpeg_encoder::ColorType::Rgba,
    )?;
    Ok((buf, t0.elapsed().as_secs_f64() * 1000.0))
}

/// Optional SIMD encoder (feature `turbo`).
#[cfg(feature = "turbo")]
pub fn encode_jpeg_turbo(frame: &Frame, quality: i32) -> Result<(Vec<u8>, f64)> {
    let t0 = std::time::Instant::now();
    let image = turbojpeg::Image {
        pixels: frame.rgba.as_slice(),
        width: frame.width as usize,
        pitch: frame.width as usize * 4,
        height: frame.height as usize,
        format: turbojpeg::PixelFormat::RGBA,
    };
    let buf = turbojpeg::compress(image, quality, turbojpeg::Subsamp::Sub2x2)?;
    Ok((buf.to_vec(), t0.elapsed().as_secs_f64() * 1000.0))
}

/// LR Calibration：三原色色度调整 → 线性 sRGB 3×3 变换矩阵。
/// 原色 xy 绕 D65 白点旋转（色相）/ 沿径向缩放（饱和），重解列缩放保持白点不动。
/// 返回 (行主序矩阵, 启用标志)。
pub(crate) fn calibration_matrix(p: &AdjustParams) -> ([[f32; 3]; 3], f32) {
    const PRIM: [[f32; 2]; 3] = [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]]; // sRGB R/G/B xy
    const W: [f32; 2] = [0.31271, 0.32902]; // D65
    const XYZ2SRGB: [[f32; 3]; 3] = [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.969266, 1.8760108, 0.041556],
        [0.0556434, -0.2040259, 1.0572252],
    ];
    let hs = [p.calib_rh, p.calib_gh, p.calib_bh];
    // Primary saturations (calib_rs/gs/bs) are executed directly in Halide via
    // exact Tuling ETEffect_11_1_0_LrCalibration pass 2 (HSV primary weighting);
    // keep the linear-RGB chromaticity matrix focused on primary hue rotations.
    if hs.iter().all(|v| v.abs() < 1e-4) {
        return ([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], 0.0);
    }
    // 修改后的原色 xy → XYZ（Y=1），作为矩阵列
    let mut cols = [[0.0f32; 3]; 3]; // [primary][xyz]
    for i in 0..3 {
        let dx = PRIM[i][0] - W[0];
        let dy = PRIM[i][1] - W[1];
        let ang = hs[i] / 100.0 * 30.0f32.to_radians();
        let (sin, cos) = ang.sin_cos();
        let x = W[0] + (dx * cos - dy * sin);
        let y = (W[1] + (dx * sin + dy * cos)).max(0.001);
        cols[i] = [x / y, 1.0, (1.0 - x - y) / y];
    }
    // P（列为原色 XYZ）
    let pmat = [
        [cols[0][0], cols[1][0], cols[2][0]],
        [cols[0][1], cols[1][1], cols[2][1]],
        [cols[0][2], cols[1][2], cols[2][2]],
    ];
    // 白点 XYZ
    let wxyz = [W[0] / W[1], 1.0, (1.0 - W[0] - W[1]) / W[1]];
    // 3x3 逆（伴随矩阵）
    let inv = |m: [[f32; 3]; 3]| -> [[f32; 3]; 3] {
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        let id = 1.0 / det;
        [
            [
                (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * id,
                (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * id,
                (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * id,
            ],
            [
                (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * id,
                (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * id,
                (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * id,
            ],
            [
                (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * id,
                (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * id,
                (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * id,
            ],
        ]
    };
    let mul = |a: [[f32; 3]; 3], b: [[f32; 3]; 3]| -> [[f32; 3]; 3] {
        let mut r = [[0.0f32; 3]; 3];
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
            }
        }
        r
    };
    let pinv = inv(pmat);
    let s = [
        pinv[0][0] * wxyz[0] + pinv[0][1] * wxyz[1] + pinv[0][2] * wxyz[2],
        pinv[1][0] * wxyz[0] + pinv[1][1] * wxyz[1] + pinv[1][2] * wxyz[2],
        pinv[2][0] * wxyz[0] + pinv[2][1] * wxyz[1] + pinv[2][2] * wxyz[2],
    ];
    let scaled = [
        [pmat[0][0] * s[0], pmat[0][1] * s[1], pmat[0][2] * s[2]],
        [pmat[1][0] * s[0], pmat[1][1] * s[1], pmat[1][2] * s[2]],
        [pmat[2][0] * s[0], pmat[2][1] * s[1], pmat[2][2] * s[2]],
    ];
    // `scaled` already maps RGB coefficients through the adjusted primaries into XYZ.
    // Mapping it back to sRGB is sufficient; multiplying SRGB2XYZ again would apply the
    // source color-space transform twice and move the neutral axis.
    (mul(XYZ2SRGB, scaled), 1.0)
}
