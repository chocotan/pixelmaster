mod clothes;

use super::*;
use pm_render_contract::semantics::ActiveFace;
use pm_render_contract::{FaceEdit, SkinTextureOverrides, SkinTextureValues, SkinTexturePreset};
use crate::{crop, point_color};
use super::serde_banks::{serde_local_adjustment_bank, serde_local_hsl_bank, serde_point_colors, serde_local_curve_active};

fn deserialize_reshape_side<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Option<f32>, D::Error> {
    let value = <f32 as serde::Deserialize>::deserialize(d)?;
    if !(-100.0..=100.0).contains(&value) {
        return Err(serde::de::Error::custom("reshape side must be finite and in -100..=100"));
    }
    Ok(Some(value))
}

fn default_color_match_scale() -> f32 {
    100.0
}

fn deserialize_reshape_version<'de, D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Option<u8>, D::Error> {
    match <u8 as serde::Deserialize>::deserialize(d)? {
        1 => Ok(Some(1)),
        _ => Err(serde::de::Error::custom("unsupported reshapeSidesVersion")),
    }
}

fn resolve_pair(master: f32, left: Option<f32>, right: Option<f32>) -> anyhow::Result<[f32; 2]> {
    let pair = [left.unwrap_or(master), right.unwrap_or(master)];
    anyhow::ensure!(
        [master, pair[0], pair[1]].iter().all(|v| (-100.0..=100.0).contains(v)),
        "reshape values must be finite and in -100..=100"
    );
    Ok(pair)
}

impl AdjustParams {
    /// Validate UI percentages before the SDK moves them into the dense warp.
    pub fn validate_body_controls(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            (-100.0..=100.0).contains(&self.long_legs)
                && (0.0..=100.0).contains(&self.body_height),
            "long legs must be within -100..100 and body height within 0..100"
        );
        anyhow::ensure!(
            [self.right_shoulder_left, self.right_shoulder_right]
                .into_iter()
                .all(|v| (0.0..=100.0).contains(&v)),
            "square shoulder sides must be within 0..100"
        );
        anyhow::ensure!(
            [self.shoulder_width_left, self.shoulder_width_right]
                .into_iter()
                .all(|v| (-100.0..=100.0).contains(&v)),
            "shoulder width sides must be within -100..100"
        );
        Ok(())
    }

    /// PixelMaster stores the style separately from the degree. Style zero is
    /// natural, while a zero degree switches off every style.
    /// cbindgen:ignore
    pub const OPEN_FAN_STYLE: u8 = 1;
    /// cbindgen:ignore
    pub const MONOLID_STYLE: u8 = 5;

    pub fn full_monolid_mode(&self) -> bool {
        self.retouch_eyelid_style.round() == f32::from(Self::MONOLID_STYLE)
    }

    /// Preserve the stored degree when changing styles. Only the active
    /// remover-only mode consumes a fixed degree, including in render keys.
    pub fn effective_eyelid_degree(&self) -> f32 {
        let degree = self.retouch_eyelid;
        if self.full_monolid_mode() && degree > 0.0 && degree <= 100.0 {
            100.0
        } else {
            degree
        }
    }

    /// Role inputs used when binding per-person masks and retouch stages.
    pub fn role_selection(&self) -> (bool, u8, [u8; 16]) {
        (self.role_beauty_enabled > 0.5, self.active_role_filter, self.face_role_overrides)
    }

    /// Includes the revision itself so v1 readers can reject even a marker-only request.
    pub fn has_reshape_sides(&self) -> bool {
        self.reshape_sides_version.is_some() || self.has_reshape_overrides()
    }

    fn has_reshape_overrides(&self) -> bool {
        self.eye_dist_left.is_some() || self.eye_dist_right.is_some()
            || self.brow_dist_left.is_some() || self.brow_dist_right.is_some()
            || self.forehead_width_left.is_some() || self.forehead_width_right.is_some()
            || self.forehead_height_left.is_some() || self.forehead_height_right.is_some()
    }

    /// Render keys compare effective UI values, never the editor's override presence.
    pub fn normalize_reshape_key(&mut self) {
        for (master, left, right) in [
            (&mut self.eye_dist, &mut self.eye_dist_left, &mut self.eye_dist_right),
            (&mut self.brow_dist, &mut self.brow_dist_left, &mut self.brow_dist_right),
            (&mut self.forehead_width, &mut self.forehead_width_left, &mut self.forehead_width_right),
            (&mut self.forehead_height, &mut self.forehead_height_left, &mut self.forehead_height_right),
        ] {
            let l = left.unwrap_or(*master);
            let r = right.unwrap_or(*master);
            if l == r {
                *master = l;
                *left = None;
                *right = None;
            } else {
                *master = 0.;
                *left = Some(l);
                *right = Some(r);
            }
        }
        self.reshape_sides_version = self.has_reshape_overrides().then_some(1);
    }

    /// Keep master-only controls in their legacy representation. Validate before committing.
    pub fn canonicalize_reshape_sides(&mut self) -> anyhow::Result<()> {
        let overrides = self.has_reshape_overrides();
        anyhow::ensure!(
            self.reshape_sides_version == Some(1) || (!overrides && self.reshape_sides_version.is_none()),
            "absolute reshape sides require reshapeSidesVersion: 1"
        );
        let mut next = *self;
        for (master, left, right) in [
            (&mut next.eye_dist, &mut next.eye_dist_left, &mut next.eye_dist_right),
            (&mut next.brow_dist, &mut next.brow_dist_left, &mut next.brow_dist_right),
            (&mut next.forehead_width, &mut next.forehead_width_left, &mut next.forehead_width_right),
            (&mut next.forehead_height, &mut next.forehead_height_left, &mut next.forehead_height_right),
        ] {
            let [l, r] = resolve_pair(*master, *left, *right)?;
            if left.is_some() || right.is_some() {
                *master = 0.0;
                *left = Some(l);
                *right = Some(r);
            }
        }
        next.reshape_sides_version = overrides.then_some(1);
        *self = next;
        Ok(())
    }

    /// Old documents used both a switch (0/1) and a percentage (0/100).
    pub fn eyelight_mirrored(&self) -> bool {
        self.eyelight_flip == 1. || self.eyelight_flip > 50.
    }

    /// Keep physical angles and positions in the recipe. Only S6 uses normalized gains.
    pub fn eyelight_params(&self) -> anyhow::Result<pm_render_contract::eye_material::EyeMaterialParams> {
        use pm_render_contract::eye_material::{EyeMaterialParams, EyeTransform};
        anyhow::ensure!(
            self.eyelight_preset.fract() == 0. && (0.0..=12.0).contains(&self.eyelight_preset),
            "eyelightPreset must be an integer 0..12"
        );
        anyhow::ensure!(
            (0.0..=100.0).contains(&self.eyelight_flip),
            "eyelightFlip must be in 0..100"
        );
        let params = EyeMaterialParams {
            preset: self.eyelight_preset as u32,
            amount: self.eyelight_amount / 100.,
            gains: [self.eyelight_left / 100., self.eyelight_right / 100.],
            rotation: self.eyelight_rotation,
            offset: [self.eyelight_offset_x, self.eyelight_offset_y],
            mirror: self.eyelight_mirrored(),
            side_adjustments: std::array::from_fn(|i| EyeTransform {
                rotation: self.eyelight_rotation_sides[i],
                offset: [self.eyelight_offset_x_sides[i], self.eyelight_offset_y_sides[i]],
                mirror: self.eyelight_flip_sides[i],
            }),
            ..Default::default()
        };
        params.validate().map_err(anyhow::Error::msg)?;
        Ok(params)
    }

    /// Decode the compatibility float before querying a detection or owner.
    /// Only the old project reader translates the legacy unsigned All code.
    pub fn face_selection(&self) -> anyhow::Result<ActiveFace> {
        ActiveFace::try_from(self.active_face).map_err(anyhow::Error::msg)
    }

    pub fn skin_texture_values(&self) -> SkinTextureValues {
        SkinTextureValues {
            gloss: self.skin_glow,
            texture: self.skin_texture,
            clarity: self.skin_clarity,
        }
    }

    pub fn validate_skin_texture(&self) -> anyhow::Result<()> {
        self.validated_texture_target(self.skin_texture_values()).map(|_| ())
    }

    fn validated_texture_target(
        &self,
        values: SkinTextureValues,
    ) -> anyhow::Result<Option<ActiveFace>> {
        values.validate().map_err(anyhow::Error::msg)?;
        // Legacy Qt projects also store non-person selection codes outside 2.12.
        if values == SkinTextureValues::default()
            && self.skin_texture_overrides.iter().all(Option::is_none)
        {
            return Ok(None);
        }
        let target = self.face_selection()?;
        pm_render_contract::validate_skin_texture_overrides(&self.skin_texture_overrides)
            .map_err(anyhow::Error::msg)?;
        Ok(Some(target))
    }

    /// Old documents scoped the three global fields to the selected person.
    pub fn migrate_legacy_skin_texture(&mut self) -> anyhow::Result<()> {
        let values = self.skin_texture_values();
        let Some(ActiveFace::Index(id)) = self.validated_texture_target(values)? else {
            return Ok(());
        };
        if self.skin_texture_overrides.iter().all(Option::is_none) {
            self.set_face_texture_channels(id, FaceEdit::ALL, Some(values));
            self.skin_glow = 0.;
            self.skin_texture = 0.;
            self.skin_clarity = 0.;
        }
        Ok(())
    }

    pub fn skin_texture_edit(&self) -> Option<FaceEdit> {
        let ActiveFace::Index(id) = self.face_selection().ok()? else { return None };
        self.skin_texture_overrides.iter().flatten()
            .find(|e| e.face_id == u64::from(id)).copied()
    }

    pub fn selected_skin_texture(&self) -> SkinTextureValues {
        let global = self.skin_texture_values();
        self.skin_texture_edit().map_or(global, |edit| edit.resolve(global))
    }

    pub fn apply_skin_texture_preset(&mut self, preset: SkinTexturePreset) {
        self.set_skin_texture_channels(FaceEdit::ALL, Some(preset.values()));
    }

    /// None restores inheritance for a face; on the global target it resets to zero.
    pub fn set_skin_texture_channels(&mut self, channels: u8, values: Option<SkinTextureValues>) {
        // This infallible editor API cannot report malformed targets. Never
        // redirect one to a truncated index or to the global controls.
        let Ok(target) = self.face_selection() else { return };
        match target {
            ActiveFace::All => {
                let next = self.skin_texture_values().with_channels(channels, values.unwrap_or_default());
                self.skin_glow = next.gloss;
                self.skin_texture = next.texture;
                self.skin_clarity = next.clarity;
            }
            ActiveFace::Index(id) => self.set_face_texture_channels(id, channels, values),
        }
    }

    fn set_face_texture_channels(&mut self, id: u32, channels: u8, values: Option<SkinTextureValues>) {
        let face_id = u64::from(id);
        let edits = &mut self.skin_texture_overrides;
        let index = edits.iter().position(|e| e.is_some_and(|v| v.face_id == face_id))
            .or_else(|| edits.iter().position(Option::is_none));
        // A valid target must either be present or have space in the validated bank.
        let Some(index) = index else { return };
        let mut edit = edits[index].unwrap_or(FaceEdit { face_id, ..Default::default() });
        edit.values = edit.values.with_channels(channels, values.unwrap_or_default());
        if values.is_some() {
            edit.mask |= channels;
        } else {
            edit.mask &= !channels;
        }
        edits[index] = (edit.mask != 0).then_some(edit);
    }
}

fn makeup_presets<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<pm_render_contract::makeup_presets::MakeupPresetsV2>, D::Error> {
    serde::Deserialize::deserialize(d).map(Some)
}

#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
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
    // ---- 镜头配置光学矫正（Profile-based Optical Correction）----
    pub lens_profile_mode: f32,      // 0=关闭, 1=自动, 2=RAW内嵌, 3=Lensfun, 4=自定义LCP
    pub lens_distortion_amount: f32, // 0..200 (默认 100)
    pub lens_tca_amount: f32,        // 0..200 (默认 100)
    pub lens_vignette_amount: f32,   // 0..200 (默认 100)
    pub lens_auto_crop: f32,         // 0=保留黑边, 1=自动裁切黑边 (默认 1)
    pub rotate: f32,               // degrees
    pub zoom: f32,                 // >= 0.05
    pub pan_x: f32,                // UV offset, source fraction (-0.5..0.5 useful)
    pub pan_y: f32,
    pub apply_curve: f32,  // 1=apply tone curves, 0=skip (reference underlay)
    pub skin_smooth: f32,  // 0..100 磨皮（频分，脸区蒙版）
    pub active_face: f32,  // -1 = all faces, else face index
    /// 0 = uniform beauty across faces, 1 = automatic per-role adaptive beauty protection
    #[serde(default)]
    pub role_beauty_enabled: f32,
    /// Role group filter tab: 0 = All, 1 = Female, 2 = Male, 3 = Child, 4 = Elder
    #[serde(default)]
    pub active_role_filter: u8,
    /// Per-face manual role overrides (`face_idx 0..16`: 0 = Auto, 1..4 = Female/Male/Child/Elder)
    #[serde(default)]
    pub face_role_overrides: [u8; 16],
    pub blemish: f32,      // 0..100 祛斑祛痘（负向高频抑制）
    pub keep_texture: f32, // 0..100 旧工程质感保留参数
    pub neutral_gray_stereoscopic: f32, // 0..100 中性灰立体
    pub deoil: f32,        // 0..100 祛油光（正向高频+高光收敛）
    pub skin_texture: f32, // -100..100 纹理度
    pub skin_glow: f32,    // -100..100 光泽度
    #[serde(with = "pm_render_contract::serde_skin_texture_overrides")]
    pub skin_texture_overrides: SkinTextureOverrides,
    // SDK AI retouch endpoints; independent from the GPU beauty controls.
    pub retouch_textured_smooth: f32,
    pub retouch_neutral_gray: f32,
    pub retouch_blemish: f32,
    pub retouch_acne: f32,            // 0..100 祛痘子项（默认100）
    pub retouch_spot: f32,            // 0..100 祛斑子项（默认100）
    pub retouch_nasolabial_folds: f32,
    pub retouch_face_skin_unify: f32,
    #[serde(rename = "retouchBodyHLSmooth")]
    pub retouch_body_hlsmooth: f32,
    pub retouch_body_neutral_gray: f32,
    pub retouch_eye_redness: f32,
    pub retouch_body_blemish: f32,      // 0..100 身体祛瑕疵
    pub retouch_body_blemish_deep: f32, // 0..100 深度身体祛瑕疵
    pub retouch_mole: f32,             // 0 or 100 祛痣
    pub makeup_protect: f32,            // 0 or 100 妆容保护（眼影/腮红/眉眼唇）
    pub retouch_forehead_wrinkles: f32,               // 0..100 祛抬头纹
    pub retouch_crow_feet: f32,               // 0..100 祛眼周纹
    pub retouch_eye_bag: f32,               // 0..100 祛眼袋
    pub retouch_aegyosal_keep: f32,        // 0..100 卧蚕保留
    pub retouch_lip_wrinkles: f32,                // 0..100 唇纹修整
    pub retouch_neck_wrinkles: f32,                // 0..100 祛颈纹
    pub retouch_double_chin: f32,               // 0..100 祛双下巴
    pub retouch_double_chin_fold: f32,            // 0..100 双下巴祛除程度
    pub retouch_double_chin_shadow: f32,            // 0..100 双下巴阴影程度
    pub retouch_beard: f32,              // 0..100 祛胡须
    pub retouch_beard_shadow: f32,               // 0..100 祛胡青
    pub retouch_beard_stubble: f32,               // 0..100 祛胡渣
    pub retouch_marionette_lines: f32,               // 0..100 祛木偶纹
    pub retouch_frown_wrinkles: f32,               // 0..100 祛川字纹
    pub retouch_armpit_fold: f32,              // 0..100 祛副乳
    // Batch 2 AI retouch endpoints: 3D lighting, teeth, hair suite, clothes wrinkle
    pub retouch_feature_lighting: f32,                 // 0..100 五官光影
    pub retouch_contour_lighting: f32,                 // 0..100 轮廓光影
    pub retouch_teeth_blemish: f32,               // 0..100 牙齿祛瑕疵/修复
    pub retouch_teeth_edge: f32,               // 0..100 牙齿边缘补齐
    pub retouch_hair_remove: f32,        // 0..100 AI 祛碎发总强度
    pub retouch_hair_remove_bg: f32,     // 0..100 祛碎发-背景区域权重（默认100）
    pub retouch_hair_remove_person: f32, // 0..100 祛碎发-人物区域权重（默认100）
    pub retouch_hair_flyaway: f32,                // 0..100 祛背景碎发（旧配方兼容）
    pub retouch_hair_smooth: f32,        // 0..100 头发柔顺
    pub retouch_hair_remove_frizzy: f32, // 0..100 发丝调整，独立控制柔顺替换层
    pub retouch_hair_gloss: f32,         // 0..100 头发光泽
    pub retouch_hair_gray: f32,          // 0..100 祛白发
    pub retouch_hair_part: f32,          // 0..100 发缝填充
    pub retouch_hair_strand: f32,        // 0..100 祛人物碎发（旧配方兼容）
    pub retouch_hair_color_unify: f32,   // -100..100 发色统一 (+: Pos / -: Neg)
    pub retouch_clothes_detail: f32,     // 0..100 衣服祛细褶皱
    pub retouch_clothes_coarse: f32,     // 0..100 衣服祛粗褶皱
    // Batch 3 AI retouch endpoints: Hand veins & hand neutral gray (deoil -> face_deoil)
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
    pub eye_red: f32,      // 0..100 眼白净化，保留旧配方字段 eyeRed
    pub face_slim: f32,    // 0..100 瘦脸（原版 FaceLift 单极；旧配方负值仍按扩脸方向兼容）
    #[serde(default)]
    pub face_slim_left: f32, // 0..100 左脸独立瘦脸（叠加于主滑块，合计封顶 100）
    #[serde(default)]
    pub face_slim_right: f32, // 0..100 右脸独立瘦脸（叠加于主滑块，合计封顶 100）
    #[serde(default)]
    pub face_fluency: f32, // 0..100 面部流畅度
    pub face_small: f32,   // -100..100 小脸
    pub v_face: f32,       // -100..100 V脸
    pub chin_len: f32,     // -100..100 下巴长短
    pub chin_sharp: f32,   // -100..100 尖下巴
    pub eye_size: f32,     // -100..100 大眼
    pub eye_dist: f32,     // -100..100 眼距
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "deserialize_reshape_version")]
    pub reshape_sides_version: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "deserialize_reshape_side")]
    pub eye_dist_left: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "deserialize_reshape_side")]
    pub eye_dist_right: Option<f32>,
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
    pub hair_crown: f32,     // -100..100 颅顶调整（旧配方 0..100 兼容）
    pub hair_crown_top: f32, // -100..100 颅顶调整（头顶）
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
    /// Source-image left/right. Independent edits use zero master and two absolute values.
    pub right_shoulder_left: f32,
    pub right_shoulder_right: f32,
    pub slim_arm: f32,         // -100..100 瘦手臂
    pub slim_waist: f32,       // 0..100 瘦腰
    pub hips: f32,             // 0..100 美臀
    pub thigh: f32,            // 0..100 大腿
    pub calf: f32,             // 0..100 小腿
    pub pregnant_protect: f32, // 0/1 孕肚保护（旧版 100 也视为开启）
    pub body_bg_protect: f32,  // 0..1 背景保护 (default 1.0)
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
    // ---- Skin, Eye & Makeup ----
    pub skin_clarity: f32,           // 0..100 皮肤质感-清晰度
    pub skin_translucency: f32,      // 0..100 肤色透亮
    pub skin_tone_preset: f32,       // 0..8 肤色选择 (0=无, 1..8=粉白皮..冷棕古铜)
    pub skin_tone_preset_amount: f32, // 0..100 肤色选择程度
    pub face_hl_smooth: f32,         // 0..100 高低频磨皮（脸部）
    pub face_hl_high: f32,           // 0..100 高低频磨皮-高频 (default 50)
    pub face_hl_low: f32,            // 0..100 高低频磨皮-低频 (default 50)
    pub face_moisturize: f32,        // 0..100 水润磨皮（脸部）
    pub body_moisturize: f32,        // 0..100 水润磨皮（身体）
    pub stereo_highlight: f32,       // 0..100 高光立体
    pub stereo_shadow: f32,          // 0..100 阴影立体
    pub brow_enhance: f32,           // -100..100 眉毛增强
    pub eye_makeup_enhance: f32,     // -100..100 眼妆增强
    pub eye_makeup_sat: f32,         // -100..100 眼妆-饱和度
    pub eye_makeup_luma: f32,        // -100..100 眼妆-明度
    pub eye_makeup_stereo: f32,      // 0..100 眼妆-立体
    pub lip_enhance: f32,            // -100..100 唇妆增强
    pub lip_sat: f32,                // -100..100 唇妆-饱和度
    pub lip_luma: f32,               // -100..100 唇妆-明度
    pub lip_stereo: f32,             // 0..100 唇妆-立体
    pub eye_bright_white: f32,       // 0..100 亮眼-眼白提亮 (default 80)
    pub eye_bright_highlight: f32,   // 0..100 亮眼-眼神光 (default 40)
    pub eye_bright_pupil: f32,       // 0..100 亮眼-瞳孔增强 (default 80)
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
    pub short_face: f32,             // -100..100 短脸
    pub chin_tuck: f32,              // -100..100 收下巴
    pub philtrum: f32,               // -100..100 人中
    pub mid_face: f32,               // -100..100 中庭
    pub lower_face: f32,             // -100..100 下庭
    pub forehead_width: f32,         // -100..100 额宽
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "deserialize_reshape_side")]
    pub forehead_width_left: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "deserialize_reshape_side")]
    pub forehead_width_right: Option<f32>,
    pub forehead_height: f32,        // -100..100 额高
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "deserialize_reshape_side")]
    pub forehead_height_left: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "deserialize_reshape_side")]
    pub forehead_height_right: Option<f32>,
    pub pupil_size: f32,             // 0..100 放大瞳孔
    pub eye_pos: f32,                // -100..100 眼高低
    pub nose_shift: f32,             // -100..100 鼻子偏移
    pub mouth_shift: f32,            // -100..100 嘴部偏移
    pub mouth_m: f32,                // 0..100 M唇
    pub mouth_tilt: f32,             // -100..100 嘴部倾斜
    pub brow_dist: f32,              // -100..100 眉间距
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "deserialize_reshape_side")]
    pub brow_dist_left: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "deserialize_reshape_side")]
    pub brow_dist_right: Option<f32>,
    pub brow_shape: f32,             // -100..100 眉型
    pub body_fluency: f32,           // 0..100 体态流畅
    pub chest_enlarge: f32,          // -100..100 丰胸
    pub chest_lift: f32,             // 0..100 挺胸
    pub shoulder_width: f32,         // -100..100 肩宽
    pub shoulder_width_left: f32,
    pub shoulder_width_right: f32,
    pub waist_len: f32,              // -100..100 腰长
    pub upper_body_len: f32,         // -100..100 上半身长
    pub long_legs_thigh: f32,        // -100..100 拉大腿
    pub long_legs_calf: f32,         // -100..100 拉小腿
    // ---- Track C: AI Retouch extensions (Batch-4) ----
    pub retouch_nasal_wrinkles: f32,            // 0..100 祛鼻背纹
    pub retouch_cheek_wrinkles: f32,            // 0..100 祛脸颊纹
    pub retouch_perioral_wrinkles: f32,            // 0..100 祛嘴周纹
    pub retouch_glasses_glare: f32,           // 0..100 眼镜祛反光
    pub retouch_eyelid_tape: f32,           // 0..100 祛双眼皮贴
    // ---- Track D: Body HLF sub-sliders, Retouch L/R splits & Beard protection, Eye/Brow L/R splits ----
    pub body_hl_high: f32,           // 0..100 身体高低频-高频 (default 50)
    pub body_hl_low: f32,            // 0..100 身体高低频-低频 (default 50)
    pub retouch_nasolabial_folds_left: f32,       // 0..100 祛法令纹-左
    pub retouch_nasolabial_folds_right: f32,      // 0..100 祛法令纹-右
    pub retouch_eyelid_tape_left: f32,      // 0..100 祛双眼皮贴-左
    pub retouch_eyelid_tape_right: f32,     // 0..100 祛双眼皮贴-右
    pub retouch_beard_protect: f32,   // 0..100 胡型保护开关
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
    /// Top then bottom: [master, coarse, detail] percentages. None selects legacy controls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retouch_clothes_v2: Option<[f32; 6]>,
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
    /// Missing in legacy documents: 1 = original PM targets, 2 = 8.10 catalog keys.
    pub hair_color_catalog: u8,
    pub hair_color_preset: f32,      // 0=原色, 1..13 13套发色
    pub hair_color_amount: f32,      // 0..100 发色浓度
    pub eyelight_preset: f32,        // 0=无, 1..12 12套眼神光
    pub eyelight_amount: f32,        // 0..100 眼神光总强度
    pub eyelight_left: f32,          // 0..100 左眼眼神光强度 (default 100)
    pub eyelight_right: f32,         // 0..100 右眼眼神光强度 (default 100)
    pub eyelight_rotation: f32,      // -180..180 旋转角度
    pub eyelight_offset_x: f32,      // -100..100 水平偏移
    pub eyelight_offset_y: f32,      // -100..100 垂直偏移
    pub eyelight_flip: f32,          // 0/1 or legacy 0/100 水平翻转
    // [left, right] deltas in material order. Missing entries in older
    // documents default to zero/false and leave the shared pose unchanged.
    pub eyelight_rotation_sides: [f32; 2],
    pub eyelight_offset_x_sides: [f32; 2],
    pub eyelight_offset_y_sides: [f32; 2],
    pub eyelight_flip_sides: [bool; 2],
    pub skin_picker_amount: f32,     // 0..100 肤色吸管目标统一强度
    pub skin_picker_r: f32,          // 0..255 目标肤色 R
    pub skin_picker_g: f32,          // 0..255 目标肤色 G
    pub skin_picker_b: f32,          // 0..255 目标肤色 B
    // ---- Track I (#58c/#62d/#42a): 3D Face Reshape, 3D Smile & Cosmetic Makeup Library ----
    pub face3d_pitch: f32,           // -100..100 3D塑颜-上下仰俯
    pub face3d_yaw: f32,             // -100..100 3D塑颜-左右转向
    pub face3d_roll: f32,            // -100..100 3D塑颜-倾斜
    pub smile_3d: f32,               // 0..100 3D微笑嘴角
    #[serde(default, deserialize_with = "makeup_presets", skip_serializing_if = "Option::is_none")]
    pub makeup_presets: Option<pm_render_contract::makeup_presets::MakeupPresetsV2>,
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
    pub retouch_teeth_repair: f32,   // 0..100 #62b 牙齿修复
    pub retouch_eyelid: f32,                 // 0..100 #68c 双眼皮生成
    pub retouch_eyelid_style: f32,           // 0=自然平扇, 1=开扇, 2=平行, 3=欧美, 4=新月, 5=单眼皮
    pub retouch_eyelid_width: f32,           // 0..100 双眼皮宽度 (默认 50)
    pub retouch_eyelid_length: f32,          // 0..100 双眼皮长度 (默认 50)
    pub retouch_eyelid_medial_height: f32,   // 0..100 眼头高度 (默认 50)
    pub retouch_eyelid_lateral_height: f32,  // 0..100 眼尾高度 (默认 50)
    pub retouch_eyelid_medial_length: f32,   // 0..100 眼头长度 (默认 50)
    pub retouch_eyelid_lateral_length: f32,  // 0..100 眼尾长度 (默认 50)
    pub retouch_makeup_removal: f32, // 0..100 #42b 妆容减淡
    pub retouch_clavicle: f32,       // 0..100 #37a 锁骨增强
    pub retouch_plump: f32,          // 0..100 #58e 面部丰盈
    pub retouch_jawline: f32,        // 0..100 #20a 下颌线增强
    pub retouch_tattoo_remove: f32,  // 0..100 #20e AI 祛纹身
    // ---- Global Physical Film 3D LUT & 200B Lab Reference Color Match ----
    /// 0 = Off, 1..=31 = Built-in Spectral Film 3D LUT, 1000 = Custom imported `.cube` path.
    pub global_lut_id: f32,
    /// 0..100 Global 3D LUT blend strength (default 100).
    pub global_lut_strength: f32,
    /// Input color space for external custom 3D LUTs (0=sRGB, 1=Linear, 2=ProPhoto RGB γ1.8, 3=Sony S-Log3, 4=ARRI LogC3).
    pub global_lut_color_space: f32,
    /// Compact 200B zero-pixel Lab 7-quantile + (a*, b*) reference color match descriptor.
    pub color_match_stats: crate::color_match::ColorMatchStats,
    /// 0..100 Reference color match intensity (default 0 = off).
    pub color_match_strength: f32,
    /// 0..200 Independent tone (L*) transfer intensity during color match (default 100).
    #[serde(default = "default_color_match_scale")]
    pub color_match_tone: f32,
    /// 0..200 Independent color (a*, b*) transfer intensity during color match (default 100).
    #[serde(default = "default_color_match_scale")]
    pub color_match_color: f32,
    /// 0..100 Portrait skin-tone protection during reference color match (default 65).
    pub color_match_skin_protect: f32,
    // ---- Native Sony `.ARW` SR2 & Donor `.ARW` Camera Look ----
    /// 0 = Off, 1..=12 = Sony Creative Look (`ST/PT/NT/VV/VV2/FL/FL2/FL3/IN/SH/BW/SE`).
    pub creative_look_id: f32,
    /// 0..100 Whole-image Creative Look blend strength (default 100).
    pub creative_look_strength: f32,
    /// Illuminant chroma mode: 0 = Auto, 1 = Daylight, 2 = Warm, 3 = Fluorescent.
    pub creative_look_illuminant: f32,
    // ---- Wave 2 Color Science, Optics Defringe & Depth Lens Blur (serde-default compatible) ----
    /// 0 = Legacy Film tone curve, 1 = ALDRT display rendering transform (wide-gamut shoulder).
    #[serde(default)]
    pub tone_mapping_mode: u8,
    /// 0 = Legacy spline White Balance, 1 = 1nm CIE 018:2019 Ohno orthogonal CCT/Duv White Balance.
    #[serde(default)]
    pub wb_model_version: u8,
    /// 0 = Legacy S7 HSV calibration, 1 = S5 linear primaries calibration matrix v2.
    #[serde(default)]
    pub calibration_version: u8,
    /// 0 = Legacy noise grain, 1 = pcg3d + rational Gaussian resolution-invariant grain v2.
    #[serde(default)]
    pub grain_version: u8,
    /// 0..100 Longitudinal axial purple/green defringe with `-105°..15°` skin-hue protection.
    #[serde(default)]
    pub defringe_amount: f32,
    /// 0..100 2.5D Depth-Aware Lens Blur strength.
    #[serde(default)]
    pub lens_blur_amount: f32,
    /// 0..1 Focal proximity target (1.0 = closest foreground, 0.0 = far background).
    #[serde(default = "default_half")]
    pub lens_blur_focus: f32,
    /// 0.05..0.5 Depth-of-field sharp focal band half-width.
    #[serde(default = "default_blur_range")]
    pub lens_blur_range: f32,
    /// 0..100 Optical cat's-eye corner bokeh vignetting.
    #[serde(default)]
    pub lens_blur_catseye: f32,
    // ---- Stage 0 3D Portrait Relighting (Scene-Linear S4.5) ----
    #[serde(default)]
    pub relight_enabled: bool,
    #[serde(default)]
    pub relight_preset: u8,
    #[serde(default)]
    pub relight_amount: f32,
    #[serde(default = "default_relight_ambient")]
    pub relight_ambient: f32,
    #[serde(default)]
    pub relight_bg_dim: f32,
    #[serde(default = "default_relight_delight")]
    pub relight_delight: f32,
    #[serde(default = "default_relight_sss")]
    pub relight_sss: f32,
    #[serde(default = "default_relight_normal_strength")]
    pub relight_normal_strength: f32,
    #[serde(default = "default_relight_ao")]
    pub relight_ao: f32,
    #[serde(default)]
    pub relight_active_slot: u8,
    #[serde(default = "default_relight_lights_field")]
    pub relight_lights: [RelightSlot; 4],
    /// `[face_cx_norm, face_cy_norm, face_h_norm, yaw_deg]`
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relight_anchor: Option<[f32; 4]>,
}

fn default_half() -> f32 {
    0.5
}
fn default_blur_range() -> f32 {
    0.2
}
fn default_relight_ambient() -> f32 {
    85.0
}
fn default_relight_delight() -> f32 {
    25.0
}
fn default_relight_sss() -> f32 {
    65.0
}
fn default_relight_normal_strength() -> f32 {
    100.0
}
fn default_relight_ao() -> f32 {
    35.0
}
fn default_relight_lights_field() -> [RelightSlot; 4] {
    super::relight::default_relight_lights()
}

impl AdjustParams {
    #[inline]
    pub fn is_relight_active(&self) -> bool {
        self.relight_enabled && self.relight_amount > 1e-3
    }

    pub fn reset_relight(&mut self) {
        self.relight_enabled = false;
        self.relight_preset = 0;
        self.relight_amount = 0.0;
        self.relight_ambient = 85.0;
        self.relight_bg_dim = 0.0;
        self.relight_delight = 25.0;
        self.relight_sss = 65.0;
        self.relight_normal_strength = 100.0;
        self.relight_ao = 35.0;
        self.relight_active_slot = 0;
        self.relight_lights = super::relight::default_relight_lights();
        self.relight_anchor = None;
    }
}
