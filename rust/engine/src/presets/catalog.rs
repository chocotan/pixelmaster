//! Built-in color and portrait presets, in display order.
use super::{identity_curves, AdjustParams, CurveBank, EditPreset, PresetGroups};
use std::sync::OnceLock;

/// Curated, read-only studio preset shipped with PixelMaster (Color Grading + Whole-Portrait Beauty).
#[derive(Clone, Debug)]
pub struct BuiltinPreset {
    pub id: &'static str,
    pub group: &'static str,
    pub summary: &'static str,
    pub swatch_rgb: [[u8; 3]; 3],
    pub preset: EditPreset,
}

fn build_color_builtin(
    name: &str,
    category: &str,
    mut params: AdjustParams,
    curves: Option<CurveBank>,
    groups: PresetGroups,
) -> EditPreset {
    params.normalize_reshape_key();
    let curves = curves.unwrap_or_else(identity_curves);
    EditPreset::capture_legacy_style(name.into(), Some(category.into()), params, curves, groups)
        .expect("curated built-in color preset must be valid")
}

fn build_beauty_builtin(
    name: &str,
    category: &str,
    params: AdjustParams,
    groups: PresetGroups,
) -> EditPreset {
    EditPreset::capture_modular(
        name.into(),
        Some(category.into()),
        params,
        identity_curves(),
        groups,
    )
    .expect("curated built-in beauty preset must be valid")
}

/// Curated studio presets. Construct each entry only on the first request.
pub fn builtins() -> &'static [BuiltinPreset] {
    static CATALOG: OnceLock<Vec<BuiltinPreset>> = OnceLock::new();
    CATALOG.get_or_init(|| {
        vec![
            clean_portrait(),
            cold_porcelain(),
            japanese_creamy(),
            hk_vintage(),
            soft_bridal(),
            classic_bw(),
            beauty_natural(),
            beauty_commercial(),
            beauty_sweet_youth(),
            beauty_mens_clean(),
            beauty_id_standard(),
        ]
    })
}

// 清透人像 (Clean Commercial Portrait)
fn clean_portrait() -> BuiltinPreset {
    let mut p = AdjustParams::default();
    p.exposure = 0.20;
    p.contrast = 4.0;
    p.highlights = -22.0;
    p.shadows = 18.0;
    p.whites = 8.0;
    p.blacks = 5.0;
    p.vibrance = 10.0;
    p.saturation = -3.0;
    p.hsl[1] = [0.0, -5.0, 8.0]; // Orange skin translucent lift
    p.hsl[2] = [0.0, -8.0, 4.0]; // Reduce yellow cast
    let mut curves = identity_curves();
    curves[0] = vec![(0.0, 0.01), (0.25, 0.26), (0.75, 0.78), (1.0, 1.0)];
    BuiltinPreset {
        id: "builtin:clean-portrait",
        group: "内置 · 人像调色",
        summary: "通透高光与自然暖白肤色",
        swatch_rgb: [[242, 224, 212], [218, 178, 158], [122, 146, 168]],
        preset: build_color_builtin(
            "清透人像",
            "人像调色",
            p,
            Some(curves),
            PresetGroups::TONE.union(PresetGroups::COLOR).union(PresetGroups::CURVES),
        ),
    }
}

// 冷白棚拍 (Cool Porcelain Editorial)
fn cold_porcelain() -> BuiltinPreset {
    let mut p = AdjustParams::default();
    p.exposure = 0.18;
    p.contrast = 6.0;
    p.highlights = -18.0;
    p.shadows = 14.0;
    p.clarity = 5.0;
    p.temperature = -8.0;
    p.tint = 4.0;
    p.vibrance = 6.0;
    p.saturation = -6.0;
    p.hsl[0] = [0.0, -4.0, 6.0];
    p.hsl[1] = [-2.0, -10.0, 10.0];
    p.hsl[2] = [0.0, -16.0, 6.0];
    p.color_grading[0] = [215.0, 6.0, 0.0];
    p.color_grading[2] = [350.0, 4.0, 2.0];
    BuiltinPreset {
        id: "builtin:cold-porcelain",
        group: "内置 · 人像调色",
        summary: "高级冷白调，抑制肤色偏黄",
        swatch_rgb: [[236, 232, 240], [202, 198, 214], [108, 128, 158]],
        preset: build_color_builtin(
            "冷白棚拍",
            "人像调色",
            p,
            None,
            PresetGroups::TONE.union(PresetGroups::COLOR),
        ),
    }
}

// 日系奶调 (Japanese Creamy Daylight)
fn japanese_creamy() -> BuiltinPreset {
    let mut p = AdjustParams::default();
    p.exposure = 0.25;
    p.contrast = -12.0;
    p.highlights = -28.0;
    p.shadows = 24.0;
    p.blacks = 12.0;
    p.temperature = -4.0;
    p.vibrance = 8.0;
    p.saturation = -8.0;
    p.fade = 8.0;
    p.hsl[3] = [-12.0, -14.0, 6.0];
    p.hsl[4] = [8.0, -10.0, 8.0];
    p.hsl[5] = [-8.0, -12.0, 6.0];
    let mut curves = identity_curves();
    curves[0] = vec![(0.0, 0.03), (0.25, 0.28), (0.75, 0.78), (1.0, 0.98)];
    BuiltinPreset {
        id: "builtin:japanese-creamy",
        group: "内置 · 人像调色",
        summary: "低反差空气感与青蓝胶片高光",
        swatch_rgb: [[240, 238, 232], [176, 206, 214], [142, 168, 154]],
        preset: build_color_builtin(
            "日系奶调",
            "人像调色",
            p,
            Some(curves),
            PresetGroups::TONE
                .union(PresetGroups::COLOR)
                .union(PresetGroups::CURVES)
                .union(PresetGroups::EFFECTS),
        ),
    }
}

// 复古港风 (HK Vintage Cinema)
fn hk_vintage() -> BuiltinPreset {
    let mut p = AdjustParams::default();
    p.contrast = 14.0;
    p.highlights = -16.0;
    p.shadows = -6.0;
    p.whites = 6.0;
    p.blacks = -8.0;
    p.temperature = 10.0;
    p.tint = 3.0;
    p.saturation = 4.0;
    p.grain_amount = 14.0;
    p.grain_size = 1.2;
    p.vignette = -12.0;
    p.color_grading[0] = [196.0, 10.0, -2.0];
    p.color_grading[2] = [38.0, 14.0, 0.0];
    let mut curves = identity_curves();
    curves[0] = vec![(0.0, 0.02), (0.22, 0.19), (0.78, 0.82), (1.0, 0.97)];
    BuiltinPreset {
        id: "builtin:hk-vintage",
        group: "内置 · 人像调色",
        summary: "琥珀暖高光 + 青暗部 + 细胶片颗粒",
        swatch_rgb: [[224, 174, 114], [166, 92, 68], [52, 86, 92]],
        preset: build_color_builtin(
            "复古港风",
            "胶片氛围",
            p,
            Some(curves),
            PresetGroups::DEFAULT_COLOR,
        ),
    }
}

// 柔光婚纱 (Soft Bridal Glow)
fn soft_bridal() -> BuiltinPreset {
    let mut p = AdjustParams::default();
    p.exposure = 0.15;
    p.contrast = -8.0;
    p.highlights = -35.0;
    p.shadows = 20.0;
    p.whites = -6.0;
    p.blacks = 6.0;
    p.texture = -4.0;
    p.vibrance = 6.0;
    p.soft_glow = 16.0;
    p.color_grading[2] = [42.0, 6.0, 2.0];
    BuiltinPreset {
        id: "builtin:soft-bridal",
        group: "内置 · 人像调色",
        summary: "保留白纱高光细节与柔和圣光氛围",
        swatch_rgb: [[248, 244, 236], [234, 214, 196], [198, 184, 174]],
        preset: build_color_builtin(
            "柔光婚纱",
            "人像调色",
            p,
            None,
            PresetGroups::TONE
                .union(PresetGroups::COLOR)
                .union(PresetGroups::DETAIL)
                .union(PresetGroups::EFFECTS),
        ),
    }
}

// 经典黑白 (Classic Silver B&W)
fn classic_bw() -> BuiltinPreset {
    let mut p = AdjustParams::default();
    p.bw_enabled = 1.0;
    p.bw_mix = [12.0, 24.0, 18.0, -10.0, -8.0, -18.0, 0.0, 6.0];
    p.contrast = 18.0;
    p.highlights = -15.0;
    p.shadows = 8.0;
    p.clarity = 10.0;
    p.grain_amount = 12.0;
    p.vignette = -10.0;
    let mut curves = identity_curves();
    curves[0] = vec![(0.0, 0.0), (0.25, 0.21), (0.75, 0.80), (1.0, 1.0)];
    BuiltinPreset {
        id: "builtin:classic-bw",
        group: "内置 · 人像调色",
        summary: "银盐人像影调，提亮肤色层次",
        swatch_rgb: [[232, 232, 232], [134, 134, 134], [38, 38, 40]],
        preset: build_color_builtin(
            "经典黑白",
            "黑白影调",
            p,
            Some(curves),
            PresetGroups::DEFAULT_COLOR,
        ),
    }
}

// 自然清透精修 (Natural Clean Portrait Beauty)
fn beauty_natural() -> BuiltinPreset {
    let mut p = AdjustParams::default();
    p.retouch_blemish = 65.0;
    p.deoil = 30.0;
    p.dark_circle = 42.0;
    p.retouch_eye_bag = 35.0;
    p.retouch_aegyosal_keep = 100.0;
    p.retouch_nasolabial_folds = 28.0;
    p.retouch_neutral_gray = 38.0;
    p.skin_translucency = 18.0;
    p.eye_bright = 22.0;
    p.teeth_white = 25.0;
    BuiltinPreset {
        id: "builtin:beauty-natural",
        group: "内置 · 人像美颜",
        summary: "保留原生毛孔，轻度祛瑕祛疲惫",
        swatch_rgb: [[245, 214, 198], [226, 182, 162], [198, 152, 134]],
        preset: build_beauty_builtin(
            "自然清透精修",
            "人像美颜",
            p,
            PresetGroups::BLEMISH
                .union(PresetGroups::SKIN)
                .union(PresetGroups::EYES_TEETH),
        ),
    }
}

// 商业杂志质感 (Commercial Editorial Retouch)
fn beauty_commercial() -> BuiltinPreset {
    let mut p = AdjustParams::default();
    p.retouch_blemish = 80.0;
    p.deoil = 45.0;
    p.dark_circle = 55.0;
    p.retouch_eye_bag = 45.0;
    p.retouch_aegyosal_keep = 100.0;
    p.retouch_lip_wrinkles = 40.0;
    p.retouch_neck_wrinkles = 35.0;
    p.retouch_nasolabial_folds = 40.0;
    p.retouch_neutral_gray = 55.0;
    p.retouch_textured_smooth = 25.0;
    p.retouch_face_skin_unify = 40.0;
    p.skin_translucency = 25.0;
    p.skin_whiten = 20.0;
    p.skin_tone_preset = 1.0;
    p.skin_tone_preset_amount = 30.0;
    p.face_slim = 18.0;
    p.face_fluency = 35.0;
    p.eye_bright = 30.0;
    p.teeth_white = 35.0;
    p.retouch_hair_smooth = 35.0;
    p.retouch_hair_part = 30.0;
    BuiltinPreset {
        id: "builtin:beauty-commercial",
        group: "内置 · 人像美颜",
        summary: "棚拍中性灰 + 肤色统一 + 轻塑脸",
        swatch_rgb: [[250, 220, 214], [224, 174, 164], [156, 118, 110]],
        preset: build_beauty_builtin(
            "商业杂志质感",
            "人像美颜",
            p,
            PresetGroups::BLEMISH
                .union(PresetGroups::SKIN)
                .union(PresetGroups::RESHAPE)
                .union(PresetGroups::EYES_TEETH)
                .union(PresetGroups::MAKEUP_HAIR),
        ),
    }
}

// 幼态精致女像 (Youthful Sweet Portrait)
fn beauty_sweet_youth() -> BuiltinPreset {
    let mut p = AdjustParams::default();
    p.retouch_blemish = 75.0;
    p.dark_circle = 50.0;
    p.retouch_eye_bag = 40.0;
    p.retouch_aegyosal_keep = 100.0;
    p.retouch_nasolabial_folds = 38.0;
    p.retouch_neutral_gray = 48.0;
    p.skin_whiten = 28.0;
    p.skin_ruddy = 15.0;
    p.skin_tone_preset = 1.0;
    p.skin_tone_preset_amount = 38.0;
    p.face_slim = 24.0;
    p.temple = 18.0;
    p.quangu = -18.0;
    p.face_fluency = 45.0;
    p.face_small = 18.0;
    p.short_face = 24.0;
    p.mid_face = -14.0;
    p.eye_size = 20.0;
    p.pupil_size = 18.0;
    p.nose_size = -22.0;
    p.nose_wing = -20.0;
    p.upper_lip = 14.0;
    p.lower_lip = 22.0;
    p.makeup_theme = 2.0;
    p.makeup_theme_amount = 40.0;
    p.eyelight_preset = 4.0;
    p.eyelight_amount = 45.0;
    BuiltinPreset {
        id: "builtin:beauty-sweet-youth",
        group: "内置 · 人像美颜",
        summary: "粉白透亮 + 幼态轮廓 + 蜜桃轻妆",
        swatch_rgb: [[250, 220, 214], [236, 152, 156], [208, 128, 134]],
        preset: build_beauty_builtin(
            "幼态精致女像",
            "人像美颜",
            p,
            PresetGroups::BLEMISH
                .union(PresetGroups::SKIN)
                .union(PresetGroups::RESHAPE)
                .union(PresetGroups::EYES_TEETH)
                .union(PresetGroups::MAKEUP_HAIR),
        ),
    }
}

// 男士清爽质感 (Men's Clean Matte Retouch)
fn beauty_mens_clean() -> BuiltinPreset {
    let mut p = AdjustParams::default();
    p.retouch_blemish = 70.0;
    p.deoil = 50.0;
    p.dark_circle = 45.0;
    p.retouch_eye_bag = 40.0;
    p.retouch_beard_protect = 100.0;
    p.retouch_forehead_wrinkles = 25.0;
    p.retouch_frown_wrinkles = 30.0;
    p.retouch_nasolabial_folds = 22.0;
    p.retouch_jawline = 28.0;
    p.retouch_neutral_gray = 28.0;
    p.skin_glow = -20.0;
    p.skin_texture = 15.0;
    p.skin_clarity = 12.0;
    p.eye_bright = 18.0;
    p.retouch_clothes_coarse = 40.0;
    p.retouch_clothes_detail = 35.0;
    BuiltinPreset {
        id: "builtin:beauty-mens-clean",
        group: "内置 · 人像美颜",
        summary: "哑光控油 + 护胡须 + 清晰下颌线与去衣褶",
        swatch_rgb: [[212, 174, 150], [164, 134, 118], [88, 98, 112]],
        preset: build_beauty_builtin(
            "男士清爽质感",
            "人像美颜",
            p,
            PresetGroups::BLEMISH
                .union(PresetGroups::SKIN)
                .union(PresetGroups::EYES_TEETH)
                .union(PresetGroups::BODY_CLOTHES),
        ),
    }
}

// 证件照标准精修 (ID / Corporate Headshot Standard)
fn beauty_id_standard() -> BuiltinPreset {
    let mut p = AdjustParams::default();
    p.retouch_blemish = 75.0;
    p.deoil = 45.0;
    p.dark_circle = 50.0;
    p.retouch_eye_bag = 45.0;
    p.retouch_aegyosal_keep = 100.0;
    p.retouch_lip_wrinkles = 35.0;
    p.retouch_nasolabial_folds = 30.0;
    p.retouch_neck_wrinkles = 30.0;
    p.retouch_neutral_gray = 42.0;
    p.retouch_face_skin_unify = 35.0;
    p.skin_whiten = 15.0;
    p.face_slim = 12.0;
    p.face_fluency = 25.0;
    p.sym_liquify = 100.0;
    p.eye_sym = 60.0;
    p.eye_bright = 25.0;
    p.teeth_white = 30.0;
    p.retouch_hair_strand = 45.0;
    p.retouch_hair_flyaway = 45.0;
    p.retouch_clothes_coarse = 50.0;
    p.retouch_clothes_detail = 40.0;
    BuiltinPreset {
        id: "builtin:beauty-id-standard",
        group: "内置 · 人像美颜",
        summary: "对称端庄 + 祛碎发 + 衬衣去褶",
        swatch_rgb: [[236, 212, 198], [136, 172, 214], [74, 96, 128]],
        preset: build_beauty_builtin(
            "证件照标准精修",
            "人像美颜",
            p,
            PresetGroups::BLEMISH
                .union(PresetGroups::SKIN)
                .union(PresetGroups::RESHAPE)
                .union(PresetGroups::EYES_TEETH)
                .union(PresetGroups::MAKEUP_HAIR)
                .union(PresetGroups::BODY_CLOTHES),
        ),
    }
}
