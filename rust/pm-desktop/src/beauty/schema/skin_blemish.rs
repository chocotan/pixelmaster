//! Top beauty sections: blemish removal (1) and skin retouch/tone (2).
use super::{Kind, Section};
use crate::beauty::{availability::Checks, presets::SKIN_TONE_PRESETS};
use pm_engine::AdjustParams;
use pm_render_contract::FaceEdit;

fn aegyosal_keep_unavailable(checks: &Checks, p: &AdjustParams) -> Option<String> {
    if p.retouch_eye_bag <= 0.1 {
        return Some("请先调整祛眼袋".into());
    }
    checks.disabled_reason("eye_bag").or_else(|| checks.disabled_reason("eye_aegyosal_seg"))
}

// 1. 祛除瑕疵
pub(super) const BLEMISH_SECTION: Section = Section {
    title: "祛除瑕疵",
    default_open: true,
    extra_reset: &[
        control!(blemish, "祛瑕疵", []),
        control!(retouch_blemish_legacy, "祛斑祛痘（旧）", ["face_blemish_legacy"]),
        control!(retouch_blemish_texture, "祛斑祛痘质感保留（旧）", [], modifier_only: true),
        control!(
            retouch_body_blemish_deep,
            "深度身体祛瑕疵",
            []
        ),
    ],
    groups: &[
        (
            "面部祛瑕疵",
            &[
                control!(
                    retouch_blemish,
                    "祛斑祛痘",
                    ["face_blemish"],
                    hint: Some("展开后可分别调整祛痘和祛斑"),
                    children: &[
                        control!(retouch_acne, "祛痘", [], default: 100., modifier_only: true),
                        control!(retouch_spot, "祛斑", [], default: 100., modifier_only: true),
                    ]
                ),
                control!(retouch_mole, "祛痣", ["face_mole"], kind: Kind::Switch),
                control!(deoil, "祛油光（脸部）", ["face_deoil"]),
                control!(dark_circle, "祛黑眼圈", ["eye_dark_circles"]),
                control!(retouch_eye_bag, "祛眼袋", ["eye_bag", "eye_aegyosal_seg"], children: &[
                    control!(
                        retouch_aegyosal_keep,
                        "卧蚕保留",
                        [],
                        default: 100.,
                        modifier_only: true,
                        hint: Some("祛眼袋时保留卧蚕"),
                        param_unavailable: Some(aegyosal_keep_unavailable)
                    ),
                ]),
                control!(retouch_lip_wrinkles, "唇纹修整", ["lip_wrinkles"]),
                control!(retouch_double_chin, "祛双下巴", ["double_chin"], children: &[
                    control!(retouch_double_chin_fold, "祛除程度", [], default: 100., modifier_only: true),
                    control!(retouch_double_chin_shadow, "阴影程度", [], modifier_only: true, hint: Some("在祛除效果上增加下颌阴影")),
                ]),
                control!(retouch_jawline, "下颌线增强", ["jawline_enhance"]),
                control!(retouch_beard, "祛胡须", ["beard_shadow", "beard_stubble"], children: &[
                    control!(retouch_beard_shadow, "祛胡青", ["beard_shadow"]),
                    control!(retouch_beard_stubble, "祛胡渣", ["beard_stubble"]),
                ]),
                control!(
                    retouch_beard_protect,
                    "胡型保护",
                    [],
                    kind: Kind::Switch,
                    modifier_only: true,
                    hint: Some("祛除杂乱胡渣和胡青时保留原有造型胡须")
                ),
                control!(retouch_neck_wrinkles, "祛颈纹", ["neck_wrinkles"]),
                control!(
                    makeup_protect,
                    "妆容保护",
                    [],
                    kind: Kind::Switch,
                    modifier_only: true,
                    hint: Some("祛瑕疵时保护眼影、腮红与口红等彩妆区域")
                ),
            ],
        ),
        (
            "面部祛纹",
            &[
                control!(retouch_forehead_wrinkles, "祛抬头纹", ["face_wrinkles"]),
                control!(retouch_frown_wrinkles, "祛川字纹", ["face_wrinkles"]),
                control!(retouch_crow_feet, "祛眼周纹", ["face_wrinkles"]),
                control!(retouch_nasal_wrinkles, "祛鼻背纹", ["face_wrinkles"]),
                control!(retouch_nasolabial_folds, "祛法令纹", ["face_wrinkles"], children: &[
                    control!(retouch_nasolabial_folds_left, "祛法令纹-左", ["face_wrinkles"]),
                    control!(retouch_nasolabial_folds_right, "祛法令纹-右", ["face_wrinkles"]),
                ]),
                control!(retouch_cheek_wrinkles, "祛脸颊纹", ["face_wrinkles"]),
                control!(retouch_marionette_lines, "祛木偶纹", ["face_wrinkles"]),
                control!(retouch_perioral_wrinkles, "祛嘴周纹", ["face_wrinkles"]),
            ],
        ),
        (
            "身体祛瑕疵",
            &[
                control!(retouch_body_blemish, "身体祛瑕疵", ["body_blemish"]),
                control!(retouch_armpit_fold, "祛副乳", ["armpit_fold"]),
                control!(retouch_stretch_marks, "祛妊娠纹", ["stretch_marks"]),
                control!(retouch_tattoo_remove, "AI 祛纹身", ["tattoo_remove"]),
            ],
        ),
    ],
};

// 2. 皮肤调整
pub(super) const SKIN_SECTION: Section = Section {
    title: "皮肤调整",
    default_open: true,
    extra_reset: &[
        control!(keep_texture, "质感保留（旧）", [], default: 50., modifier_only: true),
        control!(face_skin_uniform, "肤色统一（旧）", []),
    ],
    groups: &[
        (
            "磨皮质感",
            &[
                control!(retouch_neutral_gray, "中性灰磨皮（脸部）", ["face_neutral_gray"]),
                control!(
                    retouch_body_neutral_gray,
                    "中性灰磨皮（身体）",
                    ["body_neutral_gray"]
                ),
                control!(retouch_textured_smooth, "质感磨皮", ["face_textured_smooth"]),
                control!(face_hl_smooth, "高低频磨皮（脸部）", [], children: &[
                    control!(
                        face_hl_high,
                        "高频",
                        [],
                        default: 55.,
                        modifier_only: true,
                        hint: Some("50 为中性点（高频毛孔不增不减）；低于 50 柔化毛孔，高于 50 增强质感。默认 55")
                    ),
                    control!(face_hl_low, "低频", [], default: 50., modifier_only: true),
                ]),
                control!(retouch_body_hlsmooth, "高低频磨皮（身体）", [], children: &[
                    control!(
                        body_hl_high,
                        "高频",
                        [],
                        default: 55.,
                        modifier_only: true,
                        hint: Some("50 为中性点（高频纹理不增不减）；低于 50 进一步抹平，高于 50 增强纹理。默认 55")
                    ),
                    control!(body_hl_low, "低频", [], default: 50., modifier_only: true),
                ]),
                control!(face_moisturize, "水润磨皮（脸部）", []),
                control!(body_moisturize, "水润磨皮（身体）", []),
                control!(retouch_clavicle, "锁骨增强", ["clavicle_enhance"]),
            ],
        ),
        (
            super::NEUTRAL_GRAY_ALGORITHMS,
            &[
                control!(skin_smooth, "中性灰平整", []),
                control!(neutral_gray_stereoscopic, "中性灰立体", [], children: &[
                    control!(retouch_feature_lighting, "五官", ["face_feature_lighting"]),
                    control!(retouch_contour_lighting, "轮廓", ["face_contour_lighting"]),
                ]),
            ],
        ),
        (
            "面部丰盈",
            &[
                control!(retouch_plump, "全脸丰盈", ["plump"]),
            ],
        ),
        (
            "皮肤质感",
            &[
                control!(skin_glow, "光泽度", [], min: -100., texture_channel: Some(FaceEdit::GLOSS)),
                control!(skin_texture, "纹理度", [], min: -100., texture_channel: Some(FaceEdit::TEXTURE)),
                control!(skin_clarity, "清晰度", [], texture_channel: Some(FaceEdit::CLARITY)),
            ],
        ),
        (
            "皮肤颜色",
            &[
                control!(skin_translucency, "肤色透亮", []),
                control!(skin_whiten, "肤色美白", []),
                control!(skin_ruddy, "皮肤红润", []),
                control!(
                    retouch_face_skin_unify,
                    "AI 肤色统一（脸部）",
                    ["face_skin_unify"]
                ),
                control!(
                    body_skin_uniform,
                    "肤色统一（身体）",
                    ["body_skin_unify"],
                    fallback_gpu: true
                ),
                preset_grid!(
                    skin_tone_preset,
                    "肤色选择",
                    SKIN_TONE_PRESETS,
                    skin_tone_preset_amount,
                    50.,
                    3,
                    8.
                ),
                control!(skin_tone_preset_amount, "肤色选择程度", [], modifier_only: true),
                control!(
                    skin_picker_amount,
                    "自定义肤色统一",
                    [],
                    kind: Kind::SkinPicker,
                    hint: Some("选择目标参考肤色并将脸部、颈部与身体肤色柔和统一至该色相与明度")
                ),
                control!(
                    skin_temperature,
                    "肤色色温",
                    [],
                    min: -100.,
                    colors: &[0x5E9DF5, 0xE8D9CF, 0xF28E5C]
                ),
                control!(
                    skin_tint,
                    "肤色色调",
                    [],
                    min: -100.,
                    colors: &[0x70D493, 0xE8D9CF, 0xE878BA]
                ),
                control!(face_bright, "皮肤明度", [], min: -100.),
            ],
        ),
    ],
};
