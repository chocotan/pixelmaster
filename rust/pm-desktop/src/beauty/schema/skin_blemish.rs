//! Top beauty sections: blemish removal (1) and skin retouch/tone (2).
use super::{Kind, Section};
use crate::beauty::{availability::Checks, presets::SKIN_TONE_PRESETS};
use pm_engine::AdjustParams;
use pm_render_contract::FaceEdit;

fn wocan_keep_unavailable(checks: &Checks, p: &AdjustParams) -> Option<String> {
    match (p.retouch_qyd > 0.01, p.dark_circle > 0.01) {
        (false, false) => Some("请先调整祛黑眼圈或祛眼袋".into()),
        (true, false) => checks.disabled_reason("qyd"),
        (false, true) => checks.disabled_reason("hyq"),
        (true, true) => match (checks.disabled_reason("qyd"), checks.disabled_reason("hyq")) {
            (Some(qyd), Some(hyq)) if qyd == hyq => Some(qyd),
            (Some(qyd), Some(hyq)) => Some(format!("{qyd}；{hyq}")),
            _ => None,
        },
    }
}

// 1. 祛除瑕疵
pub(super) const BLEMISH_SECTION: Section = Section {
    title: "祛除瑕疵",
    default_open: true,
    extra_reset: &[
        control!(blemish, "祛瑕疵", []),
        control!(retouch_blemish_legacy, "祛斑祛痘（旧）", ["blemish"]),
        control!(
            retouch_body_blemish_deep,
            "深度身体祛瑕疵",
            ["body_blemish_deep"]
        ),
    ],
    groups: &[
        (
            "面部祛瑕疵",
            &[
                control!(
                    retouch_blemish,
                    "祛斑祛痘",
                    ["blemish_multihead"],
                    hint: Some("展开后可分别调整祛痘、祛斑和质感保留"),
                    children: &[
                        control!(retouch_acne, "祛痘", [], default: 100., modifier_only: true),
                        control!(retouch_spot, "祛斑", [], default: 100., modifier_only: true),
                        control!(retouch_blemish_texture, "质感保留", [], modifier_only: true),
                    ]
                ),
                control!(retouch_quzhi, "祛痣", ["quzhi"], kind: Kind::Switch),
                control!(deoil, "祛油光（脸部）", ["qyg"]),
                control!(dark_circle, "祛黑眼圈", ["hyq"]),
                control!(retouch_qyd, "祛眼袋", ["qyd"]),
                control!(
                    retouch_wocan_keep,
                    "卧蚕保留",
                    [],
                    modifier_only: true,
                    hint: Some("减弱祛黑眼圈和祛眼袋对卧蚕的修饰"),
                    param_unavailable: Some(wocan_keep_unavailable)
                ),
                control!(retouch_cw, "唇纹修整", ["cw"]),
                control!(retouch_sxb, "祛双下巴", ["sxb"], children: &[
                    control!(retouch_sxb_cd, "祛除程度", ["sxb"]),
                    control!(retouch_sxb_yy, "阴影程度", ["sxb"]),
                ]),
                control!(retouch_jawline, "下颌线增强", ["jawline_enhance"]),
                control!(retouch_huxu, "祛胡须", ["qhq", "qhz"], children: &[
                    control!(retouch_qhq, "祛胡青", ["qhq"]),
                    control!(retouch_qhz, "祛胡渣", ["qhz"]),
                ]),
                control!(retouch_jw, "祛颈纹", ["jw"]),
                control!(
                    retouch_huxu_protect,
                    "胡型保护",
                    [],
                    kind: Kind::Switch,
                    modifier_only: true,
                    hint: Some("祛除杂乱胡渣和胡青时保留原有造型胡须")
                ),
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
                control!(retouch_ttw, "祛抬头纹", ["ttw"]),
                control!(retouch_czw, "祛川字纹", ["czw"]),
                control!(retouch_yzw, "祛眼周纹", ["yzw"]),
                control!(retouch_bbw, "祛鼻背纹", ["bbw"]),
                control!(retouch_flw, "祛法令纹", ["flw"], children: &[
                    control!(retouch_flw_left, "祛法令纹-左", ["flw"]),
                    control!(retouch_flw_right, "祛法令纹-右", ["flw"]),
                ]),
                control!(retouch_ljw, "祛脸颊纹", ["ljw"]),
                control!(retouch_mow, "祛木偶纹", ["mow"]),
                control!(retouch_zzw, "祛嘴周纹", ["zzw"]),
            ],
        ),
        (
            "身体祛瑕疵",
            &[
                control!(retouch_body_blemish, "身体祛瑕疵", ["body_blemish"]),
                control!(retouch_furu, "祛副乳", ["furu"]),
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
                control!(skin_smooth, "中性灰平整", []),
                control!(neutral_gray_stereoscopic, "中性灰立体", [], children: &[
                    control!(retouch_wg, "五官", ["wg"]),
                    control!(retouch_lk, "轮廓", ["lk"]),
                ]),
                control!(retouch_neutral_gray, "中性灰磨皮", ["neutral_gray"]),
                control!(
                    retouch_body_neutral_gray,
                    "中性灰磨皮（身体）",
                    ["body_neutral_gray"]
                ),
                control!(retouch_textured, "质感磨皮", ["textured"]),
                control!(face_hl_smooth, "高低频磨皮（脸部）", [], children: &[
                    control!(face_hl_high, "高频", [], default: 55., modifier_only: true),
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
                    skin_picker_amount,
                    "吸管目标肤色",
                    [],
                    kind: Kind::SkinPicker
                ),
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
