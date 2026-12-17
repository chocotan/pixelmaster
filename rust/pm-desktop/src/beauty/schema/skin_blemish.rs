//! Top beauty sections: blemish removal (1) and skin retouch/tone (2).
use super::{Kind, Section};
use crate::beauty::presets::SKIN_TONE_PRESETS;

// 1. 祛除瑕疵
pub(super) const BLEMISH_SECTION: Section = Section {
    title: "祛除瑕疵",
    default_open: true,
    extra_reset: &[
        control!(blemish, "祛瑕疵", []),
        control!(
            retouch_body_blemish_deep,
            "深度身体祛瑕疵",
            ["body_blemish_deep"]
        ),
    ],
    groups: &[
        (
            "痘印与体表瑕疵",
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
                control!(
                    retouch_blemish_legacy,
                    "祛斑祛痘（早期训练）",
                    ["blemish"],
                    hint: Some("用于沿用旧工程和预设的祛斑祛痘效果")
                ),
                control!(retouch_body_blemish, "身体祛瑕疵", ["body_blemish"]),
                control!(retouch_quzhi, "祛痣", ["quzhi"], kind: Kind::Switch),
                control!(deoil, "祛油光（脸部）", ["qyg"]),
                control!(retouch_yjfg, "眼镜祛反光", ["yjfg"]),
                control!(retouch_sypt, "祛双眼皮贴", ["sypt"], children: &[
                    control!(retouch_sypt_left, "祛双眼皮贴-左", ["sypt"]),
                    control!(retouch_sypt_right, "祛双眼皮贴-右", ["sypt"]),
                ]),
                control!(retouch_furu, "祛副乳", ["furu"]),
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
            "眼周与面部纹路",
            &[
                control!(dark_circle, "祛黑眼圈", ["hyq"]),
                control!(retouch_qyd, "祛眼袋", ["qyd"], children: &[
                    control!(
                        retouch_wocan_keep,
                        "卧蚕保留",
                        [],
                        modifier_only: true,
                        hint: Some("减弱祛黑眼圈和祛眼袋对卧蚕的修饰")
                    ),
                ]),
                control!(retouch_flw, "祛法令纹", ["flw"], children: &[
                    control!(retouch_flw_left, "祛法令纹-左", ["flw"]),
                    control!(retouch_flw_right, "祛法令纹-右", ["flw"]),
                ]),
                control!(retouch_yzw, "祛眼周纹", ["yzw"]),
                control!(retouch_czw, "祛川字纹", ["czw"]),
                control!(retouch_bbw, "祛鼻背纹", ["bbw"]),
                control!(retouch_ljw, "祛脸颊纹", ["ljw"]),
                control!(retouch_zzw, "祛嘴周纹", ["zzw"]),
                control!(retouch_mow, "祛木偶纹", ["mow"]),
                control!(retouch_ttw, "祛抬头纹", ["ttw"]),
                control!(retouch_cw, "唇纹修整", ["cw"]),
            ],
        ),
        (
            "颈部、下颌与胡须",
            &[
                control!(retouch_jw, "祛颈纹", ["jw"]),
                control!(retouch_jawline, "AI 下颌线增强", ["jawline_enhance"]),
                control!(retouch_stretch_marks, "祛妊娠纹", ["stretch_marks"]),
                control!(retouch_tattoo_remove, "AI 祛纹身", ["tattoo_remove"]),
                control!(retouch_sxb, "祛双下巴", ["sxb"], children: &[
                    control!(retouch_sxb_cd, "祛除程度", ["sxb"]),
                    control!(retouch_sxb_yy, "阴影程度", ["sxb"]),
                ]),
                control!(retouch_huxu, "祛胡须", ["qhq", "qhz"], children: &[
                    control!(retouch_qhq, "祛胡青", ["qhq"]),
                    control!(retouch_qhz, "祛胡渣", ["qhz"]),
                    control!(
                        retouch_huxu_protect,
                        "胡型保护",
                        [],
                        kind: Kind::Switch,
                        modifier_only: true,
                        hint: Some("祛除杂乱胡渣和胡青时保留原有造型胡须")
                    ),
                ]),
            ],
        ),
    ],
};

// 2. 皮肤调整
pub(super) const SKIN_SECTION: Section = Section {
    title: "皮肤调整",
    default_open: true,
    extra_reset: &[
        control!(
            retouch_body_neutral_gray,
            "身体中性灰",
            ["body_neutral_gray"]
        ),
        control!(keep_texture, "质感保留（旧）", [], default: 50., modifier_only: true),
        control!(face_skin_uniform, "肤色统一（旧）", []),
    ],
    groups: &[
        (
            "磨皮",
            &[
                control!(retouch_textured, "质感磨皮", ["textured"]),
                control!(retouch_neutral_gray, "中性灰磨皮", ["neutral_gray"], children: &[
                    control!(skin_smooth, "中性灰平整", [], inherit_parent_models: false),
                    control!(neutral_gray_stereoscopic, "中性灰立体", [], inherit_parent_models: false),
                    control!(retouch_wg, "五官", ["wg"]),
                    control!(retouch_lk, "轮廓", ["lk"]),
                ]),
                control!(face_hl_smooth, "高低频磨皮（脸部）", [], children: &[
                    control!(face_hl_high, "高频", [], default: 55., modifier_only: true),
                    control!(face_hl_low, "低频", [], default: 50., modifier_only: true),
                ]),
                control!(retouch_body_hlsmooth, "高低频磨皮（身体）", [], children: &[
                    control!(body_hl_high, "高频", [], default: 55., modifier_only: true),
                    control!(body_hl_low, "低频", [], default: 50., modifier_only: true),
                ]),
                control!(face_moisturize, "水润磨皮（脸部）", []),
                control!(body_moisturize, "水润磨皮（身体）", []),
            ],
        ),
        (
            "皮肤质感",
            &[
                control!(skin_glow, "光泽度", []),
                control!(skin_texture, "纹理度", [], min: -100.),
                control!(skin_clarity, "清晰度", [], min: -100.),
            ],
        ),
        (
            "皮肤颜色",
            &[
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
                control!(skin_whiten, "肤色美白", []),
                control!(skin_translucency, "肤色透亮", []),
                control!(skin_ruddy, "皮肤红润", []),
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
                control!(face_bright, "皮肤明度", []),
            ],
        ),
    ],
};
