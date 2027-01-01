//! Bottom beauty sections: expression (4), teeth (5), eyes (6), makeup (7), hair (8), hands (9), feet (10), body (11), and clothes (12).
use super::{Kind, MakeupLayerKind, PairRole, Requirement, Section};
use crate::beauty::{availability::Checks, presets::EYELIGHT_PRESETS};
use pm_engine::AdjustParams;

// Show absolute values to the editor. A linked control keeps the original
// scalar representation, while a split stores the two values around zero.
macro_rules! eyelight_axis {
    ($master:ident, $sides:ident, $label:literal, $limit:literal) => {
        control!(
            $master, $label, [],
            min: -$limit,
            max: $limit,
            modifier_only: true,
            absolute: Some(super::AbsolutePair {
                labels: ["左", "右"],
                values: |p| p.$sides.map(|delta| p.$master + delta),
                present: |p| p.$sides != [0.; 2],
                write: |p, values| {
                    let [left, right] = values.unwrap_or([0.; 2]);
                    if left == right {
                        p.$master = left;
                        p.$sides = [0.; 2];
                    } else {
                        p.$master = 0.;
                        p.$sides = [left, right];
                    }
                },
            })
        )
    };
}

// 4. 表情管理
pub(super) const EXPRESSION_SECTION: Section = Section {
    title: "表情管理",
    default_open: false,
    extra_reset: &[],
    groups: &[(
        "",
        &[
            control!(smile, "微笑嘴角", [], requirement: Requirement::Face),
            control!(smile_3d, "3D 微笑嘴角", [], requirement: Requirement::Face),
        ],
    )],
};

// 5. 牙齿美化
pub(super) const TEETH_SECTION: Section = Section {
    title: "牙齿美化",
    default_open: false,
    extra_reset: &[control!(
        retouch_teeth_repair,
        "AI 补牙（旧）",
        [],
        modifier_only: true
    )],
    groups: &[(
        "",
        &[
            control!(retouch_teeth_blemish, "牙齿祛瑕疵", ["teeth_blemish"], children: &[
                control!(
                    retouch_teeth_edge,
                    "边缘补齐",
                    ["teeth_edge"],
                    kind: Kind::Switch,
                    hint: Some("修复门牙边缘缺口与参差轮廓")
                ),
            ]),
            control!(teeth_white, "牙齿美白", [], children: &[
                control!(teeth_brightness, "明度", [], modifier_only: true),
                control!(teeth_desaturation, "祛黄", [], modifier_only: true),
            ]),
            control!(
                gum_reduce,
                "露龈调整",
                [],
                requirement: Requirement::Face,
                pair_role: PairRole::UnsignedOffset,
                children: &[
                    control!(gum_reduce_left, "露龈调整-左", [], requirement: Requirement::Face, pair_role: PairRole::Member),
                    control!(gum_reduce_right, "露龈调整-右", [], requirement: Requirement::Face, pair_role: PairRole::Member),
                ]
            ),
        ],
    )],
};

// 6. 眼睛增强
pub(super) const EYES_SECTION: Section = Section {
    title: "眼睛增强",
    default_open: false,
    extra_reset: &[],
    groups: &[
        (
            "眼部调整",
            &[
                control!(eye_sym, "眼睛对称", [], requirement: Requirement::Face, children: &[
                    control!(eye_sym_hori, "水平对称", [], requirement: Requirement::Face, modifier_only: true),
                    control!(eye_sym_size, "大小对称", [], requirement: Requirement::Face, modifier_only: true),
                    control!(
                        eye_sym_ref,
                        "参考眼",
                        [],
                        kind: Kind::Choice(&[(0, "自动识别"), (1, "参考左眼"), (2, "参考右眼")]),
                        requirement: Requirement::Face,
                        max: 2.,
                        modifier_only: true,
                    ),
                ]),
                control!(eye_bright, "亮眼", [], children: &[
                    control!(eye_bright_white, "眼白提亮", [], modifier_only: true),
                    control!(eye_bright_highlight, "眼神光", [], modifier_only: true),
                    control!(eye_bright_pupil, "瞳孔增强", [], modifier_only: true),
                ]),
                control!(retouch_eye_redness, "祛红血丝", ["eye_redness"]),
                control!(eye_red, "眼白净化", ["eye_whiten"], fallback_gpu: true),
                control!(
                    retouch_eyelid_tape,
                    "祛双眼皮贴",
                    [],
                    pair_role: PairRole::UnsignedOffset,
                    param_unavailable: Some(|_, _| Some("祛双眼皮贴模型升级中，暂不可用".into())),
                    children: &[
                        control!(
                            retouch_eyelid_tape_left,
                            "祛双眼皮贴-左",
                            [],
                            pair_role: PairRole::Member,
                            param_unavailable: Some(|_, _| Some("祛双眼皮贴模型升级中，暂不可用".into()))
                        ),
                        control!(
                            retouch_eyelid_tape_right,
                            "祛双眼皮贴-右",
                            [],
                            pair_role: PairRole::Member,
                            param_unavailable: Some(|_, _| Some("祛双眼皮贴模型升级中，暂不可用".into()))
                        ),
                    ]
                ),
                control!(retouch_glasses_glare, "眼镜祛反光", ["glasses_glare"]),
                control!(retouch_eyelid, "AI 双眼皮", ["eyelid_enhance"],
                    value: AdjustParams::effective_eyelid_degree,
                    children: &[
                        control!(
                            retouch_eyelid_style,
                            "眼皮类型",
                            [],
                            kind: Kind::Choice(&[
                                (0, "自然平扇"),
                                (AdjustParams::OPEN_FAN_STYLE, "开扇"),
                                (2, "平行"),
                                (3, "欧美"),
                                (4, "新月"),
                                (AdjustParams::MONOLID_STYLE, "单眼皮"),
                            ]),
                            max: AdjustParams::MONOLID_STYLE as f32,
                            modifier_only: true,
                        ),
                        control!(retouch_eyelid_width, "双眼皮宽度", [], modifier_only: true),
                        control!(retouch_eyelid_length, "双眼皮长度", [], modifier_only: true),
                        control!(retouch_eyelid_medial_height, "眼头高度", [], modifier_only: true),
                        control!(retouch_eyelid_lateral_height, "眼尾高度", [], modifier_only: true),
                        control!(retouch_eyelid_medial_length, "眼头长度", [], modifier_only: true,
                            param_unavailable: Some(|_, p| {
                                (p.retouch_eyelid_style.round() == f32::from(AdjustParams::OPEN_FAN_STYLE))
                                    .then(|| "开扇样式固定眼头位置".into())
                            })),
                        control!(retouch_eyelid_lateral_length, "眼尾长度", [], modifier_only: true),
                    ]
                ),
            ],
        ),
        (
            "眼神光",
            &[
                control!(
                    eyelight_preset,
                    "眼神光样式",
                    [],
                    kind: Kind::PresetGrid {
                        presets: EYELIGHT_PRESETS,
                        amount_field: |p| &mut p.eyelight_amount,
                        default_amount: 70.,
                        columns: 4,
                        children_when_selected: true,
                    },
                    max: 12.,
                    children: &[
                        control!(eyelight_amount, "眼神光强度", [], modifier_only: true),
                        control!(eyelight_left, "左眼强度", [], modifier_only: true),
                        control!(eyelight_right, "右眼强度", [], modifier_only: true),
                        eyelight_axis!(eyelight_rotation, eyelight_rotation_sides, "旋转角度", 180.),
                        eyelight_axis!(eyelight_offset_x, eyelight_offset_x_sides, "水平位置", 100.),
                        eyelight_axis!(eyelight_offset_y, eyelight_offset_y_sides, "垂直位置", 100.),
                        control!(eyelight_flip, "水平翻转", [], kind: Kind::Switch, modifier_only: true,
                            absolute: Some(super::AbsolutePair {
                                labels: ["左", "右"],
                                values: |p| p.eyelight_flip_sides.map(|delta| {
                                    if p.eyelight_mirrored() ^ delta { 100. } else { 0. }
                                }),
                                present: |p| p.eyelight_flip_sides != [false; 2],
                                write: |p, values| {
                                    let sides = values.unwrap_or([0.; 2]).map(|v| v > 0.);
                                    let linked = sides[0] == sides[1];
                                    p.eyelight_flip = if linked && sides[0] { 1. } else { 0. };
                                    p.eyelight_flip_sides = if linked { [false; 2] } else { sides };
                                },
                            })
                        ),
                    ]
                ),
            ],
        ),
    ],
};

// 7. 妆容调整
pub(super) const MAKEUP_SECTION: Section = Section {
    title: "妆容调整",
    default_open: false,
    extra_reset: &[],
    groups: &[
        (
            "妆容增强",
            &[
                control!(stereo_highlight, "高光立体", []),
                control!(stereo_shadow, "阴影立体", []),
                control!(brow_enhance, "眉毛增强", [], min: -100.),
                control!(eye_makeup_enhance, "眼妆增强", [], min: -100., children: &[
                    control!(eye_makeup_sat, "饱和度", [], min: -100.),
                    control!(eye_makeup_luma, "明度", [], min: -100.),
                    control!(eye_makeup_stereo, "立体", []),
                ]),
                control!(lip_enhance, "唇妆增强", [], min: -100., children: &[
                    control!(lip_sat, "饱和度", [], min: -100.),
                    control!(lip_luma, "明度", [], min: -100.),
                    control!(lip_stereo, "立体", []),
                ]),
                control!(silkworm, "卧蚕", []),
            ],
        ),
        (
            "妆容减淡",
            &[
                control!(retouch_makeup_removal, "AI 妆容减淡", ["makeup_removal"]),
            ],
        ),
        (
            "妆容选择",
            &[
                control!(
                    makeup_theme,
                    "主题妆容",
                    [],
                    kind: Kind::MakeupV2(MakeupLayerKind::Theme),
                    hint: Some("美瞳、腮红和口红可单独调整或关闭。")
                ),
                control!(
                    makeup_contact_preset,
                    "美瞳色号",
                    [],
                    kind: Kind::MakeupV2(MakeupLayerKind::Contact)
                ),
                control!(
                    makeup_blush_color,
                    "腮红色号",
                    [],
                    kind: Kind::MakeupV2(MakeupLayerKind::Blush)
                ),
                control!(
                    makeup_lip_color,
                    "口红色号",
                    [],
                    kind: Kind::MakeupV2(MakeupLayerKind::Lip)
                ),
            ],
        ),
    ],
};

// 8. 头发调整
pub(super) const HAIR_SECTION: Section = Section {
    title: "头发调整",
    default_open: false,
    extra_reset: &[
        control!(retouch_hair_flyaway, "祛碎发-背景区域（旧）", []),
        control!(retouch_hair_strand, "祛碎发-人物区域（旧）", []),
    ],
    groups: &[
        (
            "发缝与碎发",
            &[
                control!(retouch_hair_part, "发缝填充", ["hair_part"]),
                face_slider!(hair_crown, "颅顶调整"),
                face_slider!(hair_crown_top, "颅顶调整（头顶）"),
                face_split!(hair_volume, "发量调整", hair_volume_left, "发量-左", hair_volume_right, "发量-右"),
                control!(
                    retouch_hair_remove,
                    "AI 祛碎发",
                    ["hair_flyaway", "hair_strand"],
                    linkage: super::Linkage::HairRemove,
                    children: &[
                        control!(
                            retouch_hair_remove_bg,
                            "背景区域",
                            ["hair_flyaway"],
                            modifier_only: true
                        ),
                        control!(
                            retouch_hair_remove_person,
                            "人物区域",
                            ["hair_strand"],
                            modifier_only: true
                        ),
                    ]
                ),
            ],
        ),
        (
            "发质与发色",
            &[
                control!(
                    retouch_hair_smooth,
                    "头发柔顺",
                    ["hair_smooth_coarse", "hair_smooth_detail"],
                    linkage: super::Linkage::HairSmooth,
                    children: &[control!(
                        retouch_hair_remove_frizzy,
                        "发丝调整",
                        [],
                        modifier_only: true,
                        hint: Some("调低可保留更多原始发丝，柔顺细节强度不变"),
                        param_unavailable: Some(|_, p| {
                            (p.retouch_hair_smooth <= 0.).then(|| "请先启用头发柔顺".into())
                        })
                    )]
                ),
                control!(retouch_hair_gloss, "头发光泽", ["hair_gloss"]),
                control!(retouch_hair_gray, "祛白发", ["hair_gray"]),
                control!(
                    retouch_hair_color_unify,
                    "发色统一",
                    ["hair_col_pos"],
                    neg_models: &["hair_col_neg"],
                    min: -100.
                ),
                control!(hair_color_preset, "发色选择", [], kind: Kind::HairColor, max: 13.),
                control!(hair_color_amount, "发色程度", [], modifier_only: true,
                    param_unavailable: Some(|_, p| (p.hair_color_preset == 0.).then(|| "请先选择发色".into()))
                ),
            ],
        ),
    ],
};

// 9. 手部美化
pub(super) const HANDS_SECTION: Section = Section {
    title: "手部美化",
    default_open: false,
    extra_reset: &[],
    groups: &[(
        "",
        &[
            control!(retouch_hand_veins, "祛青筋", ["hand_veins"]),
            control!(retouch_hand_neutral, "手部中性灰", ["hand_neutral"]),
        ],
    )],
};

// 10. 脚部美化
pub(super) const FEET_SECTION: Section = Section {
    title: "脚部美化",
    default_open: false,
    extra_reset: &[],
    groups: &[(
        "",
        &[
            control!(retouch_foot_veins, "脚部祛青筋", ["foot_veins"]),
        ],
    )],
};

fn body_slim_inc_unavailable(_checks: &Checks, p: &AdjustParams) -> Option<String> {
    if (p.body_slim - 100.0).abs() <= 0.01 {
        None
    } else {
        Some("需先将 AI 塑形调至 100".into())
    }
}

fn long_legs_part_unavailable(_checks: &Checks, p: &AdjustParams) -> Option<String> {
    if p.long_legs.abs() > 0.01 {
        None
    } else {
        Some("请先调整长腿主滑块".into())
    }
}

fn pregnant_protected_unavailable(_checks: &Checks, p: &AdjustParams) -> Option<String> {
    (p.pregnant_protect > 0.5).then(|| "已开启孕肚保护，腰腹美型自动禁用".into())
}

// 11. 全身美型
pub(super) const BODY_SECTION: Section = Section {
    title: "全身美型",
    default_open: false,
    extra_reset: &[],
    groups: &[
        (
            "全身比例",
            &[
                control!(body_slim, "AI 塑形", [], min: -100.),
                control!(
                    body_slim_inc,
                    "程度增强",
                    [],
                    modifier_only: true,
                    param_unavailable: Some(body_slim_inc_unavailable)
                ),
                control!(
                    body_fluency,
                    "体态流畅",
                    [],
                    param_unavailable: Some(pregnant_protected_unavailable)
                ),
                control!(body_height, "增高", []),
                control!(
                    upper_body_len,
                    "上半身长",
                    [],
                    min: -100.,
                    param_unavailable: Some(pregnant_protected_unavailable)
                ),
                control!(
                    waist_len,
                    "腰长",
                    [],
                    min: -100.,
                    param_unavailable: Some(pregnant_protected_unavailable)
                ),
                control!(long_legs, "长腿", [], min: -100., children: &[
                    control!(
                        long_legs_thigh,
                        "拉大腿",
                        [],
                        min: -100.,
                        modifier_only: true,
                        param_unavailable: Some(long_legs_part_unavailable)
                    ),
                    control!(
                        long_legs_calf,
                        "拉小腿",
                        [],
                        min: -100.,
                        modifier_only: true,
                        param_unavailable: Some(long_legs_part_unavailable)
                    ),
                ]),
            ],
        ),
        (
            "塑形保护",
            &[
                control!(
                    body_bg_protect,
                    "美体背景保护",
                    [],
                    kind: Kind::Switch,
                    max: 1.,
                    modifier_only: true,
                    hint: Some("美体塑形时抑制人物外背景直线的连带形变（默认开启）")
                ),
                control!(
                    pregnant_protect,
                    "孕肚保护",
                    [],
                    kind: Kind::Switch,
                    max: 1.,
                    modifier_only: true,
                    hint: Some("美体塑形时自动保护孕肚轮廓并禁用瘦腰、腰长、上半身长与体态流畅")
                ),
            ],
        ),
        (
            "瘦腿",
            &[
                control!(thigh, "瘦腿-大腿", [], min: -100.),
                control!(calf, "瘦腿-小腿", [], min: -100.),
            ],
        ),
        (
            "头颈肩胸与局部塑形",
            &[
                control!(little_head, "小头", [], min: -100.),
                control!(neck_len, "脖子长度", [], min: -100.),
                control!(slim_neck, "瘦脖子", [], min: -100.),
                control!(swan_neck, "天鹅颈", []),
                control!(right_shoulder, "直角肩", [], pair_role: PairRole::UnsignedOffset, children: &[
                    control!(right_shoulder_left, "直角肩-左", [], pair_role: PairRole::Member),
                    control!(right_shoulder_right, "直角肩-右", [], pair_role: PairRole::Member),
                ]),
                control!(shoulder_width, "肩宽", [], min: -100., pair_role: PairRole::SignedOffset, children: &[
                    control!(shoulder_width_left, "肩宽-左", [], min: -100., pair_role: PairRole::Member),
                    control!(shoulder_width_right, "肩宽-右", [], min: -100., pair_role: PairRole::Member),
                ]),
                control!(slim_arm, "瘦手臂", [], min: -100.),
                control!(chest_enlarge, "丰胸", [], min: -100.),
                control!(chest_lift, "挺胸", []),
                control!(
                    slim_waist,
                    "瘦腰",
                    [],
                    param_unavailable: Some(pregnant_protected_unavailable)
                ),
                control!(hips, "美臀", []),
            ],
        ),
    ],
};

// 12. 服装调整
fn clothes_pair(p: &AdjustParams, band: usize) -> [f32; 2] {
    p.clothes_bands().map(|region| region[band] * 100.0)
}

fn write_clothes_pair(p: &mut AdjustParams, band: usize, values: Option<[f32; 2]>) {
    let mut bands = p.clothes_bands();
    for (region, value) in bands.iter_mut().zip(values.unwrap_or_default()) {
        region[band] = value / 100.0;
    }
    if let Err(error) = p.set_clothes_bands(bands) {
        eprintln!("Cannot update clothing controls: {error}");
    }
}

pub(super) const CLOTHES_SECTION: Section = Section {
    title: "服装调整",
    default_open: false,
    extra_reset: &[],
    groups: &[(
        "衣服去褶皱",
        &[
            control!(
                retouch_clothes_coarse,
                "去粗褶皱",
                ["clothes_wrinkle_guide", "clothes_wrinkle_repair"],
                value: |p| clothes_pair(p, 0).into_iter().fold(0.0, f32::max),
                absolute: Some(super::AbsolutePair {
                    labels: ["上装", "下装"],
                    values: |p| clothes_pair(p, 0),
                    present: |p| clothes_pair(p, 0) != [0.0; 2],
                    write: |p, v| write_clothes_pair(p, 0, v),
                })
            ),
            control!(
                retouch_clothes_detail,
                "去细褶皱",
                ["clothes_wrinkle_guide", "clothes_wrinkle_repair"],
                value: |p| clothes_pair(p, 1).into_iter().fold(0.0, f32::max),
                absolute: Some(super::AbsolutePair {
                    labels: ["上装", "下装"],
                    values: |p| clothes_pair(p, 1),
                    present: |p| clothes_pair(p, 1) != [0.0; 2],
                    write: |p, v| write_clothes_pair(p, 1, v),
                })
            ),
        ],
    )],
};
