//! Bottom beauty sections: expression (4), teeth (5), eyes (6), makeup (7), hair (8), hands (9), feet (10), body (11), and clothes (12).
use super::{Kind, Requirement, Section};
use crate::beauty::{
    availability::Checks,
    presets::{
        EYELIGHT_PRESETS, MAKEUP_BLUSH_PRESETS, MAKEUP_CONTACT_PRESETS,
        MAKEUP_LIP_PRESETS, MAKEUP_THEME_PRESETS,
    },
};
use pm_engine::AdjustParams;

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
    extra_reset: &[],
    groups: &[(
        "",
        &[
            control!(retouch_ycxc, "牙齿祛瑕疵", ["ycxc"], children: &[
                control!(
                    retouch_ycby,
                    "边缘补齐",
                    ["ycby"],
                    kind: Kind::Switch,
                    hint: Some("修复门牙边缘缺口与参差轮廓")
                ),
            ]),
            control!(teeth_white, "牙齿美白", [], children: &[
                control!(teeth_brightness, "明度", [], default: 70., modifier_only: true),
                control!(teeth_desaturation, "祛黄", [], default: 70., modifier_only: true),
            ]),
            control!(
                gum_reduce,
                "露龈调整",
                [],
                requirement: Requirement::Face,
                children: &[
                    control!(gum_reduce_left, "露龈调整-左", [], requirement: Requirement::Face),
                    control!(gum_reduce_right, "露龈调整-右", [], requirement: Requirement::Face),
                ]
            ),
            control!(retouch_tooth_repair, "AI 牙齿修复", ["tooth_repair"]),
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
                    control!(eye_sym_hori, "水平对称", [], requirement: Requirement::Face, default: 100., modifier_only: true),
                    control!(eye_sym_size, "大小对称", [], requirement: Requirement::Face, default: 100., modifier_only: true),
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
                    control!(eye_bright_white, "眼白提亮", [], default: 80., modifier_only: true),
                    control!(eye_bright_highlight, "眼神光", [], default: 40., modifier_only: true),
                    control!(eye_bright_pupil, "瞳孔增强", [], default: 80., modifier_only: true),
                ]),
                control!(retouch_eye_hxs, "祛红血丝", ["eye_hxs"]),
                control!(eye_red, "眼白净化", ["eye_whiten"], fallback_gpu: true),
                control!(retouch_sypt, "祛双眼皮贴", ["sypt"], children: &[
                    control!(retouch_sypt_left, "祛双眼皮贴-左", ["sypt"]),
                    control!(retouch_sypt_right, "祛双眼皮贴-右", ["sypt"]),
                ]),
                control!(retouch_yjfg, "眼镜祛反光", ["yjfg"]),
                control!(retouch_eyelid, "AI 双眼皮", ["eyelid_gen"]),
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
                        control!(eyelight_left, "左眼强度", [], default: 100., modifier_only: true),
                        control!(eyelight_right, "右眼强度", [], default: 100., modifier_only: true),
                        control!(eyelight_rotation, "旋转角度", [], min: -180., max: 180., modifier_only: true),
                        control!(eyelight_offset_x, "水平位置", [], min: -100., max: 100., modifier_only: true),
                        control!(eyelight_offset_y, "垂直位置", [], min: -100., max: 100., modifier_only: true),
                        control!(eyelight_flip, "水平翻转", [], kind: Kind::Switch, modifier_only: true),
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
                preset_grid!(makeup_theme, "主题妆容", MAKEUP_THEME_PRESETS, makeup_theme_amount, 55., 4, 7.),
                control!(makeup_theme_amount, "主题妆容程度", [], modifier_only: true),
                preset_grid!(makeup_contact_preset, "美瞳色号", MAKEUP_CONTACT_PRESETS, makeup_contact_amount, 55., 4, 8.),
                control!(makeup_contact_amount, "美瞳浓度", [], modifier_only: true),
                preset_grid!(makeup_blush_color, "腮红色号", MAKEUP_BLUSH_PRESETS, makeup_blush_amount, 55., 4, 8.),
                control!(makeup_blush_amount, "腮红浓度", [], modifier_only: true),
                preset_grid!(makeup_lip_color, "口红色号", MAKEUP_LIP_PRESETS, makeup_lip_amount, 55., 4, 10.),
                control!(makeup_lip_amount, "口红浓度", [], modifier_only: true),
            ],
        ),
    ],
};

// 8. 头发调整
pub(super) const HAIR_SECTION: Section = Section {
    title: "头发调整",
    default_open: false,
    extra_reset: &[],
    groups: &[
        (
            "发缝与碎发",
            &[
                control!(retouch_hair_part, "发缝填充", ["hair_part"]),
                face_slider!(hair_crown, "颅顶调整"),
                face_slider!(hair_crown_top, "颅顶调整（头顶）"),
                face_split!(hair_volume, "发量调整", hair_volume_left, "发量-左", hair_volume_right, "发量-右"),
                control!(
                    retouch_hair_strand,
                    "祛碎发-人物区域",
                    ["hair_strand"],
                    hint: Some("祛除人物主体（面部、颈部及衣物前景）上的散落碎发")
                ),
                control!(
                    retouch_qsf,
                    "祛碎发-背景区域",
                    ["qsf"],
                    hint: Some("祛除人物轮廓外背景区域中的飞散碎发")
                ),
            ],
        ),
        (
            "发质与发色",
            &[
                control!(retouch_hair_smooth, "头发柔顺", ["hair_smooth_m0", "hair_smooth_m1"]),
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
            control!(retouch_foot_veins, "脚部祛青筋", [],
                param_unavailable: Some(|_, _| Some("脚部祛青筋暂不可用，旧配方请归零复位后再渲染。".into()))
            ),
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

// 11. 全身美型
pub(super) const BODY_SECTION: Section = Section {
    title: "全身美型",
    default_open: false,
    extra_reset: &[control!(pregnant_protect, "孕肚保护", [], modifier_only: true)],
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
                control!(body_fluency, "体态流畅", []),
                control!(body_height, "增高", []),
                control!(upper_body_len, "上半身长", [], min: -100.),
                control!(waist_len, "腰长", [], min: -100.),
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
            "瘦腿",
            &[
                control!(thigh, "瘦腿-大腿", []),
                control!(calf, "瘦腿-小腿", []),
            ],
        ),
        (
            "头颈肩胸与局部塑形",
            &[
                control!(little_head, "小头", [], min: -100.),
                control!(neck_len, "脖子长度", [], min: -100.),
                control!(slim_neck, "瘦脖子", []),
                control!(swan_neck, "天鹅颈", []),
                control!(right_shoulder, "直角肩", []),
                control!(shoulder_width, "肩宽", [], min: -100.),
                control!(slim_arm, "瘦手臂", [], min: -100.),
                control!(chest_enlarge, "丰胸", [], min: -100.),
                control!(chest_lift, "挺胸", []),
                control!(slim_waist, "瘦腰", []),
                control!(hips, "美臀", []),
            ],
        ),
    ],
};

// 12. 服装调整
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
                ["clothes_coarse"],
                hint: Some("抚平衣物上的明显大折痕，展开可按上装与下装独立调整"),
                children: &[
                    control!(retouch_clothes_top_coarse, "上装-粗褶皱", ["clothes_coarse"]),
                    control!(retouch_clothes_bottom_coarse, "下装-粗褶皱", ["clothes_coarse"]),
                ]
            ),
            control!(
                retouch_clothes_detail,
                "去细褶皱",
                ["clothes_detail"],
                hint: Some("淡化衣物面料上的细小褶纹，展开可按上装与下装独立调整"),
                children: &[
                    control!(retouch_clothes_top_detail, "上装-细褶皱", ["clothes_detail"]),
                    control!(retouch_clothes_bottom_detail, "下装-细褶皱", ["clothes_detail"]),
                ]
            ),
        ],
    )],
};
