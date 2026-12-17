//! Portrait sections follow the editor schema. Modifiers are not model requests.
mod panel;

pub use panel::Panel;
use pm_engine::AdjustParams;

#[derive(Clone, Copy)]
pub struct Effect {
    pub key: &'static str,
    pub label: &'static str,
}

struct Control {
    label: &'static str,
    value: fn(&AdjustParams) -> f32,
    field: fn(&mut AdjustParams) -> &mut f32,
    models: &'static [&'static str],
    children: &'static [Control],
    default: f32,
    min: f32,
    toggle: bool,
    hint: Option<&'static str>,
}

macro_rules! control {
    ($field:ident, $label:literal, [$($key:literal),*] $(, $attr:ident: $value:expr)* $(,)?) => {
        Control {
            $($attr: $value,)*
            ..Control {
                label: $label,
                value: |p| p.$field,
                field: |p| &mut p.$field,
                models: &[$($key),*],
                children: &[], default: 0., min: 0., toggle: false, hint: None,
            }
        }
    };
}

struct Section {
    title: &'static str,
    groups: &'static [(&'static str, &'static [Control])],
    extra_reset: &'static [Control],
}

const SECTIONS: &[Section] = &[
    Section {
        title: "祛除瑕疵",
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
                    control!(retouch_blemish, "祛斑祛痘", ["blemish_multihead"], children: &[
                        control!(retouch_acne, "祛痘", [], default: 100.),
                        control!(retouch_spot, "祛斑", [], default: 100.),
                        control!(retouch_blemish_texture, "质感保留", []),
                    ]),
                    control!(retouch_blemish_legacy, "祛斑祛痘（早期训练）", ["blemish"]),
                    control!(retouch_body_blemish, "身体祛瑕疵", ["body_blemish"]),
                    control!(retouch_quzhi, "祛痣", ["quzhi"], toggle: true),
                    control!(deoil, "祛油光（脸部）", ["qyg"]),
                    control!(retouch_yjfg, "眼镜祛反光", ["yjfg"]),
                    control!(retouch_sypt, "祛双眼皮贴", ["sypt"], children: &[
                        control!(retouch_sypt_left, "祛双眼皮贴-左", ["sypt"]),
                        control!(retouch_sypt_right, "祛双眼皮贴-右", ["sypt"]),
                    ]),
                    control!(retouch_furu, "祛副乳", ["furu"]),
                    control!(makeup_protect, "妆容保护", [], toggle: true, hint: Some("祛瑕疵时保护眼影、腮红与口红等彩妆区域")),
                ],
            ),
            (
                "眼周与面部纹路",
                &[
                    control!(dark_circle, "祛黑眼圈", ["hyq"]),
                    control!(retouch_qyd, "祛眼袋", ["qyd"], children: &[
                        control!(retouch_wocan_keep, "卧蚕保留", [], hint: Some("减弱祛黑眼圈和祛眼袋对卧蚕的修饰")),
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
                        control!(retouch_huxu_protect, "胡型保护", [], toggle: true, hint: Some("祛除杂乱胡渣和胡青时保留原有造型胡须")),
                    ]),
                ],
            ),
        ],
    },
    Section {
        title: "皮肤调整",
        extra_reset: &[],
        groups: &[
            (
                "磨皮",
                &[
                    control!(retouch_textured, "质感磨皮", ["textured"]),
                    control!(retouch_neutral_gray, "中性灰磨皮", ["neutral_gray"]),
                ],
            ),
            (
                "皮肤颜色",
                &[control!(
                    retouch_face_skin_unify,
                    "肤色统一",
                    ["face_skin_unify"]
                )],
            ),
        ],
    },
    Section {
        title: "面部重塑",
        extra_reset: &[],
        groups: &[(
            "脸型",
            &[control!(face_slim, "瘦脸", [], min: -100., children: &[
                control!(face_slim_left, "瘦脸-左", [], min: -100.),
                control!(face_slim_right, "瘦脸-右", [], min: -100.),
            ])],
        )],
    },
    Section {
        title: "眼睛增强",
        extra_reset: &[],
        groups: &[("", &[control!(retouch_eye_hxs, "祛红血丝", ["eye_hxs"])])],
    },
    Section {
        title: "头发调整",
        extra_reset: &[],
        groups: &[("发缝与碎发", &[control!(retouch_qsf, "去碎发", ["qsf"])])],
    },
];

impl Section {
    fn fields(&self) -> impl Iterator<Item = &'static Control> {
        self.groups
            .iter()
            .flat_map(|(_, controls)| *controls)
            .flat_map(|c| std::iter::once(c).chain(c.children))
            .chain(self.extra_reset)
    }
}

fn dependencies(c: &'static Control) -> impl Iterator<Item = Effect> {
    c.models.iter().map(|key| Effect {
        key,
        label: c.label,
    })
}

pub fn effects() -> impl Iterator<Item = Effect> {
    SECTIONS
        .iter()
        .flat_map(Section::fields)
        .flat_map(dependencies)
}

pub fn active_models(params: &AdjustParams) -> impl Iterator<Item = Effect> + '_ {
    SECTIONS
        .iter()
        .flat_map(Section::fields)
        .filter(|c| !c.models.is_empty() && (c.value)(params) > 0.)
        .flat_map(dependencies)
}

pub fn is_active(params: &AdjustParams) -> bool {
    params.face_slim != 0.
        || params.face_slim_left != 0.
        || params.face_slim_right != 0.
        || params.blemish > 0.
        || active_models(params).next().is_some()
}
