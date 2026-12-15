//! The desktop's reviewed retouch subset. UI, restore, preparation and export share this list.
mod panel;

pub use panel::Panel;
use pm_engine::AdjustParams;

pub struct Effect {
    pub key: &'static str,
    pub label: &'static str,
    strength: fn(&AdjustParams) -> f32,
    slider: fn(&mut AdjustParams) -> &mut f32,
}

macro_rules! effect {
    ($key:literal, $label:literal, $field:ident) => {
        Effect {
            key: $key,
            label: $label,
            strength: |p| p.$field,
            slider: |p| &mut p.$field,
        }
    };
}

const GROUPS: &[(&str, &[Effect])] = &[
    (
        "皮肤祛瑕",
        &[effect!("blemish", "祛痘祛斑", retouch_blemish)],
    ),
    (
        "皮肤质感",
        &[
            effect!("textured", "质感磨皮", retouch_textured),
            effect!("neutral_gray", "中性灰磨皮", retouch_neutral_gray),
        ],
    ),
    (
        "肤色与油光",
        &[
            effect!("face_skin_unify", "肤色统一", retouch_face_skin_unify),
            effect!("qyg", "面部去油光", deoil),
        ],
    ),
    (
        "眼部与头发",
        &[
            effect!("hyq", "祛黑眼圈", dark_circle),
            effect!("qyd", "祛眼袋", retouch_qyd),
            effect!("eye_hxs", "祛眼红血丝", retouch_eye_hxs),
            effect!("qsf", "去碎发", retouch_qsf),
        ],
    ),
];

pub fn effects() -> impl Iterator<Item = &'static Effect> {
    GROUPS.iter().flat_map(|(_, effects)| *effects)
}

pub fn active_models(params: &AdjustParams) -> impl Iterator<Item = &'static Effect> + '_ {
    effects().filter(|effect| (effect.strength)(params) > 0.)
}

pub fn is_active(params: &AdjustParams) -> bool {
    // Protection is a modifier of Qyd, never an independent model request.
    active_models(params).next().is_some()
}
