//! Declarative portrait schema matching Electron's top-to-bottom beauty sections.
use super::presets::{apply_hair_color_preset, SwatchPreset};
use pm_engine::AdjustParams;
use pm_render_contract::makeup_presets::{
    LayerChoice, LipChoice, LipFinish, LipShade, MakeupPresetsV2, OverrideState, ThemeChoice,
};

pub(super) fn skin_picker_rgb_modified(p: &AdjustParams) -> bool {
    let defaults = AdjustParams::defaults();
    (p.skin_picker_r - defaults.skin_picker_r).abs() > 0.5
        || (p.skin_picker_g - defaults.skin_picker_g).abs() > 0.5
        || (p.skin_picker_b - defaults.skin_picker_b).abs() > 0.5
}

pub(super) fn reset_skin_picker_rgb(p: &mut AdjustParams) {
    let defaults = AdjustParams::defaults();
    p.skin_picker_r = defaults.skin_picker_r;
    p.skin_picker_g = defaults.skin_picker_g;
    p.skin_picker_b = defaults.skin_picker_b;
}

/// Reference v2 catalog key maps matching `pm_sdk::overlays::makeup`.
pub(crate) const MAKEUP_V2_THEME_IDS: [u8; 7] = [1, 2, 4, 13, 6, 12, 24];
pub(crate) const MAKEUP_V2_CONTACT_IDS: [u8; 8] = [1, 3, 2, 5, 6, 7, 8, 4];
pub(crate) const MAKEUP_V2_BLUSH_IDS: [u8; 7] = [10, 8, 5, 6, 3, 7, 9];
pub(crate) const MAKEUP_V2_LEGACY_LIP_IDS: [u8; 10] = [9, 5, 12, 10, 6, 8, 11, 13, 1, 2];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MakeupLayerKind {
    Theme,
    Contact,
    Blush,
    Lip,
}

pub(crate) fn clear_legacy_makeup(p: &mut AdjustParams) {
    p.makeup_theme = 0.;
    p.makeup_theme_amount = 0.;
    p.makeup_lip_color = 0.;
    p.makeup_lip_amount = 0.;
    p.makeup_blush_color = 0.;
    p.makeup_blush_amount = 0.;
    p.makeup_contact_preset = 0.;
    p.makeup_contact_amount = 0.;
}

pub(crate) fn effective_makeup_v2(p: &AdjustParams) -> MakeupPresetsV2 {
    if let Some(v2) = p.makeup_presets {
        return v2;
    }
    let theme = match p.makeup_theme.round() as usize {
        id @ 1..=7 if p.makeup_theme_amount > 0. => OverrideState::Preset(ThemeChoice {
            id: MAKEUP_V2_THEME_IDS[id - 1],
            degree: p.makeup_theme_amount.clamp(0., 100.),
        }),
        _ => OverrideState::Unset,
    };
    let contact = match p.makeup_contact_preset.round() as usize {
        0 => OverrideState::Unset,
        _ if p.makeup_contact_amount <= 0. => OverrideState::None,
        id @ 1..=8 => OverrideState::Preset(LayerChoice {
            id: MAKEUP_V2_CONTACT_IDS[id - 1],
            degree: p.makeup_contact_amount.clamp(0., 100.),
            filter_type: None,
        }),
        _ => OverrideState::Unset,
    };
    let blush = match p.makeup_blush_color.round() as usize {
        0 => OverrideState::Unset,
        _ if p.makeup_blush_amount <= 0. => OverrideState::None,
        8 => OverrideState::Preset(LayerChoice {
            id: 5,
            degree: p.makeup_blush_amount.clamp(0., 100.),
            filter_type: None,
        }),
        id @ 1..=7 => OverrideState::Preset(LayerChoice {
            id: MAKEUP_V2_BLUSH_IDS[id - 1],
            degree: p.makeup_blush_amount.clamp(0., 100.),
            filter_type: None,
        }),
        _ => OverrideState::Unset,
    };
    let lip = match p.makeup_lip_color.round() as usize {
        0 => OverrideState::Unset,
        _ if p.makeup_lip_amount <= 0. => OverrideState::None,
        id @ 1..=10 => LipShade::try_from(MAKEUP_V2_LEGACY_LIP_IDS[id - 1]).map_or(
            OverrideState::Unset,
            |shade| {
                OverrideState::Preset(LipChoice {
                    shade,
                    finish: LipFinish::Satin,
                    degree: p.makeup_lip_amount.clamp(0., 100.),
                    filter_type: None,
                })
            },
        ),
        _ => OverrideState::Unset,
    };
    normalize_makeup_v2(MakeupPresetsV2 {
        catalog_version: 2,
        theme,
        blush,
        contact,
        lip,
    })
    .unwrap_or_default()
}

pub(crate) fn normalize_makeup_v2(mut v2: MakeupPresetsV2) -> Option<MakeupPresetsV2> {
    v2.catalog_version = 2;
    if matches!(v2.theme, OverrideState::None) {
        v2.theme = OverrideState::Unset;
    }
    if !matches!(v2.theme, OverrideState::Preset(_)) {
        if matches!(v2.contact, OverrideState::None) {
            v2.contact = OverrideState::Unset;
        }
        if matches!(v2.blush, OverrideState::None) {
            v2.blush = OverrideState::Unset;
        }
        if matches!(v2.lip, OverrideState::None) {
            v2.lip = OverrideState::Unset;
        }
    }
    if v2.theme.is_unset() && v2.contact.is_unset() && v2.blush.is_unset() && v2.lip.is_unset() {
        None
    } else {
        Some(v2)
    }
}

/// Apply an edit in `MakeupPresetsV2` form while unconditionally clearing legacy makeup scalars
/// so `pm_sdk::overlays::resolve_makeup` can never see a v1/v2 conflict.
pub(crate) fn mutate_makeup_v2(
    p: &mut AdjustParams,
    edit: impl FnOnce(&mut MakeupPresetsV2),
) {
    let mut v2 = effective_makeup_v2(p);
    edit(&mut v2);
    clear_legacy_makeup(p);
    p.makeup_presets = normalize_makeup_v2(v2);
}

pub(crate) fn reset_makeup_layer(p: &mut AdjustParams, layer: MakeupLayerKind) {
    if p.makeup_presets.is_some() {
        mutate_makeup_v2(p, |v2| match layer {
            MakeupLayerKind::Theme => v2.theme = OverrideState::Unset,
            MakeupLayerKind::Contact => v2.contact = OverrideState::Unset,
            MakeupLayerKind::Blush => v2.blush = OverrideState::Unset,
            MakeupLayerKind::Lip => v2.lip = OverrideState::Unset,
        });
    } else {
        match layer {
            MakeupLayerKind::Theme => {
                p.makeup_theme = 0.;
                p.makeup_theme_amount = 0.;
            }
            MakeupLayerKind::Contact => {
                p.makeup_contact_preset = 0.;
                p.makeup_contact_amount = 0.;
            }
            MakeupLayerKind::Blush => {
                p.makeup_blush_color = 0.;
                p.makeup_blush_amount = 0.;
            }
            MakeupLayerKind::Lip => {
                p.makeup_lip_color = 0.;
                p.makeup_lip_amount = 0.;
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Requirement {
    None,
    Face,
}

#[derive(Clone, Copy)]
pub(crate) enum Kind {
    Slider,
    Switch,
    Choice(&'static [(u8, &'static str)]),
    PresetGrid {
        presets: &'static [SwatchPreset],
        amount_field: fn(&mut AdjustParams) -> &mut f32,
        default_amount: f32,
        columns: usize,
        children_when_selected: bool,
    },
    HairColor,
    SkinPicker,
    MakeupV2(MakeupLayerKind),
}

mod bilateral;
pub(crate) use bilateral::{BilateralPair, PairRole};

/// A linked parent is active only when it produces a nonzero effective gain.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Linkage {
    Independent,
    Chin,
    Beard,
    Stereo,
    HairRemove,
    HairSmooth,
}

pub(crate) struct Control {
    /// Stable binding ID, distinct from translated or repeated display labels.
    pub key: &'static str,
    pub label: &'static str,
    pub texture_channel: Option<u8>,
    pub absolute: Option<AbsolutePair>,
    pub pair_role: PairRole,
    pub linkage: Linkage,
    pub value: fn(&AdjustParams) -> f32,
    pub field: fn(&mut AdjustParams) -> &mut f32,
    pub kind: Kind,
    pub models: &'static [&'static str],
    pub neg_models: &'static [&'static str],
    pub fallback_gpu: bool,
    pub inherit_parent_models: bool,
    pub modifier_only: bool,
    pub requirement: Requirement,
    pub children: &'static [Control],
    pub min: f32,
    pub max: f32,
    pub colors: &'static [u32],
    pub hint: Option<&'static str>,
    pub param_unavailable: Option<fn(&super::availability::Checks, &AdjustParams) -> Option<String>>,
}

#[derive(Clone, Copy)]
pub(crate) struct AbsolutePair {
    pub labels: [&'static str; 2],
    pub values: fn(&AdjustParams) -> [f32; 2],
    pub write: fn(&mut AdjustParams, Option<[f32; 2]>),
    pub present: fn(&AdjustParams) -> bool,
}

impl Control {
    pub(crate) fn default_value(&self) -> f32 {
        (self.value)(AdjustParams::defaults())
    }

    pub(super) fn linked_active(&self, p: &AdjustParams) -> Option<bool> {
        Some(match self.linkage {
            Linkage::Independent => return None,
            Linkage::Chin => p.chin_degrees() != [0.; 2],
            Linkage::Beard => p.beard_degrees() != [0.; 2],
            Linkage::Stereo => p.stereo_degrees() != [0.; 2],
            Linkage::HairRemove => p.hair_remove_degrees() != [0.; 2],
            Linkage::HairSmooth => p.hair_smooth_degree() > 0.0,
        })
    }

    pub(crate) fn is_modified(&self, p: &AdjustParams) -> bool {
        if let Some(modified) = self.pair_modified(p) {
            return modified;
        }
        if let Some(bit) = self.texture_channel {
            if p.active_face >= 0. {
                return p.skin_texture_edit().is_some_and(|e| e.mask & bit != 0);
            }
            return (self.value)(p) != self.default_value();
        }
        if matches!(self.kind, Kind::HairColor) {
            return p.hair_color_catalog != 1 || p.hair_color_preset != 0.;
        }
        if matches!(self.kind, Kind::SkinPicker) {
            return (p.skin_picker_amount - self.default_value()).abs() > 0.01
                || skin_picker_rgb_modified(p);
        }
        if let Kind::MakeupV2(layer) = self.kind {
            return if let Some(v2) = p.makeup_presets {
                match layer {
                    MakeupLayerKind::Theme => !v2.theme.is_unset(),
                    MakeupLayerKind::Contact => !v2.contact.is_unset(),
                    MakeupLayerKind::Blush => !v2.blush.is_unset(),
                    MakeupLayerKind::Lip => !v2.lip.is_unset(),
                }
            } else {
                match layer {
                    MakeupLayerKind::Theme => {
                        p.makeup_theme.abs() > 0.01 || p.makeup_theme_amount.abs() > 0.01
                    }
                    MakeupLayerKind::Contact => {
                        p.makeup_contact_preset.abs() > 0.01
                            || p.makeup_contact_amount.abs() > 0.01
                    }
                    MakeupLayerKind::Blush => {
                        p.makeup_blush_color.abs() > 0.01 || p.makeup_blush_amount.abs() > 0.01
                    }
                    MakeupLayerKind::Lip => {
                        p.makeup_lip_color.abs() > 0.01 || p.makeup_lip_amount.abs() > 0.01
                    }
                }
            };
        }
        ((self.value)(p) - self.default_value()).abs() > 0.01
    }

    /// True iff this control actually affects output pixels and requires portrait analysis.
    pub(crate) fn is_effectively_active(&self, p: &AdjustParams) -> bool {
        if let Some(pair) = self.bilateral_pair(p) {
            return !self.modifier_only && pair.sides().iter().any(|v| v.abs() > 0.01);
        }
        if self.pair_role == PairRole::Member {
            return false;
        }
        if self.texture_channel.is_some() {
            let global = p.skin_texture_values();
            return global != Default::default() || p.skin_texture_overrides.iter().flatten()
                .any(|edit| edit.resolve(global) != Default::default());
        }
        if let Some(active) = self.linked_active(p) {
            return active;
        }
        if self.modifier_only {
            return false;
        }
        match self.kind {
            Kind::HairColor => p.hair_color_preset > 0. && p.hair_color_amount > 0.,
            Kind::SkinPicker => p.skin_picker_amount > 0.1,
            Kind::MakeupV2(layer) => {
                if let Some(v2) = p.makeup_presets {
                    match layer {
                        MakeupLayerKind::Theme => {
                            matches!(v2.theme, OverrideState::Preset(t) if t.degree > 0.1)
                        }
                        MakeupLayerKind::Contact => {
                            matches!(v2.contact, OverrideState::Preset(c) if c.degree > 0.1)
                        }
                        MakeupLayerKind::Blush => {
                            matches!(v2.blush, OverrideState::Preset(c) if c.degree > 0.1)
                        }
                        MakeupLayerKind::Lip => {
                            matches!(v2.lip, OverrideState::Preset(c) if c.degree > 0.1)
                        }
                    }
                } else {
                    match layer {
                        MakeupLayerKind::Theme => {
                            p.makeup_theme.round() >= 1. && p.makeup_theme_amount > 0.1
                        }
                        MakeupLayerKind::Contact => {
                            p.makeup_contact_preset.round() >= 1. && p.makeup_contact_amount > 0.1
                        }
                        MakeupLayerKind::Blush => {
                            p.makeup_blush_color.round() >= 1. && p.makeup_blush_amount > 0.1
                        }
                        MakeupLayerKind::Lip => {
                            p.makeup_lip_color.round() >= 1. && p.makeup_lip_amount > 0.1
                        }
                    }
                }
            }
            Kind::PresetGrid {
                children_when_selected,
                ..
            } => {
                if (self.value)(p).round() < 1.0 {
                    return false;
                }
                if children_when_selected {
                    p.eyelight_params().is_ok_and(|params| params.active())
                } else {
                    // Preset + paired degree slider (skin tone, makeup theme/lip/blush/contact)
                    let mut tmp = *p;
                    let amount = match self.kind {
                        Kind::PresetGrid { amount_field, .. } => *amount_field(&mut tmp),
                        _ => 0.0,
                    };
                    amount > 0.1
                }
            }
            Kind::Switch => (self.value)(p) > 0.5,
            Kind::Choice(_) | Kind::Slider => ((self.value)(p) - self.default_value()).abs() > 0.01,
        }
    }

    pub(crate) fn reset(&self, p: &mut AdjustParams) {
        if self.reset_pair(p) {
            return;
        }
        if let Some(bit) = self.texture_channel {
            p.set_skin_texture_channels(bit, None);
            return;
        }
        if matches!(self.kind, Kind::HairColor) {
            apply_hair_color_preset(p, 0);
            return;
        }
        if matches!(self.kind, Kind::SkinPicker) {
            p.skin_picker_amount = self.default_value();
            reset_skin_picker_rgb(p);
            return;
        }
        if let Kind::MakeupV2(layer) = self.kind {
            reset_makeup_layer(p, layer);
            return;
        }
        *(self.field)(p) = self.default_value();
    }
}

pub(crate) struct Section {
    pub title: &'static str,
    pub default_open: bool,
    pub groups: &'static [(&'static str, &'static [Control])],
    pub extra_reset: &'static [Control],
}

impl Section {
    pub(crate) fn fields(&self) -> impl Iterator<Item = &'static Control> {
        self.groups
            .iter()
            .flat_map(|(_, controls)| *controls)
            .flat_map(|c| std::iter::once(c).chain(c.children))
            .chain(self.extra_reset)
    }
}

pub(crate) struct FaceReshapeTab {
    pub label: &'static str,
    pub controls: &'static [Control],
}

macro_rules! control {
    ($field:ident, $label:literal, [$($key:literal),*] $(, $attr:ident: $value:expr)* $(,)?) => {
        crate::beauty::schema::Control {
            $($attr: $value,)*
            ..crate::beauty::schema::Control {
                key: stringify!($field),
                label: $label,
                texture_channel: None,
                absolute: None,
                pair_role: crate::beauty::schema::PairRole::Single,
                linkage: crate::beauty::schema::Linkage::Independent,
                value: |p| p.$field,
                field: |p| &mut p.$field,
                kind: crate::beauty::schema::Kind::Slider,
                models: &[$($key),*],
                neg_models: &[],
                fallback_gpu: false,
                inherit_parent_models: true,
                modifier_only: false,
                requirement: crate::beauty::schema::Requirement::None,
                children: &[],
                min: 0.,
                max: 100.,
                colors: &[],
                hint: None,
                param_unavailable: None,
            }
        }
    };
}

macro_rules! face_slider {
    ($field:ident, $label:literal $(, $attr:ident: $value:expr)* $(,)?) => {
        control!(
            $field,
            $label,
            [],
            requirement: crate::beauty::schema::Requirement::Face,
            min: -100.
            $(, $attr: $value)*
        )
    };
}

macro_rules! face_absolute {
    ($field:ident, $label:literal, $left:ident, $right:ident) => {
        face_slider!($field, $label, absolute: Some(crate::beauty::schema::AbsolutePair {
            labels: ["左", "右"],
            values: |p| [p.$left.unwrap_or(p.$field), p.$right.unwrap_or(p.$field)],
            present: |p| p.$left.is_some() || p.$right.is_some(),
            write: |p, pair| {
                p.$field = 0.;
                p.$left = pair.map(|v| v[0]);
                p.$right = pair.map(|v| v[1]);
                p.reshape_sides_version = None;
                p.reshape_sides_version = p.has_reshape_sides().then_some(1);
            },
        }))
    };
}

macro_rules! face_split {
    ($field:ident, $label:literal, $left:ident, $left_label:literal, $right:ident, $right_label:literal $(, $attr:ident: $value:expr)* $(,)?) => {
        control!(
            $field,
            $label,
            [],
            requirement: crate::beauty::schema::Requirement::Face,
            min: -100.,
            pair_role: crate::beauty::schema::PairRole::SignedOffset,
            children: &[
                face_slider!($left, $left_label, pair_role: crate::beauty::schema::PairRole::Member),
                face_slider!($right, $right_label, pair_role: crate::beauty::schema::PairRole::Member),
            ]
            $(, $attr: $value)*
        )
    };
}

/// Face slimming offers 0..100 while retaining signed legacy recipe values.
macro_rules! face_split_unipolar {
    ($field:ident, $label:literal, $left:ident, $left_label:literal, $right:ident, $right_label:literal $(, $attr:ident: $value:expr)* $(,)?) => {
        control!(
            $field,
            $label,
            [],
            requirement: crate::beauty::schema::Requirement::Face,
            pair_role: crate::beauty::schema::PairRole::SignedOffset,
            children: &[
                control!($left, $left_label, [], requirement: crate::beauty::schema::Requirement::Face,
                    pair_role: crate::beauty::schema::PairRole::Member),
                control!($right, $right_label, [], requirement: crate::beauty::schema::Requirement::Face,
                    pair_role: crate::beauty::schema::PairRole::Member),
            ]
            $(, $attr: $value)*
        )
    };
}

macro_rules! preset_grid {
    ($field:ident, $label:literal, $presets:expr, $amount:ident, $default_amount:expr, $columns:expr, $max:expr) => {
        control!(
            $field,
            $label,
            [],
            kind: crate::beauty::schema::Kind::PresetGrid {
                presets: $presets,
                amount_field: |p| &mut p.$amount,
                default_amount: $default_amount,
                columns: $columns,
                children_when_selected: false,
            },
            max: $max
        )
    };
}

mod face_reshape;
mod makeup_body;
mod skin_blemish;

pub(crate) use face_reshape::{FACE_RESHAPE_TABS, SYMMETRY_CONTROL};

pub(super) const NEUTRAL_GRAY_GROUP: &str = "中性灰磨皮";

pub(crate) const SECTIONS_TOP: &[Section] = &[
    skin_blemish::BLEMISH_SECTION,
    skin_blemish::SKIN_SECTION,
];

pub(crate) const SECTIONS_BOTTOM: &[Section] = &[
    makeup_body::EXPRESSION_SECTION,
    makeup_body::TEETH_SECTION,
    makeup_body::EYES_SECTION,
    makeup_body::MAKEUP_SECTION,
    makeup_body::HAIR_SECTION,
    makeup_body::HANDS_SECTION,
    makeup_body::FEET_SECTION,
    makeup_body::BODY_SECTION,
    makeup_body::CLOTHES_SECTION,
];

pub(crate) fn face_reshape_fields() -> impl Iterator<Item = &'static Control> {
    FACE_RESHAPE_TABS
        .iter()
        .flat_map(|tab| tab.controls.iter())
        .flat_map(|c| std::iter::once(c).chain(c.children))
        .chain(std::iter::once(&SYMMETRY_CONTROL))
}

pub(crate) fn all_controls() -> impl Iterator<Item = &'static Control> {
    SECTIONS_TOP
        .iter()
        .flat_map(Section::fields)
        .chain(face_reshape_fields())
        .chain(SECTIONS_BOTTOM.iter().flat_map(Section::fields))
}

#[cfg(test)]
mod acceptance;
#[cfg(test)]
mod scenarios;
