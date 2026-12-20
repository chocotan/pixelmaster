//! Declarative portrait schema matching Electron's top-to-bottom beauty sections.
use super::presets::{apply_hair_color_preset, SwatchPreset};
use pm_engine::AdjustParams;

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
}

pub(crate) struct Control {
    pub label: &'static str,
    pub texture_channel: Option<u8>,
    pub absolute: Option<AbsolutePair>,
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
    pub default: f32,
    pub min: f32,
    pub max: f32,
    pub colors: &'static [u32],
    pub hint: Option<&'static str>,
    pub param_unavailable: Option<fn(&super::availability::Checks, &AdjustParams) -> Option<String>>,
}

#[derive(Clone, Copy)]
pub(crate) struct AbsolutePair {
    pub values: fn(&AdjustParams) -> [f32; 2],
    pub write: fn(&mut AdjustParams, Option<[f32; 2]>),
    pub present: fn(&AdjustParams) -> bool,
}

impl Control {
    pub(crate) fn is_modified(&self, p: &AdjustParams) -> bool {
        if let Some(pair) = self.absolute {
            return (pair.present)(p) || (self.value)(p) != 0.;
        }
        if let Some(bit) = self.texture_channel {
            if p.active_face >= 0. {
                return p.skin_texture_edit().is_some_and(|e| e.mask & bit != 0);
            }
            return (self.value)(p) != self.default;
        }
        if matches!(self.kind, Kind::HairColor) {
            return p.hair_color_catalog != 1 || p.hair_color_preset != 0.;
        }
        if ((self.value)(p) - self.default).abs() > 0.01 {
            return true;
        }
        if matches!(self.kind, Kind::SkinPicker) {
            return (p.skin_picker_r - 226.).abs() > 0.5
                || (p.skin_picker_g - 184.).abs() > 0.5
                || (p.skin_picker_b - 162.).abs() > 0.5;
        }
        false
    }

    /// True iff this control actually affects output pixels and requires portrait analysis.
    pub(crate) fn is_effectively_active(&self, p: &AdjustParams) -> bool {
        if let Some(pair) = self.absolute {
            return (pair.values)(p).iter().any(|v| v.abs() > 0.01);
        }
        if self.texture_channel.is_some() {
            let global = p.skin_texture_values();
            return global != Default::default() || p.skin_texture_overrides.iter().flatten()
                .any(|edit| edit.resolve(global) != Default::default());
        }
        if self.modifier_only {
            return false;
        }
        match self.kind {
            Kind::HairColor => p.hair_color_preset > 0. && p.hair_color_amount > 0.,
            Kind::SkinPicker => (self.value)(p) > 0.1,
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
            Kind::Choice(_) | Kind::Slider => ((self.value)(p) - self.default).abs() > 0.01,
        }
    }

    pub(crate) fn reset(&self, p: &mut AdjustParams) {
        if let Some(pair) = self.absolute {
            (pair.write)(p, None);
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
        *(self.field)(p) = self.default;
        if matches!(self.kind, Kind::SkinPicker) {
            p.skin_picker_r = 226.;
            p.skin_picker_g = 184.;
            p.skin_picker_b = 162.;
        }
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
                label: $label,
                texture_channel: None,
                absolute: None,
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
                default: 0.,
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
            children: &[
                face_slider!($left, $left_label),
                face_slider!($right, $right_label),
            ]
            $(, $attr: $value)*
        )
    };
}

/// Unipolar `0..100` split slider (main drives both sides, left/right add per side), matching the
/// original `LeftFaceLift 8025` / `RightFaceLift 8026` contract.
macro_rules! face_split_unipolar {
    ($field:ident, $label:literal, $left:ident, $left_label:literal, $right:ident, $right_label:literal $(, $attr:ident: $value:expr)* $(,)?) => {
        control!(
            $field,
            $label,
            [],
            requirement: crate::beauty::schema::Requirement::Face,
            children: &[
                control!($left, $left_label, [], requirement: crate::beauty::schema::Requirement::Face),
                control!($right, $right_label, [], requirement: crate::beauty::schema::Requirement::Face),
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
