//! Compile field bindings into portable before/after SDK parameter patches.
//! The consumer does not need to guess serde spellings or the state of parent sliders.
use super::*;
use crate::beauty::availability::Checks;
use crate::beauty::presets::{apply_facial_preset, FACIAL_PRESETS};
use crate::models::Availability;
use pm_render_contract::{makeup_presets::FilterId, FaceEdit, SkinTexturePreset};
use serde_json::{json, Value};

fn patch(p: &AdjustParams) -> Value {
    let mut updated = json!(p);
    let defaults = json!(AdjustParams::default());
    updated
        .as_object_mut()
        .unwrap()
        .retain(|key, value| defaults.get(key) != Some(value));
    let mut recipe = pm_sdk::Recipe::default();
    recipe.params = serde_json::from_value(updated.clone()).unwrap();
    recipe
        .validate()
        .unwrap_or_else(|e| panic!("bad QA recipe {updated}: {e:#}"));
    assert_eq!(recipe.params, *p, "patch did not survive serde: {updated}");
    updated
}

fn initial(c: &Control, parent: Option<&Control>) -> AdjustParams {
    let mut p = AdjustParams::default();
    if let Some(parent) = parent {
        if c.modifier_only
            || matches!(
                c.key,
                "retouch_teeth_edge"
                    | "eye_makeup_sat"
                    | "eye_makeup_luma"
                    | "eye_makeup_stereo"
                    | "lip_sat"
                    | "lip_luma"
                    | "lip_stereo"
            )
        {
            *(parent.field)(&mut p) = match parent.key {
                "eyelight_preset" => 4.,
                "long_legs" => 50.,
                "lip_enhance" | "eye_makeup_enhance" => 55.,
                _ => parent.max,
            };
        }
        if parent.key == "eyelight_preset" && c.key != "eyelight_amount" {
            p.eyelight_amount = 95.;
        }
    }
    match c.key {
        "skin_tone_preset_amount" => p.skin_tone_preset = 5.,
        "hair_color_amount" => {
            apply_hair_color_preset(&mut p, 7);
            p.hair_color_amount = 0.;
        }
        "retouch_beard_protect" => p.retouch_beard = 100.,
        "makeup_protect" => p.retouch_blemish = 100.,
        "body_slim_inc" => p.body_slim = 100.,
        "body_bg_protect" | "pregnant_protect" => p.body_slim = 90.,
        _ => {}
    }
    p
}

pub(super) fn scenarios(c: &Control, parent: Option<&Control>) -> (Option<String>, Vec<Value>) {
    let base = initial(c, parent);
    if let Some(unavailable) = c.param_unavailable {
        // Only query parameter prerequisites here. The actual model manifest is
        // independently validated by the package and the runtime.
        let checks = Checks::Ready(
            all_controls()
                .flat_map(|c| c.models.iter().chain(c.neg_models))
                .map(|key| (*key, Availability::Available))
                .collect(),
        );
        if let Some(reason) = unavailable(&checks, &base) {
            return (Some(reason), vec![]);
        }
    }
    let before = patch(&base);
    let mut cases = Vec::new();
    let mut add = |variant: String, changed: AdjustParams| {
        let after = patch(&changed);
        assert_ne!(
            before, after,
            "no serialized effect for {}: {}",
            c.key, variant
        );
        // Auto may validly choose the same eye. Compare manual choices
        // against each other while holding aperture correction constant.
        let reference = if c.key == "eye_sym_ref" {
            let mut opposite = base;
            opposite.eye_sym_ref = 3. - changed.eye_sym_ref;
            patch(&opposite)
        } else {
            before.clone()
        };
        cases.push(json!({"variant":variant,"base":reference,"on":after}));
    };
    match c.kind {
        Kind::Slider | Kind::Switch => {
            for value in [c.min, c.max].into_iter().filter(|v| *v != c.default) {
                if let Some(pair) = c.absolute {
                    for (name, values) in [
                        ("both", [value, value]),
                        ("first", [value, 0.]),
                        ("second", [0., value]),
                    ] {
                        let mut p = base;
                        (pair.write)(&mut p, Some(values));
                        assert_eq!((pair.values)(&p), values);
                        add(format!("{name}_{value}"), p);
                    }
                } else {
                    let mut p = base;
                    if let Some(bit) = c.texture_channel {
                        let mut values = p.selected_skin_texture();
                        match bit {
                            FaceEdit::GLOSS => values.gloss = value,
                            FaceEdit::TEXTURE => values.texture = value,
                            _ => values.clarity = value,
                        }
                        p.set_skin_texture_channels(bit, Some(values));
                    } else {
                        *(c.field)(&mut p) = value;
                    }
                    add(value.to_string(), p);
                }
            }
        }
        Kind::Choice(values) => {
            for &(id, _) in values {
                if f32::from(id) != c.default {
                    let mut p = base;
                    *(c.field)(&mut p) = id as f32;
                    add(id.to_string(), p);
                }
            }
        }
        Kind::PresetGrid {
            presets,
            amount_field,
            default_amount,
            ..
        } => {
            for choice in presets.iter().filter(|preset| preset.id != 0) {
                let mut p = base;
                *(c.field)(&mut p) = choice.id as f32;
                *amount_field(&mut p) = choice.default_amount.unwrap_or(default_amount);
                add(choice.id.to_string(), p);
            }
        }
        Kind::SkinPicker => {
            for (index, [r, g, b]) in [
                [243., 221., 209.],
                [239., 202., 192.],
                [226., 184., 162.],
                [222., 192., 158.],
            ]
            .into_iter()
            .enumerate()
            {
                let mut p = base;
                p.skin_picker_amount = 90.;
                [p.skin_picker_r, p.skin_picker_g, p.skin_picker_b] = [r, g, b];
                add(index.to_string(), p);
            }
        }
        Kind::HairColor => {
            for id in 1..=13 {
                let mut p = base;
                assert!(apply_hair_color_preset(&mut p, id));
                add(id.to_string(), p);
            }
        }
        Kind::MakeupV2(layer) => {
            let mut sample = |id: u8, finish: LipFinish, filter_type: Option<FilterId>| {
                let mut p = base;
                let degree = 65.;
                mutate_makeup_v2(&mut p, |v| match layer {
                    MakeupLayerKind::Theme => {
                        v.theme = OverrideState::Preset(ThemeChoice { id, degree })
                    }
                    MakeupLayerKind::Blush => {
                        v.blush = OverrideState::Preset(LayerChoice {
                            id,
                            degree,
                            filter_type,
                        })
                    }
                    MakeupLayerKind::Contact => {
                        v.contact = OverrideState::Preset(LayerChoice {
                            id,
                            degree,
                            filter_type,
                        })
                    }
                    MakeupLayerKind::Lip => {
                        v.lip = OverrideState::Preset(LipChoice {
                            shade: LipShade::try_from(id).unwrap(),
                            finish,
                            degree,
                            filter_type,
                        })
                    }
                });
                add(
                    format!(
                        "{id}_{}_{}",
                        finish as u8,
                        filter_type.map_or(0, FilterId::get)
                    ),
                    p,
                );
            };
            let ids: &[u8] = match layer {
                MakeupLayerKind::Theme => &MAKEUP_V2_THEME_IDS,
                MakeupLayerKind::Contact => &MAKEUP_V2_CONTACT_IDS,
                MakeupLayerKind::Blush => &MAKEUP_V2_BLUSH_IDS,
                MakeupLayerKind::Lip => &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
            };
            for &id in ids {
                sample(id, LipFinish::Satin, None);
            }
            if layer == MakeupLayerKind::Lip {
                for finish in [
                    LipFinish::Matte,
                    LipFinish::Creamy,
                    LipFinish::Glossy,
                    LipFinish::Shimmer,
                ] {
                    sample(3, finish, None);
                }
            }
            if layer != MakeupLayerKind::Theme {
                for code in (10..=23).chain([54]) {
                    sample(
                        ids[0],
                        LipFinish::Satin,
                        Some(FilterId::try_from(code).unwrap()),
                    );
                }
            }
        }
    }
    assert!(!cases.is_empty(), "no scenarios for {}", c.key);
    (None, cases)
}

pub(super) fn presets() -> Vec<Value> {
    let mut rows = Vec::new();
    for preset in FACIAL_PRESETS.iter().filter(|item| item.id > 0) {
        let mut p = AdjustParams::default();
        let mut half = AdjustParams::default();
        apply_facial_preset(&mut half, preset.id, 50.);
        apply_facial_preset(&mut p, preset.id, 100.);
        rows.push(
            json!({"variant":preset.id.to_string(),"label":preset.label,"base":{},"half":patch(&half),"on":patch(&p)}),
        );
    }
    let mut skin = Vec::new();
    for (key, preset) in [
        ("matte", SkinTexturePreset::Matte),
        ("satin", SkinTexturePreset::Satin),
        ("dewy", SkinTexturePreset::Dewy),
    ] {
        let mut p = AdjustParams::default();
        p.apply_skin_texture_preset(preset);
        skin.push(json!({"variant":key,"base":{},"on":patch(&p)}));
    }
    vec![
        json!({"section":"脸型","field":"facial_preset","label":"脸型预设","kind":"catalog","cases":rows}),
        json!({"section":"皮肤调整","field":"texture_preset","label":"皮肤质感预设","kind":"catalog","cases":skin}),
    ]
}
