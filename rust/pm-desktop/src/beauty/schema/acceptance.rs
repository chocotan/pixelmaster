//! Exercise the registered controls using the actual slider widget and edit bindings.
use super::*;
use egui::{pos2, vec2, Event, PointerButton, RawInput, Rect};
use serde_json::json;

fn exercise_slider(c: &Control) {
    let ctx = egui::Context::default();
    crate::icons::install(&ctx);
    let default = c.default_value();
    let mut amount = default;
    let mut bar = Rect::NOTHING;
    let _ = ctx.run(
        RawInput {
            screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(320., 200.))),
            time: Some(0.0),
            ..Default::default()
        },
        |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                let id = ui.make_persistent_id(c.label).with("bar");
                crate::adjust::beauty_slider(
                    ui,
                    c.label,
                    &mut amount,
                    c.min..=c.max,
                    default,
                    false,
                    None,
                );
                bar = ctx.read_response(id).unwrap().rect.shrink2(vec2(5., 0.));
            });
        },
    );
    let start = bar.left() + bar.width() * (default - c.min) / (c.max - c.min);
    let end = if start > bar.center().x {
        bar.left() + 16.
    } else {
        bar.right() - 16.
    };
    let mut time = 0.;
    let mut frame = |x: f32, button: Option<bool>, dt: f64| {
        time += dt;
        let pos = pos2(x, bar.center().y);
        let mut events = vec![Event::PointerMoved(pos)];
        if let Some(pressed) = button {
            events.push(Event::PointerButton {
                pos,
                pressed,
                button: PointerButton::Primary,
                modifiers: Default::default(),
            });
        }
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(pos2(0., 0.), vec2(320., 200.))),
            time: Some(time),
            events,
            ..Default::default()
        };
        let _ = ctx.run(input, |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                crate::adjust::beauty_slider(
                    ui,
                    c.label,
                    &mut amount,
                    c.min..=c.max,
                    default,
                    false,
                    None,
                );
            });
        });
        amount
    };
    frame(start, None, 0.01);
    frame(start, Some(true), 0.01);
    let mid = frame((start + end) * 0.5, None, 0.08);
    let moved = frame(end, None, 0.08);
    frame(end, Some(false), 0.08);
    assert!(
        (mid - default) * (moved - mid) > 0.,
        "{} drag: {mid} -> {moved}",
        c.key
    );
    // First click away from thumb must not cause an intermediate edit.
    let rail = bar.center().x;
    frame(rail, Some(true), 0.8);
    assert_eq!(
        frame(rail, Some(false), 0.02),
        moved,
        "{} first click",
        c.key
    );
    frame(rail, Some(true), 0.06);
    assert_eq!(frame(rail, Some(false), 0.02), default, "{} reset", c.key);
}

#[test]
fn portrait_controls_drag_reset_and_recipe_round_trip() {
    let mut inventory = Vec::new();
    let mut problems = Vec::new();
    let mut sliders = 0;
    let mut visit = |section: &str, parent: Option<&Control>, c: &Control| {
        let default = c.default_value();
        let kind = match c.kind {
            Kind::Slider => "slider",
            Kind::Switch => "switch",
            Kind::Choice(_) => "choice",
            Kind::PresetGrid { .. } => "preset",
            Kind::HairColor => "hair",
            Kind::SkinPicker => "skin",
            Kind::MakeupV2(_) => "makeup",
        };
        let mut key = None;
        if matches!(c.kind, Kind::Slider) {
            sliders += 1;
            assert!(
                c.min < c.max && (c.min..=c.max).contains(&default),
                "{}",
                c.key
            );
            exercise_slider(c);
            // Split, texture, and modifier controls have additional activation requirements.
            if c.absolute.is_none() && c.texture_channel.is_none() {
                let mut p = AdjustParams::default();
                let before = serde_json::to_value(&p).unwrap();
                let changed = if c.max == (c.value)(&p) { c.min } else { c.max };
                *(c.field)(&mut p) = changed;
                let after = serde_json::to_value(&p).unwrap();
                key = after
                    .as_object()
                    .unwrap()
                    .iter()
                    .find(|(k, v)| before.get(k) != Some(*v))
                    .map(|(k, _)| k.to_owned());
                let mut decoded: AdjustParams = serde_json::from_value(after).unwrap();
                if key.is_none() || *(c.field)(&mut decoded) != changed {
                    problems.push(format!("{} serialization", c.key));
                }
                c.reset(&mut decoded);
                if *(c.field)(&mut decoded) != default {
                    problems.push(format!("{} reset", c.key));
                }
            }
        }
        let (disabled, cases) = scenarios::scenarios(c, parent);
        inventory.push(json!({
            "disabled":disabled, "cases":cases,
            "section":section, "label":c.label, "field":c.key, "recipe":key, "kind":kind,
            "parent":parent.map(|p| p.key), "modifier":c.modifier_only,
            "min":c.min,"max":c.max,"default":default,"models":c.models,
            "negative_models":c.neg_models, "paired":c.absolute.is_some(),
        }));
    };
    // Exclude extra_reset entries, which are not displayed in the UI.
    let mut group = |section: &str, controls: &[Control]| {
        for control in controls {
            visit(section, None, control);
            for child in control.children {
                visit(section, Some(control), child);
            }
        }
    };
    for section in SECTIONS_TOP.iter().chain(SECTIONS_BOTTOM) {
        for (_, controls) in section.groups {
            group(section.title, controls);
        }
    }
    for tab in FACE_RESHAPE_TABS {
        group(tab.label, tab.controls);
    }
    group("对称", std::slice::from_ref(&SYMMETRY_CONTROL));
    assert!(sliders > 0);
    inventory.extend(scenarios::presets());
    if let Some(path) = std::env::var_os("PM_QA_CONTROL_LIST") {
        std::fs::write(path, serde_json::to_vec_pretty(&inventory).unwrap()).unwrap();
    }
    assert!(problems.is_empty(), "{problems:?}");
}
