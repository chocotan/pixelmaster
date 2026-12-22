//! Reusable beauty panel widgets: pills, chips, swatches, preset grids, skin picker, and controls.
use super::{
    availability::AvailabilityContext,
    presets::{apply_hair_color_preset, HAIR_COLOR_PRESETS, LEGACY_HAIR_COLOR_PRESETS},
    schema::{Control, Kind},
};
use crate::{adjust, icons, library::widgets::Palette};
use egui::{vec2, Align2, Color32, CursorIcon, FontId, Rect, Sense, Stroke, StrokeKind, Ui};
use pm_engine::AdjustParams;
use pm_render_contract::{FaceEdit, SkinTexturePreset};

pub(super) fn pill_visuals(
    palette: Palette,
    selected: bool,
    hovered: bool,
    enabled: bool,
) -> (Color32, Color32, Color32) {
    if selected {
        (palette.selected, palette.accent, palette.accent)
    } else if hovered && enabled {
        (palette.raised, palette.line, palette.text)
    } else if !enabled {
        (palette.inset, palette.line, palette.muted)
    } else {
        (palette.inset, palette.line, palette.secondary)
    }
}

fn hex_color(hex: u32) -> Color32 {
    Color32::from_rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

fn paint_pill(
    ui: &Ui,
    rect: Rect,
    palette: Palette,
    selected: bool,
    hovered: bool,
    id: egui::Id,
) -> Color32 {
    let enabled = ui.is_enabled();
    let (fill, border, fg) = pill_visuals(palette, selected, false, enabled);
    let (hot_fill, hot_border, hot_fg) = pill_visuals(palette, selected, true, enabled);
    let hover = crate::widgets::animate_bool(ui.ctx(), id.with("hover"), enabled && hovered, 0.1);
    ui.painter().rect(
        rect,
        4,
        fill.lerp_to_gamma(hot_fill, hover),
        Stroke::new(1_f32, border.lerp_to_gamma(hot_border, hover)),
        StrokeKind::Inside,
    );
    fg.lerp_to_gamma(hot_fg, hover)
}

fn render_children(
    ui: &mut Ui,
    avail: AvailabilityContext<'_>,
    parent: &Control,
    p: &mut AdjustParams,
    parent_reason: &Option<String>,
    comparing: bool,
) -> Option<&'static str> {
    let mut changed = None;
    for child in parent.children {
        let block = avail.child_unavailable(child, p, parent_reason);
        if control(ui, avail, child, p, block.as_deref(), comparing, None) {
            changed = Some(child.label);
        }
    }
    changed
}

pub(super) fn control_with_children(
    ui: &mut Ui,
    avail: AvailabilityContext<'_>,
    c: &'static Control,
    p: &mut AdjustParams,
    comparing: bool,
    force_open: bool,
) -> Option<&'static str> {
    let mut changed = None;
    ui.push_id(c.label, |ui| {
        let reason = avail.unavailable(c, p);

        if let Some(pair) = c.absolute {
            let mut values = (pair.values)(p);
            let id = ui.id().with("unlink");
            let mut split =
                values[0] != values[1] || ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(false);
            let enabled = avail.is_enabled(c, reason.as_deref()) && !comparing;
            let row = ui.add_enabled_ui(enabled, |ui| {
                let mut reset = false;
                ui.horizontal(|ui| {
                    ui.label(c.label);
                    if ui.selectable_label(!split, "联动").clicked() && split {
                        split = false;
                        if values[0] != values[1] {
                            values[1] = values[0];
                            changed = Some(c.label);
                        }
                    }
                    if ui.selectable_label(split, "分侧").clicked() {
                        split = true;
                    }
                    if c.is_modified(p) && ui.small_button("重置").clicked() {
                        reset = true;
                    }
                });
                if reset {
                    c.reset(p);
                    changed = Some(c.label);
                    return;
                }
                ui.data_mut(|d| d.insert_temp(id, split));
                if split {
                    for (label, value) in ["左", "右"].into_iter().zip(&mut values) {
                        if adjust::beauty_slider(
                            ui,
                            label,
                            value,
                            c.min..=c.max,
                            c.default,
                            comparing,
                            None,
                        ) {
                            changed = Some(c.label);
                        }
                    }
                } else if adjust::beauty_slider(
                    ui,
                    c.label,
                    &mut values[0],
                    c.min..=c.max,
                    c.default,
                    comparing,
                    None,
                ) {
                    values[1] = values[0];
                    changed = Some(c.label);
                }
                if changed.is_some() {
                    (pair.write)(p, Some(values));
                }
            });
            if let Some(reason) = reason {
                row.response.on_hover_text(reason);
            }
            return;
        }

        // Preset grids with conditional children (e.g., eyelightPreset)
        if matches!(
            c.kind,
            Kind::PresetGrid {
                children_when_selected: true,
                ..
            }
        ) {
            if control(ui, avail, c, p, reason.as_deref(), comparing, None) {
                changed = Some(c.label);
            }
            let body_id = ui.id().with("preset-children-body");
            let indent_id = ui.id().with("preset-children");
            let _ = crate::widgets::animated_body(
                ui,
                body_id,
                (c.value)(p).round() >= 1. && !c.children.is_empty(),
                |ui| {
                    ui.indent(indent_id, |ui| {
                        changed = render_children(ui, avail, c, p, &reason, comparing).or(changed);
                    });
                },
            );
            return;
        }

        let id = ui.id().with("details");
        let mut open = force_open || ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(false);
        let mut rect = Rect::NOTHING;
        let details =
            (!c.children.is_empty() && matches!(c.kind, Kind::Slider)).then_some(&mut rect);
        if control(ui, avail, c, p, reason.as_deref(), comparing, details) {
            changed = Some(c.label);
        }
        if !rect.is_positive() {
            return;
        }
        let response = ui
            .interact(rect, id, Sense::click())
            .on_hover_cursor(CursorIcon::PointingHand)
            .on_hover_text(format!(
                "{}{}细项",
                if open { "收起" } else { "展开" },
                c.label
            ));
        if response.clicked() {
            open = !open;
            ui.data_mut(|d| d.insert_temp(id, open));
        }
        let palette = Palette::get(ui.ctx());
        let modified = c.children.iter().any(|child| child.is_modified(p));
        let tint = if modified {
            palette.accent
        } else if response.hovered() || response.has_focus() {
            palette.text
        } else {
            palette.subtle
        };
        let icon = if open {
            "chevron-down"
        } else {
            "chevron-right"
        };
        icons::paint(ui.painter(), rect.shrink(3.), icon, tint);
        response.widget_info(|| {
            egui::WidgetInfo::labeled(
                egui::WidgetType::Button,
                ui.is_enabled(),
                if open { "收起细项" } else { "展开细项" },
            )
        });
        if response.has_focus() {
            ui.painter().rect_stroke(
                rect.expand(1.),
                4,
                (1.5, palette.accent),
                StrokeKind::Outside,
            );
        }
        let _ = crate::widgets::animated_body(ui, id.with("body"), open, |ui| {
            ui.indent(id.with("children"), |ui| {
                changed = render_children(ui, avail, c, p, &reason, comparing).or(changed);
            });
        });
    });
    changed
}

pub(super) fn control(
    ui: &mut Ui,
    avail: AvailabilityContext<'_>,
    c: &Control,
    p: &mut AdjustParams,
    reason: Option<&str>,
    comparing: bool,
    details: Option<&mut Rect>,
) -> bool {
    let enabled = avail.is_enabled(c, reason);
    let (eff_min, eff_max, partial_reason) = avail.directional_bounds(c);
    let row = ui.add_enabled_ui(enabled && !comparing, |ui| match c.kind {
        Kind::Switch => {
            let value = (c.field)(p);
            let mut checked = *value > 0.5;
            if adjust::switch(ui, c.label, &mut checked, c.hint) && !comparing {
                *value = if checked { 100. } else { 0. };
                return true;
            }
            false
        }
        Kind::Slider if c.texture_channel.is_some() => {
            let bit = c.texture_channel.unwrap();
            let mut values = p.selected_skin_texture();
            let value = match bit {
                FaceEdit::GLOSS => &mut values.gloss,
                FaceEdit::TEXTURE => &mut values.texture,
                _ => &mut values.clarity,
            };
            let mut reset = false;
            let modified = c.is_modified(p);
            let changed = ui
                .push_id(p.active_face.to_bits(), |ui| {
                    adjust::skin_texture_slider(
                        ui,
                        c.label,
                        value,
                        eff_min..=eff_max,
                        comparing,
                        modified,
                        &mut reset,
                    )
                })
                .inner;
            if reset {
                c.reset(p);
            } else if changed {
                p.set_skin_texture_channels(bit, Some(values));
            }
            reset || changed
        }
        Kind::Slider => adjust::beauty_slider_colored(
            ui,
            c.label,
            (c.field)(p),
            eff_min..=eff_max,
            c.default,
            c.colors,
            comparing,
            details,
        ),
        Kind::Choice(options) => choice_widget(ui, c, p, options, comparing),
        Kind::PresetGrid { .. } | Kind::HairColor => preset_grid(ui, c, p, comparing),
        Kind::SkinPicker => skin_picker_widget(ui, c.label, p, comparing),
    });
    if let Some(reason) = reason {
        ui.interact(
            row.response.rect,
            row.response.id.with("reason"),
            Sense::hover(),
        )
        .on_hover_text(reason);
    } else if let Some(note) = partial_reason {
        row.response.on_hover_text(note);
    } else if let Some(hint) = c.hint {
        row.response.on_hover_text(hint);
    }
    // Always permit resetting an existing non-zero value to default even when a control is
    // disabled (e.g. missing both directional models after loading a project recipe).
    let mut did_change = row.inner;
    if !enabled && !comparing && c.is_modified(p) {
        ui.horizontal(|ui| {
            ui.add_space(4.);
            if chip_button(ui, "归零复位", false, None) {
                c.reset(p);
                did_change = true;
            }
        });
    }
    did_change
}

pub(super) fn chip_button(ui: &mut Ui, text: &str, active: bool, swatch: Option<u32>) -> bool {
    let palette = Palette::get(ui.ctx());
    let font = FontId::proportional(12.);
    let galley = ui
        .painter()
        .layout_no_wrap(text.to_owned(), font.clone(), palette.text);
    let pad = if swatch.is_some() { 24. } else { 14. };
    let rect = ui.allocate_space(vec2(galley.size().x + pad, 22.)).1;
    let resp = ui
        .interact(rect, ui.id().with(("chip", text)), Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);
    let fg = paint_pill(ui, rect, palette, active, resp.hovered(), resp.id);
    resp.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), text));
    if resp.has_focus() {
        ui.painter().rect_stroke(
            rect.expand(1.),
            4,
            (1.5, palette.accent),
            StrokeKind::Outside,
        );
    }
    if let Some(hex) = swatch {
        ui.painter()
            .circle_filled(rect.left_center() + vec2(9., 0.), 4., hex_color(hex));
        ui.painter().text(
            rect.left_center() + vec2(17., 0.),
            Align2::LEFT_CENTER,
            text,
            font,
            fg,
        );
    } else {
        ui.painter()
            .text(rect.center(), Align2::CENTER_CENTER, text, font, fg);
    }
    resp.clicked()
}

pub(super) fn swatch_cell(
    ui: &mut Ui,
    rect: Rect,
    label: &str,
    swatch: Option<u32>,
    active: bool,
) -> bool {
    let palette = Palette::get(ui.ctx());
    let resp = ui
        .interact(rect, ui.id().with(("swatch", label)), Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);
    let fg = paint_pill(ui, rect, palette, active, resp.hovered(), resp.id);
    resp.widget_info(|| {
        egui::WidgetInfo::selected(egui::WidgetType::Button, ui.is_enabled(), active, label)
    });
    if resp.has_focus() {
        ui.painter().rect_stroke(
            rect.expand(1.),
            4,
            (1.5, palette.accent),
            StrokeKind::Outside,
        );
    }
    let painter = ui.painter().with_clip_rect(rect.shrink2(vec2(3., 1.)));
    let font = FontId::proportional(12.);
    if let Some(hex) = swatch {
        let dot = rect.left_center() + vec2(8., 0.);
        painter.circle_filled(dot, 4., hex_color(hex));
        painter.circle_stroke(
            dot,
            4.,
            Stroke::new(0.75_f32, Color32::from_white_alpha(60)),
        );
        painter.text(
            rect.left_center() + vec2(16., 0.),
            Align2::LEFT_CENTER,
            label,
            font,
            fg,
        );
    } else {
        painter.text(rect.center(), Align2::CENTER_CENTER, label, font, fg);
    }
    resp.clicked()
}

fn choice_widget(
    ui: &mut Ui,
    c: &Control,
    p: &mut AdjustParams,
    options: &[(u8, &'static str)],
    comparing: bool,
) -> bool {
    let palette = Palette::get(ui.ctx());
    let selected = (c.value)(p).round().max(0.) as u8;
    let selected_name = options
        .iter()
        .find(|(id, _)| *id == selected)
        .map_or("", |(_, label)| *label);
    let header = ui.allocate_space(vec2(ui.available_width(), 20.)).1;
    ui.painter().text(
        header.left_center(),
        Align2::LEFT_CENTER,
        c.label,
        FontId::proportional(13.),
        palette.secondary,
    );
    ui.painter().text(
        header.right_center(),
        Align2::RIGHT_CENTER,
        selected_name,
        FontId::proportional(12.),
        palette.muted,
    );
    ui.add_space(4.);
    let gap = 4.;
    let cols = options.len().max(1);
    let cell_w = ((ui.available_width() - gap * (cols as f32 - 1.)) / cols as f32).max(20.);
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing = vec2(gap, 0.);
        for &(id, label) in options {
            let rect = ui.allocate_space(vec2(cell_w, 22.)).1;
            if swatch_cell(ui, rect, label, None, selected == id) && !comparing && selected != id {
                *(c.field)(p) = id as f32;
                changed = true;
            }
        }
    });
    ui.add_space(4.);
    changed
}

pub(super) fn skin_texture_presets(
    ui: &mut Ui,
    avail: AvailabilityContext<'_>,
    controls: &[Control],
    p: &mut AdjustParams,
    comparing: bool,
) -> Option<&'static str> {
    if controls.first()?.texture_channel != Some(FaceEdit::GLOSS) {
        return None;
    }
    let selected = p.selected_skin_texture().preset();
    let enabled = !comparing
        && controls
            .iter()
            .all(|c| avail.is_enabled(c, avail.unavailable(c, p).as_deref()));
    let mut changed = None;
    ui.push_id("skin-texture-presets", |ui| {
        if selected.is_none() {
            ui.small("自定义");
        }
        ui.add_enabled_ui(enabled, |ui| {
            let width = ((ui.available_width() - 12.) / 4.).max(20.);
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing = vec2(4., 0.);
                for (preset, name, tint, history) in [
                    (SkinTexturePreset::Off, "无", None, "皮肤质感 · 无"),
                    (
                        SkinTexturePreset::Matte,
                        "哑光",
                        Some(0xb49180),
                        "皮肤质感 · 哑光",
                    ),
                    (
                        SkinTexturePreset::Satin,
                        "缎面",
                        Some(0xe0b497),
                        "皮肤质感 · 缎面",
                    ),
                    (
                        SkinTexturePreset::Dewy,
                        "水光",
                        Some(0xffe0ce),
                        "皮肤质感 · 水光",
                    ),
                ] {
                    let rect = ui.allocate_space(vec2(width, 24.)).1;
                    if swatch_cell(ui, rect, name, tint, selected == Some(preset))
                        && enabled
                        && (selected != Some(preset)
                            || (p.active_face >= 0.
                                && !p
                                    .skin_texture_edit()
                                    .is_some_and(|e| e.mask == FaceEdit::ALL)))
                    {
                        p.apply_skin_texture_preset(preset);
                        changed = Some(history);
                    }
                }
            });
        });
        ui.add_space(4.);
    });
    changed
}

fn preset_grid(ui: &mut Ui, c: &Control, p: &mut AdjustParams, comparing: bool) -> bool {
    let (presets, columns, selected_id) = match c.kind {
        Kind::HairColor => (HAIR_COLOR_PRESETS, 4, p.hair_color_preset),
        Kind::PresetGrid {
            presets, columns, ..
        } => (presets, columns, (c.value)(p).round().max(0.)),
        _ => return false,
    };
    let palette = Palette::get(ui.ctx());
    let legacy =
        matches!(c.kind, Kind::HairColor) && p.hair_color_catalog == 1 && selected_id != 0.;
    let labels = if legacy {
        LEGACY_HAIR_COLOR_PRESETS
    } else {
        presets
    };
    let selected_name = labels
        .iter()
        .find(|preset| f32::from(preset.id) == selected_id)
        .map_or("无", |preset| preset.label);
    let legacy_name = legacy.then(|| format!("旧版 · {selected_name}"));
    let selected_name = legacy_name.as_deref().unwrap_or(selected_name);
    let header = ui.allocate_space(vec2(ui.available_width(), 20.)).1;
    ui.painter().text(
        header.left_center(),
        Align2::LEFT_CENTER,
        c.label,
        FontId::proportional(13.),
        palette.secondary,
    );
    ui.painter().text(
        header.right_center(),
        Align2::RIGHT_CENTER,
        selected_name,
        FontId::proportional(12.),
        palette.muted,
    );
    ui.add_space(4.);
    let gap = 4.;
    let cols = columns.max(1);
    let cell_w = ((ui.available_width() - gap * (cols as f32 - 1.)) / cols as f32).max(20.);
    let mut changed = false;
    for row in presets.chunks(cols) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = vec2(gap, 0.);
            for preset in row {
                let rect = ui.allocate_space(vec2(cell_w, 22.)).1;
                let active = !legacy && selected_id == f32::from(preset.id);
                if !swatch_cell(ui, rect, preset.label, preset.swatch, active) || comparing {
                    continue;
                }
                if let Kind::PresetGrid {
                    amount_field,
                    default_amount,
                    ..
                } = c.kind
                {
                    *(c.field)(p) = preset.id as f32;
                    let amount = amount_field(p);
                    if preset.id == 0 {
                        *amount = 0.;
                    } else if *amount <= 0. {
                        *amount = default_amount;
                    }
                    changed = true;
                } else {
                    changed |= apply_hair_color_preset(p, preset.id);
                }
            }
        });
        ui.add_space(4.);
    }
    ui.add_space(2.);
    changed
}

fn skin_picker_widget(ui: &mut Ui, label: &str, p: &mut AdjustParams, comparing: bool) -> bool {
    let palette = Palette::get(ui.ctx());
    let mut changed = false;
    let mut rgb = [p.skin_picker_r, p.skin_picker_g, p.skin_picker_b]
        .map(|v| v.round().clamp(0., 255.) as u8);
    let hex = format!("#{:02X}{:02X}{:02X}", rgb[0], rgb[1], rgb[2]);
    ui.add_space(2.);
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(label)
                .size(13.)
                .color(palette.secondary),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new(&hex)
                    .font(FontId::monospace(12.))
                    .color(palette.muted),
            );
            if !comparing && ui.color_edit_button_srgb(&mut rgb).changed() {
                p.skin_picker_r = rgb[0] as f32;
                p.skin_picker_g = rgb[1] as f32;
                p.skin_picker_b = rgb[2] as f32;
                if p.skin_picker_amount <= 0. {
                    p.skin_picker_amount = 50.;
                }
                changed = true;
            }
        });
    });
    changed |= adjust::beauty_slider(
        ui,
        "吸管肤色统一",
        &mut p.skin_picker_amount,
        0.0..=100.,
        0.,
        comparing,
        None,
    );
    changed
}
