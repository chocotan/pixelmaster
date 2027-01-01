//! Reusable beauty panel widgets: pills, chips, swatches, preset grids, and controls.
use super::{
    availability::AvailabilityContext,
    presets::{
        apply_hair_color_preset, HAIR_COLOR_PRESETS, LEGACY_HAIR_COLOR_PRESETS,
        MAKEUP_BLUSH_PRESETS, MAKEUP_CONTACT_PRESETS, MAKEUP_LIP_PRESETS, MAKEUP_THEME_PRESETS,
    },
    schema::{
        effective_makeup_v2, mutate_makeup_v2, Control, Kind, MakeupLayerKind,
        DEFAULT_SKIN_PICKER_RGB, MAKEUP_V2_BLUSH_IDS, MAKEUP_V2_CONTACT_IDS,
        MAKEUP_V2_LEGACY_LIP_IDS, MAKEUP_V2_THEME_IDS,
    },
};
use crate::{
    adjust,
    i18n::{is_en, tr, tr_str},
    icons,
    library::widgets::Palette,
};
use egui::{
    vec2, Align2, Color32, CursorIcon, FontId, Rect, Sense, Stroke, StrokeKind, Ui, UiBuilder,
};
use pm_engine::AdjustParams;
use pm_render_contract::{
    makeup_presets::{
        FilterId, FilterType, LayerChoice, LipChoice, LipFinish, LipShade, OverrideState,
        ThemeChoice, MATTE_SHADE_CAPS,
    },
    FaceEdit, SkinTexturePreset,
};

pub(super) fn pill_visuals(
    palette: Palette,
    selected: bool,
    hovered: bool,
    enabled: bool,
) -> (Color32, Color32, Color32) {
    let idle_fill = palette.chip_bg;
    let idle_border = if palette.light {
        palette.line_subtle
    } else {
        Color32::TRANSPARENT
    };
    if selected {
        (
            palette.chip_selected_bg,
            palette.chip_selected_border,
            if palette.light {
                palette.accent_hover
            } else {
                palette.text
            },
        )
    } else if hovered && enabled {
        (
            palette.hover,
            if palette.light {
                palette.strong
            } else {
                Color32::TRANSPARENT
            },
            palette.text,
        )
    } else if !enabled {
        (idle_fill, idle_border, palette.muted)
    } else {
        (idle_fill, idle_border, palette.secondary)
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
    let stroke_color = border.lerp_to_gamma(hot_border, hover);
    let stroke = if stroke_color == Color32::TRANSPARENT {
        Stroke::NONE
    } else {
        Stroke::new(1_f32, stroke_color)
    };
    ui.painter().rect(
        rect,
        crate::style::R_SM,
        fill.lerp_to_gamma(hot_fill, hover),
        stroke,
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
            let palette = Palette::get(ui.ctx());
            let row = ui.add_enabled_ui(enabled, |ui| {
                let mut reset = false;
                ui.add_space(4.);
                let header = ui.allocate_space(vec2(ui.available_width(), 22.)).1;
                let toggle_w = if is_en() { 78. } else { 72. };
                let reset_w = if c.is_modified(p) && !comparing { 24. } else { 0. };
                let title_rect = header.with_max_x(header.right() - toggle_w - reset_w - 6.);
                ui.painter().with_clip_rect(title_rect).text(
                    header.left_center(),
                    Align2::LEFT_CENTER,
                    tr(c.label),
                    FontId::proportional(13.),
                    if !ui.is_enabled() {
                        palette.muted
                    } else if c.is_modified(p) {
                        palette.text
                    } else {
                        palette.secondary
                    },
                );
                let toggle_rect = Rect::from_min_size(
                    egui::pos2(header.right() - toggle_w, header.top() + 1.),
                    vec2(toggle_w, 20.),
                );
                let half = (toggle_w - 2.) * 0.5;
                let left_pill = toggle_rect.with_max_x(toggle_rect.left() + half);
                let right_pill = toggle_rect.with_min_x(left_pill.right() + 2.);
                if swatch_cell(ui, left_pill, "联动", None, !split) && split {
                    split = false;
                    if values[0] != values[1] {
                        values[1] = values[0];
                        changed = Some(c.label);
                    }
                }
                if swatch_cell(ui, right_pill, "分侧", None, split) {
                    split = true;
                }
                if c.is_modified(p) && !comparing {
                    let reset_rect = Rect::from_center_size(
                        toggle_rect.left_center() - vec2(14., 0.),
                        vec2(20., 20.),
                    );
                    let r = ui
                        .interact(reset_rect, ui.id().with("abs-reset"), Sense::click())
                        .on_hover_cursor(CursorIcon::PointingHand)
                        .on_hover_text(if is_en() {
                            format!("Reset {}", tr(c.label))
                        } else {
                            format!("重置{}", c.label)
                        });
                    icons::paint(
                        ui.painter(),
                        reset_rect.shrink(4.),
                        "rotate-ccw",
                        if r.hovered() {
                            palette.accent
                        } else {
                            palette.secondary
                        },
                    );
                    if r.clicked() {
                        reset = true;
                    }
                }
                if reset {
                    c.reset(p);
                    changed = Some(c.label);
                    return;
                }
                ui.data_mut(|d| d.insert_temp(id, split));
                if split {
                    for (label, value) in pair.labels.into_iter().zip(&mut values) {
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
                    "整体",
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
            if enabled {
                crate::trace::qa_rect(ui, row.response.id, c.key, row.response.rect);
                crate::trace::qa_value(ui, row.response.id, c.key, values[0]);
            }
            if let Some(reason) = reason {
                row.response.on_hover_text(tr_str(&reason));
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
                    let palette = Palette::get(ui.ctx());
                    let resp = ui.indent(indent_id, |ui| {
                        changed = render_children(ui, avail, c, p, &reason, comparing).or(changed);
                    });
                    let guide_x = (resp.response.rect.left() - 8.0).round();
                    ui.painter().vline(
                        guide_x,
                        (resp.response.rect.top() + 3.0)..=(resp.response.rect.bottom() - 3.0),
                        (1.0, palette.line),
                    );
                },
            );
            return;
        }

        let id = ui.id().with("details");
        let mut open = ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(false);
        if force_open && !open {
            open = true;
            ui.data_mut(|d| d.insert_temp(id, true));
        }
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
            .on_hover_text(if is_en() {
                format!(
                    "{} {} details",
                    if open { "Collapse" } else { "Expand" },
                    tr(c.label)
                )
            } else {
                format!("{}{}细项", if open { "收起" } else { "展开" }, c.label)
            });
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
                tr(if open { "收起细项" } else { "展开细项" }),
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
            let resp = ui.indent(id.with("children"), |ui| {
                changed = render_children(ui, avail, c, p, &reason, comparing).or(changed);
            });
            let guide_x = (resp.response.rect.left() - 8.0).round();
            ui.painter().vline(
                guide_x,
                (resp.response.rect.top() + 3.0)..=(resp.response.rect.bottom() - 3.0),
                (1.0, palette.line),
            );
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
                *value = if checked { c.max } else { 0. };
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
        Kind::SkinPicker => skin_picker_widget(ui, c, p, comparing),
        Kind::MakeupV2(layer) => makeup_v2_widget(ui, c, layer, p, comparing),
    });
    // Localized labels can repeat, e.g. high frequency in face and body.
    // Expose the owning row as well as the actual track to the opt-in driver.
    if enabled && !comparing && matches!(c.kind, Kind::Slider) {
        crate::trace::qa_rect(ui, row.response.id, c.key, row.response.rect);
        if crate::trace::qa_enabled() {
            crate::trace::qa_value(ui, row.response.id, c.key, (c.value)(p));
        }
    }
    if let Some(reason) = reason {
        ui.interact(
            row.response.rect,
            row.response.id.with("reason"),
            Sense::hover(),
        )
        .on_hover_text(tr_str(reason));
    } else if let Some(note) = partial_reason {
        row.response.on_hover_text(note);
    } else if let Some(hint) = c.hint {
        row.response.on_hover_text(tr(hint));
    }
    // Always permit resetting an existing non-zero value to default once analysis & model checks
    // have settled and confirmed the control is genuinely unavailable (never while loading).
    let mut did_change = row.inner;
    if avail.show_unavailable_reset(c, reason) && !comparing && c.is_modified(p) {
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
    let display = tr_str(text);
    let palette = Palette::get(ui.ctx());
    let font = FontId::proportional(12.);
    let galley = ui
        .painter()
        .layout_no_wrap(display.as_ref().to_owned(), font.clone(), palette.text);
    let pad = if swatch.is_some() { 24. } else { 18. };
    let rect = ui.allocate_space(vec2(galley.size().x + pad, 26.)).1;
    let resp = ui
        .interact(rect, ui.id().with(("chip", text)), Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);
    let fg = paint_pill(ui, rect, palette, active, resp.hovered(), resp.id);
    resp.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), display.as_ref())
    });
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
            display.as_ref(),
            font,
            fg,
        );
    } else {
        ui.painter()
            .text(rect.center(), Align2::CENTER_CENTER, display.as_ref(), font, fg);
    }
    if resp.clicked() {
        crate::trace::ui_trigger("chip", text, "");
        true
    } else {
        false
    }
}

pub(super) fn swatch_cell(
    ui: &mut Ui,
    rect: Rect,
    label: &str,
    swatch: Option<u32>,
    active: bool,
) -> bool {
    let display = tr_str(label);
    let palette = Palette::get(ui.ctx());
    let resp = ui
        .interact(rect, ui.id().with(("swatch", label)), Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);
    let fg = paint_pill(ui, rect, palette, active, resp.hovered(), resp.id);
    resp.widget_info(|| {
        egui::WidgetInfo::selected(
            egui::WidgetType::Button,
            ui.is_enabled(),
            active,
            display.as_ref(),
        )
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
            display.as_ref(),
            font,
            fg,
        );
    } else {
        painter.text(rect.center(), Align2::CENTER_CENTER, display.as_ref(), font, fg);
    }
    if resp.clicked() {
        crate::trace::ui_trigger("swatch", label, "");
        true
    } else {
        false
    }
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
        tr(c.label),
        FontId::proportional(13.),
        palette.secondary,
    );
    ui.painter().text(
        header.right_center(),
        Align2::RIGHT_CENTER,
        tr(selected_name),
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
    header_rect: Option<Rect>,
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
            if let Some(rect) = header_rect {
                let palette = Palette::get(ui.ctx());
                ui.painter().text(
                    rect.right_center(),
                    Align2::RIGHT_CENTER,
                    tr("自定义"),
                    FontId::proportional(11.),
                    palette.accent,
                );
            }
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
    let legacy_id = if matches!(c.kind, Kind::HairColor) {
        pm_sdk::overlays::legacy_hair_color_key(p)
    } else {
        None
    };
    let (labels, label_id) = match legacy_id {
        Some(id) => (LEGACY_HAIR_COLOR_PRESETS, f32::from(id)),
        None => (presets, selected_id),
    };
    let selected_name = labels
        .iter()
        .find(|preset| f32::from(preset.id) == label_id)
        .map_or("无", |preset| preset.label);
    let selected_display = if legacy_id.is_some() {
        if is_en() {
            format!("Legacy · {}", tr(selected_name))
        } else {
            format!("旧版 · {selected_name}")
        }
    } else {
        tr(selected_name).to_owned()
    };
    let header = ui.allocate_space(vec2(ui.available_width(), 20.)).1;
    ui.painter().text(
        header.left_center(),
        Align2::LEFT_CENTER,
        tr(c.label),
        FontId::proportional(13.),
        palette.secondary,
    );
    ui.painter().text(
        header.right_center(),
        Align2::RIGHT_CENTER,
        selected_display,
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
                if crate::trace::qa_enabled() && ui.is_enabled() && !comparing {
                    let key = format!("preset/{}/{}", c.key, preset.id);
                    crate::trace::qa_rect(ui, ui.id().with(&key), &key, rect);
                }
                let active = legacy_id.is_none() && selected_id == f32::from(preset.id);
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
                        *amount = preset.default_amount.unwrap_or(default_amount);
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

const SKIN_PICKER_SWATCHES: &[(&str, u32)] = &[
    ("瓷白", 0xF3DDD1),
    ("粉调白", 0xEFCAC0),
    ("自然暖", 0xE2B8A2),
    ("奶油杏", 0xDEC09E),
    ("蜜糖暖", 0xCFA082),
    ("健康小麦", 0xB88262),
];

fn skin_picker_widget(ui: &mut Ui, c: &Control, p: &mut AdjustParams, comparing: bool) -> bool {
    let palette = Palette::get(ui.ctx());
    let mut rgb = [
        p.skin_picker_r.round().clamp(0., 255.) as u8,
        p.skin_picker_g.round().clamp(0., 255.) as u8,
        p.skin_picker_b.round().clamp(0., 255.) as u8,
    ];
    let rgb_modified = (p.skin_picker_r - DEFAULT_SKIN_PICKER_RGB[0]).abs() > 0.5
        || (p.skin_picker_g - DEFAULT_SKIN_PICKER_RGB[1]).abs() > 0.5
        || (p.skin_picker_b - DEFAULT_SKIN_PICKER_RGB[2]).abs() > 0.5;
    let mut changed = false;

    ui.add_space(4.);
    let header = ui.allocate_space(vec2(ui.available_width(), 24.)).1;
    let reset_w = if rgb_modified && !comparing { 20. } else { 0. };
    let swatch_w = 24.;
    let hex_w = 56.;
    let title_rect = header.with_max_x((header.right() - swatch_w - hex_w - reset_w - 10.).max(header.left() + 40.));
    ui.painter().with_clip_rect(title_rect).text(
        header.left_center(),
        Align2::LEFT_CENTER,
        tr(c.label),
        FontId::proportional(13.),
        if !ui.is_enabled() {
            palette.muted
        } else if c.is_modified(p) {
            palette.text
        } else {
            palette.secondary
        },
    );

    let swatch_rect = Rect::from_min_size(
        egui::pos2(header.right() - swatch_w, header.center().y - 9.),
        vec2(swatch_w, 18.),
    );
    let mut picker_ui = ui.new_child(UiBuilder::new().max_rect(swatch_rect));
    picker_ui.spacing_mut().interact_size = vec2(swatch_w, 18.);
    let picker_resp = picker_ui
        .color_edit_button_srgb(&mut rgb)
        .on_hover_text(tr("点击自定义目标肤色 (sRGB)"));
    if picker_resp.changed() && !comparing {
        p.skin_picker_r = f32::from(rgb[0]);
        p.skin_picker_g = f32::from(rgb[1]);
        p.skin_picker_b = f32::from(rgb[2]);
        if p.skin_picker_amount <= 0.1 {
            p.skin_picker_amount = 50.;
        }
        changed = true;
    }

    let hex_text = format!("#{:02X}{:02X}{:02X}", rgb[0], rgb[1], rgb[2]);
    ui.painter().text(
        egui::pos2(swatch_rect.left() - 6., header.center().y),
        Align2::RIGHT_CENTER,
        hex_text,
        FontId::monospace(11.),
        if rgb_modified {
            palette.secondary
        } else {
            palette.muted
        },
    );

    if rgb_modified && !comparing {
        let reset_rect = Rect::from_center_size(
            egui::pos2(swatch_rect.left() - hex_w - 10., header.center().y),
            vec2(18., 18.),
        );
        let r = ui
            .interact(reset_rect, ui.id().with("skin-rgb-reset"), Sense::click())
            .on_hover_cursor(CursorIcon::PointingHand)
            .on_hover_text(tr("恢复默认目标肤色 (#E2B8A2)"));
        r.widget_info(|| {
            egui::WidgetInfo::labeled(
                egui::WidgetType::Button,
                ui.is_enabled(),
                tr("恢复默认目标肤色"),
            )
        });
        if r.has_focus() {
            ui.painter().rect_stroke(
                reset_rect.expand(1.),
                4,
                (1.5, palette.accent),
                StrokeKind::Outside,
            );
        }
        icons::paint(
            ui.painter(),
            reset_rect.shrink(3.),
            "rotate-ccw",
            if r.hovered() || r.has_focus() {
                palette.accent
            } else {
                palette.secondary
            },
        );
        if r.clicked() {
            p.skin_picker_r = DEFAULT_SKIN_PICKER_RGB[0];
            p.skin_picker_g = DEFAULT_SKIN_PICKER_RGB[1];
            p.skin_picker_b = DEFAULT_SKIN_PICKER_RGB[2];
            changed = true;
        }
    }

    ui.add_space(4.);
    let gap = 4.;
    let cols = 3usize;
    let cell_w = ((ui.available_width() - gap * (cols as f32 - 1.)) / cols as f32).max(20.);
    let cur_hex = (u32::from(rgb[0]) << 16) | (u32::from(rgb[1]) << 8) | u32::from(rgb[2]);
    for row in SKIN_PICKER_SWATCHES.chunks(cols) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = vec2(gap, 0.);
            for &(label, hex) in row {
                let rect = ui.allocate_space(vec2(cell_w, 22.)).1;
                let active = cur_hex == hex;
                if swatch_cell(ui, rect, label, Some(hex), active) && !comparing {
                    p.skin_picker_r = f32::from(((hex >> 16) & 0xFF) as u8);
                    p.skin_picker_g = f32::from(((hex >> 8) & 0xFF) as u8);
                    p.skin_picker_b = f32::from((hex & 0xFF) as u8);
                    if p.skin_picker_amount <= 0.1 {
                        p.skin_picker_amount = 50.;
                    }
                    changed = true;
                }
            }
        });
        ui.add_space(4.);
    }

    if adjust::beauty_slider(
        ui,
        "统一程度",
        &mut p.skin_picker_amount,
        0.0..=100.0,
        0.0,
        comparing,
        None,
    ) {
        changed = true;
    }
    ui.add_space(2.);
    changed
}

#[derive(Clone, Copy)]
struct MakeupSwatch {
    id: u8,
    label: &'static str,
    swatch: u32,
}

const MAKEUP_THEME_DEGREE: f32 = 70.;
const MAKEUP_ITEM_DEGREE: f32 = 50.;

const MAKEUP_V2_EXTRA_LIPS: &[MakeupSwatch] = &[
    MakeupSwatch { id: 3, label: "桑葚", swatch: 0x7D214A },
    MakeupSwatch { id: 4, label: "杏桃", swatch: 0xE66E52 },
    MakeupSwatch { id: 7, label: "蔓越莓", swatch: 0xB01338 },
];

const LIP_FINISHES: &[(LipFinish, &str)] = &[
    (LipFinish::Matte, "哑光"),
    (LipFinish::Satin, "缎光"),
    (LipFinish::Creamy, "奶油"),
    (LipFinish::Glossy, "水光"),
    (LipFinish::Shimmer, "微闪"),
];

const MAKEUP_BLEND_MODES: &[(i32, FilterType, &str)] = &[
    (10, FilterType::Normal, "正常"),
    (11, FilterType::Multiply, "正片叠底"),
    (12, FilterType::SoftLight, "柔光"),
    (13, FilterType::Lighten, "变亮"),
    (14, FilterType::Screen, "滤色"),
    (15, FilterType::Overlay, "叠加"),
    (16, FilterType::ColorBurn, "颜色加深"),
    (17, FilterType::VividLight, "亮光"),
    (18, FilterType::Darken, "变暗"),
    (19, FilterType::HardLight, "强光"),
    (20, FilterType::ColorDodge, "颜色减淡"),
    (21, FilterType::Color, "颜色"),
    (22, FilterType::LinearLight, "线性光"),
    (23, FilterType::Add, "线性减淡"),
    (54, FilterType::PinLight, "点光"),
];

fn makeup_theme_swatches() -> [MakeupSwatch; 7] {
    std::array::from_fn(|i| {
        let preset = MAKEUP_THEME_PRESETS[i + 1];
        MakeupSwatch {
            id: MAKEUP_V2_THEME_IDS[i],
            label: preset.label,
            swatch: preset.swatch.unwrap_or(0xDCA090),
        }
    })
}

fn makeup_contact_swatches() -> [MakeupSwatch; 8] {
    std::array::from_fn(|i| {
        let preset = MAKEUP_CONTACT_PRESETS[i + 1];
        MakeupSwatch {
            id: MAKEUP_V2_CONTACT_IDS[i],
            label: preset.label,
            swatch: preset.swatch.unwrap_or(0x926238),
        }
    })
}

fn makeup_blush_swatches() -> [MakeupSwatch; 7] {
    std::array::from_fn(|i| {
        let preset = MAKEUP_BLUSH_PRESETS[i + 1];
        MakeupSwatch {
            id: MAKEUP_V2_BLUSH_IDS[i],
            label: preset.label,
            swatch: preset.swatch.unwrap_or(0xEC9298),
        }
    })
}

fn makeup_lip_swatches() -> [MakeupSwatch; 13] {
    std::array::from_fn(|i| {
        if i < 10 {
            let preset = MAKEUP_LIP_PRESETS[i + 1];
            MakeupSwatch {
                id: MAKEUP_V2_LEGACY_LIP_IDS[i],
                label: preset.label,
                swatch: preset.swatch.unwrap_or(0xC06C72),
            }
        } else {
            MAKEUP_V2_EXTRA_LIPS[i - 10]
        }
    })
}

fn theme_inherited_label(theme_id: u8, layer: MakeupLayerKind) -> Option<&'static str> {
    // Matches `MAKEUP_THEMES` child IDs in `pm_sdk::overlays::palettes`.
    let (lip_idx, blush_idx, contact_idx) = match theme_id {
        1 => (4, 1, 1),   // 清新裸妆
        2 => (9, 5, 1),   // 日杂蜜桃
        4 => (2, 6, 3),   // 复古港风
        13 => (7, 4, 6),  // 纯欲微醺
        6 => (8, 3, 2),   // 轻欧美 (blush 8 -> v2 id 5 = 玫瑰豆沙)
        12 => (1, 7, 2),  // 清冷白开
        24 => (10, 3, 3), // 氛围红唇
        _ => return None,
    };
    match layer {
        MakeupLayerKind::Theme => None,
        MakeupLayerKind::Contact => MAKEUP_CONTACT_PRESETS.get(contact_idx).map(|p| p.label),
        MakeupLayerKind::Blush => MAKEUP_BLUSH_PRESETS.get(blush_idx).map(|p| p.label),
        MakeupLayerKind::Lip => MAKEUP_LIP_PRESETS.get(lip_idx).map(|p| p.label),
    }
}

fn makeup_v2_header(ui: &mut Ui, title: &str, status: &str, modified: bool) {
    let palette = Palette::get(ui.ctx());
    let header = ui.allocate_space(vec2(ui.available_width(), 20.)).1;
    ui.painter().text(
        header.left_center(),
        Align2::LEFT_CENTER,
        tr_str(title).as_ref(),
        FontId::proportional(13.),
        if !ui.is_enabled() {
            palette.muted
        } else if modified {
            palette.text
        } else {
            palette.secondary
        },
    );
    ui.painter().text(
        header.right_center(),
        Align2::RIGHT_CENTER,
        tr_str(status).as_ref(),
        FontId::proportional(12.),
        palette.muted,
    );
    ui.add_space(4.);
}

fn makeup_blend_mode_select(
    ui: &mut Ui,
    id_salt: &str,
    filter_type: Option<FilterId>,
    default_family: FilterType,
    comparing: bool,
) -> Option<Option<FilterId>> {
    let palette = Palette::get(ui.ctx());
    let default_name = MAKEUP_BLEND_MODES
        .iter()
        .find(|(_, family, _)| *family == default_family)
        .map_or("默认", |(_, _, name)| *name);
    let default_display = tr(default_name);
    let current_text = match filter_type {
        None => {
            if is_en() {
                format!("Default · {default_display}")
            } else {
                format!("默认 · {default_name}")
            }
        }
        Some(fid) => {
            let family = fid.family();
            tr(MAKEUP_BLEND_MODES
                .iter()
                .find(|(_, f, _)| *f == family)
                .map_or("自定义", |(_, _, name)| *name))
            .to_owned()
        }
    };

    let line = ui.allocate_space(vec2(ui.available_width(), 28.)).1;
    ui.painter().text(
        line.left_center(),
        Align2::LEFT_CENTER,
        tr("混合模式"),
        FontId::proportional(12.),
        if ui.is_enabled() {
            palette.secondary
        } else {
            palette.muted
        },
    );
    let btn_rect = line
        .with_min_x((line.right() - 118.).max(line.left() + 60.))
        .shrink2(vec2(0., 2.));
    let id = ui.id().with(id_salt);
    let popup = id.with("menu");
    let resp = ui
        .interact(btn_rect, id, Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand)
        .on_hover_text(tr("选择该妆容层的像素混合模式"));
    if resp.clicked() && !comparing {
        ui.memory_mut(|m| m.toggle_popup(popup));
    }
    let open = ui.memory(|m| m.is_popup_open(popup));
    let enabled = ui.is_enabled();
    let (fill, border, fg) = pill_visuals(palette, open || filter_type.is_some(), resp.hovered(), enabled);
    ui.painter()
        .rect(btn_rect, 4, fill, Stroke::new(1_f32, border), StrokeKind::Inside);
    resp.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::ComboBox, enabled, &current_text)
    });
    if resp.has_focus() {
        ui.painter().rect_stroke(
            btn_rect.expand(1.),
            4,
            (1.5, palette.accent),
            StrokeKind::Outside,
        );
    }
    let label_clip = btn_rect.with_max_x(btn_rect.right() - 20.);
    ui.painter().with_clip_rect(label_clip).text(
        btn_rect.left_center() + vec2(8., 0.),
        Align2::LEFT_CENTER,
        &current_text,
        FontId::proportional(12.),
        if filter_type.is_some() { palette.text } else { fg },
    );
    icons::paint(
        ui.painter(),
        Rect::from_center_size(btn_rect.right_center() - vec2(10., 0.), vec2(11., 11.)),
        "chevron-down",
        fg,
    );

    let mut next: Option<Option<FilterId>> = None;
    egui::popup_below_widget(
        ui,
        popup,
        &resp,
        egui::PopupCloseBehavior::CloseOnClick,
        |ui| {
            palette.popup(ui);
            ui.set_min_width(btn_rect.width().max(128.));
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            egui::ScrollArea::vertical().max_height(260.).show(ui, |ui| {
                let default_label = if is_en() {
                    format!("Default ({default_display})")
                } else {
                    format!("默认（{default_name}）")
                };
                if ui.selectable_label(filter_type.is_none(), default_label).clicked()
                    && !comparing
                    && filter_type.is_some()
                {
                    next = Some(None);
                }
                ui.separator();
                for &(wire_id, family, name) in MAKEUP_BLEND_MODES {
                    let selected = filter_type.is_some_and(|fid| fid.family() == family);
                    if ui.selectable_label(selected, tr(name)).clicked() && !comparing && !selected {
                        if let Ok(fid) = FilterId::try_from(wire_id) {
                            next = Some(Some(fid));
                        }
                    }
                }
            });
        },
    );
    next
}

fn makeup_v2_widget(
    ui: &mut Ui,
    c: &Control,
    layer: MakeupLayerKind,
    p: &mut AdjustParams,
    comparing: bool,
) -> bool {
    match layer {
        MakeupLayerKind::Theme => makeup_v2_theme_widget(ui, c, p, comparing),
        MakeupLayerKind::Contact => makeup_v2_layer_widget(
            ui,
            c,
            p,
            comparing,
            MakeupLayerKind::Contact,
            &makeup_contact_swatches(),
            "美瞳浓度",
            FilterType::Normal,
            false,
        ),
        MakeupLayerKind::Blush => {
            let legacy_contour = p.makeup_presets.is_none()
                && p.makeup_blush_color.round() as usize == 8
                && p.makeup_blush_amount > 0.;
            makeup_v2_layer_widget(
                ui,
                c,
                p,
                comparing,
                MakeupLayerKind::Blush,
                &makeup_blush_swatches(),
                "腮红浓度",
                FilterType::Multiply,
                legacy_contour,
            )
        }
        MakeupLayerKind::Lip => makeup_v2_lip_widget(ui, c, p, comparing),
    }
}

fn makeup_v2_theme_widget(ui: &mut Ui, c: &Control, p: &mut AdjustParams, comparing: bool) -> bool {
    let v2 = effective_makeup_v2(p);
    let themes = makeup_theme_swatches();
    let selected = match v2.theme {
        OverrideState::Preset(t) => Some(t),
        _ => None,
    };
    let status = selected
        .and_then(|t| themes.iter().find(|s| s.id == t.id).map(|s| s.label))
        .unwrap_or("无");
    makeup_v2_header(ui, c.label, status, c.is_modified(p));

    let gap = 4.;
    let cols = 4usize;
    let cell_w = ((ui.available_width() - gap * (cols as f32 - 1.)) / cols as f32).max(20.);
    let mut cells: Vec<(Option<u8>, &'static str, Option<u32>)> = Vec::with_capacity(8);
    cells.push((None, "无", None));
    for s in themes {
        cells.push((Some(s.id), s.label, Some(s.swatch)));
    }
    let mut changed = false;
    for row in cells.chunks(cols) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = vec2(gap, 0.);
            for &(id, label, swatch) in row {
                let rect = ui.allocate_space(vec2(cell_w, 22.)).1;
                let active = selected.map(|t| t.id) == id;
                if swatch_cell(ui, rect, label, swatch, active) && !comparing && !active {
                    mutate_makeup_v2(p, |state| {
                        state.theme = match id {
                            None => OverrideState::Unset,
                            Some(theme_id) => {
                                // Switching themes starts a new set of inherited layers.
                                // Removing a theme leaves explicit choices in place.
                                state.contact = OverrideState::Unset;
                                state.blush = OverrideState::Unset;
                                state.lip = OverrideState::Unset;
                                OverrideState::Preset(ThemeChoice {
                                    id: theme_id,
                                    degree: selected.map_or(MAKEUP_THEME_DEGREE, |t| t.degree),
                                })
                            }
                        };
                    });
                    changed = true;
                }
            }
        });
        ui.add_space(4.);
    }
    if let Some(t) = selected {
        let mut degree = t.degree;
        if adjust::beauty_slider(ui, "主题妆容程度", &mut degree, 0.0..=100.0, MAKEUP_THEME_DEGREE, comparing, None) {
            mutate_makeup_v2(p, |state| {
                state.theme = OverrideState::Preset(ThemeChoice {
                    id: t.id,
                    degree: degree.clamp(0., 100.),
                });
            });
            changed = true;
        }
    }
    ui.add_space(2.);
    changed
}

#[allow(clippy::too_many_arguments)]
fn makeup_v2_layer_widget(
    ui: &mut Ui,
    c: &Control,
    p: &mut AdjustParams,
    comparing: bool,
    layer: MakeupLayerKind,
    swatches: &[MakeupSwatch],
    degree_label: &'static str,
    default_filter: FilterType,
    legacy_contour: bool,
) -> bool {
    let v2 = effective_makeup_v2(p);
    let theme_id = match v2.theme {
        OverrideState::Preset(t) => Some(t.id),
        _ => None,
    };
    let state = match layer {
        MakeupLayerKind::Contact => v2.contact,
        MakeupLayerKind::Blush => v2.blush,
        _ => OverrideState::Unset,
    };
    let status = if legacy_contour {
        tr("旧版 · 修容裸棕").to_owned()
    } else {
        match state {
            OverrideState::Unset => match theme_id.and_then(|id| theme_inherited_label(id, layer)) {
                Some(name) => {
                    if is_en() {
                        format!("Theme · {}", tr(name))
                    } else {
                        format!("跟随主题 · {name}")
                    }
                }
                None => tr("无").to_owned(),
            },
            OverrideState::None => tr("已关闭").to_owned(),
            OverrideState::Preset(choice) => tr(swatches
                .iter()
                .find(|s| s.id == choice.id)
                .map_or("自定义", |s| s.label))
            .to_owned(),
        }
    };
    makeup_v2_header(ui, c.label, &status, c.is_modified(p));

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum CellAction {
        Unset,
        Disable,
        Swatch(u8),
    }
    let mut cells: Vec<(CellAction, &'static str, Option<u32>)> = Vec::with_capacity(swatches.len() + 2);
    if theme_id.is_some() {
        cells.push((CellAction::Unset, "跟随主题", None));
        cells.push((CellAction::Disable, "关闭", None));
    } else {
        cells.push((CellAction::Unset, "无", None));
    }
    for s in swatches {
        cells.push((CellAction::Swatch(s.id), s.label, Some(s.swatch)));
    }

    let gap = 4.;
    let cols = 4usize;
    let cell_w = ((ui.available_width() - gap * (cols as f32 - 1.)) / cols as f32).max(20.);
    let mut changed = false;
    for row in cells.chunks(cols) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = vec2(gap, 0.);
            for &(action, label, swatch) in row {
                let rect = ui.allocate_space(vec2(cell_w, 22.)).1;
                let active = !legacy_contour
                    && match (action, state) {
                        (CellAction::Unset, OverrideState::Unset) => true,
                        (CellAction::Disable, OverrideState::None) => true,
                        (CellAction::Swatch(id), OverrideState::Preset(ch)) => ch.id == id,
                        _ => false,
                    };
                if swatch_cell(ui, rect, label, swatch, active) && !comparing && !active {
                    mutate_makeup_v2(p, |v2| {
                        let slot = match layer {
                            MakeupLayerKind::Contact => &mut v2.contact,
                            MakeupLayerKind::Blush => &mut v2.blush,
                            _ => return,
                        };
                        let prev = match *slot {
                            OverrideState::Preset(ch) => Some(ch),
                            _ => None,
                        };
                        *slot = match action {
                            CellAction::Unset => OverrideState::Unset,
                            CellAction::Disable => OverrideState::None,
                            CellAction::Swatch(id) => OverrideState::Preset(LayerChoice {
                                id,
                                degree: prev.map_or(MAKEUP_ITEM_DEGREE, |c| c.degree),
                                filter_type: prev.and_then(|c| c.filter_type),
                            }),
                        };
                    });
                    changed = true;
                }
            }
        });
        ui.add_space(4.);
    }

    if let OverrideState::Preset(choice) = state {
        let mut degree = choice.degree;
        if adjust::beauty_slider(ui, degree_label, &mut degree, 0.0..=100.0, MAKEUP_ITEM_DEGREE, comparing, None) {
            mutate_makeup_v2(p, |v2| {
                let slot = match layer {
                    MakeupLayerKind::Contact => &mut v2.contact,
                    MakeupLayerKind::Blush => &mut v2.blush,
                    _ => return,
                };
                *slot = OverrideState::Preset(LayerChoice {
                    degree: degree.clamp(0., 100.),
                    ..choice
                });
            });
            changed = true;
        }
        if let Some(new_filter) =
            makeup_blend_mode_select(ui, "layer-blend", choice.filter_type, default_filter, comparing)
        {
            mutate_makeup_v2(p, |v2| {
                let slot = match layer {
                    MakeupLayerKind::Contact => &mut v2.contact,
                    MakeupLayerKind::Blush => &mut v2.blush,
                    _ => return,
                };
                *slot = OverrideState::Preset(LayerChoice {
                    filter_type: new_filter,
                    ..choice
                });
            });
            changed = true;
        }
    }
    ui.add_space(2.);
    changed
}

fn makeup_v2_lip_widget(ui: &mut Ui, c: &Control, p: &mut AdjustParams, comparing: bool) -> bool {
    let v2 = effective_makeup_v2(p);
    let swatches = makeup_lip_swatches();
    let theme_id = match v2.theme {
        OverrideState::Preset(t) => Some(t.id),
        _ => None,
    };
    let status = match v2.lip {
        OverrideState::Unset => match theme_id.and_then(|id| theme_inherited_label(id, MakeupLayerKind::Lip)) {
            Some(name) => {
                if is_en() {
                    format!("Theme · {}", tr(name))
                } else {
                    format!("跟随主题 · {name}")
                }
            }
            None => tr("原色").to_owned(),
        },
        OverrideState::None => tr("已关闭").to_owned(),
        OverrideState::Preset(choice) => {
            let shade_name = swatches
                .iter()
                .find(|s| s.id == choice.shade.get())
                .map_or("自定义", |s| s.label);
            let finish_name = LIP_FINISHES
                .iter()
                .find(|(f, _)| *f == choice.finish)
                .map_or("缎光", |(_, label)| *label);
            format!("{} · {}", tr(shade_name), tr(finish_name))
        }
    };
    makeup_v2_header(ui, c.label, &status, c.is_modified(p));

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum LipCell {
        Unset,
        Disable,
        Shade(u8),
    }
    let mut cells: Vec<(LipCell, &'static str, Option<u32>)> = Vec::with_capacity(15);
    if theme_id.is_some() {
        cells.push((LipCell::Unset, "跟随主题", None));
        cells.push((LipCell::Disable, "关闭", None));
    } else {
        cells.push((LipCell::Unset, "原色", None));
    }
    for s in swatches {
        cells.push((LipCell::Shade(s.id), s.label, Some(s.swatch)));
    }

    let gap = 4.;
    let cols = 4usize;
    let cell_w = ((ui.available_width() - gap * (cols as f32 - 1.)) / cols as f32).max(20.);
    let mut changed = false;
    for row in cells.chunks(cols) {
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = vec2(gap, 0.);
            for &(action, label, swatch) in row {
                let rect = ui.allocate_space(vec2(cell_w, 22.)).1;
                let active = match (action, v2.lip) {
                    (LipCell::Unset, OverrideState::Unset) => true,
                    (LipCell::Disable, OverrideState::None) => true,
                    (LipCell::Shade(id), OverrideState::Preset(ch)) => ch.shade.get() == id,
                    _ => false,
                };
                if swatch_cell(ui, rect, label, swatch, active) && !comparing && !active {
                    mutate_makeup_v2(p, |state| {
                        let prev = match state.lip {
                            OverrideState::Preset(ch) => Some(ch),
                            _ => None,
                        };
                        state.lip = match action {
                            LipCell::Unset => OverrideState::Unset,
                            LipCell::Disable => OverrideState::None,
                            LipCell::Shade(id) => match LipShade::try_from(id) {
                                Ok(shade) => {
                                    let finish = prev.map_or(LipFinish::Satin, |c| c.finish);
                                    let raw = prev.map_or(MAKEUP_ITEM_DEGREE, |c| c.degree);
                                    let degree = finish
                                        .clamp_degree(usize::from(shade.get()), raw)
                                        .unwrap_or(raw.clamp(0., 100.));
                                    OverrideState::Preset(LipChoice {
                                        shade,
                                        finish,
                                        degree,
                                        filter_type: prev.and_then(|c| c.filter_type),
                                    })
                                }
                                Err(_) => OverrideState::Unset,
                            },
                        };
                    });
                    changed = true;
                }
            }
        });
        ui.add_space(4.);
    }

    if let OverrideState::Preset(choice) = v2.lip {
        let palette = Palette::get(ui.ctx());
        let matte_cap = MATTE_SHADE_CAPS[choice.shade.index()];
        let max_degree = if choice.finish == LipFinish::Matte {
            f32::from(matte_cap)
        } else {
            100.
        };

        // 5 lip finishes row
        let finish_header = ui.allocate_space(vec2(ui.available_width(), 18.)).1;
        ui.painter().text(
            finish_header.left_center(),
            Align2::LEFT_CENTER,
            tr("口红质感"),
            FontId::proportional(12.),
            if ui.is_enabled() { palette.secondary } else { palette.muted },
        );
        if choice.finish == LipFinish::Matte && matte_cap < 100 {
            ui.painter().text(
                finish_header.right_center(),
                Align2::RIGHT_CENTER,
                if is_en() {
                    format!("Matte max {matte_cap}%")
                } else {
                    format!("哑光上限 {matte_cap}%")
                },
                FontId::proportional(11.),
                palette.muted,
            );
        }
        ui.add_space(3.);
        let f_cols = LIP_FINISHES.len();
        let f_cell_w = ((ui.available_width() - gap * (f_cols as f32 - 1.)) / f_cols as f32).max(20.);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing = vec2(gap, 0.);
            for &(finish, label) in LIP_FINISHES {
                let rect = ui.allocate_space(vec2(f_cell_w, 22.)).1;
                let active = choice.finish == finish;
                if swatch_cell(ui, rect, label, None, active) && !comparing && !active {
                    mutate_makeup_v2(p, |state| {
                        let degree = finish
                            .clamp_degree(usize::from(choice.shade.get()), choice.degree)
                            .unwrap_or(choice.degree.clamp(0., 100.));
                        state.lip = OverrideState::Preset(LipChoice {
                            finish,
                            degree,
                            ..choice
                        });
                    });
                    changed = true;
                }
            }
        });
        ui.add_space(4.);

        let mut degree = choice.degree.clamp(0., max_degree);
        let default_deg = MAKEUP_ITEM_DEGREE.min(max_degree);
        if adjust::beauty_slider(
            ui,
            "口红浓度",
            &mut degree,
            0.0..=max_degree,
            default_deg,
            comparing,
            None,
        ) {
            mutate_makeup_v2(p, |state| {
                let clamped = choice
                    .finish
                    .clamp_degree(usize::from(choice.shade.get()), degree)
                    .unwrap_or(degree.clamp(0., max_degree));
                state.lip = OverrideState::Preset(LipChoice {
                    degree: clamped,
                    ..choice
                });
            });
            changed = true;
        }
        if let Some(new_filter) =
            makeup_blend_mode_select(ui, "lip-blend", choice.filter_type, FilterType::Color, comparing)
        {
            mutate_makeup_v2(p, |state| {
                state.lip = OverrideState::Preset(LipChoice {
                    filter_type: new_filter,
                    ..choice
                });
            });
            changed = true;
        }
    }
    ui.add_space(2.);
    changed
}
