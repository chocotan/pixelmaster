use crate::{
    i18n::{is_en, tr_str},
    icons::paint,
    widgets::{animate_bool, animated_body},
};
use egui::{self, vec2, Align2, Color32, CursorIcon, FontId, Rect, Sense, Stroke, Ui};

pub(super) const fn rgb(hex: u32) -> Color32 {
    Color32::from_rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

pub(super) use crate::library::widgets::Palette;

pub(super) fn row(ui: &mut Ui, height: f32) -> Rect {
    ui.allocate_space(vec2(ui.available_width(), height)).1
}

pub(super) fn box_fill(ui: &Ui, rect: Rect, fill: Color32, border: Color32) {
    ui.painter().rect(
        rect,
        4,
        fill,
        Stroke::new(1.0_f32, border),
        egui::StrokeKind::Inside,
    );
}

pub(super) fn button(ui: &Ui, rect: Rect, id: egui::Id, name: &str) -> egui::Response {
    button_enabled(ui, rect, id, name, true)
}

pub(super) fn button_enabled(
    ui: &Ui,
    rect: Rect,
    id: egui::Id,
    name: &str,
    enabled: bool,
) -> egui::Response {
    let r = ui.interact(
        rect,
        id,
        if enabled {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    let r = if enabled {
        r.on_hover_cursor(CursorIcon::PointingHand)
    } else {
        r
    };
    r.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, enabled && ui.is_enabled(), name)
    });
    if r.has_focus() {
        ui.painter().rect_stroke(
            rect.expand(1.),
            4,
            (1.5, Palette::get(ui.ctx()).accent),
            egui::StrokeKind::Outside,
        );
    }
    r
}

pub(super) fn reset_button(ui: &Ui, rect: Rect, id: egui::Id, label: &str, dim: bool) -> bool {
    let palette = Palette::get(ui.ctx());
    let name = if is_en() {
        format!("Reset {}", tr_str(label))
    } else {
        format!("重置{label}")
    };
    let r = button(ui, rect, id, &name).on_hover_text(name);
    let hover = if r.has_focus() {
        1.
    } else {
        animate_bool(ui.ctx(), id.with("hover"), r.hovered(), 0.1)
    };
    let base = if dim {
        palette.muted
    } else {
        palette.secondary
    };
    let color = base.lerp_to_gamma(palette.accent, hover);
    let padding = if rect.width() > 16. { 4. } else { 2. };
    paint(ui.painter(), rect.shrink(padding), "rotate-ccw", color);
    if r.clicked() {
        crate::trace::ui_trigger("reset", label, "");
        true
    } else {
        false
    }
}

pub(crate) fn divider(ui: &mut Ui, bleed: f32) {
    let rect = row(ui, 1.).expand2(vec2(bleed, 0.));
    let palette = Palette::get(ui.ctx());
    let seam = if palette.light {
        Color32::from_rgb(0xEC, 0xEE, 0xF2)
    } else {
        Color32::from_rgb(0x23, 0x23, 0x27)
    };
    ui.painter().rect_filled(rect, 0, seam);
}

pub(crate) fn disclosure(ui: &mut Ui, label: &str, default_open: bool) -> bool {
    let id = ui.make_persistent_id(label);
    let rect = row(ui, 36.);
    let palette = Palette::get(ui.ctx());
    let mut open = ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(default_open);
    let display_label = tr_str(label);
    let r = button(ui, rect, id, display_label.as_ref());
    if r.clicked() {
        open = !open;
        ui.data_mut(|d| d.insert_temp(id, open));
    }
    let color = if r.has_focus() {
        palette.accent
    } else {
        let hover = animate_bool(ui.ctx(), id.with("hover"), r.hovered(), 0.1);
        palette.text.lerp_to_gamma(palette.accent, hover)
    };
    let icon_rect = Rect::from_center_size(rect.left_center() + vec2(7., 0.), vec2(14., 14.));
    let icon = if open { "chevron-down" } else { "chevron-right" };
    paint(ui.painter(), icon_rect, icon, palette.subtle);
    ui.painter().text(
        rect.left_center() + vec2(22., 0.),
        Align2::LEFT_CENTER,
        display_label.as_ref(),
        FontId::proportional(14.),
        color,
    );
    open
}

pub(crate) fn section_with_count(
    ui: &mut Ui,
    title: &str,
    default_open: bool,
    count: usize,
    body: impl FnOnce(&mut Ui),
) -> bool {
    ui.push_id(title, |ui| {
        let id = ui.id();
        let mut open = ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(default_open);
        let rect = row(ui, 40.);
        let full = rect.expand2(vec2(6., 0.));
        let reset_rect =
            Rect::from_center_size(rect.right_center() - vec2(10., 0.), vec2(24., 24.));
        let toggle_rect = if count > 0 {
            full.with_max_x(reset_rect.left())
        } else {
            full
        };
        let display_title = tr_str(title);
        let header = button(ui, toggle_rect, id.with("toggle"), display_title.as_ref());
        if header.clicked() {
            open = !open;
            ui.data_mut(|d| d.insert_temp(id, open));
        }
        let palette = Palette::get(ui.ctx());
        let painter = ui.painter().clone();
        let hot = ui.is_enabled() && (ui.rect_contains_pointer(full) || header.has_focus());
        let hover = animate_bool(ui.ctx(), header.id.with("hover"), hot, 0.1);
        if hover > 0. {
            painter.rect_filled(
                full,
                6,
                Color32::TRANSPARENT.lerp_to_gamma(
                    if palette.light {
                        palette.inset
                    } else {
                        palette.raised
                    },
                    hover * 0.65,
                ),
            );
        }
        let icon_rect = Rect::from_center_size(rect.left_center() + vec2(7., 0.), vec2(14., 14.));
        let icon = if open { "chevron-down" } else { "chevron-right" };
        paint(&painter, icon_rect, icon, palette.subtle);
        painter.text(
            rect.left_center() + vec2(22., 0.),
            Align2::LEFT_CENTER,
            display_title.as_ref(),
            FontId::proportional(14.),
            palette.text,
        );
        let reset = if count > 0 {
            let text = painter.layout_no_wrap(
                count.to_string(),
                FontId::monospace(11.),
                palette.accent,
            );
            let badge_w = (text.size().x + 10.).max(18.);
            let badge = Rect::from_center_size(
                reset_rect.left_center() - vec2(badge_w * 0.5 + 6., 0.),
                vec2(badge_w, 16.),
            );
            painter.rect_filled(badge, 8, palette.selected);
            painter.galley(badge.center() - text.size() * 0.5, text, palette.accent);
            reset_button(ui, reset_rect, id.with("reset"), title, false)
        } else {
            false
        };
        let _ = animated_body(ui, id.with("body"), open, |ui| {
            ui.add_space(2.);
            ui.spacing_mut().item_spacing = vec2(4., 3.);
            body(ui);
            ui.add_space(12.);
        });
        divider(ui, 0.);
        reset
    })
    .inner
}

pub(crate) fn switch(ui: &mut Ui, label: &str, checked: &mut bool, hint: Option<&str>) -> bool {
    let palette = Palette::get(ui.ctx());
    let rect = row(ui, 34.);
    let id = ui.make_persistent_id(label);
    let toggle = Rect::from_center_size(rect.right_center() - vec2(16., 0.), vec2(32., 18.));
    let r = ui
        .interact(rect, id, Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);
    if r.clicked() {
        *checked = !*checked;
    }
    let display_label = tr_str(label);
    r.widget_info(|| {
        egui::WidgetInfo::selected(
            egui::WidgetType::Checkbox,
            ui.is_enabled(),
            *checked,
            display_label.as_ref(),
        )
    });
    let painter = ui.painter();
    let enabled = ui.is_enabled();
    let title = painter.text(
        rect.left_center(),
        Align2::LEFT_CENTER,
        display_label.as_ref(),
        FontId::proportional(13.),
        if enabled {
            palette.secondary
        } else {
            palette.muted
        },
    );
    if let Some(hint) = hint {
        let icon = Rect::from_center_size(title.right_center() + vec2(10., 0.), vec2(13., 13.));
        let hover = ui
            .interact(icon, id.with("info"), Sense::hover())
            .on_hover_text(tr_str(hint).as_ref());
        paint(
            painter,
            icon,
            "info",
            if hover.hovered() {
                palette.secondary
            } else {
                palette.muted
            },
        );
    }
    let t = animate_bool(ui.ctx(), id, *checked, 0.12);
    let off_bg = if palette.light {
        Color32::from_rgb(0xD6, 0xD7, 0xDD)
    } else {
        Color32::from_rgb(0x30, 0x30, 0x36)
    };
    let fill = off_bg.lerp_to_gamma(palette.accent, t * if enabled { 1. } else { 0.35 });
    painter.rect_filled(toggle, 9, fill);
    if r.has_focus() {
        painter.rect_stroke(
            toggle.expand(2.),
            10,
            (1.5, palette.accent),
            egui::StrokeKind::Outside,
        );
    }
    painter.circle_filled(
        toggle.left_center() + vec2(9. + 14. * t, 0.),
        7.,
        if enabled {
            Color32::WHITE
        } else {
            palette.muted
        },
    );
    if r.clicked() {
        crate::trace::ui_trigger("switch", label, if *checked { "on" } else { "off" });
        true
    } else {
        false
    }
}

pub(super) fn select(ui: &mut Ui, label: &str, value: &mut f32, names: &[&str]) -> bool {
    let id = ui.make_persistent_id(label);
    let palette = Palette::get(ui.ctx());
    let rect = if label.is_empty() {
        row(ui, 32.)
    } else {
        let line = row(ui, 36.);
        ui.painter().text(
            line.left_center(),
            Align2::LEFT_CENTER,
            tr_str(label).as_ref(),
            FontId::proportional(13.),
            palette.secondary,
        );
        line.with_min_x(line.right() - 104.).shrink2(vec2(0., 3.))
    };
    let selected = names
        .get(value.round() as usize)
        .copied()
        .unwrap_or_default();
    let selected_t = tr_str(selected);
    let r = button(ui, rect, id, selected_t.as_ref());
    let popup = id.with("menu");
    if r.clicked() {
        ui.memory_mut(|m| m.toggle_popup(popup));
    }
    let active = ui.memory(|m| m.is_popup_open(popup));
    let hover = animate_bool(ui.ctx(), id.with("hover"), r.hovered(), 0.1);
    box_fill(
        ui,
        rect,
        palette.inset.lerp_to_gamma(palette.raised, hover),
        if active || r.has_focus() {
            palette.accent
        } else {
            palette.line.lerp_to_gamma(palette.accent, hover)
        },
    );
    let font = FontId::proportional(13.);
    ui.painter().text(
        rect.left_center() + vec2(9., 0.),
        Align2::LEFT_CENTER,
        selected_t.as_ref(),
        font,
        palette.text,
    );
    paint(
        ui.painter(),
        Rect::from_center_size(rect.right_center() - vec2(11., 0.), vec2(12., 12.)),
        "chevron-down",
        palette.text,
    );
    let mut changed = false;
    egui::popup_below_widget(
        ui,
        popup,
        &r,
        egui::PopupCloseBehavior::CloseOnClick,
        |ui| {
            ui.set_min_width(rect.width().max(104.));
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            for (i, &name) in names.iter().enumerate() {
                changed |= ui
                    .selectable_value(value, i as f32, tr_str(name).as_ref())
                    .changed();
            }
        },
    );
    if changed {
        let picked = names
            .get(value.round() as usize)
            .copied()
            .unwrap_or_default();
        crate::trace::ui_trigger("select", label, picked);
    }
    changed
}
