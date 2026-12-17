use crate::icons::paint;
use egui::{self, pos2, vec2, Align2, Color32, CursorIcon, FontId, Rect, Sense, Stroke, Ui};

pub(super) const fn rgb(hex: u32) -> Color32 {
    Color32::from_rgb((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

pub(super) use crate::{library::widgets::Palette, style::ACCENT};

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
    let r = ui
        .interact(rect, id, Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);
    r.widget_info(|| egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), name));
    r
}

pub(super) fn reset_button(ui: &Ui, rect: Rect, id: egui::Id, label: &str, dim: bool) -> bool {
    let palette = Palette::get(ui.ctx());
    let name = format!("重置{label}");
    let r = button(ui, rect, id, &name).on_hover_text(name);
    let color = if r.hovered() || r.has_focus() {
        ACCENT
    } else if dim {
        palette.muted.gamma_multiply(0.55)
    } else {
        palette.muted
    };
    let padding = if rect.width() > 16. { 4. } else { 2. };
    paint(ui.painter(), rect.shrink(padding), "rotate-ccw", color);
    r.clicked()
}

pub(super) fn divider(ui: &mut Ui, bleed: f32) {
    let rect = row(ui, 1.).expand2(vec2(bleed, 0.));
    ui.painter()
        .rect_filled(rect, 0, Palette::get(ui.ctx()).line);
}

pub(super) fn disclosure(ui: &mut Ui, label: &str) -> bool {
    let id = ui.make_persistent_id(label);
    let rect = row(ui, 24.);
    let palette = Palette::get(ui.ctx());
    let mut open = ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(false);
    let r = button(ui, rect, id, label);
    if r.clicked() {
        open = !open;
        ui.data_mut(|d| d.insert_temp(id, open));
    }
    let color = if r.hovered() || r.has_focus() {
        palette.text
    } else {
        palette.secondary
    };
    paint(
        ui.painter(),
        Rect::from_center_size(rect.left_center() + vec2(6., 0.), vec2(12., 12.)),
        if open {
            "chevron-down"
        } else {
            "chevron-right"
        },
        color,
    );
    ui.painter().text(
        rect.left_center() + vec2(16., 0.),
        Align2::LEFT_CENTER,
        label,
        FontId::proportional(11.),
        color,
    );
    open
}

// The caller already provides the 287 px content column; only the chrome bleeds into the gutter.
pub(super) fn section(ui: &mut Ui, title: &str, body: impl FnOnce(&mut Ui)) -> bool {
    section_with_default(ui, title, matches!(title, "颜色" | "影调"), body)
}

pub(crate) fn section_with_default(
    ui: &mut Ui,
    title: &str,
    default_open: bool,
    body: impl FnOnce(&mut Ui),
) -> bool {
    section_with_count(ui, title, default_open, 0, body)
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
        let rect = row(ui, 42.);
        let full = rect.expand2(vec2(12., 0.));
        let reset_rect =
            Rect::from_center_size(rect.right_center() - vec2(11., 0.), vec2(22., 22.));
        let header = button(
            ui,
            full.with_max_x(reset_rect.left()),
            id.with("toggle"),
            title,
        );
        if header.clicked() {
            open = !open;
            ui.data_mut(|d| d.insert_temp(id, open));
        }
        let palette = Palette::get(ui.ctx());
        let painter = ui.painter();
        if ui.is_enabled() && (ui.rect_contains_pointer(full) || header.has_focus()) {
            painter.rect_filled(full, 0, palette.raised);
        }
        paint(
            painter,
            Rect::from_min_size(rect.min + vec2(0., 14.), vec2(14., 14.)),
            if open {
                "chevron-down"
            } else {
                "chevron-right"
            },
            palette.subtle,
        );
        painter.text(
            rect.left_center() + vec2(20., 0.),
            Align2::LEFT_CENTER,
            title,
            FontId::proportional(12.),
            palette.text,
        );
        if count > 0 {
            painter.text(
                reset_rect.left_center() - vec2(8., 0.),
                Align2::RIGHT_CENTER,
                count.to_string(),
                FontId::monospace(11.),
                ACCENT,
            );
        }
        let reset = reset_button(ui, reset_rect, id.with("reset"), title, false);
        if open {
            ui.add_space(2.);
            ui.scope(|ui| {
                ui.spacing_mut().item_spacing = vec2(4., 4.);
                body(ui);
            });
            ui.add_space(12.);
        }
        divider(ui, 12.);
        reset
    })
    .inner
}

pub(crate) fn switch(ui: &mut Ui, label: &str, checked: &mut bool, hint: Option<&str>) -> bool {
    let palette = Palette::get(ui.ctx());
    let rect = row(ui, 28.5);
    let id = ui.make_persistent_id(label);
    let toggle = Rect::from_center_size(rect.right_center() - vec2(14., 0.), vec2(28., 14.));
    let r = button(ui, toggle, id, label);
    if r.clicked() {
        *checked = !*checked;
    }
    let painter = ui.painter();
    let title = painter.text(
        rect.left_center(),
        Align2::LEFT_CENTER,
        label,
        FontId::proportional(11.),
        palette.secondary,
    );
    if let Some(hint) = hint {
        let icon = Rect::from_center_size(title.right_center() + vec2(9., 0.), vec2(10., 10.));
        let hover = ui
            .interact(icon, id.with("info"), Sense::hover())
            .on_hover_text(hint);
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
    let edge = if r.has_focus() || (palette.light && r.hovered()) {
        palette.text
    } else if *checked {
        ACCENT
    } else {
        palette.strong
    };
    painter.rect(
        toggle,
        7,
        if *checked {
            ACCENT
        } else if palette.light {
            palette.strong
        } else {
            palette.hover
        },
        Stroke::new(1.0_f32, edge),
        egui::StrokeKind::Inside,
    );
    let x = if *checked {
        toggle.right() - 7.
    } else {
        toggle.left() + 7.
    };
    painter.circle_filled(pos2(x, toggle.center().y), 5., Color32::WHITE);
    r.clicked()
}

pub(super) fn select(ui: &mut Ui, label: &str, value: &mut f32, names: &[&str]) -> bool {
    let id = ui.make_persistent_id(label);
    let palette = Palette::get(ui.ctx());
    let rect = if label.is_empty() {
        row(ui, 28.)
    } else {
        let line = row(ui, 32.);
        ui.painter().text(
            line.left_center(),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(11.),
            palette.secondary,
        );
        line.with_min_x(line.right() - 84.).shrink2(vec2(0., 4.))
    };
    let selected = names
        .get(value.round() as usize)
        .copied()
        .unwrap_or_default();
    let r = button(ui, rect, id, selected);
    let popup = id.with("menu");
    if r.clicked() {
        ui.memory_mut(|m| m.toggle_popup(popup));
    }
    let active = ui.memory(|m| m.is_popup_open(popup));
    box_fill(
        ui,
        rect,
        if palette.light {
            palette.inset
        } else {
            palette.stage
        },
        if active || r.has_focus() || (palette.light && r.hovered()) {
            ACCENT
        } else {
            palette.line
        },
    );
    let font = FontId::proportional(if label.is_empty() { 12. } else { 11. });
    ui.painter().text(
        rect.left_center() + vec2(9., 0.),
        Align2::LEFT_CENTER,
        selected,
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
            ui.set_min_width(rect.width().max(96.));
            ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);
            for (i, &name) in names.iter().enumerate() {
                changed |= ui.selectable_value(value, i as f32, name).changed();
            }
        },
    );
    changed
}
