use crate::{icons, style};
use egui::{self, Color32, FontId, Rect, Response, Sense, Stroke, StrokeKind, Ui, Vec2};

pub fn at(area: Rect, x: f32, y: f32, w: f32, h: f32) -> Rect {
    Rect::from_min_size(area.min + egui::vec2(x, y), egui::vec2(w, h))
}

pub fn ink(ui: &Ui) -> Color32 {
    ui.visuals().widgets.inactive.fg_stroke.color
}
pub fn border(ui: &Ui) -> Color32 {
    ui.visuals().widgets.noninteractive.bg_stroke.color
}

pub fn card(ui: &Ui, r: Rect, fill: Color32, radius: u8) {
    ui.painter().rect(
        r,
        radius,
        fill,
        Stroke::new(1_f32, border(ui)),
        StrokeKind::Inside,
    );
}

#[derive(Copy, Clone, PartialEq)]
pub enum Look {
    Flat,
    Box,
    Active,
    Primary,
    Float,
    Off,
}

pub fn button(
    ui: &mut Ui,
    rect: Rect,
    icon: &str,
    label: &str,
    hint: &str,
    look: Look,
) -> Response {
    button_with_id(
        ui,
        ui.id().with((hint, icon, label)),
        rect,
        icon,
        label,
        hint,
        look,
    )
}

pub fn button_with_id(
    ui: &mut Ui,
    id: egui::Id,
    rect: Rect,
    icon: &str,
    label: &str,
    hint: &str,
    look: Look,
) -> Response {
    let enabled = look != Look::Off && ui.is_enabled();
    let response = ui.interact(
        rect,
        id,
        if enabled {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    response.widget_info(|| {
        egui::WidgetInfo::labeled(
            egui::WidgetType::Button,
            enabled,
            if hint.is_empty() { label } else { hint },
        )
    });
    let hot = enabled && response.hovered();
    let painter = ui.painter_at(rect);
    let v = ui.visuals();
    let fill = match look {
        Look::Primary => {
            if hot {
                Color32::from_rgb(255, 59, 107)
            } else {
                style::ACCENT
            }
        }
        _ if hot => v.widgets.hovered.weak_bg_fill,
        Look::Flat => Color32::TRANSPARENT,
        Look::Float => v.panel_fill,
        Look::Off => v.faint_bg_color.gamma_multiply(0.55),
        _ => v.faint_bg_color,
    };
    let stroke = if response.has_focus() {
        Stroke::new(1_f32, style::ACCENT)
    } else if matches!(look, Look::Box | Look::Float | Look::Off) {
        Stroke::new(1_f32, border(ui))
    } else {
        Stroke::NONE
    };
    painter.rect(
        rect,
        if rect.height() <= 28. { 4 } else { 6 },
        fill,
        stroke,
        StrokeKind::Inside,
    );
    let color = if !enabled {
        v.text_color().gamma_multiply(0.48)
    } else if look == Look::Primary {
        Color32::WHITE
    } else if look == Look::Flat && !hot {
        v.text_color()
    } else {
        ink(ui)
    };
    let font = FontId::proportional(if rect.height() <= 28. { 11. } else { 12. });
    let text = painter.layout_no_wrap(label.to_owned(), font, color);
    let size = if rect.height() <= 28. { 12. } else { 14. };
    let gap = if label.is_empty() { 0. } else { 6. };
    let leading = if icon.is_empty() { 0. } else { size + gap };
    let mut x = rect.center().x - (text.size().x + leading) / 2.;
    if !icon.is_empty() {
        icons::paint(
            &painter,
            Rect::from_center_size(
                egui::pos2(x + size / 2., rect.center().y),
                Vec2::splat(size),
            ),
            icon,
            if icon == "sun" { style::GOLD } else { color },
        );
        x += leading;
    }
    painter.galley(
        egui::pos2(x, rect.center().y - text.size().y / 2.),
        text,
        color,
    );
    let response = if enabled {
        response.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        response
    };
    if hint.is_empty() {
        response
    } else {
        response.on_hover_text(hint)
    }
}

pub fn line(ui: &Ui, a: egui::Pos2, b: egui::Pos2) {
    ui.painter().line_segment([a, b], (1.0, border(ui)));
}

// The OS can deliver a new hover position in the same frame as pointer-up.
pub fn gesture_position(input: &egui::InputState) -> Option<egui::Pos2> {
    input
        .events
        .iter()
        .rev()
        .find_map(|event| match event {
            egui::Event::PointerButton {
                button: egui::PointerButton::Primary,
                pressed: false,
                pos,
                ..
            } => Some(*pos),
            _ => None,
        })
        .or_else(|| input.pointer.interact_pos())
}
