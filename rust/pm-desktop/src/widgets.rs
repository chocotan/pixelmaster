use crate::{icons, library::widgets::Palette};
use egui::{self, Color32, FontId, Id, Rect, Response, Sense, Stroke, StrokeKind, Ui, Vec2};

pub fn at(area: Rect, x: f32, y: f32, w: f32, h: f32) -> Rect {
    Rect::from_min_size(area.min + egui::vec2(x, y), egui::vec2(w, h))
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

// egui integrations can set animation_time to zero to request reduced motion.
pub(crate) fn motion_time(ctx: &egui::Context, seconds: f32) -> f32 {
    if ctx.style().animation_time <= 0. {
        0.
    } else {
        seconds
    }
}

pub(crate) fn animate_bool(ctx: &egui::Context, id: Id, target: bool, seconds: f32) -> f32 {
    ctx.animate_bool_with_time(id, target, motion_time(ctx, seconds))
}

// Native collapsing-body behavior; moving controls stay inert until settled.
pub(crate) fn animated_body<R>(
    ui: &mut Ui,
    id: Id,
    open: bool,
    body: impl FnOnce(&mut Ui) -> R,
) -> Option<R> {
    let mut state =
        egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, open);
    state.set_open(open);
    let animating = (0.0..1.0).contains(&state.openness(ui.ctx()));
    state
        .show_body_unindented(ui, |ui| {
            if animating {
                ui.disable();
            }
            body(ui)
        })
        .map(|response| response.inner)
}

#[derive(Copy, Clone, PartialEq)]
pub enum Look {
    Flat,
    Box,
    Active,
    Segment,
    Primary,
    Off,
}

// Font size, icon size, and the gap between them.
pub(crate) fn button_metrics(height: f32) -> (f32, f32, f32) {
    if height >= 32. {
        (14., 16., 6.)
    } else if height >= 26. {
        (13., 15., 5.)
    } else {
        (12., 14., 4.)
    }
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
    let p = Palette::get(ui.ctx());
    let (fill, hot_fill, color, hot_color) = if !enabled {
        let fill = p.raised;
        (fill, fill, p.muted, p.muted)
    } else {
        match look {
            Look::Primary => (p.accent, p.accent_hover, p.on_accent, p.on_accent),
            Look::Active => (
                p.selected,
                p.selected.lerp_to_gamma(p.hover, 0.35),
                p.accent,
                p.accent,
            ),
            Look::Segment => (
                if p.light { p.panel } else { p.raised },
                p.hover,
                p.accent,
                p.accent,
            ),
            Look::Flat => (Color32::TRANSPARENT, p.hover, p.secondary, p.text),
            Look::Box => (p.raised, p.hover, p.text, p.text),
            Look::Off => unreachable!(),
        }
    };
    let hover = if enabled {
        animate_bool(ui.ctx(), id.with("hover"), hot, 0.1)
    } else {
        0.
    };
    let fill = fill.lerp_to_gamma(hot_fill, hover);
    let color = color.lerp_to_gamma(hot_color, hover);
    let stroke = if response.has_focus() {
        Stroke::new(
            1.5_f32,
            if look == Look::Primary && enabled {
                p.on_accent
            } else {
                p.accent
            },
        )
    } else if look == Look::Segment {
        Stroke::new(1_f32, p.line)
    } else if matches!(look, Look::Box | Look::Off) {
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
    let (font_size, size, gap) = button_metrics(rect.height());
    let font = FontId::proportional(font_size);
    let text = painter.layout_no_wrap(label.to_owned(), font, color);
    let gap = if label.is_empty() { 0. } else { gap };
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
            color,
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
