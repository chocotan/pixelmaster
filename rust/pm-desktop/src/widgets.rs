use crate::{i18n::tr_str, icons, library::widgets::Palette};
use egui::{self, Color32, FontId, Id, Rect, Response, Sense, Stroke, StrokeKind, Ui, Vec2};

pub fn at(area: Rect, x: f32, y: f32, w: f32, h: f32) -> Rect {
    Rect::from_min_size(area.min + egui::vec2(x, y), egui::vec2(w, h))
}

pub fn border(ui: &Ui) -> Color32 {
    Palette::get(ui.ctx()).line_subtle
}

pub fn card(ui: &Ui, r: Rect, fill: Color32, radius: u8) {
    ui.painter().rect(
        r,
        radius,
        fill,
        Stroke::new(1_f32, Palette::get(ui.ctx()).line_subtle),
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
    FlatOff,
}

// Font size, icon size, and the gap between them.
pub(crate) fn button_metrics(height: f32) -> (f32, f32, f32) {
    if height >= 32. {
        (13.5, 15.5, 6.)
    } else if height >= 28. {
        (12.5, 14.5, 5.)
    } else if height >= 24. {
        (12.0, 14.0, 4.5)
    } else {
        (11.5, 13.5, 4.)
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
    let enabled = !matches!(look, Look::Off | Look::FlatOff) && ui.is_enabled();
    let response = ui.interact(
        rect,
        id,
        if enabled {
            Sense::click()
        } else {
            Sense::hover()
        },
    );
    let label_t = tr_str(label);
    let hint_t = tr_str(hint);
    response.widget_info(|| {
        egui::WidgetInfo::labeled(
            egui::WidgetType::Button,
            enabled,
            if hint_t.is_empty() {
                label_t.as_ref()
            } else {
                hint_t.as_ref()
            },
        )
    });
    let hot = enabled && response.hovered();
    let painter = ui.painter_at(rect);
    let p = Palette::get(ui.ctx());
    let ui_disabled = !ui.is_enabled();
    let (fill, hot_fill, color, hot_color) = if !enabled {
        // When `ui.disable()` is active, egui 0.31 multiplies all painted colors by 0.5 opacity.
        // Compensate with full-contrast base ink so the final blended color lands cleanly around
        // ~3.5:1 muted grey instead of double-washed-out white-on-white.
        let fg = if ui_disabled {
            p.text
        } else if p.light {
            Color32::from_rgb(0x8A, 0x8C, 0x94)
        } else {
            Color32::from_rgb(0x6E, 0x6E, 0x76)
        };
        let fill = match look {
            Look::Flat | Look::FlatOff => Color32::TRANSPARENT,
            Look::Active => {
                if ui_disabled {
                    if p.light {
                        Color32::from_rgb(0xCC, 0xCE, 0xD4)
                    } else {
                        Color32::from_rgb(0x40, 0x40, 0x45)
                    }
                } else if p.light {
                    Color32::from_rgb(0xEC, 0xED, 0xF0)
                } else {
                    p.raised
                }
            }
            Look::Box | Look::Segment | Look::Primary | Look::Off => {
                if ui_disabled {
                    if p.light {
                        Color32::from_rgb(0xD4, 0xD6, 0xDC)
                    } else {
                        Color32::from_rgb(0x30, 0x30, 0x35)
                    }
                } else if p.light {
                    Color32::from_rgb(0xEC, 0xED, 0xF0)
                } else {
                    Color32::from_rgb(0x20, 0x20, 0x23)
                }
            }
        };
        (fill, fill, fg, fg)
    } else {
        match look {
            Look::Primary => (p.accent, p.accent_hover, p.on_accent, p.on_accent),
            Look::Active => (
                p.selected,
                p.selected.lerp_to_gamma(p.hover, 0.35),
                if p.light { p.accent } else { p.text },
                if p.light { p.accent } else { p.text },
            ),
            Look::Segment => (
                if p.light {
                    p.panel
                } else {
                    Color32::from_rgb(0x2A, 0x2A, 0x2E)
                },
                if p.light {
                    p.panel
                } else {
                    Color32::from_rgb(0x30, 0x30, 0x35)
                },
                p.text,
                p.text,
            ),
            Look::Flat => (Color32::TRANSPARENT, p.hover, p.secondary, p.text),
            Look::Box => (p.raised, p.hover, p.text, p.text),
            Look::Off | Look::FlatOff => unreachable!(),
        }
    };
    let hover = if enabled {
        animate_bool(ui.ctx(), id.with("hover"), hot, 0.1)
    } else {
        0.
    };
    let fill = fill.lerp_to_gamma(hot_fill, hover);
    let color = color.lerp_to_gamma(hot_color, hover);
    let box_hairline = if p.light {
        p.line_subtle
    } else {
        Color32::from_rgb(0x2D, 0x2D, 0x32)
    };
    let stroke = if response.has_focus() {
        Stroke::new(
            1.5_f32,
            if look == Look::Primary && enabled {
                p.on_accent
            } else {
                p.accent
            },
        )
    } else if !enabled {
        match look {
            Look::Flat | Look::FlatOff | Look::Active | Look::Segment => Stroke::NONE,
            Look::Box | Look::Primary | Look::Off => Stroke::new(1_f32, p.line_subtle),
        }
    } else if look == Look::Active {
        Stroke::new(1_f32, p.selected_border)
    } else if look == Look::Segment {
        if p.light {
            Stroke::new(1_f32, p.line_subtle)
        } else {
            Stroke::NONE
        }
    } else if look == Look::Box {
        Stroke::new(1_f32, box_hairline)
    } else {
        Stroke::NONE
    };
    painter.rect(
        rect,
        if rect.height() <= 26. { 5 } else { 6 },
        fill,
        stroke,
        StrokeKind::Inside,
    );
    let (font_size, size, gap) = button_metrics(rect.height());
    let font = FontId::proportional(font_size);
    let text = painter.layout_no_wrap(label_t.as_ref().to_owned(), font, color);
    let gap = if label_t.is_empty() { 0. } else { gap };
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
    if enabled && response.clicked() {
        let target = if !label.is_empty() {
            label
        } else if !hint.is_empty() {
            hint
        } else {
            icon
        };
        crate::trace::ui_trigger("button", target, if label.is_empty() { "" } else { hint });
    }
    let response = if enabled {
        response.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        response
    };
    if hint_t.is_empty() {
        response
    } else {
        response.on_hover_text(hint_t.as_ref())
    }
}

pub fn line(ui: &Ui, a: egui::Pos2, b: egui::Pos2) {
    ui.painter().line_segment([a, b], (1.0, border(ui)));
}

/// True only when an actual `TextEdit` widget holds keyboard focus (not a focused slider/button).
pub(crate) fn editing_text(ctx: &egui::Context) -> bool {
    ctx.memory(|m| m.focused())
        .is_some_and(|id| egui::TextEdit::load_state(ctx, id).is_some())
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
