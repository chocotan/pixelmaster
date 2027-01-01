use crate::{i18n::tr_str, icons, library::widgets::Palette, style};
use egui::{self, Color32, FontId, Id, Rect, Response, Sense, Stroke, StrokeKind, Ui, Vec2};

pub fn at(area: Rect, x: f32, y: f32, w: f32, h: f32) -> Rect {
    Rect::from_min_size(area.min + egui::vec2(x, y), egui::vec2(w, h))
}

pub fn border(ui: &Ui) -> Color32 {
    Palette::get(ui.ctx()).line_subtle
}

pub fn card(ui: &Ui, r: Rect, fill: Color32, radius: u8) {
    let p = Palette::get(ui.ctx());
    let stroke = if p.light || fill == p.panel {
        Stroke::new(1_f32, p.line_subtle)
    } else {
        Stroke::NONE
    };
    ui.painter().rect(r, radius, fill, stroke, StrokeKind::Inside);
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

enum ButtonId {
    Scoped(Option<Id>),
    Exact(Id),
}

// A translated label, a running task count or a new shortcut must not change focus.
#[track_caller]
pub(crate) fn scoped_button_id(ui: &Ui, salt: Option<Id>) -> Id {
    let site = std::panic::Location::caller();
    ui.id().with((site.file(), site.line(), site.column(), salt))
}

/// Text buttons announce their visible label. An icon-only action needs its own name.
#[must_use]
pub(crate) struct Btn<'a> {
    label: &'a str,
    icon: &'a str,
    name: &'a str,
    hint: Option<&'a str>,
    id: ButtonId,
}

impl<'a> Btn<'a> {
    pub fn new(label: &'a str) -> Self {
        Self {
            label,
            icon: "",
            name: label,
            hint: None,
            id: ButtonId::Scoped(None),
        }
    }

    pub fn icon(icon: &'a str, name: &'a str) -> Self {
        Self {
            label: "",
            icon,
            name,
            hint: Some(name),
            id: ButtonId::Scoped(None),
        }
    }

    /// The caller draws the visible label, for example beside a menu arrow.
    pub fn custom(name: &'a str) -> Self {
        Self { name, ..Self::new("") }
    }

    pub fn leading(mut self, icon: &'a str) -> Self {
        self.icon = icon;
        self
    }

    pub fn hint(mut self, hint: &'a str) -> Self {
        self.hint = Some(hint);
        self
    }

    pub fn id(mut self, id: Id) -> Self {
        self.id = ButtonId::Exact(id);
        self
    }

    /// Distinguish repeated rows at one call site by a stable item key.
    pub fn id_salt(mut self, salt: impl std::hash::Hash) -> Self {
        self.id = ButtonId::Scoped(Some(Id::new(salt)));
        self
    }

    #[track_caller]
    pub fn show(self, ui: &Ui, rect: Rect, look: Look) -> Response {
        let id = match self.id {
            ButtonId::Exact(id) => id,
            ButtonId::Scoped(salt) => scoped_button_id(ui, salt),
        };
        paint_button(ui, id, rect, self, look)
    }
}

fn paint_button(ui: &Ui, id: Id, rect: Rect, btn: Btn<'_>, look: Look) -> Response {
    let Btn {
        label, icon, name, hint, ..
    } = btn;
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
    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, enabled, tr_str(name).as_ref())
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
        } else {
            p.muted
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
                    Color32::from_rgb(0x20, 0x20, 0x25)
                }
            }
        };
        (fill, fill, fg, fg)
    } else {
        match look {
            Look::Primary => (p.accent, p.accent_hover, p.on_accent, p.on_accent),
            Look::Active => {
                let active_fg = if p.light {
                    Color32::from_rgb(0x1D, 0x4E, 0xD8)
                } else {
                    Color32::from_rgb(0xF2, 0xF2, 0xF5)
                };
                (
                    p.chip_selected_bg,
                    p.chip_selected_bg.lerp_to_gamma(p.hover, 0.25),
                    active_fg,
                    active_fg,
                )
            }
            Look::Segment => (
                if p.light {
                    Color32::WHITE
                } else {
                    Color32::from_rgb(0x2E, 0x2E, 0x36)
                },
                if p.light {
                    Color32::WHITE
                } else {
                    Color32::from_rgb(0x34, 0x34, 0x3D)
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
    let mut fill = fill.lerp_to_gamma(hot_fill, hover);
    if enabled && response.is_pointer_button_down_on() {
        match look {
            Look::Primary => fill = fill.lerp_to_gamma(p.pressed, 0.25),
            Look::Box => fill = fill.lerp_to_gamma(p.pressed, 0.85),
            _ => {}
        }
    }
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
    } else if !enabled {
        match look {
            Look::Flat | Look::FlatOff | Look::Active | Look::Segment => Stroke::NONE,
            Look::Box | Look::Primary | Look::Off => {
                if p.light {
                    Stroke::new(1_f32, p.line_subtle)
                } else {
                    Stroke::NONE
                }
            }
        }
    } else if look == Look::Active {
        Stroke::new(1_f32, p.chip_selected_border)
    } else if look == Look::Segment || look == Look::Box {
        if p.light {
            Stroke::new(1_f32, p.line_subtle)
        } else {
            Stroke::NONE
        }
    } else {
        Stroke::NONE
    };
    let radius = if rect.height() <= 24. {
        style::R_XS
    } else {
        style::R_SM
    };
    painter.rect(rect, radius, fill, stroke, StrokeKind::Inside);
    if enabled && look == Look::Primary {
        let r_px = f32::from(radius);
        if rect.width() > 2.0 * r_px {
            painter.line_segment(
                [
                    egui::pos2(rect.left() + r_px, rect.top() + 0.5),
                    egui::pos2(rect.right() - r_px, rect.top() + 0.5),
                ],
                (1.0, Color32::from_white_alpha(38)),
            );
        }
    }
    let (font_size, size, gap) = button_metrics(rect.height());
    let font = if matches!(look, Look::Primary | Look::Active | Look::Segment) {
        style::medium_font(ui.ctx(), font_size)
    } else {
        FontId::proportional(font_size)
    };
    let text = painter.layout_no_wrap(label_t.as_ref().to_owned(), font, color);
    let gap = if label_t.is_empty() { 0. } else { gap };
    let leading = if icon.is_empty() { 0. } else { size + gap };
    let clipped = text.size().x + leading > rect.width();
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
        crate::trace::ui_trigger("button", name, hint.filter(|h| *h != name).unwrap_or(""));
    }
    let response = if enabled {
        response.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        response
    };
    let tip = hint.filter(|h| !h.is_empty()).map(tr_str);
    let tip = tip
        .as_deref()
        .filter(|&text| text != label_t.as_ref())
        .or_else(|| (clipped && !label_t.is_empty()).then_some(label_t.as_ref()));
    match tip {
        Some(text) if response.enabled() => response.on_hover_text(text),
        Some(text) => response.on_disabled_hover_text(text),
        None => response,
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
