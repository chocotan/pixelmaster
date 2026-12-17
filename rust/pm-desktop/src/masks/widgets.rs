use crate::{icons, style::ACCENT};
use egui::{self, vec2, Align2, Color32, FontId, Rect, Response, Sense, StrokeKind, Ui, Vec2};
use std::sync::Arc;

pub(super) use crate::library::widgets::Palette;

pub(super) fn caption(palette: Palette) -> Color32 {
    if palette.light {
        palette.subtle
    } else {
        palette.muted
    }
}

pub(super) fn accent_text(palette: Palette) -> Color32 {
    if palette.light {
        palette.warning
    } else {
        ACCENT
    }
}

pub(super) fn row(ui: &mut Ui, h: f32) -> Rect {
    ui.allocate_space(vec2(ui.available_width(), h)).1
}

pub(super) fn end(r: Rect, width: f32) -> Rect {
    r.with_min_x(r.right() - width)
}

pub(super) fn eye(visible: bool) -> (&'static str, &'static str) {
    if visible {
        ("eye", "隐藏蒙版")
    } else {
        ("eye-off", "显示蒙版")
    }
}

pub(super) fn hint(ui: &mut Ui, text: &str) {
    ui.add(
        egui::Label::new(
            egui::RichText::new(text)
                .size(11.)
                .line_height(Some(18.))
                .color(Palette::get(ui.ctx()).secondary),
        )
        .wrap(),
    );
}

pub(super) fn line(ui: &mut Ui) {
    let r = row(ui, 1.);
    ui.painter().rect_filled(r, 0, Palette::get(ui.ctx()).line);
}

pub(super) fn cell(r: Rect, col: usize, n: usize) -> Rect {
    let step = (r.width() + 4.) / n as f32;
    Rect::from_min_size(
        r.min + vec2(col as f32 * step, 0.),
        vec2(step - 4., r.height()),
    )
}

pub(super) fn hit(ui: &mut Ui, r: Rect) -> Response {
    let id = ui.next_auto_id();
    ui.skip_ahead_auto_ids(1);
    ui.interact(r, id, Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand)
}

pub(super) fn label(ui: &Ui, r: Rect, text: &str, size: f32, color: Color32) -> Rect {
    ui.painter_at(r).text(
        r.left_center(),
        Align2::LEFT_CENTER,
        text,
        FontId::proportional(size),
        color,
    )
}

pub(super) fn icon(ui: &Ui, r: Rect, glyph: &str, size: f32, color: Color32) {
    icons::paint(
        ui.painter(),
        Rect::from_center_size(r.center(), Vec2::splat(size)),
        glyph,
        color,
    );
}

pub(super) fn action(ui: &mut Ui, r: Rect, glyph: &str, tip: &str) -> Response {
    let palette = Palette::get(ui.ctx());
    let response = hit(ui, r);
    let hover = response.hovered() || response.has_focus();
    if hover {
        ui.painter().rect_filled(r, 4, palette.hover);
    }
    let color = match (hover, glyph) {
        (true, "minus" | "trash-2" | "rotate-ccw") | (_, "check") => accent_text(palette),
        (true, _) => palette.text,
        _ => palette.secondary,
    };
    icon(
        ui,
        r,
        glyph,
        if r.width() <= 20. { 12. } else { 14. },
        color,
    );
    response.on_hover_text(tip)
}

pub(super) fn link(ui: &mut Ui, r: Rect, text: &str) -> bool {
    let palette = Palette::get(ui.ctx());
    let response = hit(ui, r);
    ui.painter().text(
        r.right_center(),
        Align2::RIGHT_CENTER,
        text,
        FontId::proportional(10.),
        if response.hovered() || response.has_focus() {
            accent_text(palette)
        } else {
            palette.subtle
        },
    );
    response.clicked()
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Button {
    Plain,
    Selected,
    Solid,
    New,
    Tab,
    ActiveTab,
    Layer,
}

pub(super) fn button(ui: &mut Ui, r: Rect, glyph: &str, text: &str, style: Button) -> Response {
    let galley = button_text(ui, text);
    button_galley(ui, r, glyph, galley, style)
}

pub(super) fn button_text(ui: &Ui, text: &str) -> Arc<egui::Galley> {
    ui.painter()
        .layout_no_wrap(text.into(), FontId::proportional(11.), Color32::PLACEHOLDER)
}

pub(super) fn button_galley(
    ui: &mut Ui,
    r: Rect,
    glyph: &str,
    galley: Arc<egui::Galley>,
    style: Button,
) -> Response {
    let palette = Palette::get(ui.ctx());
    let response = hit(ui, r);
    let hover = response.hovered() || response.has_focus();
    let text = if hover {
        palette.text
    } else {
        palette.secondary
    };
    let (bg, border, fg) = match style {
        Button::Plain | Button::Layer if palette.light && hover => {
            (palette.raised, palette.strong, text)
        }
        Button::Plain => (palette.panel, palette.line, text),
        Button::Layer => (palette.inset, palette.line, text),
        Button::Selected => (ui.visuals().selection.bg_fill, ACCENT, accent_text(palette)),
        Button::Solid => {
            let fill = if palette.light {
                palette.accent_hover
            } else {
                ACCENT
            };
            (fill, fill, Color32::WHITE)
        }
        Button::New => (
            if hover { palette.hover } else { palette.raised },
            palette.strong,
            palette.text,
        ),
        Button::Tab => (
            palette.stage,
            palette.stage,
            if hover { palette.text } else { palette.subtle },
        ),
        Button::ActiveTab if palette.light => (palette.panel, palette.panel, palette.text),
        Button::ActiveTab => (palette.raised, palette.raised, palette.text),
    };
    let p = ui.painter_at(r);
    p.rect(
        r,
        if glyph == "eye" { 6 } else { 4 },
        bg,
        (1., border),
        StrokeKind::Inside,
    );
    let offset = match glyph {
        "" => 0.,
        "eye" => 20.,
        _ => 16.,
    };
    let x = r.center().x - ((galley.size().x + offset) * 0.5).min(r.width() * 0.5 - 6.);
    if offset > 0. {
        let size = if glyph == "eye" { 14. } else { 12. };
        let center = egui::pos2(x + size * 0.5, r.center().y);
        icons::paint(
            &p,
            Rect::from_center_size(center, Vec2::splat(size)),
            glyph,
            if glyph == "plus" {
                accent_text(palette)
            } else {
                fg
            },
        );
    }
    p.galley(
        egui::pos2(x + offset, r.center().y - galley.size().y * 0.5),
        galley,
        fg,
    );
    response
}

pub(super) fn tabs(ui: &mut Ui, labels: [&str; 3], selected: usize) -> usize {
    let palette = Palette::get(ui.ctx());
    let r = row(ui, 30.);
    ui.painter()
        .rect(r, 4, palette.stage, (1., palette.line), StrokeKind::Inside);
    let mut next = selected;
    for (i, text) in labels.into_iter().enumerate() {
        let style = if i == selected {
            Button::ActiveTab
        } else {
            Button::Tab
        };
        if button(ui, cell(r.shrink(3.), i, 3), "", text, style).clicked() {
            next = i;
        }
    }
    next
}

pub(super) fn percent(ui: &mut Ui, title: &str, v: &mut f32, min: f32, default: f32) -> bool {
    let mut n = (*v * 100.).round();
    if crate::adjust::slider(ui, title, &mut n, min..=100., default, 0) {
        *v = n / 100.;
        true
    } else {
        false
    }
}

pub(super) fn invert(ui: &mut Ui, value: &mut bool) -> bool {
    let palette = Palette::get(ui.ctx());
    let r = row(ui, 28.);
    let response = hit(ui, r);
    if response.clicked() {
        *value = !*value;
    }
    label(ui, r, "反相蒙版", 11., palette.secondary);
    let track = Rect::from_center_size(r.right_center() - vec2(14., 0.), vec2(28., 14.));
    ui.painter().rect(
        track,
        7,
        if *value {
            ACCENT
        } else if palette.light {
            palette.strong
        } else {
            palette.hover
        },
        (
            1.,
            if response.has_focus() || (palette.light && response.hovered()) {
                palette.text
            } else if *value {
                ACCENT
            } else {
                palette.strong
            },
        ),
        StrokeKind::Inside,
    );
    ui.painter().circle_filled(
        track.center() + vec2(if *value { 7. } else { -7. }, 0.),
        5.,
        Color32::WHITE,
    );
    response.clicked()
}
