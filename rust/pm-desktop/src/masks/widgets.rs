use crate::{i18n::tr_str, icons, style};
use egui::{self, vec2, Align2, Color32, FontId, Rect, Response, Sense, Stroke, StrokeKind, Ui, Vec2};
use std::sync::Arc;

pub(super) use crate::library::widgets::Palette;

pub(super) fn caption(palette: Palette) -> Color32 {
    if palette.light {
        palette.subtle
    } else {
        palette.muted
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
            egui::RichText::new(tr_str(text).as_ref())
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
    hit_with_id(ui, id, r)
}

pub(super) fn hit_with_id(ui: &Ui, id: egui::Id, r: Rect) -> Response {
    ui.interact(r, id, Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand)
}

pub(super) fn label(ui: &Ui, r: Rect, text: &str, size: f32, color: Color32) -> Rect {
    ui.painter_at(r).text(
        r.left_center(),
        Align2::LEFT_CENTER,
        tr_str(text).as_ref(),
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
    let id = ui.next_auto_id();
    ui.skip_ahead_auto_ids(1);
    action_with_id(ui, id, r, glyph, tip)
}

pub(super) fn action_with_id(
    ui: &Ui,
    id: egui::Id,
    r: Rect,
    glyph: &str,
    tip: &str,
) -> Response {
    let palette = Palette::get(ui.ctx());
    let response = hit_with_id(ui, id, r);
    let hover = response.hovered() || response.has_focus();
    if hover {
        ui.painter().rect_filled(r, 4, palette.hover);
    }
    let color = match (hover, glyph) {
        (true, "minus" | "trash-2") => palette.danger,
        (true, "rotate-ccw") | (_, "check") => palette.accent,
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
    if response.clicked() {
        crate::trace::ui_trigger("mask_action", tip, glyph);
    }
    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), tr_str(tip).as_ref())
    });
    response.on_hover_text(tr_str(tip).as_ref())
}

pub(super) fn link(ui: &mut Ui, r: Rect, text: &str) -> bool {
    let palette = Palette::get(ui.ctx());
    let response = hit(ui, r);
    response.widget_info(|| {
        egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), tr_str(text).as_ref())
    });
    ui.painter().text(
        r.right_center(),
        Align2::RIGHT_CENTER,
        tr_str(text).as_ref(),
        FontId::proportional(10.),
        if response.hovered() || response.has_focus() {
            palette.accent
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
    Layer,
}

pub(super) fn button(ui: &mut Ui, r: Rect, glyph: &str, text: &str, style: Button) -> Response {
    let galley = button_text(ui, text);
    button_galley(ui, r, glyph, galley, style)
}

pub(super) fn button_with_id(
    ui: &Ui,
    id: egui::Id,
    r: Rect,
    glyph: &str,
    text: &str,
    style: Button,
) -> Response {
    let galley = button_text(ui, text);
    button_galley_with_id(ui, id, r, glyph, galley, style)
}

pub(super) fn button_text(ui: &Ui, text: &str) -> Arc<egui::Galley> {
    ui.painter().layout_no_wrap(
        tr_str(text).into_owned(),
        FontId::proportional(11.),
        Color32::PLACEHOLDER,
    )
}

pub(super) fn button_galley(
    ui: &mut Ui,
    r: Rect,
    glyph: &str,
    galley: Arc<egui::Galley>,
    style: Button,
) -> Response {
    let id = ui.next_auto_id();
    ui.skip_ahead_auto_ids(1);
    button_galley_with_id(ui, id, r, glyph, galley, style)
}

fn button_galley_with_id(
    ui: &Ui,
    id: egui::Id,
    r: Rect,
    glyph: &str,
    galley: Arc<egui::Galley>,
    style: Button,
) -> Response {
    let palette = Palette::get(ui.ctx());
    let response = hit_with_id(ui, id, r);
    let selected = matches!(style, Button::Selected);
    response.widget_info(|| {
        egui::WidgetInfo::selected(
            egui::WidgetType::Button,
            ui.is_enabled(),
            selected,
            galley.text(),
        )
    });
    let hover = response.hovered() || response.has_focus();
    let text = if hover {
        palette.text
    } else {
        palette.secondary
    };
    let (bg, border, fg) = match style {
        Button::Plain => (
            if hover { palette.hover } else { palette.chip_bg },
            if palette.light {
                if hover { palette.strong } else { palette.line_subtle }
            } else {
                Color32::TRANSPARENT
            },
            text,
        ),
        Button::Layer => (
            if hover { palette.hover } else { palette.raised },
            if palette.light {
                if hover { palette.strong } else { palette.line_subtle }
            } else {
                Color32::TRANSPARENT
            },
            text,
        ),
        Button::Selected => (
            palette.chip_selected_bg,
            palette.chip_selected_border,
            if palette.light {
                palette.accent_hover
            } else {
                palette.text
            },
        ),
        Button::Solid => {
            let fill = if hover {
                palette.accent_hover
            } else {
                palette.accent
            };
            (fill, fill, palette.on_accent)
        }
        Button::New => (
            if hover { palette.hover } else { palette.raised },
            if palette.light {
                if hover { palette.strong } else { palette.line_subtle }
            } else {
                Color32::TRANSPARENT
            },
            palette.text,
        ),
    };
    let p = ui.painter_at(r);
    let radius = if r.height() <= 24. {
        style::R_XS
    } else {
        style::R_SM
    };
    let stroke = if border == Color32::TRANSPARENT {
        Stroke::NONE
    } else {
        Stroke::new(1_f32, border)
    };
    p.rect(r, radius, bg, stroke, StrokeKind::Inside);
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
            if glyph == "plus" { palette.accent } else { fg },
        );
    }
    if response.clicked() {
        crate::trace::ui_trigger("mask_button", galley.text().to_owned(), glyph);
    }
    let response = if x + offset + galley.size().x > r.right() {
        response.on_hover_text(galley.text())
    } else {
        response
    };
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
    let mut active = selected;
    palette.segmented(ui, r, ui.id().with("masks-scope-tabs"), &labels, &mut active);
    active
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
