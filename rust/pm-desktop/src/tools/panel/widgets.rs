use crate::{icons, style::ACCENT};
use egui::{
    self, vec2, Align2, Color32, FontId, Rect, Response, Sense, StrokeKind, Ui, WidgetInfo,
    WidgetType,
};

const SURFACE: Color32 = Color32::from_rgb(20, 20, 22);
const BUTTON: Color32 = Color32::from_rgb(34, 34, 40);
const HOVER: Color32 = Color32::from_rgb(44, 44, 52);
pub(super) const BORDER: Color32 = Color32::from_rgb(38, 38, 44);
const SELECTED: Color32 = Color32::from_rgb(45, 24, 32);
const TEXT: Color32 = Color32::from_rgb(236, 236, 239);
pub(super) const LABEL: Color32 = Color32::from_rgb(180, 180, 192);
pub(super) const MUTED: Color32 = Color32::from_rgb(142, 142, 152);

pub(super) fn row(ui: &mut Ui, height: f32) -> Rect {
    ui.allocate_space(vec2(ui.available_width(), height)).1
}

pub(super) fn cells<const N: usize>(ui: &mut Ui, height: f32, gap: f32) -> [Rect; N] {
    let r = row(ui, height);
    let step = (r.width() + gap) / N as f32;
    std::array::from_fn(|i| {
        let mut cell = r;
        cell.min.x += (i as f32 * step).round();
        cell.max.x = r.left() + ((i + 1) as f32 * step - gap).round();
        cell
    })
}

pub(super) fn caption(ui: &mut Ui, text: &str, color: Color32, height: f32) {
    let r = row(ui, height);
    ui.painter().text(
        r.left_center(),
        Align2::LEFT_CENTER,
        text,
        FontId::proportional(11.),
        color,
    );
}

#[derive(Clone, Copy)]
pub(super) enum Kind {
    Choice(bool),
    Sample(bool),
    Auto,
    Align,
    Command,
    History,
}

pub(super) fn button(ui: &Ui, rect: Rect, label: &str, kind: Kind, enabled: bool) -> Response {
    let enabled = enabled && ui.is_enabled();
    let sense = if enabled {
        Sense::click()
    } else {
        Sense::hover()
    };
    let response = ui.interact(rect, ui.make_persistent_id(label), sense);
    let selected = matches!(kind, Kind::Choice(true) | Kind::Sample(true));
    let hover = enabled && (response.hovered() || response.has_focus());
    let (fill, border, color) = if selected {
        (SELECTED, ACCENT, ACCENT)
    } else if matches!(kind, Kind::Choice(_)) {
        (SURFACE, BORDER, if hover { TEXT } else { LABEL })
    } else if matches!(kind, Kind::Auto | Kind::Align) {
        (
            if hover { HOVER } else { Color32::TRANSPARENT },
            Color32::TRANSPARENT,
            if hover { TEXT } else { LABEL },
        )
    } else {
        (
            if hover { HOVER } else { BUTTON },
            if matches!(kind, Kind::History) {
                Color32::TRANSPARENT
            } else {
                BORDER
            },
            TEXT,
        )
    };
    response.widget_info(|| WidgetInfo::selected(WidgetType::Button, enabled, selected, label));
    let mut painter = ui.painter().clone();
    if !enabled && !selected {
        painter.multiply_opacity(0.4);
    }
    let radius = if matches!(kind, Kind::Sample(_))
        || matches!(kind, Kind::Choice(_)) && rect.width() > 50.
    {
        6.
    } else {
        4.
    };
    painter.rect(rect, radius, fill, (1., border), StrokeKind::Inside);
    let font = FontId::proportional(if rect.height() == 30. { 12. } else { 11. });
    let galley = painter.layout_no_wrap(label.to_owned(), font, color);
    let (icon, size, gap) = match (kind, label) {
        (Kind::Sample(_), _) => ("crosshair", 14., 6.),
        (Kind::Align, _) => ("rotate-ccw", 12., 4.),
        (Kind::History, "撤销") => ("undo-2", 12., 4.),
        (Kind::History, "重做") => ("redo-2", 12., 4.),
        _ => ("", 0., 0.),
    };
    let start = rect.center() - vec2((galley.size().x + size + gap) * 0.5, 0.);
    if !icon.is_empty() {
        let r = Rect::from_center_size(start + vec2(size * 0.5, 0.), egui::Vec2::splat(size));
        icons::paint(&painter, r, icon, color);
    }
    painter.galley(
        start + vec2(size + gap, -galley.size().y * 0.5),
        galley,
        color,
    );
    if enabled {
        response.on_hover_cursor(egui::CursorIcon::PointingHand)
    } else {
        response
    }
}

pub(super) fn choices<T: PartialEq + Copy, const N: usize>(
    ui: &mut Ui,
    value: &mut T,
    options: [(T, &str); N],
) -> bool {
    let rects = if N == 2 {
        cells::<N>(ui, 30., 6.)
    } else {
        cells::<N>(ui, 24.67, 4.)
    };
    let old = *value;
    for ((id, label), rect) in options.into_iter().zip(rects) {
        if button(ui, rect, label, Kind::Choice(id == old), true).clicked() {
            *value = id;
        }
    }
    old != *value
}

pub(super) fn switch(ui: &mut Ui, label: &str, on: &mut bool) -> bool {
    let r = row(ui, 26.67);
    let id = ui.make_persistent_id(label);
    let response = ui
        .interact(r, id, Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    if response.clicked() {
        *on = !*on;
    }
    response
        .widget_info(|| WidgetInfo::selected(WidgetType::Checkbox, ui.is_enabled(), *on, label));
    let p = ui.painter();
    p.text(
        r.left_center(),
        Align2::LEFT_CENTER,
        label,
        FontId::proportional(11.),
        LABEL,
    );
    let track = Rect::from_center_size(r.right_center() - vec2(14., 0.), vec2(28., 14.));
    let fill = if *on { ACCENT } else { HOVER };
    let border = if response.has_focus() {
        LABEL
    } else if *on {
        ACCENT
    } else {
        Color32::from_rgb(50, 50, 58)
    };
    p.rect(track, 7., fill, (1., border), StrokeKind::Inside);
    let t = ui.ctx().animate_bool_with_time(id, *on, 0.12);
    p.circle_filled(
        track.left_center() + vec2(7. + 14. * t, 0.),
        5.,
        Color32::WHITE,
    );
    response.clicked()
}
