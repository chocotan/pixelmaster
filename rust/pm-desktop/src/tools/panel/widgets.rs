use crate::{
    adjust,
    i18n::tr_str,
    library::widgets::Palette,
    widgets::{button, Look},
};
use egui::{vec2, Align2, FontId, Rect, Ui};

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

pub(super) fn caption(ui: &mut Ui, text: &str) {
    let r = row(ui, 24.);
    ui.painter().text(
        r.left_center(),
        Align2::LEFT_CENTER,
        tr_str(text).as_ref(),
        FontId::proportional(13.),
        Palette::get(ui.ctx()).secondary,
    );
}

pub(super) fn group(ui: &mut Ui, label: &str, body: impl FnOnce(&mut Ui)) {
    ui.add_space(12.);
    adjust::divider(ui, 0.);
    ui.add_space(8.);
    if adjust::disclosure(ui, label, true) {
        ui.push_id(label, body);
    }
}

pub(super) fn choices<T: PartialEq + Copy, const N: usize>(
    ui: &mut Ui,
    value: &mut T,
    options: [(T, &str); N],
) -> bool {
    let r = row(ui, 36.);
    ui.painter()
        .rect_filled(r, 7, Palette::get(ui.ctx()).raised);
    let inner = r.shrink(3.);
    let step = inner.width() / N as f32;
    let old = *value;
    for (i, (id, label)) in options.into_iter().enumerate() {
        let rect = inner
            .with_min_x(inner.left() + i as f32 * step)
            .with_max_x(inner.left() + (i + 1) as f32 * step);
        let look = if id == old { Look::Segment } else { Look::Flat };
        if button(ui, rect, "", label, "", look).clicked() {
            *value = id;
        }
    }
    old != *value
}
