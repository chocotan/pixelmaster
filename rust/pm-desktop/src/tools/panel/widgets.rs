use crate::{adjust, i18n::tr_str, library::widgets::Palette};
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
    let r = row(ui, 22.);
    ui.painter().text(
        r.left_center(),
        Align2::LEFT_CENTER,
        tr_str(text).as_ref(),
        FontId::proportional(12.5),
        Palette::get(ui.ctx()).secondary,
    );
}

pub(super) fn group(ui: &mut Ui, label: &str, body: impl FnOnce(&mut Ui)) {
    ui.add_space(10.);
    adjust::divider(ui, 0.);
    ui.add_space(6.);
    if adjust::disclosure(ui, label, true) {
        ui.push_id(label, body);
    }
}

pub(super) fn pills<T: PartialEq + Copy, const N: usize>(
    ui: &mut Ui,
    value: &mut T,
    options: [(T, &str); N],
) -> bool {
    let p = Palette::get(ui.ctx());
    let rects = cells::<N>(ui, 28., 4.);
    let old = *value;
    for (rect, (id, label)) in rects.into_iter().zip(options) {
        if p.option_pill(ui, rect, label, id == old, true).clicked() {
            *value = id;
        }
    }
    old != *value
}

pub(super) fn segmented_choice<T: PartialEq + Copy, const N: usize>(
    ui: &mut Ui,
    id_salt: &str,
    value: &mut T,
    options: [(T, &str); N],
) -> bool {
    let r = row(ui, 30.);
    let mut active = options
        .iter()
        .position(|(id, _)| id == value)
        .unwrap_or(0);
    let labels = options.map(|(_, label)| label);
    if Palette::get(ui.ctx()).segmented(ui, r, ui.id().with(id_salt), &labels, &mut active) {
        *value = options[active].0;
        true
    } else {
        false
    }
}
