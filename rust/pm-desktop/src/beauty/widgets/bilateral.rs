//! Shared linked/split editing for absolute controls and compatible flat recipes.
use super::{chip_button, swatch_cell};
use crate::beauty::{
    availability::AvailabilityContext,
    schema::{BilateralPair, Control, Kind},
};
use crate::{
    adjust,
    i18n::{is_en, tr, tr_str},
    icons,
    library::widgets::Palette,
};
use egui::{vec2, Align2, CursorIcon, FontId, Rect, Sense, Ui};
use pm_engine::AdjustParams;

pub(super) fn render(
    ui: &mut Ui,
    avail: AvailabilityContext<'_>,
    c: &Control,
    p: &mut AdjustParams,
    mut pair: BilateralPair,
    comparing: bool,
    show_sides: bool,
    reason: Option<String>,
) -> Option<&'static str> {
    let enabled = avail.is_enabled(c, reason.as_deref()) && !comparing;
    // Searching for a single side should not change linkage in the regular panel.
    let id = ui.id().with(("unlink", show_sides));
    let mut split =
        pair.left != pair.right || ui.data(|d| d.get_temp::<bool>(id)).unwrap_or(show_sides);
    let modified = c.is_modified(p);
    let row = ui.add_enabled_ui(enabled, |ui| {
        ui.add_space(4.);
        let toggle_w = if is_en() { 78. } else { 72. };
        let top = ui.available_rect_before_wrap().right_top();
        let toggle = Rect::from_min_size(top + vec2(-toggle_w, 1.), vec2(toggle_w, 20.));
        let linked = toggle.with_max_x(toggle.left() + (toggle_w - 2.) * 0.5);
        let separate = toggle.with_min_x(linked.right() + 2.);
        let mut changed = false;
        if swatch_cell(ui, linked, "联动", None, !split) && split {
            split = false;
            changed = pair.left != pair.right;
            pair.link_to_left();
        }
        if swatch_cell(ui, separate, "分侧", None, split) {
            split = true;
        }
        ui.data_mut(|d| d.insert_temp(id, split));

        // Retain the original full control name and one row for linked scalar fields.
        let compact = !split && c.absolute.is_none();
        if !compact && header_reset(ui, c, toggle, modified, comparing) {
            c.reset(p);
            ui.data_mut(|d| d.remove::<bool>(id));
            pair.left = c.default_value();
            return true;
        }
        if split {
            changed |= edit_sides(ui, c, &mut pair, comparing);
        } else {
            let overall = ui.push_id("linked", |ui| {
                if compact {
                    ui.set_width((ui.available_width() - toggle_w - 8.).max(1.));
                }
                edit_value(
                    ui,
                    c,
                    if compact { c.label } else { "整体" },
                    &mut pair.left,
                    comparing,
                )
            });
            if overall.inner {
                pair.link_to_left();
                changed = true;
            }
        }
        if changed {
            c.write_pair(p, pair);
        }
        changed
    });
    if enabled {
        crate::trace::qa_rect(ui, row.response.id, c.key, row.response.rect);
        crate::trace::qa_value(ui, row.response.id, c.key, pair.left);
    }
    if let Some(reason) = &reason {
        row.response.on_hover_text(tr_str(reason));
    }
    // A retired feature can be cleared without re-enabling its effect.
    if !comparing
        && modified
        && avail.show_unavailable_reset(c, reason.as_deref())
        && chip_button(ui, "归零复位", false, None)
    {
        c.reset(p);
        ui.data_mut(|d| d.remove::<bool>(id));
        return Some(c.label);
    }
    row.inner.then_some(c.label)
}

fn edit_value(
    ui: &mut Ui,
    c: &Control,
    label: &'static str,
    value: &mut f32,
    comparing: bool,
) -> bool {
    if matches!(c.kind, Kind::Switch) {
        let mut checked = *value > 0.5;
        if adjust::switch(ui, label, &mut checked, None) && !comparing {
            *value = if checked { c.max } else { c.min };
            return true;
        }
        return false;
    }
    adjust::beauty_slider(
        ui,
        label,
        value,
        c.min..=c.max,
        c.default_value(),
        comparing,
        None,
    )
}

fn edit_sides(ui: &mut Ui, c: &Control, pair: &mut BilateralPair, comparing: bool) -> bool {
    let labels = c.absolute.map_or(["左", "右"], |binding| binding.labels);
    let mut changed = false;
    for (index, value) in [&mut pair.left, &mut pair.right].into_iter().enumerate() {
        let child = c.children.get(index);
        let label = child.map_or(labels[index], |side| side.label);
        let slider = ui.push_id(index, |ui| edit_value(ui, c, label, value, comparing));
        changed |= slider.inner;
        if let Some(child) = child.filter(|_| ui.is_enabled() && !comparing) {
            crate::trace::qa_rect(ui, slider.response.id, child.key, slider.response.rect);
            crate::trace::qa_value(ui, slider.response.id, child.key, *value);
        }
    }
    changed
}

fn header_reset(ui: &mut Ui, c: &Control, toggle: Rect, modified: bool, comparing: bool) -> bool {
    let palette = Palette::get(ui.ctx());
    let header = ui.allocate_space(vec2(ui.available_width(), 22.)).1;
    let show_reset = modified && !comparing;
    let title = header.with_max_x(toggle.left() - if show_reset { 30. } else { 6. });
    ui.painter().with_clip_rect(title).text(
        header.left_center(),
        Align2::LEFT_CENTER,
        tr(c.label),
        FontId::proportional(13.),
        if !ui.is_enabled() {
            palette.muted
        } else if modified {
            palette.text
        } else {
            palette.secondary
        },
    );
    if !show_reset {
        return false;
    }
    let reset_rect = Rect::from_center_size(toggle.left_center() - vec2(14., 0.), vec2(20., 20.));
    let response = ui
        .interact(reset_rect, ui.id().with("abs-reset"), Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand)
        .on_hover_text(if is_en() {
            format!("Reset {}", tr(c.label))
        } else {
            format!("重置{}", c.label)
        });
    icons::paint(
        ui.painter(),
        reset_rect.shrink(4.),
        "rotate-ccw",
        if response.hovered() {
            palette.accent
        } else {
            palette.secondary
        },
    );
    response.clicked()
}
