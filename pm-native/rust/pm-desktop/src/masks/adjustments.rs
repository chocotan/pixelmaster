use super::{record_key, targets, widgets::*, AI_RECORDS};
use crate::adjust;
use egui::{vec2, Rect, Ui};
use pm_engine::{
    project::{CurveBank, PhotoEntry},
    AdjustParams, PM_LOCAL_ADJUSTMENT_HSL_VALUES as HSL,
};
use pm_render_contract::{local_adjustment_record, LOCAL_ADJUSTMENT_VALUE_COUNT as CONTROLS};

const LABELS: [&str; CONTROLS] = [
    "曝光",
    "对比度",
    "亮度",
    "高光",
    "阴影",
    "白场",
    "黑场",
    "纹理",
    "清晰度",
    "去朦胧",
    "鲜艳度",
    "饱和度",
];

fn legacy(p: &AdjustParams, record: usize) -> bool {
    record < AI_RECORDS
        && p.lt_semantic.round() >= 0.
        && local_adjustment_record(p.lt_mask.round() as u8, p.lt_semantic.round() as u8)
            == Some(record)
}

// The renderer falls back to legacy scalar controls only for an empty bank row.
fn values(p: &AdjustParams, record: usize) -> [f32; CONTROLS] {
    let row = &p.lt_adjustment_bank[record * CONTROLS..][..CONTROLS];
    if legacy(p, record) && row.iter().all(|v| v.abs() <= f32::EPSILON) {
        [
            p.lt_exposure,
            p.lt_contrast,
            p.lt_brightness,
            p.lt_highlights,
            p.lt_shadows,
            p.lt_whites,
            p.lt_blacks,
            p.lt_texture,
            p.lt_clarity,
            p.lt_dehaze,
            p.lt_vibrance,
            p.lt_saturation,
        ]
    } else {
        row.try_into().unwrap()
    }
}

pub(super) fn active(photo: &PhotoEntry, record: usize) -> bool {
    let p = &photo.params;
    photo.local_masks.get(record_key(record)).is_some()
        || p.lt_curve_active[record] != 0
        || photo.local_curves.contains_key(&(record as u8))
        || values(p, record)
            .iter()
            .chain(&p.lt_hsl_bank[record * HSL..][..HSL])
            .any(|v| v.abs() > f32::EPSILON)
}

fn store(p: &mut AdjustParams, record: usize, controls: [f32; CONTROLS]) {
    p.lt_adjustment_bank[record * CONTROLS..][..CONTROLS].copy_from_slice(&controls);
    if legacy(p, record) {
        p.lt_mask = 0.;
        p.lt_semantic = 0.;
    }
}

pub(super) fn clear(photo: &mut PhotoEntry, record: usize) {
    store(&mut photo.params, record, [0.; CONTROLS]);
    photo.params.lt_hsl_bank[record * HSL..][..HSL].fill(0.);
    photo.params.lt_curve_active[record] = 0;
    photo.local_curves.remove(&(record as u8));
}

pub(super) fn duplicate(photo: &mut PhotoEntry, src: usize, dst: usize) {
    let controls = values(&photo.params, src);
    clear(photo, dst);
    let p = &mut photo.params;
    store(p, dst, controls);
    p.lt_hsl_bank
        .copy_within(src * HSL..(src + 1) * HSL, dst * HSL);
    p.lt_curve_active[dst] = p.lt_curve_active[src];
    if let Some(curves) = photo.local_curves.get(&(src as u8)).cloned() {
        photo.local_curves.insert(dst as u8, curves);
    }
}

fn header(ui: &mut Ui, title: &str, open: &mut bool) -> bool {
    let palette = Palette::get(ui.ctx());
    let r = row(ui, 38.);
    let toggle = hit(ui, r.with_max_x(r.right() - 24.));
    if toggle.clicked() {
        *open = !*open;
    }
    if toggle.hovered() || toggle.has_focus() {
        ui.painter().rect_filled(r, 0, palette.raised);
    }
    icon(
        ui,
        r.with_max_x(r.left() + 14.),
        if *open {
            "chevron-down"
        } else {
            "chevron-right"
        },
        14.,
        palette.subtle,
    );
    label(ui, r.with_min_x(r.left() + 20.), title, 12., palette.text);
    let reset = Rect::from_center_size(r.right_center() - vec2(11., 0.), vec2(22., 22.));
    action(ui, reset, "rotate-ccw", &format!("重置{title}")).clicked()
}

pub(super) fn panel(
    ui: &mut Ui,
    photo: &mut PhotoEntry,
    record: usize,
    open: &mut [bool; 4],
    axis: &mut usize,
) -> bool {
    let palette = Palette::get(ui.ctx());
    let key = record as u8;
    line(ui);
    let r = row(ui, 35.);
    label(
        ui,
        r.with_max_x(r.right() - 52.),
        &format!("局部调节 · {}", targets::title(photo, record)),
        11.,
        palette.text,
    );
    let reset = hit(ui, r.with_min_x(r.right() - 46.)).on_hover_text("重置当前蒙版局部参数");
    let color = if reset.hovered() || reset.has_focus() {
        accent_text(palette)
    } else {
        palette.secondary
    };
    icon(
        ui,
        Rect::from_center_size(r.right_center() - vec2(32., 0.), vec2(12., 12.)),
        "rotate-ccw",
        12.,
        color,
    );
    label(ui, r.with_min_x(r.right() - 21.), "重置", 10., color);
    line(ui);
    let p = &mut photo.params;
    let mut controls = values(p, record);
    let hsl = &mut p.lt_hsl_bank[record * HSL..][..HSL];
    let mut changed = false;
    for (idx, title) in ["颜色", "影调", "曲线", "HSL"].into_iter().enumerate() {
        ui.push_id(title, |ui| {
            let clear_section = header(ui, title, &mut open[idx]);
            let show = open[idx];
            if !show && !clear_section {
                line(ui);
                return;
            }
            if show {
                ui.add_space(2.);
            }
            match idx {
                0 | 1 => {
                    let range = if idx == 0 { 10..CONTROLS } else { 0..10 };
                    for i in range {
                        if clear_section && controls[i] != 0. {
                            controls[i] = 0.;
                            changed = true;
                        }
                        if show {
                            changed |= if i == 0 {
                                adjust::local_exposure(ui, &mut controls[i])
                            } else {
                                adjust::slider(
                                    ui,
                                    LABELS[i],
                                    &mut controls[i],
                                    -100.0..=100.,
                                    0.,
                                    0,
                                )
                            };
                            ui.add_space(4.);
                        }
                    }
                }
                2 => {
                    if clear_section {
                        changed |= photo.local_curves.remove(&key).is_some()
                            || p.lt_curve_active[record] != 0;
                        p.lt_curve_active[record] = 0;
                    }
                    if show {
                        const IDENTITY: [(f32, f32); 2] = [(0., 0.), (1., 1.)];
                        let mut new_bank: Option<CurveBank> = None;
                        let bank = match photo.local_curves.get_mut(&key) {
                            Some(bank) => bank,
                            None => new_bank.insert(std::array::from_fn(|_| IDENTITY.to_vec())),
                        };
                        if adjust::curves(ui, bank) {
                            if bank.iter().all(|curve| curve.as_slice() == IDENTITY) {
                                photo.local_curves.remove(&key);
                                p.lt_curve_active[record] = 0;
                            } else {
                                if let Some(bank) = new_bank {
                                    photo.local_curves.insert(key, bank);
                                }
                                p.lt_curve_active[record] = 1;
                            }
                            changed = true;
                        }
                    }
                }
                _ => {
                    if clear_section {
                        changed |= hsl.iter().any(|&v| v != 0.);
                        hsl.fill(0.);
                    }
                    if show {
                        *axis = tabs(ui, ["色相", "饱和度", "明亮度"], *axis);
                        ui.add_space(6.);
                        ui.push_id(*axis, |ui| {
                            for (sector, row) in hsl.chunks_exact_mut(3).enumerate() {
                                changed |= adjust::hsl_channel(ui, sector, *axis, &mut row[*axis]);
                                ui.add_space(2.);
                            }
                        });
                    }
                }
            }
            if show {
                ui.add_space(10.);
            }
            line(ui);
        });
    }
    if reset.clicked() {
        changed |= controls.iter().chain(hsl.iter()).any(|&v| v != 0.)
            || p.lt_curve_active[record] != 0
            || photo.local_curves.contains_key(&key);
        if changed {
            clear(photo, record);
        }
    } else if changed {
        store(p, record, controls);
    }
    if changed {
        sync_snapshot(photo);
    }
    changed
}

// Keep the project's record fields and undo snapshots in sync with the banks.
pub(super) fn sync_snapshot(photo: &mut PhotoEntry) {
    let local = std::mem::take(&mut photo.local_curves);
    let curves = std::mem::take(&mut photo.curves);
    photo.set_editor_snapshot(photo.params, curves, &local);
}
