use super::{pro_grading, record_key, targets, widgets::*, AI_RECORDS};
use crate::{
    adjust,
    canvas::HistogramBins,
    i18n::{is_en, tr, tr_str},
};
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
    "色温",
    "色调",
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
            0.,
            0.,
        ]
    } else {
        row.try_into().unwrap()
    }
}

pub(super) fn has_adjustments(photo: &PhotoEntry, record: usize) -> bool {
    let p = &photo.params;
    p.lt_curve_active[record] != 0
        || photo.local_curves.contains_key(&(record as u8))
        || !photo.local_pro_grading_for(record as u8).is_neutral()
        || values(p, record)
            .iter()
            .chain(&p.lt_hsl_bank[record * HSL..][..HSL])
            .any(|v| v.abs() > f32::EPSILON)
}

pub(super) fn active(photo: &PhotoEntry, record: usize) -> bool {
    if record < AI_RECORDS {
        pm_engine::project::local_record(record_key(record)).is_some() && has_adjustments(photo, record)
    } else {
        photo.local_masks.get(record_key(record)).is_some() || has_adjustments(photo, record)
    }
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
    photo.set_local_pro_grading_for(record as u8, Default::default());
    // Resetting the banks must not delete names, templates or unknown record
    // fields. Explicit removal deletes the record in apply_edit.
}

pub(super) fn duplicate(photo: &mut PhotoEntry, src: usize, dst: usize) {
    let controls = values(&photo.params, src);
    let pro = photo.local_pro_grading_for(src as u8);
    clear(photo, dst);
    let p = &mut photo.params;
    store(p, dst, controls);
    p.lt_hsl_bank
        .copy_within(src * HSL..(src + 1) * HSL, dst * HSL);
    p.lt_curve_active[dst] = p.lt_curve_active[src];
    if let Some(curves) = photo.local_curves.get(&(src as u8)).cloned() {
        photo.local_curves.insert(dst as u8, curves);
    }
    photo.set_local_pro_grading_for(dst as u8, pro);
}

fn header(ui: &mut Ui, title: &str, open: &mut bool, modified: bool) -> bool {
    let palette = Palette::get(ui.ctx());
    let r = row(ui, 38.);
    let toggle = hit_with_id(
        ui,
        ui.id().with("section-toggle"),
        r.with_max_x(r.right() - 26.),
    );
    toggle.widget_info(|| {
        egui::WidgetInfo::labeled(
            egui::WidgetType::Button,
            ui.is_enabled(),
            tr_str(title).as_ref(),
        )
    });
    if toggle.clicked() {
        *open = !*open;
        crate::trace::ui_trigger(
            "local_section",
            title,
            if *open { "open" } else { "close" },
        );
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
    let text_rect = label(
        ui,
        r.with_min_x(r.left() + 20.),
        title,
        12.,
        if modified { palette.text } else { palette.secondary },
    );
    if modified {
        ui.painter().circle_filled(
            egui::pos2(text_rect.right() + 7., r.center().y),
            2.6,
            palette.accent,
        );
    }
    if modified {
        let reset = Rect::from_center_size(r.right_center() - vec2(11., 0.), vec2(22., 22.));
        let tip = if is_en() {
            format!("Reset {}", tr_str(title))
        } else {
            format!("重置{title}")
        };
        action_with_id(ui, ui.id().with("section-reset"), reset, "rotate-ccw", &tip).clicked()
    } else {
        false
    }
}

pub(super) fn panel(
    ui: &mut Ui,
    photo: &mut PhotoEntry,
    record: usize,
    open: &mut [bool; 7],
    axis: &mut usize,
    histogram: Option<&HistogramBins>,
) -> bool {
    let palette = Palette::get(ui.ctx());
    let key = record as u8;
    let any_modified = has_adjustments(photo, record);
    line(ui);
    let r = row(ui, 35.);
    let target_title = targets::title(photo, record);
    let title_text = if is_en() {
        format!("Local · {}", tr_str(&target_title))
    } else {
        format!("局部调节 · {target_title}")
    };
    let title_rect = label(
        ui,
        r.with_max_x(r.right() - if is_en() { 62. } else { 56. }),
        &title_text,
        11.,
        palette.text,
    );
    if any_modified {
        ui.painter().circle_filled(
            egui::pos2(
                (title_rect.right() + 6.).min(r.right() - if is_en() { 60. } else { 54. }),
                r.center().y,
            ),
            2.5,
            palette.accent,
        );
    }
    let reset_clicked = if any_modified {
        let reset_w = if is_en() { 54. } else { 48. };
        let reset = hit_with_id(
            ui,
            ui.id().with("local-reset-all"),
            r.with_min_x(r.right() - reset_w),
        )
        .on_hover_text(tr("重置当前蒙版局部参数"));
        reset.widget_info(|| {
            egui::WidgetInfo::labeled(
                egui::WidgetType::Button,
                ui.is_enabled(),
                tr("重置当前蒙版局部参数"),
            )
        });
        let color = if reset.hovered() || reset.has_focus() {
            palette.accent
        } else {
            palette.secondary
        };
        icon(
            ui,
            Rect::from_center_size(
                r.right_center() - vec2(if is_en() { 40. } else { 32. }, 0.),
                vec2(12., 12.),
            ),
            "rotate-ccw",
            12.,
            color,
        );
        label(
            ui,
            r.with_min_x(r.right() - if is_en() { 29. } else { 21. }),
            "重置",
            10.,
            color,
        );
        reset.clicked()
    } else {
        false
    };
    line(ui);
    let mut pro_entry = photo.local_pro_grading_for(key);
    let mut pro_changed = false;
    let p = &mut photo.params;
    let mut controls = values(p, record);
    let hsl = &mut p.lt_hsl_bank[record * HSL..][..HSL];
    let mut changed = false;
    for (idx, title) in [
        "影调",
        "颜色",
        "HSL",
        "曲线",
        "点颜色",
        "3D LUT",
        "细节",
    ]
    .into_iter()
    .enumerate()
    {
        ui.push_id(title, |ui| {
            let section_modified = match idx {
                0 => controls[0..10].iter().any(|v| v.abs() > f32::EPSILON),
                1 => controls[10..CONTROLS].iter().any(|v| v.abs() > f32::EPSILON),
                2 => hsl.iter().any(|v| v.abs() > f32::EPSILON),
                3 => p.lt_curve_active[record] != 0 || photo.local_curves.contains_key(&key),
                4 => pro_entry.has_point_color() || !pro_entry.point_colors.is_empty(),
                5 => pro_entry.has_lut(),
                _ => pro_entry.has_detail(),
            };
            let clear_section = header(ui, title, &mut open[idx], section_modified);
            let show = open[idx];
            if !show && !clear_section {
                line(ui);
                return;
            }
            if show {
                ui.add_space(2.);
            }
            match idx {
                0 => {
                    for i in 0..10 {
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
                1 => {
                    const COLOR_SLIDERS: [(usize, &[u32]); 4] = [
                        (12, &[0x4b7be5, 0x8c8c96, 0xf5a623]),
                        (13, &[0x4ec978, 0x8c8c96, 0xe064c8]),
                        (10, &[0x6a6a74, 0x50a8e8, 0xe59c3c]),
                        (11, &[0x6a6a74, 0xe05a5a, 0xf5b841]),
                    ];
                    for (i, colors) in COLOR_SLIDERS {
                        if clear_section && controls[i] != 0. {
                            controls[i] = 0.;
                            changed = true;
                        }
                        if show {
                            changed |= adjust::beauty_slider_colored(
                                ui,
                                LABELS[i],
                                &mut controls[i],
                                -100.0..=100.,
                                0.,
                                colors,
                                false,
                                None,
                            );
                            ui.add_space(4.);
                        }
                    }
                }
                2 => {
                    if clear_section {
                        changed |= hsl.iter().any(|&v| v != 0.);
                        hsl.fill(0.);
                    }
                    if show {
                        let axis_dirty = [0usize, 1, 2].map(|a| {
                            hsl.chunks_exact(3).any(|row| row[a].abs() > f32::EPSILON)
                        });
                        let labels = [
                            if axis_dirty[0] { "色相 ·" } else { "色相" },
                            if axis_dirty[1] { "饱和度 ·" } else { "饱和度" },
                            if axis_dirty[2] { "明亮度 ·" } else { "明亮度" },
                        ];
                        *axis = tabs(ui, labels, *axis);
                        ui.add_space(6.);
                        ui.push_id(*axis, |ui| {
                            for (sector, row) in hsl.chunks_exact_mut(3).enumerate() {
                                changed |= adjust::hsl_channel(ui, sector, *axis, &mut row[*axis]);
                                ui.add_space(2.);
                            }
                        });
                    }
                }
                3 => {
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
                        if adjust::curves(ui, bank, histogram) {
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
                4 => {
                    if clear_section && !pro_entry.point_colors.is_empty() {
                        pro_entry.point_colors.clear();
                        pro_changed = true;
                    }
                    if show && pro_grading::point_color_section(ui, record, &mut pro_entry) {
                        pro_changed = true;
                    }
                }
                5 => {
                    if clear_section && pro_entry.has_lut() {
                        pro_entry.lut_3d = Default::default();
                        pro_changed = true;
                    }
                    if show && pro_grading::lut3d_section(ui, record, &mut pro_entry.lut_3d) {
                        pro_changed = true;
                    }
                }
                _ => {
                    if clear_section && (pro_entry.has_detail() || !pro_entry.blend_mode.is_normal()) {
                        pro_entry.detail = Default::default();
                        pro_entry.blend_mode = Default::default();
                        pro_changed = true;
                    }
                    if show && pro_grading::detail_section(ui, record, &mut pro_entry.detail) {
                        pro_changed = true;
                    }
                    if show && pro_grading::blend_mode_section(ui, record, &mut pro_entry.blend_mode) {
                        pro_changed = true;
                    }
                }
            }
            if show {
                ui.add_space(10.);
            }
            line(ui);
        });
    }
    if reset_clicked {
        changed = true;
        clear(photo, record);
    } else {
        if changed {
            store(p, record, controls);
        }
        if pro_changed {
            photo.set_local_pro_grading_for(key, pro_entry);
            changed = true;
        }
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
