//! Standalone Mask Inspector UI sections for Advanced Local Grading:
//! - Local Point Color (`局部点颜色`, up to 4 targeted Oklab LCh swatches per mask)
//! - Local 3D LUT (`局部 3D LUT`, built-in `.cube` presets + custom `.cube` file loader + strength)
//! - Local Detail (`局部细节`: Sharpness / Radius / Masking / Luma Denoise / Chroma Denoise / De-Moire)

use std::path::Path;

use egui::{pos2, vec2, Align2, Color32, FontId, Pos2, Rect, Stroke, Ui};
use pm_engine::{
    cube_lut::BUILTIN_LOCAL_LUT_PRESETS,
    local_pro_grading::{
        LocalBlendMode, LocalDetailParams, LocalLut3DRef, LocalPointColor, LocalProGradingRecord,
        MAX_LOCAL_POINT_COLORS,
    },
    point_color::PointColor,
};
use rfd::FileDialog;

use super::widgets::{button, button_with_id, cell, hit, percent, row, Button, Palette};
use crate::{
    adjust,
    i18n::{is_en, tr},
};

const fn pack_rgb([r, g, b]: [u8; 3]) -> u32 {
    ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
}

const fn srgb8_color([r, g, b]: [u8; 3]) -> Color32 {
    Color32::from_rgb(r, g, b)
}

const QUICK_SWATCH_TARGETS: [(&str, [f32; 3]); 6] = [
    ("天空蓝", [0.34, 0.62, 0.90]),
    ("绿植", [0.28, 0.62, 0.30]),
    ("暖肤", [0.85, 0.66, 0.56]),
    ("红调", [0.80, 0.25, 0.26]),
    ("金黄", [0.88, 0.72, 0.28]),
    ("冷青", [0.24, 0.64, 0.68]),
];

fn paint_local_point_swatch(
    ui: &Ui,
    center: Pos2,
    radius: f32,
    point: LocalPointColor,
    border: Color32,
) {
    let pc = point.as_point_color();
    let src = srgb8_color(pc.source_srgb8());
    if point.is_neutral() {
        ui.painter()
            .circle(center, radius, src, Stroke::new(1.0_f32, border));
    } else {
        let dst = srgb8_color(pc.shifted_srgb8());
        let left_clip = Rect::from_min_max(
            pos2(center.x - radius - 1., center.y - radius - 1.),
            pos2(center.x, center.y + radius + 1.),
        );
        let right_clip = Rect::from_min_max(
            pos2(center.x, center.y - radius - 1.),
            pos2(center.x + radius + 1., center.y + radius + 1.),
        );
        ui.painter()
            .with_clip_rect(left_clip)
            .circle_filled(center, radius, src);
        ui.painter()
            .with_clip_rect(right_clip)
            .circle_filled(center, radius, dst);
        ui.painter()
            .circle_stroke(center, radius, Stroke::new(1.0_f32, border));
    }
}

/// Render the Local Point Color (`局部点颜色`, up to 4 swatches) section for the active mask.
pub(super) fn point_color_section(
    ui: &mut Ui,
    record: usize,
    entry: &mut LocalProGradingRecord,
) -> bool {
    let palette = Palette::get(ui.ctx());
    let mut changed = false;
    let count = entry.point_colors.len().min(MAX_LOCAL_POINT_COLORS);

    // Quick-add studio target swatches (one-click target creation + up to 4 swatches per mask).
    let add_hint = if is_en() {
        format!("Quick-Add Color Target ({count}/{MAX_LOCAL_POINT_COLORS})")
    } else {
        format!("快速添加目标颜色 ({count}/{MAX_LOCAL_POINT_COLORS})")
    };
    let cap_row = row(ui, 16.);
    ui.painter().text(
        cap_row.left_center(),
        Align2::LEFT_CENTER,
        &add_hint,
        FontId::proportional(10.),
        palette.subtle,
    );

    let chip_row = row(ui, 24.);
    let can_add = count < MAX_LOCAL_POINT_COLORS;
    for (idx, &(name, rgb)) in QUICK_SWATCH_TARGETS.iter().enumerate() {
        let r = cell(chip_row, idx, QUICK_SWATCH_TARGETS.len());
        let resp = hit(ui, r).on_hover_text(tr(name));
        resp.widget_info(|| {
            egui::WidgetInfo::labeled(egui::WidgetType::Button, ui.is_enabled(), tr(name))
        });
        let fill = if resp.hovered() && can_add {
            palette.hover
        } else {
            palette.inset
        };
        let border = if resp.hovered() && can_add {
            palette.accent
        } else {
            palette.line
        };
        ui.painter()
            .rect(r, 4, fill, (1., border), egui::StrokeKind::Inside);
        let swatch = Color32::from_rgb(
            (rgb[0] * 255.0).round() as u8,
            (rgb[1] * 255.0).round() as u8,
            (rgb[2] * 255.0).round() as u8,
        );
        ui.painter().circle(
            r.center(),
            5.5,
            swatch,
            Stroke::new(1.0_f32, Color32::from_white_alpha(if can_add { 90 } else { 30 })),
        );
        if resp.clicked() && can_add {
            entry.point_colors.push(LocalPointColor::from_srgb(rgb));
            let active_id = ui.id().with(("local-point-active", record));
            ui.data_mut(|d| d.insert_temp(active_id, entry.point_colors.len() - 1));
            crate::trace::ui_trigger("local_point_color", format!("add:{name}"), "pipette");
            changed = true;
        }
    }
    ui.add_space(4.);

    if entry.point_colors.is_empty() {
        return changed;
    }

    let active_id = ui.id().with(("local-point-active", record));
    let mut active = ui
        .data(|d| d.get_temp::<usize>(active_id))
        .unwrap_or(0)
        .min(entry.point_colors.len() - 1);

    let swatch_border = if palette.light {
        palette.strong
    } else {
        Color32::from_white_alpha(72)
    };

    // Swatch selector pill row (#1..#4)
    let pill_row = row(ui, 26.);
    for i in 0..entry.point_colors.len() {
        let r = cell(pill_row, i, MAX_LOCAL_POINT_COLORS);
        let resp = hit(ui, r);
        if resp.clicked() {
            active = i;
            crate::trace::ui_trigger("local_point_color", format!("select:{}", i + 1), "swatch");
        }
        let (bg, border, fg) = if active == i {
            (palette.selected, palette.accent, palette.accent)
        } else {
            (palette.inset, palette.line, palette.text)
        };
        ui.painter()
            .rect(r, 4, bg, (1., border), egui::StrokeKind::Inside);
        paint_local_point_swatch(
            ui,
            r.left_center() + vec2(12., 0.),
            6.0,
            entry.point_colors[i],
            swatch_border,
        );
        ui.painter().text(
            pos2(r.left() + 22., r.center().y),
            Align2::LEFT_CENTER,
            format!("#{}", i + 1),
            FontId::proportional(10.5),
            fg,
        );
        if !entry.point_colors[i].is_neutral() {
            ui.painter().circle_filled(
                pos2(r.right() - 6., r.center().y),
                2.2,
                palette.accent,
            );
        }
    }

    // Active swatch readout + Reset / Delete actions
    ui.add_space(4.);
    let bar = row(ui, 24.);
    let pt = entry.point_colors[active];
    let readout = format!(
        "#{} · L{:.0} C{:.0} H{:.0}°",
        active + 1,
        pt.lum * 100.0,
        pt.chroma * 100.0,
        pt.hue.rem_euclid(360.0),
    );
    ui.painter().text(
        bar.left_center(),
        Align2::LEFT_CENTER,
        readout,
        FontId::monospace(9.5),
        palette.secondary,
    );

    let del_w = if is_en() { 58. } else { 48. };
    let del_rect = Rect::from_min_size(pos2(bar.right() - del_w, bar.top()), vec2(del_w, 22.));
    if button_with_id(
        ui,
        ui.id().with(("point-delete", record, active)),
        del_rect,
        "trash-2",
        "删除",
        Button::Plain,
    )
    .clicked()
    {
        entry.point_colors.remove(active);
        let next = active.saturating_sub(1);
        ui.data_mut(|d| d.insert_temp(active_id, next));
        return true;
    }
    let rst_w = if is_en() { 56. } else { 48. };
    let rst_rect = Rect::from_min_size(
        pos2(del_rect.left() - rst_w - 4., bar.top()),
        vec2(rst_w, 22.),
    );
    if !pt.is_neutral()
        && button_with_id(
            ui,
            ui.id().with(("point-reset", record, active)),
            rst_rect,
            "rotate-ccw",
            "重置",
            Button::Plain,
        )
        .clicked()
    {
        let s = &mut entry.point_colors[active];
        s.hue_shift = 0.0;
        s.sat_shift = 0.0;
        s.lum_shift = 0.0;
        s.variance = 0.0;
        changed = true;
    }

    ui.data_mut(|d| d.insert_temp(active_id, active));
    let v = &mut entry.point_colors[active];
    let base_h = v.hue.to_radians();
    let hue_l = v.lum.clamp(0.22, 0.86);
    let hue_c = v.chroma.max(0.08);
    let hue_track = [
        pack_rgb(PointColor::oklab_lch_to_srgb8(hue_l, hue_c, base_h - 0.5)),
        pack_rgb(PointColor::oklab_lch_to_srgb8(hue_l, hue_c, base_h - 0.25)),
        pack_rgb(PointColor::oklab_lch_to_srgb8(hue_l, hue_c, base_h)),
        pack_rgb(PointColor::oklab_lch_to_srgb8(hue_l, hue_c, base_h + 0.25)),
        pack_rgb(PointColor::oklab_lch_to_srgb8(hue_l, hue_c, base_h + 0.5)),
    ];
    let sat_track = [
        pack_rgb(PointColor::oklab_lch_to_srgb8(hue_l, 0.0, base_h)),
        pack_rgb(PointColor::oklab_lch_to_srgb8(hue_l, hue_c * 0.5, base_h)),
        pack_rgb(PointColor::oklab_lch_to_srgb8(hue_l, hue_c, base_h)),
        pack_rgb(PointColor::oklab_lch_to_srgb8(hue_l, hue_c * 1.5, base_h)),
        pack_rgb(PointColor::oklab_lch_to_srgb8(hue_l, hue_c * 2.0, base_h)),
    ];
    let lum_c = v.chroma.max(0.0);
    let lum_track = [
        pack_rgb(PointColor::oklab_lch_to_srgb8(
            (v.lum - 0.20).clamp(0.04, 0.96),
            lum_c,
            base_h,
        )),
        pack_rgb(PointColor::oklab_lch_to_srgb8(
            v.lum.clamp(0.04, 0.96),
            lum_c,
            base_h,
        )),
        pack_rgb(PointColor::oklab_lch_to_srgb8(
            (v.lum + 0.20).clamp(0.04, 0.96),
            lum_c,
            base_h,
        )),
    ];

    ui.add_space(4.);
    ui.push_id(("local-point-sliders", record, active), |ui| {
        changed |= adjust::beauty_slider_colored(
            ui,
            "色相偏移",
            &mut v.hue_shift,
            -100.0..=100.0,
            0.0,
            &hue_track,
            false,
            None,
        );
        ui.add_space(2.);
        changed |= adjust::beauty_slider_colored(
            ui,
            "饱和度偏移",
            &mut v.sat_shift,
            -100.0..=100.0,
            0.0,
            &sat_track,
            false,
            None,
        );
        ui.add_space(2.);
        changed |= adjust::beauty_slider_colored(
            ui,
            "明度偏移",
            &mut v.lum_shift,
            -100.0..=100.0,
            0.0,
            &lum_track,
            false,
            None,
        );
        ui.add_space(2.);
        let mut uniformity = v.uniformity();
        if adjust::slider(ui, "色彩均匀度", &mut uniformity, -100.0..=100.0, 0.0, 0) {
            v.set_uniformity(uniformity);
            changed = true;
        }
        ui.add_space(4.);
        changed |= adjust::slider(ui, "选区总范围", &mut v.range, 0.0..=100.0, 50.0, 0);
        ui.add_space(2.);
        changed |= adjust::slider(ui, "色相容差", &mut v.hue_range, 0.0..=100.0, 50.0, 0);
        ui.add_space(2.);
        changed |= adjust::slider(ui, "饱和度容差", &mut v.sat_range, 0.0..=100.0, 50.0, 0);
        ui.add_space(2.);
        changed |= adjust::slider(ui, "明度容差", &mut v.lum_range, 0.0..=100.0, 50.0, 0);
    });
    changed
}

/// Render the Local 3D LUT (`局部 3D LUT`) section for the active mask.
pub(super) fn lut3d_section(ui: &mut Ui, record: usize, lut: &mut LocalLut3DRef) -> bool {
    let palette = Palette::get(ui.ctx());
    let mut changed = false;

    // 2-column grid of built-in .cube 3D LUT presets
    for chunk in BUILTIN_LOCAL_LUT_PRESETS.chunks(2) {
        let r = row(ui, 26.);
        for (col, preset) in chunk.iter().enumerate() {
            let active = lut.path.as_deref() == Some(preset.id);
            let label = if is_en() {
                preset.label_en
            } else {
                preset.label_zh
            };
            let style = if active {
                Button::Selected
            } else {
                Button::Plain
            };
            if button(ui, cell(r, col, 2), "", label, style).clicked() {
                if active {
                    lut.path = None;
                } else {
                    lut.path = Some(preset.id.to_owned());
                    if lut.strength <= 1e-4 {
                        lut.strength = 1.0;
                    }
                }
                crate::trace::ui_trigger("local_lut3d", preset.id, "lut");
                changed = true;
            }
        }
        ui.add_space(4.);
    }

    // Load custom .cube file button + Clear button
    let action_row = row(ui, 28.);
    let has_path = lut.path.as_deref().is_some_and(|p| !p.trim().is_empty());
    let load_rect = if has_path {
        action_row.with_max_x(action_row.right() - 56.)
    } else {
        action_row
    };
    if button(ui, load_rect, "folder", "加载 .cube 3D LUT", Button::New).clicked() {
        if let Some(picked) = FileDialog::new()
            .add_filter(
                "3D LUT (.cube / HaldCLUT .png)",
                &["cube", "CUBE", "png", "PNG"],
            )
            .add_filter("3D LUT (.cube)", &["cube", "CUBE"])
            .add_filter("HaldCLUT (.png)", &["png", "PNG"])
            .pick_file()
        {
            lut.path = Some(picked.to_string_lossy().into_owned());
            if lut.strength <= 1e-4 {
                lut.strength = 1.0;
            }
            crate::trace::ui_trigger("local_lut3d", "load_cube", "folder");
            changed = true;
        }
    }
    if has_path {
        let clear_rect = Rect::from_min_max(
            pos2(load_rect.right() + 4., action_row.top()),
            action_row.max,
        );
        if button_with_id(
            ui,
            ui.id().with(("local-lut-clear", record)),
            clear_rect,
            "",
            "清除",
            Button::Plain,
        )
        .clicked()
        {
            lut.path = None;
            changed = true;
        }
    }

    if let Some(path) = lut.path.as_deref().filter(|p| !p.trim().is_empty()) {
        ui.add_space(4.);
        let display_name = if let Some(preset) = BUILTIN_LOCAL_LUT_PRESETS
            .iter()
            .find(|p| p.id == path)
        {
            if is_en() {
                preset.label_en.to_owned()
            } else {
                preset.label_zh.to_owned()
            }
        } else {
            Path::new(path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(path)
                .to_owned()
        };
        let info_row = row(ui, 18.);
        ui.painter().text(
            info_row.left_center(),
            Align2::LEFT_CENTER,
            format!("LUT · {display_name}"),
            FontId::proportional(10.),
            palette.accent,
        );
        ui.push_id(("local-lut-strength", record), |ui| {
            changed |= percent(ui, "LUT 强度", &mut lut.strength, 0.0, 100.0);
        });
    }
    changed
}

/// Render the Local Detail (`局部细节`: Sharpness / Denoise / De-Moire) section for the active mask.
pub(super) fn detail_section(ui: &mut Ui, record: usize, detail: &mut LocalDetailParams) -> bool {
    let mut changed = false;
    ui.push_id(("local-detail-sliders", record), |ui| {
        changed |= adjust::slider(ui, "局部锐化", &mut detail.sharpness, 0.0..=100.0, 0.0, 0);
        ui.add_space(3.);
        ui.add_enabled_ui(detail.sharpness > 0.5, |ui| {
            changed |= adjust::slider(
                ui,
                "锐化半径",
                &mut detail.sharpness_radius,
                0.5..=3.0,
                1.0,
                1,
            );
            ui.add_space(3.);
            changed |= adjust::slider(
                ui,
                "锐化蒙版",
                &mut detail.sharpness_masking,
                0.0..=100.0,
                25.0,
                0,
            );
        });
        ui.add_space(4.);
        changed |= adjust::slider(
            ui,
            "局部明度降噪",
            &mut detail.denoise_luma,
            0.0..=100.0,
            0.0,
            0,
        );
        ui.add_space(3.);
        changed |= adjust::slider(
            ui,
            "局部色彩降噪",
            &mut detail.denoise_chroma,
            0.0..=100.0,
            0.0,
            0,
        );
        ui.add_space(3.);
        changed |= adjust::slider(
            ui,
            "局部去摩尔纹",
            &mut detail.moire,
            0.0..=100.0,
            0.0,
            0,
        );
    });
    changed
}

pub(super) fn blend_mode_section(
    ui: &mut Ui,
    record: usize,
    mode: &mut LocalBlendMode,
) -> bool {
    let mut val = (*mode as u8) as f32;
    let labels = ["正常", "明度", "颜色", "柔光", "正片叠底", "滤色"];
    let mut changed = false;
    ui.push_id(("local-blend-mode", record), |ui| {
        if crate::adjust::select(ui, "混合模式", &mut val, &labels) {
            let idx = (val.round() as usize).min(LocalBlendMode::ALL.len() - 1);
            let next = LocalBlendMode::ALL[idx];
            if *mode != next {
                *mode = next;
                changed = true;
            }
        }
    });
    changed
}
