use std::f32::consts::TAU;

use super::{amount, gradient, signed, slider, toggle, widgets::*};
use egui::{
    self, pos2, vec2, Align2, Color32, CursorIcon, FontId, Pos2, Rect, Sense, Stroke, Ui,
};
use pm_engine::{point_color::PointColor, AdjustParams};

const fn pack_rgb([r, g, b]: [u8; 3]) -> u32 {
    ((r as u32) << 16) | ((g as u32) << 8) | (b as u32)
}

const fn srgb8_color([r, g, b]: [u8; 3]) -> Color32 {
    Color32::from_rgb(r, g, b)
}

fn tabs_with_dots(ui: &mut Ui, names: &[&str], modified: &[bool], _segmented: bool) -> usize {
    let palette = Palette::get(ui.ctx());
    let id = ui.make_persistent_id(names);
    let max_idx = names.len().saturating_sub(1);
    let mut active = ui.data(|d| d.get_temp::<usize>(id)).unwrap_or(0).min(max_idx);
    let outer = row(ui, 28.);
    if palette.segmented(ui, outer, id.with("seg"), names, &mut active) {
        ui.data_mut(|d| d.insert_temp(id, active));
    }
    let inner = outer.shrink(2.0);
    let seg_w = (inner.width() / names.len().max(1) as f32).max(0.0);
    for (i, _) in names.iter().enumerate() {
        if *modified.get(i).unwrap_or(&false) && i != active {
            let right = if i + 1 == names.len() {
                inner.right()
            } else {
                inner.left() + (i + 1) as f32 * seg_w
            };
            ui.painter().circle_filled(
                pos2(right - 5.5, inner.top() + 5.5),
                2.2,
                palette.accent,
            );
        }
    }
    active
}

pub(crate) fn hsl_channel(ui: &mut Ui, sector: usize, axis: usize, value: &mut f32) -> bool {
    const TRACKS: [(&str, [u32; 3], [u32; 3]); 8] = [
        (
            "红色",
            [0xd94df0, 0xe05a5a, 0xe88b44],
            [0x2a1818, 0x964040, 0xf0b8b8],
        ),
        (
            "橙色",
            [0xe05a5a, 0xe88b44, 0xe3c94b],
            [0x2b1e14, 0xa2622e, 0xf5caa0],
        ),
        (
            "黄色",
            [0xe88b44, 0xe3c94b, 0x72c258],
            [0x292512, 0x9d8c2e, 0xf4ea9c],
        ),
        (
            "绿色",
            [0xc6c948, 0x61bd68, 0x45b5aa],
            [0x152818, 0x3f8645, 0xa9e6af],
        ),
        (
            "青色",
            [0x61bd68, 0x45b5aa, 0x4d8fe3],
            [0x122625, 0x32857d, 0xa3eae3],
        ),
        (
            "蓝色",
            [0x45b5aa, 0x4d8fe3, 0x7e64e0],
            [0x131f30, 0x3767a6, 0xa7ccfa],
        ),
        (
            "紫色",
            [0x4d8fe3, 0x8c62d6, 0xd45b9e],
            [0x1e162d, 0x66469e, 0xcab2f4],
        ),
        (
            "洋红色",
            [0x8c62d6, 0xd45b9e, 0xe05a5a],
            [0x2b1522, 0x9a3f71, 0xf2afd3],
        ),
    ];
    let (label, hue, lum) = TRACKS[sector];
    let sat = [0x68686e, hue[1]];
    let colors: &[u32] = match axis {
        0 => &hue,
        1 => &sat,
        _ => &lum,
    };
    gradient(ui, label, value, colors)
}

pub(super) fn hsl(ui: &mut Ui, p: &mut AdjustParams) -> bool {
    let bw = p.bw_enabled > 0.5;
    let palette = Palette::get(ui.ctx());
    ui.spacing_mut().item_spacing.y = 6.;
    let mut changed = false;
    if bw {
        ui.push_id("hsl-bw", |ui| {
            ui.spacing_mut().item_spacing.y = 2.;
            for (i, v) in p.bw_mix.iter_mut().enumerate() {
                changed |= hsl_channel(ui, i, 2, v);
            }
        });
    } else {
        let mod_axes = [
            p.hsl.iter().any(|ch| ch[0].abs() > 1e-3),
            p.hsl.iter().any(|ch| ch[1].abs() > 1e-3),
            p.hsl.iter().any(|ch| ch[2].abs() > 1e-3),
            false,
        ];
        let tab = tabs_with_dots(ui, &["色相", "饱和度", "明亮度", "全部"], &mod_axes, true);
        if tab < 3 {
            ui.push_id(("hsl-single", tab), |ui| {
                ui.spacing_mut().item_spacing.y = 2.;
                for i in 0..p.hsl.len() {
                    changed |= hsl_channel(ui, i, tab, &mut p.hsl[i][tab]);
                }
            });
        } else {
            const AXIS_NAMES: [&str; 3] = ["色相", "饱和度", "明亮度"];
            for (axis, axis_name) in AXIS_NAMES.into_iter().enumerate() {
                if axis > 0 {
                    divider(ui, 0.);
                }
                let header = row(ui, 20.);
                ui.painter().text(
                    header.left_center(),
                    Align2::LEFT_CENTER,
                    crate::i18n::tr(axis_name),
                    FontId::proportional(11.),
                    palette.secondary,
                );
                if mod_axes[axis] {
                    let reset_rect =
                        Rect::from_center_size(header.right_center() - vec2(9., 0.), vec2(18., 18.));
                    if reset_button(
                        ui,
                        reset_rect,
                        ui.id().with(("hsl-axis-reset", axis)),
                        axis_name,
                        true,
                    ) {
                        for ch in &mut p.hsl {
                            if ch[axis] != 0.0 {
                                ch[axis] = 0.0;
                                changed = true;
                            }
                        }
                    }
                }
                ui.push_id(("hsl-all", axis), |ui| {
                    ui.spacing_mut().item_spacing.y = 2.;
                    for i in 0..p.hsl.len() {
                        changed |= hsl_channel(ui, i, axis, &mut p.hsl[i][axis]);
                    }
                });
            }
        }
    }
    changed | toggle(ui, "黑白混合", &mut p.bw_enabled)
}

pub(super) fn calibration(ui: &mut Ui, p: &mut AdjustParams) -> bool {
    let mut changed = false;
    let mut cv = f32::from(p.calibration_version.min(1));
    if super::select(ui, "校准域", &mut cv, &["经典显示域", "线性三原色 v2"]) {
        p.calibration_version = cv.round().clamp(0.0, 1.0) as u8;
        changed = true;
    }
    if p.calibration_version != 0
        && [
            p.calib_rh, p.calib_rs, p.calib_gh, p.calib_gs, p.calib_bh, p.calib_bs,
        ]
        .iter()
        .all(|v| v.abs() <= 1e-4)
    {
        ui.weak(crate::i18n::tr("调整下方三原色滑块后生效"));
    }
    let palette = Palette::get(ui.ctx());
    for (idx, (label, tint, hue, h, s)) in [
        (
            "红原色",
            0xe06c6a,
            [0xc855d8, 0xe05a5a, 0xe88b44],
            &mut p.calib_rh,
            &mut p.calib_rs,
        ),
        (
            "绿原色",
            0x7bc48b,
            [0xd8c848, 0x61bd68, 0x45b5aa],
            &mut p.calib_gh,
            &mut p.calib_gs,
        ),
        (
            "蓝原色",
            0x74a2de,
            [0x45b5aa, 0x4d8fe3, 0x8c62d6],
            &mut p.calib_bh,
            &mut p.calib_bs,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        ui.add_space(if idx == 0 { 4. } else { 6. });
        let title = row(ui, 18.);
        ui.painter().text(
            title.left_center(),
            Align2::LEFT_CENTER,
            crate::i18n::tr(label),
            FontId::proportional(11.),
            if palette.light {
                rgb(tint).lerp_to_gamma(palette.text, 0.42)
            } else {
                rgb(tint)
            },
        );
        if (*h).abs() > 1e-3 || (*s).abs() > 1e-3 {
            let reset_rect =
                Rect::from_center_size(title.right_center() - vec2(9., 0.), vec2(18., 18.));
            if reset_button(
                ui,
                reset_rect,
                ui.id().with(("calib-reset", idx)),
                label,
                true,
            ) {
                *h = 0.0;
                *s = 0.0;
                changed = true;
            }
        }
        ui.push_id(("calib-primary", idx), |ui| {
            changed |= gradient(ui, "色相", h, &hue);
            changed |= gradient(ui, "饱和度", s, &[0x585860, hue[1]]);
        });
    }
    changed
}

fn grading_chip_color(values: [f32; 3], neutral: Color32) -> Color32 {
    let sat = (values[1] / 100.).clamp(0., 1.);
    if sat <= 1e-3 {
        return neutral;
    }
    let hsva = egui::ecolor::Hsva::new(
        values[0].rem_euclid(360.) / 360.,
        (0.25 + 0.75 * sat).clamp(0., 1.),
        0.92,
        1.,
    );
    Color32::from(hsva)
}

pub(super) fn grading(ui: &mut Ui, p: &mut AdjustParams) -> bool {
    let palette = Palette::get(ui.ctx());
    ui.spacing_mut().item_spacing.y = 8.;
    let modified = std::array::from_fn::<bool, 4, _>(|i| {
        p.color_grading[i].iter().any(|&v| v.abs() > 1e-3)
    });
    let band_names = ["暗部", "中灰", "亮部", "偏移"];
    let band = tabs_with_dots(ui, &band_names, &modified, false);

    // Compact 4-band color-chip status strip so retouchers can inspect all 4 wheels at a glance.
    let strip = row(ui, 16.);
    let pitch = (strip.width() + 4.) / 4.;
    let tab_id = ui.make_persistent_id(&band_names[..]);
    for (i, &name) in band_names.iter().enumerate() {
        let cell = Rect::from_min_size(
            strip.min + vec2(pitch * i as f32, 0.),
            vec2(pitch - 4., strip.height()),
        );
        let r = button(ui, cell, ui.id().with(("grade-chip", i)), crate::i18n::tr(name));
        if r.clicked() {
            ui.data_mut(|d| d.insert_temp(tab_id, i));
        }
        ui.painter().rect(
            cell,
            crate::style::R_XS,
            if i == band {
                palette.chip_selected_bg
            } else {
                palette.chip_bg
            },
            if i == band {
                Stroke::new(1.0_f32, palette.chip_selected_border)
            } else if palette.light {
                Stroke::new(1.0_f32, palette.line_subtle)
            } else {
                Stroke::NONE
            },
            egui::StrokeKind::Inside,
        );
        let vals = p.color_grading[i];
        let chip_col = grading_chip_color(vals, palette.muted);
        ui.painter()
            .circle_filled(cell.left_center() + vec2(8., 0.), 3.8, chip_col);
        let summary = if vals[1].abs() <= 0.5 && vals[2].abs() <= 0.5 {
            "—".to_owned()
        } else if vals[2].abs() > 0.5 {
            format!("S{:.0} L{:+.0}", vals[1], vals[2])
        } else {
            format!("{:.0}°/{:.0}", vals[0].rem_euclid(360.), vals[1])
        };
        ui.painter().text(
            pos2(cell.left() + 15., cell.center().y),
            Align2::LEFT_CENTER,
            summary,
            FontId::monospace(8.5),
            if modified[i] {
                palette.secondary
            } else {
                palette.muted
            },
        );
    }

    let values = &mut p.color_grading[band];
    let mut changed = ui.push_id(("grade-wheel", band), |ui| wheel(ui, values)).inner;
    ui.push_id(band, |ui| {
        ui.spacing_mut().item_spacing.y = 0.;
        divider(ui, 0.);
        ui.add_space(4.);
        changed |= signed(ui, "明度", &mut values[2]);
        changed |= amount(ui, "混合", &mut p.grading_blending, 50.);
        changed |= signed(ui, "平衡", &mut p.grading_balance);
        if disclosure(ui, "精细调整", false) {
            changed |= slider(ui, "色相 °", &mut values[0], 0.0..=360.0, 0., 0);
            changed |= amount(ui, "饱和度", &mut values[1], 0.);
        }
    });
    changed
}

fn wheel(ui: &mut Ui, values: &mut [f32; 3]) -> bool {
    const RADIUS: f32 = 52.0;
    let palette = Palette::get(ui.ctx());
    let before = *values;
    let center = row(ui, 128.).center();
    let rect = Rect::from_center_size(center, vec2(128., 128.));
    let wheel_id = ui.id().with("wheel");
    let drag_id = wheel_id.with("drag-anchor");
    let r = ui
        .interact(rect, wheel_id, Sense::click_and_drag())
        .on_hover_cursor(CursorIcon::Crosshair);
    let mods = ui.input(|i| i.modifiers);
    let shift = mods.shift;
    let alt = mods.alt;

    if r.double_clicked() {
        // Reset Hue & Saturation only; preserve Luminance (`values[2]`) which has its own slider.
        values[0] = 0.0;
        values[1] = 0.0;
        ui.data_mut(|d| d.remove::<(Pos2, [f32; 2], bool, bool)>(drag_id));
    } else if r.drag_started() {
        if let Some(pos) = ui
            .input(|i| i.pointer.press_origin())
            .or_else(|| r.interact_pointer_pos())
        {
            if !shift && !alt {
                let delta = pos - center;
                if delta.length_sq() > 1e-4 {
                    values[0] = (-delta.y).atan2(delta.x).to_degrees().rem_euclid(360.);
                }
                values[1] = (delta.length() / RADIUS * 100.).clamp(0., 100.);
            }
            ui.data_mut(|d| d.insert_temp(drag_id, (pos, [values[0], values[1]], shift, alt)));
        }
    } else if r.dragged() || r.drag_stopped() {
        if let Some(pos) = r.interact_pointer_pos() {
            let mut state = ui
                .data(|d| d.get_temp::<(Pos2, [f32; 2], bool, bool)>(drag_id))
                .unwrap_or((pos, [values[0], values[1]], shift, alt));
            if state.2 != shift || state.3 != alt {
                state = (pos, [values[0], values[1]], shift, alt);
                ui.data_mut(|d| d.insert_temp(drag_id, state));
            }
            let (anchor_pos, [anchor_hue, anchor_sat], _, _) = state;
            if shift {
                // Shift: lock Hue, fine-adjust Saturation radially along the locked hue ray.
                let ray = egui::Vec2::angled(-anchor_hue.to_radians());
                let radial_px = (pos - anchor_pos).dot(ray);
                values[0] = anchor_hue;
                values[1] = (anchor_sat + radial_px * 0.35 / RADIUS * 100.).clamp(0., 100.);
            } else if alt {
                // Alt: lock Saturation, rotate Hue cleanly around the wheel center.
                let delta = pos - center;
                if delta.length_sq() > 4.0 {
                    values[0] = (-delta.y).atan2(delta.x).to_degrees().rem_euclid(360.);
                }
                values[1] = anchor_sat;
            } else {
                let delta = pos - center;
                if delta.length_sq() > 1e-4 {
                    values[0] = (-delta.y).atan2(delta.x).to_degrees().rem_euclid(360.);
                }
                values[1] = (delta.length() / RADIUS * 100.).clamp(0., 100.);
            }
            if r.drag_stopped() {
                ui.data_mut(|d| d.remove::<(Pos2, [f32; 2], bool, bool)>(drag_id));
            }
        }
    } else if r.clicked() {
        if let Some(pos) = r.interact_pointer_pos() {
            let delta = pos - center;
            if delta.length_sq() > 1e-4 {
                values[0] = (-delta.y).atan2(delta.x).to_degrees().rem_euclid(360.);
            }
            values[1] = (delta.length() / RADIUS * 100.).clamp(0., 100.);
        }
    }

    let hue = values[0].to_radians();
    let sat = (values[1] / 100.).clamp(0., 1.);
    let lum = values[2] / 100.;
    if ui.is_rect_visible(rect) {
        const STOPS: [u32; 7] = [
            0xff3b3b, 0xff45d8, 0x5c6bff, 0x38e2ff, 0x45e86a, 0xffe245, 0xff3b3b,
        ];
        let mut mesh = egui::Mesh::default();
        for n in 0..=96_u32 {
            let dir = egui::Vec2::angled(n as f32 * TAU / 96.);
            let i = (n as usize / 16).min(5);
            let color = rgb(STOPS[i]).lerp_to_gamma(rgb(STOPS[i + 1]), n as f32 / 16. - i as f32);
            mesh.colored_vertex(center + dir * 50., color);
            mesh.colored_vertex(center + dir * 54., color);
            if n > 0 {
                let k = n * 2;
                mesh.add_triangle(k - 2, k - 1, k);
                mesh.add_triangle(k, k - 1, k + 1);
            }
        }
        let painter = ui.painter();
        painter.add(mesh);
        let stroke = Stroke::new(
            1.0_f32,
            if palette.light {
                palette.strong
            } else {
                Color32::from_white_alpha(41)
            },
        );
        painter.circle_stroke(center, RADIUS, stroke);
        for v in [vec2(RADIUS, 0.), vec2(0., RADIUS)] {
            painter.line_segment([center - v, center + v], stroke);
        }
        let pointer = center + egui::Vec2::angled(-hue) * (sat * RADIUS);
        painter.line_segment(
            [center, pointer],
            Stroke::new(
                1.2_f32,
                if palette.light {
                    palette.secondary
                } else {
                    Color32::from_white_alpha(166)
                },
            ),
        );
        painter.circle(
            pointer,
            4.5,
            grading_chip_color(*values, Color32::WHITE),
            Stroke::new(1.5_f32, rgb(0x18181a)),
        );
    }
    r.on_hover_text(crate::i18n::tr(
        "拖动调整色相与饱和度 · Shift 锁定色相微调饱和度 · Alt 锁定饱和度旋转色相 · 双击重置色相与饱和度",
    ));

    let channel = |angle: f32| angle.cos() * sat * 0.5 + lum;
    ui.add_space(-2.);
    let readout = row(ui, 38.5);
    let pitch = (readout.width() + 6.) / 4.;
    for (i, (tag, val, bg, fg)) in [
        ("Y", lum, 0xeaeaef, 0x141416),
        ("R", channel(hue), 0xdc2626, 0xffffff),
        ("G", channel(hue - TAU / 3.), 0x22c55e, 0x141416),
        ("B", channel(hue + TAU / 3.), 0x2563eb, 0xffffff),
    ]
    .into_iter()
    .enumerate()
    {
        let cell = Rect::from_min_size(
            readout.min + vec2(i as f32 * pitch, 0.),
            vec2(pitch - 6., 21.),
        );
        ui.painter().rect(
            cell,
            crate::style::R_XS,
            palette.chip_bg,
            if palette.light {
                Stroke::new(1.0_f32, palette.line_subtle)
            } else {
                Stroke::NONE
            },
            egui::StrokeKind::Inside,
        );
        ui.painter().text(
            cell.center(),
            Align2::CENTER_CENTER,
            format!("{val:.2}"),
            FontId::monospace(10.),
            palette.text,
        );
        let strip = Rect::from_min_size(cell.min + vec2(0., 23.), vec2(cell.width(), 15.5));
        ui.painter().rect_filled(strip, 4, rgb(bg));
        ui.painter().text(
            strip.center(),
            Align2::CENTER_CENTER,
            tag,
            FontId::proportional(9.),
            rgb(fg),
        );
    }
    before != *values
}

fn paint_point_swatch(ui: &Ui, center: Pos2, radius: f32, point: PointColor, border: Color32) {
    let src = srgb8_color(point.source_srgb8());
    if point.is_neutral() {
        ui.painter()
            .circle(center, radius, src, Stroke::new(1.0_f32, border));
    } else {
        let dst = srgb8_color(point.shifted_srgb8());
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

fn draw_point_range_preview(ui: &mut Ui, point: PointColor) {
    let palette = Palette::get(ui.ctx());
    let w = point.words();
    let base_l = w[0].clamp(0.0, 1.0);
    let base_c = w[1].max(0.0);
    let base_h = w[2];
    let hue_hw = w[7];
    let chroma_hw = w[8];
    let lum_hw = w[9];

    let outer = row(ui, 42.);
    box_fill(ui, outer, palette.inset, palette.line);
    let inner = outer.shrink2(vec2(6., 4.));
    let row_h = 9.0;
    let gap = 3.5;
    let label_w = 14.0;
    const STEPS: usize = 36;

    for (axis_idx, tag) in [(0usize, "H"), (1usize, "C"), (2usize, "L")] {
        let y = inner.top() + axis_idx as f32 * (row_h + gap);
        let label_pos = pos2(inner.left(), y + row_h * 0.5);
        ui.painter().text(
            label_pos,
            Align2::LEFT_CENTER,
            tag,
            FontId::monospace(9.),
            palette.subtle,
        );
        let bar = Rect::from_min_size(
            pos2(inner.left() + label_w, y),
            vec2((inner.width() - label_w).max(24.), row_h),
        );
        let mut mesh = egui::Mesh::default();
        for s in 0..=STEPS {
            let t = s as f32 / STEPS as f32;
            let x = bar.left() + bar.width() * t;
            let (col_rgb, weight) = match axis_idx {
                0 => {
                    // Display ±1.6 rad (~±92°) around sampled hue.
                    let dh = (t - 0.5) * 3.2;
                    let u = (dh.abs() / hue_hw.max(1e-4)).clamp(0.0, 1.5);
                    let falloff = if u >= 1.0 {
                        0.0
                    } else if u <= 0.5 {
                        1.0
                    } else {
                        0.5 + 0.5 * ((u - 0.5) * 2.0 * std::f32::consts::PI).cos()
                    };
                    (
                        PointColor::oklab_lch_to_srgb8(
                            base_l.clamp(0.24, 0.86),
                            base_c.max(0.08),
                            base_h + dh,
                        ),
                        falloff,
                    )
                }
                1 => {
                    // Display Chroma 0.0 .. 0.32.
                    let c = t * 0.32;
                    let u = ((c - base_c).abs() / chroma_hw.max(1e-4)).clamp(0.0, 1.5);
                    let falloff = if u >= 1.0 {
                        0.0
                    } else if u <= 0.5 {
                        1.0
                    } else {
                        0.5 + 0.5 * ((u - 0.5) * 2.0 * std::f32::consts::PI).cos()
                    };
                    (
                        PointColor::oklab_lch_to_srgb8(base_l.clamp(0.22, 0.88), c, base_h),
                        falloff,
                    )
                }
                _ => {
                    // Display Oklab L 0.0 .. 1.0.
                    let l = t;
                    let u = ((l - base_l).abs() / lum_hw.max(1e-4)).clamp(0.0, 1.5);
                    let falloff = if u >= 1.0 {
                        0.0
                    } else if u <= 0.5 {
                        1.0
                    } else {
                        0.5 + 0.5 * ((u - 0.5) * 2.0 * std::f32::consts::PI).cos()
                    };
                    (PointColor::oklab_lch_to_srgb8(l, base_c, base_h), falloff)
                }
            };
            let color = palette
                .inset
                .lerp_to_gamma(srgb8_color(col_rgb), 0.16 + 0.84 * weight);
            mesh.colored_vertex(pos2(x, bar.top()), color);
            mesh.colored_vertex(pos2(x, bar.bottom()), color);
            if s > 0 {
                let k = (s * 2) as u32;
                mesh.add_triangle(k - 2, k - 1, k);
                mesh.add_triangle(k, k - 1, k + 1);
            }
        }
        ui.painter().add(mesh);
        ui.painter().rect_stroke(
            bar,
            2,
            Stroke::new(0.8_f32, palette.line),
            egui::StrokeKind::Inside,
        );

        // Draw center sample tick and outer feather boundary ticks.
        let (center_t, lo_t, hi_t) = match axis_idx {
            0 => (
                0.5,
                (0.5 - hue_hw / 3.2).clamp(0.0, 1.0),
                (0.5 + hue_hw / 3.2).clamp(0.0, 1.0),
            ),
            1 => (
                (base_c / 0.32).clamp(0.0, 1.0),
                ((base_c - chroma_hw) / 0.32).clamp(0.0, 1.0),
                ((base_c + chroma_hw) / 0.32).clamp(0.0, 1.0),
            ),
            _ => (
                base_l,
                (base_l - lum_hw).clamp(0.0, 1.0),
                (base_l + lum_hw).clamp(0.0, 1.0),
            ),
        };
        for edge_t in [lo_t, hi_t] {
            let ex = bar.left() + bar.width() * edge_t;
            ui.painter().line_segment(
                [pos2(ex, bar.top()), pos2(ex, bar.bottom())],
                Stroke::new(1.0_f32, Color32::from_white_alpha(150)),
            );
        }
        let cx = bar.left() + bar.width() * center_t;
        ui.painter().line_segment(
            [pos2(cx, bar.top() - 0.5), pos2(cx, bar.bottom() + 0.5)],
            Stroke::new(1.6_f32, Color32::WHITE),
        );
    }
    ui.interact(outer, ui.id().with("point-range-viz"), Sense::hover())
        .on_hover_text(crate::i18n::tr(
            "Oklab 选区与羽化窗口预览（H 色相 / C 彩度 / L 明度；白线为取样中心，两侧竖线为羽化边界）",
        ));
}

pub(super) fn points(ui: &mut Ui, p: &mut AdjustParams, picking: &mut bool) -> bool {
    let palette = Palette::get(ui.ctx());
    let limit = p.point_colors.len();
    let count = (p.point_count as usize).min(limit);
    let point_picking = *picking && super::color_pick_target(ui.ctx()) == super::ColorPickTarget::PointColor;
    let label = if point_picking {
        crate::i18n::tr("取消取样").to_owned()
    } else if crate::i18n::is_en() {
        format!("Sample Point Color ({count}/{limit})")
    } else {
        format!("吸管取样点颜色 ({count}/{limit})")
    };
    let bounds = row(ui, 32.);
    let look = if point_picking {
        crate::widgets::Look::Active
    } else if count < limit {
        crate::widgets::Look::Box
    } else {
        crate::widgets::Look::Off
    };
    let hint = if count >= limit && !point_picking {
        "已达到点颜色选区上限"
    } else {
        ""
    };
    if crate::widgets::button(ui, bounds, "pipette", &label, hint, look).clicked() {
        if point_picking {
            *picking = false;
        } else if count < limit {
            super::set_color_pick_target(ui.ctx(), super::ColorPickTarget::PointColor);
            *picking = true;
        }
    }
    if point_picking {
        ui.label(crate::i18n::tr("点击照片取色，Esc 取消"));
    }
    let id = ui.id().with("point");
    let (previous, selected) = ui
        .data(|d| d.get_temp::<(usize, usize)>(id))
        .unwrap_or((count, 0));
    if count == 0 {
        ui.data_mut(|d| d.remove::<(usize, usize)>(id));
        return false;
    }
    let mut active = if count > previous {
        count - 1
    } else {
        selected.min(count - 1)
    };

    let swatch_border = if palette.light {
        palette.strong
    } else {
        Color32::from_white_alpha(72)
    };
    let mut line = Rect::NOTHING;
    let mut remove = None;
    let mut reset_shifts = None;

    // Non-overlapping swatch selector pills: clicking anywhere on a pill selects it cleanly
    // without risking accidental deletion on a cramped 18px inline trash icon.
    for (i, &point) in p.point_colors[..count].iter().enumerate() {
        if i % 4 == 0 {
            line = row(ui, 26.);
        }
        let pitch = (line.width() + 6.) / 4.;
        let rect = Rect::from_min_size(
            line.min + vec2((i % 4) as f32 * pitch, 0.),
            vec2(pitch - 6., 26.),
        );
        let name = format!("#{}", i + 1);
        let pill = button(ui, rect, id.with(("pill", i)), &name);
        if pill.clicked() {
            active = i;
        }
        pill.context_menu(|ui| {
            if ui
                .add_enabled(
                    !point.is_neutral(),
                    egui::Button::new(crate::i18n::tr("重置该选区偏移")),
                )
                .clicked()
            {
                reset_shifts = Some(i);
                ui.close_menu();
            }
            if ui.button(crate::i18n::tr("删除该点颜色选区")).clicked() {
                remove = Some(i);
                ui.close_menu();
            }
        });
        if active == i {
            ui.painter().rect(
                rect,
                crate::style::R_SM,
                palette.chip_selected_bg,
                Stroke::new(1.0_f32, palette.chip_selected_border),
                egui::StrokeKind::Inside,
            );
        } else {
            ui.painter().rect(
                rect,
                crate::style::R_SM,
                palette.chip_bg,
                if palette.light {
                    Stroke::new(1.0_f32, palette.line_subtle)
                } else {
                    Stroke::NONE
                },
                egui::StrokeKind::Inside,
            );
        }
        paint_point_swatch(
            ui,
            rect.left_center() + vec2(12.5, 0.),
            6.5,
            point,
            swatch_border,
        );
        ui.painter().text(
            pos2(rect.left() + 24., rect.center().y),
            Align2::LEFT_CENTER,
            name,
            FontId::proportional(10.5),
            if active == i {
                palette.accent
            } else {
                palette.text
            },
        );
        if !point.is_neutral() {
            ui.painter().circle_filled(
                pos2(rect.right() - 6., rect.center().y),
                2.2,
                palette.accent,
            );
        }
    }

    // Dedicated active-swatch info & action bar with generous hit targets.
    let active_bar = row(ui, 26.);
    let active_point = p.point_colors[active];
    paint_point_swatch(
        ui,
        active_bar.left_center() + vec2(8., 0.),
        6.5,
        active_point,
        swatch_border,
    );
    let readout = format!(
        "#{} · L{:.0} C{:.0} H{:.0}°",
        active + 1,
        active_point.lum * 100.,
        active_point.chroma * 100.,
        active_point.hue.rem_euclid(360.)
    );
    ui.painter().text(
        active_bar.left_center() + vec2(19., 0.),
        Align2::LEFT_CENTER,
        readout,
        FontId::monospace(9.5),
        palette.secondary,
    );
    let del_w = if crate::i18n::is_en() { 64. } else { 54. };
    let del_rect = Rect::from_min_size(
        pos2(active_bar.right() - del_w, active_bar.top() + 1.),
        vec2(del_w, 24.),
    );
    if crate::widgets::button(
        ui,
        del_rect,
        "trash-2",
        "删除",
        "删除当前选中的点颜色选区",
        crate::widgets::Look::Box,
    )
    .clicked()
    {
        remove = Some(active);
    }
    let rst_w = if crate::i18n::is_en() { 60. } else { 56. };
    let rst_rect = Rect::from_min_size(
        pos2(del_rect.left() - rst_w - 6., active_bar.top() + 1.),
        vec2(rst_w, 24.),
    );
    let rst_look = if !active_point.is_neutral() {
        crate::widgets::Look::Box
    } else {
        crate::widgets::Look::Off
    };
    if crate::widgets::button(
        ui,
        rst_rect,
        "rotate-ccw",
        "重置",
        "重置当前选区的色相/饱和度/明度/均匀度偏移（保留取样色与容差）",
        rst_look,
    )
    .clicked()
        && !active_point.is_neutral()
    {
        reset_shifts = Some(active);
    }

    if let Some(i) = remove {
        p.point_colors.copy_within(i + 1..count, i);
        p.point_colors[count - 1] = Default::default();
        p.point_count = (count - 1) as f32;
        if count <= 1 {
            ui.data_mut(|d| d.remove::<(usize, usize)>(id));
        } else {
            if i < active || active >= count - 1 {
                active = active.saturating_sub(1).min(count - 2);
            }
            ui.data_mut(|d| d.insert_temp(id, (count - 1, active)));
        }
        return true;
    }

    let mut changed = false;
    if let Some(i) = reset_shifts {
        let sw = &mut p.point_colors[i];
        if !sw.is_neutral() {
            sw.hue_shift = 0.0;
            sw.sat_shift = 0.0;
            sw.lum_shift = 0.0;
            sw.variance = 0.0;
            changed = true;
        }
    }

    ui.data_mut(|d| d.insert_temp(id, (count, active)));
    let v = &mut p.point_colors[active];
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
    let sat_c = v.chroma.max(0.08);
    let sat_track = [
        pack_rgb(PointColor::oklab_lch_to_srgb8(hue_l, 0.0, base_h)),
        pack_rgb(PointColor::oklab_lch_to_srgb8(hue_l, sat_c * 0.5, base_h)),
        pack_rgb(PointColor::oklab_lch_to_srgb8(hue_l, sat_c, base_h)),
        pack_rgb(PointColor::oklab_lch_to_srgb8(hue_l, sat_c * 1.5, base_h)),
        pack_rgb(PointColor::oklab_lch_to_srgb8(hue_l, sat_c * 2.0, base_h)),
    ];
    let lum_c = v.chroma.max(0.0);
    let lum_track = [
        pack_rgb(PointColor::oklab_lch_to_srgb8(
            (v.lum - 0.20).clamp(0.04, 0.96),
            lum_c,
            base_h,
        )),
        pack_rgb(PointColor::oklab_lch_to_srgb8(
            (v.lum - 0.10).clamp(0.04, 0.96),
            lum_c,
            base_h,
        )),
        pack_rgb(PointColor::oklab_lch_to_srgb8(
            v.lum.clamp(0.04, 0.96),
            lum_c,
            base_h,
        )),
        pack_rgb(PointColor::oklab_lch_to_srgb8(
            (v.lum + 0.10).clamp(0.04, 0.96),
            lum_c,
            base_h,
        )),
        pack_rgb(PointColor::oklab_lch_to_srgb8(
            (v.lum + 0.20).clamp(0.04, 0.96),
            lum_c,
            base_h,
        )),
    ];

    divider(ui, 0.);
    ui.push_id(active, |ui| {
        ui.spacing_mut().item_spacing.y = 0.;
        changed |= gradient(ui, "色相偏移", &mut v.hue_shift, &hue_track);
        changed |= gradient(ui, "饱和度偏移", &mut v.sat_shift, &sat_track);
        changed |= gradient(ui, "明度偏移", &mut v.lum_shift, &lum_track);
        let mut uniformity = v.uniformity();
        if signed(ui, "色彩均匀度", &mut uniformity) {
            v.set_uniformity(uniformity);
            changed = true;
        }
        ui.add_space(4.);
        draw_point_range_preview(ui, *v);
        ui.add_space(2.);
        changed |= amount(ui, "选区总范围", &mut v.range, 50.);
        changed |= amount(ui, "色相容差", &mut v.hue_range, 50.);
        changed |= amount(ui, "饱和度容差", &mut v.sat_range, 50.);
        changed |= amount(ui, "明度容差", &mut v.lum_range, 50.);
    });
    changed
}
