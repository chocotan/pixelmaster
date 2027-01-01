//! Point-color selection and the swatch controls shared with local grading.
use super::{amount, gradient, signed, widgets::*};
use egui::{self, pos2, vec2, Align2, Color32, FontId, Pos2, Rect, Sense, Stroke, Ui};
use pm_engine::{point_color::PointColor, AdjustParams};

const fn srgb8_color([r, g, b]: [u8; 3]) -> Color32 {
    Color32::from_rgb(r, g, b)
}

pub(crate) fn sample_label(index: usize, p: PointColor) -> String {
    format!(
        "#{} · L{:.0} C{:.0} H{:.0}°",
        index + 1,
        p.lum * 100.,
        p.chroma * 100.,
        p.hue.rem_euclid(360.)
    )
}

/// Render the sample at five evenly spaced positions of each signed slider.
/// Keep dark and near-neutral samples visible on the hue and chroma tracks.
pub(crate) fn tracks(p: PointColor) -> [[u32; 5]; 3] {
    let light = p.lum.clamp(0.22, 0.86);
    let chroma = p.chroma.max(0.08);
    let hue = p.hue.to_radians();
    let color = |l, c, h| {
        let [r, g, b] = PointColor::oklab_lch_to_srgb8(l, c, h);
        u32::from_be_bytes([0, r, g, b])
    };
    let stops = [-1., -0.5, 0., 0.5, 1.];
    [
        stops.map(|s| color(light, chroma, hue + s * PointColor::MAX_HUE_SHIFT_RAD)),
        stops.map(|s| color(light, chroma * (1. + s), hue)),
        stops.map(|s| {
            color(
                (p.lum + s * PointColor::MAX_LIGHTNESS_SHIFT).clamp(0.04, 0.96),
                p.chroma.max(0.),
                hue,
            )
        }),
    ]
}

/// Flat through the inner half, cosine roll-off over the outer half.
fn feather(offset: f32, half_width: f32) -> f32 {
    let u = (offset.abs() / half_width.max(1e-4)).clamp(0.5, 1.);
    0.5 + 0.5 * ((u - 0.5) * std::f32::consts::TAU).cos()
}

pub(crate) fn paint_point_swatch(
    ui: &Ui,
    center: Pos2,
    radius: f32,
    point: PointColor,
    neutral: bool,
    border: Color32,
) {
    let src = srgb8_color(point.source_srgb8());
    if neutral {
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
    const HUE_SPAN_RAD: f32 = 3.2;
    const DISPLAY_CHROMA: f32 = 0.32;
    let base_l = point.lum.clamp(0., 1.);
    let base_c = point.chroma.max(0.);
    let base_h = point.hue.to_radians();
    let [hue_hw, chroma_hw, lum_hw] = point.widths();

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
                    let dh = (t - 0.5) * HUE_SPAN_RAD;
                    let rgb = PointColor::oklab_lch_to_srgb8(
                        base_l.clamp(0.24, 0.86),
                        base_c.max(0.08),
                        base_h + dh,
                    );
                    (rgb, feather(dh, hue_hw))
                }
                1 => {
                    let chroma = t * DISPLAY_CHROMA;
                    let rgb =
                        PointColor::oklab_lch_to_srgb8(base_l.clamp(0.22, 0.88), chroma, base_h);
                    (rgb, feather(chroma - base_c, chroma_hw))
                }
                _ => (
                    PointColor::oklab_lch_to_srgb8(t, base_c, base_h),
                    feather(t - base_l, lum_hw),
                ),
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
                (0.5 - hue_hw / HUE_SPAN_RAD).clamp(0.0, 1.0),
                (0.5 + hue_hw / HUE_SPAN_RAD).clamp(0.0, 1.0),
            ),
            1 => (
                (base_c / DISPLAY_CHROMA).clamp(0.0, 1.0),
                ((base_c - chroma_hw) / DISPLAY_CHROMA).clamp(0.0, 1.0),
                ((base_c + chroma_hw) / DISPLAY_CHROMA).clamp(0.0, 1.0),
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

pub(super) fn show(ui: &mut Ui, p: &mut AdjustParams, picking: &mut bool) -> bool {
    let palette = Palette::get(ui.ctx());
    let limit = p.point_colors.len();
    let count = p.point_samples().len();
    let point_picking =
        *picking && super::color_pick_target(ui.ctx()) == super::ColorPickTarget::PointColor;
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
    if crate::widgets::Btn::new(&label)
        .leading("pipette")
        .hint(hint)
        .show(ui, bounds, look)
        .clicked()
    {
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
    for (i, &point) in p.point_samples().iter().enumerate() {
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
            point.is_neutral(),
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
        active_point.is_neutral(),
        swatch_border,
    );
    let readout = sample_label(active, active_point);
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
    if crate::widgets::Btn::new("删除")
        .leading("trash-2")
        .show(ui, del_rect, crate::widgets::Look::Box)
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
    if crate::widgets::Btn::new("重置")
        .leading("rotate-ccw")
        .hint("重置当前选区的色相/饱和度/明度/均匀度偏移（保留取样色与容差）")
        .show(ui, rst_rect, rst_look)
        .clicked()
        && !active_point.is_neutral()
    {
        reset_shifts = Some(active);
    }

    if let Some(i) = remove {
        p.remove_point_color(i);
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
    let [hue_track, sat_track, lum_track] = tracks(*v);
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
