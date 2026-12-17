use std::f32::consts::TAU;

use super::{amount, gradient, signed, slider, toggle, widgets::*};
use egui::{self, pos2, vec2, Align2, Color32, CursorIcon, FontId, Rect, Sense, Stroke, Ui};
use pm_engine::AdjustParams;

fn tabs(ui: &mut Ui, names: &[&str], segmented: bool) -> usize {
    let palette = Palette::get(ui.ctx());
    let id = ui.make_persistent_id(names);
    let mut active = ui.data(|d| d.get_temp::<usize>(id)).unwrap_or(0);
    let area = if segmented {
        let outer = row(ui, 32.5);
        box_fill(ui, outer, palette.stage, palette.line);
        outer.shrink(3.)
    } else {
        row(ui, 26.5)
    };
    let pitch = (area.width() + 4.) / names.len() as f32;
    for (i, &name) in names.iter().enumerate() {
        let rect = Rect::from_min_size(
            area.min + vec2(pitch * i as f32, 0.),
            vec2(pitch - 4., area.height()),
        );
        let r = button(ui, rect, id.with(i), name);
        if r.clicked() {
            active = i;
            ui.data_mut(|d| d.insert_temp(id, i));
        }
        if i == active {
            if segmented {
                box_fill(
                    ui,
                    rect,
                    if palette.light {
                        palette.panel
                    } else {
                        palette.hover
                    },
                    palette.strong,
                );
            } else {
                box_fill(ui, rect, ui.visuals().selection.bg_fill, ACCENT);
            }
        } else if !segmented {
            box_fill(ui, rect, palette.inset, palette.line);
        }
        let color = if i == active || r.hovered() || r.has_focus() {
            palette.text
        } else {
            palette.subtle
        };
        ui.painter().text(
            rect.center(),
            Align2::CENTER_CENTER,
            name,
            FontId::proportional(11.),
            color,
        );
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
    ui.spacing_mut().item_spacing.y = 6.;
    let axis = if bw {
        2
    } else {
        tabs(ui, &["色相", "饱和度", "明亮度"], true)
    };
    let mut changed = false;
    ui.push_id((bw, axis), |ui| {
        ui.spacing_mut().item_spacing.y = 2.;
        for i in 0..p.hsl.len() {
            let v = if bw {
                &mut p.bw_mix[i]
            } else {
                &mut p.hsl[i][axis]
            };
            changed |= hsl_channel(ui, i, axis, v);
        }
    });
    changed | toggle(ui, "黑白混合", &mut p.bw_enabled)
}

pub(super) fn calibration(ui: &mut Ui, p: &mut AdjustParams) -> bool {
    let mut changed = false;
    let palette = Palette::get(ui.ctx());
    for (label, tint, hue, h, s) in [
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
    ] {
        ui.add_space(if label == "红原色" { 4. } else { 6. });
        let title = row(ui, 16.5);
        ui.painter().text(
            title.left_center(),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(11.),
            if palette.light {
                rgb(tint).lerp_to_gamma(palette.text, 0.42)
            } else {
                rgb(tint)
            },
        );
        changed |= gradient(ui, "色相", h, &hue);
        changed |= gradient(ui, "饱和度", s, &[0x585860, hue[1]]);
    }
    changed
}

pub(super) fn grading(ui: &mut Ui, p: &mut AdjustParams) -> bool {
    ui.spacing_mut().item_spacing.y = 10.;
    let band = tabs(ui, &["暗部", "中灰", "亮部", "偏移"], false);
    let values = &mut p.color_grading[band];
    let mut changed = wheel(ui, values);
    ui.push_id(band, |ui| {
        ui.spacing_mut().item_spacing.y = 0.;
        divider(ui, 0.);
        ui.add_space(4.);
        changed |= signed(ui, "明度", &mut values[2]);
        changed |= amount(ui, "混合", &mut p.grading_blending, 50.);
        changed |= signed(ui, "平衡", &mut p.grading_balance);
        if disclosure(ui, "精细调整") {
            changed |= slider(ui, "色相 °", &mut values[0], 0.0..=360.0, 0., 0);
            changed |= amount(ui, "饱和度", &mut values[1], 0.);
        }
    });
    changed
}

fn wheel(ui: &mut Ui, values: &mut [f32; 3]) -> bool {
    let palette = Palette::get(ui.ctx());
    let before = *values;
    let center = row(ui, 128.).center();
    let rect = Rect::from_center_size(center, vec2(128., 128.));
    let r = ui
        .interact(rect, ui.id().with("wheel"), Sense::click_and_drag())
        .on_hover_cursor(CursorIcon::Crosshair);
    if r.double_clicked() {
        *values = [0.; 3];
    } else if r.is_pointer_button_down_on() || r.clicked() || r.drag_stopped() {
        if let Some(pos) = r.interact_pointer_pos() {
            let delta = pos - center;
            values[0] = (-delta.y).atan2(delta.x).to_degrees().rem_euclid(360.);
            values[1] = (delta.length() * 2.).min(100.);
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
        painter.circle_stroke(center, 52., stroke);
        for v in [vec2(52., 0.), vec2(0., 52.)] {
            painter.line_segment([center - v, center + v], stroke);
        }
        let pointer = center + egui::Vec2::angled(-hue) * (sat * 50.);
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
            4.,
            Color32::WHITE,
            Stroke::new(1.5_f32, rgb(0x18181a)),
        );
    }
    let channel = |angle: f32| angle.cos() * sat * 0.5 + lum;
    ui.add_space(-2.);
    let row = row(ui, 38.5);
    let pitch = (row.width() + 6.) / 4.;
    for (i, (tag, val, bg, fg)) in [
        ("Y", lum, 0xeaeaef, 0x141416),
        ("R", channel(hue), 0xdc2626, 0xffffff),
        ("G", channel(hue - TAU / 3.), 0x22c55e, 0x141416),
        ("B", channel(hue + TAU / 3.), 0x2563eb, 0xffffff),
    ]
    .into_iter()
    .enumerate()
    {
        let cell = Rect::from_min_size(row.min + vec2(i as f32 * pitch, 0.), vec2(pitch - 6., 21.));
        box_fill(ui, cell, palette.inset, palette.line);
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

pub(super) fn points(ui: &mut Ui, p: &mut AdjustParams, picking: &mut bool) -> bool {
    let palette = Palette::get(ui.ctx());
    let limit = p.point_colors.len();
    let count = (p.point_count as usize).min(limit);
    let label = if *picking {
        "取消取样".to_owned()
    } else {
        format!("吸管取样点颜色 ({count}/{limit})")
    };
    let pick = ui.add_enabled(
        *picking || count < limit,
        egui::Button::new(label)
            .min_size(vec2(ui.available_width(), 30.))
            .selected(*picking),
    );
    crate::icons::paint(
        ui.painter(),
        Rect::from_center_size(pick.rect.left_center() + vec2(15., 0.), vec2(14., 14.)),
        "pipette",
        if pick.enabled() {
            palette.text
        } else {
            palette.muted
        },
    );
    if pick
        .on_disabled_hover_text("已达到点颜色选区上限")
        .clicked()
    {
        *picking = !*picking;
    }
    if *picking {
        ui.label("点击照片取色，Esc 取消");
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
    let mut line = Rect::NOTHING;
    let mut remove = None;
    for (i, point) in p.point_colors[..count].iter().enumerate() {
        if i % 4 == 0 {
            line = row(ui, 25.);
        }
        let pitch = (line.width() + 6.) / 4.;
        let rect = Rect::from_min_size(
            line.min + vec2((i % 4) as f32 * pitch, 0.),
            vec2(pitch - 6., 25.),
        );
        let name = format!("#{}", i + 1);
        if button(ui, rect.with_max_x(rect.right() - 20.), id.with(i), &name).clicked() {
            active = i;
        }
        let bin = Rect::from_center_size(rect.right_center() - vec2(11., 0.), vec2(18., 18.));
        let delete = button(ui, bin, id.with((i, "delete")), "移除该点颜色选区")
            .on_hover_text("移除该点颜色选区");
        if delete.clicked() {
            remove = Some(i);
        }
        if active == i {
            box_fill(ui, rect, palette.raised, ACCENT);
        } else {
            box_fill(ui, rect, palette.inset, palette.line);
        }
        let swatch = egui::ecolor::Hsva::new(
            point.hue.rem_euclid(360.) / 360.,
            (point.chroma * 1.8).clamp(0.15, 1.),
            point.lum.clamp(0.25, 1.),
            1.,
        );
        ui.painter().circle_filled(
            rect.left_center() + vec2(12., 0.),
            6.,
            Color32::from(swatch),
        );
        ui.painter().text(
            pos2(rect.center().x - 2., rect.center().y),
            Align2::CENTER_CENTER,
            name,
            FontId::proportional(10.),
            palette.text,
        );
        crate::icons::paint(
            ui.painter(),
            bin.shrink(3.),
            "trash-2",
            if delete.hovered() {
                ACCENT
            } else {
                palette.subtle
            },
        );
    }
    if let Some(i) = remove {
        p.point_colors.copy_within(i + 1..count, i);
        p.point_colors[count - 1] = Default::default();
        p.point_count = (count - 1) as f32;
        if i < active {
            active -= 1;
        }
        ui.data_mut(|d| d.insert_temp(id, (count - 1, active)));
        return true;
    }
    ui.data_mut(|d| d.insert_temp(id, (count, active)));
    let v = &mut p.point_colors[active];
    divider(ui, 0.);
    ui.push_id(active, |ui| {
        ui.spacing_mut().item_spacing.y = 0.;
        let mut changed = signed(ui, "色相偏移", &mut v.hue_shift);
        changed |= signed(ui, "饱和度偏移", &mut v.sat_shift);
        changed |= signed(ui, "明度偏移", &mut v.lum_shift);
        changed |= amount(ui, "选区总范围", &mut v.range, 50.);
        changed |= amount(ui, "色相容差", &mut v.hue_range, 50.);
        changed |= amount(ui, "饱和度容差", &mut v.sat_range, 50.);
        changed |= amount(ui, "明度容差", &mut v.lum_range, 50.);
        changed
    })
    .inner
}
