use std::sync::Arc;

use super::widgets::*;
use egui::{
    self, pos2, vec2, Align2, Color32, CursorIcon, FontId, Key, PointerButton, Pos2, Rect, Sense,
    Stroke, Ui,
};
use pm_engine::{project::CurveBank, AdjustParams};

pub(super) const IDENTITY: [(f32, f32); 2] = [(0.0, 0.0), (1.0, 1.0)];

fn channel_color(palette: Palette, channel: usize) -> Color32 {
    match channel {
        0 if !palette.light => rgb(0xf0f0f4),
        1 => rgb(if palette.light { 0xb8212b } else { 0xe5424a }),
        2 => rgb(if palette.light { 0x16753b } else { 0x25b853 }),
        3 => rgb(if palette.light { 0x2057b4 } else { 0x3478e8 }),
        _ => palette.text,
    }
}

const GAP: f32 = 1.0 / 255.0;
const DRAG_DELETE_MARGIN: f32 = 28.0;

fn channels(ui: &mut Ui, global: bool, modified: [bool; 5]) -> (usize, bool, bool) {
    let palette = Palette::get(ui.ctx());
    let id = ui.make_persistent_id(("curve-channel", global));
    let mut channel = ui.data(|d| d.get_temp::<usize>(id)).unwrap_or(0);
    if !global && channel == 4 {
        channel = 0;
    }
    let rect = row(ui, 25.);
    let group = rect.with_max_x(
        rect.left()
            + if global {
                if crate::i18n::is_en() { 168. } else { 158. }
            } else {
                104.
            },
    );
    let group_stroke = if palette.light {
        Stroke::new(1.0_f32, palette.line_subtle)
    } else {
        Stroke::NONE
    };
    ui.painter().rect(
        group,
        crate::style::R_SM,
        palette.inset,
        group_stroke,
        egui::StrokeKind::Inside,
    );
    let mut x = group.left() + 3.;
    let param_w = if crate::i18n::is_en() { 62. } else { 52. };
    for (i, name, width) in [
        (4, "参数曲线", param_w),
        (0, "RGB", 32.),
        (1, "R", 20.),
        (2, "G", 20.),
        (3, "B", 20.),
    ] {
        if i == 4 && !global {
            continue;
        }
        let tab = Rect::from_min_size(pos2(x, rect.top() + 3.), vec2(width, 19.));
        let name_t = crate::i18n::tr(name);
        let r = button(ui, tab, id.with(i), name_t);
        if r.clicked() {
            channel = i;
            ui.data_mut(|d| d.insert_temp(id, i));
        }
        let color = if i == channel {
            let (thumb_fill, thumb_stroke) = if palette.light {
                (Color32::WHITE, Stroke::new(1.0_f32, palette.line_subtle))
            } else {
                (Color32::from_rgb(0x2E, 0x2E, 0x36), Stroke::NONE)
            };
            ui.painter().rect(
                tab,
                crate::style::R_XS,
                thumb_fill,
                thumb_stroke,
                egui::StrokeKind::Inside,
            );
            channel_color(palette, i)
        } else if r.hovered() || r.has_focus() {
            palette.text
        } else if palette.light {
            palette.secondary
        } else {
            palette.muted
        };
        ui.painter().text(
            tab.center(),
            Align2::CENTER_CENTER,
            name_t,
            FontId::proportional(10.),
            color,
        );
        if modified[i] {
            let dot_color = if i < 4 {
                channel_color(palette, i)
            } else {
                palette.accent
            };
            ui.painter()
                .circle_filled(pos2(tab.right() - 3.5, tab.top() + 3.5), 2.0, dot_color);
        }
        x += width + 2.;
    }

    let modified_total = modified
        .iter()
        .enumerate()
        .filter(|&(i, &m)| m && (global || i < 4))
        .count();
    let show_reset_all = (!global && modified_total > 0) || modified_total > 1;
    let mut reset_all = false;
    let right_limit = if show_reset_all {
        let all_rect = Rect::from_min_max(pos2(rect.right() - 32., rect.top()), rect.right_bottom());
        let all_btn = button(
            ui,
            all_rect,
            id.with("reset-all"),
            crate::i18n::tr("重置全部曲线通道"),
        )
        .on_hover_text(crate::i18n::tr("重置全部曲线通道"));
        ui.painter().text(
            all_rect.right_center(),
            Align2::RIGHT_CENTER,
            crate::i18n::tr("全部"),
            FontId::proportional(10.),
            if all_btn.hovered() || all_btn.has_focus() {
                palette.accent
            } else {
                palette.secondary
            },
        );
        reset_all = all_btn.clicked();
        all_rect.left() - 6.
    } else {
        rect.right()
    };

    let current_mod = modified[channel];
    let name = if channel == 4 {
        crate::i18n::tr("重置参数")
    } else {
        crate::i18n::tr("重置通道")
    };
    let cur_w = if crate::i18n::is_en() { 74. } else { 46. };
    let cur_rect = Rect::from_min_max(pos2(right_limit - cur_w, rect.top()), pos2(right_limit, rect.bottom()));
    let reset = button_enabled(ui, cur_rect, id.with("reset"), name, current_mod);
    ui.painter().text(
        cur_rect.right_center(),
        Align2::RIGHT_CENTER,
        name,
        FontId::proportional(10.),
        if current_mod && (reset.hovered() || reset.has_focus()) {
            palette.accent
        } else if current_mod {
            palette.secondary
        } else if palette.light {
            palette.subtle
        } else {
            palette.muted
        },
    );
    ui.add_space(8. - ui.spacing().item_spacing.y);
    (channel, current_mod && reset.clicked(), reset_all)
}

fn bank_modified_flags(bank: &CurveBank, p: Option<&AdjustParams>) -> [bool; 5] {
    let param_mod = p.is_some_and(|params| {
        params.parametric_regions.iter().any(|v| v.abs() > 1e-3)
            || params.parametric_splits != [25., 50., 75.]
    });
    [
        bank[0].as_slice() != IDENTITY,
        bank[1].as_slice() != IDENTITY,
        bank[2].as_slice() != IDENTITY,
        bank[3].as_slice() != IDENTITY,
        param_mod,
    ]
}

pub(super) fn global(
    ui: &mut Ui,
    bank: &mut CurveBank,
    p: &mut AdjustParams,
    histogram: Option<&[[u32; 256]; 4]>,
) -> bool {
    let mut changed = false;
    ui.add_enabled_ui(p.apply_curve > 0.5, |ui| {
        let flags = bank_modified_flags(bank, Some(p));
        let (channel, reset, reset_all) = channels(ui, true, flags);
        if reset_all {
            for pts in bank.iter_mut() {
                if pts.as_slice() != IDENTITY {
                    *pts = IDENTITY.to_vec();
                    changed = true;
                }
            }
            if p.parametric_regions != [0.; 4] || p.parametric_splits != [25., 50., 75.] {
                p.parametric_regions = [0.; 4];
                p.parametric_splits = [25., 50., 75.];
                changed = true;
            }
        }
        changed |= if channel == 4 {
            parametric(ui, p, reset, histogram)
        } else {
            channel_editor(ui, bank, channel, reset, histogram)
        };
    });
    changed | super::toggle(ui, "应用曲线", &mut p.apply_curve)
}

pub fn curves(ui: &mut Ui, bank: &mut CurveBank) -> bool {
    let flags = bank_modified_flags(bank, None);
    let (channel, reset, reset_all) = channels(ui, false, flags);
    let mut changed = false;
    if reset_all {
        for pts in bank.iter_mut() {
            if pts.as_slice() != IDENTITY {
                *pts = IDENTITY.to_vec();
                changed = true;
            }
        }
    }
    changed | channel_editor(ui, bank, channel, reset, None)
}

/// Self-heal malformed or duplicate-X imported curves so the curve editor never bricks.
fn sanitize_curve_points(points: &mut Vec<(f32, f32)>) {
    let needs_fix = !(2..=256).contains(&points.len())
        || points.windows(2).any(|w| w[0].0 >= w[1].0)
        || points
            .iter()
            .any(|(x, y)| !x.is_finite() || !y.is_finite() || !(0.0..=1.0).contains(x) || !(0.0..=1.0).contains(y));
    if !needs_fix {
        return;
    }
    points.retain(|(x, y)| x.is_finite() && y.is_finite());
    for (x, y) in points.iter_mut() {
        *x = x.clamp(0.0, 1.0);
        *y = y.clamp(0.0, 1.0);
    }
    points.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut clean: Vec<(f32, f32)> = Vec::with_capacity(points.len().min(256));
    for &(x, y) in points.iter() {
        if let Some(last) = clean.last_mut() {
            if (x - last.0).abs() < 1e-5 {
                last.1 = y;
                continue;
            }
        }
        clean.push((x, y));
        if clean.len() == 256 {
            break;
        }
    }
    if clean.len() < 2 {
        *points = IDENTITY.to_vec();
    } else {
        *points = clean;
    }
}

fn channel_editor(
    ui: &mut Ui,
    bank: &mut CurveBank,
    channel: usize,
    reset: bool,
    histogram: Option<&[[u32; 256]; 4]>,
) -> bool {
    sanitize_curve_points(&mut bank[channel]);
    let reset = reset && bank[channel].as_slice() != IDENTITY;
    if reset {
        bank[channel] = IDENTITY.to_vec();
    }

    let before = bank[channel].clone();
    let size = ui.available_width().max(32.0);
    let (rect, response) = ui.allocate_exact_size(vec2(size, size), Sense::click_and_drag());
    let plot = rect.shrink(1.0);
    let id = response.id.with(channel);
    let mut selected = ui
        .data(|d| d.get_temp::<usize>(id))
        .unwrap_or(0)
        .min(bank[channel].len() - 1);

    let hit = |pts: &[(f32, f32)], pos: Pos2| {
        pts.iter()
            .enumerate()
            .filter_map(|(i, &p)| {
                let r = if i == 0 || i + 1 == pts.len() {
                    15.0
                } else {
                    13.0
                };
                let d = screen(plot, p).distance_sq(pos);
                (d <= r * r).then_some((i, d))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    };

    let hover = response.hover_pos().and_then(|pos| hit(&bank[channel], pos));
    let response = response.on_hover_cursor(if hover.is_some() {
        CursorIcon::Grab
    } else {
        CursorIcon::Crosshair
    });
    let primary = PointerButton::Primary;
    let drag_id = id.with("drag");
    let mods = ui.input(|i| i.modifiers);
    let shift = mods.shift;
    let alt = mods.alt;

    let double_click_hit = response
        .double_clicked_by(primary)
        .then(|| {
            response
                .interact_pointer_pos()
                .or_else(|| ui.input(|i| i.pointer.press_origin()))
                .or(response.hover_pos())
                .and_then(|pos| hit(&bank[channel], pos))
        })
        .flatten();

    if let Some(i) = double_click_hit {
        selected = i;
    } else if response.clicked() || response.drag_started_by(primary) {
        let origin = ui
            .input(|i| i.pointer.press_origin())
            .or_else(|| response.interact_pointer_pos());
        if let Some(pos) = origin {
            let pts = &mut bank[channel];
            if let Some(i) = hit(pts, pos) {
                selected = i;
            } else {
                let (x, raw_y) = coordinates(plot, pos);
                let curve_y = eval_curve_y(pts, x);
                let curve_screen_y = screen(plot, (x, curve_y)).y;
                // Clicking within 10px of the curve plants a zero-shift lock anchor on the curve.
                let y = if (pos.y - curve_screen_y).abs() <= 10.0 {
                    curve_y
                } else {
                    raw_y
                };
                let nearest = (0..pts.len())
                    .min_by(|&a, &b| (pts[a].0 - x).abs().total_cmp(&(pts[b].0 - x).abs()))
                    .unwrap();
                if (pts[nearest].0 - x).abs() < GAP || pts.len() == 256 {
                    selected = nearest;
                    pts[selected].1 = y;
                } else {
                    selected = pts.partition_point(|p| p.0 < x);
                    pts.insert(selected, (x, y));
                }
            }
            if response.drag_started_by(primary) {
                ui.data_mut(|d| {
                    d.insert_temp(drag_id, (pos, bank[channel][selected], shift, alt));
                });
            }
        }
    }

    let mut preview_omit = None;
    let mut drag_out_delete = false;
    if double_click_hit.is_none()
        && (response.dragged_by(primary) || response.drag_stopped_by(primary))
    {
        if let Some(pos) = response.interact_pointer_pos() {
            let is_interior = selected > 0 && selected + 1 < bank[channel].len();
            let outside_delete_zone = is_interior && !plot.expand(DRAG_DELETE_MARGIN).contains(pos);
            if outside_delete_zone {
                ui.ctx().set_cursor_icon(CursorIcon::NoDrop);
                if response.drag_stopped_by(primary) {
                    drag_out_delete = true;
                } else {
                    preview_omit = Some(selected);
                }
            } else {
                ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
                let mut state = ui
                    .data(|d| d.get_temp::<(Pos2, (f32, f32), bool, bool)>(drag_id))
                    .unwrap_or((pos, bank[channel][selected], shift, alt));
                if state.2 != shift || state.3 != alt {
                    state = (pos, bank[channel][selected], shift, alt);
                    ui.data_mut(|d| d.insert_temp(drag_id, state));
                }
                let (origin, (x, y), _, _) = state;
                let delta = pos - origin;
                let scale = if shift { 0.15 } else { 1.0 };
                let dx = if alt {
                    0.0
                } else {
                    delta.x * scale / plot.width()
                };
                let dy = -delta.y * scale / plot.height();
                set_point(&mut bank[channel], selected, (x + dx, y + dy));
            }
            if response.drag_stopped_by(primary) {
                ui.data_mut(|d| d.remove::<(Pos2, (f32, f32), bool, bool)>(drag_id));
            }
        }
    }

    if response.secondary_clicked() {
        if let Some(i) = hover {
            selected = i;
        }
    }

    // Hover-only precision arrow nudging (never steals global keyboard focus).
    if response.hovered() && !ui.ctx().wants_keyboard_input() {
        let step = if shift { 0.2 / 255.0 } else { 1.0 / 255.0 };
        let mut nudge = (0.0_f32, 0.0_f32);
        ui.input_mut(|input| {
            if input.consume_key(egui::Modifiers::NONE, Key::ArrowUp)
                || input.consume_key(egui::Modifiers::SHIFT, Key::ArrowUp)
            {
                nudge.1 += step;
            }
            if input.consume_key(egui::Modifiers::NONE, Key::ArrowDown)
                || input.consume_key(egui::Modifiers::SHIFT, Key::ArrowDown)
            {
                nudge.1 -= step;
            }
            if input.consume_key(egui::Modifiers::NONE, Key::ArrowRight)
                || input.consume_key(egui::Modifiers::SHIFT, Key::ArrowRight)
            {
                nudge.0 += step;
            }
            if input.consume_key(egui::Modifiers::NONE, Key::ArrowLeft)
                || input.consume_key(egui::Modifiers::SHIFT, Key::ArrowLeft)
            {
                nudge.0 -= step;
            }
        });
        if nudge.0 != 0.0 || nudge.1 != 0.0 {
            let cur = bank[channel][selected];
            set_point(&mut bank[channel], selected, (cur.0 + nudge.0, cur.1 + nudge.1));
        }
    }

    let len = bank[channel].len();
    let mut point = bank[channel][selected];
    let interior = selected > 0 && selected + 1 < len;
    let endpoint_target = if selected == 0 {
        (0.0_f32, 0.0_f32)
    } else {
        (1.0_f32, 1.0_f32)
    };
    let endpoint_displaced = !interior
        && ((point.0 - endpoint_target.0).abs() > 1e-4
            || (point.1 - endpoint_target.1).abs() > 1e-4);

    axis_labels(ui);
    let action_clicked = ui
        .push_id((id, selected), |ui| {
            ui.horizontal_wrapped(|ui| {
                for (label, v) in [("输入", &mut point.0), ("输出", &mut point.1)] {
                    let title = ui.label(crate::i18n::tr(label));
                    let old = (*v * 255.0 * 10.0).round() / 10.0;
                    let mut level = old;
                    ui.add(
                        egui::DragValue::new(&mut level)
                            .range(0.0..=255.0)
                            .speed(0.2)
                            .fixed_decimals(1)
                            .update_while_editing(false),
                    )
                    .labelled_by(title.id);
                    if (level - old).abs() > 1e-4 {
                        *v = (level / 255.0).clamp(0.0, 1.0);
                    }
                }
                let btn_label = if interior {
                    crate::i18n::tr("删点")
                } else {
                    crate::i18n::tr("重置端点")
                };
                ui.add_enabled(interior || endpoint_displaced, egui::Button::new(btn_label))
                    .clicked()
            })
            .inner
        })
        .inner;

    let secondary_on_point = response.secondary_clicked() && hover.is_some();
    if interior && (action_clicked || drag_out_delete || double_click_hit.is_some() || secondary_on_point) {
        bank[channel].remove(selected);
        selected = selected.saturating_sub(1);
    } else if !interior && (action_clicked || double_click_hit.is_some() || secondary_on_point) {
        set_point(&mut bank[channel], selected, endpoint_target);
    } else {
        set_point(&mut bank[channel], selected, point);
    }

    ui.data_mut(|d| d.insert_temp(id, selected));
    if ui.is_rect_visible(rect) {
        draw(
            ui,
            plot,
            bank,
            channel,
            selected,
            hover,
            preview_omit,
            histogram,
        );
    }
    if bank[channel].len() == 256 {
        ui.small(crate::i18n::tr("已达 256 点 · 双击、右键或拖出框外可删除中间点"));
    }
    response.on_hover_text(crate::i18n::tr(
        "点击曲线添加锚点 · Shift 精细微调 · Alt 锁定输入仅调输出 · 拖出框外/双击/右键删除中间点（双击端点重置）",
    ));
    reset || bank[channel] != before
}

fn screen(plot: Rect, (x, y): (f32, f32)) -> Pos2 {
    plot.lerp_inside(vec2(x, 1.0 - y))
}

fn parametric(
    ui: &mut Ui,
    p: &mut AdjustParams,
    reset: bool,
    histogram: Option<&[[u32; 256]; 4]>,
) -> bool {
    let before = (p.parametric_regions, p.parametric_splits);
    if reset {
        p.parametric_regions = [0.; 4];
        p.parametric_splits = [25., 50., 75.];
    }
    let width = ui.available_width().max(32.0);
    let (rect, r) = ui.allocate_exact_size(egui::Vec2::splat(width), Sense::click_and_drag());
    let r = r.on_hover_cursor(CursorIcon::ResizeVertical);
    let plot = rect.shrink(1.);
    let splits = p.parametric_splits.map(|v| (v / 100.).clamp(0.05, 0.95));
    let zone = |pos| {
        let (x, _) = coordinates(plot, pos);
        splits.partition_point(|&split| x >= split)
    };
    let mut active = r.hover_pos().map(zone);
    if r.drag_started() {
        if let Some(origin) = ui.input(|i| i.pointer.press_origin()) {
            let i = zone(origin);
            ui.data_mut(|d| d.insert_temp(r.id, (i, origin.y, p.parametric_regions[i])));
        }
    }
    if r.dragged() || r.drag_stopped() {
        if let (Some((i, y, v)), Some(pos)) = (
            ui.data(|d| d.get_temp::<(usize, f32, f32)>(r.id)),
            r.interact_pointer_pos(),
        ) {
            active = Some(i);
            let scale = if ui.input(|inp| inp.modifiers.shift) {
                40.
            } else {
                200.
            };
            p.parametric_regions[i] = (v + (y - pos.y) * scale / plot.height())
                .round()
                .clamp(-100., 100.);
        }
    }

    // Interactive split-point handle bar (`parametric_splits`: 25 / 50 / 75% default).
    let split_track = row(ui, 15.);
    let palette = Palette::get(ui.ctx());
    for s in 0..3 {
        let sx = plot.left() + plot.width() * (p.parametric_splits[s] / 100.);
        let handle_rect = Rect::from_center_size(pos2(sx, split_track.center().y), vec2(16., 15.));
        let hid = r.id.with(("param-split", s));
        let hr = ui
            .interact(handle_rect, hid, Sense::click_and_drag())
            .on_hover_cursor(CursorIcon::ResizeHorizontal)
            .on_hover_text(if crate::i18n::is_en() {
                format!(
                    "Split {:.0}% (drag to adjust Shadows/Darks/Lights/Highlights · double-click to reset 25/50/75)",
                    p.parametric_splits[s]
                )
            } else {
                format!(
                    "分界点 {:.0}%（拖动调整阴影/暗调/亮调/高光分界 · 双击重置 25/50/75）",
                    p.parametric_splits[s]
                )
            });
        if hr.double_clicked() {
            p.parametric_splits = [25., 50., 75.];
        } else if hr.dragged() {
            if let Some(pos) = hr.interact_pointer_pos() {
                let pct = ((pos.x - plot.left()) / plot.width() * 100.).round();
                let (lo, hi) = match s {
                    0 => (10.0, p.parametric_splits[1] - 8.0),
                    1 => (p.parametric_splits[0] + 8.0, p.parametric_splits[2] - 8.0),
                    _ => (p.parametric_splits[1] + 8.0, 90.0),
                };
                // Valid imported splits may be less than eight points apart.
                // Let the user widen such gaps without crossing a neighbour or
                // passing inverted bounds to clamp.
                let current = p.parametric_splits[s];
                p.parametric_splits[s] = pct.clamp(lo.min(current), hi.max(current));
            }
        }
        let apex = pos2(sx, split_track.top() + 1.5);
        let left = pos2(sx - 4.5, split_track.bottom() - 2.);
        let right = pos2(sx + 4.5, split_track.bottom() - 2.);
        let fill = if hr.dragged() || hr.hovered() {
            palette.accent
        } else {
            palette.secondary
        };
        ui.painter().add(egui::Shape::convex_polygon(
            vec![apex, right, left],
            fill,
            Stroke::new(0.8_f32, palette.line),
        ));
    }

    axis_labels(ui);
    divider(ui, 0.);
    ui.spacing_mut().item_spacing.y = 0.;
    for (i, label) in ["阴影", "暗调", "亮调", "高光"]
        .into_iter()
        .enumerate()
        .rev()
    {
        let top = ui.cursor().top();
        super::signed(ui, label, &mut p.parametric_regions[i]);
        if ui.rect_contains_pointer(ui.min_rect().with_min_y(top)) {
            active = Some(i);
        }
    }
    if ui.is_rect_visible(plot) {
        let splits = p.parametric_splits.map(|v| (v / 100.).clamp(0.05, 0.95));
        grid(ui, plot);
        draw_histogram_backdrop(ui, plot, 0, channel_color(palette, 0), histogram);
        if let Some(i) = active {
            let bounds = [0., splits[0], splits[1], splits[2], 1.];
            let band = Rect::from_two_pos(
                screen(plot, (bounds[i], 0.)),
                screen(plot, (bounds[i + 1], 1.)),
            );
            ui.painter().rect_filled(
                band,
                0,
                if palette.light {
                    Color32::from_black_alpha(16)
                } else {
                    Color32::from_white_alpha(16)
                },
            );
        }
        let split_stroke = Stroke::new(
            1.0_f32,
            if palette.light {
                palette.strong
            } else {
                Color32::from_white_alpha(40)
            },
        );
        for &sp in &splits {
            ui.painter()
                .line_segment([screen(plot, (sp, 0.)), screen(plot, (sp, 1.))], split_stroke);
        }
        let samples = parametric_samples(plot, p.parametric_regions, splits);
        ui.painter().add(egui::Shape::line(
            samples,
            Stroke::new(1.8_f32, channel_color(palette, 0)),
        ));
    }
    before != (p.parametric_regions, p.parametric_splits)
}

// CurveEditor.evalParametricCurve: Schlick bias and two Hermite passes in linear light.
fn parametric_samples(plot: Rect, regions: [f32; 4], splits: [f32; 3]) -> Vec<Pos2> {
    use pm_engine::{linear_to_srgb, srgb_to_linear};
    let slopes = |v: f32| {
        let quad = |t: f32| 0.5 * t * t + 1.5 * t + 1.;
        let t = v.clamp(-100., 100.) / 100.;
        let a = if t >= 0. {
            t
        } else if t >= -0.5 {
            t * 1.8
        } else {
            t * 0.2 - 0.8
        };
        [quad(a), quad((2. * t + 1.).min(0.))]
    };
    let adjust = |x: f32, pivot: f32, lo: [f32; 2], hi: [f32; 2]| {
        let k = (1. - pivot) / pivot;
        let mut t = k * x / (k * x + (1. - x));
        for (m0, m1) in lo.into_iter().zip(hi) {
            t = t * (t * t + (1. - t) * (m0 + (3. - m0 - m1) * t));
        }
        t / (k * (1. - t) + t)
    };
    let [shadows, darks, lights, highlights] = regions;
    let low = srgb_to_linear(splits[0].clamp(0.01, 0.96));
    let mid = srgb_to_linear(splits[1].clamp(0.02, 0.98)).max(low + 1e-4);
    let high = srgb_to_linear(splits[2].clamp(0.03, 0.99)).max(mid + 1e-4);
    (0..=128)
        .map(|i| {
            let x = i as f32 / 128.;
            let l = srgb_to_linear(x);
            let y = if l < mid {
                mid * adjust(l / mid, low / mid, slopes(shadows), [1.; 2])
            } else {
                mid + (1. - mid)
                    * adjust(
                        (l - mid) / (1. - mid),
                        (high - mid) / (1. - mid),
                        [1.; 2],
                        slopes(-highlights),
                    )
            };
            screen(
                plot,
                (
                    x,
                    linear_to_srgb(adjust(y, mid, slopes(darks), slopes(-lights))).clamp(0., 1.),
                ),
            )
        })
        .collect()
}

fn coordinates(plot: Rect, pos: Pos2) -> (f32, f32) {
    let p = plot.clamp(pos);
    (
        (p.x - plot.left()) / plot.width(),
        (plot.bottom() - p.y) / plot.height(),
    )
}

fn set_point(points: &mut [(f32, f32)], i: usize, (x, y): (f32, f32)) {
    // Preserve sub-step gaps in imported curves without crossing a neighbour.
    let old = points[i].0;
    let left = if i == 0 {
        0.0
    } else {
        (points[i - 1].0 + GAP).min(old)
    };
    let right = points.get(i + 1).map_or(1.0, |p| (p.0 - GAP).max(old));
    points[i] = (x.clamp(left, right), y.clamp(0.0, 1.0));
}

fn axis_labels(ui: &mut Ui) {
    let palette = Palette::get(ui.ctx());
    let axis = row(ui, 10.);
    for (pos, align, text) in [
        (axis.left_center(), Align2::LEFT_CENTER, "阴影"),
        (axis.center(), Align2::CENTER_CENTER, "中间调"),
        (axis.right_center(), Align2::RIGHT_CENTER, "高光"),
    ] {
        ui.painter().text(
            pos,
            align,
            crate::i18n::tr(text),
            FontId::proportional(10.),
            if palette.light {
                palette.subtle
            } else {
                palette.muted
            },
        );
    }
}

fn grid(ui: &Ui, plot: Rect) {
    let painter = ui.painter();
    let palette = Palette::get(ui.ctx());
    let (shadow, mid, highlight) = if palette.light {
        (palette.stage, palette.inset, palette.panel)
    } else {
        (rgb(0x19191c), rgb(0x26262b), rgb(0x323238))
    };
    box_fill(ui, plot.expand(1.), mid, palette.line);
    let mut mesh = egui::Mesh::default();
    for (pos, color) in [
        (plot.left_bottom(), shadow),
        (plot.left_top(), mid),
        (plot.right_bottom(), mid),
        (plot.right_top(), highlight),
    ] {
        mesh.colored_vertex(pos, color);
    }
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(1, 2, 3);
    painter.add(mesh);
    let grid = Stroke::new(
        1.0_f32,
        if palette.light {
            palette.line
        } else {
            Color32::from_white_alpha(23)
        },
    );
    for step in 1..4 {
        let t = step as f32 / 4.;
        painter.line_segment([screen(plot, (t, 0.)), screen(plot, (t, 1.))], grid);
        painter.line_segment([screen(plot, (0., t)), screen(plot, (1., t))], grid);
    }
    painter.line_segment(
        [plot.left_bottom(), plot.right_top()],
        Stroke::new(
            1.0_f32,
            if palette.light {
                palette.strong
            } else {
                Color32::from_white_alpha(36)
            },
        ),
    );
}

fn draw_histogram_backdrop(
    ui: &Ui,
    plot: Rect,
    channel: usize,
    color: Color32,
    direct_bins: Option<&[[u32; 256]; 4]>,
) {
    let cached = if direct_bins.is_none() {
        ui.ctx().data(|d| {
            d.get_temp::<Arc<[[u32; 256]; 4]>>(egui::Id::new("pm-live-histogram-bins"))
        })
    } else {
        None
    };
    let Some(bins) = direct_bins.or(cached.as_deref()) else {
        return;
    };
    let ch = channel.min(3);
    let peak = bins[ch][2..254].iter().copied().max().unwrap_or(1).max(1) as f32;
    let fill = color.gamma_multiply(0.16);
    let mut mesh = egui::Mesh::default();
    mesh.vertices.reserve(512);
    mesh.indices.reserve(255 * 6);
    for (idx, &count) in bins[ch].iter().enumerate() {
        let x = plot.left() + plot.width() * (idx as f32 / 255.0);
        let h = (count as f32 / peak).min(1.0) * (plot.height() * 0.72);
        mesh.colored_vertex(pos2(x, plot.bottom() - h), fill);
        mesh.colored_vertex(pos2(x, plot.bottom()), fill);
        if idx > 0 {
            let k = (idx * 2) as u32;
            mesh.add_triangle(k - 2, k - 1, k);
            mesh.add_triangle(k - 1, k, k + 1);
        }
    }
    ui.painter().with_clip_rect(plot).add(mesh);
}

fn draw(
    ui: &egui::Ui,
    plot: Rect,
    bank: &CurveBank,
    channel: usize,
    selected: usize,
    hover: Option<usize>,
    preview_omit: Option<usize>,
    histogram: Option<&[[u32; 256]; 4]>,
) {
    let palette = Palette::get(ui.ctx());
    let color = channel_color(palette, channel);
    grid(ui, plot);
    draw_histogram_backdrop(ui, plot, channel, color, histogram);
    let painter = ui.painter().with_clip_rect(plot.expand(1.));

    // Subtle multi-channel ghost curves for inactive modified channels.
    for (other, other_pts) in bank.iter().enumerate() {
        if other != channel && other_pts.len() >= 2 && other_pts.as_slice() != IDENTITY {
            let ghost = channel_color(palette, other).gamma_multiply(0.38);
            painter.add(egui::Shape::line(
                samples(plot, other_pts),
                Stroke::new(1.1_f32, ghost),
            ));
        }
    }

    let points = &bank[channel];
    if let Some(omit) = preview_omit.filter(|&idx| idx > 0 && idx + 1 < points.len()) {
        let mut preview = Vec::with_capacity(points.len() - 1);
        for (idx, &pt) in points.iter().enumerate() {
            if idx != omit {
                preview.push(pt);
            }
        }
        painter.add(egui::Shape::line(
            samples(plot, &preview),
            Stroke::new(1.8_f32, color),
        ));
    } else {
        painter.add(egui::Shape::line(
            samples(plot, points),
            Stroke::new(1.8_f32, color),
        ));
    }

    let bg = palette.stage;
    for (i, &point) in points.iter().enumerate() {
        if preview_omit == Some(i) {
            continue;
        }
        let radius = if hover == Some(i) || selected == i {
            5.0
        } else {
            3.5
        };
        let fill = if selected == i { color } else { bg };
        painter.circle(
            screen(plot, point),
            radius,
            fill,
            Stroke::new(1.5_f32, color),
        );
    }
}

fn tangents_for_points(points: &[(f32, f32)]) -> Vec<f32> {
    let slopes: Vec<_> = points
        .windows(2)
        .map(|w| (w[1].1 - w[0].1) / (w[1].0 - w[0].0).max(1e-6))
        .collect();
    let mut tangents = Vec::with_capacity(points.len());
    tangents.push(slopes[0]);
    for w in slopes.windows(2) {
        tangents.push(if w[0] * w[1] <= 0.0 {
            0.0
        } else {
            (w[0] + w[1]) * 0.5
        });
    }
    tangents.push(slopes[slopes.len() - 1]);
    for (i, &d) in slopes.iter().enumerate() {
        if d.abs() > 1e-12 {
            let a = tangents[i] / d;
            let b = tangents[i + 1] / d;
            let sum = a * a + b * b;
            if sum > 9.0 {
                let k = 3.0 / sum.sqrt();
                tangents[i] = k * a * d;
                tangents[i + 1] = k * b * d;
            }
        }
    }
    tangents
}

fn eval_curve_y(points: &[(f32, f32)], x: f32) -> f32 {
    if points.len() < 2 {
        return x.clamp(0.0, 1.0);
    }
    let tangents = tangents_for_points(points);
    let x = x.clamp(0.0, 1.0);
    let mut i = 0;
    while i + 2 < points.len() && x > points[i + 1].0 {
        i += 1;
    }
    let (x0, y0) = points[i];
    let (x1, y1) = points[i + 1];
    let h = (x1 - x0).max(1e-6);
    let t = (x.clamp(x0, x1) - x0) / h;
    let t2 = t * t;
    let t3 = t2 * t;
    ((2.0 * t3 - 3.0 * t2 + 1.0) * y0
        + (t3 - 2.0 * t2 + t) * h * tangents[i]
        + (-2.0 * t3 + 3.0 * t2) * y1
        + (t3 - t2) * h * tangents[i + 1])
        .clamp(0.0, 1.0)
}

// Match pm-engine's private natural_cubic_eval (monotone Hermite) and 256-entry LUT.
fn samples(plot: Rect, points: &[(f32, f32)]) -> Vec<Pos2> {
    let tangents = tangents_for_points(points);
    let mut i = 0;
    (0..256)
        .map(|level| {
            let x = level as f32 / 255.0;
            while i + 2 < points.len() && x > points[i + 1].0 {
                i += 1;
            }
            let (x0, y0) = points[i];
            let (x1, y1) = points[i + 1];
            let h = (x1 - x0).max(1e-6);
            let t = (x.clamp(x0, x1) - x0) / h;
            let t2 = t * t;
            let t3 = t2 * t;
            let y = (2.0 * t3 - 3.0 * t2 + 1.0) * y0
                + (t3 - 2.0 * t2 + t) * h * tangents[i]
                + (-2.0 * t3 + 3.0 * t2) * y1
                + (t3 - t2) * h * tangents[i + 1];
            screen(plot, (x, y.clamp(0.0, 1.0)))
        })
        .collect()
}
