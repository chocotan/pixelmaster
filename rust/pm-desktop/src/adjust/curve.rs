use super::widgets::*;
use egui::{
    self, vec2, Align2, Color32, CursorIcon, FontId, PointerButton, Pos2, Rect, Sense, Stroke, Ui,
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

fn channels(ui: &mut Ui, global: bool) -> (usize, bool) {
    let palette = Palette::get(ui.ctx());
    let id = ui.make_persistent_id(("curve-channel", global));
    let mut channel = ui.data(|d| d.get_temp::<usize>(id)).unwrap_or(0);
    let rect = row(ui, 25.);
    let group = rect.with_max_x(rect.left() + if global { 158. } else { 104. });
    box_fill(ui, group, palette.raised, palette.line);
    let mut x = group.left() + 3.;
    for (i, name, width) in [
        (4, "参数曲线", 52.),
        (0, "RGB", 32.),
        (1, "R", 20.),
        (2, "G", 20.),
        (3, "B", 20.),
    ] {
        if i == 4 && !global {
            continue;
        }
        let tab = Rect::from_min_size(egui::pos2(x, rect.top() + 3.), vec2(width, 19.));
        let r = button(ui, tab, id.with(i), name);
        if r.clicked() {
            channel = i;
            ui.data_mut(|d| d.insert_temp(id, i));
        }
        let color = if i == channel {
            ui.painter().rect_filled(
                tab,
                4,
                if palette.light {
                    palette.panel
                } else {
                    palette.hover
                },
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
            name,
            FontId::proportional(10.),
            color,
        );
        x += width + 2.;
    }
    let name = if channel == 4 {
        "重置参数"
    } else {
        "重置当前通道"
    };
    let reset = button(
        ui,
        rect.with_min_x(rect.right() - 62.),
        id.with("reset"),
        name,
    );
    ui.painter().text(
        rect.right_center(),
        Align2::RIGHT_CENTER,
        name,
        FontId::proportional(10.),
        if reset.hovered() || reset.has_focus() {
            palette.accent
        } else if palette.light {
            palette.subtle
        } else {
            palette.muted
        },
    );
    ui.add_space(8. - ui.spacing().item_spacing.y);
    (channel, reset.clicked())
}

pub(super) fn global(ui: &mut Ui, bank: &mut CurveBank, p: &mut AdjustParams) -> bool {
    let mut changed = false;
    ui.add_enabled_ui(p.apply_curve > 0.5, |ui| {
        let (channel, reset) = channels(ui, true);
        changed |= if channel == 4 {
            parametric(ui, p, reset)
        } else {
            channel_editor(ui, bank, channel, reset)
        };
    });
    changed | super::toggle(ui, "应用曲线", &mut p.apply_curve)
}

pub fn curves(ui: &mut Ui, bank: &mut CurveBank) -> bool {
    let (channel, reset) = channels(ui, false);
    channel_editor(ui, bank, channel, reset)
}

fn channel_editor(ui: &mut Ui, bank: &mut CurveBank, channel: usize, reset: bool) -> bool {
    let points = &mut bank[channel];
    let reset = reset && *points != IDENTITY;
    if reset {
        *points = IDENTITY.to_vec();
    }
    if !(2..=256).contains(&points.len())
        || points.windows(2).any(|w| w[0].0 >= w[1].0)
        || points
            .iter()
            .any(|(x, y)| !(0.0..=1.0).contains(x) || !(0.0..=1.0).contains(y))
    {
        ui.colored_label(ui.visuals().warn_fg_color, "控制点无效，请重置本通道");
        return false;
    }

    let before = points.clone();
    let size = ui.available_width().max(32.0);
    let (rect, response) = ui.allocate_exact_size(vec2(size, size), Sense::click_and_drag());
    let plot = rect.shrink(1.0);
    let id = response.id.with(channel);
    let mut selected = ui
        .data(|d| d.get_temp::<usize>(id))
        .unwrap_or(0)
        .min(points.len() - 1);
    let hit = |pos: Pos2| {
        points
            .iter()
            .enumerate()
            .map(|(i, &p)| (i, screen(plot, p).distance_sq(pos)))
            .filter(|&(_, d)| d <= 9.0 * 9.0)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(i, _)| i)
    };
    let hover = response.hover_pos().and_then(hit);
    let response = response.on_hover_cursor(if hover.is_some() {
        CursorIcon::Grab
    } else {
        CursorIcon::Crosshair
    });
    let primary = PointerButton::Primary;
    let drag_id = id.with("drag");
    let double_click_hit = response
        .double_clicked_by(primary)
        .then(|| {
            response
                .interact_pointer_pos()
                .or_else(|| ui.input(|i| i.pointer.press_origin()))
                .or(response.hover_pos())
                .and_then(hit)
        })
        .flatten();
    if let Some(i) = double_click_hit {
        selected = i;
    } else if response.clicked() || response.drag_started_by(primary) {
        let origin = ui
            .input(|i| i.pointer.press_origin())
            .or_else(|| response.interact_pointer_pos());
        if let Some(pos) = origin {
            if let Some(i) = hit(pos) {
                selected = i;
            } else {
                let (x, y) = coordinates(plot, pos);
                let nearest = (0..points.len())
                    .min_by(|&a, &b| (points[a].0 - x).abs().total_cmp(&(points[b].0 - x).abs()))
                    .unwrap();
                if (points[nearest].0 - x).abs() < GAP || points.len() == 256 {
                    selected = nearest;
                    points[selected].1 = y;
                } else {
                    selected = points.partition_point(|p| p.0 < x);
                    points.insert(selected, (x, y));
                }
            }
            if response.drag_started_by(primary) {
                ui.data_mut(|d| d.insert_temp(drag_id, (pos, points[selected])));
            }
        }
    }
    if double_click_hit.is_none()
        && (response.dragged_by(primary) || response.drag_stopped_by(primary))
    {
        ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
        let start = ui.data(|d| d.get_temp::<(Pos2, (f32, f32))>(drag_id));
        if let (Some((origin, (x, y))), Some(pos)) = (start, response.interact_pointer_pos()) {
            let delta = pos - origin;
            set_point(
                points,
                selected,
                (x + delta.x / plot.width(), y - delta.y / plot.height()),
            );
        }
    }
    if response.secondary_clicked() {
        if let Some(i) = hover {
            selected = i;
        }
    }
    let mut point = points[selected];
    let interior = selected > 0 && selected + 1 < points.len();
    axis_labels(ui);
    let delete = ui
        .push_id((id, selected), |ui| {
            ui.horizontal_wrapped(|ui| {
                for (label, v) in [("输入", &mut point.0), ("输出", &mut point.1)] {
                    let title = ui.label(label);
                    let old = (*v * 255.0).round() as i32;
                    let mut level = old;
                    ui.add(
                        egui::DragValue::new(&mut level)
                            .range(0..=255)
                            .update_while_editing(false),
                    )
                    .labelled_by(title.id);
                    if level != old {
                        *v = level.clamp(0, 255) as f32 / 255.0;
                    }
                }
                ui.add_enabled(interior, egui::Button::new("删点"))
                    .clicked()
            })
            .inner
        })
        .inner;
    if interior
        && (delete
            || double_click_hit.is_some()
            || (response.secondary_clicked() && hover.is_some()))
    {
        points.remove(selected);
        selected -= 1;
    } else {
        set_point(points, selected, point);
    }
    ui.data_mut(|d| d.insert_temp(id, selected));
    if ui.is_rect_visible(rect) {
        draw(
            ui,
            plot,
            points,
            selected,
            hover,
            channel_color(Palette::get(ui.ctx()), channel),
        );
    }
    if points.len() == 256 {
        ui.small("已达 256 点 · 双击或右键删除中间点");
    }
    response.on_hover_text("点击加点 · 拖动调整 · 双击或右键删除中间点");
    reset || *points != before
}

fn screen(plot: Rect, (x, y): (f32, f32)) -> Pos2 {
    plot.lerp_inside(vec2(x, 1.0 - y))
}

fn parametric(ui: &mut Ui, p: &mut AdjustParams, reset: bool) -> bool {
    let before = (p.parametric_regions, p.parametric_splits);
    if reset {
        p.parametric_regions = [0.; 4];
        p.parametric_splits = [25., 50., 75.];
    }
    let (rect, r) = ui.allocate_exact_size(
        egui::Vec2::splat(ui.available_width()),
        Sense::click_and_drag(),
    );
    let r = r.on_hover_cursor(CursorIcon::ResizeVertical);
    let plot = rect.shrink(1.);
    let splits = p.parametric_splits.map(|v| v / 100.);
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
            p.parametric_regions[i] = (v + (y - pos.y) * 200. / plot.height())
                .round()
                .clamp(-100., 100.);
        }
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
        let palette = Palette::get(ui.ctx());
        grid(ui, plot);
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
                    Color32::from_black_alpha(14)
                } else {
                    Color32::from_white_alpha(14)
                },
            );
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
            text,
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

fn draw(
    ui: &egui::Ui,
    plot: Rect,
    points: &[(f32, f32)],
    selected: usize,
    hover: Option<usize>,
    color: Color32,
) {
    grid(ui, plot);
    let painter = ui.painter().with_clip_rect(plot.expand(1.));
    let bg = Palette::get(ui.ctx()).stage;
    painter.add(egui::Shape::line(
        samples(plot, points),
        Stroke::new(1.8_f32, color),
    ));
    for (i, &point) in points.iter().enumerate() {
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

// Match pm-engine's private natural_cubic_eval (monotone Hermite) and 256-entry LUT.
fn samples(plot: Rect, points: &[(f32, f32)]) -> Vec<Pos2> {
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
