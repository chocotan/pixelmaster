use gpui_kit::{
    canvas, div, point, px, quad, size, Bounds, Context, Entity, InteractiveElement, IntoElement,
    MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, PathBuilder, Render,
    StatefulInteractiveElement, Styled, Window,
};
use std::sync::Arc;

use crate::{
    bridge::RenderBridge,
    state::{EditorState, ProjectState},
    theme,
};

fn spline_eval(points: &[(f32, f32)], mut x: f32) -> f32 {
    let n = points.len();
    if n == 0 {
        return x;
    }
    if n == 1 {
        return points[0].1;
    }
    x = x.clamp(points[0].0, points[n - 1].0);
    let mut tangents = vec![0.0; n];
    let mut secants = vec![0.0; n - 1];
    for k in 0..n - 1 {
        let h = (points[k + 1].0 - points[k].0).max(1e-6);
        secants[k] = (points[k + 1].1 - points[k].1) / h;
    }
    tangents[0] = secants[0];
    tangents[n - 1] = secants[n - 2];
    for k in 1..n - 1 {
        tangents[k] = if secants[k - 1] * secants[k] <= 0.0 {
            0.0
        } else {
            (secants[k - 1] + secants[k]) * 0.5
        };
    }
    for k in 0..n - 1 {
        if secants[k].abs() > 1e-12 {
            let a = tangents[k] / secants[k];
            let b = tangents[k + 1] / secants[k];
            let s = a * a + b * b;
            if s > 9.0 {
                let scale = 3.0 / s.sqrt();
                tangents[k] = scale * a * secants[k];
                tangents[k + 1] = scale * b * secants[k];
            }
        }
    }
    let mut seg = 0;
    while seg + 1 < n && !(points[seg].0 <= x && x <= points[seg + 1].0) {
        seg += 1;
    }
    let b_index = (seg + 1).min(n - 1);
    let a = points[seg];
    let b = points[b_index];
    let h = (b.0 - a.0).max(1e-6);
    let t = ((x - a.0) / h).clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    (2.0 * t3 - 3.0 * t2 + 1.0) * a.1
        + (t3 - 2.0 * t2 + t) * h * tangents[seg]
        + (-2.0 * t3 + 3.0 * t2) * b.1
        + (t3 - t2) * h * tangents[b_index]
}

fn remove_curve_point(points: &mut Vec<(f32, f32)>, index: usize) -> bool {
    if points.len() <= 2 || index == 0 || index + 1 >= points.len() {
        return false;
    }
    points.remove(index);
    true
}

fn hit_curve_point(
    points: &[(f32, f32)],
    bounds: Bounds<gpui_kit::Pixels>,
    position: gpui_kit::Point<gpui_kit::Pixels>,
) -> Option<usize> {
    points
        .iter()
        .enumerate()
        .filter_map(|(index, &(x, y))| {
            let dx = f32::from(bounds.origin.x + bounds.size.width * x - position.x);
            let dy = f32::from(bounds.origin.y + bounds.size.height * (1.0 - y) - position.y);
            let distance = dx * dx + dy * dy;
            (distance <= 100.0).then_some((index, distance))
        })
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(index, _)| index)
}

pub struct CurveEditor {
    project: Entity<ProjectState>,
    editor: Entity<EditorState>,
    bridge: Arc<RenderBridge>,
    active: usize,
    dragging: Option<usize>,
    bounds: Bounds<gpui_kit::Pixels>,
    local_record: Option<u8>,
    _subscription: gpui_kit::Subscription,
}

impl CurveEditor {
    pub fn new(
        cx: &mut Context<Self>,
        project: Entity<ProjectState>,
        editor: Entity<EditorState>,
        bridge: Arc<RenderBridge>,
    ) -> Self {
        let subscription = cx.observe(&editor, |_, _, cx| cx.notify());
        Self {
            project,
            editor,
            bridge,
            active: 0,
            dragging: None,
            bounds: Bounds::default(),
            local_record: None,
            _subscription: subscription,
        }
    }

    pub fn new_local(
        cx: &mut Context<Self>,
        project: Entity<ProjectState>,
        editor: Entity<EditorState>,
        bridge: Arc<RenderBridge>,
        record: u8,
    ) -> Self {
        let mut curve = Self::new(cx, project, editor, bridge);
        curve.local_record = Some(record);
        curve
    }

    pub fn set_local_record(&mut self, record: u8) {
        self.local_record = Some(record);
        self.dragging = None;
    }

    fn begin_drag(&mut self, position: gpui_kit::Point<gpui_kit::Pixels>, cx: &mut Context<Self>) {
        self.project
            .update(cx, |project, _| project.begin_history_gesture());
        if let Some(index) = hit_curve_point(&self.points(cx), self.bounds, position) {
            self.dragging = Some(index);
            cx.notify();
        } else {
            self.add_point(position, cx);
        }
    }

    fn points(&self, cx: &Context<Self>) -> Vec<(f32, f32)> {
        if let Some(record) = self.local_record {
            self.editor
                .read(cx)
                .local_curves
                .get(&record)
                .map(|curves| curves[self.active].clone())
                .unwrap_or_else(|| vec![(0.0, 0.0), (1.0, 1.0)])
        } else {
            self.editor.read(cx).curves[self.active].clone()
        }
    }

    fn unit_at(&self, position: gpui_kit::Point<gpui_kit::Pixels>) -> (f32, f32) {
        let width = f32::from(self.bounds.size.width).max(1.0);
        let height = f32::from(self.bounds.size.height).max(1.0);
        (
            ((f32::from(position.x) - f32::from(self.bounds.origin.x)) / width).clamp(0.0, 1.0),
            (1.0 - (f32::from(position.y) - f32::from(self.bounds.origin.y)) / height)
                .clamp(0.0, 1.0),
        )
    }

    fn change_at(&mut self, position: gpui_kit::Point<gpui_kit::Pixels>, cx: &mut Context<Self>) {
        let (x, y) = self.unit_at(position);
        let active = self.active;
        let index = match self.dragging {
            Some(index) => index,
            None => return,
        };
        self.dragging = Some(index);
        let points = self.editor.update(cx, |state, cx| {
            let curves = if let Some(record) = self.local_record {
                state
                    .local_curves
                    .entry(record)
                    .or_insert_with(|| std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)]))
            } else {
                &mut state.curves
            };
            let points = &mut curves[active];
            if index >= points.len() {
                return points.clone();
            }
            points[index].1 = y;
            points[index].0 = if index == 0 {
                0.0
            } else if index + 1 == points.len() {
                1.0
            } else {
                let lower = points[index - 1].0 + 0.005;
                let upper = points[index + 1].0 - 0.005;
                if lower <= upper {
                    x.clamp(lower, upper)
                } else {
                    points[index].0
                }
            };
            points.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
            cx.notify();
            points.clone()
        });
        if let Some(record) = self.local_record {
            let _ = self
                .bridge
                .set_local_curve_points(record, active as u8, points);
        } else {
            let _ = self.bridge.set_curve_points(active as u8, points);
        }
        self.persist(cx);
    }

    fn add_point(&mut self, position: gpui_kit::Point<gpui_kit::Pixels>, cx: &mut Context<Self>) {
        let (x, y) = self.unit_at(position);
        let channel = self.active;
        let points = self.editor.update(cx, |state, cx| {
            let curves = if let Some(record) = self.local_record {
                state
                    .local_curves
                    .entry(record)
                    .or_insert_with(|| std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)]))
            } else {
                &mut state.curves
            };
            let points = &mut curves[channel];
            if points
                .iter()
                .any(|point| (point.0 - x).abs() < 0.01 && (point.1 - y).abs() < 0.02)
            {
                return points.clone();
            }
            let at = points
                .iter()
                .position(|point| point.0 >= x)
                .unwrap_or(points.len());
            points.insert(at, (x, y));
            cx.notify();
            points.clone()
        });
        self.dragging = Some(
            points
                .iter()
                .position(|point| (point.0 - x).abs() < 0.01 && (point.1 - y).abs() < 0.02)
                .unwrap_or(0),
        );
        if let Some(record) = self.local_record {
            let _ = self
                .bridge
                .set_local_curve_points(record, channel as u8, points);
        } else {
            let _ = self.bridge.set_curve_points(channel as u8, points);
        }
        self.persist(cx);
    }

    fn delete_at(&mut self, position: gpui_kit::Point<gpui_kit::Pixels>, cx: &mut Context<Self>) {
        let points = self.points(cx);
        let Some(index) = hit_curve_point(&points, self.bounds, position) else {
            return;
        };
        let channel = self.active;
        let (points, removed) = self.editor.update(cx, |state, cx| {
            let curves = if let Some(record) = self.local_record {
                state
                    .local_curves
                    .entry(record)
                    .or_insert_with(|| std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)]))
            } else {
                &mut state.curves
            };
            let points = &mut curves[channel];
            let removed = remove_curve_point(points, index);
            if removed {
                cx.notify();
            }
            (points.clone(), removed)
        });
        if !removed {
            return;
        }
        self.dragging = None;
        if let Some(record) = self.local_record {
            let _ = self
                .bridge
                .set_local_curve_points(record, channel as u8, points);
        } else {
            let _ = self.bridge.set_curve_points(channel as u8, points);
        }
        self.persist(cx);
    }

    fn persist(&self, cx: &mut Context<Self>) {
        if let Some(record) = self.local_record {
            self.editor.update(cx, |state, cx| {
                state.params.lt_curve_active[record as usize] = 1;
                cx.notify();
            });
        }
        let _ = self
            .bridge
            .submit_render(self.editor.read(cx).params, 1536, 1024);
        self.project.update(cx, |state, cx| {
            if let Some(index) = state.current {
                state.sync_from_editor(index, &self.editor.read(cx));
                cx.notify();
            }
        });
    }
}

impl Render for CurveEditor {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let view = cx.entity();
        let points = self.points(cx);
        let all_curves: [Vec<(f32, f32)>; 4] = if let Some(record) = self.local_record {
            self.editor
                .read(cx)
                .local_curves
                .get(&record)
                .cloned()
                .unwrap_or_else(|| std::array::from_fn(|_| vec![(0.0, 0.0), (1.0, 1.0)]))
        } else {
            self.editor.read(cx).curves.clone()
        };
        let active = self.active;
        let dragging_idx = self.dragging;
        let curve_color = match active {
            1 => theme::HISTO_R,
            2 => theme::HISTO_G,
            3 => theme::HISTO_B,
            _ => theme::TEXT_PRIMARY,
        };
        let bounds_view = view.clone();
        let plot = canvas(
            move |bounds, _, cx| {
                bounds_view.update(cx, |curve, _| curve.bounds = bounds);
                (bounds, points.clone(), all_curves.clone(), curve_color, active, dragging_idx)
            },
            move |bounds, (plot, points, all_curves, color, active_ch, dragging_idx), window, _| {
                let grid_c = {
                    let c = theme::rgb(theme::HAIRLINE);
                    gpui_kit::hsla(c.h, c.s, c.l, 0.72)
                };
                for i in 1..4 {
                    let x = plot.origin.x + plot.size.width * (i as f32 / 4.0);
                    let y = plot.origin.y + plot.size.height * (i as f32 / 4.0);
                    let mut vertical = PathBuilder::stroke(px(1.0));
                    vertical.move_to(point(x, plot.origin.y));
                    vertical.line_to(point(x, plot.origin.y + plot.size.height));
                    let mut horizontal = PathBuilder::stroke(px(1.0));
                    horizontal.move_to(point(plot.origin.x, y));
                    horizontal.line_to(point(plot.origin.x + plot.size.width, y));
                    if let Ok(path) = vertical.build() {
                        window.paint_path(path, grid_c);
                    }
                    if let Ok(path) = horizontal.build() {
                        window.paint_path(path, grid_c);
                    }
                }
                // 1:1 identity diagonal from bottom-left to top-right
                let mut diagonal = PathBuilder::stroke(px(1.0));
                diagonal.move_to(point(plot.origin.x, plot.origin.y + plot.size.height));
                diagonal.line_to(point(plot.origin.x + plot.size.width, plot.origin.y));
                if let Ok(path) = diagonal.build() {
                    let c = theme::rgb(theme::TEXT_DISABLED);
                    window.paint_path(path, gpui_kit::hsla(c.h, c.s, c.l, 0.55));
                }
                // Inactive modified ghost curves
                let ch_colors = [
                    theme::TEXT_PRIMARY,
                    theme::HISTO_R,
                    theme::HISTO_G,
                    theme::HISTO_B,
                ];
                for ch in 0..4 {
                    if ch == active_ch {
                        continue;
                    }
                    let ch_pts = &all_curves[ch];
                    let is_identity = ch_pts.len() == 2
                        && (ch_pts[0].0).abs() < 1e-4
                        && (ch_pts[0].1).abs() < 1e-4
                        && (ch_pts[1].0 - 1.0).abs() < 1e-4
                        && (ch_pts[1].1 - 1.0).abs() < 1e-4;
                    if is_identity {
                        continue;
                    }
                    let mut ghost = PathBuilder::stroke(px(1.25));
                    for sample in 0..=96 {
                        let x = sample as f32 / 96.0;
                        let y = spline_eval(ch_pts, x).clamp(0.0, 1.0);
                        let p = point(
                            plot.origin.x + plot.size.width * x,
                            plot.origin.y + plot.size.height * (1.0 - y),
                        );
                        if sample == 0 {
                            ghost.move_to(p);
                        } else {
                            ghost.line_to(p);
                        }
                    }
                    if let Ok(path) = ghost.build() {
                        let c = theme::rgb(ch_colors[ch]);
                        window.paint_path(path, gpui_kit::hsla(c.h, c.s, c.l, 0.38));
                    }
                }
                // Translucent under-curve fill for active channel
                let mut fill_area = PathBuilder::fill();
                fill_area.move_to(point(plot.origin.x, plot.origin.y + plot.size.height));
                let mut line = PathBuilder::stroke(px(2.0));
                for sample in 0..=128 {
                    let x = sample as f32 / 128.0;
                    let y = spline_eval(&points, x).clamp(0.0, 1.0);
                    let p = point(
                        plot.origin.x + plot.size.width * x,
                        plot.origin.y + plot.size.height * (1.0 - y),
                    );
                    fill_area.line_to(p);
                    if sample == 0 {
                        line.move_to(p);
                    } else {
                        line.line_to(p);
                    }
                }
                fill_area.line_to(point(
                    plot.origin.x + plot.size.width,
                    plot.origin.y + plot.size.height,
                ));
                fill_area.close();
                if let Ok(path) = fill_area.build() {
                    let c = theme::rgb(color);
                    window.paint_path(path, gpui_kit::hsla(c.h, c.s, c.l, 0.10));
                }
                if let Ok(path) = line.build() {
                    window.paint_path(path, theme::rgb(color));
                }
                for (idx, (x, y)) in points.into_iter().enumerate() {
                    let center = point(
                        plot.origin.x + plot.size.width * x,
                        plot.origin.y + plot.size.height * (1.0 - y),
                    );
                    let is_drag = dragging_idx == Some(idx);
                    if is_drag {
                        let gold = theme::rgb(theme::ACCENT);
                        window.paint_quad(quad(
                            Bounds::new(
                                point(center.x - px(7.0), center.y - px(7.0)),
                                size(px(14.0), px(14.0)),
                            ),
                            px(7.0),
                            gpui_kit::hsla(gold.h, gold.s, gold.l, 0.25),
                            px(1.0),
                            gpui_kit::hsla(gold.h, gold.s, gold.l, 0.75),
                            Default::default(),
                        ));
                    }
                    window.paint_quad(quad(
                        Bounds::new(
                            point(center.x - px(4.5), center.y - px(4.5)),
                            size(px(9.0), px(9.0)),
                        ),
                        px(4.5),
                        theme::rgb(if is_drag { theme::ACCENT } else { theme::RAISED_BG }),
                        px(1.5),
                        theme::rgb(if is_drag { theme::APP_BG } else { color }),
                        Default::default(),
                    ));
                }
                let _ = bounds;
            },
        )
        .size_full();
        let down_view = view.clone();
        let move_view = view.clone();
        let up_view = view.clone();
        let down_view_for_click = down_view.clone();
        let up_out_view = view.clone();
        let down_view_for_delete = down_view.clone();
        div()
            .flex()
            .flex_col()
            .gap_1()
            .child(
                div().flex().gap_1().children(
                    ["RGB", "红", "绿", "蓝"]
                        .into_iter()
                        .enumerate()
                        .map(|(index, label)| {
                            let view = view.clone();
                            div()
                                .id(("curve-channel", index))
                                .flex_1()
                                .flex()
                                .items_center()
                                .justify_center()
                                .h(px(24.0))
                                .text_sm()
                                .text_color(theme::rgb(if index == active {
                                    theme::ACCENT
                                } else {
                                    theme::TEXT_SECONDARY
                                }))
                                .bg(theme::rgb(if index == active {
                                    theme::RAISED_BG
                                } else {
                                    theme::PANEL_BG
                                }))
                                .on_click(move |_, _, cx| {
                                    view.update(cx, |curve, cx| {
                                        curve.active = index;
                                        curve.dragging = None;
                                        cx.notify();
                                    })
                                })
                                .child(label)
                        }),
                ),
            )
            .child(
                div()
                    .id("curve-plot")
                    .h(px(220.0))
                    .relative()
                    .bg(theme::rgb(theme::APP_BG))
                    .child(plot)
                    .on_mouse_down(MouseButton::Left, move |event: &MouseDownEvent, _, cx| {
                        down_view_for_click
                            .update(cx, |curve, cx| curve.begin_drag(event.position, cx));
                        cx.stop_propagation();
                    })
                    .on_mouse_down(MouseButton::Right, move |event: &MouseDownEvent, _, cx| {
                        down_view_for_delete
                            .update(cx, |curve, cx| curve.delete_at(event.position, cx));
                    })
                    .on_mouse_move(move |event: &MouseMoveEvent, _, cx| {
                        if event.dragging() {
                            move_view.update(cx, |curve, cx| curve.change_at(event.position, cx));
                        }
                    })
                    .on_mouse_up(MouseButton::Left, move |_: &MouseUpEvent, _, cx| {
                        up_view.update(cx, |curve, cx| {
                            curve.dragging = None;
                            curve
                                .project
                                .update(cx, |project, _| project.end_history_gesture());
                        })
                    })
                    .on_mouse_up_out(MouseButton::Left, move |_, _, cx| {
                        up_out_view.update(cx, |curve, cx| {
                            curve.dragging = None;
                            curve
                                .project
                                .update(cx, |project, _| project.end_history_gesture());
                        })
                    }),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::{hit_curve_point, remove_curve_point, spline_eval};

    #[test]
    fn visible_curve_handles_have_a_pixel_sized_hit_target() {
        let bounds = gpui_kit::Bounds::new(
            gpui_kit::point(gpui_kit::px(100.0), gpui_kit::px(200.0)),
            gpui_kit::size(gpui_kit::px(280.0), gpui_kit::px(220.0)),
        );
        let points = [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)];
        assert_eq!(
            hit_curve_point(
                &points,
                bounds,
                gpui_kit::point(gpui_kit::px(246.0), gpui_kit::px(313.0))
            ),
            Some(1)
        );
        assert_eq!(
            hit_curve_point(
                &points,
                bounds,
                gpui_kit::point(gpui_kit::px(260.0), gpui_kit::px(310.0))
            ),
            None
        );
    }
    #[test]
    fn interior_curve_point_can_be_deleted_but_endpoints_cannot() {
        let mut points = vec![(0.0, 0.0), (0.5, 0.7), (1.0, 1.0)];
        assert!(!remove_curve_point(&mut points, 0));
        assert!(remove_curve_point(&mut points, 1));
        assert_eq!(points, vec![(0.0, 0.0), (1.0, 1.0)]);
        assert!(!remove_curve_point(&mut points, 0));
    }

    #[test]
    fn hermite_keeps_identity_curve() {
        let points = [(0.0, 0.0), (1.0, 1.0)];
        assert!((spline_eval(&points, 0.37) - 0.37).abs() < 1e-5);
    }
}
