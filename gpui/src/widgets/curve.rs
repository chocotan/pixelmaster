use gpui_kit::base::ElementExt;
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

pub struct CurveEditor {
    project: Entity<ProjectState>,
    editor: Entity<EditorState>,
    bridge: Arc<RenderBridge>,
    active: usize,
    dragging: Option<usize>,
    bounds: Bounds<gpui_kit::Pixels>,
    local_record: Option<u8>,
}

impl CurveEditor {
    pub fn new(
        project: Entity<ProjectState>,
        editor: Entity<EditorState>,
        bridge: Arc<RenderBridge>,
    ) -> Self {
        Self {
            project,
            editor,
            bridge,
            active: 0,
            dragging: None,
            bounds: Bounds::default(),
            local_record: None,
        }
    }

    pub fn new_local(
        project: Entity<ProjectState>,
        editor: Entity<EditorState>,
        bridge: Arc<RenderBridge>,
        record: u8,
    ) -> Self {
        let mut curve = Self::new(project, editor, bridge);
        curve.local_record = Some(record);
        curve
    }

    pub fn set_local_record(&mut self, record: u8) {
        self.local_record = Some(record);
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
        let index = self.dragging.unwrap_or_else(|| {
            let points = self.points(cx);
            points
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let da = (a.0 - x).powi(2) + (a.1 - y).powi(2);
                    let db = (b.0 - x).powi(2) + (b.1 - y).powi(2);
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(index, _)| index)
                .unwrap_or(0)
        });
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
                x.clamp(points[index - 1].0 + 0.005, points[index + 1].0 - 0.005)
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
        let width = f32::from(self.bounds.size.width).max(1.0);
        let height = f32::from(self.bounds.size.height).max(1.0);
        let (x, y) = self.unit_at(position);
        let Some((index, distance)) = points
            .iter()
            .enumerate()
            .map(|(index, point)| (index, (point.0 - x).powi(2) + (point.1 - y).powi(2)))
            .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        else {
            return;
        };
        if distance > (10.0 / width).powi(2) + (10.0 / height).powi(2) {
            return;
        }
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
        let active = self.active;
        let curve_color = match active {
            1 => theme::HISTO_R,
            2 => theme::HISTO_G,
            3 => theme::HISTO_B,
            _ => theme::TEXT_PRIMARY,
        };
        let plot = canvas(
            move |bounds, _, _| (bounds, points.clone(), curve_color),
            move |bounds, (bounds2, points, color), window, _| {
                let plot = bounds2;
                let grid = theme::rgb(theme::HAIRLINE);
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
                        window.paint_path(path, grid);
                    }
                    if let Ok(path) = horizontal.build() {
                        window.paint_path(path, grid);
                    }
                }
                let mut diagonal = PathBuilder::stroke(px(1.0));
                diagonal.move_to(plot.origin);
                diagonal.line_to(point(plot.origin.x + plot.size.width, plot.origin.y));
                if let Ok(path) = diagonal.build() {
                    window.paint_path(path, theme::rgb(theme::TEXT_DISABLED));
                }
                let mut line = PathBuilder::stroke(px(2.0));
                for sample in 0..=128 {
                    let x = sample as f32 / 128.0;
                    let y = spline_eval(&points, x).clamp(0.0, 1.0);
                    let p = point(
                        plot.origin.x + plot.size.width * x,
                        plot.origin.y + plot.size.height * (1.0 - y),
                    );
                    if sample == 0 {
                        line.move_to(p);
                    } else {
                        line.line_to(p);
                    }
                }
                if let Ok(path) = line.build() {
                    window.paint_path(path, theme::rgb(color));
                }
                for (x, y) in points {
                    let center = point(
                        plot.origin.x + plot.size.width * x,
                        plot.origin.y + plot.size.height * (1.0 - y),
                    );
                    window.paint_quad(quad(
                        Bounds::new(
                            point(center.x - px(4.0), center.y - px(4.0)),
                            size(px(8.0), px(8.0)),
                        ),
                        px(4.0),
                        theme::rgb(theme::RAISED_BG),
                        px(1.0),
                        theme::rgb(color),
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
        let down_view_for_prepaint = down_view.clone();
        let down_view_for_click = down_view.clone();
        let down_view_for_double_click = down_view.clone();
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
                                        cx.notify();
                                    })
                                })
                                .child(label)
                        }),
                ),
            )
            .child(
                div()
                    .h(px(220.0))
                    .relative()
                    .bg(theme::rgb(theme::APP_BG))
                    .child(plot)
                    .on_prepaint(move |bounds, _, cx| {
                        down_view_for_prepaint.update(cx, |curve, _| curve.bounds = bounds)
                    })
                    .on_mouse_down(MouseButton::Left, move |event: &MouseDownEvent, _, cx| {
                        if event.click_count >= 2 {
                            down_view_for_double_click
                                .update(cx, |curve, cx| curve.delete_at(event.position, cx));
                        } else {
                            down_view_for_click
                                .update(cx, |curve, cx| curve.add_point(event.position, cx));
                        }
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
                        up_view.update(cx, |curve, _| curve.dragging = None)
                    }),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::{remove_curve_point, spline_eval};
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
