use crate::{
    bridge::RenderBridge,
    state::{EditorState, ProjectState},
    theme,
};
use gpui_kit::*;
use std::sync::Arc;

pub struct GradingWheel {
    wheel: usize,
    editor: Entity<EditorState>,
    project: Entity<ProjectState>,
    bridge: Arc<RenderBridge>,
    bounds: Bounds<Pixels>,
    dragging: bool,
    _subscription: Subscription,
}
impl GradingWheel {
    pub fn new(
        wheel: usize,
        editor: Entity<EditorState>,
        project: Entity<ProjectState>,
        bridge: Arc<RenderBridge>,
        cx: &mut Context<Self>,
    ) -> Self {
        let subscription = cx.observe(&editor, |_, _, cx| cx.notify());
        Self {
            wheel,
            editor,
            project,
            bridge,
            bounds: Bounds::default(),
            dragging: false,
            _subscription: subscription,
        }
    }
    fn change(&mut self, p: Point<Pixels>, cx: &mut Context<Self>) {
        let Some([hue, sat]) = wheel_value(self.bounds, p) else {
            return;
        };
        self.editor.update(cx, |editor, cx| {
            editor.params.color_grading[self.wheel][0] = hue.round();
            editor.params.color_grading[self.wheel][1] = sat.round();
            cx.notify();
        });
        let editor = self.editor.clone();
        self.project.update(cx, |project, cx| {
            if let Some(i) = project.current {
                project.sync_from_editor(i, editor.read(cx));
            }
            cx.notify();
        });
        let _ = self
            .bridge
            .submit_render(self.editor.read(cx).params, 4096, 4096);
        cx.notify();
    }
}
fn wheel_value(bounds: Bounds<Pixels>, p: Point<Pixels>) -> Option<[f32; 2]> {
    let radius = f32::from(bounds.size.width.min(bounds.size.height)) / 2.0 - 6.0;
    if radius <= 0.0 {
        return None;
    }
    let center = bounds.center();
    let dx = f32::from(p.x - center.x);
    let dy = f32::from(p.y - center.y);
    Some([
        (-dy).atan2(dx).to_degrees().rem_euclid(360.0),
        (dx.hypot(dy) / radius * 100.0).clamp(0.0, 100.0),
    ])
}
impl Render for GradingWheel {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let values = self.editor.read(cx).params.color_grading[self.wheel];
        let view = cx.entity();
        let prepaint = view.clone();
        let down = view.clone();
        let moved = view.clone();
        let up = view.clone();
        div()
            .id(("grading-wheel", self.wheel))
            .w(px(if self.wheel == 1 { 100.0 } else { 88.0 }))
            .h(px(if self.wheel == 1 { 118.0 } else { 106.0 }))
            .flex()
            .flex_col()
            .items_center()
            .child(
                canvas(
                    move |bounds, _, cx| {
                        prepaint.update(cx, |v, _| v.bounds = bounds);
                    },
                    move |bounds, _, window, _| {
                        let center = bounds.center();
                        let radius =
                            f32::from(bounds.size.width.min(bounds.size.height)) / 2.0 - 6.0;
                        // LightCraft edit.rs::paint_wheel at b70ae174 (MIT):
                        // 48 sectors, gray center, HSV saturation .75/value .8.
                        for i in 0..48 {
                            let a = std::f32::consts::TAU * i as f32 / 48.0;
                            let b = std::f32::consts::TAU * (i + 1) as f32 / 48.0;
                            let mut triangle = PathBuilder::fill();
                            triangle.move_to(center);
                            triangle.line_to(point(
                                center.x + px(radius * a.cos()),
                                center.y - px(radius * a.sin()),
                            ));
                            triangle.line_to(point(
                                center.x + px(radius * b.cos()),
                                center.y - px(radius * b.sin()),
                            ));
                            triangle.close();
                            let hue = Hsla {
                                h: (i as f32 + 0.5) / 48.0,
                                s: 0.6,
                                l: 0.5,
                                a: 1.0,
                            };
                            if let Ok(path) = triangle.build() {
                                window.paint_path(
                                    path,
                                    linear_gradient(
                                        -(a + b) / 2.0 * 180.0 / std::f32::consts::PI + 90.0,
                                        linear_color_stop(rgb(0x808080), 0.0),
                                        linear_color_stop(hue, 1.0),
                                    ),
                                );
                            }
                        }
                        let angle = values[0].to_radians();
                        let distance = values[1].clamp(0.0, 100.0) / 100.0 * radius;
                        let position = point(
                            center.x + px(angle.cos() * distance),
                            center.y - px(angle.sin() * distance),
                        );
                        window.paint_quad(quad(
                            Bounds::new(
                                point(position.x - px(5.0), position.y - px(5.0)),
                                size(px(10.0), px(10.0)),
                            ),
                            px(5.0),
                            theme::rgb(theme::TEXT_PRIMARY),
                            px(2.0),
                            theme::rgb(theme::APP_BG),
                            BorderStyle::Solid,
                        ));
                    },
                )
                .size(px(if self.wheel == 1 { 100.0 } else { 88.0 })),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(theme::rgb(theme::TEXT_SECONDARY))
                    .child(["阴影", "中间调", "高光"][self.wheel]),
            )
            .on_mouse_down(MouseButton::Left, move |event: &MouseDownEvent, _, cx| {
                down.update(cx, |v, cx| {
                    v.project.update(cx, |p, _| p.begin_history_gesture());
                    if event.click_count >= 2 {
                        v.editor.update(cx, |editor, cx| {
                            editor.params.color_grading[v.wheel][0] = 0.0;
                            editor.params.color_grading[v.wheel][1] = 0.0;
                            cx.notify();
                        });
                        let editor = v.editor.clone();
                        v.project.update(cx, |project, cx| {
                            if let Some(index) = project.current {
                                project.sync_from_editor(index, editor.read(cx));
                            }
                            cx.notify();
                        });
                        v.project
                            .update(cx, |project, _| project.end_history_gesture());
                        let _ = v.bridge.submit_render(v.editor.read(cx).params, 4096, 4096);
                        return;
                    }
                    v.dragging = true;
                    v.change(event.position, cx);
                });
            })
            .on_mouse_move(move |event: &MouseMoveEvent, _, cx| {
                moved.update(cx, |v, cx| {
                    if v.dragging && event.dragging() {
                        v.change(event.position, cx);
                    }
                });
            })
            .on_mouse_up(MouseButton::Left, move |_, _, cx| {
                up.update(cx, |v, cx| {
                    v.dragging = false;
                    v.project.update(cx, |p, _| p.end_history_gesture());
                });
            })
            .on_mouse_up_out(MouseButton::Left, move |_, _, cx| {
                view.update(cx, |v, cx| {
                    v.dragging = false;
                    v.project.update(cx, |p, _| p.end_history_gesture());
                });
            })
    }
}
#[cfg(test)]
mod tests {
    use super::wheel_value;
    use gpui_kit::{point, px, size, Bounds};
    #[test]
    fn hue_and_saturation_follow_circle() {
        let bounds = Bounds::new(point(px(0.0), px(0.0)), size(px(144.0), px(144.0)));
        let center = bounds.center();
        assert_eq!(wheel_value(bounds, center).unwrap()[1], 0.0);
        let right = wheel_value(bounds, point(px(138.0), px(72.0))).unwrap();
        assert_eq!(right, [0.0, 100.0]);
        let down = wheel_value(bounds, point(px(72.0), px(138.0))).unwrap();
        assert_eq!(down, [270.0, 100.0]);
    }
}
