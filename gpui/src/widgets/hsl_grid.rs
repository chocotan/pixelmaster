use gpui_kit::base::ElementExt;
use gpui_kit::{
    canvas, div, point, px, size, Bounds, Context, Entity, InteractiveElement, IntoElement,
    MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, PathBuilder, Render,
    StatefulInteractiveElement, Styled, Window,
};
use std::sync::Arc;

use crate::{
    bridge::RenderBridge,
    state::{EditorState, ProjectState},
    theme,
};

const NAMES: [&str; 8] = ["红", "橙", "黄", "绿", "青", "蓝", "紫", "洋红"];
const HUES: [f32; 8] = [0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 275.0, 320.0];

fn hue_color(degrees: f32) -> gpui_kit::Hsla {
    let hue = ((degrees / 360.0) % 1.0 + 1.0) % 1.0;
    gpui_kit::hsla(hue, 0.78, 0.58, 1.0)
}

pub struct HslGrid {
    project: Entity<ProjectState>,
    editor: Entity<EditorState>,
    bridge: Arc<RenderBridge>,
    component: usize,
    bounds: Bounds<gpui_kit::Pixels>,
}

impl HslGrid {
    pub fn new(
        project: Entity<ProjectState>,
        editor: Entity<EditorState>,
        bridge: Arc<RenderBridge>,
    ) -> Self {
        Self {
            project,
            editor,
            bridge,
            component: 0,
            bounds: Bounds::default(),
        }
    }

    fn update_at(&mut self, position: gpui_kit::Point<gpui_kit::Pixels>, cx: &mut Context<Self>) {
        let row_h = (f32::from(self.bounds.size.height) / 8.0).max(1.0);
        let row = ((f32::from(position.y) - f32::from(self.bounds.origin.y)) / row_h)
            .floor()
            .clamp(0.0, 7.0) as usize;
        let value = (((f32::from(position.x) - f32::from(self.bounds.origin.x))
            / f32::from(self.bounds.size.width).max(1.0))
            * 200.0
            - 100.0)
            .clamp(-100.0, 100.0);
        let component = self.component;
        self.editor.update(cx, |state, cx| {
            state.params.hsl[row][component] = value;
            cx.notify();
        });
        eprintln!("[pixelmaster] hsl write row={row} component={component} value={value:.2}");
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

impl Render for HslGrid {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let view = cx.entity();
        let values = self.editor.read(cx).params.hsl;
        let component = self.component;
        let chart = canvas(
            move |bounds, _, _| (bounds, values, component),
            move |_, (bounds, values, component), window, _| {
                let row_h = bounds.size.height / 8.0;
                for row in 0..8 {
                    let y = bounds.origin.y + row_h * row as f32;
                    let mut line = PathBuilder::stroke(px(1.0));
                    line.move_to(point(bounds.origin.x, y));
                    line.line_to(point(bounds.origin.x + bounds.size.width, y));
                    if let Ok(path) = line.build() {
                        window.paint_path(path, theme::rgb(theme::HAIRLINE));
                    }
                    let value = values[row][component];
                    let x = bounds.origin.x + bounds.size.width * ((value + 100.0) / 200.0);
                    window.paint_quad(gpui_kit::fill(
                        Bounds::new(
                            point(x - px(3.0), y + row_h / 2.0 - px(3.0)),
                            size(px(6.0), px(6.0)),
                        ),
                        hue_color(HUES[row]),
                    ));
                }
            },
        )
        .size_full();
        let down = view.clone();
        let move_view = view.clone();
        let up = view.clone();
        let down_for_prepaint = down.clone();
        let down_for_click = down.clone();
        div()
            .flex()
            .flex_col()
            .gap_1()
            .child(
                div().flex().gap_1().children(
                    ["色相", "饱和度", "明亮度"]
                        .into_iter()
                        .enumerate()
                        .map(|(index, label)| {
                            let view = view.clone();
                            div()
                                .id(("hsl-component", index))
                                .flex_1()
                                .h(px(24.0))
                                .items_center()
                                .justify_center()
                                .text_sm()
                                .text_color(theme::rgb(if index == component {
                                    theme::ACCENT
                                } else {
                                    theme::TEXT_SECONDARY
                                }))
                                .bg(theme::rgb(if index == component {
                                    theme::RAISED_BG
                                } else {
                                    theme::PANEL_BG
                                }))
                                .on_click(move |_, _, cx| {
                                    view.update(cx, |grid, cx| {
                                        grid.component = index;
                                        cx.notify();
                                    })
                                })
                                .child(label)
                        }),
                ),
            )
            .child(
                div()
                    .h(px(176.0))
                    .relative()
                    .bg(theme::rgb(theme::RAISED_BG))
                    .child(chart)
                    .on_prepaint(move |bounds, _, cx| {
                        down_for_prepaint.update(cx, |grid, _| grid.bounds = bounds)
                    })
                    .on_mouse_down(MouseButton::Left, move |event: &MouseDownEvent, _, cx| {
                        down_for_click.update(cx, |grid, cx| grid.update_at(event.position, cx))
                    })
                    .on_mouse_move(move |event: &MouseMoveEvent, _, cx| {
                        if event.dragging() {
                            move_view.update(cx, |grid, cx| grid.update_at(event.position, cx));
                        }
                    })
                    .on_mouse_up(MouseButton::Left, move |_: &MouseUpEvent, _, _| {
                        let _ = &up;
                    }),
            )
            .child(
                div()
                    .flex()
                    .justify_between()
                    .text_xs()
                    .text_color(theme::rgb(theme::TEXT_DISABLED))
                    .children(NAMES.into_iter().map(|name| div().child(name))),
            )
    }
}
