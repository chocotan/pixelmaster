use std::sync::Arc;

use gpui_kit::{
    canvas, div, point, px, size, Context, Corners, Entity, ExternalPaths, InteractiveElement,
    IntoElement, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, Render,
    ScrollDelta, ScrollWheelEvent, StatefulInteractiveElement, Styled, Window,
};
use pm_engine::AdjustParams;

use crate::{
    bridge::RenderBridge,
    state::ProjectState,
    state::{AppMode, EditorState, EngineStatus, RenderState},
    theme,
};

pub struct CanvasView {
    render_state: Entity<RenderState>,
    editor: Entity<EditorState>,
    project: Entity<ProjectState>,
    bridge: Arc<RenderBridge>,
    zoom: f32,
    pan_x: f32,
    pan_y: f32,
    last_pointer: Option<gpui_kit::Point<gpui_kit::Pixels>>,
    comparing: bool,
}

impl CanvasView {
    pub fn new(
        render_state: Entity<RenderState>,
        editor: Entity<EditorState>,
        project: Entity<ProjectState>,
        bridge: Arc<RenderBridge>,
    ) -> Self {
        Self {
            render_state,
            editor,
            project,
            bridge,
            zoom: 1.0,
            pan_x: 0.0,
            pan_y: 0.0,
            last_pointer: None,
            comparing: false,
        }
    }

    pub fn compare_start(&mut self, cx: &mut Context<Self>) {
        if self.comparing {
            return;
        }
        self.comparing = true;
        eprintln!("[pixelmaster] compare start");
        let _ = self.bridge.submit_render(AdjustParams::default(), 1536, 1024);
        cx.notify();
    }

    pub fn compare_end(&mut self, cx: &mut Context<Self>) {
        if !self.comparing {
            return;
        }
        self.comparing = false;
        eprintln!("[pixelmaster] compare end");
        let _ = self
            .bridge
            .submit_render(self.editor.read(cx).params, 1536, 1024);
        cx.notify();
    }

    fn retry(&self, cx: &mut Context<Self>) {
        let _ = self
            .bridge
            .submit_render(self.editor.read(cx).params, 1536, 1024);
    }

    fn editor_overlay_enabled(&self, cx: &Context<Self>) -> bool {
        self.editor.read(cx).mask_overlay_enabled && self.editor.read(cx).mask_overlay.is_some()
    }

    fn zoom_by(&mut self, delta: f32, cx: &mut Context<Self>) {
        self.zoom = (self.zoom * (1.0 + delta)).clamp(0.1, 8.0);
        cx.notify();
    }
}

impl Render for CanvasView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let view = cx.entity();
        let render_state = self.render_state.read(cx);
        let frame = render_state.frame.clone();
        let mask_overlay = if self.editor_overlay_enabled(cx) {
            self.editor.read(cx).mask_overlay.clone()
        } else {
            None
        };
        let frame_size = render_state.frame_size;
        let zoom = self.zoom;
        let pan_x = self.pan_x;
        let pan_y = self.pan_y;
        let worker_error = match &render_state.engine_status {
            EngineStatus::WorkerDown(message) => Some(message.clone()),
            _ => None,
        };
        let status = match &render_state.engine_status {
            EngineStatus::Empty => "还没有照片",
            EngineStatus::Loading => "正在加载照片…",
            EngineStatus::Ready => "",
            EngineStatus::WorkerDown(_) => "渲染器不可用",
        };
        let gpu_ms = render_state.last_gpu_ms;
        let _ = render_state;

        let image_layer = frame.map(|frame| {
            canvas(
                move |bounds, _, _| {
                    (bounds, frame.clone(), mask_overlay.clone(), zoom, pan_x, pan_y)
                },
                move |bounds, (viewport, frame, mask_overlay, zoom, pan_x, pan_y), window, _| {
                    if frame_size.0 == 0 || frame_size.1 == 0 {
                        return;
                    }
                    let fit = (viewport.size.width / px(frame_size.0 as f32))
                        .min(viewport.size.height / px(frame_size.1 as f32));
                    let scale = fit * zoom;
                    let image_size = size(
                        px(frame_size.0 as f32) * scale,
                        px(frame_size.1 as f32) * scale,
                    );
                    let origin = point(
                        viewport.origin.x
                            + (viewport.size.width - image_size.width) / 2.0
                            + px(pan_x),
                        viewport.origin.y
                            + (viewport.size.height - image_size.height) / 2.0
                            + px(pan_y),
                    );
                    let _ = window.paint_image(
                        bounds,
                        gpui_kit::Bounds { origin, size: image_size },
                        Corners::default(),
                        frame,
                        0,
                        false,
                    );
                    if let Some(mask_overlay) = mask_overlay {
                        let _ = window.paint_image(
                            bounds,
                            gpui_kit::Bounds { origin, size: image_size },
                            Corners::default(),
                            mask_overlay,
                            0,
                            false,
                        );
                    }
                },
            )
            .size_full()
        });

        let down_view = view.clone();
        let mut viewport = div()
            .id("canvas-viewport")
            .relative()
            .flex_1()
            .min_w_0()
            .min_h_0()
            .overflow_hidden()
            .bg(theme::rgb(theme::APP_BG))
            .on_mouse_down(MouseButton::Left, move |event: &MouseDownEvent, _, cx| {
                down_view.update(cx, |view, cx| {
                    view.last_pointer = Some(event.position);
                    cx.notify();
                });
            })
            .on_mouse_move({
                let view = view.clone();
                move |event: &MouseMoveEvent, _, cx| {
                    if !event.dragging() {
                        return;
                    }
                    view.update(cx, |view, cx| {
                        if let Some(last) = view.last_pointer {
                            view.pan_x += f32::from(event.position.x) - f32::from(last.x);
                            view.pan_y += f32::from(event.position.y) - f32::from(last.y);
                        }
                        view.last_pointer = Some(event.position);
                        cx.notify();
                    });
                }
            })
            .on_mouse_up(MouseButton::Left, {
                let view = view.clone();
                move |_: &MouseUpEvent, _, cx| {
                    view.update(cx, |view, cx| {
                        view.last_pointer = None;
                        cx.notify();
                    });
                }
            })
            .on_scroll_wheel({
                let view = view.clone();
                move |event: &ScrollWheelEvent, _, cx| {
                    let amount = match event.delta {
                        ScrollDelta::Lines(delta) => delta.y * 0.08,
                        ScrollDelta::Pixels(delta) => f32::from(delta.y) * 0.002,
                    };
                    view.update(cx, |view, cx| view.zoom_by(amount, cx));
                }
            })
            .on_key_down({
                let view = view.clone();
                move |event, _, cx| {
                    if matches!(event.keystroke.key.as_str(), "\\" | "backslash") {
                        view.update(cx, |view, cx| view.compare_start(cx));
                        cx.stop_propagation();
                    }
                }
            })
            .on_key_up({
                let view = view.clone();
                move |event, _, cx| {
                    if matches!(event.keystroke.key.as_str(), "\\" | "backslash") {
                        view.update(cx, |view, cx| view.compare_end(cx));
                        cx.stop_propagation();
                    }
                }
            })
            .on_drop::<ExternalPaths>({
                let project = self.project.clone();
                let editor = self.editor.clone();
                move |paths, _, cx| {
                    let paths = paths.paths().to_vec();
                    if paths.is_empty() {
                        return;
                    }
                    project.update(cx, |state, cx| {
                        if let Some(store) = state.store.as_mut() {
                            store.append_photos(paths);
                            let _ = store.save();
                            cx.notify();
                        }
                    });
                    editor.update(cx, |_, cx| cx.notify());
                }
            })
            .drag_over::<ExternalPaths>(|style, _, _, _| style.bg(theme::rgb(theme::HAIRLINE)));

        if let Some(image_layer) = image_layer {
            viewport = viewport.child(image_layer);
        } else if !status.is_empty() {
            let editor = self.editor.clone();
            viewport = viewport.child(
                div()
                    .absolute()
                    .inset_0()
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .gap_2()
                    .text_color(theme::rgb(theme::TEXT_SECONDARY))
                    .child(status)
                    .child(
                        div()
                            .id("canvas-open-photo")
                            .px_3()
                            .py_2()
                            .bg(theme::rgb(theme::ACCENT))
                            .text_color(theme::rgb(theme::TEXT_PRIMARY))
                            .on_click(move |_, _, cx| {
                                editor.update(cx, |state, cx| {
                                    state.mode = AppMode::Library;
                                    cx.notify();
                                });
                            })
                            .child("打开照片"),
                    ),
            );
        }
        let compare_down = view.clone();
        let compare_up = view.clone();
        viewport = viewport.child(
            div()
                .id("canvas-compare")
                .absolute()
                .top_2()
                .right_2()
                .px_2()
                .py_1()
                .bg(theme::rgb(theme::RAISED_BG))
                .text_color(theme::rgb(theme::TEXT_PRIMARY))
                .child("对比")
                .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                    compare_down.update(cx, |view, cx| {
                        view.compare_start(cx);
                        cx.stop_propagation();
                    });
                })
                .on_mouse_up(MouseButton::Left, move |_, _, cx| {
                    compare_up.update(cx, |view, cx| {
                        view.compare_end(cx);
                        cx.stop_propagation();
                    });
                }),
        );
        if let Some(message) = worker_error {
            let retry_view = view.clone();
            viewport = viewport.child(
                div()
                    .absolute()
                    .top_2()
                    .left_2()
                    .right_2()
                    .flex()
                    .items_center()
                    .gap_2()
                    .p_2()
                    .bg(theme::rgb(theme::RAISED_BG))
                    .border_1()
                    .border_color(theme::rgb(theme::HISTO_R))
                    .text_color(theme::rgb(theme::TEXT_PRIMARY))
                    .child(format!("渲染失败：{message}"))
                    .child(
                        div()
                            .id("canvas-retry")
                            .px_2()
                            .py_1()
                            .bg(theme::rgb(theme::ACCENT))
                            .child("重试")
                            .on_click(move |_, _, cx| retry_view.update(cx, |view, cx| view.retry(cx))),
                    ),
            );
        }
        if let Some(gpu_ms) = gpu_ms {
            viewport = viewport.child(
                div()
                    .absolute()
                    .bottom_3()
                    .right_3()
                    .text_color(theme::rgb(theme::TEXT_DISABLED))
                    .child(format!("GPU {:.1} ms", gpu_ms)),
            );
        }
        viewport
    }
}
