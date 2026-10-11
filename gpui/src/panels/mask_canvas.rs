//! Geometry pins/gestures only; the host composites the Halide overlay image.
use crate::{
    masks::*,
    remove::{ImageViewport, Point},
    theme,
};
use gpui_kit::{
    div, px, Context, Entity, InteractiveElement, IntoElement, MouseButton, MouseDownEvent,
    MouseMoveEvent, MouseUpEvent, ParentElement, Render, Styled, Window,
};
use pm_engine::crop::{CropSettings, SourceSize};

/// Mapping uses source pixel boundaries, then clamps to legal pixel centers.
pub fn window_to_source(
    viewport: ImageViewport,
    size: [u32; 2],
    crop: CropSettings,
    x: f32,
    y: f32,
) -> Option<[f32; 2]> {
    if size[0] < 2 || size[1] < 2 {
        return None;
    }
    let uv = viewport.normalized(x, y)?;
    let frame = crop
        .frame(SourceSize {
            width: size[0],
            height: size[1],
        })
        .ok()?;
    let xy = frame.output_to_source([uv.x as f64, uv.y as f64]);
    if xy
        .iter()
        .enumerate()
        .any(|(i, v)| !v.is_finite() || *v < -0.001 || *v > size[i] as f64 + 0.001)
    {
        return None;
    }
    Some(std::array::from_fn(|i| {
        (xy[i].clamp(0.5, size[i] as f64 - 0.5) / size[i] as f64) as f32
    }))
}
pub fn source_to_local(
    viewport: ImageViewport,
    size: [u32; 2],
    crop: CropSettings,
    p: [f32; 2],
) -> Option<[f32; 2]> {
    let frame = crop
        .frame(SourceSize {
            width: size[0],
            height: size[1],
        })
        .ok()?;
    let uv = frame.source_to_output([p[0] as f64 * size[0] as f64, p[1] as f64 * size[1] as f64]);
    if uv.iter().any(|v| !v.is_finite()) {
        return None;
    }
    Some([
        uv[0] as f32 * viewport.width,
        uv[1] as f32 * viewport.height,
    ])
}
fn pins(g: &CustomMaskGeometry) -> Vec<[f32; 2]> {
    match g {
        CustomMaskGeometry::Brush { points, .. } => points.first().copied().into_iter().collect(),
        CustomMaskGeometry::Linear { start, end, .. } => vec![*start, *end],
        CustomMaskGeometry::Radial { center, radii, .. } => vec![
            *center,
            [center[0] + radii[0], center[1]],
            [center[0], center[1] + radii[1]],
        ],
        _ => vec![],
    }
}
#[derive(Clone, Copy)]
struct Drag {
    slot: usize,
    component: Option<usize>,
    handle: usize,
    previous: [f32; 2],
}
pub struct MaskCanvas {
    session: Entity<CustomMaskSession>,
    viewport: ImageViewport,
    local_origin: Point,
    source_size: [u32; 2],
    crop: CropSettings,
    drag: Option<Drag>,
    _subscription: gpui_kit::Subscription,
}
impl MaskCanvas {
    pub fn new(session: Entity<CustomMaskSession>, cx: &mut Context<Self>) -> Self {
        let observer = cx.observe(&session, |s, _, cx| {
            if s.session.read(cx).draft.is_none() {
                s.drag = None;
            }
            cx.notify();
        });
        Self {
            session,
            viewport: Default::default(),
            local_origin: Default::default(),
            source_size: [0; 2],
            crop: Default::default(),
            drag: None,
            _subscription: observer,
        }
    }
    /// Window image bounds; local origin in positioned CanvasView parent.
    pub fn set_geometry(
        &mut self,
        viewport: ImageViewport,
        local_origin: Point,
        source_size: [u32; 2],
        crop: CropSettings,
        cx: &mut Context<Self>,
    ) {
        if self.viewport != viewport
            || self.local_origin != local_origin
            || self.source_size != source_size
            || self.crop != crop
        {
            self.viewport = viewport;
            self.local_origin = local_origin;
            self.source_size = source_size;
            self.crop = crop;
            self.drag = None;
            self.session.update(cx, |s, cx| {
                s.draft = None;
                s.picking = false;
                cx.notify();
            });
            cx.notify();
        }
    }
    fn begin(&mut self, x: f32, y: f32, cx: &mut Context<Self>) {
        if self.session.read(cx).busy {return;}
        let Some(p) = window_to_source(self.viewport, self.source_size, self.crop, x, y) else {
            return;
        };
        if self.session.read(cx).picking {
            self.session.update(cx, |s, cx| s.pick(p, cx));
            return;
        }
        let state = &self.session.read(cx).state;
        let Some(slot) = state.selected_slot else {
            return;
        };
        let hit = state.selected_component.and_then(|index| {
            pins(&state.document.slots[slot].components[index].geometry)
                .into_iter()
                .enumerate()
                .find_map(|(handle, q)| {
                    let q = source_to_local(self.viewport, self.source_size, self.crop, q)?;
                    ((q[0] + self.viewport.x - x).hypot(q[1] + self.viewport.y - y) <= 12.0)
                        .then_some((index, handle))
                })
        });
        let session = self.session.read(cx);
        if hit.is_none() && matches!(session.tool, MaskTool::Luminance | MaskTool::Color) {
            return;
        }
        let component = hit
            .map(|(index, _)| state.document.slots[slot].components[index].clone())
            .unwrap_or_else(|| CustomMaskComponent {
                operation: session.operation,
                geometry: session.tool.geometry(
                    p,
                    session.radius,
                    session.feather,
                    session.density,
                ),
            });
        if hit.is_none()
            && state
                .document
                .slots
                .iter()
                .map(|s| s.components.len())
                .sum::<usize>()
                >= MAX_CUSTOM_MASK_COMPONENTS
        {
            self.session.update(cx, |s, cx| {
                s.error = Some("全图最多 256 个组件".into());
                cx.notify();
            });
            return;
        }
        self.drag = Some(Drag {
            slot,
            component: hit.map(|v| v.0),
            handle: hit.map(|v| v.1).unwrap_or(0),
            previous: p,
        });
        self.session.update(cx, |s, cx| {
            s.draft = Some(component);
            s.error = None;
            cx.notify();
        });
    }
    fn extend(&mut self, x: f32, y: f32, cx: &mut Context<Self>) {
        let Some(p) = window_to_source(self.viewport, self.source_size, self.crop, x, y) else {
            return;
        };
        let Some(mut drag) = self.drag else {
            return;
        };
        let size = self.source_size;
        let mut rejected = false;
        self.session.update(cx, |s, cx| {
            let existing_points = s
                .state
                .document
                .slots
                .iter()
                .flat_map(|s| &s.components)
                .enumerate()
                .map(|(_, c)| match &c.geometry {
                    CustomMaskGeometry::Brush { points, .. } => points.len(),
                    _ => 0,
                })
                .sum::<usize>();
            let Some(draft) = s.draft.as_mut() else {
                return;
            };
            match &mut draft.geometry {
                CustomMaskGeometry::Brush { points, radius, .. } => {
                    if drag.component.is_some() {
                        let delta = [p[0] - drag.previous[0], p[1] - drag.previous[1]];
                        if points.iter().all(|q| {
                            (0..2).all(|i| {
                                q[i] + delta[i] >= 0.5 / size[i] as f32
                                    && q[i] + delta[i] <= 1.0 - 0.5 / size[i] as f32
                            })
                        }) {
                            for q in points {
                                for i in 0..2 {
                                    q[i] += delta[i];
                                }
                            }
                            drag.previous = p;
                        }
                    } else {
                        let last = *points.last().unwrap();
                        let distance = ((last[0] - p[0]) * size[0] as f32)
                            .hypot((last[1] - p[1]) * size[1] as f32);
                        if distance >= (*radius * size[0].min(size[1]) as f32 * 0.2).max(0.5) {
                            if existing_points + points.len() >= MAX_CUSTOM_MASK_POINTS {
                                s.error = Some("全图最多 256 个画笔点；此次笔画未保存".into());
                                rejected = true;
                            } else {
                                points.push(p);
                            }
                        }
                    }
                }
                CustomMaskGeometry::Linear { start, end, .. } => {
                    if drag.component.is_some() && drag.handle == 0 {
                        *start = p;
                    } else {
                        *end = p;
                    }
                }
                CustomMaskGeometry::Radial { center, radii, .. } => {
                    if drag.component.is_some() && drag.handle == 0 {
                        *center = p;
                    } else {
                        let min = [
                            (0.5 / size[0] as f32).max(1.0 / 16384.0),
                            (0.5 / size[1] as f32).max(1.0 / 16384.0),
                        ];
                        if drag.component.is_none() || drag.handle == 1 {
                            radii[0] = (p[0] - center[0]).abs().max(min[0]);
                        }
                        if drag.component.is_none() || drag.handle == 2 {
                            radii[1] = (p[1] - center[1]).abs().max(min[1]);
                        }
                    }
                }
                _ => {}
            }
            if rejected {
                s.draft = None;
            }
            cx.notify();
        });
        self.drag = if rejected { None } else { Some(drag) };
    }
    fn finish(&mut self, cx: &mut Context<Self>) {
        let Some(drag) = self.drag.take() else {
            return;
        };
        let size = self.source_size;
        self.session.update(cx, |s, cx| {
            let Some(component) = s.draft.take() else {
                return;
            };
            s.edit(cx, |state| {
                if state.selected_slot != Some(drag.slot) {
                    return Err("蒙版已切换；手势取消".into());
                }
                if let Some(i) = drag.component {
                    state.document.slots[drag.slot].components[i] = component;
                    state.selected_component = Some(i);
                } else {
                    state.add(component)?;
                }
                state
                    .document
                    .validate_source(size[0], size[1])
                    .map_err(|e| format!("手势太小或超出蒙版限制：{e}"))?;
                Ok(MaskAction::Edit)
            });
        });
    }
}
impl Render for MaskCanvas {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let session = self.session.read(cx);
        let geometry = session
            .draft
            .as_ref()
            .or_else(|| session.state.component())
            .map(|c| &c.geometry);
        let marks = geometry
            .into_iter()
            .flat_map(pins)
            .enumerate()
            .filter_map(|(i, p)| {
                let p = source_to_local(self.viewport, self.source_size, self.crop, p)?;
                Some(
                    div()
                        .id(("custom-mask-pin", i))
                        .absolute()
                        .left(px(p[0] - 5.0))
                        .top(px(p[1] - 5.0))
                        .w(px(10.0))
                        .h(px(10.0))
                        .rounded_full()
                        .border_2()
                        .border_color(theme::rgb(theme::TEXT_PRIMARY))
                        .bg(theme::rgb(theme::ACCENT)),
                )
            })
            .collect::<Vec<_>>();
        div()
            .id("custom-mask-canvas")
            .absolute()
            .left(px(self.local_origin.x))
            .top(px(self.local_origin.y))
            .w(px(self.viewport.width))
            .h(px(self.viewport.height))
            .overflow_hidden()
            .children(marks)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|s, event: &MouseDownEvent, _, cx| {
                    s.begin(event.position.x.into(), event.position.y.into(), cx);
                    cx.stop_propagation();
                }),
            )
            .on_mouse_move(cx.listener(|s, event: &MouseMoveEvent, _, cx| {
                if event.dragging() {
                    s.extend(event.position.x.into(), event.position.y.into(), cx);
                    cx.stop_propagation();
                }
            }))
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|s, _: &MouseUpEvent, _, cx| {
                    s.finish(cx);
                    cx.stop_propagation();
                }),
            )
            .on_mouse_up_out(
                MouseButton::Left,
                cx.listener(|s, _: &MouseUpEvent, _, cx| s.finish(cx)),
            )
    }
}
