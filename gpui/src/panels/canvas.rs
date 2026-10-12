use std::sync::Arc;

use gpui_kit::{
    canvas, div, point, px, size, Context, Corners, Entity, ExternalPaths, InteractiveElement,
    IntoElement, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement, Render,
    ScrollDelta, ScrollWheelEvent, StatefulInteractiveElement, Styled, Window,
};
use gpui_kit::{
    component::{tooltip::Tooltip, Icon, IconName},
    Pixels, Size,
};

use crate::{
    bridge::RenderBridge,
    state::ProjectState,
    state::{AppMode, EditorState, EngineStatus, RenderState},
    theme,
};
use gpui_kit::component::WindowExt;
use pm_engine::AdjustParams;

pub struct CanvasView {
    render_state: Entity<RenderState>,
    editor: Entity<EditorState>,
    project: Entity<ProjectState>,
    bridge: Arc<RenderBridge>,
    crop_tool: Option<Entity<super::crop::CropPanel>>,
    remove_canvas: Option<Entity<super::remove::RemoveCanvas>>,
    mask_canvas:Option<Entity<super::mask_canvas::MaskCanvas>>,
    crop_drag: Option<(
        pm_engine::crop::CropSettings,
        pm_engine::crop::CropHandle,
        [f64; 2],
    )>,
    straighten_armed: bool,
    straighten_start: Option<[f64; 2]>,
    crop_rotate:Option<(pm_engine::crop::CropSettings,f64)>,
    crop_guide: (super::crop_guides::CropGuide, u8),
    point_sample_hold: bool,
    zoom: f32,
    display_scale_factor:f32,
    pan_x: f32,
    pan_y: f32,
    last_pointer: Option<gpui_kit::Point<gpui_kit::Pixels>>,
    comparing: bool,
    hires_sent: Option<(bool, [u32; 4], Option<std::time::Instant>)>,
    poll_started: bool,
    viewport_size: Size<Pixels>,
    viewport_origin: gpui_kit::Point<Pixels>,
    _subscriptions: Vec<gpui_kit::Subscription>,
}

fn anchored_pan(
    old_zoom: f32,
    new_zoom: f32,
    pan: (f32, f32),
    cursor_from_center: (f32, f32),
) -> (f32, f32) {
    let ratio = new_zoom / old_zoom;
    (
        cursor_from_center.0 - (cursor_from_center.0 - pan.0) * ratio,
        cursor_from_center.1 - (cursor_from_center.1 - pan.1) * ratio,
    )
}

/// Visible source-space rectangle for the current view. Origin/size are the
/// laid-out preview image in window space; the source shares its aspect ratio.
fn visible_source_rect(
    origin_x: f32,
    origin_y: f32,
    image_w: f32,
    image_h: f32,
    source_size: (u32, u32),
    viewport_size: Size<Pixels>,
) -> Option<[i64; 4]> {
    if image_w <= 0.0 || image_h <= 0.0 {
        return None;
    }
    let sx = (f32::from(viewport_size.width) * 0.0 - origin_x) / image_w * source_size.0 as f32;
    let sy = (f32::from(viewport_size.height) * 0.0 - origin_y) / image_h * source_size.1 as f32;
    let sw = f32::from(viewport_size.width) / image_w * source_size.0 as f32;
    let sh = f32::from(viewport_size.height) / image_h * source_size.1 as f32;
    Some([
        sx.floor() as i64,
        sy.floor() as i64,
        sw.ceil() as i64,
        sh.ceil() as i64,
    ])
}

/// Clamp a source-space rect to the source bounds and the render contract's
/// preview envelope (4096 wide, 8192 tall, 25M pixels).
fn clamp_hires_region(rect: Option<[i64; 4]>, source: (u32, u32)) -> Option<[u32; 4]> {
    const MAX_W: i64 = 4_096;
    const MAX_H: i64 = 8_192;
    const MAX_PIXELS: i64 = 25_165_824;
    let [x, y, w, h] = rect?;
    let (mut x, mut y, mut w, mut h) = (x.max(0), y.max(0), w.max(0), h.max(0));
    x = x.min(source.0 as i64).min(MAX_W);
    y = y.min(source.1 as i64).min(MAX_H);
    w = w.min(source.0 as i64 - x).min(MAX_W);
    h = h.min(source.1 as i64 - y).min(MAX_H);
    while w > 0 && h > 0 && w * h > MAX_PIXELS {
        if w >= h {
            w /= 2;
        } else {
            h /= 2;
        }
    }
    if w <= 0 || h <= 0 {
        return None;
    }
    Some([x as u32, y as u32, w as u32, h as u32])
}

impl CanvasView {
    pub fn new(
        cx: &mut Context<Self>,
        render_state: Entity<RenderState>,
        editor: Entity<EditorState>,
        project: Entity<ProjectState>,
        bridge: Arc<RenderBridge>,
    ) -> Self {
        let subscriptions = vec![
            cx.observe(&render_state, |view, state, cx| {
                let status = state.read(cx).engine_status.clone();
                if matches!(status, EngineStatus::Loading | EngineStatus::Empty) {
                    view.zoom = 1.0;
                    view.pan_x = 0.0;
                    view.pan_y = 0.0;
                    view.last_pointer = None;
                    view.comparing = false;
                    view.hires_sent = None;
                    view.crop_tool = None;
                    view.crop_drag = None;
                    view.crop_rotate=None;
                    view.straighten_start = None;
                }
                cx.notify();
            }),
            cx.observe(&editor, |_, _, cx| cx.notify()),
        ];
        Self {
            render_state,
            editor,
            project,
            bridge,
            crop_tool: None,
            remove_canvas: None,
            mask_canvas:None,
            crop_drag: None,
            straighten_armed: false,
            straighten_start: None,
            crop_rotate:None,
            crop_guide: (super::crop_guides::CropGuide::Thirds, 0),
            point_sample_hold: false,
            zoom: 1.0,
            display_scale_factor:1.0,
            pan_x: 0.0,
            pan_y: 0.0,
            last_pointer: None,
            comparing: false,
            hires_sent: None,
            poll_started: false,
            viewport_size: gpui_kit::size(px(1.0), px(1.0)),
            viewport_origin: point(px(0.0), px(0.0)),
            _subscriptions: subscriptions,
        }
    }

    pub fn set_crop_tool(
        &mut self,
        crop: Option<Entity<super::crop::CropPanel>>,
        cx: &mut Context<Self>,
    ) {
        self.crop_tool = crop;
        self.crop_drag = None;
        self.crop_rotate=None;
        self.straighten_armed = false;
        self.straighten_start = None;
        cx.notify();
    }

    pub fn set_mask_canvas(&mut self,canvas:Option<Entity<super::mask_canvas::MaskCanvas>>,cx:&mut Context<Self>) {
        self.mask_canvas=canvas;cx.notify();
    }
    pub fn set_remove_canvas(
        &mut self,
        remove: Option<Entity<super::remove::RemoveCanvas>>,
        cx: &mut Context<Self>,
    ) {
        self.remove_canvas = remove;
        cx.notify();
    }

    pub fn start_straighten(&mut self, active:bool,cx: &mut Context<Self>) {
        self.straighten_armed = active;
        self.straighten_start = None;
        cx.notify();
    }

    pub fn set_crop_guide(
        &mut self,
        guide: super::crop_guides::CropGuide,
        orient: u8,
        cx: &mut Context<Self>,
    ) {
        self.crop_guide = (guide, orient);
        cx.notify();
    }

    fn crop_point(
        &self,
        position: gpui_kit::Point<Pixels>,
        cx: &Context<Self>,
    ) -> Option<([f64; 2], [f64; 2])> {
        let (w, h) = self.render_state.read(cx).frame_size;
        if w == 0 || h == 0 {
            return None;
        }
        let scale = (f32::from(self.viewport_size.width) / w as f32)
            .min(f32::from(self.viewport_size.height) / h as f32)
            * self.zoom;
        let (iw, ih) = (w as f32 * scale, h as f32 * scale);
        let ox = f32::from(self.viewport_origin.x)
            + (f32::from(self.viewport_size.width) - iw) / 2.0
            + self.pan_x;
        let oy = f32::from(self.viewport_origin.y)
            + (f32::from(self.viewport_size.height) - ih) / 2.0
            + self.pan_y;
        Some((
            [
                (f32::from(position.x) - ox) as f64 / iw as f64,
                (f32::from(position.y) - oy) as f64 / ih as f64,
            ],
            [iw as f64, ih as f64],
        ))
    }

    pub fn fit(&mut self, cx: &mut Context<Self>) {
        self.zoom = 1.0;
        self.pan_x = 0.0;
        self.pan_y = 0.0;
        cx.notify();
    }

    pub fn actual_size(&mut self, window: &Window, cx: &mut Context<Self>) {
        let source = self.render_state.read(cx).output_source_size();
        if source.0 == 0 || source.1 == 0 {
            return;
        }
        let fit = (f32::from(self.viewport_size.width) / source.0 as f32)
            .min(f32::from(self.viewport_size.height) / source.1 as f32);
        self.zoom = 1.0 / (fit * window.scale_factor()).max(0.0001);
        self.pan_x = 0.0;
        self.pan_y = 0.0;
        cx.notify();
    }

    pub fn is_fit(&self) -> bool {
        self.zoom == 1.0 && self.pan_x == 0.0 && self.pan_y == 0.0
    }
    fn source_fit_scale(&self,cx:&gpui_kit::App)->Option<f32> {
        let source=self.render_state.read(cx).output_source_size();
        if source.0==0 || source.1==0 {return None;}
        Some((f32::from(self.viewport_size.width)/source.0 as f32)
            .min(f32::from(self.viewport_size.height)/source.1 as f32)*self.display_scale_factor)
    }
    pub fn zoom_percent(&self,cx:&gpui_kit::App)->Option<f32> {
        self.source_fit_scale(cx).map(|fit|fit*self.zoom*100.0)
    }

    /// Preview quality of the displayed frame relative to the decoded source.
    pub fn preview_quality(&self, cx: &gpui_kit::App) -> Option<String> {
        let state = self.render_state.read(cx);
        let (frame, source) = (state.frame_size, state.source_size);
        if frame.0 == 0 || source.0 == 0 {
            return None;
        }
        Some(if frame.0 >= source.0 && frame.1 >= source.1 {
            "原图分辨率".into()
        } else {
            format!(
                "预览 {}×{} · 原图 {}×{}",
                frame.0, frame.1, source.0, source.1
            )
        })
    }

    pub fn compare_button(&self, view: Entity<Self>, ready: bool) -> impl IntoElement {
        let down = view.clone();
        let up = view.clone();
        div()
            .id("canvas-compare")
            .size(px(30.0))
            .flex()
            .items_center()
            .justify_center()
            .bg(theme::rgb(if self.comparing {
                theme::HAIRLINE
            } else {
                theme::RAISED_BG
            }))
            .text_color(theme::rgb(if ready {
                theme::TEXT_PRIMARY
            } else {
                theme::TEXT_DISABLED
            }))
            .tooltip(|w, cx| Tooltip::new("按住对比原图").build(w, cx))
            .child(Icon::new(IconName::Replace).size(px(16.0)))
            .on_mouse_down(MouseButton::Left, move |_, _, cx| {
                if ready {
                    down.update(cx, |v, cx| v.compare_start(cx));
                }
                cx.stop_propagation();
            })
            .on_mouse_up(MouseButton::Left, move |_, _, cx| {
                up.update(cx, |v, cx| v.compare_end(cx));
                cx.stop_propagation();
            })
            .on_mouse_up_out(MouseButton::Left, move |_, _, cx| {
                view.update(cx, |v, cx| v.compare_end(cx))
            })
    }

    pub fn compare_start(&mut self, cx: &mut Context<Self>) {
        if self.comparing || self.render_state.read(cx).frame.is_none() {
            return;
        }
        self.comparing = true;
        eprintln!("[pixelmaster] compare start");
        let state = self.render_state.read(cx);
        let size = state.frame_size;
        if size.0 > 0 && (state.source_frame.is_none() || state.source_frame_size != size) {
            let _ = self
                .bridge
                .request_source_frame(size.0, size.1, state.frame_crop);
        }
        cx.notify();
    }

    pub fn compare_end(&mut self, cx: &mut Context<Self>) {
        if !self.comparing {
            return;
        }
        self.comparing = false;
        eprintln!("[pixelmaster] compare end");
        cx.notify();
    }

    /// Request a native-resolution tile of the visible region once the preview
    /// frame is being upscaled. Identity (compare) tiles use default params.
    fn poll_hires(&mut self, cx: &mut Context<Self>) {
        if self.crop_tool.is_some() {
            return;
        }
        let state = self.render_state.read(cx);
        let (frame_size, source_size) = (state.frame_size, state.output_source_size());
        if std::env::var_os("PM_UI_TRACE").is_some() {
            eprintln!("[pixelmaster] poll_hires frame={frame_size:?} source={source_size:?}");
        }
        if frame_size.0 == 0 || frame_size.1 == 0 || source_size.0 == 0 || source_size.1 == 0 {
            return;
        }
        let fit = (f32::from(self.viewport_size.width) / frame_size.0 as f32)
            .min(f32::from(self.viewport_size.height) / frame_size.1 as f32);
        let scale = fit * self.zoom;
        if std::env::var_os("PM_UI_TRACE").is_some() {
            eprintln!(
                "[pixelmaster] poll_hires viewport={:?} frame={frame_size:?} zoom={} fit={fit:.3} scale={scale:.3} comparing={} have={}",
                self.viewport_size,
                self.zoom,
                self.comparing,
                if self.comparing { state.hires_source.is_some() } else { state.hires.is_some() }
            );
        }
        if scale <= 1.05 {
            self.hires_sent = None;
            return;
        }
        let identity = self.comparing;
        let have = if identity {
            state.hires_source.is_some()
        } else {
            state.hires.is_some()
        };
        let frame_stamp = if identity { None } else { state.frame_at };
        // 参数刚变过（交互渲染还在落）时先不发：避免每次新帧都作废
        // 刚到的高清块，形成“永远在等高清”的循环。
        let settling = state
            .frame_at
            .is_some_and(|at| at.elapsed() < std::time::Duration::from_millis(400));
        if !have && settling {
            return;
        }
        let image_w = frame_size.0 as f32 * scale;
        let image_h = frame_size.1 as f32 * scale;
        let origin_x = (f32::from(self.viewport_size.width) - image_w) / 2.0 + self.pan_x;
        let origin_y = (f32::from(self.viewport_size.height) - image_h) / 2.0 + self.pan_y;
        let rect = clamp_hires_region(
            visible_source_rect(
                origin_x,
                origin_y,
                image_w,
                image_h,
                source_size,
                self.viewport_size,
            ),
            source_size,
        );
        drop(state);
        let Some(rect) = rect else {
            return;
        };
        // Keep the old sharp window visible, but refresh it after every edited
        // base frame even when its coordinates have not changed.
        if have && self.hires_sent == Some((identity, rect, frame_stamp)) {
            return;
        }
        let params = if identity {
            AdjustParams {
                crop: self.render_state.read(cx).frame_crop,
                apply_curve: 0.0,
                ..Default::default()
            }
        } else {
            self.editor.read(cx).params
        };
        if self
            .bridge
            .request_hires_region(rect[0], rect[1], rect[2], rect[3], params, identity)
            .is_ok()
        {
            self.hires_sent = Some((identity, rect, frame_stamp));
        }
    }

    fn retry(&self, cx: &mut Context<Self>) {
        let editor = self.editor.read(cx);
        let result = if let Some(path) = self.project.read(cx).source_path.clone() {
            self.bridge.load_source(path).and_then(|_| {
                self.bridge
                    .restore_editor(editor.params, &editor.curves, &editor.local_curves)
            })
        } else {
            self.bridge.submit_render(editor.params, 1536, 1024)
        };
        if let Err(error) = result {
            eprintln!("[pixelmaster] retry failed: {error:#}");
        }
    }

    fn editor_overlay_enabled(&self, cx: &Context<Self>) -> bool {
        let editor = self.editor.read(cx);
        !self.comparing
            && editor.shows_mask_overlay()
            && (editor.mask_overlay_enabled || editor.mask_hover.is_some())
            && editor.mask_overlay.is_some()
    }

    fn zoom_at(
        &mut self,
        delta: f32,
        pointer: gpui_kit::Point<gpui_kit::Pixels>,
        cx: &mut Context<Self>,
    ) {
        let old_zoom = self.zoom;
        let Some(fit)=self.source_fit_scale(cx) else {return;};
        let new_zoom = bounded_zoom(old_zoom,delta,fit);
        if (new_zoom - old_zoom).abs() < f32::EPSILON {
            return;
        }
        // Keep the source pixel under the cursor fixed while the scale changes.
        // The viewport origin is irrelevant because both terms use the same window space.
        let center = point(
            self.viewport_origin.x + self.viewport_size.width / 2.0,
            self.viewport_origin.y + self.viewport_size.height / 2.0,
        );
        let cursor_x = f32::from(pointer.x) - f32::from(center.x);
        let cursor_y = f32::from(pointer.y) - f32::from(center.y);
        let (pan_x, pan_y) = anchored_pan(
            old_zoom,
            new_zoom,
            (self.pan_x, self.pan_y),
            (cursor_x, cursor_y),
        );
        self.pan_x = pan_x;
        self.pan_y = pan_y;
        self.zoom = new_zoom;
        if std::env::var_os("PM_UI_TRACE").is_some() {
            eprintln!("[pixelmaster] view zoom percent={:.2}",new_zoom*fit*100.0);
        }
        cx.notify();
    }
}

fn bounded_zoom(old_zoom:f32,delta:f32,physical_fit:f32)->f32 {
    let maximum=5.0/physical_fit.max(0.0001);
    (old_zoom*(1.0+delta)).clamp(0.1f32.min(maximum),maximum)
}

#[cfg(test)]
mod tests {
    #[test]
    fn maximum_zoom_is_five_hundred_percent_of_source_pixels() {
        for physical_fit in [0.05,0.2,0.4,1.0,2.0] {
            let maximum=super::bounded_zoom(1.0,10000.0,physical_fit);
            assert!((maximum*physical_fit-5.0).abs()<1e-5);
            assert_eq!(super::bounded_zoom(maximum,0.2,physical_fit),maximum);
            assert!(super::bounded_zoom(maximum,-0.2,physical_fit)<maximum);
        }
        assert!(super::bounded_zoom(8.0,0.2,0.05)>8.0,
            "a large original must zoom beyond the former fit-relative cap");
    }
    #[test]
    fn clamp_hires_region_respects_source_and_envelope() {
        let clamped = super::clamp_hires_region(Some([0, 0, 999_999, 999_999]), (4688, 7028));
        assert_eq!(clamped, Some([0, 0, 4_096, 3_514]));
        let offset = super::clamp_hires_region(Some([-50, 7_000, 2_000, 4_000]), (4688, 7028));
        assert_eq!(offset, Some([0, 7_000, 2_000, 28]));
        assert_eq!(super::clamp_hires_region(None, (4688, 7028)), None);
        assert_eq!(
            super::clamp_hires_region(Some([10, 10, 0, 500]), (4688, 7028)),
            None
        );
    }

    #[test]
    fn zoom_anchor_keeps_the_source_point_under_the_cursor() {
        let pan = (10.0, -5.0);
        let cursor = (100.0, 40.0);
        let next = super::anchored_pan(1.0, 2.0, pan, cursor);
        let before = ((cursor.0 - pan.0) / 1.0, (cursor.1 - pan.1) / 1.0);
        let after = ((cursor.0 - next.0) / 2.0, (cursor.1 - next.1) / 2.0);
        assert!((before.0 - after.0).abs() < f32::EPSILON);
        assert!((before.1 - after.1).abs() < f32::EPSILON);
    }
}

impl Render for CanvasView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.display_scale_factor=window.scale_factor();
        if let Some(fit)=self.source_fit_scale(cx) {
            let limited=bounded_zoom(self.zoom,0.0,fit);
            if limited!=self.zoom {self.zoom=limited;cx.notify();}
        }
        if !self.poll_started {
            self.poll_started = true;
            let view = cx.entity();
            cx.spawn(async move |view, cx| loop {
                cx.background_executor()
                    .timer(std::time::Duration::from_millis(150))
                    .await;
                if view.update(cx, |v, cx| v.poll_hires(cx)).is_err() {
                    break;
                }
            })
            .detach();
        }
        let view = cx.entity();
        let render_state = self.render_state.read(cx);
        if std::env::var_os("PM_UI_TRACE").is_some() {
            eprintln!(
                "[pixelmaster] canvas render frame={:?} gpu_ms={:?}",
                render_state.frame_size, render_state.last_gpu_ms
            );
        }
        let frame = render_state.frame.clone();
        let source_frame = render_state.source_frame.clone();
        let hires = if render_state.remove_diagnostic { None } else { render_state.hires.clone() };
        let hires_rect = render_state.hires_rect;
        let hires_source = render_state.hires_source.clone();
        let hires_source_rect = render_state.hires_source_rect;
        let source_size = render_state.output_source_size();
        let remove_source_size=render_state.source_size;
        let remove_crop=render_state.frame_crop;
        let comparing = self.comparing;
        let crop_settings = self.crop_tool.as_ref().map(|crop| crop.read(cx).settings());
        let remove_canvas = self.remove_canvas.clone();
        let mask_canvas=self.mask_canvas.clone();
        let crop_guide = self.crop_guide;
        let mask_overlay = if !comparing && self.editor_overlay_enabled(cx) {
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

        let frame_bounds_view = view.clone();
        let remove_bounds = remove_canvas.clone();
        let mask_bounds=mask_canvas.clone();
        let image_layer = frame.map(|frame| {
            canvas(
                move |bounds, _, cx| {
                    frame_bounds_view.update(cx,|v,cx| {
                        let changed=v.viewport_origin!=bounds.origin || v.viewport_size!=bounds.size;
                        v.viewport_origin = bounds.origin;
                        v.viewport_size = bounds.size;
                        if changed {cx.notify();}
                    });
                    if let Some(remove) = &remove_bounds {
                        let scale=(bounds.size.width/px(frame_size.0.max(1) as f32))
                            .min(bounds.size.height/px(frame_size.1.max(1) as f32))*zoom;
                        let image_size=size(px(frame_size.0 as f32)*scale,px(frame_size.1 as f32)*scale);
                        let origin=point(bounds.origin.x+(bounds.size.width-image_size.width)/2.0+px(pan_x),bounds.origin.y+(bounds.size.height-image_size.height)/2.0+px(pan_y));
                        remove.update(cx,|view,cx| {
                            view.set_crop(remove_crop,cx);
                            view.set_geometry(
                            crate::remove::ImageViewport{x:f32::from(origin.x),y:f32::from(origin.y),width:f32::from(image_size.width),height:f32::from(image_size.height)},
                            crate::remove::Point{x:f32::from(origin.x-bounds.origin.x)+20.0,y:f32::from(origin.y-bounds.origin.y)+20.0},
                            [remove_source_size.0,remove_source_size.1],cx);
                        });
                    }
                    if let Some(mask)=&mask_bounds {
                        let scale=(bounds.size.width/px(frame_size.0.max(1) as f32))
                            .min(bounds.size.height/px(frame_size.1.max(1) as f32))*zoom;
                        let image_size=size(px(frame_size.0 as f32)*scale,px(frame_size.1 as f32)*scale);
                        let origin=point(bounds.origin.x+(bounds.size.width-image_size.width)/2.0+px(pan_x),bounds.origin.y+(bounds.size.height-image_size.height)/2.0+px(pan_y));
                        mask.update(cx,|view,cx|view.set_geometry(crate::remove::ImageViewport {
                            x:f32::from(origin.x),y:f32::from(origin.y),width:f32::from(image_size.width),height:f32::from(image_size.height)},
                            crate::remove::Point {x:f32::from(origin.x-bounds.origin.x)+20.0,y:f32::from(origin.y-bounds.origin.y)+20.0},
                            [remove_source_size.0,remove_source_size.1],remove_crop,cx));
                    }
                    (bounds, frame.clone(), source_frame.clone(), hires.clone(), hires_rect, hires_source.clone(), hires_source_rect, source_size, mask_overlay.clone(), zoom, pan_x, pan_y, comparing)
                },
                move |bounds, (viewport, frame, source_frame, hires, hires_rect, hires_source, hires_source_rect, source_size, mask_overlay, zoom, pan_x, pan_y, comparing), window, _| {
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
                    if std::env::var_os("PM_UI_TRACE").is_some() {
                        eprintln!("[pixelmaster] canvas paint viewport={:?} image={:?} origin={:?} zoom={zoom}", viewport, image_size, origin);
                    }
                    let mut paint = |image: std::sync::Arc<gpui_kit::RenderImage>, rect: Option<[u32; 4]>| {
                        let target = match rect {
                            Some([rx0, ry0, rw0, rh0]) if source_size.0 > 0 && source_size.1 > 0 => {
                                gpui_kit::Bounds {
                                    origin: point(
                                        px(f32::from(origin.x)
                                            + rx0 as f32 / source_size.0 as f32
                                                * f32::from(image_size.width)),
                                        px(f32::from(origin.y)
                                            + ry0 as f32 / source_size.1 as f32
                                                * f32::from(image_size.height)),
                                    ),
                                    size: gpui_kit::size(
                                        px(rw0 as f32 / source_size.0 as f32
                                            * f32::from(image_size.width)),
                                        px(rh0 as f32 / source_size.1 as f32
                                            * f32::from(image_size.height)),
                                    ),
                                }
                            }
                            Some(_) => return,
                            None => gpui_kit::Bounds { origin, size: image_size },
                        };
                        if let Err(error) = window.paint_image(
                            bounds,
                            target,
                            Corners::default(),
                            image,
                            0,
                            false,
                        ) {
                            eprintln!("[pixelmaster] canvas paint failed: {error:#}");
                        }
                    };
                    let has_source = source_frame.is_some();
                    if let Some(source) = source_frame {
                        paint(source, None);
                    }
                    if comparing {
                        if let Some(hires_source) = hires_source {
                            paint(hires_source, Some(hires_source_rect));
                        } else if !has_source {
                            paint(frame, None);
                        }
                    } else {
                        paint(frame, None);
                        if scale > 1.05 {
                            if let Some(hires) = hires {
                                paint(hires, Some(hires_rect));
                            }
                        }
                    }
                    if let Some(mask_overlay) = mask_overlay {
                        paint(mask_overlay, None);
                    }
                    drop(paint);
                    if let Some(crop) = crop_settings {
                        super::crop_overlay::paint_crop(crop,
                            pm_engine::crop::SourceSize { width: source_size.0, height: source_size.1 },
                            gpui_kit::Bounds { origin, size: image_size }, crop_guide, window);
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
            .bg(theme::rgb(theme::CANVAS_BG))
            .on_mouse_down(MouseButton::Left, move |event: &MouseDownEvent, _, cx| {
                down_view.update(cx, |view, cx| {
                    if view.editor.read(cx).point_picker {
                        if let Some((p, _)) = view.crop_point(event.position, cx) {
                            if p.into_iter().all(|v| (0.0..=1.0).contains(&v)) {
                                let params = view.editor.read(cx).params;
                                let _ =
                                    view.bridge
                                        .pick_point_color(p[0] as f32, p[1] as f32, params);
                                view.editor.update(cx, |editor, cx| {
                                    editor.point_picker = false;
                                    cx.notify();
                                });
                                view.point_sample_hold = true;
                            }
                        }
                        return;
                    }
                    if let Some(crop) = view.crop_tool.clone() {
                        if let Some((p, display)) = view.crop_point(event.position, cx) {
                            if view.straighten_armed || event.modifiers.control || event.modifiers.platform {
                                view.straighten_start = Some(p);
                            } else {
                                let panel = crop.read(cx);
                                if let Some(handle) = super::crop_overlay::hit_test(
                                    panel.settings(),
                                    panel.source(),
                                    p,
                                    display,
                                    10.0,
                                ) {
                                    if event.click_count>=2 && handle==pm_engine::crop::CropHandle::Move {
                                        crop.update(cx,|panel,cx|panel.apply(cx));return;
                                    }
                                    view.crop_drag = Some((panel.settings(), handle, p));
                                } else {
                                    view.crop_rotate=Some((panel.settings(),((p[1]-0.5)*display[1]).atan2((p[0]-0.5)*display[0])));
                                    view.last_pointer=Some(event.position);
                                }
                            }
                        }
                        cx.notify();
                        return;
                    }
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
                        if view.point_sample_hold || view.editor.read(cx).point_picker {
                            return;
                        }
                        if let (Some(crop),Some((start,a0)))=(view.crop_tool.clone(),view.crop_rotate) {
                            if let Some((p,display))=view.crop_point(event.position,cx) {
                                // LightCraft detail.rs::crop_handles rotation gesture (MIT).
                                let a=((p[1]-0.5)*display[1]).atan2((p[0]-0.5)*display[0]);
                                let mut next=start;next.straighten=((start.straighten+(a-a0).to_degrees()).clamp(-45.0,45.0)*100.0).round()/100.0;
                                crop.update(cx,|panel,cx|panel.preview(next,cx));view.last_pointer=Some(event.position);cx.notify();
                            }
                            return;
                        }
                        if let (Some(crop), Some((start, handle, origin))) =
                            (view.crop_tool.clone(), view.crop_drag)
                        {
                            if let Some((p, _)) = view.crop_point(event.position, cx) {
                                let source = crop.read(cx).source();
                                let delta = pm_engine::crop::source_delta_to_crop(
                                    [p[0] - origin[0], p[1] - origin[1]],
                                    source,
                                    start.straighten,
                                );
                                crop.update(cx, |panel, cx| panel.drag(start, handle, delta, cx));
                            }
                            cx.notify();
                            return;
                        }
                        if view.crop_tool.is_some() {
                            return;
                        }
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
                move |event: &MouseUpEvent, _, cx| {
                    view.update(cx, |view, cx| {
                        if let (Some(crop), Some(a)) =
                            (view.crop_tool.clone(), view.straighten_start.take())
                        {
                            if let Some((b, _)) = view.crop_point(event.position, cx) {
                                crop.update(cx, |panel, cx| panel.straighten_line(a, b, cx));
                            }
                            view.straighten_armed = false;
                        }
                        view.crop_drag = None;
                        view.crop_rotate=None;
                        view.point_sample_hold = false;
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
                    view.update(cx, |view, cx| view.zoom_at(amount, event.position, cx));
                }
            })
            .on_mouse_up_out(MouseButton::Left, {
                let view = view.clone();
                move |_, _, cx| {
                    view.update(cx, |view, cx| {
                        view.crop_drag = None;
                        view.crop_rotate=None;
                        view.point_sample_hold = false;
                        view.straighten_start = None;
                        view.last_pointer = None;
                        cx.notify();
                    })
                }
            })
            .on_key_down({
                let view = view.clone();
                move |event, window, cx| {
                    if window.has_focused_input(cx) {
                        return;
                    }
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
            viewport = viewport.child(div().absolute().inset_0().p_5().child(image_layer));
            if let Some(remove) = remove_canvas {
                viewport = viewport.child(remove);
            }
            if let Some(mask)=mask_canvas {viewport=viewport.child(mask);}
            if self.crop_rotate.is_some() {
                if let (Some(pointer),Some(crop))=(self.last_pointer,self.crop_tool.as_ref()) {
                    let x=(f32::from(pointer.x-self.viewport_origin.x)+18.0).clamp(0.0,(f32::from(self.viewport_size.width)-90.0).max(0.0));
                    let y=(f32::from(pointer.y-self.viewport_origin.y)+14.0).clamp(0.0,(f32::from(self.viewport_size.height)-28.0).max(0.0));
                    viewport=viewport.child(div().absolute().left(px(x)).top(px(y)).px_2().py_1()
                        .bg(theme::rgb(theme::PANEL_BG)).text_color(theme::rgb(theme::TEXT_PRIMARY)).text_sm()
                        .child(format!("{:.2}°",crop.read(cx).settings().straighten)));
                }
            }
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
                            .text_color(theme::rgb(theme::ON_ACCENT))
                            .on_click(move |_, _, cx| {
                                editor.update(cx, |state, cx| {
                                    state.set_mode(AppMode::Library);
                                    cx.notify();
                                });
                            })
                            .child("前往图库"),
                    ),
            );
        }
        if self.editor_overlay_enabled(cx) {
            let editor = self.editor.clone();
            viewport = viewport.child(
                div()
                    .id("canvas-overlay-off")
                    .absolute()
                    .top_2()
                    .right_2()
                    .px_2()
                    .py_1()
                    .bg(theme::rgb(theme::RAISED_BG))
                    .text_xs()
                    .text_color(theme::rgb(theme::TEXT_PRIMARY))
                    .cursor_pointer()
                    .child("隐藏蒙版范围")
                    .on_click(move |_, _, cx| {
                        editor.update(cx, |state, cx| {
                            state.mask_overlay_enabled = false;
                            cx.notify();
                        });
                    }),
            );
        }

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
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_sm()
                            .child(format!("渲染失败：{message}")),
                    )
                    .child(
                        div()
                            .id("canvas-retry")
                            .flex_shrink_0()
                            .px_2()
                            .py_1()
                            .bg(theme::rgb(theme::ACCENT))
                            .text_color(theme::rgb(theme::ON_ACCENT))
                            .child("重试")
                            .on_click(move |_, _, cx| {
                                retry_view.update(cx, |view, cx| view.retry(cx))
                            }),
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
                    .child(format!("渲染 {:.1} ms", gpu_ms)),
            );
        }
        viewport
    }
}
