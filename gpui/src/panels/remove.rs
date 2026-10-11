//! Independent Remove panel + interactive canvas overlay. Subscribe to RemoveChange
//! in the main bridge; persist its document and enqueue one ordered worker replay.
use crate::{
    remove::{ImageViewport, Mode, Point, RemoveDocument, RemoveTool},
    theme,
};
use gpui_kit::{
    div, px, Context, Entity, EventEmitter, InteractiveElement, IntoElement, MouseButton,
    ParentElement, Render, StatefulInteractiveElement, Styled, Window,
};

#[derive(Clone, Debug)]
pub struct RemoveChange(pub RemoveDocument);
#[derive(Clone, Debug)]
pub enum RemoveRequest {
    FindDust,
    RefreshSource { index: usize, avoid: Option<Point> },
    Visualize { enabled: bool, threshold: u8 },
}
pub struct RemoveSession {
    pub tool: RemoveTool,
}
impl EventEmitter<RemoveChange> for RemoveSession {}
impl EventEmitter<RemoveRequest> for RemoveSession {}
impl RemoveSession {
    pub fn new(document: RemoveDocument, lama_available: bool) -> Self {
        let mut tool = RemoveTool::default();
        tool.document = document;
        tool.lama_available = lama_available;
        if let Err(error) = tool.document.validate() {
            tool.error = Some(error.to_string());
        }
        Self { tool }
    }
    pub fn changed(&self, cx: &mut Context<Self>) {
        cx.emit(RemoveChange(self.tool.document.clone()));
        cx.emit(RemoveRequest::Visualize {
            enabled: self.tool.visualize_spots,
            threshold: self.tool.visualize_threshold,
        });
        cx.notify();
    }
    pub fn replace_document(&mut self, document: RemoveDocument, cx: &mut Context<Self>) {
        self.tool.cancel();
        self.tool.selected = None;
        self.tool.document = document;
        self.tool.error = self.tool.document.validate().err().map(|e| e.to_string());
        cx.notify();
    }

    fn field_changed(&self, field: Field, cx: &mut Context<Self>) {
        if matches!(field,Field::Threshold) {
            cx.emit(RemoveRequest::Visualize { enabled:self.tool.visualize_spots,threshold:self.tool.visualize_threshold });
            cx.notify();
        } else if self.tool.selected.is_some() {
            self.changed(cx);
        } else {
            cx.notify();
        }
    }
}

pub struct RemovePanel {
    session: Entity<RemoveSession>,
    _subscription: gpui_kit::Subscription,
}
impl RemovePanel {
    pub fn new(session: Entity<RemoveSession>, cx: &mut Context<Self>) -> Self {
        let subscription = cx.observe(&session, |_, _, cx| cx.notify());
        Self {
            session,
            _subscription: subscription,
        }
    }
}
#[derive(Clone, Copy)]
enum Field {
    Radius,
    Feather,
    Opacity,
    Pupil,
    Darken,
    Threshold,
}
impl Field {
    fn label(self) -> &'static str {
        match self {
            Self::Radius => "笔刷半径",
            Self::Feather => "羽化",
            Self::Opacity => "不透明度",
            Self::Pupil => "瞳孔大小",
            Self::Darken => "变暗",
            Self::Threshold => "斑点阈值",
        }
    }
    fn value(self, t: &RemoveTool) -> f32 {
        let s = t
            .selected
            .and_then(|i| t.document.spots.get(i))
            .unwrap_or(&t.brush);
        match self {
            Self::Radius => s.radius * 100.0,
            Self::Feather => s.feather,
            Self::Opacity => s.opacity,
            Self::Pupil => s.pupil_size,
            Self::Darken => s.darken,
            Self::Threshold => t.visualize_threshold as f32,
        }
    }
    fn change(self, t: &mut RemoveTool, delta: f32) {
        if matches!(self, Self::Threshold) {
            t.visualize_threshold = (t.visualize_threshold as f32 + delta).clamp(0.0, 100.0) as u8;
            return;
        }
        let s = t
            .selected
            .and_then(|i| t.document.spots.get_mut(i))
            .unwrap_or(&mut t.brush);
        let maximum_radius=(64.0/t.source_size[0].max(t.source_size[1]).max(1) as f32).min(0.5);
        match self {
            Self::Radius => {
                let ratio=s.radius_y/s.radius.max(0.0001);
                s.radius = (s.radius + delta * 0.001).clamp(0.0001, maximum_radius);
                if matches!(s.mode,Mode::RedEye|Mode::PetEye) {
                    s.radius_y=(s.radius*ratio).clamp(0.0001,maximum_radius);
                }
            }
            Self::Feather => s.feather = (s.feather + delta).clamp(0.0, 100.0),
            Self::Opacity => s.opacity = (s.opacity + delta).clamp(0.0, 100.0),
            Self::Pupil => s.pupil_size = (s.pupil_size + delta).clamp(0.0, 100.0),
            Self::Darken => s.darken = (s.darken + delta).clamp(0.0, 100.0),
            Self::Threshold => {}
        }
    }
}
impl Render for RemovePanel {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let tool = &self.session.read(cx).tool;
        let mode = tool.brush.mode;
        let buttons = Mode::ALL.into_iter().map(|m| {
            let session = self.session.clone();
            div()
                .id(("remove-mode", m as usize))
                .px_2()
                .py_1()
                .rounded_md()
                .text_sm()
                .bg(theme::rgb(if mode == m {
                    theme::ACCENT
                } else {
                    theme::RAISED_BG
                }))
                .child(m.label())
                .on_click(move |_, _, cx| {
                    session.update(cx, |s, cx| {
                        s.tool.brush.mode = m;
                        s.tool.selected = None;
                        cx.notify();
                    })
                })
        });
        let rows = [
            Field::Radius,
            Field::Feather,
            Field::Opacity,
            Field::Pupil,
            Field::Darken,
            Field::Threshold,
        ]
        .into_iter()
        .enumerate()
        .map(|(index, field)| {
            let dec = self.session.clone();
            let inc = self.session.clone();
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .text_sm()
                .child(field.label())
                .child(
                    div()
                        .flex()
                        .gap_2()
                        .child(
                            div()
                                .id(("remove-less", index))
                                .px_2()
                                .bg(theme::rgb(theme::RAISED_BG))
                                .child("−")
                                .on_click(move |_, _, cx| {
                                    dec.update(cx, |s, cx| {
                                        field.change(&mut s.tool, -5.0);
                                        s.field_changed(field,cx);
                                    })
                                }),
                        )
                        .child(format!("{:.1}", field.value(tool)))
                        .child(
                            div()
                                .id(("remove-more", index))
                                .px_2()
                                .bg(theme::rgb(theme::RAISED_BG))
                                .child("+")
                                .on_click(move |_, _, cx| {
                                    inc.update(cx, |s, cx| {
                                        field.change(&mut s.tool, 5.0);
                                        s.field_changed(field,cx);
                                    })
                                }),
                        ),
                )
        });
        let dust = self.session.clone();
        let refresh = self.session.clone();
        let mask = self.session.clone();
        let visual = self.session.clone();
        let delete = self.session.clone();
        let clear = self.session.clone();
        let light = self.session.clone();
        let history = tool.document.spots.iter().enumerate().map(|(i, s)| {
            let session = self.session.clone();
            div()
                .id(("remove-history", i))
                .px_2()
                .py_1()
                .text_sm()
                .bg(theme::rgb(if tool.selected == Some(i) {
                    theme::RAISED_BG
                } else {
                    theme::PANEL_BG
                }))
                .child(format!(
                    "{} · {} · {} 点",
                    i + 1,
                    s.mode.label(),
                    s.points.len()
                ))
                .on_click(move |_, _, cx| {
                    session.update(cx, |s, cx| {
                        s.tool.selected = Some(i);
                        cx.notify();
                    })
                })
        });
        div()
            .id("remove-panel")
            .h_full()
            .overflow_y_scroll()
            .flex()
            .flex_col()
            .gap_3()
            .p_3()
            .text_color(theme::rgb(theme::TEXT_PRIMARY))
            .child("移除 / 修复")
            .child(div().flex().flex_wrap().gap_1().children(buttons))
            .children(rows)
            .child(
                div()
                    .id("remove-dust")
                    .text_sm()
                    .child("查找灰尘斑点")
                    .on_click(move |_, _, cx| {
                        dust.update(cx, |_, cx| cx.emit(RemoveRequest::FindDust))
                    }),
            )
            .child(
                div()
                    .id("remove-refresh")
                    .text_sm()
                    .child("重新选择源点")
                    .on_click(move |_, _, cx| {
                        refresh.update(cx, |s, cx| {
                            if let Some(index) = s.tool.selected {
                                if let Some(spot) = s.tool.document.spots.get(index) {
                                    cx.emit(RemoveRequest::RefreshSource {
                                        index,
                                        avoid: spot.source_offset,
                                    });
                                }
                            }
                        })
                    }),
            )
            .child(
                div()
                    .id("remove-mask")
                    .text_sm()
                    .child(if tool.show_mask {
                        "☑ 显示笔刷蒙版"
                    } else {
                        "□ 显示笔刷蒙版"
                    })
                    .on_click(move |_, _, cx| {
                        mask.update(cx, |s, cx| {
                            s.tool.show_mask = !s.tool.show_mask;
                            cx.notify();
                        })
                    }),
            )
            .child(
                div()
                    .id("remove-visualize")
                    .text_sm()
                    .child(if tool.visualize_spots {
                        "☑ 可视化斑点"
                    } else {
                        "□ 可视化斑点"
                    })
                    .on_click(move |_, _, cx| {
                        visual.update(cx, |s, cx| {
                            s.tool.visualize_spots = !s.tool.visualize_spots;
                            cx.emit(RemoveRequest::Visualize {
                                enabled: s.tool.visualize_spots,
                                threshold: s.tool.visualize_threshold,
                            });
                            cx.notify();
                        })
                    }),
            )
            .child(
                div()
                    .id("remove-light")
                    .text_sm()
                    .child("切换宠物眼高光")
                    .on_click(move |_, _, cx| {
                        light.update(cx, |s, cx| {
                            let spot = s
                                .tool
                                .selected
                                .and_then(|i| s.tool.document.spots.get_mut(i))
                                .unwrap_or(&mut s.tool.brush);
                            spot.catchlight = if spot.catchlight.is_some() {
                                None
                            } else {
                                Some(Point::new(-0.3, -0.3))
                            };
                            s.changed(cx);
                        })
                    }),
            )
            .child(
                div()
                    .flex()
                    .gap_2()
                    .child(
                        div()
                            .id("remove-delete")
                            .px_2()
                            .py_1()
                            .bg(theme::rgb(theme::RAISED_BG))
                            .child("删除选中")
                            .on_click(move |_, _, cx| {
                                delete.update(cx, |s, cx| {
                                    if s.tool.delete_selected() {
                                        s.changed(cx);
                                    }
                                })
                            }),
                    )
                    .child(
                        div()
                            .id("remove-clear")
                            .px_2()
                            .py_1()
                            .bg(theme::rgb(theme::RAISED_BG))
                            .child("清除全部")
                            .on_click(move |_, _, cx| {
                                clear.update(cx, |s, cx| {
                                    s.tool.clear();
                                    s.changed(cx);
                                })
                            }),
                    ),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(theme::rgb(theme::TEXT_SECONDARY))
                    .child("在照片上拖动绘制；Alt + 点击设置源点。源点随目标笔画相对移动。"),
            )
            .child(div().text_xs().child(if tool.lama_available {
                "LaMa 模型已就绪"
            } else {
                "LaMa 模型未安装；修复、克隆和普通移除可用"
            }))
            .children(tool.error.iter().map(|e| div().text_sm().child(e.clone())))
            .children(history)
    }
}

pub struct RemoveCanvas {
    session: Entity<RemoveSession>,
    viewport: ImageViewport,
    local_origin: Point,
    source_size: [u32; 2],
    crop: pm_engine::crop::CropSettings,
    _subscription: gpui_kit::Subscription,
}
impl RemoveCanvas {
    pub fn new(session: Entity<RemoveSession>, cx: &mut Context<Self>) -> Self {
        let subscription = cx.observe(&session, |_, _, cx| cx.notify());
        Self {
            session,
            viewport: Default::default(),
            local_origin: Default::default(),
            source_size: [0, 0],
            crop: Default::default(),
            _subscription: subscription,
        }
    }
    /// viewport is WINDOW coordinates of the image; local_origin is the same
    /// top-left relative to CanvasView's positioned parent (zoom/pan included).
    pub fn set_geometry(
        &mut self,
        viewport: ImageViewport,
        local_origin: Point,
        source_size: [u32; 2],
        cx: &mut Context<Self>,
    ) {
        if self.viewport != viewport
            || self.local_origin != local_origin
            || self.source_size != source_size
        {
            self.viewport = viewport;
            self.local_origin = local_origin;
            self.source_size = source_size;
            self.session.update(cx,|session,cx| {
                session.tool.source_size=source_size;
                let maximum_radius=(64.0/source_size[0].max(source_size[1]).max(1) as f32).min(0.5);
                session.tool.brush.radius=session.tool.brush.radius.min(maximum_radius);
                session.tool.brush.radius_y=session.tool.brush.radius_y.min(maximum_radius);
                cx.notify();
            });
            cx.notify();
        }
    }

    pub fn set_crop(&mut self, crop: pm_engine::crop::CropSettings, cx: &mut Context<Self>) {
        if self.crop!=crop { self.crop=crop; cx.notify(); }
    }
}

fn source_point(viewport: ImageViewport, size: [u32;2], crop: pm_engine::crop::CropSettings, x: f32, y: f32) -> Option<Point> {
    let uv=viewport.normalized(x,y)?;
    let frame=crop.frame(pm_engine::crop::SourceSize { width:size[0],height:size[1] }).ok()?;
    let p=frame.output_to_source([f64::from(uv.x),f64::from(uv.y)]);
    Some(Point { x:(p[0]/f64::from(size[0])).clamp(0.5/f64::from(size[0]),1.0-0.5/f64::from(size[0])) as f32,
        y:(p[1]/f64::from(size[1])).clamp(0.5/f64::from(size[1]),1.0-0.5/f64::from(size[1])) as f32 })
}

fn display_point(frame: pm_engine::crop::CropFrame, size: [u32;2], p: Point) -> Point {
    let uv=frame.source_to_output([f64::from(p.x)*f64::from(size[0]),f64::from(p.y)*f64::from(size[1])]);
    Point { x:uv[0] as f32,y:uv[1] as f32 }
}

#[cfg(test)]
mod coordinate_tests {
    use super::*;
    #[test]
    fn cropped_rotated_flipped_clicks_and_markers_share_source_coordinates() {
        let size=[1000,800];
        let viewport=ImageViewport { x:100.0,y:50.0,width:600.0,height:400.0 };
        for turn in 0..4 {
            for flip_h in [false,true] {
                let crop=pm_engine::crop::CropSettings {
                    rect:pm_engine::crop::CropRect { x:0.5,y:0.1,width:0.5,height:0.8 },
                    quarter_turns:turn,flip_h,..Default::default()
                };
                let frame=crop.frame(pm_engine::crop::SourceSize { width:size[0],height:size[1] }).unwrap();
                let source=source_point(viewport,size,crop,280.0,290.0).unwrap();
                let shown=display_point(frame,size,source);
                assert!((shown.x-0.3).abs()<1e-5 && (shown.y-0.6).abs()<1e-5,"crop mapping must round-trip");
                assert!(source.x>=0.5 && source.y>=0.1 && source.y<=0.9);
            }
        }
        let crop=pm_engine::crop::CropSettings { rect:pm_engine::crop::CropRect { x:0.5,y:0.0,width:0.5,height:1.0 },..Default::default() };
        let center=source_point(viewport,size,crop,400.0,250.0).unwrap();
        assert!((center.x-0.75).abs()<1e-6 && (center.y-0.5).abs()<1e-6,"center of right-half crop is source x=.75");
    }
}
impl Render for RemoveCanvas {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let viewport = self.viewport;
        let size = self.source_size;
        let crop=self.crop;
        let crop_frame=crop.frame(pm_engine::crop::SourceSize { width:size[0].max(1),height:size[1].max(1) }).expect("validated crop geometry");
        let tool = &self.session.read(cx).tool;
        let mut marks = Vec::new();
        for (index, spot) in tool.document.spots.iter().chain(tool.pending()).enumerate() {
            let radius = (spot.radius * size[0].max(size[1]) as f32).clamp(1.0,64.0) * viewport.width
                / crop_frame.native_width.max(1.0) as f32;
            if tool.show_mask || index >= tool.document.spots.len() {
                for (dab, p) in spot.points.iter().enumerate() {
                    let p=display_point(crop_frame,size,*p);
                    marks.push(
                        div()
                            .id(("remove-dab", index * 4096 + dab))
                            .absolute()
                            .left(px(p.x * viewport.width - radius))
                            .top(px(p.y * viewport.height - radius))
                            .w(px(radius * 2.0))
                            .h(px(radius * 2.0))
                            .rounded_full()
                            .bg(gpui_kit::rgba(0xff406040)),
                    );
                }
            }
            if let Some(p) = spot.points.first() {
                let p=display_point(crop_frame,size,*p);
                marks.push(
                    div()
                        .id(("remove-target", index))
                        .absolute()
                        .left(px(p.x * viewport.width - 4.0))
                        .top(px(p.y * viewport.height - 4.0))
                        .w(px(8.0))
                        .h(px(8.0))
                        .rounded_full()
                        .bg(theme::rgb(theme::ACCENT)),
                );
            }
            if let Some(p) = spot.source() {
                let p=display_point(crop_frame,size,p);
                marks.push(
                    div()
                        .id(("remove-source", index))
                        .absolute()
                        .left(px(p.x * viewport.width - 5.0))
                        .top(px(p.y * viewport.height - 5.0))
                        .w(px(10.0))
                        .h(px(10.0))
                        .rounded_full()
                        .border_2()
                        .border_color(gpui_kit::rgb(0x53dca0)),
                );
            }
        }
        let down = self.session.clone();
        let moving = self.session.clone();
        let up = self.session.clone();
        let outside = self.session.clone();
        div()
            .id("remove-canvas")
            .absolute()
            .left(px(self.local_origin.x))
            .top(px(self.local_origin.y))
            .w(px(viewport.width))
            .h(px(viewport.height))
            .overflow_hidden()
            .children(marks)
            .on_mouse_down(MouseButton::Left, move |event, _, cx| {
                if let Some(p) =
                    source_point(viewport,size,crop,event.position.x.into(),event.position.y.into())
                {
                    down.update(cx, |s, cx| {
                        if event.modifiers.alt || !s.tool.begin_target_drag(p, size) {
                            s.tool.error = s
                                .tool
                                .begin(p, event.modifiers.alt)
                                .err()
                                .map(|e| e.to_string());
                        }
                        if event.modifiers.alt {
                            s.changed(cx);
                        } else {
                            cx.notify();
                        }
                    });
                }
                cx.stop_propagation();
            })
            .on_mouse_move(move |event, _, cx| {
                if event.dragging() {
                    if let Some(p) =
                        source_point(viewport,size,crop,event.position.x.into(),event.position.y.into())
                    {
                        moving.update(cx, |s, cx| {
                            s.tool.extend(p, size);
                            cx.notify();
                        });
                    }
                    cx.stop_propagation();
                }
            })
            .on_mouse_up(MouseButton::Left, move |_, _, cx| {
                up.update(cx, |s, cx| match s.tool.finish() {
                    Ok(true) => s.changed(cx),
                    Ok(false) => {}
                    Err(e) => {
                        s.tool.error = Some(e.to_string());
                        cx.notify();
                    }
                });
                cx.stop_propagation();
            })
            .on_mouse_up_out(MouseButton::Left, move |_, _, cx| {
                outside.update(cx, |s, cx| match s.tool.finish() {
                    Ok(true) => s.changed(cx),
                    Ok(false) => {}
                    Err(e) => {
                        s.tool.error = Some(e.to_string());
                        cx.notify();
                    }
                })
            })
    }
}
