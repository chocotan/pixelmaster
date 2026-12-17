mod guides;
mod radial;

use super::{document, edit::save, Geometry, Masks, Operation, Tool};
use anyhow::{ensure, Context, Result};
use egui::{self, CursorIcon, Key, Painter, PointerButton::Primary, Pos2, Rect, Response};
use pm_engine::{
    crop::{CropFrame, SourceSize},
    project::PhotoEntry,
};
use pm_render_contract::{MAX_CUSTOM_MASK_POINTS, MAX_SOURCE_DIMENSION};
use std::sync::Arc;

fn min_radius(pixels: f32) -> f32 {
    (0.5 / pixels).max(1. / MAX_SOURCE_DIMENSION as f32)
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Handle {
    Start,
    End,
    Mid,
    Flip,
    Center,
    Radius(usize),
    Rotate,
    Scale,
    Feather { outer: bool },
    Interior,
    Stroke,
}

pub(super) enum Drag {
    Draw {
        points: Vec<Pos2>,
        operation: Operation,
        live: Option<guides::LiveStroke>,
    },
    Handle {
        index: usize,
        handle: Handle,
        original: Geometry,
        origin: Pos2,
    },
}

type PointMap = Arc<dyn Fn([f32; 2]) -> Option<[f32; 2]> + Send + Sync>;

#[derive(Clone)]
pub(crate) struct Projection {
    source: PointMap,
    display: PointMap,
}

impl Projection {
    pub(crate) fn new(session: &pm_sdk::Session, params: &pm_engine::AdjustParams) -> Result<Self> {
        let map = Arc::new(session.mask_projection(params)?);
        let inverse = map.clone();
        Ok(Self {
            source: Arc::new(move |uv| map.source(uv)),
            display: Arc::new(move |xy| inverse.display(xy)),
        })
    }
}

struct View {
    rect: Rect,
    frame: CropFrame,
    source: SourceSize,
    projection: Projection,
}

impl View {
    fn source(&self, p: Pos2) -> Result<[f32; 2]> {
        let uv = (p - self.rect.min) / self.rect.size();
        (self.projection.source)([uv.x, uv.y]).context("落笔位置超出有效图像区域。")
    }

    fn display(&self, xy: [f32; 2]) -> Option<Pos2> {
        let [u, v] = (self.projection.display)(xy)?;
        Some(self.rect.min + self.rect.size() * egui::vec2(u, v))
    }

    // Ellipse axes are stored in the EXIF-oriented source, even after rotation or flips.
    fn radius(&self, axis: usize, center: [f32; 2], edge: [f32; 2]) -> f32 {
        let pixels = [self.source.width, self.source.height][axis] as f32;
        (edge[axis] - center[axis])
            .abs()
            .clamp(min_radius(pixels), 1.)
    }

    fn moved(
        &self,
        original: &Geometry,
        handle: Handle,
        origin: Pos2,
        p: Pos2,
    ) -> Result<Geometry> {
        let mut result = original.clone();
        match &mut result {
            Geometry::Linear { start, end, .. } => match handle {
                Handle::Start => *start = self.source(p)?,
                Handle::End => *end = self.source(p)?,
                Handle::Flip => std::mem::swap(start, end),
                Handle::Mid => {
                    let delta = p - origin;
                    *start =
                        self.source(self.display(*start).context("无法定位渐变起点")? + delta)?;
                    *end = self.source(self.display(*end).context("无法定位渐变终点")? + delta)?;
                }
                _ => {}
            },
            Geometry::Radial { .. } | Geometry::RotatedRadial { .. } => {
                return radial::Radial::new(self, original)
                    .context("未找到径向蒙版")?
                    .moved(self, handle, origin, p);
            }
            _ => {}
        }
        Ok(result)
    }
}

impl Masks {
    pub fn canvas(
        &mut self,
        response: &Response,
        painter: &Painter,
        rect: Rect,
        photo: &mut PhotoEntry,
        source: SourceSize,
        worker: &crate::render::Worker,
    ) -> bool {
        self.sync_selection(photo);
        let Some(i) = self.selected else {
            self.hovering_handle = false;
            return false;
        };
        if !self.drawable() {
            self.hovering_handle = false;
            return false;
        }
        let visible = rect.intersect(painter.clip_rect());
        if !rect.is_finite() || !visible.is_positive() {
            self.drag = None;
            self.hovering_handle = false;
            self.error = Some("无法绘制，请检查照片显示区域。".into());
            return false;
        }
        let result = photo
            .params
            .crop
            .frame(source)
            .map_err(anyhow::Error::msg)
            .context("无法换算裁剪坐标")
            .and_then(|frame| {
                if self.projection_stale && !self.dragging() {
                    self.projection = None;
                    self.projection_stale = false;
                }
                if self.projection.is_none() {
                    self.projection = worker.mask_projection(photo)?;
                }
                let Some(projection) = self.projection.clone() else {
                    response
                        .ctx
                        .request_repaint_after(std::time::Duration::from_millis(16));
                    return Ok(false);
                };
                self.interact(
                    response,
                    painter,
                    photo,
                    i,
                    worker,
                    View {
                        rect,
                        frame,
                        source,
                        projection,
                    },
                )
            });
        match result {
            Ok(changed) => changed,
            Err(e) => {
                self.drag = None;
                self.pick = None;
                let message = format!("{e:#}");
                if self.error.as_ref() != Some(&message) {
                    self.error = Some(message);
                    response.ctx.request_repaint();
                }
                false
            }
        }
    }

    fn interact(
        &mut self,
        response: &Response,
        painter: &Painter,
        photo: &mut PhotoEntry,
        i: usize,
        worker: &crate::render::Worker,
        view: View,
    ) -> Result<bool> {
        let mut doc = match self.panel_document.take() {
            Some((pass, doc)) if pass == response.ctx.cumulative_pass_nr() => doc,
            _ => document(photo)?,
        };
        let layer = &mut doc.slots[i];
        if !layer.visible || layer.amount == 0. {
            self.drag = None;
            self.pick = None;
            self.hovering_handle = false;
            return Ok(false);
        }
        let ctx = &response.ctx;
        let visible = view.rect.intersect(painter.clip_rect());
        let hover = response.hover_pos().filter(|p| visible.contains(*p));
        let (pressed, down, released, alt, escape, origin, pos) = ctx.input(|s| {
            let p = &s.pointer;
            (
                p.button_pressed(Primary),
                p.primary_down(),
                p.button_released(Primary),
                s.modifiers.alt,
                s.key_pressed(Key::Escape),
                p.press_origin(),
                crate::widgets::gesture_position(s),
            )
        });
        if escape && !ctx.wants_keyboard_input() {
            let drag = self.drag.take();
            if drag.is_none() && self.pick.is_none() {
                self.tool = Tool::None;
                self.active_component = None;
            }
            self.cancel();
            ctx.request_repaint();
            if let Some(Drag::Handle {
                index, original, ..
            }) = drag
            {
                if let Some(c) = layer.components.get_mut(index) {
                    if c.geometry != original {
                        c.geometry = original;
                        save(photo, i, layer)?;
                        return Ok(true);
                    }
                }
            }
            return Ok(false);
        }
        if let Some(pick) = &self.pick {
            if let Some(rgb) = pick.result()? {
                self.pick = None;
                let g = self.sampled_range(rgb);
                self.append(photo, doc, i, self.operation, g)?;
                return Ok(true);
            }
            if hover.is_some() {
                ctx.set_cursor_icon(CursorIcon::Wait);
            }
        }
        let mut hit = None;
        let mut priority = 0;
        let handle_drag =
            matches!(self.drag, Some(Drag::Handle { .. })) && !pressed && (down || released);
        let pointer = if pressed {
            origin.or(hover)
        } else if self.drag.is_some() {
            None
        } else {
            hover
        };
        let selected = self
            .active_component
            .filter(|&idx| idx < layer.components.len());
        // Draw the active guide last. Only its controls win over another contour.
        for index in (0..layer.components.len())
            .filter(|idx| Some(*idx) != selected)
            .chain(selected)
        {
            let component = &layer.components[index];
            let active = selected == Some(index);
            if active && handle_drag {
                // Paint this guide from the current input below, not last frame's geometry.
                continue;
            }
            if let Some(kind) = guides::handles(
                painter,
                &view,
                &component.geometry,
                pointer,
                active,
                self.tool,
            ) {
                let rank = match kind {
                    Handle::Interior | Handle::Stroke => 1,
                    Handle::Scale | Handle::Feather { .. } => 2,
                    _ => 3,
                };
                if rank >= priority && !alt {
                    hit = Some((index, kind));
                    priority = rank;
                }
            }
        }
        self.hovering_handle = hit.is_some();
        let operation = match (alt, self.operation) {
            (true, Operation::Subtract) => Operation::Add,
            (true, _) => Operation::Subtract,
            (false, op) => op,
        };
        let radius = self.radius * view.rect.size().min_elem();
        let armed = !matches!(self.tool, Tool::None | Tool::Semantic);
        if let Some(p) = hover {
            if let Some((_, handle)) = hit {
                ctx.set_cursor_icon(match handle {
                    Handle::Mid | Handle::Center | Handle::Interior => CursorIcon::Move,
                    Handle::Flip | Handle::Stroke => CursorIcon::PointingHand,
                    _ => CursorIcon::Grab,
                });
                if self.drag.is_none() {
                    response.clone().on_hover_text(match handle {
                        Handle::Flip => "反转渐变方向",
                        Handle::Scale => "拖动中圈等比缩放",
                        Handle::Radius(_) => "拖动调整单轴半径",
                        Handle::Rotate => "拖动旋转径向渐变",
                        Handle::Feather { outer: true } => "拖动外圈调节羽化",
                        Handle::Feather { outer: false } => "拖动内圈调节羽化",
                        Handle::Stroke => "点击选中画笔，按 Delete 删除",
                        Handle::Start | Handle::End => "拖动调整渐变方向和范围",
                        _ => "拖动移动，按 Delete 删除选中组件",
                    });
                }
            } else if armed && self.pick.is_none() {
                ctx.set_cursor_icon(if self.tool == Tool::Brush {
                    CursorIcon::None
                } else {
                    CursorIcon::Crosshair
                });
                if self.tool == Tool::Brush && self.drag.is_none() {
                    guides::brush(painter, p, radius, self.feather, operation);
                }
            }
        }
        if pressed && (response.is_pointer_button_down_on() || response.clicked_by(Primary)) {
            self.drag = None;
            if let Some(p) = origin.or(pos).filter(|p| visible.contains(*p)) {
                self.error = None;
                if let Some((index, handle)) = hit {
                    self.select_component(layer, index);
                    ctx.request_repaint();
                    if handle == Handle::Stroke {
                        self.tool = Tool::None;
                        return Ok(false);
                    }
                    let handle = if handle == Handle::Interior {
                        Handle::Center
                    } else {
                        handle
                    };
                    let geometry = &mut layer.components[index].geometry;
                    if handle == Handle::Flip {
                        *geometry = view.moved(geometry, handle, p, p)?;
                        save(photo, i, layer)?;
                        return Ok(true);
                    }
                    self.drag = Some(Drag::Handle {
                        index,
                        handle,
                        original: geometry.clone(),
                        origin: p,
                    });
                } else if matches!(self.tool, Tool::Color | Tool::Luminance) {
                    if self.pick.is_none() {
                        self.pick = Some(worker.sample(
                            photo,
                            (p - view.rect.min) / view.rect.size(),
                            true,
                        )?);
                    }
                } else if armed {
                    self.active_component = None;
                    let live = (self.tool == Tool::Brush).then(|| {
                        guides::LiveStroke::new(ctx, visible, operation, p, radius, self.feather)
                    });
                    self.drag = Some(Drag::Draw {
                        points: vec![p],
                        operation,
                        live,
                    });
                } else if self.active_component.take().is_some() {
                    ctx.request_repaint();
                }
            }
        }
        if !down && !released {
            self.drag = None;
        }
        let Some(drag) = self.drag.take() else {
            return Ok(false);
        };
        let p = visible.clamp(pos.context("未获取到画笔位置，请重新绘制。")?);
        match drag {
            Drag::Handle {
                index,
                handle,
                original,
                origin,
            } => {
                ctx.set_cursor_icon(CursorIcon::Grabbing);
                let Some(c) = layer.components.get_mut(index) else {
                    return Ok(false);
                };
                let next = if p == origin {
                    original.clone()
                } else {
                    view.moved(&original, handle, origin, p)?
                };
                if !released {
                    self.drag = Some(Drag::Handle {
                        index,
                        handle,
                        original,
                        origin,
                    });
                }
                let mut changed = c.geometry != next;
                if changed {
                    let previous = std::mem::replace(&mut c.geometry, next);
                    if doc
                        .validate_source(view.source.width, view.source.height)
                        .is_ok()
                    {
                        save(photo, i, &doc.slots[i])?;
                    } else {
                        doc.slots[i].components[index].geometry = previous;
                        changed = false;
                    }
                }
                if handle_drag {
                    let geometry = &doc.slots[i].components[index].geometry;
                    guides::handles(painter, &view, geometry, None, true, self.tool);
                }
                Ok(changed)
            }
            Drag::Draw {
                mut points,
                operation,
                mut live,
            } => {
                if self.tool == Tool::Brush {
                    let prev = *points.last().unwrap();
                    let distance = prev.distance(p);
                    if distance > 0. && (released || distance >= (radius * 0.1).clamp(1., 6.)) {
                        ensure!(
                            points.len() < MAX_CUSTOM_MASK_POINTS,
                            "单笔点数过多，请分段绘制。"
                        );
                        points.push(p);
                        if let Some(stroke) = &mut live {
                            stroke.stamp_segment(prev, p, radius, self.feather);
                        }
                    }
                    if let Some(stroke) = &live {
                        stroke.paint(painter);
                    }
                    guides::brush(painter, p, radius, self.feather, operation);
                } else {
                    guides::draft(painter, self.tool, points[0], p);
                }
                if !released {
                    self.drag = Some(Drag::Draw {
                        points,
                        operation,
                        live,
                    });
                    return Ok(false);
                }
                if self.tool != Tool::Brush && points[0].distance(p) < 1. {
                    ctx.request_repaint();
                    return Ok(false);
                }
                let geometry = self.geometry(&view, &points, p)?;
                self.append(photo, doc, i, operation, geometry)?;
                Ok(true)
            }
        }
    }

    fn geometry(&self, view: &View, points: &[Pos2], end: Pos2) -> Result<Geometry> {
        let start = points[0];
        let (feather, density) = (self.feather, self.density);
        match self.tool {
            Tool::Brush => {
                let min_edge = view.source.width.min(view.source.height) as f32;
                let ratio = view.frame.native_width.min(view.frame.native_height) as f32 / min_edge;
                Ok(Geometry::Brush {
                    points: points
                        .iter()
                        .map(|&p| view.source(p))
                        .collect::<Result<_>>()?,
                    radius: (self.radius * ratio).clamp(min_radius(min_edge), 1.),
                    feather,
                    density,
                })
            }
            Tool::Linear => {
                ensure!(
                    start.distance(end) >= 1.,
                    "请在照片上拖出线性渐变的起点和终点。"
                );
                let a = view.source(start)?;
                let b = view.source(end)?;
                ensure!(
                    ((a[0] - b[0]) * view.source.width as f32)
                        .hypot((a[1] - b[1]) * view.source.height as f32)
                        >= 0.5,
                    "渐变距离过短。"
                );
                Ok(Geometry::Linear {
                    start: a,
                    end: b,
                    feather,
                    density,
                })
            }
            Tool::Radial => {
                let center = view.source(start)?;
                let edge = view.source(end)?;
                let radii = std::array::from_fn(|i| view.radius(i, center, edge));
                Ok(Geometry::Radial {
                    center,
                    radii,
                    feather,
                    density,
                })
            }
            _ => anyhow::bail!("请选择绘制工具。"),
        }
    }
}
