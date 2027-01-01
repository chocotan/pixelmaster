mod guides;
mod radial;

use super::{
    document, edit::save, Geometry, Masks, Operation, PendingAiMaskKind,
    PendingLiveStroke, Tool,
};
use crate::{i18n::tr, render::LocalAiMaskRequest, style::ACCENT};
use anyhow::{ensure, Context, Result};
use egui::{
    self, pos2, vec2, Align2, Color32, CursorIcon, FontId, Key, Painter,
    PointerButton::{Primary, Secondary},
    Pos2, Rect, Response, Stroke, StrokeKind, Vec2,
};
use pm_engine::{
    crop::{CropFrame, SourceSize},
    project::PhotoEntry,
};
use pm_render_contract::{MAX_CUSTOM_MASK_POINTS, MAX_SOURCE_DIMENSION};
use std::sync::Arc;

fn min_radius(pixels: f32) -> f32 {
    (0.5 / pixels).max(1. / MAX_SOURCE_DIMENSION as f32)
}

/// Epsilon-bounded Ramer-Douglas-Peucker simplification in source pixel coordinates
/// so detailed brush work never prematurely exhausts `MAX_CUSTOM_MASK_POINTS` (4096).
fn decimate_source_polyline(points: &[[f32; 2]], sw: f32, sh: f32, eps_px: f32) -> Vec<[f32; 2]> {
    if points.len() <= 2 {
        return points.to_vec();
    }
    let eps_sq = eps_px * eps_px;
    let to_px = |[u, v]: [f32; 2]| [u * sw, v * sh];
    let mut keep = vec![false; points.len()];
    keep[0] = true;
    keep[points.len() - 1] = true;
    let mut stack = vec![(0usize, points.len() - 1)];
    while let Some((first, last)) = stack.pop() {
        if last <= first + 1 {
            continue;
        }
        let a = to_px(points[first]);
        let b = to_px(points[last]);
        let vx = b[0] - a[0];
        let vy = b[1] - a[1];
        let len_sq = vx * vx + vy * vy;
        let mut best_dist_sq = -1.0_f32;
        let mut best_idx = first;
        for (i, &pt) in points.iter().enumerate().take(last).skip(first + 1) {
            let q = to_px(pt);
            let wx = q[0] - a[0];
            let wy = q[1] - a[1];
            let t = if len_sq > 1e-8 {
                ((wx * vx + wy * vy) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let dx = wx - t * vx;
            let dy = wy - t * vy;
            let d2 = dx * dx + dy * dy;
            if d2 > best_dist_sq {
                best_dist_sq = d2;
                best_idx = i;
            }
        }
        if best_dist_sq > eps_sq {
            keep[best_idx] = true;
            stack.push((first, best_idx));
            stack.push((best_idx, last));
        }
    }
    points
        .iter()
        .copied()
        .zip(keep)
        .filter_map(|(pt, k)| k.then_some(pt))
        .collect()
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
        let uv = ((p - self.rect.min) / self.rect.size()).clamp(Vec2::ZERO, Vec2::splat(1.0));
        (self.projection.source)([uv.x, uv.y]).with_context(|| tr("落笔位置超出有效图像区域。"))
    }

    /// Forgiving border mapping for continuous brush strokes: if a clamped viewport-edge sample
    /// falls slightly outside the optical/liquify inverse domain, pull infinitesimally inward
    /// rather than discarding the entire stroke on mouse release.
    fn source_clamped(&self, p: Pos2) -> Option<[f32; 2]> {
        if let Ok(xy) = self.source(p) {
            return Some(xy);
        }
        let center = self.rect.center();
        for t in [0.002_f32, 0.008, 0.02, 0.05] {
            if let Ok(xy) = self.source(p.lerp(center, t)) {
                return Some(xy);
            }
        }
        None
    }

    fn display(&self, xy: [f32; 2]) -> Option<Pos2> {
        let [u, v] = (self.projection.display)(xy)?;
        Some(self.rect.min + self.rect.size() * egui::vec2(u, v))
    }

    fn moved(
        &self,
        original: &Geometry,
        handle: Handle,
        origin: Pos2,
        p: Pos2,
        shift: bool,
    ) -> Result<Geometry> {
        let mut result = original.clone();
        match &mut result {
            Geometry::Linear { start, end, .. } => match handle {
                Handle::Start => {
                    let target = if shift {
                        self.display(*end)
                            .map_or(p, |anchor| guides::snap_direction(anchor, p))
                    } else {
                        p
                    };
                    *start = self.source(target)?;
                }
                Handle::End => {
                    let target = if shift {
                        self.display(*start)
                            .map_or(p, |anchor| guides::snap_direction(anchor, p))
                    } else {
                        p
                    };
                    *end = self.source(target)?;
                }
                Handle::Flip => std::mem::swap(start, end),
                Handle::Mid => {
                    let delta = p - origin;
                    *start = self.source(
                        self.display(*start).with_context(|| tr("无法定位渐变起点"))? + delta,
                    )?;
                    *end = self.source(
                        self.display(*end).with_context(|| tr("无法定位渐变终点"))? + delta,
                    )?;
                }
                _ => {}
            },
            Geometry::Radial { .. } | Geometry::RotatedRadial { .. } => {
                return radial::Radial::new(self, original)
                    .with_context(|| tr("未找到径向蒙版"))?
                    .moved(self, handle, origin, p, shift);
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
        edit: u64,
        overlay_rev: u64,
    ) -> bool {
        self.sync_selection(photo);
        let polled = self.poll_ai_mask(&response.ctx, photo);
        if self.smart_selectable() {
            return self.smart_select_canvas(response, painter, rect, photo, source, worker)
                || polled;
        }
        let Some(i) = self.selected else {
            self.hovering_handle = false;
            return polled;
        };
        if !self.drawable() {
            self.hovering_handle = false;
            return polled;
        }
        let visible = rect.intersect(painter.clip_rect());
        if !rect.is_finite() || !visible.is_positive() {
            self.drag = None;
            self.pending_live = None;
            self.hovering_handle = false;
            self.error = Some(tr("无法绘制，请检查照片显示区域。").into());
            return false;
        }
        // Paint any just-released brush stroke until its async overlay / render catches up.
        if let Some(pending) = &self.pending_live {
            let rect_matches = (rect.min - pending.canvas_rect.min).length_sq() <= 0.25
                && (rect.size() - pending.canvas_rect.size()).length_sq() <= 0.25;
            if pending.slot == i && rect_matches {
                pending.stroke.paint(painter);
            } else {
                self.pending_live = None;
            }
        }
        let result = photo
            .params
            .crop
            .frame(source)
            .map_err(anyhow::Error::msg)
            .with_context(|| tr("无法换算裁剪坐标"))
            .and_then(|frame| {
                // Keep last valid projection alive while worker is busy so handles never blink out.
                if (self.projection_stale || self.projection.is_none()) && !self.dragging() {
                    if let Some(fresh) = worker.mask_projection(photo)? {
                        self.projection = Some(fresh);
                        self.projection_stale = false;
                    } else {
                        response
                            .ctx
                            .request_repaint_after(std::time::Duration::from_millis(16));
                    }
                }
                let Some(projection) = self.projection.clone() else {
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
                    edit,
                    overlay_rev,
                )
            });
        match result {
            Ok(changed) => changed || polled,
            Err(e) => {
                self.drag = None;
                self.pick = None;
                let message = format!("{e:#}");
                if self.error.as_ref() != Some(&message) {
                    self.error = Some(message);
                    response.ctx.request_repaint();
                }
                polled
            }
        }
    }

    fn smart_select_canvas(
        &mut self,
        response: &Response,
        painter: &Painter,
        rect: Rect,
        photo: &mut PhotoEntry,
        source: SourceSize,
        worker: &crate::render::Worker,
    ) -> bool {
        self.hovering_handle = false;
        let visible = rect.intersect(painter.clip_rect());
        if !rect.is_finite() || !visible.is_positive() {
            self.smart_select.box_drag = None;
            return false;
        }
        let frame = match photo.params.crop.frame(source) {
            Ok(f) => f,
            Err(_) => return false,
        };
        if (self.projection_stale || self.projection.is_none()) && !self.dragging() {
            match worker.mask_projection(photo) {
                Ok(Some(fresh)) => {
                    self.projection = Some(fresh);
                    self.projection_stale = false;
                }
                Ok(None) => {
                    response
                        .ctx
                        .request_repaint_after(std::time::Duration::from_millis(16));
                }
                Err(_) => {}
            }
        }
        let Some(projection) = self.projection.clone() else {
            return false;
        };
        let view = View {
            rect,
            frame,
            source,
            projection,
        };
        let clipped = painter.with_clip_rect(visible);

        // Paint instant SAM 2 preview overlay if no committed custom slot overlay is active yet.
        if self.effective_overlay() && self.smart_select.slot.is_none() {
            if let Some(tex) = &self.smart_select.live_overlay {
                clipped.image(
                    tex.id(),
                    rect,
                    Rect::from_min_max(Pos2::ZERO, pos2(1.0, 1.0)),
                    Color32::WHITE,
                );
            }
        }

        // Paint committed bounding box & positive/negative point markers.
        if let Some([x0, y0, x1, y1]) = self.smart_select.box_norm {
            if let (Some(a), Some(b)) = (view.display([x0, y0]), view.display([x1, y1])) {
                let box_rect = Rect::from_two_pos(a, b);
                clipped.rect_stroke(
                    box_rect,
                    2.0,
                    Stroke::new(1.5_f32, ACCENT),
                    StrokeKind::Inside,
                );
            }
        }
        const POS_GREEN: Color32 = Color32::from_rgb(34, 197, 94);
        const NEG_BLUE: Color32 = Color32::from_rgb(56, 189, 248);
        for pt in &self.smart_select.points {
            if let Some(center) = view.display([pt.x, pt.y]) {
                let fill = if pt.positive { POS_GREEN } else { NEG_BLUE };
                clipped.circle_filled(center, 6.8, Color32::from_black_alpha(150));
                clipped.circle_filled(center, 5.4, fill);
                clipped.circle_stroke(center, 5.4, Stroke::new(1.5_f32, Color32::WHITE));
                clipped.text(
                    center,
                    Align2::CENTER_CENTER,
                    if pt.positive { "+" } else { "−" },
                    FontId::proportional(10.0),
                    Color32::WHITE,
                );
            }
        }

        let ctx = &response.ctx;
        let busy = self.ai_mask_busy().is_some();
        let hover = response.hover_pos().filter(|p| visible.contains(*p));
        if hover.is_some() {
            ctx.set_cursor_icon(if busy {
                CursorIcon::Wait
            } else {
                CursorIcon::Crosshair
            });
        }
        if busy {
            self.smart_select.box_drag = None;
            return false;
        }

        let (
            primary_pressed,
            primary_down,
            primary_released,
            secondary_pressed,
            alt,
            escape,
            origin,
            pos,
        ) = ctx.input(|s| {
            let p = &s.pointer;
            (
                p.button_pressed(Primary),
                p.primary_down(),
                p.button_released(Primary),
                p.button_pressed(Secondary),
                s.modifiers.alt,
                s.key_pressed(Key::Escape),
                p.press_origin(),
                crate::widgets::gesture_position(s),
            )
        });

        if escape && self.draft.is_none() && !crate::widgets::editing_text(ctx) {
            self.smart_select.box_drag = None;
            ctx.request_repaint();
            return false;
        }

        // Right-click adds a negative exclusion point once on button press.
        let secondary_hit = secondary_pressed && hover.is_some();
        if secondary_hit {
            if let Some(p) = origin.or(pos).or(hover).filter(|p| visible.contains(*p)) {
                if let Some([x, y]) = view.source_clamped(p) {
                    self.smart_select.points.push(pm_sdk::Sam2Point {
                        x,
                        y,
                        positive: false,
                    });
                    crate::trace::ui_trigger(
                        "mask_smart_select",
                        "point_neg_right",
                        format!("{x:.3},{y:.3}"),
                    );
                    self.request_ai_mask(
                        photo,
                        worker,
                        PendingAiMaskKind::SmartObject,
                        LocalAiMaskRequest::SmartObject {
                            points: self.smart_select.points.clone(),
                            box_norm: self.smart_select.box_norm,
                        },
                    );
                    ctx.request_repaint();
                }
            }
            return false;
        }

        // Primary press starts either a click point or a drag-box gesture.
        let primary_hit = response.is_pointer_button_down_on()
            || response.clicked_by(Primary)
            || response.drag_started_by(Primary);
        if primary_pressed && primary_hit {
            if let Some(p) = origin.or(pos).or(hover).filter(|p| visible.contains(*p)) {
                self.smart_select.box_drag = Some((p, p));
            }
        }

        if let Some((start, mut current)) = self.smart_select.box_drag.take() {
            if let Some(p) = pos.or(hover) {
                current = visible.clamp(p);
            }
            let dist = start.distance(current);
            if dist >= 5.0 {
                let drag_rect = Rect::from_two_pos(start, current);
                clipped.rect(
                    drag_rect,
                    2.0,
                    ACCENT.gamma_multiply(0.14),
                    Stroke::new(1.6_f32, ACCENT),
                    StrokeKind::Inside,
                );
            }
            let completed = primary_released || response.clicked_by(Primary);
            if primary_down && !completed {
                self.smart_select.box_drag = Some((start, current));
                return false;
            }
            if completed {
                if dist >= 5.0 {
                    if let (Some(a), Some(b)) =
                        (view.source_clamped(start), view.source_clamped(current))
                    {
                        let bx = [
                            a[0].min(b[0]),
                            a[1].min(b[1]),
                            a[0].max(b[0]),
                            a[1].max(b[1]),
                        ];
                        self.smart_select.box_norm = Some(bx);
                        crate::trace::ui_trigger(
                            "mask_smart_select",
                            "box",
                            format!("{:.3},{:.3},{:.3},{:.3}", bx[0], bx[1], bx[2], bx[3]),
                        );
                        self.request_ai_mask(
                            photo,
                            worker,
                            PendingAiMaskKind::SmartObject,
                            LocalAiMaskRequest::SmartObject {
                                points: self.smart_select.points.clone(),
                                box_norm: self.smart_select.box_norm,
                            },
                        );
                    }
                } else if let Some([x, y]) = view.source_clamped(start) {
                    let positive = !alt;
                    self.smart_select
                        .points
                        .push(pm_sdk::Sam2Point { x, y, positive });
                    crate::trace::ui_trigger(
                        "mask_smart_select",
                        if positive { "point_pos" } else { "point_neg_alt" },
                        format!("{x:.3},{y:.3}"),
                    );
                    self.request_ai_mask(
                        photo,
                        worker,
                        PendingAiMaskKind::SmartObject,
                        LocalAiMaskRequest::SmartObject {
                            points: self.smart_select.points.clone(),
                            box_norm: self.smart_select.box_norm,
                        },
                    );
                }
                ctx.request_repaint();
            }
        }
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn interact(
        &mut self,
        response: &Response,
        painter: &Painter,
        photo: &mut PhotoEntry,
        i: usize,
        worker: &crate::render::Worker,
        view: View,
        edit: u64,
        overlay_rev: u64,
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
        let (
            primary_pressed,
            primary_down,
            primary_released,
            secondary_pressed,
            secondary_down,
            secondary_released,
            alt,
            shift,
            escape,
            origin,
            pos,
        ) = ctx.input(|s| {
            let p = &s.pointer;
            (
                p.button_pressed(Primary),
                p.primary_down(),
                p.button_released(Primary),
                p.button_pressed(Secondary),
                p.secondary_down(),
                p.button_released(Secondary),
                s.modifiers.alt,
                s.modifiers.shift,
                s.key_pressed(Key::Escape),
                p.press_origin(),
                crate::widgets::gesture_position(s),
            )
        });
        let right_brush = self.tool == Tool::Brush;
        let pressed = primary_pressed || (right_brush && secondary_pressed);
        let down = primary_down || (right_brush && secondary_down);
        let released = if right_brush && matches!(self.drag, Some(Drag::Draw { .. })) {
            !down && (primary_released || secondary_released)
        } else {
            primary_released
        };
        let erase_modifier = alt || (right_brush && (secondary_pressed || secondary_down));
        if escape && self.draft.is_none() && !crate::widgets::editing_text(ctx) {
            let drag = self.drag.take();
            if drag.is_none() && self.pick.is_none() {
                if self.editing_stroke {
                    self.editing_stroke = false;
                    self.active_component = None;
                } else {
                    self.tool = Tool::None;
                    self.active_component = None;
                }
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
        // Never allow nearby Linear/Radial handles to hijack Brush or Eyedropper tools!
        let can_hit_handles = !matches!(self.tool, Tool::Brush | Tool::Luminance | Tool::Color);
        let pointer = if !can_hit_handles {
            None
        } else if pressed {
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
                if rank >= priority && !erase_modifier {
                    hit = Some((index, kind));
                    priority = rank;
                }
            }
        }
        self.hovering_handle = hit.is_some();
        let operation = match (erase_modifier, self.operation) {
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
                    response.clone().on_hover_text(tr(match handle {
                        Handle::Flip => "反转渐变方向",
                        Handle::Scale => "拖动中圈等比缩放",
                        Handle::Radius(_) => "拖动调整单轴半径（按住 Shift 等比缩放）",
                        Handle::Rotate => "拖动旋转径向渐变（按住 Shift 按 15° 吸附）",
                        Handle::Feather { outer: true } => "拖动外圈调节羽化",
                        Handle::Feather { outer: false } => "拖动内圈调节羽化",
                        Handle::Stroke => "点击选中画笔，按 Delete / Backspace 删除",
                        Handle::Start | Handle::End => "拖动调整渐变方向和范围（按住 Shift 按 15° 吸附）",
                        _ => "拖动移动，按 Delete / Backspace 删除选中组件",
                    }));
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
        let pointer_hit_canvas = response.is_pointer_button_down_on()
            || response.clicked_by(Primary)
            || (right_brush
                && (secondary_pressed || response.clicked_by(Secondary))
                && hover.is_some());
        if pressed && pointer_hit_canvas {
            self.drag = None;
            if let Some(p) = origin.or(pos).or(hover).filter(|p| visible.contains(*p)) {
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
                        *geometry = view.moved(geometry, handle, p, p, shift)?;
                        save(photo, i, layer)?;
                        self.last_edit_label = Some("反转渐变方向");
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
                    self.editing_stroke = false;
                    let live = (self.tool == Tool::Brush).then(|| {
                        guides::LiveStroke::new(
                            ctx,
                            visible,
                            operation,
                            p,
                            radius,
                            self.feather,
                            self.density,
                        )
                    });
                    self.drag = Some(Drag::Draw {
                        points: vec![p],
                        operation,
                        live,
                    });
                } else if self.active_component.take().is_some() {
                    self.editing_stroke = false;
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
        let p = visible.clamp(
            pos.or(hover)
                .with_context(|| tr("未获取到画笔位置，请重新绘制。"))?,
        );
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
                    view.moved(&original, handle, origin, p, shift)?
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
                        self.last_edit_label = Some("调整蒙版控制点");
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
                            "{}",
                            tr("单笔点数过多，请分段绘制。")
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
                    guides::draft(painter, self.tool, points[0], p, shift);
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
                let geometry = self.geometry(&view, &points, p, shift)?;
                self.append(photo, doc, i, operation, geometry)?;
                if self.tool == Tool::Brush {
                    if let Some(stroke) = live {
                        self.pending_live = Some(PendingLiveStroke {
                            slot: i,
                            stroke,
                            canvas_rect: view.rect,
                            min_edit: edit + 1,
                            needs_overlay: self.effective_overlay(),
                            prev_overlay_rev: overlay_rev,
                            min_overlay_rev: None,
                        });
                    }
                }
                Ok(true)
            }
        }
    }

    fn geometry(&self, view: &View, points: &[Pos2], end: Pos2, shift: bool) -> Result<Geometry> {
        let start = points[0];
        let (feather, density) = (self.feather, self.density);
        let sw = view.source.width as f32;
        let sh = view.source.height as f32;
        match self.tool {
            Tool::Brush => {
                let min_edge = sw.min(sh);
                let screen_r = (self.radius * view.rect.size().min_elem()).max(1.0);
                // Measure local display-to-source Jacobian so `lens_auto_crop`, optical distortion,
                // keystone, and crop match the on-screen brush cursor width 1:1.
                let anchor = points[points.len() / 2];
                let probe = (screen_r * 0.25).max(1.0);
                let radius_norm = if let (Some(c), Some(px), Some(py)) = (
                    view.source_clamped(anchor),
                    view.source_clamped(anchor + vec2(probe, 0.0)),
                    view.source_clamped(anchor + vec2(0.0, probe)),
                ) {
                    let dx_px = ((px[0] - c[0]) * sw).hypot((px[1] - c[1]) * sh) * (screen_r / probe);
                    let dy_px = ((py[0] - c[0]) * sw).hypot((py[1] - c[1]) * sh) * (screen_r / probe);
                    let avg_px = 0.5 * (dx_px + dy_px);
                    if avg_px.is_finite() && avg_px >= 0.25 {
                        (avg_px / min_edge).clamp(min_radius(min_edge), 1.0)
                    } else {
                        let ratio =
                            view.frame.native_width.min(view.frame.native_height) as f32 / min_edge;
                        (self.radius * ratio).clamp(min_radius(min_edge), 1.0)
                    }
                } else {
                    let ratio =
                        view.frame.native_width.min(view.frame.native_height) as f32 / min_edge;
                    (self.radius * ratio).clamp(min_radius(min_edge), 1.0)
                };
                let raw_points: Vec<[f32; 2]> = points
                    .iter()
                    .filter_map(|&pt| view.source_clamped(pt))
                    .collect();
                ensure!(!raw_points.is_empty(), "{}", tr("落笔位置超出有效图像区域。"));
                let eps_px = (radius_norm * min_edge * 0.075).clamp(0.35, 2.5);
                let decimated = decimate_source_polyline(&raw_points, sw, sh, eps_px);
                Ok(Geometry::Brush {
                    points: decimated,
                    radius: radius_norm,
                    feather,
                    density,
                })
            }
            Tool::Linear => {
                let end = if shift {
                    guides::snap_direction(start, end)
                } else {
                    end
                };
                ensure!(
                    start.distance(end) >= 1.,
                    "{}",
                    tr("请在照片上拖出线性渐变的起点和终点。")
                );
                let a = view
                    .source_clamped(start)
                    .with_context(|| tr("渐变起点超出有效图像区域。"))?;
                let b = view
                    .source_clamped(end)
                    .with_context(|| tr("渐变终点超出有效图像区域。"))?;
                ensure!(
                    ((a[0] - b[0]) * sw).hypot((a[1] - b[1]) * sh) >= 0.5,
                    "{}",
                    tr("渐变距离过短。")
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
                let delta = end - start;
                // Keep screen-aligned axes under straighten/90°-rotate and avoid 0.5px axis collapse
                // when dragging horizontally/vertically or holding Shift for a 1:1 circle.
                let (rx, ry) = if shift || delta.x.abs() < 4.0 || delta.y.abs() < 4.0 {
                    let r = delta.length().max(4.0);
                    (r, r)
                } else {
                    (delta.x.abs().max(4.0), delta.y.abs().max(4.0))
                };
                let size = vec2(sw, sh);
                if let (Some(ex), Some(ey)) = (
                    view.source_clamped(start + vec2(rx, 0.0)),
                    view.source_clamped(start + vec2(0.0, ry)),
                ) {
                    let vx = (Vec2::from(ex) - Vec2::from(center)) * size;
                    let vy = (Vec2::from(ey) - Vec2::from(center)) * size;
                    let radii = [
                        (vx.length() / sw).clamp(min_radius(sw), 1.0),
                        (vy.length() / sh).clamp(min_radius(sh), 1.0),
                    ];
                    let angle = vx.y.atan2(vx.x);
                    if angle.abs() <= 1e-3 {
                        Ok(Geometry::Radial {
                            center,
                            radii,
                            feather,
                            density,
                        })
                    } else {
                        Ok(Geometry::RotatedRadial {
                            center,
                            radii,
                            angle,
                            feather,
                            density,
                        })
                    }
                } else {
                    let edge = view
                        .source_clamped(end)
                        .with_context(|| tr("径向边缘超出有效图像区域。"))?;
                    let radii = [
                        (edge[0] - center[0]).abs().clamp(min_radius(sw), 1.0),
                        (edge[1] - center[1]).abs().clamp(min_radius(sh), 1.0),
                    ];
                    Ok(Geometry::Radial {
                        center,
                        radii,
                        feather,
                        density,
                    })
                }
            }
            _ => anyhow::bail!("{}", tr("请选择绘制工具。")),
        }
    }
}
