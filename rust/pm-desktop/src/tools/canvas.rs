use super::{
    overlay::{self, SOURCE},
    Action, Blend, LiquifyDab, Mode, RepairMode, RepairStroke, Sample, Tool, Tools,
};
use crate::{stroke_preview::LiveStroke, style::ACCENT};
use egui::{self, Color32, Painter, Pos2, Rect, Vec2};

pub(super) struct Drag {
    points: Vec<[f32; 2]>,
    offset: Option<Vec2>,
    radius: f32,
    dabs: Vec<LiquifyDab>,
    last_tick: f64,
    // Midpoint quadratic Bezier spline state for zero-deadzone smooth Liquify strokes.
    raw_last: Option<Vec2>,
    mid_last: Option<Vec2>,
    emit_last: Option<Vec2>,
    seg_count: usize,
    preview: LiveStroke,
    feather: f32,
    pre_stroke_liquify: Option<pm_sdk::liquify::LiquifyState>,
}

impl Drag {
    pub(super) fn is_liquify(&self) -> bool {
        self.pre_stroke_liquify.is_some()
    }

    pub(super) fn into_pre_stroke_liquify(self) -> Option<pm_sdk::liquify::LiquifyState> {
        self.pre_stroke_liquify
    }

    fn emit_linear_segment(
        &mut self,
        from: Vec2,
        to: Vec2,
        rect: Rect,
        max_step_px: f32,
        dab: &LiquifyDab,
    ) {
        let delta = to - from;
        let dist_px = (delta * rect.size()).length();
        if dist_px <= 1e-3 {
            return;
        }
        let count = (dist_px / max_step_px).ceil().clamp(1.0, 64.0) as usize;
        let inc = delta / count as f32;
        for k in 1..=count {
            let p = from + inc * k as f32;
            self.dabs.push(LiquifyDab {
                x: p.x,
                y: p.y,
                dx: inc.x,
                dy: inc.y,
                ..dab.clone()
            });
        }
        self.emit_last = Some(to);
    }

    fn update(
        &mut self,
        point: Vec2,
        rect: Rect,
        radius: f32,
        dab: Option<LiquifyDab>,
        time: f64,
        released: bool,
    ) {
        let Some(mut dab) = dab else {
            // Repair / Stamp path preserves classic polyline stroke spacing.
            let last = self.points.last().map(Vec2::from);
            let delta = point - last.unwrap_or(point);
            let distance = (delta * rect.size()).length();
            let step = (radius * 0.15).max(0.5);
            let moved = distance >= step || (released && distance > 0.0);
            if last.is_none() || moved {
                if let Some(prev) = last {
                    self.preview.stamp_segment(
                        rect.lerp_inside(prev),
                        rect.lerp_inside(point),
                        radius,
                        self.feather,
                    );
                }
                self.points.push(point.into());
            }
            return;
        };

        // Zero-deadzone image-space Liquify brush path: any movement > 0.05 logical px fires
        // immediately along a midpoint quadratic Bezier arc-length spline.
        let max_step_px = (radius * 0.04).clamp(0.5, 2.5);
        let push = matches!(dab.mode, Mode::Push | Mode::PushLeft);
        let mask_mode = matches!(dab.mode, Mode::Freeze | Mode::Thaw);

        let Some(prev_raw) = self.raw_last else {
            // Initial press point.
            self.raw_last = Some(point);
            self.mid_last = Some(point);
            self.emit_last = Some(point);
            self.points.push(point.into());
            if !push {
                dab.x = point.x;
                dab.y = point.y;
                self.dabs.push(dab);
            }
            self.last_tick = time;
            return;
        };

        let delta_raw = point - prev_raw;
        let dist_px = (delta_raw * rect.size()).length();
        let moved = dist_px > 0.05;

        if moved {
            self.preview.stamp_segment(
                rect.lerp_inside(prev_raw),
                rect.lerp_inside(point),
                radius,
                self.feather,
            );
            self.points.push(point.into());

            if self.seg_count == 0 {
                let first_target = if released {
                    point
                } else {
                    (prev_raw + point) * 0.5
                };
                self.emit_linear_segment(prev_raw, first_target, rect, max_step_px, &dab);
                self.raw_last = Some(point);
                self.mid_last = Some(first_target);
                self.seg_count = 1;
            } else {
                let m_prev = self.mid_last.unwrap_or(prev_raw);
                let m_next = (prev_raw + point) * 0.5;
                let chord_px = ((prev_raw - m_prev) * rect.size()).length()
                    + ((m_next - prev_raw) * rect.size()).length();
                let n = (chord_px / max_step_px).ceil().clamp(1.0, 64.0) as usize;
                let mut prev_b = self.emit_last.unwrap_or(m_prev);
                for k in 1..=n {
                    let t = k as f32 / n as f32;
                    let omt = 1.0 - t;
                    let b = m_prev * (omt * omt) + prev_raw * (2.0 * omt * t) + m_next * (t * t);
                    let inc = b - prev_b;
                    if (inc * rect.size()).length() > 1e-4 {
                        self.dabs.push(LiquifyDab {
                            x: b.x,
                            y: b.y,
                            dx: inc.x,
                            dy: inc.y,
                            ..dab.clone()
                        });
                        prev_b = b;
                    }
                }
                self.emit_last = Some(prev_b);
                self.raw_last = Some(point);
                self.mid_last = Some(m_next);
                self.seg_count += 1;
            }
            self.last_tick = time;
        }

        if released {
            if let Some(emitted) = self.emit_last {
                let tail_px = ((point - emitted) * rect.size()).length();
                if tail_px > 0.05 {
                    self.emit_linear_segment(emitted, point, rect, max_step_px, &dab);
                }
            }
            return;
        }

        if !moved && !push && !mask_mode {
            // Frame-rate-independent continuous hold pulse (~60Hz reference step).
            let dt = (time - self.last_tick).max(0.0);
            if dt >= 0.015 {
                let dt_scale = (dt as f32 / 0.01667).clamp(0.25, 2.5);
                dab.x = point.x;
                dab.y = point.y;
                dab.rate = (dab.rate * dt_scale).clamp(0.01, 2.5);
                self.dabs.push(dab);
                self.last_tick = time;
            }
        }
    }
}

impl Tools {
    fn dab(&self, alt: bool, radius: f32) -> LiquifyDab {
        let mode = match (self.mode, alt) {
            (Mode::Freeze, true) => Mode::Thaw,
            (Mode::Thaw, true) => Mode::Freeze,
            (Mode::Bloat, true) => Mode::Pucker,
            (Mode::Pucker, true) => Mode::Bloat,
            (mode, _) => mode,
        };
        LiquifyDab {
            mode,
            x: 0.0,
            y: 0.0,
            dx: 0.0,
            dy: 0.0,
            radius,
            density: (self.density / 100.0).clamp(0.0, 1.0),
            pressure: self.pressure / 100.0,
            rate: self.rate / 100.0,
            direction: if alt && matches!(mode, Mode::Twirl | Mode::PushLeft) {
                -1.0
            } else {
                1.0
            },
            pin_edges: self.pin_edges,
        }
    }

    fn finish(&mut self, tool: Tool) -> Option<Action> {
        let drag = self.drag.take()?;
        if tool == Tool::Liquify {
            if drag.dabs.is_empty() {
                return None;
            }
            return Some(Action::Dabs { dabs: drag.dabs });
        }
        if self.aligned {
            if let Some(sample) = self.sample(tool) {
                sample.offset = drag.offset;
            }
        }
        let stamp = tool == Tool::Stamp;
        self.message = "";
        Some(Action::AddStroke {
            stroke: RepairStroke {
                mode: if stamp {
                    RepairMode::Stamp
                } else {
                    self.repair
                },
                blend_mode: if stamp { self.blend } else { Blend::Normal },
                points: drag.points,
                radius: drag.radius,
                feather: 1.0 - self.hardness / 100.0,
                opacity: self.opacity / 100.0,
                source_offset: drag.offset.map(Into::into),
            },
        })
    }

    fn apply_live_liquify_dabs(&mut self, ctx: &egui::Context, dabs: &[LiquifyDab]) {
        if dabs.is_empty() {
            return;
        }
        let (cw, ch) = (self.canvas_size.0.max(1), self.canvas_size.1.max(1));
        let mut mask_changed = false;
        for dab in dabs {
            if self.liquify.apply_dab(cw, ch, dab) && matches!(dab.mode, Mode::Freeze | Mode::Thaw)
            {
                mask_changed = true;
            }
        }
        if mask_changed {
            self.refresh_freeze_texture(ctx);
        }
        ctx.request_repaint();
    }

    pub fn canvas(
        &mut self,
        response: &egui::Response,
        painter: &Painter,
        rect: Rect,
        tool: Tool,
        busy: bool,
        restore_tools: bool,
        live_liquify_ready: bool,
    ) -> Option<Action> {
        let visible = painter
            .clip_rect()
            .intersect(rect)
            .intersect(response.interact_rect);
        if self.comparing || !response.enabled() || !visible.is_positive() || !rect.is_finite() {
            self.cancel_stroke();
            return None;
        }
        let painter = painter.with_clip_rect(visible);
        let ctx = &response.ctx;
        if self.mask_dirty {
            self.refresh_freeze_texture(ctx);
        }
        let (press, released, down, sec_down, sec_press, alt, time, cancel, pos, hover) =
            ctx.input(|i| {
                let p = &i.pointer;
                let press = i.events.iter().find_map(|event| match event {
                    egui::Event::PointerButton {
                        button: egui::PointerButton::Primary,
                        pressed: true,
                        pos,
                        modifiers,
                    } => Some((*pos, modifiers.alt)),
                    _ => None,
                });
                let sec_press = i.events.iter().find_map(|event| match event {
                    egui::Event::PointerButton {
                        button: egui::PointerButton::Secondary,
                        pressed: true,
                        pos,
                        modifiers,
                    } if modifiers.alt => Some(*pos),
                    _ => None,
                });
                (
                    press,
                    p.primary_released(),
                    p.primary_down(),
                    p.secondary_down(),
                    sec_press,
                    i.modifiers.alt,
                    i.time,
                    i.key_pressed(egui::Key::Escape) || !i.focused,
                    crate::widgets::gesture_position(i),
                    p.hover_pos(),
                )
            });
        // Alt + Right-Drag horizontal brush resize across Liquify, Repair, and Stamp.
        if self.drag.is_none() {
            if let Some(anchor) = sec_press.filter(|p| visible.contains(*p)) {
                let start_size = if tool == Tool::Liquify {
                    self.size
                } else {
                    self.repair_size
                };
                self.alt_resize = Some((anchor, start_size));
            }
            if let Some((anchor, start_size)) = self.alt_resize {
                if sec_down && !cancel {
                    if let Some(cur) = hover.or(pos) {
                        let dx = cur.x - anchor.x;
                        let scale = (dx * 0.008).exp();
                        if tool == Tool::Liquify {
                            self.size = (start_size * scale).clamp(10.0, self.liquify_max_size());
                        } else {
                            self.repair_size = (start_size * scale).clamp(1.0, 250.0);
                        }
                    }
                    let radius = self.screen_radius(tool, rect).max(3.5);
                    let (inner, cursor_mode, label) = if tool == Tool::Liquify {
                        (
                            radius * (0.22 + 0.68 * self.pressure / 100.),
                            Some(self.mode),
                            format!("{:.0} px", self.size),
                        )
                    } else {
                        (
                            if self.hardness < 95. {
                                radius * (0.15 + 0.85 * self.hardness / 100.)
                            } else {
                                0.
                            },
                            None,
                            format!("{:.0}", self.repair_size),
                        )
                    };
                    overlay::cursor(
                        &painter,
                        anchor,
                        radius,
                        inner,
                        Color32::WHITE,
                        cursor_mode,
                        false,
                        false,
                    );
                    painter.text(
                        anchor + egui::vec2(0., radius + 14.),
                        egui::Align2::CENTER_CENTER,
                        label,
                        egui::FontId::monospace(12.),
                        Color32::WHITE,
                    );
                    ctx.set_cursor_icon(egui::CursorIcon::ResizeHorizontal);
                    ctx.request_repaint();
                    return None;
                } else {
                    self.alt_resize = None;
                }
            }
        } else {
            self.alt_resize = None;
        }
        let cancel = cancel || (response.secondary_clicked() && !alt);
        // Allow back-to-back Liquify strokes seamlessly while LiveLiquify is active and only a
        // previous Dabs/SetPinEdges commit is running (block during restore_tools, AI Freeze, Reset, ScaleWarp).
        let stroke_blocked = busy
            && !(tool == Tool::Liquify
                && live_liquify_ready
                && !restore_tools
                && self.allows_liquify_queue());
        if cancel || (self.drag.is_some() && !down && !released) {
            if self.drag.is_some() || self.picking {
                ctx.request_repaint();
            }
            self.cancel_stroke();
            if self.mask_dirty {
                self.refresh_freeze_texture(ctx);
            }
        } else if stroke_blocked {
            // Preserve picking mode and any deferred rapid stroke press while worker commits.
            self.abort_drag_only();
            if self.mask_dirty {
                self.refresh_freeze_texture(ctx);
            }
        }
        let on_photo = |p: Pos2| visible.contains(p);
        let uv = |p: Pos2| (p - rect.min) / rect.size();
        let alt = press.map_or(alt, |(_, key)| key);
        let radius = self.screen_radius(tool, rect);
        let norm_radius = self.normalized_radius(tool, rect);
        let dab = (tool == Tool::Liquify).then(|| self.dab(alt, norm_radius));
        let outer = radius.max(3.5);
        let mode = dab.as_ref().map(|d| d.mode);
        let mut color = match mode {
            Some(Mode::Freeze) => ACCENT,
            Some(Mode::Thaw) => Color32::from_rgb(34, 197, 94),
            Some(Mode::Reconstruct | Mode::Smooth) => SOURCE,
            Some(Mode::Twirl) => Color32::from_rgb(245, 158, 11),
            _ => Color32::WHITE,
        };
        let sample = self.sample(tool).copied();
        let picking = sample
            .is_some_and(|s| self.picking || alt || (tool == Tool::Stamp && s.source.is_none()))
            && self.drag.is_none();
        if picking {
            color = SOURCE;
        }
        // The egui hover flag is derived from the previous pass's widget layout.
        // After entering a tool or returning from a system grab, also hit-test the
        // current canvas layer. A press on a control or another layer is never ours.
        let over_image = ctx.rect_contains_pointer(response.layer_id, visible);
        let press_on_canvas =
            press.filter(|(p, _)| on_photo(*p) && ctx.layer_id_at(*p) == Some(response.layer_id));
        if cancel || !down {
            self.deferred_press = None;
        }
        let pointer_allowed = response.is_pointer_button_down_on()
            || response.clicked_by(egui::PointerButton::Primary)
            || (over_image && !ctx.is_using_pointer());
        // Source picking is pure UI state: allow it even while a previous stroke is committing.
        if !cancel && picking && pointer_allowed {
            if let Some((origin, _)) = press_on_canvas {
                let start = uv(origin);
                if let Some(s) = self.sample(tool) {
                    *s = Sample {
                        source: Some(start),
                        offset: None,
                    };
                }
                self.picking = false;
                self.deferred_press = None;
                self.message = "";
                ctx.request_repaint();
            }
        } else if !cancel && !picking && self.drag.is_none() {
            let start_press = if stroke_blocked {
                if down && pointer_allowed {
                    if let Some(p) = press_on_canvas {
                        self.deferred_press = Some(p);
                    }
                }
                None
            } else if pointer_allowed {
                if let Some(p) = press_on_canvas {
                    self.deferred_press = None;
                    Some(p)
                } else if down {
                    self.deferred_press.take()
                } else {
                    self.deferred_press = None;
                    None
                }
            } else if down {
                self.deferred_press.take()
            } else {
                self.deferred_press = None;
                None
            };
            if let Some((origin, origin_alt)) = start_press {
                let start = uv(origin);
                let offset = sample.and_then(|s| s.offset.or_else(|| s.source.map(|p| p - start)));
                if offset.is_some_and(|o| !inside(start + o)) {
                    self.message = "取样点在照片外";
                    ctx.request_repaint();
                } else {
                    let stroke_dab =
                        (tool == Tool::Liquify).then(|| self.dab(origin_alt, norm_radius));
                    let (tint, feather, opacity) = if tool == Tool::Liquify {
                        (color, 0., 1.)
                    } else {
                        (
                            ACCENT,
                            0.85 * (1. - self.hardness / 100.),
                            self.opacity / 100.,
                        )
                    };
                    let pre_stroke_liquify = if tool == Tool::Liquify {
                        let (cw, ch) = (self.canvas_size.0.max(1), self.canvas_size.1.max(1));
                        let prev = self.liquify.clone();
                        self.liquify.begin_stroke(cw, ch);
                        Some(prev)
                    } else {
                        None
                    };
                    let mut drag = Drag {
                        points: Vec::new(),
                        offset,
                        radius: norm_radius,
                        dabs: Vec::new(),
                        last_tick: 0.,
                        raw_last: None,
                        mid_last: None,
                        emit_last: None,
                        seg_count: 0,
                        preview: LiveStroke::tinted(
                            ctx,
                            visible,
                            origin,
                            radius,
                            feather,
                            [tint.r(), tint.g(), tint.b()],
                            82. * opacity,
                        ),
                        feather,
                        pre_stroke_liquify,
                    };
                    drag.update(start, rect, radius, stroke_dab, time, false);
                    let initial_dabs = if tool == Tool::Liquify {
                        drag.dabs.clone()
                    } else {
                        Vec::new()
                    };
                    self.drag = Some(drag);
                    if !initial_dabs.is_empty() {
                        self.apply_live_liquify_dabs(ctx, &initial_dabs);
                    }
                }
            }
        }
        // The release position terminates the stroke; a later motion in this same
        // frame must still move the brush cursor, even without a new pointer event.
        // Keep the brush cursor visible mid-stroke even if sweeping over floating pills.
        let cursor = if self.drag.is_some() {
            pos.or(hover).map(|p| {
                egui::pos2(
                    p.x.clamp(visible.left(), visible.right()),
                    p.y.clamp(visible.top(), visible.bottom()),
                )
            })
        } else {
            hover.filter(|p| {
                on_photo(*p)
                    && over_image
                    && (response.hovered() || !ctx.is_using_pointer())
            })
        };
        let offset = self
            .drag
            .as_ref()
            .and_then(|d| d.offset)
            .or_else(|| sample.and_then(|s| s.offset));
        let source = cursor
            .zip(offset)
            .map(|(p, o)| uv(p) + o)
            .or_else(|| sample.and_then(|s| s.source));
        let valid = picking || source.is_none_or(inside);
        let mut new_liquify_dabs = Vec::new();
        if let Some(drag) = &mut self.drag {
            let drag_pos = pos.and_then(|p| {
                if tool == Tool::Liquify {
                    Some(egui::pos2(
                        p.x.clamp(visible.left(), visible.right()),
                        p.y.clamp(visible.top(), visible.bottom()),
                    ))
                } else if on_photo(p) {
                    if drag.offset.is_none_or(|o| inside(uv(p) + o)) {
                        Some(p)
                    } else {
                        self.message = "取样点已超出照片边缘";
                        None
                    }
                } else {
                    None
                }
            });
            if let Some(p) = drag_pos {
                if dab.as_ref().is_some_and(|d| {
                    !matches!(
                        d.mode,
                        Mode::Push | Mode::PushLeft | Mode::Freeze | Mode::Thaw
                    )
                }) {
                    ctx.request_repaint_after_secs(0.016);
                }
                let prev_len = drag.dabs.len();
                drag.update(uv(p), rect, radius, dab, time, released);
                if tool == Tool::Liquify && drag.dabs.len() > prev_len {
                    new_liquify_dabs.extend_from_slice(&drag.dabs[prev_len..]);
                }
            }
        }
        if !new_liquify_dabs.is_empty() {
            self.apply_live_liquify_dabs(ctx, &new_liquify_dabs);
        }
        // Paint freeze mask and warp mesh AFTER applying this frame's dabs so overlays
        // stay 1:1 synchronized with the live GPU-warped pixels and brush cursor.
        if tool == Tool::Liquify && self.show_mask {
            if let Some(mask) = &self.mask {
                let uv_rect = Rect::from_min_max(Pos2::ZERO, egui::pos2(1.0, 1.0));
                painter.image(mask.id(), rect, uv_rect, Color32::WHITE);
            }
        }
        if tool == Tool::Liquify && self.show_mesh {
            overlay::mesh(&painter, rect, &self.liquify);
        }
        if let (Some(p), Some(src)) = (cursor, source.filter(|s| !picking && inside(*s))) {
            let at = rect.lerp_inside(src);
            if self.preview && self.drag.is_none() {
                overlay::preview(
                    &painter,
                    rect,
                    p,
                    at,
                    radius,
                    self.hardness / 100.,
                    self.preview_opacity / 100.,
                );
            }
            if self.guides {
                overlay::guide(&painter, at, p, outer);
            }
        }
        if let Some(drag) = &self.drag {
            if self.guides {
                if let Some(offset) = drag.offset {
                    let path: Vec<_> = drag
                        .points
                        .iter()
                        .map(|v| rect.lerp_inside(Vec2::from(v) + offset))
                        .collect();
                    painter.extend(egui::Shape::dashed_line(
                        &path,
                        egui::Stroke::new(2_f32, SOURCE.gamma_multiply(0.45)),
                        5.,
                        4.,
                    ));
                }
            }
            let suppress_blob = tool == Tool::Liquify
                && (live_liquify_ready || matches!(mode, Some(Mode::Freeze | Mode::Thaw)));
            if !suppress_blob {
                drag.preview.paint(&painter);
            }
        }
        if let Some(p) = cursor {
            let slow_busy = busy && self.is_visibly_busy(true);
            ctx.set_cursor_icon(if slow_busy {
                egui::CursorIcon::Wait
            } else if valid {
                egui::CursorIcon::None
            } else {
                egui::CursorIcon::NotAllowed
            });
            let inner = if tool == Tool::Liquify {
                outer * (0.22 + 0.68 * self.pressure / 100.)
            } else if self.hardness < 95. {
                outer * (0.15 + 0.85 * self.hardness / 100.)
            } else {
                0.
            };
            overlay::cursor(
                &painter,
                p,
                outer,
                inner,
                if valid { color } else { ACCENT },
                mode,
                alt,
                picking,
            );
        }
        if released && self.drag.is_some() {
            ctx.request_repaint();
            return self.finish(tool);
        }
        None
    }
}

fn inside(p: Vec2) -> bool {
    (0.0..=1.0).contains(&p.x) && (0.0..=1.0).contains(&p.y)
}
