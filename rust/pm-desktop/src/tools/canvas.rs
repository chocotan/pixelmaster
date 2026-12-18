use super::{
    overlay::{self, SOURCE},
    Action, Blend, LiquifyDab, Mode, RepairMode, RepairStroke, Sample, Tool, Tools,
};
use crate::{layout::CanvasControls, stroke_preview::LiveStroke, style::ACCENT};
use egui::{self, Color32, Painter, Pos2, Rect, Vec2};

pub(super) struct Drag {
    points: Vec<[f32; 2]>,
    offset: Option<Vec2>,
    radius: f32,
    dabs: Vec<LiquifyDab>,
    last_tick: f64,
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
    fn update(
        &mut self,
        point: Vec2,
        rect: Rect,
        radius: f32,
        dab: Option<LiquifyDab>,
        time: f64,
        released: bool,
    ) {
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
        let Some(mut dab) = dab else { return };
        let push = matches!(dab.mode, Mode::Push | Mode::PushLeft);
        if !moved {
            if push
                || (last.is_some()
                    && (matches!(dab.mode, Mode::Freeze | Mode::Thaw)
                        || time - self.last_tick < 0.03))
            {
                return;
            }
            dab.x = last.unwrap_or(point).x;
            dab.y = last.unwrap_or(point).y;
            self.dabs.push(dab);
        } else {
            // Interpolate in display pixels so a horizontal and vertical stroke have equal density.
            let count = (distance / step).ceil().clamp(1.0, 256.0) as usize;
            let inc = delta / count as f32;
            for k in 1..=count {
                let p = point - inc * (count - k) as f32;
                self.dabs.push(LiquifyDab {
                    x: p.x,
                    y: p.y,
                    dx: inc.x,
                    dy: inc.y,
                    ..dab.clone()
                });
            }
        }
        self.last_tick = time;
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
            if self.liquify.apply_dab(cw, ch, dab)
                && matches!(dab.mode, Mode::Freeze | Mode::Thaw)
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
        let (press, released, down, alt, time, cancel, pos, hover) = ctx.input(|i| {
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
            (
                press,
                p.primary_released(),
                p.primary_down(),
                i.modifiers.alt,
                i.time,
                i.key_pressed(egui::Key::Escape) || !i.focused,
                crate::widgets::gesture_position(i),
                p.hover_pos(),
            )
        });
        let cancel = cancel || response.secondary_clicked();
        if cancel || (self.drag.is_some() && !down && !released) {
            if self.drag.is_some() || self.picking {
                ctx.request_repaint();
            }
            self.cancel_stroke();
            if self.mask_dirty {
                self.refresh_freeze_texture(ctx);
            }
        } else if busy {
            self.cancel_stroke();
            if self.mask_dirty {
                self.refresh_freeze_texture(ctx);
            }
        }
        let controls = CanvasControls::new(response.rect, false);
        let on_photo = |p: Pos2| visible.contains(p) && !controls.contains(p);
        let uv = |p: Pos2| (p - rect.min) / rect.size();
        let alt = press.map_or(alt, |(_, key)| key);
        let radius = self.screen_radius(tool);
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
        if !busy
            && !cancel
            && (response.is_pointer_button_down_on()
                || response.clicked_by(egui::PointerButton::Primary)
                || (over_image && !ctx.is_using_pointer()))
        {
            if let Some((origin, _)) = press
                .filter(|(p, _)| on_photo(*p) && ctx.layer_id_at(*p) == Some(response.layer_id))
            {
                let start = uv(origin);
                let offset = sample.and_then(|s| s.offset.or_else(|| s.source.map(|p| p - start)));
                if picking {
                    if let Some(s) = self.sample(tool) {
                        *s = Sample {
                            source: Some(start),
                            offset: None,
                        };
                    }
                    self.picking = false;
                    self.message = "";
                    ctx.request_repaint();
                } else if offset.is_some_and(|o| !inside(start + o)) {
                    self.message = "取样点在照片外";
                    ctx.request_repaint();
                } else {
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
                    drag.update(start, rect, radius, dab.clone(), time, false);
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
        let cursor = hover.filter(|p| {
            on_photo(*p)
                && over_image
                && (self.drag.is_some() || response.hovered() || !ctx.is_using_pointer())
        });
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
            if let Some(p) =
                pos.filter(|p| on_photo(*p) && drag.offset.is_none_or(|o| inside(uv(*p) + o)))
            {
                if dab.as_ref().is_some_and(|d| {
                    !matches!(
                        d.mode,
                        Mode::Push | Mode::PushLeft | Mode::Freeze | Mode::Thaw
                    )
                }) {
                    ctx.request_repaint_after_secs(0.03);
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
            ctx.set_cursor_icon(if busy {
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
