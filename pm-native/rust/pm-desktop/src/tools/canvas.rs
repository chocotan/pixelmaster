use super::{
    overlay::{self, SOURCE},
    Action, Blend, LiquifyDab, Mode, RepairMode, RepairStroke, Sample, Tool, Tools,
};
use crate::style::ACCENT;
use egui::{self, Color32, Painter, Pos2, Rect, Vec2};

#[derive(Default)]
pub(super) struct Drag {
    points: Vec<[f32; 2]>,
    offset: Option<Vec2>,
    radius: f32,
    dabs: Vec<LiquifyDab>,
    last_tick: f64,
}

impl Drag {
    fn update(
        &mut self,
        point: Vec2,
        size: Vec2,
        radius: f32,
        dab: Option<LiquifyDab>,
        time: f64,
        released: bool,
    ) {
        let last = self.points.last().map(Vec2::from);
        let delta = point - last.unwrap_or(point);
        let distance = (delta * size).length();
        let step = (radius * 0.15).max(0.5);
        let moved = distance >= step || (released && distance > 0.0);
        if last.is_none() || moved {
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

    fn paint(&self, painter: &Painter, rect: Rect, radius: f32, color: Color32) {
        let path: Vec<_> = self
            .points
            .iter()
            .map(|p| rect.lerp_inside(p.into()))
            .collect();
        let tint = color.gamma_multiply(0.32);
        if let Some(&first) = path.first() {
            painter.circle_filled(first, radius, tint);
            if path.len() > 1 {
                painter.line(path, (radius * 2.0, tint));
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

    pub fn canvas(
        &mut self,
        response: &egui::Response,
        painter: &Painter,
        rect: Rect,
        tool: Tool,
        busy: bool,
    ) -> Option<Action> {
        let visible = painter
            .clip_rect()
            .intersect(rect)
            .intersect(response.interact_rect);
        if self.comparing || !response.enabled() || !visible.is_positive() || !rect.is_finite() {
            self.drag = None;
            return None;
        }
        let painter = painter.with_clip_rect(visible);
        if tool == Tool::Liquify && self.show_mask {
            if let Some(mask) = &self.mask {
                let uv = Rect::from_min_max(Pos2::ZERO, egui::pos2(1.0, 1.0));
                painter.image(mask.id(), rect, uv, Color32::WHITE);
            }
        }
        if tool == Tool::Liquify && self.show_mesh {
            overlay::mesh(&painter, rect, self.warp.as_ref());
        }
        let ctx = &response.ctx;
        let (press, released, down, alt, time, cancel, pos) = ctx.input(|i| {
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
            )
        });
        if cancel || response.secondary_clicked() || (self.drag.is_some() && !down && !released) {
            if self.drag.take().is_some() || self.picking {
                self.message = "";
                ctx.request_repaint();
            }
            self.picking = false;
            return None;
        }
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
        // egui does not report a drag when press and release arrive in one frame.
        if !busy
            && (response.is_pointer_button_down_on()
                || response.clicked_by(egui::PointerButton::Primary)
                || (released && response.hovered() && self.drag.is_none()))
        {
            if let Some((origin, _)) = press.filter(|(p, _)| {
                visible.contains(*p)
                    && !crate::layout::CanvasControls::new(response.rect, false).contains(*p)
            }) {
                let start = uv(origin);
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
                    return None;
                }
                let offset = sample.and_then(|s| s.offset.or_else(|| s.source.map(|p| p - start)));
                if offset.is_some_and(|o| !inside(start + o)) {
                    self.message = "取样点在照片外";
                    ctx.request_repaint();
                    return None;
                }
                let mut drag = Drag {
                    offset,
                    radius: norm_radius,
                    ..Drag::default()
                };
                drag.update(start, rect.size(), radius, dab.clone(), time, false);
                self.drag = Some(drag);
            }
        }
        if busy {
            self.drag = None;
        }
        let cursor =
            pos.filter(|p| visible.contains(*p) && (response.hovered() || self.drag.is_some()));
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
        if let Some(drag) = &mut self.drag {
            if let Some(p) = cursor.filter(|_| valid) {
                if dab.as_ref().is_some_and(|d| {
                    !matches!(
                        d.mode,
                        Mode::Push | Mode::PushLeft | Mode::Freeze | Mode::Thaw
                    )
                }) {
                    ctx.request_repaint_after_secs(0.03);
                }
                drag.update(uv(p), rect.size(), radius, dab, time, released);
            }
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
            let tint = if tool == Tool::Liquify { color } else { ACCENT };
            drag.paint(&painter, rect, radius, tint);
            if released {
                ctx.request_repaint();
                return self.finish(tool);
            }
        }
        if let Some(p) = cursor {
            ctx.set_cursor_icon(if valid {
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
        None
    }
}

fn inside(p: Vec2) -> bool {
    (0.0..=1.0).contains(&p.x) && (0.0..=1.0).contains(&p.y)
}
