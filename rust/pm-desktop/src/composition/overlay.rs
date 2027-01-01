use crate::shortcuts::{CommandId as Cmd, ShortcutScope as Scope};
use super::Guide;
use crate::{icons, style::ACCENT, widgets::gesture_position};
use egui::{
    pos2, vec2, Color32, CursorIcon, Painter, Pos2, Rect, Response, Stroke, StrokeKind, Vec2,
};
use pm_engine::auto_geometry::{GuidedAxis, GuidedLine};
use pm_engine::crop::{drag_crop, CropAspect, CropFrame, CropHandle, CropRect, CropSettings};
use pm_render_contract::geometry::{lens_backmap, lens_constants, lens_inverse_backmap};

#[derive(Default)]
pub(super) struct Overlay {
    drag: Option<Drag>,
}

#[derive(Clone, Copy)]
struct Drag {
    action: Action,
    origin: Pos2,
    start: CropSettings,
}

#[derive(Clone, Copy)]
enum Action {
    Crop(CropHandle, CursorIcon),
    Rotate,
    Line,
    GuidedLine,
}

// The handle stays in source axes; only its position and cursor follow the display.
struct Grip {
    handle: CropHandle,
    dir: Vec2,
}

impl Grip {
    fn center(&self, r: Rect) -> Pos2 {
        r.center() + r.size() * self.dir * 0.5
    }

    fn corner(&self) -> bool {
        self.dir.x != 0.0 && self.dir.y != 0.0
    }

    fn rotation(&self, r: Rect) -> Rect {
        // Strictly outside `[c + 5, c + 31]` so corner resize `[.., c + 4]` never overlaps.
        Rect::from_center_size(self.center(r) + self.dir * 18.0, Vec2::splat(26.0))
    }

    fn hit(&self, r: Rect, p: Pos2) -> Option<Action> {
        let c = self.center(r);
        let span = r.size();
        // Cap inward handle reach to <=28% of crop span so central `Move` stays accessible even on tiny crops.
        let in_x = 18.0_f32.min((span.x * 0.28).max(4.0));
        let in_y = 18.0_f32.min((span.y * 0.28).max(4.0));
        let out = 4.0_f32;
        let (hitbox, cursor) = if self.corner() {
            let cursor = if self.dir.x == self.dir.y {
                CursorIcon::ResizeNwSe
            } else {
                CursorIcon::ResizeNeSw
            };
            let a = pos2(c.x - self.dir.x * in_x, c.y - self.dir.y * in_y);
            let b = pos2(c.x + self.dir.x * out, c.y + self.dir.y * out);
            (Rect::from_two_pos(a, b), cursor)
        } else if self.dir.x == 0.0 {
            let half_w = 24.0_f32.min(((span.x - 2.0 * in_x) * 0.5).max(4.0));
            let a = pos2(c.x - half_w, c.y - self.dir.y * in_y.min(12.0));
            let b = pos2(c.x + half_w, c.y + self.dir.y * 8.0);
            (Rect::from_two_pos(a, b), CursorIcon::ResizeVertical)
        } else {
            let half_h = 24.0_f32.min(((span.y - 2.0 * in_y) * 0.5).max(4.0));
            let a = pos2(c.x - self.dir.x * in_x.min(12.0), c.y - half_h);
            let b = pos2(c.x + self.dir.x * 8.0, c.y + half_h);
            (Rect::from_two_pos(a, b), CursorIcon::ResizeHorizontal)
        };
        hitbox
            .contains(p)
            .then_some(Action::Crop(self.handle, cursor))
    }

    fn paint(&self, painter: &Painter, r: Rect, hover: Option<Pos2>) {
        let c = self.center(r);
        if self.corner() {
            let d = self.dir;
            let outer = c + d * 6.0;
            for size in [vec2(24.0, 3.5), vec2(3.5, 24.0)] {
                let arm = Rect::from_two_pos(outer, outer - d * size);
                painter.rect_filled(arm, 0, Color32::WHITE);
            }
            let button = self.rotation(r);
            let hot = hover.is_some_and(|p| button.contains(p));
            let (scale, opacity) = if hot { (1.1, 1.0) } else { (1.0, 0.6) };
            painter.circle(
                button.center(),
                10.0 * scale,
                Color32::from_black_alpha((140.0 * opacity) as u8),
                (1.0, Color32::from_white_alpha((128.0 * opacity) as u8)),
            );
            icons::paint(
                painter,
                Rect::from_center_size(button.center(), Vec2::splat(12.0 * scale)),
                "rotate-cw",
                Color32::from_white_alpha((217.0 * opacity) as u8),
            );
        } else {
            let size = if self.dir.x == 0.0 {
                vec2(32.0, 6.0)
            } else {
                vec2(6.0, 32.0)
            };
            let bar = Rect::from_center_size(c, size);
            painter.rect_filled(bar.expand(1.0), 3, Color32::from_black_alpha(55));
            painter.rect_filled(bar, 2, Color32::WHITE);
        }
    }
}

impl super::Composition {
    // Guides live on the full source. Solve them in the oriented, uncorrected
    // frame, even when the user draws the third or fourth line on a live preview.
    fn oriented_guides(&self, frame: CropFrame) -> impl Iterator<Item = GuidedLine> + '_ {
        let orient = move |p: [f32; 2]| {
            frame
                .source_to_output([
                    p[0] as f64 * self.source.width as f64,
                    p[1] as f64 * self.source.height as f64,
                ])
                .map(|x| x as f32)
        };
        self.guided_lines.iter().map(move |line| {
            GuidedLine::from_uv_auto(
                orient(line.p0),
                orient(line.p1),
                (frame.native_width / frame.native_height) as f32,
            )
        })
    }

    fn guide_transform(&self) -> (egui::emath::Rot2, [f32; 3]) {
        let crop = self.params.crop;
        let sign = if crop.flip_h != crop.flip_v { -1. } else { 1. };
        let rotation = egui::emath::Rot2::from_angle((sign * crop.straighten).to_radians() as f32);
        let gain = lens_constants::PERSPECTIVE_GAIN / 100.;
        // Distortion is already present in the reference used to draw guides.
        (
            rotation,
            [
                0.,
                self.params.keystone_v * gain,
                self.params.keystone_h * gain,
            ],
        )
    }

    pub fn overlay(&mut self, response: &Response, painter: &Painter, rect: Rect) -> bool {
        let clip = painter.clip_rect().intersect(response.interact_rect);
        if !response.enabled() || !rect.is_finite() || !clip.intersect(rect).is_positive() {
            self.overlay.drag = None;
            return false;
        }
        let painter = painter.with_clip_rect(clip);
        let crop = self.params.crop;
        let size = self.source;
        // Straightening is already in the photo, not in the axes of the selection.
        let full = CropSettings {
            rect: CropRect::default(),
            aspect: CropAspect::Free,
            straighten: 0.0,
            ..crop
        };
        let frame = match crop.frame(size).and_then(|_| full.frame(size)) {
            Ok(frame) => frame,
            Err(error) => {
                self.overlay.drag = None;
                self.error = Some(error);
                return false;
            }
        };
        let display = |x: f64, y: f64| {
            let [u, v] = frame.source_to_output([x * size.width as f64, y * size.height as f64]);
            vec2(u as f32, v as f32)
        };
        let bounds = |r: CropRect| {
            Rect::from_two_pos(
                rect.lerp_inside(display(r.x, r.y)),
                rect.lerp_inside(display(r.x + r.width, r.y + r.height)),
            )
        };
        use CropHandle::*;
        let grips = [
            (NorthWest, 0.0, 0.0),
            (NorthEast, 1.0, 0.0),
            (SouthWest, 0.0, 1.0),
            (SouthEast, 1.0, 1.0),
            (North, 0.5, 0.0),
            (South, 0.5, 1.0),
            (West, 0.0, 0.5),
            (East, 1.0, 0.5),
        ]
        .map(|(handle, x, y)| Grip {
            handle,
            dir: display(x, y) * 2.0 - Vec2::splat(1.0),
        });
        let ctx = &response.ctx;
        if !self.busy() && !self.panel.editing_ratio && self.overlay.drag.is_none()
            && !crate::widgets::editing_text(ctx)
            && !ctx.memory(|m| m.any_popup_open() || m.top_modal_layer().is_some())
        {
            let (swap_pressed, guide_pressed) = ctx.input_mut(|i| {
                (
                    Scope::Crop.take(i, Cmd::SwapRatio),
                    Scope::Crop.take(i, Cmd::CropGuide),
                )
            });
            if swap_pressed {
                self.swap();
            }
            if guide_pressed {
                self.cycle_guide();
            }
        }
        let r = bounds(self.params.crop.rect);
        let ruler = self.ruler;
        let guided = self.guided_mode;
        let hit = |p: Pos2| {
            if ruler {
                return clip.contains(p).then_some(Action::Line);
            }
            if guided {
                return clip.contains(p).then_some(Action::GuidedLine);
            }
            if let Some(action) = grips.iter().find_map(|g| g.hit(r, p)) {
                return Some(action);
            }
            if grips
                .iter()
                .any(|g| g.corner() && g.rotation(r).contains(p))
            {
                return Some(Action::Rotate);
            }
            if r.contains(p) {
                return Some(Action::Crop(Move, CursorIcon::Move));
            }
            // Standard pro-darkroom behavior: dragging anywhere outside the crop frame rotates.
            (clip.contains(p) && !r.expand(6.0).contains(p)).then_some(Action::Rotate)
        };
        let (press, pos, down, released, cancel) = ctx.input(|i| {
            // click_and_drag delays drag_started; a quick stroke may already be over.
            let press = i.events.iter().find_map(|e| match e {
                egui::Event::PointerButton {
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    pos,
                    ..
                } => Some(*pos),
                _ => None,
            });
            (
                press,
                gesture_position(i).filter(|p| p.is_finite()),
                i.pointer.primary_down(),
                i.pointer.primary_released(),
                !i.focused || i.key_pressed(egui::Key::Escape),
            )
        });
        let confirm = !cancel
            && !ruler
            && !guided
            && response.double_clicked()
            && pos.is_some_and(|p| clip.contains(p) && r.contains(p));
        let changed_tool = self.overlay.drag.is_some_and(|d| {
            (ruler != matches!(d.action, Action::Line))
                || (guided != matches!(d.action, Action::GuidedLine))
        });
        let fallback_origin = (self.overlay.drag.is_none()
            && (response.drag_started_by(egui::PointerButton::Primary)
                || response.is_pointer_button_down_on()))
        .then(|| ctx.input(|i| i.pointer.press_origin()))
        .flatten();
        if cancel || confirm || changed_tool || (!down && !released) || response.secondary_clicked()
        {
            self.overlay.drag = None;
        } else if let Some(origin) = press.or(fallback_origin).filter(|p| clip.contains(*p)) {
            let owned = response.is_pointer_button_down_on()
                || response.clicked()
                || (released && ctx.layer_id_at(origin) == Some(response.layer_id));
            self.overlay.drag = hit(origin).filter(|_| owned).map(|action| Drag {
                action,
                origin,
                start: crop,
            });
        }
        let line = self
            .overlay
            .drag
            .zip(pos)
            .and_then(|(drag, p)| drag.update(self, frame, rect, p, released));
        if released {
            self.overlay.drag = None;
        }
        let hover = pos.filter(|p| response.hovered() && clip.contains(*p));
        let active = self.overlay.drag.map(|d| d.action);
        let rotating = matches!(active, Some(Action::Rotate));
        if let Some(action) = active.or_else(|| hover.and_then(hit)) {
            ctx.set_cursor_icon(match action {
                Action::Crop(_, cursor) => cursor,
                Action::Line | Action::GuidedLine => CursorIcon::Crosshair,
                Action::Rotate if rotating => CursorIcon::Grabbing,
                Action::Rotate => {
                    let _ = response
                        .clone()
                        .on_hover_text_at_pointer(crate::i18n::tr("拖动自由旋转角度"));
                    CursorIcon::Grab
                }
            });
        }

        let r = bounds(self.params.crop.rect);
        let show_align_grid = rotating || self.panel.geometry_dragging;
        let guide = if show_align_grid {
            &Guide::Grid
        } else {
            &self.guide
        };
        paint_frame(&painter, rect, r, guide);
        if !self.ruler && !self.guided_mode {
            for grip in &grips {
                grip.paint(&painter, r, hover);
            }
        }
        if !self.guided_lines.is_empty() {
            let (rotation, lens) = self.guide_transform();
            let projected = |uv: [f32; 2]| {
                let [x, y] = lens_inverse_backmap(
                    [
                        (uv[0] * rect.width()) as f64,
                        (uv[1] * rect.height()) as f64,
                    ],
                    [rect.width(), rect.height()],
                    lens,
                );
                rect.center() + rotation * (vec2(x as f32, y as f32) - rect.size() * 0.5)
            };
            for gl in self.oriented_guides(frame) {
                let pts = [projected(gl.p0), projected(gl.p1)];
                let col = match gl.axis {
                    GuidedAxis::Vertical => Color32::from_rgb(56, 189, 248),
                    GuidedAxis::Horizontal => Color32::from_rgb(251, 191, 36),
                };
                painter.line_segment(pts, (3.2, Color32::from_black_alpha(180)));
                painter.line_segment(pts, (1.8, col));
                for pt in pts {
                    painter.circle(pt, 4.0, Color32::WHITE, (1.5, col));
                }
            }
        }
        if show_align_grid {
            let center = r.center_top() + vec2(0.0, 17.5);
            painter.rect(
                Rect::from_center_size(center, vec2(66.0, 20.0)),
                4,
                Color32::from_black_alpha(198),
                (1.0, Color32::from_white_alpha(72)),
                StrokeKind::Inside,
            );
            painter.text(
                center,
                egui::Align2::CENTER_CENTER,
                format!("{:+.2}°", self.params.crop.straighten),
                egui::FontId::monospace(11.0),
                Color32::WHITE,
            );
        }
        if let Some(points) = line {
            painter.line_segment(points, (3.6, Color32::from_black_alpha(179)));
            let stroke = Stroke::new(2.0_f32, ACCENT);
            painter.extend(egui::Shape::dashed_line(&points, stroke, 6.0, 4.0));
            for p in points {
                painter.circle(p, 5.5, Color32::WHITE, (2.0, ACCENT));
            }
        }
        confirm
    }
}

impl Drag {
    fn update(
        self,
        editor: &mut super::Composition,
        frame: CropFrame,
        rect: Rect,
        p: Pos2,
        released: bool,
    ) -> Option<[Pos2; 2]> {
        let crop = editor.params.crop;
        let degrees = match self.action {
            Action::Crop(handle, _) => {
                let delta = p - self.origin;
                if delta.length() < 1.5 && crop == self.start {
                    return None;
                }
                let size = editor.source;
                let uv = delta / rect.size();
                let [x0, y0] = frame.output_to_source([0.0, 0.0]);
                let [x, y] = frame.output_to_source([uv.x as f64, uv.y as f64]);
                let delta = [(x - x0) / size.width as f64, (y - y0) / size.height as f64];
                match drag_crop(self.start, handle, delta, size) {
                    Ok(next) if next != crop => editor.set_user_rect(next),
                    Ok(_) => (),
                    Err(error) => editor.error = Some(error),
                }
                return None;
            }
            Action::Rotate => {
                let a = self.origin - rect.center();
                let b = p - rect.center();
                if a.length_sq() == 0.0 || b.length_sq() == 0.0 {
                    return None;
                }
                let delta = (a.x * b.y - a.y * b.x).atan2(a.dot(b)).to_degrees();
                if delta.abs() < 0.05 && crop.straighten == self.start.straighten {
                    return None;
                }
                delta
            }
            Action::Line => {
                let end = rect.clamp(p);
                if !released {
                    return Some([self.origin, end]);
                }
                let delta = end - self.origin;
                if delta.length() <= 12.0 {
                    return None;
                }
                editor.ruler = false;
                let mut angle = delta.angle().to_degrees();
                while angle > 45.0 {
                    angle -= 90.0;
                }
                while angle < -45.0 {
                    angle += 90.0;
                }
                -angle
            }
            Action::GuidedLine => {
                let end = rect.clamp(p);
                if !released {
                    return Some([self.origin, end]);
                }
                let delta = end - self.origin;
                if delta.length() <= 12.0 {
                    return None;
                }
                let (rotation, lens) = editor.guide_transform();
                let to_uv = |pt: Pos2| -> [f32; 2] {
                    let unrotated = rotation.inverse() * (pt - rect.center()) + rect.size() * 0.5;
                    let [u, v] = lens_backmap(
                        [unrotated.x, unrotated.y],
                        [rect.width(), rect.height()],
                        lens,
                    );
                    let [x, y] = frame
                        .output_to_source([(u / rect.width()) as f64, (v / rect.height()) as f64]);
                    [
                        (x as f32 / editor.source.width as f32).clamp(0., 1.),
                        (y as f32 / editor.source.height as f32).clamp(0., 1.),
                    ]
                };
                let aspect = rect.width() / rect.height().max(1.0);
                let line = GuidedLine::from_uv_auto(
                    to_uv(self.origin),
                    to_uv(end),
                    editor.source.width as f32 / editor.source.height as f32,
                );
                if editor.guided_lines.len() >= 4 {
                    editor.guided_lines.remove(0);
                }
                editor.guided_lines.push(line);
                let oriented: Vec<_> = editor.oriented_guides(frame).collect();
                if let Some(sol) = pm_engine::auto_geometry::solve_guided_upright(&oriented, aspect)
                {
                    editor.params.keystone_v = (sol.keystone_v as f32).clamp(-100.0, 100.0);
                    editor.params.keystone_h = (sol.keystone_h as f32).clamp(-100.0, 100.0);
                    let crop = editor.params.crop;
                    let sign = if crop.flip_h != crop.flip_v { -1. } else { 1. };
                    editor.angle((sol.straighten * 100.).round() * sign / 100.);
                }
                return None;
            }
        };
        let signed = if self.start.flip_h != self.start.flip_v {
            -degrees
        } else {
            degrees
        };
        let value = ((self.start.straighten + signed as f64) * 100.0).round() / 100.0;
        let value = value.clamp(-45.0, 45.0);
        if (value - crop.straighten).abs() > 1e-4 {
            editor.angle(value);
        }
        None
    }
}

fn paint_frame(painter: &Painter, image: Rect, r: Rect, guide: &Guide) {
    let (l, t, b, right) = (r.left(), r.top(), r.bottom(), r.right());
    for band in [
        Rect::from_min_max(image.min, pos2(image.right(), t)),
        Rect::from_min_max(pos2(image.left(), b), image.max),
        Rect::from_min_max(pos2(image.left(), t), pos2(l, b)),
        Rect::from_min_max(pos2(right, t), pos2(image.right(), b)),
    ] {
        if band.is_positive() {
            painter.rect_filled(band, 0, Color32::from_black_alpha(148));
        }
    }
    let white = Color32::from_white_alpha;
    let shadow = Color32::from_black_alpha;
    let dual_segment = |pts: [Pos2; 2], width: f32, alpha: u8| {
        painter.line_segment(pts, (width + 1.0, shadow((alpha as u16 * 3 / 4).min(115) as u8)));
        painter.line_segment(pts, (width, white(alpha)));
    };
    let lines = |fraction: f32, alpha: u8, width: f32| {
        let p = r.lerp_inside(Vec2::splat(fraction));
        dual_segment([pos2(p.x, t), pos2(p.x, b)], width, alpha);
        dual_segment([pos2(l, p.y), pos2(right, p.y)], width, alpha);
    };
    match guide {
        Guide::Thirds | Guide::Grid => {
            let (n, alpha, width) = if matches!(guide, Guide::Thirds) {
                (3, 108, 1.25)
            } else {
                (6, 86, 1.0)
            };
            for i in 1..n {
                lines(i as f32 / n as f32, alpha, width);
            }
        }
        Guide::Golden => {
            for f in [0.382, 0.618] {
                lines(f, 112, 1.25);
            }
        }
        Guide::Diagonal => {
            dual_segment([r.min, r.max], 1.15, 108);
            dual_segment([r.right_top(), r.left_bottom()], 1.15, 108);
        }
        Guide::None => (),
    }
    painter.rect_stroke(r.expand(0.5), 0, (1.0, shadow(120)), StrokeKind::Outside);
    painter.rect_stroke(r, 0, (1.2, white(242)), StrokeKind::Inside);
}
