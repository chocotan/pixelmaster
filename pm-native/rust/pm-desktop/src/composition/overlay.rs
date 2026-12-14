use super::Guide;
use crate::{icons, style::ACCENT, widgets::gesture_position};
use egui::{
    pos2, vec2, Color32, CursorIcon, Painter, Pos2, Rect, Response, Stroke, StrokeKind, Vec2,
};
use pm_engine::crop::{drag_crop, CropAspect, CropFrame, CropHandle, CropRect, CropSettings};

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
        Rect::from_center_size(self.center(r) + self.dir * 14.0, Vec2::splat(28.0))
    }

    fn hit(&self, r: Rect, p: Pos2) -> Option<Action> {
        let c = self.center(r);
        let (center, size, cursor) = if self.corner() {
            let cursor = if self.dir.x == self.dir.y {
                CursorIcon::ResizeNwSe
            } else {
                CursorIcon::ResizeNeSw
            };
            (c - self.dir * 6.0, Vec2::splat(24.0), cursor)
        } else if self.dir.x == 0.0 {
            (c, vec2(48.0, 20.0), CursorIcon::ResizeVertical)
        } else {
            (c, vec2(20.0, 48.0), CursorIcon::ResizeHorizontal)
        };
        Rect::from_center_size(center, size)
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
        let r = bounds(crop.rect);
        let ruler = self.ruler;
        let hit = |p: Pos2| {
            if ruler {
                return rect.contains(p).then_some(Action::Line);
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
            r.contains(p)
                .then_some(Action::Crop(Move, CursorIcon::Move))
        };

        let ctx = &response.ctx;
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
            && response.double_clicked()
            && pos.is_some_and(|p| clip.contains(p) && r.contains(p));
        let changed_tool = self
            .overlay
            .drag
            .is_some_and(|d| ruler != matches!(d.action, Action::Line));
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
                Action::Line => CursorIcon::Crosshair,
                Action::Rotate if rotating => CursorIcon::Grabbing,
                Action::Rotate => {
                    let _ = response
                        .clone()
                        .on_hover_text_at_pointer("拖动自由旋转角度");
                    CursorIcon::Grab
                }
            });
        }

        let r = bounds(self.params.crop.rect);
        let guide = if rotating { &Guide::Grid } else { &self.guide };
        paint_frame(&painter, rect, r, guide);
        if !self.ruler {
            for grip in &grips {
                grip.paint(&painter, r, hover);
            }
        }
        if rotating {
            let center = r.center_top() + vec2(0.0, 17.5);
            painter.rect(
                Rect::from_center_size(center, vec2(58.0, 19.0)),
                4,
                Color32::from_black_alpha(191),
                (1.0, Color32::from_white_alpha(64)),
                StrokeKind::Inside,
            );
            painter.text(
                center,
                egui::Align2::CENTER_CENTER,
                format!("{:.1}°", self.params.crop.straighten),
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
                    Ok(next) if next != crop => editor.set_rect(next),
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
        };
        let signed = if self.start.flip_h != self.start.flip_v {
            -degrees
        } else {
            degrees
        };
        let value = ((self.start.straighten + signed as f64) * 10.0).round() / 10.0;
        let value = value.clamp(-45.0, 45.0);
        if value != crop.straighten {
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
    let lines = |fraction: f32, alpha, width: Vec2| {
        let p = r.lerp_inside(Vec2::splat(fraction));
        painter.line_segment([pos2(p.x, t), pos2(p.x, b)], (width.x, white(alpha)));
        painter.line_segment([pos2(l, p.y), pos2(right, p.y)], (width.y, white(alpha)));
    };
    match guide {
        Guide::Thirds | Guide::Grid => {
            let (n, alpha) = if matches!(guide, Guide::Thirds) {
                (3, 77)
            } else {
                (6, 64)
            };
            for i in 1..n {
                lines(i as f32 / n as f32, alpha, Vec2::splat(2.0));
            }
        }
        Guide::Golden => {
            for f in [0.382, 0.618] {
                lines(f, 89, r.size() * 0.004);
            }
        }
        Guide::Diagonal => {
            painter.line_segment([r.min, r.max], (1.0, white(89)));
            painter.line_segment([r.right_top(), r.left_bottom()], (1.0, white(89)));
        }
        Guide::None => (),
    }
    painter.rect_stroke(r, 0, (1.0, white(242)), StrokeKind::Inside);
}
