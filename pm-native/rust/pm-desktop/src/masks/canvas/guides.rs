use super::{Geometry, Handle, Operation, Tool, View};
use crate::{icons, style::ACCENT};
use egui::{vec2, Align2, Color32, FontId, Painter, Pos2, Rect, Shape, Vec2};

const WHITE: Color32 = Color32::WHITE;
const SHADOW: Color32 = Color32::from_black_alpha(166);
const DASH: Color32 = Color32::from_rgba_premultiplied(166, 166, 166, 166);

fn ellipse(c: Pos2, x: Vec2, y: Vec2) -> Vec<Pos2> {
    let n = ((x.length() + y.length()) * 0.5).clamp(36., 256.) as usize;
    (0..=n)
        .map(|i| {
            let (sin, cos) = (i as f32 * std::f32::consts::TAU / n as f32).sin_cos();
            c + x * cos + y * sin
        })
        .collect()
}

pub(super) fn handles(
    p: &Painter,
    view: &View,
    geometry: &Geometry,
    hover: Option<Pos2>,
) -> Option<Handle> {
    let mut hit = None;
    let mut point = |c: Pos2, kind: Handle, r: f32| {
        let edge = matches!(kind, Handle::Radius(_));
        let fill = if edge {
            WHITE
        } else if kind == Handle::Mid {
            Color32::from_rgba_unmultiplied(24, 24, 27, 235)
        } else {
            ACCENT
        };
        let radius = if matches!(kind, Handle::Center | Handle::Mid) {
            r * 1.15
        } else {
            r
        };
        p.circle(c, radius, fill, (1.6, if edge { ACCENT } else { WHITE }));
        if hover.is_some_and(|pos| pos.distance(c) <= r * 1.9) {
            hit = Some(kind);
        }
    };
    match *geometry {
        Geometry::Linear {
            start,
            end,
            feather,
            ..
        } => {
            let (a, b) = (view.display(start)?, view.display(end)?);
            let mid = a.lerp(b, 0.5);
            if feather > 0.02 {
                let normal =
                    (b - a).normalized().rot90() * (view.rect.size().min_elem() * 0.14).max(56.);
                let offset = (b - a) * feather * 0.5;
                for c in [mid - offset, mid + offset] {
                    p.extend(Shape::dashed_line(
                        &[c - normal, c + normal],
                        (1.25, DASH),
                        5.,
                        4.,
                    ));
                }
            }
            p.line_segment([a, b], (3., SHADOW));
            p.line_segment([a, b], (1.8, ACCENT));
            point(a, Handle::Start, 7.);
            point(mid, Handle::Mid, 7.);
            point(b, Handle::End, 7.);
            let flip = mid + vec2(22., -22.);
            p.circle(
                flip,
                11.,
                Color32::from_rgba_unmultiplied(18, 18, 22, 230),
                (1.2, Color32::from_white_alpha(217)),
            );
            icons::paint(
                p,
                Rect::from_center_size(flip, Vec2::splat(14.)),
                "arrow-left-right",
                WHITE,
            );
            if hover.is_some_and(|pos| pos.distance(flip) <= 11.) {
                hit = Some(Handle::Flip);
            }
        }
        Geometry::Radial {
            center,
            radii,
            feather,
            ..
        } => {
            let c = view.display(center)?;
            let at = |x: f32, y: f32| {
                let q = view.display([center[0] + x * radii[0], center[1] + y * radii[1]])?;
                let v = q - c;
                Some(c + v.normalized() * v.length().max(13.))
            };
            let ends = [[at(-1., 0.)?, at(1., 0.)?], [at(0., -1.)?, at(0., 1.)?]];
            let [x, y] = ends.map(|[a, b]| (b - a) * 0.5);
            let path = ellipse(c, x, y);
            p.add(Shape::line(
                path.clone(),
                (2.8, Color32::from_black_alpha(153)),
            ));
            p.add(Shape::line(path, (1.6, Color32::from_white_alpha(240))));
            if feather > 0.04 {
                let f = (1. - feather).max(0.05);
                p.extend(Shape::dashed_line(
                    &ellipse(c, x * f, y * f),
                    (1.15, DASH),
                    5.,
                    4.,
                ));
            }
            point(c, Handle::Center, 6.5);
            for (idx, [a, b]) in ends.into_iter().enumerate() {
                point(a, Handle::Radius(idx), 6.5);
                point(b, Handle::Radius(idx), 6.5);
            }
        }
        _ => {}
    }
    hit
}

pub(super) fn draft(p: &Painter, tool: Tool, a: Pos2, b: Pos2) {
    match tool {
        Tool::Linear => {
            p.line_segment([a, b], (3., SHADOW));
            p.extend(Shape::dashed_line(&[a, b], (1.8, WHITE), 6., 4.));
            p.circle(a, 6.5, ACCENT, (1.4, WHITE));
            p.circle(b, 6.5, WHITE, (1.4, SHADOW));
        }
        Tool::Radial => {
            let r = (b - a).abs().max(Vec2::splat(13.));
            p.add(Shape::ellipse_stroke(a, r, (3., SHADOW)));
            p.add(Shape::ellipse_filled(a, r, ACCENT.gamma_multiply(0.24)));
            p.extend(Shape::dashed_line(
                &ellipse(a, vec2(r.x, 0.), vec2(0., r.y)),
                (1.6, WHITE),
                6.,
                4.,
            ));
        }
        _ => {}
    }
}

pub(in crate::masks) struct LiveStroke {
    rect: Rect,
    width: usize,
    height: usize,
    scale: f32,
    color: [u8; 3],
    max_alpha: f32,
    alpha: Vec<u8>,
    texture: egui::TextureHandle,
}

impl LiveStroke {
    pub(super) fn new(
        ctx: &egui::Context,
        rect: Rect,
        operation: Operation,
        start: Pos2,
        radius: f32,
        feather: f32,
    ) -> Self {
        let scale = (768.0 / rect.size().max_elem().max(1.0)).min(1.0);
        let width = (rect.width() * scale).ceil().max(1.0) as usize;
        let height = (rect.height() * scale).ceil().max(1.0) as usize;
        let (color, max_alpha) = if operation == Operation::Subtract {
            ([56, 148, 255], 140.0)
        } else {
            ([ACCENT.r(), ACCENT.g(), ACCENT.b()], 148.0)
        };
        let texture = ctx.load_texture(
            "mask-live-stroke",
            egui::ColorImage::new([width, height], Color32::TRANSPARENT),
            egui::TextureOptions::LINEAR,
        );
        let mut live = Self {
            rect,
            width,
            height,
            scale,
            color,
            max_alpha,
            alpha: vec![0; width * height],
            texture,
        };
        live.stamp_segment(start, start, radius, feather);
        live
    }

    /// Rasterize a single capsule segment taking per-pixel max coverage so
    /// translucent brush strokes never double-blend at joints or backtracks.
    pub(super) fn stamp_segment(&mut self, a: Pos2, b: Pos2, radius: f32, feather: f32) {
        let a = (a - self.rect.min) * self.scale;
        let b = (b - self.rect.min) * self.scale;
        let r = (radius * self.scale).max(0.5);
        let pad = r + 1.5;
        let max_x = (self.width - 1) as f32;
        let max_y = (self.height - 1) as f32;
        let x0 = (a.x.min(b.x) - pad).floor().clamp(0.0, max_x) as usize;
        let x1 = (a.x.max(b.x) + pad).ceil().clamp(0.0, max_x) as usize;
        let y0 = (a.y.min(b.y) - pad).floor().clamp(0.0, max_y) as usize;
        let y1 = (a.y.max(b.y) + pad).ceil().clamp(0.0, max_y) as usize;
        let v = b - a;
        let len_sq = v.length_sq();
        let feather = feather.clamp(0.0, 1.0);
        let mut changed = false;
        for y in y0..=y1 {
            let py = y as f32 + 0.5;
            let row_offset = y * self.width;
            for x in x0..=x1 {
                let px = x as f32 + 0.5;
                let ap = vec2(px - a.x, py - a.y);
                let t = if len_sq > 1e-8 {
                    (ap.dot(v) / len_sq).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let d = (ap - v * t).length() / r;
                if d >= 1.0 {
                    continue;
                }
                let cov = if feather <= 1e-4 {
                    1.0
                } else {
                    let u = ((d - (1.0 - feather)) / feather).clamp(0.0, 1.0);
                    1.0 - u * u * (3.0 - 2.0 * u)
                };
                let val = (cov * self.max_alpha).round() as u8;
                let slot = &mut self.alpha[row_offset + x];
                if val > *slot {
                    *slot = val;
                    changed = true;
                }
            }
        }
        if !changed {
            return;
        }
        let pw = x1 - x0 + 1;
        let ph = y1 - y0 + 1;
        let mut pixels = Vec::with_capacity(pw * ph);
        let [cr, cg, cb] = self.color;
        for y in y0..=y1 {
            let row = &self.alpha[y * self.width + x0..=y * self.width + x1];
            for &a in row {
                if a == 0 {
                    pixels.push(Color32::TRANSPARENT);
                } else {
                    let premul = |c: u8| ((u16::from(c) * u16::from(a) + 127) / 255) as u8;
                    pixels.push(Color32::from_rgba_premultiplied(
                        premul(cr),
                        premul(cg),
                        premul(cb),
                        a,
                    ));
                }
            }
        }
        self.texture.set_partial(
            [x0, y0],
            egui::ColorImage {
                size: [pw, ph],
                pixels,
            },
            egui::TextureOptions::LINEAR,
        );
    }

    pub(super) fn paint(&self, painter: &Painter) {
        painter.image(
            self.texture.id(),
            self.rect,
            Rect::from_min_max(Pos2::ZERO, egui::pos2(1.0, 1.0)),
            Color32::WHITE,
        );
    }
}

pub(super) fn brush(p: &Painter, c: Pos2, radius: f32, feather: f32, operation: Operation) {
    let outer = radius.max(3.5);
    let inner = outer * (1. - feather * 0.85).max(0.08);
    let color = if operation == Operation::Subtract {
        Color32::from_rgb(56, 189, 248)
    } else {
        WHITE
    };
    p.circle_stroke(c, outer, (1.9, SHADOW));
    p.circle_stroke(c, outer, (1.1, color));
    if inner >= 5. && inner < outer - 3.5 {
        let path = ellipse(c, vec2(inner, 0.), vec2(0., inner));
        p.extend(Shape::dashed_line(
            &path,
            (0.9, color.gamma_multiply(0.55)),
            3.5,
            2.5,
        ));
    }
    if outer >= 9. {
        let symbol = match operation {
            Operation::Add => "+",
            Operation::Subtract => "−",
            Operation::Intersect => "∩",
        };
        for (pos, fg) in [(c + vec2(0., 1.), SHADOW), (c, color)] {
            p.text(
                pos,
                Align2::CENTER_CENTER,
                symbol,
                FontId::proportional(10.),
                fg,
            );
        }
    } else {
        p.circle(c, 1.15, color, (0.8, SHADOW));
    }
}
