//! A bounded screen-space coverage mask for one uninterrupted pointer stroke,
//! plus shared brush cursor and adaptive `[` / `]` sizing helpers.
use egui::{vec2, Align2, Color32, FontId, Painter, Pos2, Rect, Shape};

const CURSOR_SHADOW: Color32 = Color32::from_black_alpha(166);

/// Adaptive logarithmic-feel brush size step for `[` / `]` keyboard shortcuts.
pub(crate) fn step_brush_size(size: f32, delta: f32, min: f32, max: f32) -> f32 {
    let step = if size <= 16.0 {
        2.0
    } else if size <= 48.0 {
        4.0
    } else if size <= 96.0 {
        8.0
    } else {
        12.0
    };
    (size + step * delta).clamp(min, max)
}

fn circle_points(c: Pos2, r: f32) -> Vec<Pos2> {
    let n = (r * 1.1).clamp(32.0, 192.0) as usize;
    (0..=n)
        .map(|i| {
            let (sin, cos) = (i as f32 * std::f32::consts::TAU / n as f32).sin_cos();
            c + vec2(r * cos, r * sin)
        })
        .collect()
}

/// High-contrast dual-ring brush cursor with shader-aligned dashed inner feather ring
/// (`1.0 - feather`) and optional center mode glyph (`+`, `−`, `∩`).
pub(crate) fn paint_brush_cursor(
    p: &Painter,
    c: Pos2,
    radius: f32,
    feather: f32,
    color: Color32,
    symbol: Option<&str>,
) {
    let outer = radius.max(3.5);
    let inner = outer * (1.0 - feather.clamp(0.0, 1.0)).max(0.08);
    p.circle_stroke(c, outer, (1.9, CURSOR_SHADOW));
    p.circle_stroke(c, outer, (1.1, color));
    if inner >= 4.5 && inner < outer - 3.0 {
        let path = circle_points(c, inner);
        p.extend(Shape::dashed_line(
            &path,
            (0.9, color.gamma_multiply(0.58)),
            3.5,
            2.5,
        ));
    }
    if let Some(sym) = symbol.filter(|_| outer >= 9.0) {
        for (pos, fg) in [(c + vec2(0.0, 1.0), CURSOR_SHADOW), (c, color)] {
            p.text(
                pos,
                Align2::CENTER_CENTER,
                sym,
                FontId::proportional(10.0),
                fg,
            );
        }
    } else {
        p.circle(c, 1.15, color, (0.8, CURSOR_SHADOW));
    }
}

pub(crate) struct LiveStroke {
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
    pub(crate) fn tinted(
        ctx: &egui::Context,
        rect: Rect,
        start: Pos2,
        radius: f32,
        feather: f32,
        color: [u8; 3],
        max_alpha: f32,
    ) -> Self {
        let scale = (768.0 / rect.size().max_elem().max(1.0)).min(1.0);
        let width = (rect.width() * scale).ceil().max(1.0) as usize;
        let height = (rect.height() * scale).ceil().max(1.0) as usize;
        let texture = ctx.load_texture(
            "brush-live-stroke",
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
    pub(crate) fn stamp_segment(&mut self, a: Pos2, b: Pos2, radius: f32, feather: f32) {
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

    pub(crate) fn paint(&self, painter: &Painter) {
        painter.image(
            self.texture.id(),
            self.rect,
            Rect::from_min_max(Pos2::ZERO, egui::pos2(1.0, 1.0)),
            Color32::WHITE,
        );
    }
}
