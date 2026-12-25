use super::Mode;
use crate::style::ACCENT;
use egui::{
    self, epaint::Vertex, lerp, pos2, vec2, Color32, Mesh, Painter, Pos2, Rect, Shape, Stroke, Vec2,
};
use pm_sdk::liquify::LiquifyState;
use std::f32::consts::TAU;

pub(super) const SOURCE: Color32 = Color32::from_rgb(56, 217, 245);

fn sample_displacement(liquify: &LiquifyState, uv: Vec2) -> Vec2 {
    if !liquify.is_active() {
        return Vec2::ZERO;
    }
    let (w, h) = liquify.field_dimensions();
    let (w, h) = (w as usize, h as usize);
    let (dx, dy) = liquify.displacement_planes();
    if w == 0 || h == 0 || dx.len() != w * h || dy.len() != w * h {
        return Vec2::ZERO;
    }
    let size = vec2(w as f32, h as f32);
    let xy = (uv * size - Vec2::splat(0.5)).clamp(Vec2::ZERO, size - Vec2::splat(1.0));
    let (x, y) = (xy.x as usize, xy.y as usize);
    let right = (x + 1).min(w - 1);
    let read = |i: usize| vec2(dx[i], dy[i]);
    let row = |j: usize| lerp(read(j * w + x)..=read(j * w + right), xy.x.fract());
    lerp(row(y)..=row((y + 1).min(h - 1)), xy.y.fract())
}

pub(super) fn mesh(painter: &Painter, rect: Rect, liquify: &LiquifyState) {
    let cols = 28;
    let rows = (cols as f32 * rect.height() / rect.width())
        .round()
        .clamp(12., 512.) as usize;
    let mut prev = vec![(Pos2::ZERO, 0.0_f32); cols + 1];
    for row in 0..=rows {
        let mut left = None;
        for (col, above) in prev.iter_mut().enumerate() {
            let uv = vec2(col as f32 / cols as f32, row as f32 / rows as f32);
            let delta = sample_displacement(liquify, uv);
            let point = rect.lerp_inside(uv - delta);
            let length = delta.length();
            for (other, amount) in left.into_iter().chain((row > 0).then_some(*above)) {
                let displacement = length.max(amount);
                let color = if displacement > 0.003 {
                    ACCENT.gamma_multiply((0.32 + displacement * 18.).min(0.85))
                } else {
                    SOURCE.gamma_multiply(0.28)
                };
                painter.line_segment([point, other], (1.15, color));
            }
            *above = (point, length);
            left = Some(*above);
        }
    }
}

/// Reuse the overview or zoom tile just submitted by Canvas::show. No pixel readback.
pub(super) fn preview(
    painter: &Painter,
    image: Rect,
    dest: Pos2,
    source: Pos2,
    radius: f32,
    hardness: f32,
    opacity: f32,
) {
    let sample = Rect::from_center_size(source, Vec2::splat(2. * radius)).intersect(image);
    let Some((texture, bounds)) = painter.ctx().graphics(|layers| {
        let list = layers.get(painter.layer_id())?;
        list.all_entries()
            .filter_map(|entry| {
                let Shape::Mesh(quad) = &entry.shape else {
                    return None;
                };
                if quad.vertices.len() != 4
                    || quad.vertices[0].uv != Pos2::ZERO
                    || quad.vertices[3].uv != pos2(1., 1.)
                {
                    return None;
                }
                let bounds = Rect::from_min_max(quad.vertices[0].pos, quad.vertices[3].pos);
                (entry.clip_rect.intersects(painter.clip_rect())
                    && image.expand(1.).contains_rect(bounds)
                    && bounds.expand(0.01).contains_rect(sample))
                .then_some((quad.texture_id, bounds))
            })
            .last()
    }) else {
        return;
    };
    let mut mesh = Mesh::with_texture(texture);
    let color = Color32::from_white_alpha((255. * opacity).round() as u8);
    let vertex = |offset: Vec2, color| Vertex {
        pos: dest + offset,
        uv: ((source + offset - bounds.min) / bounds.size()).to_pos2(),
        color,
    };
    mesh.vertices.push(vertex(Vec2::ZERO, color));
    let segments = (radius * 2.).ceil().clamp(24., 96.) as u32;
    let inner = 0.15 + 0.85 * hardness;
    for i in 0..segments {
        let d = Vec2::angled(TAU * i as f32 / segments as f32) * radius;
        mesh.vertices.push(vertex(d * inner, color));
        mesh.vertices.push(vertex(d, Color32::TRANSPARENT));
        let a = 1 + 2 * i;
        let b = 1 + 2 * ((i + 1) % segments);
        mesh.add_triangle(0, a, b);
        mesh.add_triangle(a, a + 1, b);
        mesh.add_triangle(b, a + 1, b + 1);
    }
    painter
        .with_clip_rect(sample.translate(dest - source))
        .add(mesh);
}

fn dashed_ring(painter: &Painter, at: Pos2, r: f32, stroke: Stroke, dash: f32) {
    let n = (r * 2.).ceil().clamp(24., 512.) as usize;
    let points: Vec<_> = (0..=n)
        .map(|i| at + Vec2::angled(TAU * i as f32 / n as f32) * r)
        .collect();
    painter.extend(Shape::dashed_line(&points, stroke, dash, 2.5));
}

fn cross(painter: &Painter, at: Pos2, len: f32, color: Color32) {
    for arm in [vec2(len, 0.), vec2(0., len)] {
        painter.line_segment([at - arm, at + arm], (1.8, Color32::from_black_alpha(184)));
        painter.line_segment([at - arm, at + arm], (1., color));
    }
}

pub(super) fn guide(painter: &Painter, from: Pos2, to: Pos2, radius: f32) {
    painter.extend(Shape::dashed_line(
        &[from, to],
        Stroke::new(1_f32, SOURCE.gamma_multiply(0.7)),
        4.,
        3.5,
    ));
    painter.circle_stroke(from, radius, (1.8, Color32::from_black_alpha(148)));
    dashed_ring(painter, from, radius, Stroke::new(1.05_f32, SOURCE), 4.);
    cross(painter, from, 3.8, SOURCE);
}

pub(super) fn cursor(
    painter: &Painter,
    at: Pos2,
    radius: f32,
    inner: f32,
    color: Color32,
    mode: Option<Mode>,
    alt: bool,
    picking: bool,
) {
    painter.circle_stroke(at, radius, (1.9, Color32::from_black_alpha(166)));
    painter.circle_stroke(at, radius, (1.1, color));
    if inner >= 5. && inner < radius - 3.5 {
        dashed_ring(
            painter,
            at,
            inner,
            Stroke::new(0.9_f32, color.gamma_multiply(0.55)),
            3.5,
        );
    }
    if picking || radius >= 9. {
        let len = if picking {
            (radius * 0.28).clamp(4.0, 6.0)
        } else {
            (radius * 0.22).clamp(2.5, 4.5)
        };
        cross(painter, at, len, color);
    } else {
        painter.circle(at, 1.15, color, (0.8, Color32::from_black_alpha(191)));
    }
    if radius >= 16. {
        let glyph = match mode {
            Some(Mode::Bloat) => "+",
            Some(Mode::Pucker) => "−",
            Some(Mode::PushLeft) => {
                if alt {
                    "→"
                } else {
                    "←"
                }
            }
            Some(Mode::Twirl) => {
                if alt {
                    "↺"
                } else {
                    "↻"
                }
            }
            Some(Mode::Smooth) => "≈",
            _ => return,
        };
        painter.text(
            at + vec2(0.72, -0.72) * radius,
            egui::Align2::CENTER_CENTER,
            glyph,
            egui::FontId::proportional(10.5),
            color,
        );
    }
}
