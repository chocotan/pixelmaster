use super::{Geometry, Handle, Operation, Tool, View};
use crate::{icons, style::ACCENT};
use egui::{vec2, Color32, Painter, Pos2, Rect, Shape, Vec2};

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

fn near_segment(point: Pos2, start: Pos2, end: Pos2) -> f32 {
    let edge = end - start;
    let t = ((point - start).dot(edge) / edge.length_sq().max(1e-8)).clamp(0., 1.);
    point.distance(start + edge * t)
}

fn point(p: &Painter, c: Pos2, selected: bool) {
    p.circle(
        c,
        if selected { 6.5 } else { 4. },
        if selected { ACCENT } else { SHADOW },
        (1.5, WHITE),
    );
}

pub(super) fn handles(
    p: &Painter,
    view: &View,
    geometry: &Geometry,
    hover: Option<Pos2>,
    selected: bool,
    tool: Tool,
) -> Option<Handle> {
    let near = |pos: Pos2, radius: f32| hover.is_some_and(|h| h.distance(pos) <= radius);
    let color = if selected { ACCENT } else { DASH };
    match *geometry {
        Geometry::Linear {
            start,
            end,
            feather,
            ..
        } => {
            let (a, b) = (view.display(start)?, view.display(end)?);
            let mid = a.lerp(b, 0.5);
            if selected && feather > 0.02 {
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
            p.line_segment([a, b], (1.6, color));
            point(p, mid, selected);
            if selected {
                point(p, a, true);
                point(p, b, true);
                let flip = mid + vec2(22., -22.);
                p.circle(flip, 11., SHADOW, (1.2, WHITE));
                icons::paint(
                    p,
                    Rect::from_center_size(flip, Vec2::splat(14.)),
                    "arrow-left-right",
                    WHITE,
                );
                if near(flip, 13.) {
                    return Some(Handle::Flip);
                }
                if near(a, 13.) {
                    return Some(Handle::Start);
                }
                if near(b, 13.) {
                    return Some(Handle::End);
                }
            }
            if near(mid, 13.) || hover.is_some_and(|h| near_segment(h, a, b) <= 8.) {
                return Some(Handle::Mid);
            }
        }
        Geometry::Radial { .. } | Geometry::RotatedRadial { .. } => {
            let radial = super::radial::Radial::new(view, geometry)?;
            let c = view.display(radial.center)?;
            let x = view.display(radial.point(Vec2::X))? - c;
            let y = view.display(radial.point(Vec2::Y))? - c;
            let mid = radial.middle();
            let line = ellipse(c, x * mid, y * mid);
            let distance = |points: &[Pos2]| {
                hover.map_or(f32::INFINITY, |h| {
                    points
                        .windows(2)
                        .map(|s| near_segment(h, s[0], s[1]))
                        .fold(f32::INFINITY, f32::min)
                })
            };
            let mut closest = (distance(&line), Handle::Scale);
            p.add(Shape::line(line.clone(), (3., SHADOW)));
            p.add(Shape::line(line, (1.6, color)));
            let mut hit = None;
            if selected {
                // Opposite diagonals keep both feather controls accessible even
                // when the two boundaries coincide. The axes belong to resize.
                for (outer, scale) in [(true, 1.), (false, 1. - radial.feather)] {
                    if radial.feather > 0.02 && scale > 0. {
                        let ring = ellipse(c, x * scale, y * scale);
                        let d = distance(&ring);
                        if d < closest.0 {
                            closest = (d, Handle::Feather { outer });
                        }
                        p.extend(Shape::dashed_line(&ring, (1.2, DASH), 5., 4.));
                    }
                    let axis = if outer { x - y } else { x + y } * std::f32::consts::FRAC_1_SQRT_2;
                    for dir in [axis, -axis] {
                        let edge = c + dir * scale;
                        // A fully feathered inner ring collapses to the center.
                        let knob = if edge.distance(c) < 17. {
                            let offset = c + dir.normalized() * 17.;
                            p.line_segment([edge, offset], (1., DASH));
                            offset
                        } else {
                            edge
                        };
                        let hovered = near(knob, 8.);
                        let dx = vec2(5., 0.);
                        let dy = vec2(0., 5.);
                        p.add(Shape::convex_polygon(
                            vec![knob - dy, knob + dx, knob + dy, knob - dx],
                            if hovered { ACCENT } else { SHADOW },
                            (1.5, WHITE),
                        ));
                        if hovered {
                            hit = Some(Handle::Feather { outer });
                        }
                    }
                }
            }
            point(p, c, selected);
            if selected {
                for (axis, vector) in [x, y].into_iter().enumerate() {
                    for end in [c - vector * mid, c + vector * mid] {
                        p.circle(end, 5., WHITE, (1.5, ACCENT));
                        if near(end, 8.) {
                            hit = Some(Handle::Radius(axis));
                        }
                    }
                }
                // Put the rotation knob on a visible side even when an ellipse touches the edge.
                let clip = p.clip_rect().intersect(view.rect).shrink(11.);
                for axis in [-y, y, x, -x] {
                    let end = c + axis;
                    let knob = end + axis.normalized() * 26.;
                    if !clip.contains(knob) {
                        continue;
                    }
                    p.line_segment([end, knob], (2.5, SHADOW));
                    p.line_segment([end, knob], (1., WHITE));
                    p.circle(knob, 10., ACCENT, (1.3, WHITE));
                    icons::paint(
                        p,
                        Rect::from_center_size(knob, Vec2::splat(13.)),
                        "rotate-cw",
                        WHITE,
                    );
                    if near(knob, 12.) {
                        hit = Some(Handle::Rotate);
                    }
                    break;
                }
            }
            if near(c, 8.) {
                return Some(Handle::Center);
            }
            if hit.is_some() {
                return hit;
            }
            if closest.0 <= 5.5 {
                return Some(closest.1);
            }
            if matches!(tool, Tool::None | Tool::Radial) {
                let q = hover? - c;
                let det = x.x * y.y - x.y * y.x;
                if (q.x * y.y - q.y * y.x).hypot(x.x * q.y - x.y * q.x) < det.abs() {
                    return Some(Handle::Interior);
                }
            }
        }
        Geometry::Brush {
            ref points, radius, ..
        } => {
            // Keep painted strokes out of the way of the next dab. In selection mode
            // use the actual source-space capsule, including single-point strokes.
            if selected {
                if let Some(pos) = points.first().and_then(|&xy| view.display(xy)) {
                    point(p, pos, true);
                }
            }
            if tool == Tool::None {
                let size = vec2(view.source.width as f32, view.source.height as f32);
                let px = |xy: [f32; 2]| (Vec2::from(xy) * size).to_pos2();
                let cursor = px(view.source(hover?).ok()?);
                let radius = radius * size.min_elem();
                let mut previous = px(*points.first()?);
                for &xy in points {
                    let next = px(xy);
                    if near_segment(cursor, previous, next) <= radius {
                        return Some(Handle::Stroke);
                    }
                    previous = next;
                }
            }
        }
        _ => {}
    }
    None
}

pub(super) fn snap_direction(a: Pos2, b: Pos2) -> Pos2 {
    let d = b - a;
    let len = d.length();
    if len <= 1e-3 {
        return b;
    }
    let step = 15.0_f32.to_radians();
    let angle = (d.y.atan2(d.x) / step).round() * step;
    let (sin, cos) = angle.sin_cos();
    a + vec2(cos, sin) * len
}

pub(super) fn draft(p: &Painter, tool: Tool, a: Pos2, b: Pos2, shift: bool) {
    match tool {
        Tool::Linear => {
            let b = if shift { snap_direction(a, b) } else { b };
            p.line_segment([a, b], (3., SHADOW));
            p.extend(Shape::dashed_line(&[a, b], (1.8, WHITE), 6., 4.));
            p.circle(a, 6.5, ACCENT, (1.4, WHITE));
            p.circle(b, 6.5, WHITE, (1.4, SHADOW));
        }
        Tool::Radial => {
            let delta = b - a;
            let r = if shift || delta.x.abs() < 4. || delta.y.abs() < 4. {
                Vec2::splat(delta.length().max(13.))
            } else {
                delta.abs().max(Vec2::splat(13.))
            };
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

pub(super) use crate::stroke_preview::LiveStroke;

impl LiveStroke {
    pub(super) fn new(
        ctx: &egui::Context,
        rect: Rect,
        operation: Operation,
        start: Pos2,
        radius: f32,
        feather: f32,
        density: f32,
    ) -> Self {
        let density_scale = 0.25 + 0.75 * density.clamp(0.0, 1.0);
        let (color, max_alpha) = if operation == Operation::Subtract {
            ([56, 148, 255], 140.0 * density_scale)
        } else {
            ([ACCENT.r(), ACCENT.g(), ACCENT.b()], 148.0 * density_scale)
        };
        Self::tinted(ctx, rect, start, radius, feather, color, max_alpha)
    }
}

pub(super) fn brush(p: &Painter, c: Pos2, radius: f32, feather: f32, operation: Operation) {
    let color = if operation == Operation::Subtract {
        Color32::from_rgb(56, 189, 248)
    } else {
        WHITE
    };
    let symbol = match operation {
        Operation::Add => "+",
        Operation::Subtract => "−",
        Operation::Intersect => "∩",
    };
    crate::stroke_preview::paint_brush_cursor(p, c, radius, feather, color, Some(symbol));
}
