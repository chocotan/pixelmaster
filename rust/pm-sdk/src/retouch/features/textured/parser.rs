use super::super::occlusion::{hand_guard, GLASSES_SUPPORT};
use super::{CancellationToken, Context, Points, Similarity};
use anyhow::{ensure, Result};
use pm_ai::parser::TexturedParser;
use pm_render_contract::semantics::{FineSemantic, LocalToneSemantic as Sem};
use rayon::prelude::*;

/// A single byte of skin confidence can retain a negative delta under Apply127
/// truncation. Keep soft skin on the face but remove foreground occluders and
/// background detections, including faces printed on a stage backdrop.
pub(super) fn visible_skin(
    ctx: &Context,
    slot: usize,
    full: (u32, u32),
    [l, t, r, b]: [u32; 4],
    parsed: Option<Vec<u8>>,
    cancel: &CancellationToken,
) -> Result<Vec<u8>> {
    let owners = ctx.face_occluders([
        0,
        0,
        ctx.analysis.proxy_width as usize,
        ctx.analysis.proxy_height as usize,
    ]);
    let coverage = |p| ctx.face_occlusion_pixel(slot, &owners, p);
    let hands = hand_guard(ctx, slot, &|| cancel.check())?;
    let fp17 = parsed.is_some();
    let mut mask = parsed.unwrap_or_else(|| vec![255; 512 * 512]);
    let valid = mask
        .par_iter_mut()
        .enumerate()
        .map(|(i, a)| {
            // Inverse of the pixel-centered 512 → ROI resize in Apply.
            let px = l as f64 + ((i % 512) as f64 + 0.5) * (r - l) as f64 / 512.;
            let py = t as f64 + ((i / 512) as f64 + 0.5) * (b - t) as f64 / 512.;
            let point = ctx.semantic_point(
                px * ctx.canvas.0 as f64 / full.0 as f64 - 0.5,
                py * ctx.canvas.1 as f64 / full.1 as f64 - 0.5,
            );
            if !fp17 {
                *a = 255 - (point.mask(slot, Sem::FaceSkin.as_usize()) * 255.).round() as u8;
            }
            if *a == 255 {
                return false;
            }
            // Background is global (slot zero for a dense bank). Near a
            // foreground boundary it can still outweigh weak skin evidence
            // even when neither reaches a majority.
            let bg = point.mask(0, Sem::Background.as_usize());
            if bg >= 0.5
                || bg * 255. >= f32::from(255 - *a)
                || point.protection(slot) >= 0.5
                || point.fine_mask(slot, FineSemantic::EyeGlasses) > GLASSES_SUPPORT
                // hand_guard already requires a confident hand in this face
                // ROI. Preserve its thin fringe through both interpolations.
                || hands.as_ref().is_some_and(|f| point.face_occlusion(f, [0.; 2]) > 0.)
                || point.face_occlusion(&coverage, [0.; 2]) >= 0.5
            {
                *a = 255;
            }
            true
        })
        .reduce(|| false, |a, b| a || b);
    // A fully protected face is a no-op. An empty parser result is an error.
    ensure!(valid, "no Textured parser support");
    Ok(mask)
}

// The parser is centered above the landmark envelope, independently of the main network fit.
fn parsing_fit(points: &Points, y_sign: f64) -> Similarity {
    let eye = |offset: usize, c: usize| {
        [18, 19, 20, 21, 22, 23, 24, 25, 35, 27, 31]
            .into_iter()
            .map(|i| points[i + offset][c])
            .sum::<f32>()
            / 11.
    };
    let angle = (y_sign * (eye(18, 1) - eye(0, 1)) as f64).atan2((eye(18, 0) - eye(0, 0)) as f64);
    let (sin, cos) = angle.sin_cos();
    let bounds = |c: usize| {
        let lo = points.iter().map(|p| p[c]).fold(f32::INFINITY, f32::min);
        let hi = points
            .iter()
            .map(|p| p[c])
            .fold(f32::NEG_INFINITY, f32::max);
        (lo as f64, (hi - lo) as f64)
    };
    let ((x, w), (y, h)) = (bounds(0), bounds(1));
    let shift = (w + h) * 0.2;
    let (dx, dy) = (sin * shift, -cos * shift);
    let (cx, cy) = (x + (w + dx) * 0.5, y_sign * (y + h * 0.5) + dy * 0.5);
    let scale = 0.6 * 384. / (w + dx.abs()).max(h + dy.abs());
    let (a, b) = (cos * scale, -sin * scale);
    Similarity {
        a,
        b,
        y_sign,
        tx: 192. - a * cx + b * cy,
        ty: 192. - b * cx - a * cy,
    }
}

pub(super) fn protection(
    parser: &mut TexturedParser,
    points: &Points,
    y_sign: f64,
    full: (u32, u32),
    rect: [u32; 4],
    fetch: &mut impl FnMut([u32; 4]) -> Result<Vec<u8>>,
) -> Result<Vec<u8>> {
    let mat = parsing_fit(points, y_sign);
    let inv = mat.inverse();
    let half = 192. * (inv.a.abs() + inv.b.abs());
    let [cx, cy] = inv.project(192., 192.);
    let bounds = |mid: f64, n: u32| {
        (
            ((mid - half - 1.).floor() as u32).min(n),
            ((mid + half + 2.).ceil() as u32).min(n),
        )
    };
    let ((x, r), (y, b)) = (bounds(cx, full.0), bounds(cy, full.1));
    ensure!(r > x + 1 && b > y + 1, "empty Textured parser ROI");
    let src = fetch([x, y, r, b])?;
    let (w, h) = ((r - x) as usize, (b - y) as usize);
    ensure!(src.len() == w * h * 3, "Textured parser extent mismatch");
    let mut rgb = vec![[0f32; 3]; 384 * 384];
    for (i, p) in rgb.iter_mut().enumerate() {
        let (u, v) = ((i % 384) as f64 + 0.5, (i / 384) as f64 + 0.5);
        let [sx, sy] = inv.project(u, v);
        let sx = sx - 0.5 - x as f64;
        let sy = sy - 0.5 - y as f64;
        if sx < 0. || sy < 0. || sx >= (w - 1) as f64 || sy >= (h - 1) as f64 {
            continue;
        }
        let j = (sy as usize * w + sx as usize) * 3;
        let (fx, fy) = (sx.fract() as f32, sy.fract() as f32);
        for (q, weight) in [
            (j, (1. - fx) * (1. - fy)),
            (j + 3, fx * (1. - fy)),
            (j + w * 3, (1. - fx) * fy),
            (j + w * 3 + 3, fx * fy),
        ] {
            for c in 0..3 {
                p[c] += src[q + c] as f32 * weight;
            }
        }
    }
    let plane = parser.face_plane(&rgb)?;
    let [l, t, right, bottom] = rect;
    let mut mask = vec![255; 512 * 512];
    for (i, a) in mask.iter_mut().enumerate() {
        let x = l as f64 + (i % 512) as f64 * (right - l) as f64 / 512.;
        let y = t as f64 + (i / 512) as f64 * (bottom - t) as f64 / 512.;
        let [fx, fy] = mat
            .project(x, y)
            .map(|v| (v * 32.).round_ties_even() as i32);
        let (px, py, u, v) = (fx >> 5, fy >> 5, fx & 31, fy & 31);
        let sample = |x: i32, y: i32| {
            if (0..384).contains(&x) && (0..384).contains(&y) {
                plane[(y * 384 + x) as usize] as i32
            } else {
                0
            }
        };
        let sum = (sample(px, py) * (32 - u) + sample(px + 1, py) * u) * (32 - v)
            + (sample(px, py + 1) * (32 - u) + sample(px + 1, py + 1) * u) * v;
        *a = !(((sum + 512) >> 10) as u8);
    }
    Ok(mask)
}
