//! Check the native quarter lattice before and after the final 3D/body map.
use super::compose_layer;
use crate::geometry::edt_sq_2d;
use anyhow::{ensure, Result};
use image::{GrayImage, Luma};

// Keep the existing draw margins above the public audit floors (0.20/0.30).
const MIN_CORNER: f32 = 0.21;
pub(super) const MIN_CENTER: f32 = 0.31;

pub(super) fn accepts_after(before: &[f32], after: Option<&[f32]>, [w, h]: [u32; 2]) -> bool {
    let Some(after) = after else { return true };
    let mut combined = after.to_vec();
    compose_layer(before, &mut combined, w, h);
    field_passes_margin(&combined, w as usize, h as usize)
}

pub(super) fn field_passes_margin(xy: &[f32], w: usize, h: usize) -> bool {
    inspect(xy, w, h, |_, _| false)
}

// A false visitor result stops at the first failure on the normal path.
// Only a failed mixed edit needs the complete set of affected cells.
fn inspect(xy: &[f32], w: usize, h: usize, mut visit: impl FnMut(usize, usize) -> bool) -> bool {
    let mut safe = true;
    let diff = |a: usize, b: usize, k: f32| {
        [
            (xy[b * 2] - xy[a * 2]) * k,
            (xy[b * 2 + 1] - xy[a * 2 + 1]) * k,
        ]
    };
    let det = |dx: [f32; 2], dy: [f32; 2]| (1.0 + dx[0]) * (1.0 + dy[1]) - dx[1] * dy[0];
    for y in 0..h {
        for x in 0..w {
            let i = y * w + x;
            let mut invalid = |d: f32, threshold: f32| {
                if d.is_finite() && d >= threshold {
                    return false;
                }
                safe = false;
                !visit(x, y)
            };
            if x > 0 && x + 1 < w && y > 0 && y + 1 < h {
                let d = det(
                    diff(i - 1, i + 1, w as f32 * 0.5),
                    diff(i - w, i + w, h as f32 * 0.5),
                );
                if invalid(d, MIN_CENTER) {
                    return false;
                }
            }
            if x + 1 < w && (y == 0 || y + 1 == h) {
                let d = 1.0 + diff(i, i + 1, w as f32)[0];
                if invalid(d, MIN_CORNER) {
                    return false;
                }
            }
            if y + 1 < h && (x == 0 || x + 1 == w) {
                let d = 1.0 + diff(i, i + w, h as f32)[1];
                if invalid(d, MIN_CORNER) {
                    return false;
                }
            }
            if x + 1 < w && y + 1 < h {
                let dx = diff(i, i + 1, w as f32);
                let dy = diff(i, i + w, h as f32);
                let ex = diff(i + w, i + w + 1, w as f32);
                let ey = diff(i + 1, i + w + 1, h as f32);
                for d in [det(dx, dy), det(dx, ey), det(ex, dy), det(ex, ey)] {
                    if invalid(d, MIN_CORNER) {
                        return false;
                    }
                }
            }
        }
    }
    safe
}

/// Project one determinant onto the allowed side of its margin. Each
/// vertex is allowed to move only towards its reference along the FaceLift
/// increment, so stationary strands and the accepted 222 motion stay fixed.
fn project_stencil(
    base: &[f32],
    field: &mut [f32],
    [w, h]: [f32; 2],
    indices: [usize; 4],
    center: bool,
) -> bool {
    let step = if center { 0.5 } else { 1. };
    let edge = |a: usize, b: usize| {
        [
            (field[2 * b] - field[2 * a]) * w * step,
            (field[2 * b + 1] - field[2 * a + 1]) * h * step,
        ]
    };
    let [left, right, top, bottom] = indices;
    let [dx, ay] = edge(left, right);
    let [bx, dy] = edge(top, bottom);
    let (ax, by) = (1. + dx, 1. + dy);
    let determinant = ax * by - ay * bx;
    let minimum = if center { MIN_CENTER } else { MIN_CORNER };
    if determinant >= minimum {
        return false;
    }
    // The horizontal and vertical stencils share one vertex at a corner.
    // Accumulate its gradient before clipping or taking its squared norm.
    let mut gain = [0.0_f32; 4];
    let gradient = [[-by, bx], [by, -bx], [ay, -ax], [-ay, ax]];
    for (j, [gx, gy]) in gradient.into_iter().enumerate() {
        let k = indices[j] * 2;
        let pos = (0..j).find(|&i| indices[i] == indices[j]).unwrap_or(j);
        gain[pos] += step * ((base[k] - field[k]) * w * gx + (base[k + 1] - field[k + 1]) * h * gy);
    }
    let norm = gain.iter().map(|&g| g.max(0.).powi(2)).sum::<f32>();
    if norm <= 0. {
        return false;
    }
    // Same raster-rounding reserve as the legacy post-layer projector.
    let correction = (minimum + 0.004 - determinant) / norm;
    for (&i, g) in indices.iter().zip(gain) {
        if g > 0. {
            let t = (correction * g).min(1.);
            for k in [2 * i, 2 * i + 1] {
                field[k] += t * (base[k] - field[k]);
            }
        }
    }
    true
}

fn project_conflicts(base: &[f32], field: &mut [f32], [w, h]: [u32; 2]) {
    let size = [w as f32, h as f32];
    let (w, h) = (w as usize, h as usize);
    let mut cells = Vec::new();
    inspect(field, w, h, |x, y| {
        let i = y * w + x;
        if cells.last() != Some(&i) {
            cells.push(i);
        }
        true
    });
    if cells.is_empty() {
        return;
    }
    let mut seen = vec![0u8; w * h];
    let mut next = Vec::new();
    // Only cells sharing a moved vertex can acquire a new violation.
    for pass in 1..=96u8 {
        for &i in &cells {
            let (x, y) = (i % w, i / w);
            let mut changed = false;
            if x > 0 && x + 1 < w && y > 0 && y + 1 < h {
                changed |= project_stencil(base, field, size, [i - 1, i + 1, i - w, i + w], true);
            }
            if x + 1 < w && y + 1 < h {
                for row in [i, i + w] {
                    for col in [i, i + 1] {
                        changed |=
                            project_stencil(base, field, size, [row, row + 1, col, col + w], false);
                    }
                }
            }
            if !changed {
                continue;
            }
            for ny in y.saturating_sub(2)..=(y + 2).min(h - 1) {
                for nx in x.saturating_sub(2)..=(x + 2).min(w - 1) {
                    let key = ny * w + nx;
                    if seen[key] != pass {
                        seen[key] = pass;
                        next.push(key);
                    }
                }
            }
        }
        if next.is_empty() {
            break;
        }
        std::mem::swap(&mut cells, &mut next);
        next.clear();
    }
}

/// Only contract the new contribution near failed cells. If an after-layer
/// cell fails, its source footprint addresses the pre-layer, not the output.
fn taper_conflicts(base: &[f32], requested: &mut [f32], after: Option<&[f32]>, [w, h]: [u32; 2]) {
    let mut bad = GrayImage::new(w, h);
    let mut mark = |field: &[f32], map: Option<&[f32]>| {
        inspect(field, w as usize, h as usize, |x, y| {
            // Union of the central-difference and four corner stencils.
            for j in y.saturating_sub(1)..=(y + 1).min(h as usize - 1) {
                for i in x.saturating_sub(1)..=(x + 1).min(w as usize - 1) {
                    let at = 2 * (j * w as usize + i);
                    let (mut u, mut v) = (i as f32, j as f32);
                    if let Some(map) = map {
                        u += map[at] * w as f32;
                        v += map[at + 1] * h as f32;
                    }
                    bad.put_pixel(
                        (u.round() as u32).min(w - 1),
                        (v.round() as u32).min(h - 1),
                        Luma([255]),
                    );
                }
            }
            true
        });
    };
    mark(requested, None);
    if let Some(after) = after {
        let mut combined = after.to_vec();
        compose_layer(requested, &mut combined, w, h);
        mark(&combined, Some(after));
    }
    let slope = (1. - MIN_CENTER) * std::f32::consts::FRAC_1_SQRT_2;
    for ((d, a), d2) in requested
        .chunks_exact_mut(2)
        .zip(base.chunks_exact(2))
        .zip(edt_sq_2d(&bad))
    {
        if d == a {
            continue;
        }
        let length = ((d[0] - a[0]) * w as f32).hypot((d[1] - a[1]) * h as f32);
        // Reserve the entire bilinear footprint around a marked source.
        let cap = (d2.sqrt() - std::f32::consts::SQRT_2).max(0.) * slope;
        if length > cap {
            let keep = cap / length;
            d[0] = a[0] + (d[0] - a[0]) * keep;
            d[1] = a[1] + (d[1] - a[1]) * keep;
        }
    }
}

pub(super) fn accept_lift(
    base: Vec<f32>,
    mut requested: Vec<f32>,
    after: Option<&[f32]>,
    size: [u32; 2],
) -> Result<Vec<f32>> {
    let [w, h] = size;
    let safe = |field: &[f32]| {
        field_passes_margin(field, w as usize, h as usize) && accepts_after(field, after, size)
    };
    if safe(&requested) {
        return Ok(requested);
    }
    ensure!(safe(&base), "HeadNarrow: unsafe reference before FaceLift");
    project_conflicts(&base, &mut requested, size);
    if safe(&requested) {
        return Ok(requested);
    }
    // Prefer preserving the unobstructed side over weakening the entire jaw.
    for _ in 0..2 {
        taper_conflicts(&base, &mut requested, after, size);
        project_conflicts(&base, &mut requested, size);
        if safe(&requested) {
            return Ok(requested);
        }
    }
    let mut trial = base.clone();
    for strength in [0.75, 0.50, 0.25] {
        for ((v, &a), &b) in trial.iter_mut().zip(&base).zip(&requested) {
            *v = a + strength * (b - a);
        }
        if safe(&trial) {
            eprintln!("[pm-ai] HeadNarrow: constrained FaceLift contribution to {strength}");
            return Ok(trial);
        }
    }
    eprintln!("[pm-ai] HeadNarrow: unsafe FaceLift increment, retained other controls");
    Ok(base)
}
