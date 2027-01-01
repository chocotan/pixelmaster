//! Post-relaxation bilinear cell-corner fold and hard convergence guard.

use super::metrics::{
    cell_has_corner_fold, is_interior_central_bad, CORNER_DAMP_FACTOR, CORNER_DAMP_START_PASS,
    CORNER_MAX_PASSES, GLOBAL_ATTEN_FACTOR, GLOBAL_ATTEN_MAX_STEPS, PAR_CELL_THRESHOLD,
};
use rayon::prelude::*;

#[derive(Clone, Copy)]
struct CornerGrid {
    w: usize,
    h: usize,
    inv_sx: f32,
    inv_sy: f32,
    inv_2sx: f32,
    inv_2sy: f32,
}

impl CornerGrid {
    #[inline]
    fn cell_is_bad(self, buf: &[f32], x: usize, y: usize) -> bool {
        cell_has_corner_fold(buf, self.w, x, y, self.inv_sx, self.inv_sy)
            || is_interior_central_bad(buf, self.w, self.h, x, y, self.inv_2sx, self.inv_2sy)
    }

    fn collect_initial_bad_cells(self, xy: &[f32]) -> Vec<(usize, usize)> {
        if (self.w - 1) * (self.h - 1) >= PAR_CELL_THRESHOLD {
            (0..(self.h - 1))
                .into_par_iter()
                .with_min_len(32)
                .fold(Vec::new, |mut local, y| {
                    for x in 0..(self.w - 1) {
                        if self.cell_is_bad(xy, x, y) {
                            local.push((x, y));
                        }
                    }
                    local
                })
                .reduce(Vec::new, |mut a, b| {
                    a.extend(b);
                    a
                })
        } else {
            let mut local = Vec::new();
            for y in 0..(self.h - 1) {
                for x in 0..(self.w - 1) {
                    if self.cell_is_bad(xy, x, y) {
                        local.push((x, y));
                    }
                }
            }
            local
        }
    }

    fn grid_has_any_bad(self, buf: &[f32]) -> bool {
        if buf.iter().any(|v| !v.is_finite()) {
            return true;
        }
        for y in 0..(self.h - 1) {
            for x in 0..(self.w - 1) {
                if self.cell_is_bad(buf, x, y) {
                    return true;
                }
            }
        }
        false
    }
}

/// Post-relaxation bilinear cell-corner fold and convergence guard:
/// Checks all 4 corners of every grid cell `(0..w-1, 0..h-1)` (catching edge folds and
/// checkerboard oscillations like `[0, 1.2, 0, 1.2]` invisible to central differences) as well as
/// any interior cells whose central Jacobian failed to converge after 40 harmonic passes.
/// Locally attenuates only folding cell neighborhoods until the entire field is fold-free.
pub(in crate::warp::dense) fn enforce_corner_fold_and_convergence_guard(
    xy: &mut [f32],
    w: usize,
    h: usize,
    step_x: f32,
    step_y: f32,
) {
    enforce_corner_fold_and_convergence_guard_with_pin(xy, w, h, step_x, step_y, None);
}

pub(in crate::warp::dense) fn enforce_corner_fold_and_convergence_guard_with_pin(
    xy: &mut [f32],
    w: usize,
    h: usize,
    step_x: f32,
    step_y: f32,
    pin_mask: Option<&[u8]>,
) {
    enforce_corner_guard_for_lift(xy, w, h, step_x, step_y, pin_mask, None);
}

/// When the field already includes other edits, pinned samples can have
/// nonzero displacement. Back off towards the validated no-lift field.
pub(in crate::warp::dense) fn enforce_corner_guard_for_lift(
    xy: &mut [f32],
    w: usize,
    h: usize,
    step_x: f32,
    step_y: f32,
    pin_mask: Option<&[u8]>,
    reference: Option<&[f32]>,
) {
    if w < 2 || h < 2 || xy.len() < w * h * 2 {
        return;
    }
    let pin = pin_mask.filter(|m| m.len() == w * h);
    debug_assert!(reference.is_none_or(|base| base.len() == xy.len()));
    let inv_sx = 1.0 / step_x.max(1e-3);
    let inv_sy = 1.0 / step_y.max(1e-3);
    let grid = CornerGrid {
        w,
        h,
        inv_sx,
        inv_sy,
        inv_2sx: 0.5 * inv_sx,
        inv_2sy: 0.5 * inv_sy,
    };

    let mut bad_cells = grid.collect_initial_bad_cells(xy);
    if bad_cells.is_empty() {
        return;
    }

    // Smooth harmonic 3×3 relaxation (+ slight damping on surviving cells) obeys the discrete
    // maximum principle so it eliminates checkerboard & border folds without ever introducing
    // step-discontinuity cliffs at neighborhood boundaries.
    let mut snap = xy.to_vec();
    let mut mark = vec![0u32; w * h];
    let mut epoch = 0u32;
    let mut active_pts: Vec<(usize, usize)> = Vec::new();
    for pass in 0..CORNER_MAX_PASSES {
        epoch += 1;
        active_pts.clear();
        for &(cx, cy) in &bad_cells {
            for dy in -2isize..=3 {
                let ny = (cy as isize + dy).clamp(0, h as isize - 1) as usize;
                let row = ny * w;
                for dx in -2isize..=3 {
                    let nx = (cx as isize + dx).clamp(0, w as isize - 1) as usize;
                    let m_idx = row + nx;
                    if mark[m_idx] != epoch {
                        mark[m_idx] = epoch;
                        active_pts.push((nx, ny));
                    }
                }
            }
        }
        if active_pts.is_empty() {
            break;
        }
        // Snapshot the expanded 1-ring of active points before writing.
        for &(px, py) in &active_pts {
            let (y0, y1) = (py.saturating_sub(1), (py + 1).min(h - 1));
            let (x0, x1) = (px.saturating_sub(1), (px + 1).min(w - 1));
            for y in y0..=y1 {
                let off0 = (y * w + x0) * 2;
                let off1 = (y * w + x1 + 1) * 2;
                snap[off0..off1].copy_from_slice(&xy[off0..off1]);
            }
        }
        let damp = if pass >= CORNER_DAMP_START_PASS {
            CORNER_DAMP_FACTOR
        } else {
            1.0f32
        };
        for &(px, py) in &active_pts {
            if pin.is_some_and(|m| m[py * w + px] != 0) {
                continue;
            }
            let (mut sx, mut sy, mut cnt) = (0.0f32, 0.0f32, 0.0f32);
            for dy in -1isize..=1 {
                let ny = (py as isize + dy).clamp(0, h as isize - 1) as usize;
                let row = ny * w;
                for dx in -1isize..=1 {
                    let nx = (px as isize + dx).clamp(0, w as isize - 1) as usize;
                    let idx = (row + nx) * 2;
                    let (vx, vy) = (snap[idx], snap[idx + 1]);
                    if vx.is_finite() && vy.is_finite() {
                        sx += vx;
                        sy += vy;
                        cnt += 1.0;
                    }
                }
            }
            let idx = (py * w + px) * 2;
            if cnt > 0.0 {
                xy[idx] = (sx / cnt) * damp;
                xy[idx + 1] = (sy / cnt) * damp;
            } else {
                xy[idx] = 0.0;
                xy[idx + 1] = 0.0;
            }
        }
        let mut next = Vec::new();
        for &(cx, cy) in &bad_cells {
            let (x0, x1) = (cx.saturating_sub(3), (cx + 4).min(w - 2));
            let (y0, y1) = (cy.saturating_sub(3), (cy + 4).min(h - 2));
            for y in y0..=y1 {
                for x in x0..=x1 {
                    if grid.cell_is_bad(xy, x, y) {
                        next.push((x, y));
                    }
                }
            }
        }
        if next.is_empty() {
            bad_cells.clear();
            break;
        }
        next.sort_unstable();
        next.dedup();
        bad_cells = next;
    }

    // Final hard convergence guarantee: verify the full grid after local relaxation; if any
    // bilinear corner fold, interior central fold, or non-finite sample survives (e.g. a steep
    // linear field invariant under 3×3 harmonic averaging), attenuate the
    // requested contribution until fold-free. The no-edit case uses zero.
    if !bad_cells.is_empty() || grid.grid_has_any_bad(xy) {
        for (i, v) in xy.iter_mut().enumerate() {
            if !v.is_finite() {
                *v = reference.map_or(0.0, |base| base[i]);
            }
        }
        let mut converged = !grid.grid_has_any_bad(xy);
        for _ in 0..GLOBAL_ATTEN_MAX_STEPS {
            if converged {
                break;
            }
            if let Some(base) = reference {
                for (v, &a) in xy.iter_mut().zip(base) {
                    *v = a + (*v - a) * GLOBAL_ATTEN_FACTOR;
                }
            } else {
                for v in xy.iter_mut() {
                    *v *= GLOBAL_ATTEN_FACTOR;
                }
            }
            converged = !grid.grid_has_any_bad(xy);
        }
        if !converged {
            if let Some(base) = reference {
                eprintln!("[pm-ai] face_lift restricted: nonconvergent mixed field, preserved prior edits");
                xy.copy_from_slice(base);
            } else {
                xy.fill(0.0);
            }
        }
    }
}
