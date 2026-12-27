//! Harmonic 5×5 Jacobian relaxation over tiny, stamped, and parallel bitset regimes.

use super::metrics::{
    box_smooth_5x5_cell, CentralGrid, GLOBAL_ATTEN_FACTOR, HARMONIC_MAX_PASSES,
    PAR_CELL_THRESHOLD, TINY_ATTEN_MAX_STEPS,
};
use super::scratch::{
    copy_active_spans, dilate_bad_bitset_7x7, with_scratch, DilationBounds, JacobianScratch,
};
use rayon::prelude::*;
use std::time::Instant;

#[cfg(test)]
pub(in crate::warp::dense) fn enforce_jacobian_safety(
    xy: &mut [f32], w: usize, h: usize, step_x: f32, step_y: f32,
) {
    let bbox = [0, 0, w.saturating_sub(1), h.saturating_sub(1)];
    enforce_jacobian_safety_in_bbox(xy, w, h, step_x, step_y, bbox);
}

pub(in crate::warp::dense) fn enforce_jacobian_safety_in_bbox(
    xy: &mut [f32], w: usize, h: usize, step_x: f32, step_y: f32, active_bbox: [usize; 4],
) {
    enforce_jacobian_safety_in_bbox_with_pin(xy, w, h, step_x, step_y, active_bbox, None);
}

pub(in crate::warp::dense) fn enforce_jacobian_safety_in_bbox_with_pin(
    xy: &mut [f32],
    w: usize,
    h: usize,
    step_x: f32,
    step_y: f32,
    active_bbox: [usize; 4],
    pin_mask: Option<&[u8]>,
) {
    if w < 3 || h < 3 {
        return;
    }
    let pin = pin_mask.filter(|m| m.len() == w * h);
    let scan = [
        active_bbox[0].saturating_sub(1).max(1),
        active_bbox[1].saturating_sub(1).max(1),
        (active_bbox[2] + 1).min(w - 2),
        (active_bbox[3] + 1).min(h - 2),
    ];
    if scan[0] > scan[2] || scan[1] > scan[3] {
        return;
    }
    let grid = CentralGrid::new(w, h, step_x, step_y);

    // Tiny fields (`w < 5 || h < 5`) cannot run 5×5 interior clamping (`clamp(2, w - 3)` panics at 4).
    if w < 5 || h < 5 {
        relax_tiny(xy, grid, scan);
        return;
    }

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8))
        .unwrap_or(4);
    let trace_on = std::env::var_os("PM_WARP_PREPARE_TRACE").is_some();
    let t_j0 = trace_on.then(Instant::now);

    let mut bad = scan_initial_bad(xy, grid, scan, n_threads);
    if bad.is_empty() {
        return;
    }
    let pass0_ms = t_j0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);

    // Reuse pre-mapped thread-local bitset + scratch buffers so glibc never mmap/page-faults.
    with_scratch(|scratch, stamp_base| {
        scratch.prepare(w, h, xy.len());
        if !(w >= 16 && h >= 16 && n_threads > 1 && bad.len() > 128) {
            let base_stamp = scratch.allocate_stamp_range(w * h, stamp_base);
            relax_stamped(xy, grid, &mut bad, scratch, base_stamp, pin);
        } else {
            relax_bitset(xy, grid, n_threads, &mut bad, scratch, trace_on, pass0_ms, pin);
        }
    });
}

fn collect_rows(
    y0: usize,
    y1: usize,
    par_min_len: Option<usize>,
    out: &mut Vec<(usize, usize)>,
    row_fn: impl Fn(usize, &mut Vec<(usize, usize)>) + Sync,
) {
    if let Some(min_len) = par_min_len {
        *out = (y0..y1 + 1)
            .into_par_iter()
            .with_min_len(min_len)
            .fold(Vec::new, |mut local, y| {
                row_fn(y, &mut local);
                local
            })
            .reduce(Vec::new, |mut a, mut b| {
                if a.len() < b.len() {
                    std::mem::swap(&mut a, &mut b);
                }
                a.append(&mut b);
                a
            });
    } else {
        out.clear();
        for y in y0..=y1 {
            row_fn(y, out);
        }
    }
}

#[inline]
fn timed_ms<R>(trace_on: bool, acc: &mut f64, f: impl FnOnce() -> R) -> R {
    let t = trace_on.then(Instant::now);
    let out = f();
    if let Some(t) = t {
        *acc += t.elapsed().as_secs_f64() * 1000.0;
    }
    out
}

fn relax_tiny(xy: &mut [f32], grid: CentralGrid, [x0, y0, x1, y1]: [usize; 4]) {
    for _ in 0..TINY_ATTEN_MAX_STEPS {
        if !(y0..=y1).any(|y| (x0..=x1).any(|x| grid.is_bad(xy, x, y))) {
            break;
        }
        for v in xy.iter_mut() {
            *v *= GLOBAL_ATTEN_FACTOR;
        }
    }
}

fn scan_initial_bad(
    xy: &[f32], grid: CentralGrid, [x0, y0, x1, y1]: [usize; 4], n_threads: usize,
) -> Vec<(usize, usize)> {
    let (rows, cols) = (y1 - y0 + 1, x1 - x0 + 1);
    let par_min = (rows * cols >= PAR_CELL_THRESHOLD && n_threads > 1)
        .then(|| rows.div_ceil(n_threads).max(1));
    let mut out = Vec::new();
    collect_rows(y0, y1, par_min, &mut out, |y, local| {
        for x in x0..=x1 {
            if grid.is_bad(xy, x, y) {
                local.push((x, y));
            }
        }
    });
    out
}

fn relax_stamped(
    xy: &mut [f32], grid: CentralGrid, bad: &mut Vec<(usize, usize)>,
    scratch: &mut JacobianScratch, base_stamp: u32, pin: Option<&[u8]>,
) {
    let (w, h) = (grid.w, grid.h);
    let JacobianScratch { snap, mark_stamp, check_stamp, marked, to_check, .. } = scratch;
    for pass in 0..HARMONIC_MAX_PASSES {
        let stamp = base_stamp + pass + 1;
        if pass > 0 {
            bad.clear();
            bad.extend(to_check.iter().copied().filter(|&(x, y)| grid.is_bad(xy, x, y)));
            if bad.is_empty() {
                break;
            }
        }
        marked.clear();
        to_check.clear();
        let mut push_check = |cx: usize, cy: usize| {
            let cidx = cy * w + cx;
            if check_stamp[cidx] != stamp {
                check_stamp[cidx] = stamp;
                to_check.push((cx, cy));
            }
        };
        let (mut x_min, mut x_max, mut y_min, mut y_max) = (w, 0usize, h, 0usize);
        for &(x, y) in bad.iter() {
            if x == 1 || x == w - 2 || y == 1 || y == h - 2 {
                push_check(x, y);
            }
            for dy in -3i32..=3 {
                let ny = (y as i32 + dy).clamp(2, (h - 3) as i32) as usize;
                (y_min, y_max) = (y_min.min(ny), y_max.max(ny));
                let row = ny * w;
                for dx in -3i32..=3 {
                    let nx = (x as i32 + dx).clamp(2, (w - 3) as i32) as usize;
                    (x_min, x_max) = (x_min.min(nx), x_max.max(nx));
                    if mark_stamp[row + nx] != stamp {
                        mark_stamp[row + nx] = stamp;
                        marked.push((nx, ny));
                    }
                }
            }
        }
        if marked.is_empty() {
            break;
        }
        let rx0 = x_min - 2;
        let row_span = (x_max + 2 - rx0 + 1) * 2;
        for ry in (y_min - 2)..=(y_max + 2) {
            let off = (ry * w + rx0) * 2;
            snap[off..off + row_span].copy_from_slice(&xy[off..off + row_span]);
        }
        for &(x, y) in marked.iter() {
            if pin.is_some_and(|m| m[y * w + x] != 0) {
                continue;
            }
            let idx = (y * w + x) * 2;
            xy[idx..idx + 2].copy_from_slice(&box_smooth_5x5_cell(snap, w, x, y));
            for (cx, cy) in [(x, y), (x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)] {
                if cx >= 1 && cx < w - 1 && cy >= 1 && cy < h - 1 {
                    push_check(cx, cy);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn relax_bitset(
    xy: &mut [f32], grid: CentralGrid, n_threads: usize, bad: &mut Vec<(usize, usize)>,
    scratch: &mut JacobianScratch, trace_on: bool, pass0_ms: f64, pin: Option<&[u8]>,
) {
    let (w, h, bad0_len) = (grid.w, grid.h, bad.len());
    scratch.row_spans[..h].fill((w, 0));
    let (mut dt_dil, mut dt_cpy, mut dt_blr, mut dt_chk) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut passes_run = 0u32;

    for _pass in 0..HARMONIC_MAX_PASSES {
        if bad.is_empty() {
            break;
        }
        passes_run += 1;
        let bounds = timed_ms(trace_on, &mut dt_dil, || dilate_bad_bitset_7x7(scratch, bad, w, h));
        timed_ms(trace_on, &mut dt_cpy, || {
            copy_active_spans(xy, &mut scratch.snap, &scratch.row_spans, w, &bounds);
        });
        timed_ms(trace_on, &mut dt_blr, || {
            smooth_marked_rows(xy, scratch, w, &bounds, bad.len(), n_threads, pin);
        });
        timed_ms(trace_on, &mut dt_chk, || {
            collect_next_bad(xy, scratch, grid, &bounds, bad, n_threads);
            scratch.clear_mark_bits(w, &bounds);
        });
    }

    if trace_on {
        eprintln!(
            "[pm-ai] jacobian_detail bad0={bad0_len} passes={passes_run} pass0={pass0_ms:.2} dil={dt_dil:.2} copy={dt_cpy:.2} blur={dt_blr:.2} chk={dt_chk:.2}"
        );
    }
}

fn smooth_marked_rows(
    xy: &mut [f32], scratch: &JacobianScratch, w: usize, bounds: &DilationBounds, bad_len: usize,
    n_threads: usize, pin: Option<&[u8]>,
) {
    let snap = &scratch.snap[..xy.len()];
    let n_ry = bounds.ry1 - bounds.ry0 + 1;
    let smooth_row = |y: usize, xy_row: &mut [f32]| {
        let pin_row = pin.map(|m| &m[y * w..(y + 1) * w]);
        scratch.for_each_marked_in_row(y, |x| {
            if pin_row.is_some_and(|pr| pr[x] != 0) {
                return;
            }
            xy_row[x * 2..x * 2 + 2].copy_from_slice(&box_smooth_5x5_cell(snap, w, x, y));
        });
    };
    if n_ry <= 16 || bad_len <= 64 {
        for y in bounds.ry0..=bounds.ry1 {
            smooth_row(y, &mut xy[y * w * 2..(y + 1) * w * 2]);
        }
    } else {
        let min_chunk_rows = n_ry.div_ceil(n_threads).max(16);
        xy[bounds.ry0 * w * 2..(bounds.ry1 + 1) * w * 2]
            .par_chunks_exact_mut(w * 2)
            .with_min_len(min_chunk_rows)
            .enumerate()
            .for_each(|(ly, xy_row)| smooth_row(bounds.ry0 + ly, xy_row));
    }
}

fn collect_next_bad(
    xy: &[f32], scratch: &JacobianScratch, grid: CentralGrid, bounds: &DilationBounds,
    bad: &mut Vec<(usize, usize)>, n_threads: usize,
) {
    let (cy0, cy1) = (bounds.ry0 - 1, bounds.ry1 + 1);
    let n_cy = cy1 - cy0 + 1;
    let par_min = (n_cy > 16 && bad.len() > 64).then(|| n_cy.div_ceil(n_threads).max(16));
    collect_rows(cy0, cy1, par_min, bad, |cy, local| {
        scratch.for_each_near_marked_in_row(grid.w, bounds, cy, |cx| {
            if grid.is_bad(xy, cx, cy) {
                local.push((cx, cy));
            }
        });
    });
    for &(bx, by) in &scratch.border_bad {
        if !scratch.is_marked_or_4adj(bounds, bx, by) && grid.is_bad(xy, bx, by) {
            bad.push((bx, by));
        }
    }
}
