//! Turn the selector envelope into nine disjoint core masks with feathered boundaries.
//! The two nasolabial planes are weighted independently at slider application.
use super::filters::{
    box_blur_reflect101_f32, dilate_binary_u8, euclidean_distance_transform_outside,
    gaussian_blur_9x9_sigma2_f32, morph_1d_f32, smoothstep_f32,
};
use super::selectors::{
    select_bbw, select_czw, select_flw_combined, select_ljw, select_mow, select_ttw, select_yzw,
    select_zzw,
};
use super::{Points194, NOSTRIL_RING_IDX, POU_IDX_LJW, POU_ZONE_COUNT};
use crate::masks::hlf::fill_polygon_u8;
use pm_ai::anatomy::lm194;
use pm_ai::wrinkles_323::{WRINKLES_323_PIXELS, WRINKLES_323_SIDE};
use rayon::prelude::*;
use std::collections::VecDeque;

const MIDLINE_KNOT_IDX: [usize; 15] = [
    153, 193, 192, 191, 190, 54, 55, 56, 57, 58, 78, 89, 107, 108, 125,
];
const BROW_ARCH_KNOT_IDX: [usize; 9] = [109, 0, 1, 2, 190, 11, 10, 9, 141];

#[inline]
fn point_to_segment_dist(px: f32, py: f32, a: [f32; 2], b: [f32; 2]) -> f32 {
    let vx = b[0] - a[0];
    let vy = b[1] - a[1];
    let denom = (vx * vx + vy * vy).max(1e-6);
    let t = (((px - a[0]) * vx + (py - a[1]) * vy) / denom).clamp(0.0, 1.0);
    let cx = a[0] + t * vx;
    let cy = a[1] + t * vy;
    (px - cx).hypot(py - cy)
}

/// Piecewise-linear clamped interpolation (`np.interp`) over knots sorted ascending by key `k`.
fn interp_sorted_knots(x: f32, knots: &[(f32, f32)]) -> f32 {
    if knots.is_empty() {
        return 0.0;
    }
    if x <= knots[0].0 {
        return knots[0].1;
    }
    let last = knots.len() - 1;
    if x >= knots[last].0 {
        return knots[last].1;
    }
    for i in 0..last {
        let (x0, y0) = knots[i];
        let (x1, y1) = knots[i + 1];
        if x <= x1 {
            let dx = x1 - x0;
            if dx <= 1e-6 {
                return y1;
            }
            let t = (x - x0) / dx;
            return y0 + (y1 - y0) * t;
        }
    }
    knots[last].1
}

/// Build the exact hierarchical `C^1` Partition-of-Unity 9-way weights `W_z` (summing to `1.0`
/// identically at every pixel on `1024x1024`) and explicit anatomical organ guard `P_organ`.
pub(super) fn build_anatomical_pou_1024(
    f_pts1536: &Points194,
) -> ([Vec<f32>; POU_ZONE_COUNT], Vec<f32>) {
    let n = WRINKLES_323_SIDE;
    let pts: Points194 = std::array::from_fn(|i| [f_pts1536[i][0] / 1.5, f_pts1536[i][1] / 1.5]);

    let mean_pts = |slice: &[[f32; 2]]| -> [f32; 2] {
        let inv = 1.0 / slice.len().max(1) as f32;
        let (mut sx, mut sy) = (0.0_f32, 0.0_f32);
        for &[x, y] in slice {
            sx += x;
            sy += y;
        }
        [sx * inv, sy * inv]
    };
    let le_ctr = mean_pts(&pts[18..26]);
    let re_ctr = mean_pts(&pts[36..44]);
    let ie = (re_ctr[0] - le_ctr[0])
        .hypot(re_ctr[1] - le_ctr[1])
        .max(1.0);

    let h = (0.028 * ie).max(4.0);
    let h_mid = (0.012 * ie).max(2.5);
    let h_comm = (0.022 * ie).max(3.5);

    // 1D precomputed anatomical curves along rows (`y`) or columns (`x`).
    let mut mid_knots: Vec<(f32, f32)> = MIDLINE_KNOT_IDX
        .iter()
        .map(|&i| (pts[i][1], pts[i][0]))
        .collect();
    mid_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let x_mid: Vec<f32> = (0..n)
        .map(|y| interp_sorted_knots(y as f32 + 0.5, &mid_knots))
        .collect();

    let brow_top_y = 0.5 * (pts[2][1] + pts[11][1]);
    let glab_top_y = brow_top_y - 0.07 * ie;
    let nasion_y = 0.65 * pts[54][1] + 0.35 * pts[55][1];
    let mut czw_lx = 0.5 * (pts[2][0] + pts[22][0]);
    let mut czw_rx = 0.5 * (pts[11][0] + pts[40][0]);
    if czw_lx > czw_rx {
        std::mem::swap(&mut czw_lx, &mut czw_rx);
    }

    let mut brow_knots: Vec<(f32, f32)> = BROW_ARCH_KNOT_IDX
        .iter()
        .map(|&i| (pts[i][0], pts[i][1]))
        .collect();
    brow_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let in_czw_x_row: Vec<f32> = (0..n)
        .map(|x| {
            let px = x as f32 + 0.5;
            smoothstep_f32(czw_lx - h, czw_lx + h, px)
                * (1.0 - smoothstep_f32(czw_rx - h, czw_rx + h, px))
        })
        .collect();
    let y_upper_cut_row: Vec<f32> = (0..n)
        .map(|x| {
            let px = x as f32 + 0.5;
            let y_brow = interp_sorted_knots(px, &brow_knots);
            let c = in_czw_x_row[x];
            c * nasion_y + (1.0 - c) * y_brow
        })
        .collect();

    // Split 2: BBW nasal dorsum sidewalls.
    let bbw_bot_y = 0.45 * pts[56][1] + 0.55 * pts[57][1];
    let mut nose_lw_knots = [
        (pts[54][1], pts[22][0] + 0.25 * (pts[59][0] - pts[22][0])),
        (pts[59][1], pts[59][0] - 0.03 * ie),
        (pts[60][1], pts[60][0] - 0.04 * ie),
        (pts[62][1], pts[62][0] - 0.03 * ie),
    ];
    nose_lw_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut nose_rw_knots = [
        (pts[54][1], pts[40][0] - 0.25 * (pts[40][0] - pts[66][0])),
        (pts[66][1], pts[66][0] + 0.03 * ie),
        (pts[67][1], pts[67][0] + 0.04 * ie),
        (pts[69][1], pts[69][0] + 0.03 * ie),
    ];
    nose_rw_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let nose_lw: Vec<f32> = (0..n)
        .map(|y| interp_sorted_knots(y as f32 + 0.5, &nose_lw_knots))
        .collect();
    let nose_rw: Vec<f32> = (0..n)
        .map(|y| interp_sorted_knots(y as f32 + 0.5, &nose_rw_knots))
        .collect();

    // Split 3: YZW infraorbital rim curve.
    let mut orb_knots = [
        (pts[109][0] - 0.10 * ie, pts[18][1] + 0.30 * ie),
        (pts[18][0], pts[18][1] + 0.26 * ie),
        (pts[24][0], pts[24][1] + 0.21 * ie),
        (pts[22][0], pts[22][1] + 0.15 * ie),
        (0.5 * (pts[54][0] + pts[55][0]), pts[55][1] + 0.05 * ie),
        (pts[40][0], pts[40][1] + 0.15 * ie),
        (pts[42][0], pts[42][1] + 0.21 * ie),
        (pts[36][0], pts[36][1] + 0.26 * ie),
        (pts[141][0] + 0.10 * ie, pts[36][1] + 0.30 * ie),
    ];
    orb_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let y_orb_cut_row: Vec<f32> = (0..n)
        .map(|x| interp_sorted_knots(x as f32 + 0.5, &orb_knots))
        .collect();

    // Split 4: ZZW tight cutaneous perioral ring (exact Euclidean distance to outer lip contour).
    let mut lip_poly = vec![0u8; n * n];
    fill_polygon_u8(&mut lip_poly, n, n, &pts[73..95], 255);
    let dist_to_lip = euclidean_distance_transform_outside(&lip_poly, n, n);

    let mut x_zzw_l_knots = [
        (pts[58][1] - 0.05 * ie, pts[64][0] + 0.01 * ie),
        (pts[64][1], pts[64][0] - 0.01 * ie),
        (pts[73][1], pts[73][0] - 0.025 * ie),
        (pts[108][1], pts[73][0] + 0.015 * ie),
    ];
    x_zzw_l_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut x_zzw_r_knots = [
        (pts[58][1] - 0.05 * ie, pts[71][0] - 0.01 * ie),
        (pts[71][1], pts[71][0] + 0.01 * ie),
        (pts[83][1], pts[83][0] + 0.025 * ie),
        (pts[108][1], pts[83][0] - 0.015 * ie),
    ];
    x_zzw_r_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let x_zzw_l: Vec<f32> = (0..n)
        .map(|y| interp_sorted_knots(y as f32 + 0.5, &x_zzw_l_knots))
        .collect();
    let x_zzw_r: Vec<f32> = (0..n)
        .map(|y| interp_sorted_knots(y as f32 + 0.5, &x_zzw_r_knots))
        .collect();
    let zzw_top_y = pts[58][1] - 0.02 * ie;
    let zzw_bot_y = 0.5 * (pts[107][1] + pts[108][1]);
    let r_zzw = 0.165 * ie;

    // Split 5: Commissural separating hyperplane & FLW / MOW / LJW lateral corridors.
    let flw_al = [pts[62][0] - 0.035 * ie, pts[62][1] - 0.05 * ie];
    let flw_bl = [pts[73][0] - 0.075 * ie, pts[73][1]];
    let flw_ar = [pts[69][0] + 0.035 * ie, pts[69][1] - 0.05 * ie];
    let flw_br = [pts[83][0] + 0.075 * ie, pts[83][1]];
    let mut flw_l_knots = [(flw_al[1], flw_al[0]), (flw_bl[1], flw_bl[0])];
    flw_l_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut flw_r_knots = [(flw_ar[1], flw_ar[0]), (flw_br[1], flw_br[0])];
    flw_r_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let axis_flw_lx: Vec<f32> = (0..n)
        .map(|y| interp_sorted_knots(y as f32 + 0.5, &flw_l_knots))
        .collect();
    let axis_flw_rx: Vec<f32> = (0..n)
        .map(|y| interp_sorted_knots(y as f32 + 0.5, &flw_r_knots))
        .collect();
    let r_flw = 0.145 * ie;
    let flw_top_y = flw_al[1].min(flw_ar[1]) - 0.07 * ie;

    let mow_cl = [pts[73][0] - 0.055 * ie, pts[73][1] + 0.02 * ie];
    let mow_dl = pts[122];
    let mow_cr = [pts[83][0] + 0.055 * ie, pts[83][1] + 0.02 * ie];
    let mow_dr = pts[128];
    let mut mow_l_knots = [(mow_cl[1], mow_cl[0]), (mow_dl[1], mow_dl[0])];
    mow_l_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut mow_r_knots = [(mow_cr[1], mow_cr[0]), (mow_dr[1], mow_dr[0])];
    mow_r_knots.sort_by(|a, b| a.0.total_cmp(&b.0));
    let axis_mow_lx: Vec<f32> = (0..n)
        .map(|y| interp_sorted_knots(y as f32 + 0.5, &mow_l_knots))
        .collect();
    let axis_mow_rx: Vec<f32> = (0..n)
        .map(|y| interp_sorted_knots(y as f32 + 0.5, &mow_r_knots))
        .collect();
    let r_mow = 0.155 * ie;

    let pt73 = pts[73];
    let pt83 = pts[83];

    let mut w_ttw = vec![0.0_f32; n * n];
    let mut w_czw = vec![0.0_f32; n * n];
    let mut w_yzw = vec![0.0_f32; n * n];
    let mut w_bbw = vec![0.0_f32; n * n];
    let mut w_ljw = vec![0.0_f32; n * n];
    let mut w_mow = vec![0.0_f32; n * n];
    let mut w_zzw = vec![0.0_f32; n * n];
    let mut w_flw_l = vec![0.0_f32; n * n];
    let mut w_flw_r = vec![0.0_f32; n * n];

    // Single fused parallel row pass computing all 9 exact Partition-of-Unity weights.
    w_ttw
        .par_chunks_exact_mut(n)
        .zip(w_czw.par_chunks_exact_mut(n))
        .zip(w_yzw.par_chunks_exact_mut(n))
        .zip(w_bbw.par_chunks_exact_mut(n))
        .zip(w_ljw.par_chunks_exact_mut(n))
        .zip(w_mow.par_chunks_exact_mut(n))
        .zip(w_zzw.par_chunks_exact_mut(n))
        .zip(w_flw_l.par_chunks_exact_mut(n))
        .zip(w_flw_r.par_chunks_exact_mut(n))
        .enumerate()
        .for_each(
            |(
                y,
                (
                    (((((((r_ttw, r_czw), r_yzw), r_bbw), r_ljw), r_mow_out), r_zzw_out), r_flw_l),
                    r_flw_r,
                ),
            )| {
                let py = y as f32 + 0.5;
                let xm = x_mid[y];
                let in_czw_y = smoothstep_f32(glab_top_y - h, glab_top_y + h, py);
                let s_bbw_y = 1.0 - smoothstep_f32(bbw_bot_y - h, bbw_bot_y + h, py);
                let nlw = nose_lw[y];
                let nrw = nose_rw[y];
                let zzl = x_zzw_l[y];
                let zzr = x_zzw_r[y];
                let s_zzw_y = smoothstep_f32(zzw_top_y - h * 0.75, zzw_top_y + h * 0.75, py)
                    * (1.0 - smoothstep_f32(zzw_bot_y - h, zzw_bot_y + h, py));
                let s_flw_y = smoothstep_f32(flw_top_y - h, flw_top_y + h, py);
                let afl = axis_flw_lx[y];
                let afr = axis_flw_rx[y];
                let aml = axis_mow_lx[y];
                let amr = axis_mow_rx[y];
                let flw_l_y_ok = py >= flw_al[1] - 0.06 * ie;
                let flw_r_y_ok = py >= flw_ar[1] - 0.06 * ie;
                let dist_row = &dist_to_lip[y * n..(y + 1) * n];

                for x in 0..n {
                    let px = x as f32 + 0.5;

                    // Split 1: Upper face (TTW + CZW) vs Mid/Lower face.
                    let y_uc = y_upper_cut_row[x];
                    let w_upper = 1.0 - smoothstep_f32(y_uc - h, y_uc + h, py);
                    let s_czw = in_czw_x_row[x] * in_czw_y;
                    r_czw[x] = w_upper * s_czw;
                    r_ttw[x] = w_upper * (1.0 - s_czw);
                    let mut w_rem = 1.0 - w_upper;

                    // Split 2: Nasal bridge (BBW).
                    let s_bbw = smoothstep_f32(nlw - h, nlw + h, px)
                        * (1.0 - smoothstep_f32(nrw - h, nrw + h, px))
                        * s_bbw_y;
                    r_bbw[x] = w_rem * s_bbw;
                    w_rem *= 1.0 - s_bbw;

                    // Split 3: Periorbital / crow's-feet (YZW) vs Lower face.
                    let y_oc = y_orb_cut_row[x];
                    let s_yzw = 1.0 - smoothstep_f32(y_oc - h, y_oc + h, py);
                    r_yzw[x] = w_rem * s_yzw;
                    let w_lower = w_rem * (1.0 - s_yzw);

                    // Split 4: Tight perioral cutaneous ring (ZZW) vs Lateral lower face.
                    let s_zzw = (1.0 - smoothstep_f32(r_zzw - h, r_zzw + h, dist_row[x]))
                        * smoothstep_f32(zzl - h * 0.75, zzl + h * 0.75, px)
                        * (1.0 - smoothstep_f32(zzr - h * 0.75, zzr + h * 0.75, px))
                        * s_zzw_y;
                    r_zzw_out[x] = w_lower * s_zzw;
                    let w_lat = w_lower * (1.0 - s_zzw);

                    // Split 5: Commissural plane (FLW above vs MOW below) & cheek complement (LJW).
                    let s_right = smoothstep_f32(-h_mid, h_mid, px - xm);
                    let s_left = 1.0 - s_right;
                    let y_comm_l = pt73[1] + 0.12 * (pt73[0] - px).max(0.0);
                    let y_comm_r = pt83[1] + 0.12 * (px - pt83[0]).max(0.0);
                    let y_comm = s_left * y_comm_l + s_right * y_comm_r;
                    let s_below_comm = smoothstep_f32(y_comm - h_comm, y_comm + h_comm, py);
                    let s_above_comm = 1.0 - s_below_comm;

                    let d_flw_l = if px >= afl && flw_l_y_ok {
                        0.0
                    } else {
                        point_to_segment_dist(px, py, flw_al, flw_bl)
                    };
                    let d_flw_r = if px <= afr && flw_r_y_ok {
                        0.0
                    } else {
                        point_to_segment_dist(px, py, flw_ar, flw_br)
                    };
                    let s_flw_corr = (s_left
                        * (1.0 - smoothstep_f32(r_flw - h, r_flw + h, d_flw_l))
                        + s_right * (1.0 - smoothstep_f32(r_flw - h, r_flw + h, d_flw_r)))
                        * s_flw_y;

                    let d_mow_l = if px >= aml {
                        0.0
                    } else {
                        point_to_segment_dist(px, py, mow_cl, mow_dl)
                    };
                    let d_mow_r = if px <= amr {
                        0.0
                    } else {
                        point_to_segment_dist(px, py, mow_cr, mow_dr)
                    };
                    let s_mow_corr = s_left * (1.0 - smoothstep_f32(r_mow - h, r_mow + h, d_mow_l))
                        + s_right * (1.0 - smoothstep_f32(r_mow - h, r_mow + h, d_mow_r));

                    let w_flw_tot = w_lat * s_above_comm * s_flw_corr;
                    let w_mow_val = w_lat * s_below_comm * s_mow_corr;
                    r_flw_l[x] = w_flw_tot * s_left;
                    r_flw_r[x] = w_flw_tot * s_right;
                    r_mow_out[x] = w_mow_val;
                    r_ljw[x] = (w_lat - w_flw_tot - w_mow_val).max(0.0);
                }
            },
        );

    // Explicit 1024x1024 landmark organ protection mask (lips/oral, nostrils, dilated eyes, brows).
    let mut organ_block = lip_poly;
    // FaceSkin can include the ears. Stop at the per-face jaw contour, carrying
    // its temple endpoints upward to leave the full forehead under skin control.
    let mut face = vec![0u8; n * n];
    let mut outline = pts[lm194::JAW].to_vec();
    outline.extend([
        [pts[lm194::RIGHT_TEMPLE][0], 0.0],
        [pts[lm194::LEFT_TEMPLE][0], 0.0],
    ]);
    fill_polygon_u8(&mut face, n, n, &outline, 1);
    for (block, inside) in organ_block.iter_mut().zip(face) {
        if inside == 0 {
            *block = 255;
        }
    }
    let nostril_poly: Vec<[f32; 2]> = NOSTRIL_RING_IDX.iter().map(|&idx| pts[idx]).collect();
    fill_polygon_u8(&mut organ_block, n, n, &nostril_poly, 255);
    let mut eye_b = vec![0u8; n * n];
    fill_polygon_u8(&mut eye_b, n, n, &pts[18..26], 1);
    fill_polygon_u8(&mut eye_b, n, n, &pts[36..44], 1);
    let eye_dil = dilate_binary_u8(&eye_b, n, n, 11);
    for (dst, &e) in organ_block.iter_mut().zip(&eye_dil) {
        if e != 0 {
            *dst = 255;
        }
    }
    fill_polygon_u8(&mut organ_block, n, n, &pts[0..9], 255);
    fill_polygon_u8(&mut organ_block, n, n, &pts[9..18], 255);
    let organ_f: Vec<f32> = organ_block
        .into_iter()
        .map(|v| f32::from(v) / 255.0)
        .collect();
    let organ_blur = gaussian_blur_9x9_sigma2_f32(&organ_f, n, n);
    let organ_allow: Vec<f32> = organ_blur
        .into_iter()
        .map(|v| (1.0 - v).clamp(0.0, 1.0))
        .collect();

    (
        [
            w_ttw, w_czw, w_yzw, w_bbw, w_ljw, w_mow, w_zzw, w_flw_l, w_flw_r,
        ],
        organ_allow,
    )
}

/// The central forehead selector subtracts c1 where the glabella selector uses
/// it. Pool that competition across the same brow span and 21-row feather as
/// the selectors. A single noisy c1 pixel must not split a horizontal line.
fn glabella_share(p: &[[i32; 2]; 194], forehead: &[f32], glabella: &[f32]) -> Vec<f32> {
    let n = WRINKLES_323_SIDE;
    let left = p[2][0].min(p[11][0]).clamp(0, n as i32) as usize;
    let right = p[2][0].max(p[11][0]).clamp(0, n as i32) as usize;
    let pooled = |mask: &[f32]| {
        let rows: Vec<f32> = mask
            .chunks_exact(n)
            .map(|row| row[left..right].iter().sum())
            .collect();
        box_blur_reflect101_f32(&rows, 1, n, 1, 21)
    };
    pooled(forehead)
        .into_iter()
        .zip(pooled(glabella))
        .map(|(f, g)| smoothstep_f32(0.35, 0.65, g / (f + g).max(f32::EPSILON)))
        .collect()
}

/// Transfer only the disputed part of an existing partition. Neither operation
/// adds a new residual, increases the all-on envelope or borrows from the mouth.
fn refine_zone_ownership(
    weights: &mut [Vec<f32>; POU_ZONE_COUNT],
    p: &[[i32; 2]; 194],
    glabella: &[f32],
    folds: &[f32],
    gate: &[f32],
) {
    let n = WRINKLES_323_SIDE;
    let [forehead, frown, _, _, cheek, _, _, left, right] = weights;
    let x0 = 0.5 * (p[2][0] + p[22][0]) as f32;
    let x1 = 0.5 * (p[11][0] + p[40][0]) as f32;
    let mut grown = vec![0.0_f32; n];
    let mut window = VecDeque::with_capacity(22);
    for (y, &glabella_weight) in glabella[..n].iter().enumerate() {
        let start = y * n;
        if glabella_weight > 0.0 {
            for x in 0..n {
                let i = start + x;
                let px = x as f32 + 0.5;
                let side = smoothstep_f32(x0 - 10.0, x0 + 10.0, px)
                    * (1.0 - smoothstep_f32(x1 - 10.0, x1 + 10.0, px));
                let upper = forehead[i] + frown[i];
                frown[i] = frown[i].max(upper * glabella_weight * side);
                forehead[i] = upper - frown[i];
            }
        }
        // Follow a curved c4/c6 fold by at most the 10-pixel dilation radius.
        // Horizontal growth preserves the commissure split from marionette lines.
        let range = start..start + n;
        for fold in [&mut left[range.clone()], &mut right[range.clone()]] {
            morph_1d_f32(fold, &mut grown, 21, true, &mut window);
            for x in 0..n {
                let i = start + x;
                if cheek[i] > 0.0 && folds[i] > 0.0 && gate[i] > 0.0 {
                    let confidence = (folds[i] / gate[i]).clamp(0.0, 1.0);
                    let shift = (grown[x] - fold[x]).min(cheek[i]) * confidence;
                    fold[x] += shift;
                    cheek[i] -= shift;
                }
            }
        }
    }
}

/// Build all 9 quantized `C^1` Partition-of-Unity zone masks (`W_z * E_wrinkle * P_organ`) once per face.
pub(super) fn build_pou_zone_masks_q16(
    f_pts: &Points194,
    gate: &[f32],
    planes: &[f32],
    scale: f32,
) -> [Vec<u16>; POU_ZONE_COUNT] {
    let n = WRINKLES_323_SIDE;
    let npix = WRINKLES_323_PIXELS;
    let p_raw: [[i32; 2]; 194] = std::array::from_fn(|i| {
        [
            (f_pts[i][0] / 1.5).trunc() as i32,
            (f_pts[i][1] / 1.5).trunc() as i32,
        ]
    });
    let plane = |c: usize| -> &[f32] { &planes[c * npix..(c + 1) * npix] };

    // Unified neural wrinkle envelope E_wrinkle = max(combined_323, c6_cheek_env * (W_ljw > 0.1)) * P_organ.
    let mut combined = select_ttw(&p_raw, gate, plane(1), plane(2));
    let merge = |acc: &mut [f32], m: &[f32]| {
        for (a, b) in acc.iter_mut().zip(m) {
            if *b > *a {
                *a = *b;
            }
        }
    };
    let czw = select_czw(&p_raw, gate, plane(1));
    let glabella = glabella_share(&p_raw, &combined, &czw);
    merge(&mut combined, &czw);
    drop(czw);
    merge(
        &mut combined,
        &select_yzw(&p_raw, gate, plane(4), plane(5), plane(7)),
    );
    merge(
        &mut combined,
        &select_bbw(&p_raw, gate, plane(1), plane(4), plane(8)),
    );
    merge(
        &mut combined,
        &select_ljw(f_pts, &p_raw, gate, plane(4), plane(6), scale),
    );
    merge(
        &mut combined,
        &select_mow(&p_raw, gate, plane(0), plane(3), plane(6)),
    );
    merge(&mut combined, &select_zzw(f_pts, &p_raw, gate, plane(0)));
    let folds = select_flw_combined(gate, plane(4), plane(6));
    merge(&mut combined, &folds);

    let c6 = plane(6);
    let c6_bin: Vec<f32> = (0..npix)
        .map(|i| if c6[i] * gate[i] > 0.025 { 1.0 } else { 0.0 })
        .collect();
    let c6_cheek_blur = box_blur_reflect101_f32(&c6_bin, n, n, 21, 21);

    let (mut w_pou, organ_allow) = build_anatomical_pou_1024(f_pts);
    let w_ljw_ref = &w_pou[POU_IDX_LJW];
    let env_organ: Vec<f32> = (0..npix)
        .into_par_iter()
        .map(|i| {
            let cheek_env = if w_ljw_ref[i] > 0.1 {
                c6_cheek_blur[i] * gate[i]
            } else {
                0.0
            };
            (combined[i].max(cheek_env) * organ_allow[i]).clamp(0.0, 1.0)
        })
        .collect();

    refine_zone_ownership(&mut w_pou, &p_raw, &glabella, &folds, gate);
    std::array::from_fn(|zi| {
        w_pou[zi]
            .par_iter()
            .zip(&env_organ)
            .map(|(&w, &e)| ((w * e).clamp(0.0, 1.0) * 65535.0).round() as u16)
            .collect()
    })
}
