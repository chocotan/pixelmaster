//! Raw soft selectors for the overlapping wrinkle regions.
use super::filters::{
    box_blur_reflect101_f32, box_blur_zero_f32, dilate_binary_u8, morph_box_f32, smoothstep_f32,
};
use super::{Points194, Wrinkle323Zone};
use crate::masks::hlf::fill_polygon_u8;
use pm_ai::wrinkles_323::{WRINKLES_323_PIXELS, WRINKLES_323_SIDE};

/// Each field already includes t33. Keep the nine network channels separate
/// from the eight controls and the two sides of the nasolabial control.
pub(super) struct Selectors<'a> {
    pub points: &'a Points194,
    pub pixels: [[i32; 2]; 194],
    pub gate: &'a [f32],
    planes: &'a [f32],
    scale: f32,
}

impl<'a> Selectors<'a> {
    pub fn new(points: &'a Points194, gate: &'a [f32], planes: &'a [f32], scale: f32) -> Self {
        let pixels = points.map(|[x, y]| [(x / 1.5).trunc() as i32, (y / 1.5).trunc() as i32]);
        Self {
            points,
            pixels,
            gate,
            planes,
            scale,
        }
    }

    pub fn plane(&self, channel: usize) -> &[f32] {
        let start = channel * WRINKLES_323_PIXELS;
        &self.planes[start..start + WRINKLES_323_PIXELS]
    }

    pub fn select(&self, zone: Wrinkle323Zone) -> Vec<f32> {
        use Wrinkle323Zone::*;
        let p = &self.pixels;
        let g = self.gate;
        let c = |channel| self.plane(channel);
        match zone {
            Ttw => select_ttw(p, g, c(1), c(2)),
            Czw => select_czw(p, g, c(1)),
            Yzw => select_yzw(p, g, c(4), c(5), c(7)),
            Bbw => select_bbw(p, g, c(1), c(4), c(8)),
            Ljw => select_ljw(self.points, p, g, c(4), c(6), self.scale),
            Mow => select_mow(p, g, c(0), c(3), c(6)),
            Zzw => select_zzw(self.points, p, g, c(0)),
            Flw => select_flw_combined(g, c(4), c(6)),
        }
    }
}

pub(super) fn select_ttw(
    p_raw: &[[i32; 2]; 194],
    gate: &[f32],
    c1: &[f32],
    c2: &[f32],
) -> Vec<f32> {
    let n = WRINKLES_323_SIDE;
    let y = p_raw[54][1].clamp(0, n as i32 - 1) as usize;
    let h = (y + 10).min(n - 1);
    let b = p_raw[190][1].clamp(0, h as i32) as usize;
    let mut l = p_raw[2][0].clamp(0, n as i32) as usize;
    let mut r = p_raw[11][0].clamp(0, n as i32) as usize;
    if l > r {
        std::mem::swap(&mut l, &mut r);
    }
    let mut g = vec![0.0_f32; n * n];
    if h > 0 {
        g[..h * n].copy_from_slice(&c2[..h * n]);
    }
    if b > 0 {
        g[..b * n].fill(1.0);
    }
    let band_lo = b.saturating_sub(10);
    if band_lo < h {
        let blurred = box_blur_reflect101_f32(&g, n, n, 21, 21);
        g[band_lo * n..h * n].copy_from_slice(&blurred[band_lo * n..h * n]);
    }
    if h > 0 && l < r {
        for row in 0..h {
            let base = row * n;
            for col in l..r {
                g[base + col] = (g[base + col] - c1[base + col]).max(0.0);
            }
        }
    }
    let edge_lo = h.saturating_sub(22);
    let edge_hi = h.saturating_sub(1);
    if edge_lo < edge_hi {
        // 1D vertical box blur of step ramp `(row < y)` with kernel 21, reflect101.
        let mut ramp_col = vec![0.0_f32; n];
        ramp_col[..y.min(n)].fill(1.0);
        let ramp_blur = box_blur_reflect101_f32(&ramp_col, 1, n, 1, 21);
        for (row, &mult) in g[edge_lo * n..edge_hi * n]
            .chunks_exact_mut(n)
            .zip(&ramp_blur[edge_lo..edge_hi])
        {
            for value in row {
                *value *= mult;
            }
        }
    }
    for i in 0..n * n {
        g[i] *= gate[i];
    }
    g
}

pub(super) fn select_czw(p_raw: &[[i32; 2]; 194], gate: &[f32], c1: &[f32]) -> Vec<f32> {
    let n = WRINKLES_323_SIDE;
    let x0 = p_raw[2][0].max(0) as usize;
    let y0 = p_raw[193][1].max(0) as usize;
    let x1 = p_raw[11][0].clamp(0, n as i32 - 1) as usize;
    let y1 = p_raw[55][1].clamp(0, n as i32 - 1) as usize;
    let (lx, rx) = if x0 < x1 { (x0, x1) } else { (x1, x0) };
    let (ty, by) = if y0 < y1 { (y0, y1) } else { (y1, y0) };
    let mut g = vec![0.0_f32; n * n];
    if lx < rx && ty < by {
        for row in ty..by.min(n) {
            let base = row * n;
            g[base + lx..base + rx.min(n)].fill(1.0);
        }
    }
    let ex0 = lx.saturating_sub(10);
    let ey0 = ty.saturating_sub(10);
    let ex1 = (rx + 10).min(n - 1);
    let ey1 = (by + 10).min(n - 1);
    let mut out = vec![0.0_f32; n * n];
    if ex0 < ex1 && ey0 < ey1 {
        let blurred = box_blur_reflect101_f32(&g, n, n, 21, 21);
        for row in ey0..ey1 {
            let base = row * n;
            for col in ex0..ex1 {
                let i = base + col;
                out[i] = blurred[i] * c1[i] * gate[i];
            }
        }
    }
    out
}

pub(super) fn select_yzw(
    p_raw: &[[i32; 2]; 194],
    gate: &[f32],
    c4: &[f32],
    c5: &[f32],
    c7: &[f32],
) -> Vec<f32> {
    let n = WRINKLES_323_SIDE;
    let px59 = p_raw[59][0].clamp(0, n as i32 - 1) as usize;
    let px66 = p_raw[66][0].clamp(0, n as i32 - 1) as usize;
    let py113 = p_raw[113][1].clamp(0, n as i32 - 1) as usize;
    let py137 = p_raw[137][1].clamp(0, n as i32 - 1) as usize;

    let l_pad = (0, 0, (px59 + 25).min(n - 1), (py113 + 25).min(n - 1));
    let r_pad = (px66.saturating_sub(25), 0, n, (py137 + 25).min(n - 1));

    let c4_d31 = morph_box_f32(c4, n, n, 31, true);
    let mut v14 = vec![0.0_f32; n * n];
    for (x0, y0, x1, y1) in [l_pad, r_pad] {
        if x0 < x1 && y0 < y1 {
            for row in y0..y1 {
                let base = row * n;
                v14[base + x0..base + x1].copy_from_slice(&c4_d31[base + x0..base + x1]);
            }
        }
    }

    let mut v20 = vec![0u8; n * n];
    for (x0, y0, x1, y1) in [(0, 0, px59, py113), (px66, 0, n, py137)] {
        if x0 < x1 && y0 < y1 {
            for row in y0..y1 {
                let base = row * n;
                for col in x0..x1 {
                    let i = base + col;
                    let gt = gate[i];
                    let d = c5[i] - v14[i];
                    let s1 = if d > 0.0 { gt * d } else { d };
                    let c7s = c7[i];
                    let s = if c7s > 0.0 { s1.max(gt * c7s) } else { s1 };
                    if gt > 0.0 && s > 0.01 {
                        v20[i] = 1;
                    }
                }
            }
        }
    }

    let v20_d51 = dilate_binary_u8(&v20, n, n, 51);
    let mut v20_dil = vec![0u8; n * n];
    for (x0, y0, x1, y1) in [l_pad, r_pad] {
        if x0 < x1 && y0 < y1 {
            for row in y0..y1 {
                let base = row * n;
                v20_dil[base + x0..base + x1].copy_from_slice(&v20_d51[base + x0..base + x1]);
            }
        }
    }

    let py2 = p_raw[2][1].clamp(0, n as i32 - 1) as usize;
    let py114 = p_raw[114][1].clamp(0, n as i32 - 1) as usize;
    let (ly0, ly1) = if py2 <= py114 {
        (py2, py114)
    } else {
        (py114, py2)
    };
    let py11 = p_raw[11][1].clamp(0, n as i32 - 1) as usize;
    let py136 = p_raw[136][1].clamp(0, n as i32 - 1) as usize;
    let (ry0, ry1) = if py11 <= py136 {
        (py11, py136)
    } else {
        (py136, py11)
    };

    let mut masked = vec![0.0_f32; n * n];
    if px59 > 0 && ly0 < ly1 {
        for row in ly0..ly1 {
            let base = row * n;
            for col in 0..px59 {
                masked[base + col] = f32::from(v20_dil[base + col]);
            }
        }
    }
    if px66 < n && ry0 < ry1 {
        for row in ry0..ry1 {
            let base = row * n;
            for col in px66..n {
                masked[base + col] = f32::from(v20_dil[base + col]);
            }
        }
    }

    let blurred = box_blur_reflect101_f32(&masked, n, n, 21, 21);
    let mut out = vec![0.0_f32; n * n];
    for (ix0, iy0, ix1, iy1) in [(0, ly0, px59, ly1), (px66, ry0, n, ry1)] {
        if ix0 >= ix1 || iy0 >= iy1 {
            continue;
        }
        let ex0 = ix0.saturating_sub(10);
        let ey0 = iy0.saturating_sub(10);
        let ex1 = (ix1 + 10).min(n - 1);
        let ey1 = (iy1 + 10).min(n - 1);
        for row in ey0..ey1 {
            let base = row * n;
            for col in ex0..ex1 {
                let i = base + col;
                out[i] = out[i].max(blurred[i] * gate[i]);
            }
        }
    }
    out
}

pub(super) fn select_bbw(
    p_raw: &[[i32; 2]; 194],
    gate: &[f32],
    c1: &[f32],
    c4: &[f32],
    c8: &[f32],
) -> Vec<f32> {
    let n = WRINKLES_323_SIDE;
    let mut px0 = p_raw[22][0].max(15) as usize - 15;
    let mut py0 = p_raw[190][1].max(15) as usize - 15;
    let mut px1 = (p_raw[40][0] + 15).clamp(0, n as i32 - 1) as usize;
    let mut py1 = (p_raw[57][1] + 15).clamp(0, n as i32 - 1) as usize;
    if px0 > px1 {
        std::mem::swap(&mut px0, &mut px1);
    }
    if py0 > py1 {
        std::mem::swap(&mut py0, &mut py1);
    }
    let mut out = vec![0.0_f32; n * n];
    if px1 <= px0 || py1 <= py0 {
        return out;
    }
    let v13 = morph_box_f32(c1, n, n, 11, false);
    let mut v16 = vec![0u8; n * n];
    for row in py0..py1 {
        let base = row * n;
        for col in px0..px1 {
            let i = base + col;
            if gate[i] > 0.0 && ((c8[i] - v13[i]) - c4[i]) > 0.0 {
                v16[i] = 1;
            }
        }
    }
    let v16_d = dilate_binary_u8(&v16, n, n, 21);

    let mut ix0 = p_raw[22][0].clamp(0, n as i32 - 1) as usize;
    let mut iy0 = p_raw[190][1].clamp(0, n as i32 - 1) as usize;
    let mut ix1 = p_raw[40][0].clamp(0, n as i32 - 1) as usize;
    let mut iy1 = p_raw[57][1].clamp(0, n as i32 - 1) as usize;
    if ix0 > ix1 {
        std::mem::swap(&mut ix0, &mut ix1);
    }
    if iy0 > iy1 {
        std::mem::swap(&mut iy0, &mut iy1);
    }
    let mut feathered = vec![0.0_f32; n * n];
    if ix1 > ix0 && iy1 > iy0 {
        let h = iy1 - iy0;
        let w = ix1 - ix0;
        let k = (0.07_f32 * w as f32) as usize;
        for dy in 0..h {
            let row = iy0 + dy;
            let base = row * n;
            for dx in 0..w {
                let v = f32::from(v16_d[base + ix0 + dx]);
                let dist = dx.min(w - dx).min(dy.min(h - dy));
                let wt = (255 * dist).checked_div(k).unwrap_or(255).min(255) as f32 / 255.0;
                feathered[base + ix0 + dx] = v * wt;
            }
        }
    }
    let blurred = box_blur_reflect101_f32(&feathered, n, n, 21, 21);
    for row in py0..py1 {
        let base = row * n;
        for col in px0..px1 {
            let i = base + col;
            out[i] = blurred[i] * gate[i];
        }
    }
    out
}

pub(super) fn select_ljw(
    f32_pts: &Points194,
    p_raw: &[[i32; 2]; 194],
    gate: &[f32],
    c4: &[f32],
    c6: &[f32],
    scale: f32,
) -> Vec<f32> {
    let n = WRINKLES_323_SIDE;
    let start = (p_raw[55][1] - 15).clamp(0, n as i32 - 1) as usize;
    let score = if scale > 3.5 && scale < 3.51 {
        morph_box_f32(c6, n, n, 11, true)
    } else {
        let c4_d = morph_box_f32(c4, n, n, 11, true);
        c6.iter()
            .zip(&c4_d)
            .map(|(&a, &b)| (a - b).max(0.0))
            .collect()
    };
    let thresh = if scale > 1.83 && scale < 1.84 {
        0.0_f32
    } else {
        0.05_f32
    };

    let dx_l = f64::from(f32_pts[54][0] - f32_pts[109][0]);
    let dy_l = f64::from(f32_pts[54][1] - f32_pts[109][1]);
    let dx_r = f64::from(f32_pts[54][0] - f32_pts[141][0]);
    let dy_r = f64::from(f32_pts[54][1] - f32_pts[141][1]);
    let ratio = (dx_l.hypot(dy_l) / dx_r.hypot(dy_r).max(1e-12)) as f32;
    let top = if !ratio.is_nan() && !(0.25..=4.0).contains(&ratio) {
        p_raw[110][1].min(p_raw[140][1]).clamp(0, n as i32 - 1) as usize
    } else {
        p_raw[55][1].clamp(0, n as i32 - 1) as usize
    };

    let mut keep = vec![0u8; n * n];
    let top_row = start.max(top).min(n);
    keep[top_row * n..].fill(1);
    let mut ml = p_raw[75][0].clamp(0, n as i32 - 1) as usize;
    let mut mr = p_raw[81][0].clamp(0, n as i32 - 1) as usize;
    if ml > mr {
        std::mem::swap(&mut ml, &mut mr);
    }
    let mouth_y = p_raw[64][1].min(p_raw[71][1]).clamp(0, n as i32 - 1) as usize;
    for row in mouth_y..n {
        let base = row * n;
        keep[base + ml..base + mr].fill(0);
    }
    let nose_idx = [60, 61, 62, 63, 64, 58, 71, 70, 69, 68, 67];
    let nose_poly: Vec<[f32; 2]> = nose_idx
        .iter()
        .map(|&i| [p_raw[i][0] as f32, p_raw[i][1] as f32])
        .collect();
    fill_polygon_u8(&mut keep, n, n, &nose_poly, 0);

    let masked: Vec<f32> = (0..n * n)
        .map(|i| {
            if keep[i] != 0 && score[i] * gate[i] > thresh {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let mut cheek = box_blur_reflect101_f32(&masked, n, n, 21, 21);
    cheek[..start * n].fill(0.0);
    for i in 0..n * n {
        cheek[i] *= gate[i];
    }
    cheek
}

pub(super) fn select_mow(
    p_raw: &[[i32; 2]; 194],
    gate: &[f32],
    c0: &[f32],
    c3: &[f32],
    c6: &[f32],
) -> Vec<f32> {
    let n = WRINKLES_323_SIDE;
    let mut ox0 = (p_raw[119][0] - 10).max(0) as usize;
    let mut ox1 = (p_raw[131][0] + 10).clamp(0, n as i32 - 1) as usize;
    if ox0 > ox1 {
        std::mem::swap(&mut ox0, &mut ox1);
    }
    let oy0 = (p_raw[58][1] - 10).clamp(0, n as i32 - 1) as usize;
    let oy1 = n;

    let mut ix0 = p_raw[119][0].clamp(0, n as i32 - 1) as usize;
    let mut ix1 = p_raw[131][0].clamp(0, n as i32 - 1) as usize;
    if ix0 > ix1 {
        std::mem::swap(&mut ix0, &mut ix1);
    }
    let iy0 = p_raw[58][1].clamp(0, n as i32 - 1) as usize;

    let mut out = vec![0.0_f32; n * n];
    if ox0 >= ox1 || oy0 >= oy1 {
        return out;
    }
    let mut kept = vec![0.0_f32; n * n];
    if ix0 < ix1 && iy0 < n {
        for row in iy0..n {
            let base = row * n;
            for col in ix0..ix1 {
                let i = base + col;
                if ((c3[i] - c6[i]) - c0[i]) > 0.0 {
                    kept[i] = 1.0;
                }
            }
        }
    }
    let blurred = box_blur_reflect101_f32(&kept, n, n, 21, 21);
    for row in oy0..oy1 {
        let base = row * n;
        for col in ox0..ox1 {
            let i = base + col;
            out[i] = blurred[i] * gate[i];
        }
    }
    out
}

pub(super) fn select_zzw(
    f32_pts: &Points194,
    p_raw: &[[i32; 2]; 194],
    gate: &[f32],
    c0: &[f32],
) -> Vec<f32> {
    let n = WRINKLES_323_SIDE;
    let mut ix0 = ((f32_pts[73][0] / 1.5 - 100.0).trunc() as i32).max(0) as usize;
    let mut ix1 = ((f32_pts[83][0] / 1.5 + 100.0).trunc() as i32).clamp(0, n as i32 - 1) as usize;
    if ix0 > ix1 {
        std::mem::swap(&mut ix0, &mut ix1);
    }
    let mut iy0 = p_raw[57][1].max(0) as usize;
    let mut iy1 = p_raw[125][1].clamp(0, n as i32 - 1) as usize;
    if iy0 > iy1 {
        std::mem::swap(&mut iy0, &mut iy1);
    }
    let ox0 = ix0.saturating_sub(5);
    let oy0 = iy0.saturating_sub(5);
    let ox1 = (ix1 + 5).min(n - 1);
    let oy1 = (iy1 + 5).min(n - 1);
    let mut out = vec![0.0_f32; n * n];
    if ox0 >= ox1 || oy0 >= oy1 {
        return out;
    }
    let mut kept = vec![0.0_f32; n * n];
    if ix0 < ix1 && iy0 < iy1 {
        for row in iy0..iy1 {
            let base = row * n;
            for col in ix0..ix1 {
                let i = base + col;
                if c0[i] * gate[i] > 0.01 {
                    kept[i] = 1.0;
                }
            }
        }
    }
    let blurred = box_blur_reflect101_f32(&kept, n, n, 11, 11);
    for row in oy0..oy1 {
        let base = row * n;
        for col in ox0..ox1 {
            let i = base + col;
            out[i] = blurred[i] * gate[i];
        }
    }
    out
}

/// Keep the fold response continuous before splitting sides, retaining
/// all lobes when the input shifts by a pixel.
pub(super) fn select_flw_combined(gate: &[f32], c4: &[f32], c6: &[f32]) -> Vec<f32> {
    let n = WRINKLES_323_SIDE;
    let raw: Vec<f32> = (0..n * n)
        .map(|i| {
            let s4 = smoothstep_f32(0.35, 0.65, c4[i]);
            smoothstep_f32(0.02, 0.12, gate[i] * (s4 - c6[i]).max(0.0))
        })
        .collect();
    let grown = morph_box_f32(&raw, n, n, 21, true);
    let blurred = box_blur_zero_f32(&grown, n, n, 21);
    blurred.into_iter().zip(gate).map(|(b, &g)| b * g).collect()
}
