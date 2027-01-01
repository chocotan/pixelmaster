//! The source crop is in native pixels. Keep the 1536 template, 1024 model
//! and 512 eye protection grid distinct throughout alignment and reprojection.
use super::{
    filters::{box_blur_reflect101_f32, dilate_binary_u8},
    Points194, NOSTRIL_RING_IDX,
};
use crate::masks::hlf::fill_polygon_u8;
use crate::retouch::features::Context;
use anyhow::{ensure, Result};
use pm_ai::wrinkles_323::{WRINKLES_323_CANON, WRINKLES_323_SIDE};
use rayon::prelude::*;

pub(super) struct Alignment {
    pub rect: [u32; 4],
    pub points: Points194,
    to_template: Sim2D,
}

impl Alignment {
    pub fn fit(
        ctx: &Context,
        landmarks: &[[f32; 2]],
        template: &Points194,
        full: (u32, u32),
        mirrored: bool,
    ) -> Option<Self> {
        let mut pts: Points194 = [[0.0_f32; 2]; 194];
        if ctx.geometry.is_identity() {
            let sx = full.0 as f32 / ctx.analysis.source_width.max(1) as f32;
            let sy = full.1 as f32 / ctx.analysis.source_height.max(1) as f32;

            for (p, lm) in pts.iter_mut().zip(landmarks) {
                *p = [lm[0] * sx, lm[1] * sy];
            }
        } else {
            for (p, lm) in pts.iter_mut().zip(landmarks) {
                let (u, v) = ctx
                    .geometry
                    .source_to_output_norm(lm[0] + 0.5, lm[1] + 0.5)
                    .ok()?;
                *p = [u * full.0 as f32 - 0.5, v * full.1 as f32 - 0.5];
            }
        }
        if !pts.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        let rect = Sim2D::fit(&pts, template, mirrored).ok()?.roi(full)?;
        let [l, t, _, _] = rect;
        // Fit again in crop-local f32 coordinates to preserve the native sampling grid.
        let local_pts = pts.map(|[x, y]| [x - l as f32, y - t as f32]);
        let to_template = Sim2D::fit(&local_pts, template, mirrored).ok()?;
        let points = local_pts.map(|p| to_template.project(p));
        if !points.iter().flatten().all(|v| v.is_finite()) {
            return None;
        }
        Some(Self {
            rect,
            points,
            to_template,
        })
    }

    pub fn size(&self) -> (usize, usize) {
        let [l, t, r, b] = self.rect;
        ((r - l) as usize, (b - t) as usize)
    }

    pub fn transform_bits(&self) -> [u64; 5] {
        let mat = self.to_template;
        [mat.a, mat.b, mat.x_sign, mat.tx, mat.ty].map(f64::to_bits)
    }

    pub fn model_inputs(&self, roi_src: &[u8], skin_roi_u8: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let (rw, rh) = self.size();
        let back = self.to_template.inverse();
        let n = WRINKLES_323_CANON;
        let m = WRINKLES_323_SIDE;
        let face = warp_affine_u8(roi_src, rw, rh, 3, n, n, back);
        let mut support = warp_affine_u8(skin_roi_u8, rw, rh, 1, n, n, back);
        let nostrils = NOSTRIL_RING_IDX.map(|i| self.points[i]);
        fill_polygon_u8(&mut support, n, n, &nostrils, 0);
        (
            resize_linear_u8(&face, n, n, m, m, 3),
            resize_linear_u8(&support, n, n, m, m, 1),
        )
    }

    pub fn eye_mask(&self) -> Vec<f32> {
        let (rw, rh) = self.size();
        build_landmark_eye_512(&self.points, self.to_template, rw, rh)
    }

    pub fn project_delta(
        &self,
        residual: &[f32],
        mask: &[u16],
        eye_mask: &[f32],
        skin_gate: &[f32],
    ) -> Vec<i16> {
        let (rw, rh) = self.size();
        let mat = self.to_template;
        // `mat_1024` maps native ROI `(x, y)` directly to `1024x1024` model grid (`1536 -> 1024` is `* 2/3`).
        let s1024 = WRINKLES_323_SIDE as f64 / WRINKLES_323_CANON as f64;
        let mat_1024 = Sim2D {
            a: mat.a * s1024,
            b: mat.b * s1024,
            x_sign: mat.x_sign,
            tx: mat.tx * s1024,
            ty: mat.ty * s1024,
        };

        warp_zone_delta_q16(residual, mask, mat_1024, rw, rh, eye_mask, skin_gate)
    }
}

#[derive(Clone, Copy)]
struct Sim2D {
    a: f64,
    b: f64,
    // The first column of the linear part is x_sign * [a, b].
    // Landmark indices retain their source-side identity under a crop flip.
    x_sign: f64,
    tx: f64,
    ty: f64,
}

impl Sim2D {
    fn fit(src: &Points194, dst: &Points194, mirrored: bool) -> Result<Self> {
        let x_sign = if mirrored { -1.0 } else { 1.0 };
        let mean = |p: &Points194, c: usize| p.iter().map(|q| f64::from(q[c])).sum::<f64>() / 194.0;
        let (sx, sy, dx, dy) = (mean(src, 0), mean(src, 1), mean(dst, 0), mean(dst, 1));
        let (mut xx, mut yy, mut dot, mut cross) = (0.0, 0.0, 0.0, 0.0);
        for (s, t) in src.iter().zip(dst) {
            let (x, y) = (x_sign * (f64::from(s[0]) - sx), f64::from(s[1]) - sy);
            let (u, v) = (f64::from(t[0]) - dx, f64::from(t[1]) - dy);
            xx += x * x;
            yy += y * y;
            dot += x * u + y * v;
            cross += x * v - y * u;
        }
        let var = xx + yy;
        ensure!(var > 1e-8, "WrinklesMain323 degenerate 194 landmarks");
        let (a, b) = (dot / var, cross / var);
        let det = a * a + b * b;
        ensure!(
            det.is_finite() && det > 1e-12,
            "WrinklesMain323 singular similarity"
        );
        Ok(Self {
            a,
            b,
            x_sign,
            tx: dx - a * x_sign * sx + b * sy,
            ty: dy - b * x_sign * sx - a * sy,
        })
    }

    #[inline]
    fn inverse(self) -> Self {
        let det = self.a * self.a + self.b * self.b;
        let (a, b) = (self.a / det, -self.x_sign * self.b / det);
        Self {
            a,
            b,
            x_sign: self.x_sign,
            tx: -a * self.x_sign * self.tx + b * self.ty,
            ty: -b * self.x_sign * self.tx - a * self.ty,
        }
    }

    #[inline]
    fn project(self, [x, y]: [f32; 2]) -> [f32; 2] {
        self.apply(f64::from(x), f64::from(y)).map(|v| v as f32)
    }

    #[inline]
    fn apply(self, x: f64, y: f64) -> [f64; 2] {
        let x = self.x_sign * x;
        [
            self.a * x - self.b * y + self.tx,
            self.b * x + self.a * y + self.ty,
        ]
    }

    fn roi(self, full: (u32, u32)) -> Option<[u32; 4]> {
        let inv = self.inverse();
        let side = WRINKLES_323_CANON as f64;
        let (mut x0, mut y0, mut x1, mut y1) = (i64::MAX, i64::MAX, i64::MIN, i64::MIN);
        for (cx, cy) in [(0.0, 0.0), (side, 0.0), (0.0, side), (side, side)] {
            let [px, py] = inv.apply(cx, cy);
            x0 = x0.min(px.floor() as i64);
            y0 = y0.min(py.floor() as i64);
            x1 = x1.max(px.ceil() as i64 + 1);
            y1 = y1.max(py.ceil() as i64 + 1);
        }
        let l = x0.clamp(0, full.0 as i64 - 1) as u32;
        let t = y0.clamp(0, full.1 as i64 - 1) as u32;
        let r = x1.clamp(0, full.0 as i64 - 1) as u32;
        let b = y1.clamp(0, full.1 as i64 - 1) as u32;
        if r.saturating_sub(l) < 10 || b.saturating_sub(t) < 10 {
            return None;
        }
        Some([l, t, r, b])
    }
}

fn warp_affine_u8(
    src: &[u8],
    sw: usize,
    sh: usize,
    ch: usize,
    dst_w: usize,
    dst_h: usize,
    dst_to_src: Sim2D,
) -> Vec<u8> {
    let mut out = vec![0u8; dst_w * dst_h * ch];
    let sw_i = sw as isize;
    let sh_i = sh as isize;
    out.par_chunks_exact_mut(dst_w * ch)
        .enumerate()
        .for_each(|(y, row)| {
            let yf = y as f64;
            for x in 0..dst_w {
                let [sx, sy] = dst_to_src.apply(x as f64, yf);
                if sx < -1.0 || sy < -1.0 || sx > sw as f64 || sy > sh as f64 {
                    continue;
                }
                let x0 = sx.floor() as isize;
                let y0 = sy.floor() as isize;
                let fx = (sx - x0 as f64) as f32;
                let fy = (sy - y0 as f64) as f32;
                let w00 = (1.0 - fx) * (1.0 - fy);
                let w10 = fx * (1.0 - fy);
                let w01 = (1.0 - fx) * fy;
                let w11 = fx * fy;
                let get = |px: isize, py: isize, c: usize| -> f32 {
                    if px >= 0 && px < sw_i && py >= 0 && py < sh_i {
                        f32::from(src[(py as usize * sw + px as usize) * ch + c])
                    } else {
                        0.0
                    }
                };
                for c in 0..ch {
                    let v = get(x0, y0, c) * w00
                        + get(x0 + 1, y0, c) * w10
                        + get(x0, y0 + 1, c) * w01
                        + get(x0 + 1, y0 + 1, c) * w11;
                    row[x * ch + c] = v.round().clamp(0.0, 255.0) as u8;
                }
            }
        });
    out
}

fn resize_linear_u8(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize, ch: usize) -> Vec<u8> {
    let mut out = vec![0u8; dw * dh * ch];
    let sx_r = sw as f64 / dw as f64;
    let sy_r = sh as f64 / dh as f64;
    let sw_m = (sw - 1) as isize;
    let sh_m = (sh - 1) as isize;
    out.par_chunks_exact_mut(dw * ch)
        .enumerate()
        .for_each(|(y, row)| {
            let fy = (y as f64 + 0.5) * sy_r - 0.5;
            let y0 = (fy.floor() as isize).clamp(0, sh_m) as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let wy = (fy - fy.floor()).clamp(0.0, 1.0) as f32;
            let wy0 = 1.0 - wy;
            for x in 0..dw {
                let fx = (x as f64 + 0.5) * sx_r - 0.5;
                let x0 = (fx.floor() as isize).clamp(0, sw_m) as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let wx = (fx - fx.floor()).clamp(0.0, 1.0) as f32;
                let wx0 = 1.0 - wx;
                let i00 = (y0 * sw + x0) * ch;
                let i10 = (y0 * sw + x1) * ch;
                let i01 = (y1 * sw + x0) * ch;
                let i11 = (y1 * sw + x1) * ch;
                for c in 0..ch {
                    let top = f32::from(src[i00 + c]) * wx0 + f32::from(src[i10 + c]) * wx;
                    let bot = f32::from(src[i01 + c]) * wx0 + f32::from(src[i11 + c]) * wx;
                    row[x * ch + c] = (top * wy0 + bot * wy).round().clamp(0.0, 255.0) as u8;
                }
            }
        });
    out
}

/// Build landmark eye protection mask in `512x512` ROI space (`build_landmark_eye_mask_512`).
fn build_landmark_eye_512(f_pts: &Points194, mat: Sim2D, rw: usize, rh: usize) -> Vec<f32> {
    let mut canvas = vec![0u8; WRINKLES_323_CANON * WRINKLES_323_CANON];
    fill_polygon_u8(
        &mut canvas,
        WRINKLES_323_CANON,
        WRINKLES_323_CANON,
        &f_pts[18..26],
        255,
    );
    fill_polygon_u8(
        &mut canvas,
        WRINKLES_323_CANON,
        WRINKLES_323_CANON,
        &f_pts[36..44],
        255,
    );
    // Warp 1536 canvas -> 512x512 ROI grid in one pass: `(x512, y512) -> (x_roi, y_roi) -> (x1536, y1536)`.
    let sx = rw as f64 / 512.0;
    let sy = rh as f64 / 512.0;
    let mut e512 = vec![0u8; 512 * 512];
    e512.par_chunks_exact_mut(512)
        .enumerate()
        .for_each(|(y, row)| {
            let ry = (y as f64 + 0.5) * sy - 0.5;
            for (x, value) in row.iter_mut().enumerate() {
                let rx = (x as f64 + 0.5) * sx - 0.5;
                let [cx, cy] = mat.apply(rx, ry);
                let ix = cx.round() as isize;
                let iy = cy.round() as isize;
                if ix >= 0
                    && ix < WRINKLES_323_CANON as isize
                    && iy >= 0
                    && iy < WRINKLES_323_CANON as isize
                    && canvas[iy as usize * WRINKLES_323_CANON + ix as usize] > 16
                {
                    *value = 1;
                }
            }
        });
    let dil = dilate_binary_u8(&e512, 512, 512, 11);
    let dil_f: Vec<f32> = dil.into_iter().map(f32::from).collect();
    box_blur_reflect101_f32(&dil_f, 512, 512, 11, 11)
}

/// Warp `residual_1024 * mask_1024` directly from `1024x1024` to native ROI `(rw, rh)` with
/// Bias-80 clamp, eye protection, and non-skin semantic gate, quantized to `1/16 u8` fixed-point `i16`.
fn warp_zone_delta_q16(
    residual: &[f32],
    mask_q16: &[u16],
    mat_1024: Sim2D,
    rw: usize,
    rh: usize,
    eye_512: &[f32],
    skin_gate: &[f32],
) -> Vec<i16> {
    let n = WRINKLES_323_SIDE;
    let inv_u16 = 1.0_f32 / 65535.0_f32;
    let mut masked_res = vec![0.0_f32; n * n * 3];
    masked_res
        .par_chunks_exact_mut(n * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let m_row = &mask_q16[y * n..(y + 1) * n];
            let r_row = &residual[y * n * 3..(y + 1) * n * 3];
            for (x, &mq) in m_row.iter().enumerate() {
                if mq != 0 {
                    let m = f32::from(mq) * inv_u16;
                    let k = x * 3;
                    row[k] = r_row[k] * m;
                    row[k + 1] = r_row[k + 1] * m;
                    row[k + 2] = r_row[k + 2] * m;
                }
            }
        });

    let mut out = vec![0i16; rw * rh * 3];
    let ex_s = 512.0 / rw.max(1) as f64;
    let ey_s = 512.0 / rh.max(1) as f64;
    let n_i = n as isize;
    out.par_chunks_exact_mut(rw * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let yf = y as f64;
            let ey = (((yf + 0.5) * ey_s - 0.5).round() as isize).clamp(0, 511) as usize;
            let s_row = &skin_gate[y * rw..(y + 1) * rw];
            for (x, &sg) in s_row.iter().enumerate() {
                if sg <= 1e-4 {
                    continue;
                }
                let [ux, uy] = mat_1024.apply(x as f64, yf);
                if ux < -1.0 || uy < -1.0 || ux > n as f64 || uy > n as f64 {
                    continue;
                }
                let x0 = ux.floor() as isize;
                let y0 = uy.floor() as isize;
                let fx = (ux - x0 as f64) as f32;
                let fy = (uy - y0 as f64) as f32;
                let w00 = (1.0 - fx) * (1.0 - fy);
                let w10 = fx * (1.0 - fy);
                let w01 = (1.0 - fx) * fy;
                let w11 = fx * fy;
                let get = |px: isize, py: isize, c: usize| -> f32 {
                    if px >= 0 && px < n_i && py >= 0 && py < n_i {
                        masked_res[(py as usize * n + px as usize) * 3 + c]
                    } else {
                        0.0
                    }
                };
                let ex = (((x as f64 + 0.5) * ex_s - 0.5).round() as isize).clamp(0, 511) as usize;
                let prot = (1.0 - eye_512[ey * 512 + ex]).clamp(0.0, 1.0) * sg;
                if prot <= 1e-4 {
                    continue;
                }
                let k = x * 3;
                for c in 0..3 {
                    let d = (get(x0, y0, c) * w00
                        + get(x0 + 1, y0, c) * w10
                        + get(x0, y0 + 1, c) * w01
                        + get(x0 + 1, y0 + 1, c) * w11)
                        .clamp(-80.0, 175.0)
                        * prot;
                    row[k + c] = (d * 16.0).round().clamp(-32000.0, 32000.0) as i16;
                }
            }
        });
    out
}
