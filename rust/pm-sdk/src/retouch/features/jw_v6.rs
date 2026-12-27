//! Native JW v6 1:1 dual-stage neck-wrinkle removal (`jw_m1.onnx` + `jw_m2.onnx`).
//!
//! 1:1 mirror of `ml/train/jw_1to1_teacher.py` & `ml/eval/jw/eval_jw_suite.py`:
//! 1. `+0.18*fh` downward-shifted square view (`384x384`) builds clean neck & protection masks
//!    (`NeckSkin` minus 3x3-dilated `Hair/Clothes/Accessory/Organs`, zeroed inside `POLY_IDS` face poly).
//! 2. Roll-normalized `1536x1280` canvas affine (`front_hd`) from `lm142` (`138-112` roll, `89-125` chin).
//! 3. `jw_m1` runs at `768x640` (`t100, t34` signed `[-1, 1]` -> `t14` att, `t59` clean RGB, `t18` route);
//!    `dlo = (t59 - small) * t14` is computed at `768x640` BEFORE bilinear upsample to `1536x1280`.
//! 4. Sparse `128x128` tiles where `t18 > 0.01` run in one batched `jw_m2` call; HF deltas add into `d_hd`.
//! 5. Single-gate `alpha_hd = (1 - blur25(protect_hd))` where `neck >= 16 && protect < 128`, inverse-warped
//!    to the native neck ROI with linear slider `strength ∈ [0, 1]` and `±1` quiet deadzone.

use super::*;
use crate::masks::hlf::fill_polygon_u8;
use anyhow::ensure;
use pm_ai::body_parser::FineSemantic;
use pm_ai::jw_v6::{
    self, JW_HD_H, JW_HD_W, JW_M1_H, JW_M1_PIXELS, JW_M1_W, JW_M2_ATT, JW_M2_TILE, JW_ROUTE_H,
    JW_ROUTE_W, JW_ROUTE_THR,
};
use pm_render_contract::semantics::LocalToneSemantic as Sem;

const VIEW_SIDE: usize = 384;
const POLY_IDS: [usize; 8] = [108, 120, 110, 0, 9, 140, 130, 108];

#[derive(Clone, Copy)]
struct Affine2x3 {
    m: [[f64; 3]; 2],
}

impl Affine2x3 {
    #[inline]
    fn apply(&self, x: f64, y: f64) -> [f64; 2] {
        [
            self.m[0][0] * x + self.m[0][1] * y + self.m[0][2],
            self.m[1][0] * x + self.m[1][1] * y + self.m[1][2],
        ]
    }

    fn compose(&self, rhs: &Self) -> Self {
        let a = &self.m;
        let b = &rhs.m;
        Self {
            m: [
                [
                    a[0][0] * b[0][0] + a[0][1] * b[1][0],
                    a[0][0] * b[0][1] + a[0][1] * b[1][1],
                    a[0][0] * b[0][2] + a[0][1] * b[1][2] + a[0][2],
                ],
                [
                    a[1][0] * b[0][0] + a[1][1] * b[1][0],
                    a[1][0] * b[0][1] + a[1][1] * b[1][1],
                    a[1][0] * b[0][2] + a[1][1] * b[1][2] + a[1][2],
                ],
            ],
        }
    }

    fn invert(&self) -> Option<Self> {
        let a = self.m[0][0];
        let b = self.m[0][1];
        let tx = self.m[0][2];
        let c = self.m[1][0];
        let d = self.m[1][1];
        let ty = self.m[1][2];
        let det = a * d - b * c;
        if !det.is_finite() || det.abs() < 1e-12 {
            return None;
        }
        let inv = 1.0 / det;
        let ia = d * inv;
        let ib = -b * inv;
        let ic = -c * inv;
        let id = a * inv;
        Some(Self {
            m: [
                [ia, ib, -(ia * tx + ib * ty)],
                [ic, id, -(ic * tx + id * ty)],
            ],
        })
    }
}

/// 3x3 square max dilation (`cv2.dilate(src, ones((3, 3)))`).
fn dilate_3x3_u8(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut tmp = vec![0u8; w * h];
    tmp.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let s = &src[y * w..(y + 1) * w];
        for x in 0..w {
            let mut m = s[x];
            if x > 0 {
                m = m.max(s[x - 1]);
            }
            if x + 1 < w {
                m = m.max(s[x + 1]);
            }
            row[x] = m;
        }
    });
    let mut out = vec![0u8; w * h];
    out.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for py in y0..=y1 {
            let t = &tmp[py * w..(py + 1) * w];
            for x in 0..w {
                if t[x] > row[x] {
                    row[x] = t[x];
                }
            }
        }
    });
    out
}

/// Binary morphological opening with `k x k` square kernel (`erode` then `dilate`).
fn morph_open_binary(src: &[u8], w: usize, h: usize, k: usize) -> Vec<u8> {
    let r = k / 2;
    if r == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let erode_pass = |input: &[u8]| -> Vec<u8> {
        let mut tmp = vec![0u8; w * h];
        for y in 0..h {
            let s = &input[y * w..(y + 1) * w];
            let d = &mut tmp[y * w..(y + 1) * w];
            for x in 0..w {
                let lo = x.saturating_sub(r);
                let hi = (x + r).min(w - 1);
                d[x] = u8::from(s[lo..=hi].iter().all(|&v| v != 0));
            }
        }
        let mut out = vec![0u8; w * h];
        for y in 0..h {
            let lo = y.saturating_sub(r);
            let hi = (y + r).min(h - 1);
            let d = &mut out[y * w..(y + 1) * w];
            for x in 0..w {
                let mut all_on = true;
                for py in lo..=hi {
                    if tmp[py * w + x] == 0 {
                        all_on = false;
                        break;
                    }
                }
                d[x] = u8::from(all_on);
            }
        }
        out
    };
    let dilate_pass = |input: &[u8]| -> Vec<u8> {
        let mut tmp = vec![0u8; w * h];
        for y in 0..h {
            let s = &input[y * w..(y + 1) * w];
            let d = &mut tmp[y * w..(y + 1) * w];
            for x in 0..w {
                let lo = x.saturating_sub(r);
                let hi = (x + r).min(w - 1);
                d[x] = u8::from(s[lo..=hi].iter().any(|&v| v != 0));
            }
        }
        let mut out = vec![0u8; w * h];
        for y in 0..h {
            let lo = y.saturating_sub(r);
            let hi = (y + r).min(h - 1);
            let d = &mut out[y * w..(y + 1) * w];
            for py in lo..=hi {
                let t = &tmp[py * w..(py + 1) * w];
                for x in 0..w {
                    d[x] |= t[x];
                }
            }
        }
        out
    };
    dilate_pass(&erode_pass(src))
}

/// Exact OpenCV `cv2.blur(src, (k, k), BORDER_REFLECT_101)` separable box blur in parallel.
fn box_blur_reflect101_u8_to_f32(src: &[u8], w: usize, h: usize, k: usize) -> Vec<f32> {
    let anchor = (k / 2) as isize;
    let inv = 1.0 / k as f32;
    let reflect = |mut i: isize, len: isize| -> usize {
        if len <= 1 {
            return 0;
        }
        while i < 0 || i >= len {
            i = if i < 0 { -i } else { 2 * len - i - 2 };
        }
        i as usize
    };
    let mut tmp = vec![0.0_f32; w * h];
    tmp.par_chunks_exact_mut(w)
        .zip(src.par_chunks_exact(w))
        .for_each(|(d, s)| {
            let mut sum = 0.0_f32;
            for i in 0..k {
                sum += f32::from(s[reflect(i as isize - anchor, w as isize)]);
            }
            for x in 0..w {
                d[x] = sum * inv;
                let add = s[reflect(x as isize + k as isize - anchor, w as isize)];
                let sub = s[reflect(x as isize - anchor, w as isize)];
                sum += f32::from(add) - f32::from(sub);
            }
        });
    let mut out_t = vec![0.0_f32; w * h];
    out_t.par_chunks_exact_mut(h).enumerate().for_each(|(x, col)| {
        let mut sum = 0.0_f32;
        for i in 0..k {
            sum += tmp[reflect(i as isize - anchor, h as isize) * w + x];
        }
        for y in 0..h {
            col[y] = sum * inv;
            let add = tmp[reflect(y as isize + k as isize - anchor, h as isize) * w + x];
            let sub = tmp[reflect(y as isize - anchor, h as isize) * w + x];
            sum += add - sub;
        }
    });
    let mut out = vec![0.0_f32; w * h];
    out.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            row[x] = out_t[x * h + y];
        }
    });
    out
}

/// Bilinear warp of `ch`-channel `u8` buffer using inverse mapping `dst -> src` (`BORDER_CONSTANT`).
fn warp_affine_u8(
    src: &[u8],
    sw: usize,
    sh: usize,
    ch: usize,
    dst_w: usize,
    dst_h: usize,
    dst_to_src: &Affine2x3,
    border: u8,
) -> Vec<u8> {
    let mut out = vec![border; dst_w * dst_h * ch];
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
                let tx = (sx - x0 as f64) as f32;
                let ty = (sy - y0 as f64) as f32;
                let itx = 1.0 - tx;
                let ity = 1.0 - ty;
                let weights = [
                    (x0, y0, itx * ity),
                    (x0 + 1, y0, tx * ity),
                    (x0, y0 + 1, itx * ty),
                    (x0 + 1, y0 + 1, tx * ty),
                ];
                let d = x * ch;
                for c in 0..ch {
                    let mut acc = 0.0_f32;
                    for &(px, py, w) in &weights {
                        let v = if px >= 0 && px < sw_i && py >= 0 && py < sh_i {
                            src[(py as usize * sw + px as usize) * ch + c]
                        } else {
                            border
                        };
                        acc += f32::from(v) * w;
                    }
                    row[d + c] = acc.round().clamp(0.0, 255.0) as u8;
                }
            }
        });
    out
}

/// Bilinear resize of `u8` buffer (`cv2.resize(..., INTER_LINEAR)` pixel-center convention).
fn resize_bilinear_u8_to_f32(
    src: &[u8],
    sw: usize,
    sh: usize,
    ch: usize,
    dw: usize,
    dh: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; dw * dh * ch];
    let sx_scale = sw as f64 / dw as f64;
    let sy_scale = sh as f64 / dh as f64;
    out.par_chunks_exact_mut(dw * ch)
        .enumerate()
        .for_each(|(y, row)| {
            let fy = ((y as f64 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f64);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let ty = (fy - y0 as f64) as f32;
            let ity = 1.0 - ty;
            for x in 0..dw {
                let fx = ((x as f64 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f64);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let tx = (fx - x0 as f64) as f32;
                let itx = 1.0 - tx;
                let i00 = (y0 * sw + x0) * ch;
                let i10 = (y0 * sw + x1) * ch;
                let i01 = (y1 * sw + x0) * ch;
                let i11 = (y1 * sw + x1) * ch;
                let w00 = itx * ity;
                let w10 = tx * ity;
                let w01 = itx * ty;
                let w11 = tx * ty;
                let d = x * ch;
                for c in 0..ch {
                    row[d + c] = f32::from(src[i00 + c]) * w00
                        + f32::from(src[i10 + c]) * w10
                        + f32::from(src[i01 + c]) * w01
                        + f32::from(src[i11 + c]) * w11;
                }
            }
        });
    out
}

/// Bilinear resize of interleaved 3-channel `f32` buffer (`cv2.resize(..., INTER_LINEAR)`).
fn resize_bilinear_f32_rgb(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; dw * dh * 3];
    let sx_scale = sw as f64 / dw as f64;
    let sy_scale = sh as f64 / dh as f64;
    out.par_chunks_exact_mut(dw * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let fy = ((y as f64 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f64);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let ty = (fy - y0 as f64) as f32;
            let ity = 1.0 - ty;
            for x in 0..dw {
                let fx = ((x as f64 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f64);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let tx = (fx - x0 as f64) as f32;
                let itx = 1.0 - tx;
                let i00 = (y0 * sw + x0) * 3;
                let i10 = (y0 * sw + x1) * 3;
                let i01 = (y1 * sw + x0) * 3;
                let i11 = (y1 * sw + x1) * 3;
                let w00 = itx * ity;
                let w10 = tx * ity;
                let w01 = itx * ty;
                let w11 = tx * ty;
                let d = x * 3;
                for c in 0..3 {
                    row[d + c] = src[i00 + c] * w00
                        + src[i10 + c] * w10
                        + src[i01 + c] * w01
                        + src[i11 + c] * w11;
                }
            }
        });
    out
}

struct ViewMasks {
    vx: f64,
    vy: f64,
    d: f64,
    neck_clean_384: Vec<u8>,
    protect_384: Vec<u8>,
    person_384: Vec<u8>,
}

fn build_view_masks(
    ctx: &Context,
    slot: usize,
    lm142: &[[f32; 2]],
    full: (u32, u32),
    cancel: &CancellationToken,
) -> Result<Option<ViewMasks>> {
    let (mut min_x, mut min_y) = (f32::INFINITY, f32::INFINITY);
    let (mut max_x, mut max_y) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    for p in lm142 {
        min_x = min_x.min(p[0]);
        min_y = min_y.min(p[1]);
        max_x = max_x.max(p[0]);
        max_y = max_y.max(p[1]);
    }
    let bw = (max_x - min_x).max(1.0) as f64;
    let bh = (max_y - min_y).max(1.0) as f64;
    let (fw, fh) = (full.0 as f64, full.1 as f64);
    let d = fw.min(fh).min((bw.max(bh) * 2.0).round().max(64.0));
    if d < 16.0 {
        return Ok(None);
    }
    let vx = ((min_x as f64 + max_x as f64 - d) * 0.5)
        .round()
        .clamp(0.0, (fw - d).max(0.0));
    let vy = ((min_y as f64 + max_y as f64 - d) * 0.5 + 0.18 * bh)
        .round()
        .clamp(0.0, (fh - d).max(0.0));

    let inv_s = d / VIEW_SIDE as f64;
    let scale_x = ctx.canvas.0 as f64 / fw;
    let scale_y = ctx.canvas.1 as f64 / fh;

    let mut neck_raw = vec![0u8; VIEW_SIDE * VIEW_SIDE];
    let mut person = vec![0u8; VIEW_SIDE * VIEW_SIDE];
    let mut hair_acc = vec![0u8; VIEW_SIDE * VIEW_SIDE];
    let mut organs = vec![0u8; VIEW_SIDE * VIEW_SIDE];
    let mut occ = vec![0u8; VIEW_SIDE * VIEW_SIDE];

    neck_raw
        .par_chunks_exact_mut(VIEW_SIDE)
        .zip(person.par_chunks_exact_mut(VIEW_SIDE))
        .zip(hair_acc.par_chunks_exact_mut(VIEW_SIDE))
        .zip(organs.par_chunks_exact_mut(VIEW_SIDE))
        .zip(occ.par_chunks_exact_mut(VIEW_SIDE))
        .enumerate()
        .try_for_each(
            |(y, ((((n_row, p_row), ha_row), o_row), occ_row))| -> Result<()> {
                if y & 31 == 0 {
                    cancel.check()?;
                }
                let full_y = vy + (y as f64 + 0.5) * inv_s;
                let cy = full_y * scale_y - 0.5;
                for x in 0..VIEW_SIDE {
                    let full_x = vx + (x as f64 + 0.5) * inv_s;
                    let cx = full_x * scale_x - 0.5;
                    let pt = ctx.semantic_point(cx, cy);
                    let nk = pt.mask(slot, Sem::NeckSkin.as_usize());
                    let pr = pt.mask(slot, Sem::WholePerson.as_usize());
                    let mut ha = 0.0_f32;
                    let mut org = 0.0_f32;
                    for owner in 0..ctx.slot_count() {
                        ha = ha
                            .max(pt.mask(owner, Sem::Hair.as_usize()))
                            .max(pt.mask(owner, Sem::Clothes.as_usize()))
                            .max(pt.fine_mask(owner, FineSemantic::EyeGlasses))
                            .max(pt.fine_mask(owner, FineSemantic::LeftHand))
                            .max(pt.fine_mask(owner, FineSemantic::RightHand))
                            .max(pt.fine_mask(owner, FineSemantic::LeftLowArm))
                            .max(pt.fine_mask(owner, FineSemantic::RightLowArm));
                        if owner != slot
                            && pt.mask(owner, Sem::WholePerson.as_usize()) >= 0.35
                        {
                            let competing = pt
                                .mask(owner, Sem::AllSkin.as_usize())
                                .max(pt.mask(owner, Sem::Hair.as_usize()))
                                .max(pt.mask(owner, Sem::Clothes.as_usize()));
                            ha = ha.max(competing);
                        }
                        for sem in [
                            Sem::Eyes,
                            Sem::Brows,
                            Sem::Lips,
                            Sem::Mouth,
                            Sem::Teeth,
                        ] {
                            org = (org + pt.mask(owner, sem.as_usize())).min(1.0);
                        }
                    }
                    n_row[x] = (nk * 255.0).round().clamp(0.0, 255.0) as u8;
                    p_row[x] = (pr * 255.0).round().clamp(0.0, 255.0) as u8;
                    let ha_u = (ha * 255.0).round().clamp(0.0, 255.0) as u8;
                    let org_u = (org * 255.0).round().clamp(0.0, 255.0) as u8;
                    ha_row[x] = ha_u;
                    o_row[x] = org_u;
                    occ_row[x] = ha_u.max(org_u);
                }
                Ok(())
            },
        )?;

    let guard = dilate_3x3_u8(&occ, VIEW_SIDE, VIEW_SIDE);
    let mut face_poly = vec![0u8; VIEW_SIDE * VIEW_SIDE];
    let scale_v = VIEW_SIDE as f64 / d;
    let poly_384: Vec<[f32; 2]> = POLY_IDS
        .iter()
        .map(|&id| {
            [
                ((lm142[id][0] as f64 - vx) * scale_v) as f32,
                ((lm142[id][1] as f64 - vy) * scale_v) as f32,
            ]
        })
        .collect();
    fill_polygon_u8(&mut face_poly, VIEW_SIDE, VIEW_SIDE, &poly_384, 255);

    let mut neck_clean_384 = vec![0u8; VIEW_SIDE * VIEW_SIDE];
    let mut protect_384 = vec![0u8; VIEW_SIDE * VIEW_SIDE];
    for i in 0..VIEW_SIDE * VIEW_SIDE {
        let non_person = if person[i] <= 128 { 255u8 } else { 0u8 };
        protect_384[i] = face_poly[i].max(organs[i]).max(hair_acc[i]).max(non_person);
        if person[i] > 180 && face_poly[i] == 0 {
            let g = f32::from(guard[i]) / 255.0;
            neck_clean_384[i] = (f32::from(neck_raw[i]) * (1.0 - g)).round().clamp(0.0, 255.0) as u8;
        }
    }

    Ok(Some(ViewMasks {
        vx,
        vy,
        d,
        neck_clean_384,
        protect_384,
        person_384: person,
    }))
}

fn compute_jw_affine(lm142: &[[f32; 2]], masks: &ViewMasks) -> Option<Affine2x3> {
    let scale_v = VIEW_SIDE as f64 / masks.d;
    let mut loc = vec![0u8; VIEW_SIDE * VIEW_SIDE];
    let mut m00 = 0.0_f64;
    let mut m10 = 0.0_f64;
    let mut m01 = 0.0_f64;
    for y in 0..VIEW_SIDE {
        for x in 0..VIEW_SIDE {
            let i = y * VIEW_SIDE + x;
            if masks.neck_clean_384[i] >= 128 && masks.person_384[i] > 200 {
                loc[i] = 1;
                m00 += 1.0;
                m10 += x as f64;
                m01 += y as f64;
            }
        }
    }
    if m00 < 16.0 {
        return None;
    }
    let cx = masks.vx + (m10 / m00) / scale_v;
    let cy = masks.vy + (m01 / m00) / scale_v;

    let (mut min_x, mut min_y) = (f64::INFINITY, f64::INFINITY);
    let (mut max_x, mut max_y) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for p in lm142 {
        min_x = min_x.min(f64::from(p[0]));
        min_y = min_y.min(f64::from(p[1]));
        max_x = max_x.max(f64::from(p[0]));
        max_y = max_y.max(f64::from(p[1]));
    }
    let bw = (max_x - min_x).max(1.0);
    let bh = (max_y - min_y).max(1.0);
    let radius = bw.max(bh) * 0.5;
    let d_chin = ((f64::from(lm142[89][0]) - f64::from(lm142[125][0]))
        .hypot(f64::from(lm142[89][1]) - f64::from(lm142[125][1])))
    .max(0.0);
    let dx = f64::from(lm142[138][0]) - f64::from(lm142[112][0]);
    let dy = f64::from(lm142[138][1]) - f64::from(lm142[112][1]);
    if d_chin <= 1.0 || (dx.abs() < 1e-4 && dy.abs() < 1e-4) {
        return None;
    }
    let mut angle_deg = (dy / if dx.abs() > 1e-6 { dx } else { 0.001 }).atan().to_degrees();
    if dx < 0.0 && dy != 0.0 {
        angle_deg += 180.0;
    }
    let rad = angle_deg.to_radians();
    let alpha = rad.cos();
    let beta = rad.sin();
    // Exact OpenCV getRotationMatrix2D((cx, cy), angle_deg, 1.0)
    let rot = Affine2x3 {
        m: [
            [alpha, beta, (1.0 - alpha) * cx - beta * cy],
            [-beta, alpha, beta * cx + (1.0 - alpha) * cy],
        ],
    };

    let k = ((0.1 * bw * scale_v).round() as usize).clamp(3, 13);
    let opened = morph_open_binary(&loc, VIEW_SIDE, VIEW_SIDE, k);
    let active = if opened.iter().any(|&v| v != 0) {
        &opened
    } else {
        &loc
    };
    let (mut rx_min, mut ry_min) = (f64::INFINITY, f64::INFINITY);
    let (mut rx_max, mut ry_max) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for y in 0..VIEW_SIDE {
        let sy = masks.vy + y as f64 / scale_v;
        for x in 0..VIEW_SIDE {
            if active[y * VIEW_SIDE + x] == 0 {
                continue;
            }
            let sx = masks.vx + x as f64 / scale_v;
            let [rx, ry] = rot.apply(sx, sy);
            rx_min = rx_min.min(rx);
            ry_min = ry_min.min(ry);
            rx_max = rx_max.max(rx);
            ry_max = ry_max.max(ry);
        }
    }
    if !rx_min.is_finite() {
        return None;
    }
    let (bx, by) = (rx_min.floor(), ry_min.floor());
    let (bcw, bch) = ((rx_max.ceil() - bx).max(1.0), (ry_max.ceil() - by).max(1.0));

    let mut l = cx - radius - d_chin;
    let mut t = cy - radius - d_chin;
    let mut r = cx + radius + d_chin;
    let mut b = cy + radius + d_chin;
    if by <= t {
        t = by - 0.5 * d_chin;
    }
    if by + bch >= b {
        b += 0.5 * d_chin;
    }
    if bx <= l {
        l -= 0.5 * d_chin;
    }
    if bx + bcw >= r {
        r += 0.5 * d_chin;
    }
    if l + d_chin < bx {
        l += d_chin;
    }
    if t + d_chin < by {
        t += d_chin;
    }
    if r - d_chin > bx + bcw {
        r -= d_chin;
    }
    if b - d_chin > by + bch {
        b -= d_chin;
    }

    let span = (r - l).max(1.25 * (b - t)).max(32.0);
    let sx = JW_HD_W as f64 / span;
    let sy = JW_HD_H as f64 * 1.25 / span;
    let t_mat = Affine2x3 {
        m: [
            [sx, 0.0, 768.0 - sx * cx],
            [0.0, sy, 640.0 - sy * cy],
        ],
    };
    Some(t_mat.compose(&rot))
}

struct FaceJwV6 {
    rect: [u32; 4],
    role_scale: f32,
    src: Vec<u8>,
    /// Unscaled signed residual on ROI grid in `u8` units (`[-255, 255]`), already gated by `alpha_hd`.
    raw_delta_u8: Vec<f32>,
    delta: Vec<i16>,
}

pub(in crate::retouch) struct JwV6 {
    faces: Vec<FaceJwV6>,
    full: (u32, u32),
    applied: Option<f32>,
}

impl JwV6 {
    pub(in crate::retouch) fn enabled(dir: Option<&Path>) -> bool {
        dir.is_some_and(jw_v6::is_installed)
    }

    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.faces
            .iter()
            .map(|f| {
                (f.src.len()
                    + f.raw_delta_u8.len() * std::mem::size_of::<f32>()
                    + f.delta.len() * std::mem::size_of::<i16>()) as u64
            })
            .sum()
    }

    pub(in crate::retouch) fn full_extent(&self) -> [u32; 2] {
        [self.full.0, self.full.1]
    }

    pub(in crate::retouch) fn trace_stats(&self) -> (usize, usize, u8) {
        let mut active_px = 0usize;
        let mut max_u8 = 0u8;
        for f in &self.faces {
            for px in f.raw_delta_u8.chunks_exact(3) {
                let m = px[0].abs().max(px[1].abs()).max(px[2].abs()).round().min(255.0) as u8;
                if m >= 1 {
                    active_px += 1;
                }
                if m > max_u8 {
                    max_u8 = m;
                }
            }
        }
        (self.faces.len(), active_px, max_u8)
    }

    pub(in crate::retouch) fn detect<F>(
        dir: &Path,
        ctx: &Context,
        full: (u32, u32),
        mut fetch: F,
        cancel: &CancellationToken,
    ) -> Result<Self>
    where
        F: FnMut([u32; 4]) -> Result<Vec<u8>>,
    {
        cancel.check()?;
        ensure!(
            full.0 > 0 && full.1 > 0 && ctx.canvas.0 > 0 && ctx.canvas.1 > 0,
            "JW v6 requires nonempty native and semantic canvases"
        );
        let sx = full.0 as f32 / ctx.analysis.source_width.max(1) as f32;
        let sy = full.1 as f32 / ctx.analysis.source_height.max(1) as f32;
        let mut faces = Vec::new();

        for (fi, face) in ctx.analysis.context.faces.iter().enumerate() {
            cancel.check()?;
            if !ctx.face_selected(fi as i32) {
                continue;
            }
            let role_scale = ctx.face_stage_scale(fi as i32, StageId::NeckWrinkles);
            if role_scale <= 1e-4 {
                continue;
            }
            let Some(slot) = (0..ctx.slot_count()).find(|&s| ctx.slot_faces[s] == fi as i32) else {
                continue;
            };
            let Some(raw_lm) = face.landmarks_194.as_deref() else {
                continue;
            };
            if raw_lm.len() < 142 {
                continue;
            }
            let mut lm142 = [[0.0_f32; 2]; 142];
            for (dst, &src_pt) in lm142.iter_mut().zip(&raw_lm[..142]) {
                if !ctx.geometry.is_identity() {
                    let (u, v) = ctx
                        .geometry
                        .source_to_output_norm(src_pt[0] + 0.5, src_pt[1] + 0.5)?;
                    *dst = [u * full.0 as f32 - 0.5, v * full.1 as f32 - 0.5];
                } else {
                    *dst = [src_pt[0] * sx, src_pt[1] * sy];
                }
            }
            if !lm142.iter().flatten().all(|v| v.is_finite()) {
                continue;
            }

            let Some(masks) = build_view_masks(ctx, slot, &lm142, full, cancel)? else {
                continue;
            };
            let Some(front_hd) = compute_jw_affine(&lm142, &masks) else {
                continue;
            };
            let Some(hd_to_full) = front_hd.invert() else {
                continue;
            };

            // Tight ROI rectangle covering the 1536x1280 canvas in full-image coordinates.
            let corners = [
                hd_to_full.apply(0.0, 0.0),
                hd_to_full.apply(JW_HD_W as f64 - 1.0, 0.0),
                hd_to_full.apply(0.0, JW_HD_H as f64 - 1.0),
                hd_to_full.apply(JW_HD_W as f64 - 1.0, JW_HD_H as f64 - 1.0),
            ];
            let mut x0 = f64::INFINITY;
            let mut y0 = f64::INFINITY;
            let mut x1 = f64::NEG_INFINITY;
            let mut y1 = f64::NEG_INFINITY;
            for [px, py] in corners {
                x0 = x0.min(px);
                y0 = y0.min(py);
                x1 = x1.max(px);
                y1 = y1.max(py);
            }
            let l = (x0.floor() as i64 - 2).clamp(0, full.0 as i64 - 1) as u32;
            let t = (y0.floor() as i64 - 2).clamp(0, full.1 as i64 - 1) as u32;
            let r = (x1.ceil() as i64 + 3).clamp(l as i64 + 1, full.0 as i64) as u32;
            let b = (y1.ceil() as i64 + 3).clamp(t as i64 + 1, full.1 as i64) as u32;
            let rect = [l, t, r, b];
            let (rw, rh) = ((r - l) as usize, (b - t) as usize);
            if rw < 8 || rh < 8 {
                continue;
            }

            let src = fetch(rect)?;
            ensure!(src.len() == rw * rh * 3, "JW v6 fetched ROI size mismatch");
            cancel.check()?;

            // Map HD canvas -> local ROI (`hd_to_roi`) and HD canvas -> 384 view (`hd_to_384`).
            let full_to_roi = Affine2x3 {
                m: [[1.0, 0.0, -(l as f64)], [0.0, 1.0, -(t as f64)]],
            };
            let hd_to_roi = full_to_roi.compose(&hd_to_full);
            let scale_v = VIEW_SIDE as f64 / masks.d;
            let full_to_384 = Affine2x3 {
                m: [
                    [scale_v, 0.0, -masks.vx * scale_v],
                    [0.0, scale_v, -masks.vy * scale_v],
                ],
            };
            let hd_to_384 = full_to_384.compose(&hd_to_full);

            let rgb_hd = warp_affine_u8(&src, rw, rh, 3, JW_HD_W, JW_HD_H, &hd_to_roi, 0);
            let neck_hd = warp_affine_u8(
                &masks.neck_clean_384,
                VIEW_SIDE,
                VIEW_SIDE,
                1,
                JW_HD_W,
                JW_HD_H,
                &hd_to_384,
                0,
            );
            let prot_hd = warp_affine_u8(
                &masks.protect_384,
                VIEW_SIDE,
                VIEW_SIDE,
                1,
                JW_HD_W,
                JW_HD_H,
                &hd_to_384,
                255,
            );
            let prot_soft = box_blur_reflect101_u8_to_f32(&prot_hd, JW_HD_W, JW_HD_H, 25);
            let mut alpha_hd = vec![0.0_f32; JW_HD_W * JW_HD_H];
            for i in 0..alpha_hd.len() {
                if neck_hd[i] >= 16 && prot_hd[i] < 128 {
                    alpha_hd[i] = (1.0 - prot_soft[i] / 255.0).clamp(0.0, 1.0);
                }
            }

            // Stage 1 (`jw_m1.onnx` @ 768x640)
            let small = resize_bilinear_u8_to_f32(&rgb_hd, JW_HD_W, JW_HD_H, 3, JW_M1_W, JW_M1_H);
            let nk_small =
                resize_bilinear_u8_to_f32(&neck_hd, JW_HD_W, JW_HD_H, 1, JW_M1_W, JW_M1_H);
            let mut t100 = vec![0.0_f32; 3 * JW_M1_PIXELS];
            let mut t34 = vec![0.0_f32; JW_M1_PIXELS];
            const INV_127_5: f32 = 1.0 / 127.5;
            for i in 0..JW_M1_PIXELS {
                let s = i * 3;
                t100[i] = (small[s] - 127.5) * INV_127_5;
                t100[JW_M1_PIXELS + i] = (small[s + 1] - 127.5) * INV_127_5;
                t100[2 * JW_M1_PIXELS + i] = (small[s + 2] - 127.5) * INV_127_5;
                t34[i] = (nk_small[i] - 127.5) * INV_127_5;
            }
            let m1 = jw_v6::infer_m1(dir, &t100, &t34)?;
            cancel.check()?;

            // Multiply `dlo = (t59 - small) * t14` at 768x640 BEFORE upsampling to 1536x1280.
            let mut dlo = vec![0.0_f32; JW_M1_PIXELS * 3];
            for i in 0..JW_M1_PIXELS {
                let a = m1.att[i];
                let d = i * 3;
                dlo[d] = (m1.col[i] - small[d]) * a;
                dlo[d + 1] = (m1.col[JW_M1_PIXELS + i] - small[d + 1]) * a;
                dlo[d + 2] = (m1.col[2 * JW_M1_PIXELS + i] - small[d + 2]) * a;
            }
            let mut d_hd = resize_bilinear_f32_rgb(&dlo, JW_M1_W, JW_M1_H, JW_HD_W, JW_HD_H);

            // Stage 2 (`jw_m2.onnx` sparse 128x128 tiles where `t18 > 0.01`, batched)
            let mut coords = Vec::new();
            for r_idx in 0..JW_ROUTE_H {
                for c_idx in 0..JW_ROUTE_W {
                    if m1.route[r_idx * JW_ROUTE_W + c_idx] > JW_ROUTE_THR {
                        coords.push((r_idx, c_idx));
                    }
                }
            }
            if !coords.is_empty() {
                let batch = coords.len();
                let tile_px = JW_M2_TILE * JW_M2_TILE;
                let att_px = JW_M2_ATT * JW_M2_ATT;
                let mut t11 = vec![0.0_f32; batch * 3 * tile_px];
                let mut t2 = vec![0.0_f32; batch * att_px];
                for (bi, &(tr, tc)) in coords.iter().enumerate() {
                    let y0_hd = tr * JW_M2_TILE;
                    let x0_hd = tc * JW_M2_TILE;
                    let base_t11 = bi * 3 * tile_px;
                    for ty in 0..JW_M2_TILE {
                        let row_hd = (y0_hd + ty) * JW_HD_W + x0_hd;
                        let row_t = ty * JW_M2_TILE;
                        for tx in 0..JW_M2_TILE {
                            let s = (row_hd + tx) * 3;
                            let idx = row_t + tx;
                            let r_v = f32::from(rgb_hd[s]) + d_hd[s];
                            let g_v = f32::from(rgb_hd[s + 1]) + d_hd[s + 1];
                            let b_v = f32::from(rgb_hd[s + 2]) + d_hd[s + 2];
                            t11[base_t11 + idx] = (r_v - 127.5) * INV_127_5;
                            t11[base_t11 + tile_px + idx] = (g_v - 127.5) * INV_127_5;
                            t11[base_t11 + 2 * tile_px + idx] = (b_v - 127.5) * INV_127_5;
                        }
                    }
                    let y0_att = tr * JW_M2_ATT;
                    let x0_att = tc * JW_M2_ATT;
                    let base_t2 = bi * att_px;
                    for ay in 0..JW_M2_ATT {
                        let row_a = (y0_att + ay) * JW_M1_W + x0_att;
                        t2[base_t2 + ay * JW_M2_ATT..base_t2 + (ay + 1) * JW_M2_ATT]
                            .copy_from_slice(&m1.att[row_a..row_a + JW_M2_ATT]);
                    }
                }
                let hf_batch = jw_v6::infer_m2_batch(dir, batch, &t11, &t2)?;
                cancel.check()?;
                for (bi, &(tr, tc)) in coords.iter().enumerate() {
                    let y0_hd = tr * JW_M2_TILE;
                    let x0_hd = tc * JW_M2_TILE;
                    let base_hf = bi * 3 * tile_px;
                    for ty in 0..JW_M2_TILE {
                        let row_hd = (y0_hd + ty) * JW_HD_W + x0_hd;
                        let row_t = ty * JW_M2_TILE;
                        for tx in 0..JW_M2_TILE {
                            let s = (row_hd + tx) * 3;
                            let idx = row_t + tx;
                            d_hd[s] += hf_batch[base_hf + idx];
                            d_hd[s + 1] += hf_batch[base_hf + tile_px + idx];
                            d_hd[s + 2] += hf_batch[base_hf + 2 * tile_px + idx];
                        }
                    }
                }
            }

            // Apply single-gate `alpha_hd` on the HD canvas.
            d_hd.par_chunks_exact_mut(JW_HD_W * 3)
                .zip(alpha_hd.par_chunks_exact(JW_HD_W))
                .for_each(|(d_row, a_row)| {
                    for x in 0..JW_HD_W {
                        let a = a_row[x];
                        let p = x * 3;
                        if a <= 0.0 {
                            d_row[p] = 0.0;
                            d_row[p + 1] = 0.0;
                            d_row[p + 2] = 0.0;
                        } else {
                            d_row[p] *= a;
                            d_row[p + 1] *= a;
                            d_row[p + 2] *= a;
                        }
                    }
                });

            // Inverse-warp `d_hd` from `1536x1280` back to the native ROI `[l, t, r, b]`.
            let roi_to_full = Affine2x3 {
                m: [[1.0, 0.0, l as f64], [0.0, 1.0, t as f64]],
            };
            let roi_to_hd = front_hd.compose(&roi_to_full);
            let mut raw_delta_u8 = vec![0.0_f32; rw * rh * 3];
            let hd_w_i = JW_HD_W as isize;
            let hd_h_i = JW_HD_H as isize;
            raw_delta_u8
                .par_chunks_exact_mut(rw * 3)
                .enumerate()
                .for_each(|(y, row)| {
                    let yf = y as f64;
                    for x in 0..rw {
                        let [hx, hy] = roi_to_hd.apply(x as f64, yf);
                        if hx < 0.0
                            || hy < 0.0
                            || hx > (JW_HD_W - 1) as f64
                            || hy > (JW_HD_H - 1) as f64
                        {
                            continue;
                        }
                        let x0 = hx.floor() as isize;
                        let y0 = hy.floor() as isize;
                        let x1 = (x0 + 1).min(hd_w_i - 1);
                        let y1 = (y0 + 1).min(hd_h_i - 1);
                        let tx = (hx - x0 as f64) as f32;
                        let ty = (hy - y0 as f64) as f32;
                        let itx = 1.0 - tx;
                        let ity = 1.0 - ty;
                        let i00 = (y0 as usize * JW_HD_W + x0 as usize) * 3;
                        let i10 = (y0 as usize * JW_HD_W + x1 as usize) * 3;
                        let i01 = (y1 as usize * JW_HD_W + x0 as usize) * 3;
                        let i11 = (y1 as usize * JW_HD_W + x1 as usize) * 3;
                        let w00 = itx * ity;
                        let w10 = tx * ity;
                        let w01 = itx * ty;
                        let w11 = tx * ty;
                        let d = x * 3;
                        for c in 0..3 {
                            row[d + c] = d_hd[i00 + c] * w00
                                + d_hd[i10 + c] * w10
                                + d_hd[i01 + c] * w01
                                + d_hd[i11 + c] * w11;
                        }
                    }
                });

            faces.push(FaceJwV6 {
                rect,
                role_scale,
                src,
                raw_delta_u8,
                delta: Vec::new(),
            });
        }

        Ok(Self {
            faces,
            full,
            applied: None,
        })
    }

    pub(in crate::retouch) fn apply(
        &mut self,
        degree: f32,
        cancel: &CancellationToken,
    ) -> Result<()> {
        let weight = (degree / 100.0).clamp(0.0, 1.0);
        if self.applied == Some(weight) {
            return Ok(());
        }
        self.applied = None;
        for f in &mut self.faces {
            cancel.check()?;
            f.delta.clear();
            f.delta.resize(f.src.len(), 0);
            let f_weight = weight * f.role_scale;
            if f_weight <= 0.0 {
                continue;
            }
            f.delta
                .par_chunks_exact_mut(3)
                .zip(f.src.par_chunks_exact(3))
                .zip(f.raw_delta_u8.par_chunks_exact(3))
                .for_each(|((d_out, s_in), raw)| {
                    // ±1 u8 quiet deadzone suppresses sub-LSB noise on smooth necks.
                    let max_mag = raw[0].abs().max(raw[1].abs()).max(raw[2].abs());
                    if max_mag < 1.0 {
                        return;
                    }
                    for c in 0..3 {
                        let s = i16::from(s_in[c]);
                        let after = (f32::from(s) + raw[c] * f_weight + 0.5)
                            .floor()
                            .clamp(0.0, 255.0) as i16;
                        d_out[c] = after - s;
                    }
                });
        }
        self.applied = Some(weight);
        Ok(())
    }

    pub(in crate::retouch) fn project(
        &self,
        frame: &mut Frame,
        canvas: [u32; 2],
        origin: [u32; 2],
        cancel: &CancellationToken,
    ) -> Result<()> {
        ensure!(self.applied.is_some(), "missing native JW v6 material");
        super::project_native(
            self.full,
            self.faces.iter().map(|f| (f.rect, f.delta.as_slice())),
            frame,
            canvas,
            origin,
            cancel,
        )
    }

    pub(in crate::retouch) fn project_rgb_f32(
        &self,
        rgb: &mut [f32],
        width: usize,
        y_offset: usize,
        height: usize,
        canvas: [u32; 2],
        origin: [u32; 2],
    ) -> Result<()> {
        ensure!(self.applied.is_some(), "missing native JW v6 material");
        super::project_native_rgb_f32(
            self.full,
            self.faces.iter().map(|f| (f.rect, f.delta.as_slice())),
            rgb,
            width,
            y_offset,
            height,
            canvas,
            origin,
        );
        Ok(())
    }
}
