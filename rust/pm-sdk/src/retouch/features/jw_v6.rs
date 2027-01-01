//! Native dual-stage neck-wrinkle removal.
//!
//! 1. Use the same downward-shifted 384² view as the training target (+0.18 face heights).
//!    Exclude face, torso and occlusions before estimating the neck centroid.
//! 2. Roll-normalized `1536x1280` canvas affine (`front_hd`) from `lm142` (`138-112` roll, `89-125` chin).
//! 3. `jw_m1` runs at `768x640` (`t100, t34` signed `[-1, 1]` -> `t14` att, `t59` clean RGB, `t18` route);
//!    `dlo = (t59 - small) * t14` is computed at `768x640` BEFORE bilinear upsample to `1536x1280`.
//! 4. Sparse `128x128` tiles where `t18 > 0.01` run in one batched `jw_m2` call; HF deltas add into `d_hd`.
//! 5. Apply the slider, protection and ±1 lookup on the HD grid. Strong attention
//!    selects the corrected HD image. Elsewhere project only the residual.

use super::resize::{axis, resize_u8};
use super::*;
use crate::masks::hlf::fill_polygon_u8;
use crate::retouch::dsp::{bilinear, dilate_blur_2d};
use anyhow::ensure;
use pm_ai::body_parser::FineSemantic;
use pm_ai::jw_v6::{
    self, JW_HD_H, JW_HD_W, JW_M1_H, JW_M1_PIXELS, JW_M1_W, JW_M2_ATT, JW_M2_TILE, JW_ROUTE_H,
    JW_ROUTE_THR, JW_ROUTE_W,
};
use pm_render_contract::semantics::LocalToneSemantic as Sem;

const VIEW_SIDE: usize = 384;
const PROTECTION_KERNEL: usize = 25;
const POLY_IDS: [usize; 8] = [108, 120, 110, 0, 9, 140, 130, 108];

#[derive(Clone, Copy)]
struct Affine2x3 {
    m: [[f64; 3]; 2],
}

impl Affine2x3 {
    /// Undo only the output-axis flips and quarter turns. The fitted crop,
    /// straightening, lens and warp geometry remain in the projected landmarks.
    fn output_to_upright(
        (quarter_turns, flip_h, flip_v): (u8, bool, bool),
        full: (u32, u32),
    ) -> Result<((u32, u32), Self)> {
        use pm_engine::crop::{CropSettings, SourceSize};
        let orientation = pm_render_contract::orientation::Orientation::new((quarter_turns, flip_h, flip_v));
        let size = orientation.axes(full.0, full.1);
        let crop = CropSettings {
            quarter_turns,
            flip_h,
            flip_v,
            ..Default::default()
        };
        let frame = crop
            .frame(SourceSize {
                width: size.0,
                height: size.1,
            })
            .map_err(anyhow::Error::msg)?;
        // CropFrame maps normalized pixel boundaries. The HD fit uses pixel indices.
        let [a, b, c, d, e, f] = frame.affine;
        let row = |x: f64, y: f64, offset: f64| {
            let (x, y) = (x / f64::from(full.0), y / f64::from(full.1));
            [x, y, offset + 0.5 * (x + y - 1.0)]
        };
        Ok((
            size,
            Self {
                m: [row(a, b, c), row(d, e, f)],
            },
        ))
    }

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
    // OpenCV anchors even-width kernels at floor(k / 2).
    let right = k - 1 - r;
    let erode_pass = |input: &[u8]| -> Vec<u8> {
        let mut tmp = vec![0u8; w * h];
        for y in 0..h {
            let s = &input[y * w..(y + 1) * w];
            let d = &mut tmp[y * w..(y + 1) * w];
            for x in 0..w {
                let lo = x.saturating_sub(r);
                let hi = (x + right).min(w - 1);
                d[x] = u8::from(s[lo..=hi].iter().all(|&v| v != 0));
            }
        }
        let mut out = vec![0u8; w * h];
        for y in 0..h {
            let lo = y.saturating_sub(r);
            let hi = (y + right).min(h - 1);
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
                let hi = (x + right).min(w - 1);
                d[x] = u8::from(s[lo..=hi].iter().any(|&v| v != 0));
            }
        }
        let mut out = vec![0u8; w * h];
        for y in 0..h {
            let lo = y.saturating_sub(r);
            let hi = (y + right).min(h - 1);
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

/// Bilinear resize of interleaved `f32` buffer (`cv2.resize(..., INTER_LINEAR)`).
fn resize_bilinear_f32<const C: usize>(
    src: &[f32],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; dw * dh * C];
    out.par_chunks_exact_mut(dw * C)
        .enumerate()
        .for_each(|(y, row)| {
            let (y0, y1, ty) = axis(y, sh, dh);
            let ity = 1.0 - ty;
            for x in 0..dw {
                let (x0, x1, tx) = axis(x, sw, dw);
                let itx = 1.0 - tx;
                let i00 = (y0 * sw + x0) * C;
                let i10 = (y0 * sw + x1) * C;
                let i01 = (y1 * sw + x0) * C;
                let i11 = (y1 * sw + x1) * C;
                let w00 = itx * ity;
                let w10 = tx * ity;
                let w01 = itx * ty;
                let w11 = tx * ty;
                let d = x * C;
                for c in 0..C {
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
    face_size: [f64; 2],
}

/// BodySkin can continue down to a necklace below the parser crop. Use the
/// owner's shoulder line only as a backstop for the *output* mask. With missing
/// shoulders or an implausible pose, retain the neck and torso probabilities.
fn shoulder_line(
    ctx: &Context,
    slot: usize,
    lm142: &[[f32; 2]],
    upright_to_canvas: Affine2x3,
) -> Option<[f64; 3]> {
    let pose = ctx.pose_for_slot(slot, ctx.slot_faces[slot])?;
    let to_upright = upright_to_canvas.invert()?;
    let shoulder = |[x, y, confidence]: [f32; 3]| {
        // Match the visible clavicle ROI's confidence requirement. A pose
        // still needs both shoulders, the correct owner and plausible span.
        if confidence < 0.30 || ![x, y, confidence].iter().all(|v| v.is_finite()) {
            return None;
        }
        let [u, v] = ctx.source_to_output([f64::from(x), f64::from(y)])?;
        Some(to_upright.apply(
            u * f64::from(ctx.canvas.0) - 0.5,
            v * f64::from(ctx.canvas.1) - 0.5,
        ))
    };
    let [x0, y0] = shoulder(pose.keypoints[5])?;
    let [x1, y1] = shoulder(pose.keypoints[6])?;
    let [x, y] = lm142[125].map(f64::from);
    let [l, t] = lm142[109].map(f64::from);
    let [r, b] = lm142[141].map(f64::from);
    let (dx, dy) = (x1 - x0, y1 - y0);
    let length = dx.hypot(dy);
    if length < 0.65 * (r - l).hypot(b - t) || length < 1.0 {
        return None;
    }
    let sign = (dx * (y - y0) - dy * (x - x0)).signum();
    let (a, b_line) = (sign * dy / length, -sign * dx / length);
    let c = -a * x0 - b_line * y0;
    // The jaw centre and chin must lie on the same side. Do not discard
    // genuine lower-neck lines when a raised shoulder crosses the face.
    if a * (l + r) * 0.5 + b_line * (t + b) * 0.5 >= a * x + b_line * y
        || a * x + b_line * y + c >= 0.0
    {
        return None;
    }
    Some([a, b_line, c])
}

fn build_view_masks(
    ctx: &Context,
    slot: usize,
    lm142: &[[f32; 2]],
    upright_size: (u32, u32),
    upright_to_canvas: Affine2x3,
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
    let (min_x, min_y) = (min_x.floor(), min_y.floor());
    let (max_x, max_y) = (max_x.floor() + 1.0, max_y.floor() + 1.0);
    let bw = (max_x - min_x) as f64;
    let bh = (max_y - min_y) as f64;
    let (fw, fh) = (upright_size.0 as f64, upright_size.1 as f64);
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

    let mut neck_raw = vec![0u8; VIEW_SIDE * VIEW_SIDE];
    let mut person = vec![0u8; VIEW_SIDE * VIEW_SIDE];
    let mut hair = vec![0f32; VIEW_SIDE * VIEW_SIDE];
    let mut occ = vec![0u8; VIEW_SIDE * VIEW_SIDE];

    neck_raw
        .par_chunks_exact_mut(VIEW_SIDE)
        .zip(person.par_chunks_exact_mut(VIEW_SIDE))
        .zip(hair.par_chunks_exact_mut(VIEW_SIDE))
        .zip(occ.par_chunks_exact_mut(VIEW_SIDE))
        .enumerate()
        .try_for_each(|(y, (((n_row, p_row), hair_row), occ_row))| -> Result<()> {
            if y & 31 == 0 {
                cancel.check()?;
            }
            let uy = vy + (y as f64 + 0.5) * inv_s - 0.5;
            for x in 0..VIEW_SIDE {
                let ux = vx + (x as f64 + 0.5) * inv_s - 0.5;
                let [cx, cy] = upright_to_canvas.apply(ux, uy);
                let pt = ctx.semantic_point(cx, cy);
                let nk = pt.mask(slot, Sem::NeckSkin.as_usize());
                let pr = pt.mask(slot, Sem::WholePerson.as_usize());
                // The face parser's lower crop is extended with connected
                // BodySkin. Resolve that overlap against the independent
                // torso plane before it can move the centroid onto the chest.
                let mut blocked = pt
                    .fine_mask(slot, FineSemantic::Torso)
                    .max(pt.mask(slot, Sem::AllFace.as_usize()));
                let mut org = 0.0_f32;
                for owner in 0..ctx.slot_count() {
                    hair_row[x] = hair_row[x].max(pt.mask(owner, Sem::Hair.as_usize()));
                    blocked = blocked
                        .max(hair_row[x])
                        .max(pt.mask(owner, Sem::Clothes.as_usize()))
                        .max(pt.fine_mask(owner, FineSemantic::EyeGlasses))
                        .max(pt.fine_mask(owner, FineSemantic::LeftHand))
                        .max(pt.fine_mask(owner, FineSemantic::RightHand))
                        .max(pt.fine_mask(owner, FineSemantic::LeftLowArm))
                        .max(pt.fine_mask(owner, FineSemantic::RightLowArm));
                    if owner != slot && pt.mask(owner, Sem::WholePerson.as_usize()) >= 0.35 {
                        let competing = pt
                            .mask(owner, Sem::AllSkin.as_usize())
                            .max(pt.mask(owner, Sem::Hair.as_usize()))
                            .max(pt.mask(owner, Sem::Clothes.as_usize()));
                        blocked = blocked.max(competing);
                    }
                    for sem in [Sem::Eyes, Sem::Brows, Sem::Lips, Sem::Mouth, Sem::Teeth] {
                        org = (org + pt.mask(owner, sem.as_usize())).min(1.0);
                    }
                }
                n_row[x] = (nk * 255.0).round().clamp(0.0, 255.0) as u8;
                p_row[x] = (pr * 255.0).round().clamp(0.0, 255.0) as u8;
                let blocked_u = (blocked * 255.0).round().clamp(0.0, 255.0) as u8;
                let org_u = (org * 255.0).round().clamp(0.0, 255.0) as u8;
                occ_row[x] = blocked_u.max(org_u);
            }
            Ok(())
        })?;

    let guard = dilate_3x3_u8(&occ, VIEW_SIDE, VIEW_SIDE);
    // Thin strands over the neck can carry only a single nonzero hair
    // confidence level. Require nearby definite hair before protecting
    // the adjacent soft silhouette; do not erode the entire neck.
    let hair_core = dilate_blur_2d(&hair, VIEW_SIDE, PROTECTION_KERNEL, 0);
    for (h, core) in hair.iter_mut().zip(hair_core) {
        *h = f32::from(*h > 0. && core >= 0.5);
    }
    let fringe = dilate_blur_2d(&hair, VIEW_SIDE, PROTECTION_KERNEL / 2, 0);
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
    let shoulders = shoulder_line(ctx, slot, lm142, upright_to_canvas);
    for i in 0..VIEW_SIDE * VIEW_SIDE {
        let non_person = if person[i] <= 128 { 255u8 } else { 0u8 };
        protect_384[i] = if fringe[i] > 0. {
            255
        } else {
            face_poly[i].max(occ[i]).max(non_person)
        };
        if let Some([a, b, c]) = shoulders {
            let x = vx + (i % VIEW_SIDE) as f64 * inv_s;
            let y = vy + (i / VIEW_SIDE) as f64 * inv_s;
            if a * x + b * y + c >= 0.0 {
                protect_384[i] = 255;
            }
        }
        if person[i] > 200 && face_poly[i] == 0 {
            let g = f32::from(guard[i]) / 255.0;
            neck_clean_384[i] = (f32::from(neck_raw[i]) * (1.0 - g))
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }

    Ok(Some(ViewMasks {
        vx,
        vy,
        d,
        neck_clean_384,
        protect_384,
        face_size: [bw, bh],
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
            if masks.neck_clean_384[i] >= 128 {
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
    let cx = masks.vx + (m10 / m00).round() / scale_v;
    let cy = masks.vy + (m01 / m00).round() / scale_v;

    let [bw, bh] = masks.face_size;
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

    let k = ((0.1 * bw * scale_v) as usize).clamp(3, 13);
    let opened = morph_open_binary(&loc, VIEW_SIDE, VIEW_SIDE, k);
    let active = &opened;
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
    let (bcw, bch) = (
        (rx_max.floor() + 1.0 - bx).max(1.0),
        (ry_max.floor() + 1.0 - by).max(1.0),
    );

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
        m: [[sx, 0.0, 768.0 - sx * cx], [0.0, sy, 640.0 - sy * cy]],
    };
    Some(t_mat.compose(&rot))
}

/// The encoded residual has neutral byte 80. Apply the dead zone to each
/// channel *after* weighting; quantizing an already resampled delta is different.
const NEUTRAL: i16 = 80;

#[inline]
fn quantize_delta(delta: f32) -> i16 {
    let value = (delta + NEUTRAL as f32 + 0.5).clamp(0.0, 255.0) as i16 - NEUTRAL;
    if value.abs() <= 1 {
        0
    } else {
        value
    }
}

#[derive(Clone, Copy, PartialEq)]
enum PasteMode {
    Protected,
    Additive,
    Reference,
}

/// Project t14 independently of the route map. The latter only selects M2 tiles.
/// Statistics are on the native pixel grid, matching the preview trace.
fn paste_modes(
    (w, h): (usize, usize),
    to_hd: Affine2x3,
    att: &[f32],
    alpha: &[f32],
    delta: &[f32],
    cancel: &CancellationToken,
) -> Result<(Vec<PasteMode>, (usize, u8))> {
    let att_hd = resize_bilinear_f32::<1>(att, JW_M1_W, JW_M1_H, JW_HD_W, JW_HD_H);
    let mut attention = vec![0.0_f32; w * h];
    let mut mode = vec![PasteMode::Protected; w * h];
    let stats = attention
        .par_chunks_exact_mut(w)
        .zip(mode.par_chunks_exact_mut(w))
        .enumerate()
        .map(|(y, (row, modes))| -> Result<(usize, u8)> {
            if y & 31 == 0 {
                cancel.check()?;
            }
            let (mut count, mut peak) = (0, 0u8);
            for x in 0..w {
                let [u, v] = to_hd.apply(x as f64, y as f64);
                if !(0.0..=(JW_HD_W - 1) as f64).contains(&u)
                    || !(0.0..=(JW_HD_H - 1) as f64).contains(&v)
                {
                    continue;
                }
                row[x] = bilinear(u, v, JW_HD_W, JW_HD_H, |xx, yy| att_hd[yy * JW_HD_W + xx]);
                // A nearby high-attention pixel cannot turn the current
                // protected pixel into an RGB resampling target.
                if alpha[v.round() as usize * JW_HD_W + u.round() as usize] <= 0. {
                    continue;
                }
                modes[x] = PasteMode::Additive;
                let mut magnitude = 0u8;
                for c in 0..3 {
                    let d = bilinear(u, v, JW_HD_W, JW_HD_H, |xx, yy| {
                        delta[(yy * JW_HD_W + xx) * 3 + c]
                    });
                    magnitude = magnitude.max(d.abs().round() as u8);
                }
                count += usize::from(magnitude > 0);
                peak = peak.max(magnitude);
            }
            Ok((count, peak))
        })
        .try_reduce(|| (0, 0), |(n, p), (m, q)| Ok((n + m, p.max(q))))?;
    let mut sum = 0.0_f32;
    let mut max = 0.0_f32;
    let mut count = 0usize;
    for &a in &attention {
        if a > 1e-5 {
            sum += a;
            max = max.max(a);
            count += 1;
        }
    }
    let threshold = if count == 0 {
        1e-5
    } else {
        0.5 * (max + sum / count as f32)
    };
    for (m, a) in mode.iter_mut().zip(attention) {
        if *m == PasteMode::Additive && a >= threshold {
            *m = PasteMode::Reference;
        }
    }
    Ok((mode, stats))
}

struct FaceJwV6 {
    rect: [u32; 4],
    role_scale: f32,
    src: Vec<u8>,
    // Only the visible neck subrectangle is retained across slider changes.
    roi_to_patch: Affine2x3,
    patch_size: (usize, usize),
    patch_rgb: Vec<u8>,
    patch_delta: Vec<f32>,
    mode: Vec<PasteMode>,
    stats: (usize, u8),
    delta: Vec<i16>,
}

impl FaceJwV6 {
    fn apply(&mut self, weight: f32, cancel: &CancellationToken) -> Result<()> {
        let rw = (self.rect[2] - self.rect[0]) as usize;
        let rh = (self.rect[3] - self.rect[1]) as usize;
        let (w, h) = self.patch_size;
        let gain = weight * self.role_scale;
        self.delta.clear();
        self.delta.resize(self.src.len(), 0);
        if gain <= 1e-4 {
            return Ok(());
        }
        self.delta
            .par_chunks_exact_mut(rw * 3)
            .enumerate()
            .try_for_each(|(y, row)| -> Result<()> {
                if y & 31 == 0 {
                    cancel.check()?;
                }
                if y == 0 || y + 1 == rh {
                    return Ok(());
                }
                for x in 1..rw - 1 {
                    let k = y * rw + x;
                    if self.mode[k] == PasteMode::Protected {
                        continue;
                    }
                    let [u, v] = self.roi_to_patch.apply(x as f64, y as f64);
                    if !(0.0..=(w - 1) as f64).contains(&u) || !(0.0..=(h - 1) as f64).contains(&v)
                    {
                        continue;
                    }
                    let reference = self.mode[k] == PasteMode::Reference;
                    for c in 0..3 {
                        let src = i16::from(self.src[k * 3 + c]);
                        let sample = bilinear(u, v, w, h, |xx, yy| {
                            let i = (yy * w + xx) * 3 + c;
                            let q = quantize_delta(self.patch_delta[i] * gain);
                            if reference {
                                f32::from((i16::from(self.patch_rgb[i]) + q).clamp(0, 255))
                            } else {
                                f32::from(q + NEUTRAL)
                            }
                        })
                        .round() as i16;
                        let after = if reference {
                            sample
                        } else {
                            (src + sample - NEUTRAL).clamp(0, 255)
                        };
                        row[x * 3 + c] = after - src;
                    }
                }
                Ok(())
            })
    }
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
                    + f.patch_rgb.len()
                    + f.mode.len() * std::mem::size_of::<PasteMode>()
                    + f.patch_delta.len() * std::mem::size_of::<f32>()
                    + f.delta.len() * std::mem::size_of::<i16>()) as u64
            })
            .sum()
    }

    pub(in crate::retouch) fn full_extent(&self) -> [u32; 2] {
        [self.full.0, self.full.1]
    }

    pub(in crate::retouch) fn trace_stats(&self) -> (usize, usize, u8) {
        let active_px = self.faces.iter().map(|f| f.stats.0).sum();
        let max_u8 = self.faces.iter().map(|f| f.stats.1).max().unwrap_or(0);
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
        let (upright_size, full_to_upright) =
            Affine2x3::output_to_upright(ctx.crop_orientation, full)?;
        let upright_to_full = full_to_upright.invert().context("invalid JW orientation")?;
        let sx = f64::from(ctx.canvas.0) / f64::from(full.0);
        let sy = f64::from(ctx.canvas.1) / f64::from(full.1);
        let upright_to_canvas = Affine2x3 {
            m: [[sx, 0.0, 0.5 * (sx - 1.0)], [0.0, sy, 0.5 * (sy - 1.0)]],
        }
        .compose(&upright_to_full);
        let mut faces = Vec::new();

        for fi in 0..ctx.analysis.context.faces.len() {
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
            let Some(mut lm142) = ctx.strip_landmarks(fi as i32, full)? else {
                continue;
            };
            for p in &mut lm142 {
                *p = full_to_upright
                    .apply(f64::from(p[0]), f64::from(p[1]))
                    .map(|v| v as f32);
            }
            if !lm142.iter().flatten().all(|v| v.is_finite()) {
                continue;
            }

            let Some(masks) =
                build_view_masks(ctx, slot, &lm142, upright_size, upright_to_canvas, cancel)?
            else {
                continue;
            };
            let Some(upright_to_hd) = compute_jw_affine(&lm142, &masks) else {
                continue;
            };
            let Some(hd_to_upright) = upright_to_hd.invert() else {
                continue;
            };
            // Compose once, keeping RGB sampling and delta writeback in the
            // output frame while the downward-shifted neck view stays upright.
            let front_hd = upright_to_hd.compose(&full_to_upright);
            let hd_to_full = upright_to_full.compose(&hd_to_upright);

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
            let upright_to_384 = Affine2x3 {
                m: [
                    [scale_v, 0.0, -masks.vx * scale_v],
                    [0.0, scale_v, -masks.vy * scale_v],
                ],
            };
            let hd_to_384 = upright_to_384.compose(&hd_to_upright);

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
            let prot_soft =
                box_blur_reflect101_u8_to_f32(&prot_hd, JW_HD_W, JW_HD_H, PROTECTION_KERNEL);
            let mut alpha_hd = vec![0.0_f32; JW_HD_W * JW_HD_H];
            for i in 0..alpha_hd.len() {
                if neck_hd[i] >= 16 && prot_hd[i] < 128 {
                    alpha_hd[i] = (1.0 - prot_soft[i].round() / 255.0).clamp(0.0, 1.0);
                }
            }

            // The two half-size inputs are resized as bytes before normalization.
            let small = resize_u8::<3>(&rgb_hd, JW_HD_W, JW_HD_H, JW_M1_W, JW_M1_H);
            let nk_small = resize_u8::<1>(&neck_hd, JW_HD_W, JW_HD_H, JW_M1_W, JW_M1_H);
            let mut t100 = vec![0.0_f32; 3 * JW_M1_PIXELS];
            let mut t34 = vec![0.0_f32; JW_M1_PIXELS];
            const INV_127_5: f32 = 1.0 / 127.5;
            for i in 0..JW_M1_PIXELS {
                let s = i * 3;
                t100[i] = (f32::from(small[s]) - 127.5) * INV_127_5;
                t100[JW_M1_PIXELS + i] = (f32::from(small[s + 1]) - 127.5) * INV_127_5;
                t100[2 * JW_M1_PIXELS + i] = (f32::from(small[s + 2]) - 127.5) * INV_127_5;
                t34[i] = (f32::from(nk_small[i]) - 127.5) * INV_127_5;
            }
            let m1 = jw_v6::infer_m1(dir, &t100, &t34)?;
            cancel.check()?;

            // Multiply `dlo = (t59 - small) * t14` at 768x640 BEFORE upsampling to 1536x1280.
            let mut dlo = vec![0.0_f32; JW_M1_PIXELS * 3];
            for i in 0..JW_M1_PIXELS {
                let a = m1.att[i];
                let d = i * 3;
                dlo[d] = (m1.col[i] - f32::from(small[d])) * a;
                dlo[d + 1] = (m1.col[JW_M1_PIXELS + i] - f32::from(small[d + 1])) * a;
                dlo[d + 2] = (m1.col[2 * JW_M1_PIXELS + i] - f32::from(small[d + 2])) * a;
            }
            let mut d_hd = resize_bilinear_f32::<3>(&dlo, JW_M1_W, JW_M1_H, JW_HD_W, JW_HD_H);

            // Refine only the selected 128x128 tiles in one batch.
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

            let roi_to_full = Affine2x3 {
                m: [[1.0, 0.0, l as f64], [0.0, 1.0, t as f64]],
            };
            let mut roi_to_patch = front_hd.compose(&roi_to_full);
            let (mode, stats) =
                paste_modes((rw, rh), roi_to_patch, &m1.att, &alpha_hd, &d_hd, cancel)?;
            // Include one extra pixel on all sides for bilinear neighbours.
            let (mut left, mut top, mut right, mut bottom) = (JW_HD_W, JW_HD_H, 0, 0);
            for (i, &a) in alpha_hd.iter().enumerate() {
                if a > 0.0 {
                    let (x, y) = (i % JW_HD_W, i / JW_HD_W);
                    left = left.min(x.saturating_sub(1));
                    top = top.min(y.saturating_sub(1));
                    right = right.max((x + 2).min(JW_HD_W));
                    bottom = bottom.max((y + 2).min(JW_HD_H));
                }
            }
            if right <= left || bottom <= top {
                continue;
            }
            let patch_size = (right - left, bottom - top);
            roi_to_patch.m[0][2] -= left as f64;
            roi_to_patch.m[1][2] -= top as f64;
            let mut patch_rgb = Vec::with_capacity(patch_size.0 * patch_size.1 * 3);
            let mut patch_delta = Vec::with_capacity(patch_size.0 * patch_size.1 * 3);
            for y in top..bottom {
                let span = (y * JW_HD_W + left) * 3..(y * JW_HD_W + right) * 3;
                patch_rgb.extend_from_slice(&rgb_hd[span.clone()]);
                patch_delta.extend_from_slice(&d_hd[span]);
            }
            ensure!(
                patch_delta.iter().all(|v| (-255.0..=255.0).contains(v)),
                "JW invalid HD residual"
            );
            faces.push(FaceJwV6 {
                rect,
                role_scale,
                src,
                roi_to_patch,
                patch_size,
                patch_rgb,
                patch_delta,
                mode,
                stats,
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
            f.apply(weight, cancel)?;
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
