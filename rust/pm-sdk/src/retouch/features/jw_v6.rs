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

use super::affine::Affine2x3;
use super::resize::{crop_rgb, resize_bilinear_f32, resize_u8};
use super::*;
use crate::retouch::dsp::bilinear;
use anyhow::ensure;
use pm_ai::jw_v6::{
    self, JW_HD_H, JW_HD_W, JW_M1_H, JW_M1_PIXELS, JW_M1_W, JW_M2_ATT, JW_M2_TILE, JW_ROUTE_H,
    JW_ROUTE_THR, JW_ROUTE_W,
};

mod alignment;
use alignment::{AlignedNeck, UprightCanvas};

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
        let canvas = UprightCanvas::new(ctx, full)?;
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
            let Some(AlignedNeck { rect, src, rgb_hd, neck_hd, alpha_hd, roi_to_hd }) =
                canvas.align(fi, slot, &mut fetch, cancel)?
            else {
                continue;
            };
            let (rw, rh) = ((rect[2] - rect[0]) as usize, (rect[3] - rect[1]) as usize);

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

            let mut roi_to_patch = roi_to_hd;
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
            let patch = [left, top, patch_size.0, patch_size.1];
            let patch_rgb = crop_rgb(&rgb_hd, JW_HD_W, patch);
            let patch_delta = crop_rgb(&d_hd, JW_HD_W, patch);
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
}

impl NativePatches for JwV6 {
    fn full_extent(&self) -> [u32; 2] {
        [self.full.0, self.full.1]
    }

    fn patches(&self) -> Result<impl Iterator<Item = ([u32; 4], &[i16])>> {
        ensure!(self.applied.is_some(), "missing native JW v6 material");
        Ok(self.faces.iter().map(|f| (f.rect, f.delta.as_slice())))
    }
}
