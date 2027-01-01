//! Native 1:1 Two-Stage Eyelid Enhancement (`EyelidV2`):
//!   - Stage 1 (`eyelid_remover.onnx`, 512x512 RGB): erases existing eyelid creases into a clean
//!     upper-lid canvas (cached per face so style/slider changes never re-run Stage 1).
//!   - Stage 2 (`eyelid_generator.onnx`, 256x256 RGB + 3px crease curve guide): synthesizes a
//!     crisp anatomical crease across 6 styles (`flat`, `open`, `parallel`, `eu`, `moon`, `single`)
//!     with luminance-adaptive guide scaling and gain.
mod crease;
mod prepare;
mod sampling;

use super::*;
use anyhow::ensure;
use pm_ai::eyelid_v2::{self, GENERATOR_PIXELS, GENERATOR_SIZE};
use pm_render_contract::orientation::Orientation;
use std::path::PathBuf;

#[cfg(test)]
use crease::compute_crease_curve_256;
use crease::{
    build_crease_guide, compute_guide_scale, compute_luminance_adaptive_gain,
    measure_top_half_luma, normalize_style, piecewise_slider,
};
use sampling::{sample_bicubic_border, sat8_round_even, Affine2x3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::retouch) enum EyelidStyle {
    Flat = 0,
    Open = AdjustParams::OPEN_FAN_STYLE as isize,
    Parallel = 2,
    Eu = 3,
    Moon = 4,
    Single = AdjustParams::MONOLID_STYLE as isize,
}

impl EyelidStyle {
    pub(in crate::retouch) fn from_param(v: f32) -> Self {
        match v.round() as i32 {
            style if style == Self::Open as i32 => Self::Open,
            2 => Self::Parallel,
            3 => Self::Eu,
            4 => Self::Moon,
            style if style == Self::Single as i32 => Self::Single,
            _ => Self::Flat,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct AppliedKey {
    degree: f32,
    style: EyelidStyle,
    full_removal: bool,
    width: f32,
    length: f32,
    medial_height: f32,
    lateral_height: f32,
    medial_length: f32,
    lateral_length: f32,
}

impl AppliedKey {
    fn from_inputs(degree: f32, sub: SparseSubParams) -> Self {
        Self {
            degree: degree.clamp(0.0, 100.0),
            style: EyelidStyle::from_param(sub.eyelid_style),
            full_removal: sub.eyelid_full_removal,
            width: sub.eyelid_width.clamp(0.0, 100.0),
            length: sub.eyelid_length.clamp(0.0, 100.0),
            medial_height: sub.eyelid_medial_height.clamp(0.0, 100.0),
            lateral_height: sub.eyelid_lateral_height.clamp(0.0, 100.0),
            medial_length: sub.eyelid_medial_length.clamp(0.0, 100.0),
            lateral_length: sub.eyelid_lateral_length.clamp(0.0, 100.0),
        }
    }
}

struct EyeCache {
    is_left: bool,
    /// `[x, y, w, h]` relative to `FaceCache::rect`.
    rem_local: [usize; 4],
    /// `[x, y, w, h]` relative to `FaceCache::rect`.
    inv_local: [usize; 4],
    /// Stage 1 cached Remover delta `[rem_h * rem_w * 3]` FP32 in `[-1, 1]`.
    dr: Vec<f32>,
    /// Stage 1 clean canonical `256x256x3` RGB uint8 tile (for instant Stage 2 re-apply).
    tile_clean_u8: Vec<u8>,
    /// Stage 1 clean canonical `256x256` NCHW FP32 RGB in `[0, 1]`.
    tile_clean_nchw: Vec<f32>,
    /// Affine `full_to_eye` shifted to `face_rect`-local coordinates (`local_px -> 256 tile`).
    local_to_eye: Affine2x3,
    upper_pts_256: [[f32; 2]; 5],
    lower_brow_256: [[f32; 2]; 5],
}

struct FaceCache {
    /// Output coordinates. The RGB, masks and eye workspaces stay upright until delta projection.
    rect: [u32; 4],
    role_scale: f32,
    src: Vec<u8>,
    mcommon: Vec<u8>,
    eyes: Vec<EyeCache>,
    delta: Vec<i16>,
}

pub(in crate::retouch) struct EyelidV2 {
    dir: PathBuf,
    cpu_only: bool,
    faces: Vec<FaceCache>,
    full: (u32, u32),
    orientation: Orientation,
    applied: Option<AppliedKey>,
}

impl EyelidV2 {
    pub(in crate::retouch) fn enabled(dir: Option<&Path>) -> bool {
        dir.is_some_and(eyelid_v2::is_installed)
    }

    pub(in crate::retouch) fn bytes(&self) -> u64 {
        self.faces
            .iter()
            .map(|f| {
                let eye_bytes: usize = f
                    .eyes
                    .iter()
                    .map(|e| e.dr.len() * 4 + e.tile_clean_u8.len() + e.tile_clean_nchw.len() * 4)
                    .sum();
                (f.src.len() + f.mcommon.len() + f.delta.len() * 2 + eye_bytes) as u64
            })
            .sum()
    }

    pub(in crate::retouch) fn full_extent(&self) -> [u32; 2] {
        [self.full.0, self.full.1]
    }

    pub(in crate::retouch) fn trace_stats(&self) -> (usize, usize, u8) {
        let mut active_px = 0usize;
        let mut max_u8 = 0u8;
        let mut n_eyes = 0usize;
        for f in &self.faces {
            n_eyes += f.eyes.len();
            for px in f.delta.chunks_exact(3) {
                let m = px[0]
                    .unsigned_abs()
                    .max(px[1].unsigned_abs())
                    .max(px[2].unsigned_abs());
                if m >= 1 {
                    active_px += 1;
                }
                let q = m.min(255) as u8;
                if q > max_u8 {
                    max_u8 = q;
                }
            }
        }
        (n_eyes, active_px, max_u8)
    }

    pub(in crate::retouch) fn apply(
        &mut self,
        degree: f32,
        sub: SparseSubParams,
        cancel: &CancellationToken,
    ) -> Result<()> {
        self.apply_inner(degree, sub, cancel, None)
    }

    fn apply_inner(
        &mut self,
        degree: f32,
        sub: SparseSubParams,
        cancel: &CancellationToken,
        mut target: Option<&mut pm_ai::session::standalone::StandaloneTarget>,
    ) -> Result<()> {
        let key = AppliedKey::from_inputs(degree, sub);
        if self.applied == Some(key) {
            return Ok(());
        }
        self.applied = None;
        let cfg = normalize_style(key);
        let dir = &self.dir;
        let cpu_only = self.cpu_only;

        for f in &mut self.faces {
            cancel.check()?;
            let canvas = (
                (f.rect[2] - f.rect[0]) as usize,
                (f.rect[3] - f.rect[1]) as usize,
            );
            let (fw, fh) = self.orientation.axes(canvas.0, canvas.1);
            f.delta.clear();
            f.delta.resize(f.src.len(), 0);
            let effective_degree = key.degree * f.role_scale;
            if effective_degree <= 1e-4 {
                continue;
            }
            let d_face = piecewise_slider(f64::from(effective_degree), 0.0, 0.4, 1.0);
            // After the face/eye eligibility checks, Current monolid mode uses
            // the full masked remover delta. Legacy keeps its graded removal.
            let rem_scale = if cfg.style == EyelidStyle::Single && !key.full_removal {
                d_face as f32
            } else {
                1.0_f32
            };
            let mut work = f.src.clone();

            for eye in &f.eyes {
                cancel.check()?;
                // 1. Apply Stage 1 Remover delta under `Mcommon`.
                let [rx, ry, rw, rh] = eye.rem_local;
                for y in 0..rh {
                    for x in 0..rw {
                        let p = (ry + y) * fw + (rx + x);
                        let mc = f32::from(f.mcommon[p]) * (1.0 / 255.0);
                        if mc <= 0.0 {
                            continue;
                        }
                        let wk = p * 3;
                        let dk = (y * rw + x) * 3;
                        let s = rem_scale * mc * 255.0;
                        for c in 0..3 {
                            let val = f32::from(work[wk + c]) + eye.dr[dk + c] * s;
                            work[wk + c] = sat8_round_even(val);
                        }
                    }
                }
                if cfg.style == EyelidStyle::Single {
                    continue;
                }

                // 2. Build 3px anatomical guide & support mask, scale by lid luma `V`.
                let (guide_u8, support_u8) =
                    build_crease_guide(&eye.upper_pts_256, &eye.lower_brow_256, eye.is_left, &cfg);
                let v_luma = measure_top_half_luma(&eye.tile_clean_u8, &guide_u8);
                let g_scale = compute_guide_scale(v_luma, d_face);
                let mut guide_nchw = vec![0.0_f32; GENERATOR_PIXELS];
                for (dst, &g) in guide_nchw.iter_mut().zip(guide_u8.iter()) {
                    if g != 0 {
                        *dst = f32::from(sat8_round_even(f32::from(g) * g_scale as f32))
                            * (1.0 / 255.0);
                    }
                }

                // 3. Stage 2 Generator inference (pure FP32 RGB).
                let dg_hwc = if let Some(t) = target.as_deref_mut() {
                    eyelid_v2::infer_generator_on(dir, &eye.tile_clean_nchw, &guide_nchw, t)?
                } else {
                    eyelid_v2::infer_generator_with_policy(
                        dir,
                        &eye.tile_clean_nchw,
                        &guide_nchw,
                        cpu_only,
                    )?
                };
                let gain = compute_luminance_adaptive_gain(&dg_hwc, &guide_u8, v_luma, d_face);

                // 4. Scale by `gain` and optional below-curve `support` (skipped for `eu`).
                let mut z_tile = vec![0.0_f32; GENERATOR_PIXELS * 3];
                if cfg.style == EyelidStyle::Eu {
                    for (dst, &v) in z_tile.iter_mut().zip(dg_hwc.iter()) {
                        *dst = v * gain;
                    }
                } else {
                    for p in 0..GENERATOR_PIXELS {
                        let s = gain * (f32::from(support_u8[p]) * (1.0 / 255.0));
                        let k = p * 3;
                        z_tile[k] = dg_hwc[k] * s;
                        z_tile[k + 1] = dg_hwc[k + 1] * s;
                        z_tile[k + 2] = dg_hwc[k + 2] * s;
                    }
                }

                // 5. Bicubic inverse `remap` onto `inv_local` under `Mcommon`.
                let [bx, by, bw, bh] = eye.inv_local;
                let m = eye.local_to_eye.m;
                for y in 0..bh {
                    let ly = (by + y) as f64;
                    for x in 0..bw {
                        let p = (by + y) * fw + (bx + x);
                        let mc = f32::from(f.mcommon[p]) * (1.0 / 255.0);
                        if mc <= 0.0 {
                            continue;
                        }
                        let lx = (bx + x) as f64;
                        let u = (m[0][0] * lx + m[0][1] * ly + m[0][2]) as f32;
                        let v = (m[1][0] * lx + m[1][1] * ly + m[1][2]) as f32;
                        if u < -1.0
                            || v < -1.0
                            || u > GENERATOR_SIZE as f32
                            || v > GENERATOR_SIZE as f32
                        {
                            continue;
                        }
                        let dz = sample_bicubic_border(
                            &z_tile,
                            GENERATOR_SIZE,
                            GENERATOR_SIZE,
                            (u * 32.0).round_ties_even() / 32.0,
                            (v * 32.0).round_ties_even() / 32.0,
                            false,
                        );
                        let wk = p * 3;
                        let s = mc * 255.0;
                        for c in 0..3 {
                            let val = f32::from(work[wk + c]) + dz[c] * s;
                            work[wk + c] = sat8_round_even(val);
                        }
                    }
                }
            }

            for y in 0..fh {
                for x in 0..fw {
                    let i = (y * fw + x) * 3;
                    let j = 3 * self.orientation.canvas_index(canvas, x, y);
                    for c in 0..3 {
                        f.delta[j + c] = i16::from(work[i + c]) - i16::from(f.src[i + c]);
                    }
                }
            }
        }
        self.applied = Some(key);
        Ok(())
    }

    pub(in crate::retouch) fn project(
        &self,
        frame: &mut Frame,
        canvas: [u32; 2],
        origin: [u32; 2],
        cancel: &CancellationToken,
    ) -> Result<()> {
        ensure!(self.applied.is_some(), "missing native EyelidV2 material");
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
        ensure!(self.applied.is_some(), "missing native EyelidV2 material");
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

#[cfg(test)]
mod tests {
    use super::{compute_crease_curve_256, EyelidStyle};

    #[test]
    fn crease_length_uses_full_gain_and_anchors_open_medial_corner() {
        let lid = [60.0, 90.0, 120.0, 150.0, 180.0].map(|x| [x, 150.0]);
        let brow = lid.map(|[x, _]| [x, 80.0]);
        // 120 px span: (10 + 15) lateral and (10 - 5) medial become 20 and 4 px.
        for (style, is_left, expected) in [
            (EyelidStyle::Moon, true, (40.0, 184.0)),
            (EyelidStyle::Moon, false, (56.0, 200.0)),
            (EyelidStyle::Open, true, (40.0, 180.0)),
            (EyelidStyle::Open, false, (60.0, 200.0)),
        ] {
            let (xs, _) = compute_crease_curve_256(
                &lid, &brow, is_left, style, 10.0, 0.0, 0.0, 0.0, 15.0, -5.0, 1000,
            );
            assert_eq!((xs[0], xs[999]), expected, "{style:?} is_left={is_left}");
        }
    }
}
