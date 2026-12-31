//! Fujifilm X-Trans 1-channel `6×6` Greycard AI joint demosaic & denoise (#3).
//!
//! Aligns any `6×6` crop phase to Greycard's canonical training pattern (`XTRANS_TEMPLATE`),
//! applies per-channel Anscombe variance-stabilizing transform on `672×672` tiles
//! (`overlap = 96 = 16×6`, `core = 480×480`, `stride = 3` reflection symmetry), executes
//! `xtrans-fast.onnx` / `xtrans-best.onnx` (`[1, 1, 672, 672] -> [1, 3, 672, 672]`),
//! and reconstructs linear sRGB `RGBA-f16` with `64px` smoothstep tile feathering and `3×3`
//! highlight clip fallback (`>= 0.98`).

use anyhow::{bail, ensure, Context, Result};
use half::f16;
use ort::{session::Session, value::Tensor};
use pm_engine::raw::{CfaPattern, RawMosaic};
use pm_engine::{DecodedImage, SourceEncoding};
use rayon::prelude::*;

pub const XTRANS_TILE_EDGE: usize = 672;
pub const XTRANS_OVERLAP: usize = 96; // 16 * 6 (whole 6x6 X-Trans periods)
pub const XTRANS_CORE_EDGE: usize = 480; // 672 - 2 * 96
pub const XTRANS_FEATHER_PX: usize = 64;

/// Canonical 6×6 Greycard training mosaic (`0=R, 1=G, 2=B`).
pub const XTRANS_TEMPLATE: [[u8; 6]; 6] = [
    [1, 2, 1, 1, 0, 1],
    [0, 1, 0, 2, 1, 2],
    [1, 2, 1, 1, 0, 1],
    [1, 0, 1, 1, 2, 1],
    [2, 1, 2, 0, 1, 0],
    [1, 0, 1, 1, 2, 1],
];

#[derive(Clone, Copy, Debug)]
struct AnscombeStabilizer {
    shot: f32,
    shift: f32,
}

impl AnscombeStabilizer {
    fn estimate(mosaic: &RawMosaic) -> [Self; 3] {
        let iso = mosaic
            .optical
            .as_ref()
            .map(|o| o.iso)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(800.0);
        // Physics-calibrated Poisson shot & read noise estimate scaled from ISO & white span.
        let iso_scale = (iso / 100.0).clamp(0.5, 128.0);
        let white_span = (mosaic.white_levels[1] - mosaic.black_levels[1]).max(1023.0);
        let base_shot = (1.8e-4 * iso_scale).clamp(1e-5, 0.04);
        let base_read = ((2.0 / white_span) * iso_scale.sqrt()).powi(2).clamp(1e-8, 1e-3);
        [0, 1, 2].map(|c| {
            let g = (mosaic.daylight_wb[c] / mosaic.daylight_wb[1].max(1e-4)).clamp(0.5, 3.0);
            let shot = base_shot * g;
            let read = base_read * g * g;
            Self {
                shot,
                shift: (0.375 * shot * shot + read).sqrt(),
            }
        })
    }

    #[inline]
    fn forward(self, x: f32) -> f32 {
        2.0 * x / ((self.shot * x + self.shift * self.shift).sqrt() + self.shift)
    }

    #[inline]
    fn inverse_clean(self, d: f32) -> f32 {
        let d = d.max(0.0);
        self.shot * d * d * 0.25 + d * self.shift
    }
}

/// Find `(phase_x, phase_y)` in `0..6 × 0..6` where `pattern` aligns with `XTRANS_TEMPLATE`.
pub fn align_xtrans_phase(pattern: &[[u8; 6]; 6]) -> Result<(usize, usize)> {
    for dy in 0..6 {
        for dx in 0..6 {
            let matched = (0..6).all(|y| {
                (0..6).all(|x| pattern[(y + dy) % 6][(x + dx) % 6] == XTRANS_TEMPLATE[y][x])
            });
            if matched {
                return Ok((dx, dy));
            }
        }
    }
    bail!("unsupported Fujifilm X-Trans 6x6 phase pattern")
}

/// Symmetry reflection index around X-Trans 3×3 centers (`stride = 3`).
#[inline]
fn reflect_xtrans(index: i64, low: usize, high: usize) -> usize {
    if high <= low {
        return low;
    }
    let span = high - low + 1;
    let period = (span * 2).saturating_sub(2).max(1) as i64;
    let mut m = (index - low as i64).rem_euclid(period) as usize;
    if m >= span {
        m = period as usize - m;
    }
    low + m
}

#[inline]
fn smoothstep_64(d: usize) -> f32 {
    if d >= XTRANS_FEATHER_PX {
        return 1.0;
    }
    let t = ((d as f32) + 0.5) / (XTRANS_FEATHER_PX as f32);
    (t * t * (3.0 - 2.0 * t)).max(0.001)
}

/// Fujifilm X-Trans Greycard AI joint demosaic + denoise executor (`xtrans-fast` / `xtrans-best`).
pub struct GreycardXTransDenoise {
    session: Session,
}

impl GreycardXTransDenoise {
    pub fn new(model_path: &str) -> Result<Self> {
        let (session, _) = crate::session::pm_session_with_ep_assignments(model_path, false)?;
        Ok(Self { session })
    }

    pub fn new_cpu(model_path: &str) -> Result<Self> {
        let (session, _) = crate::session::pm_session_with_ep_assignments(model_path, true)?;
        Ok(Self { session })
    }

    /// Run full-image tiled X-Trans Greycard inference (`[1, 1, 672, 672] -> [1, 3, 672, 672]`),
    /// producing an oriented `LinearSrgb` `DecodedImage` ready for blend or GPU S1-S7.
    pub fn denoise_mosaic(&mut self, mosaic: &RawMosaic, amount: f32) -> Result<DecodedImage> {
        let CfaPattern::XTrans(pattern) = mosaic.pattern else {
            bail!("GreycardXTransDenoise requires CfaPattern::XTrans mosaic");
        };
        let (w, h) = (mosaic.width as usize, mosaic.height as usize);
        ensure!(w >= 6 && h >= 6 && mosaic.samples.len() == w * h, "invalid X-Trans dimensions");
        let (phase_x, phase_y) = align_xtrans_phase(&pattern)?;
        let vst = AnscombeStabilizer::estimate(mosaic);

        let pad_x = (6 - phase_x) % 6;
        let pad_y = (6 - phase_y) % 6;
        let low_x = (phase_x + 1) % 3;
        let high_x = w - 1 - (w - 1 - low_x) % 3;
        let low_y = (phase_y + 1) % 3;
        let high_y = h - 1 - (h - 1 - low_y) % 3;

        let nx = (w + pad_x).div_ceil(XTRANS_CORE_EDGE);
        let ny = (h + pad_y).div_ceil(XTRANS_CORE_EDGE);

        let min_wb = mosaic.daylight_wb[0]
            .min(mosaic.daylight_wb[1])
            .min(mosaic.daylight_wb[2])
            .max(1e-4);
        let max_wb = mosaic.daylight_wb[0]
            .max(mosaic.daylight_wb[1])
            .max(mosaic.daylight_wb[2])
            .max(min_wb);
        let rel_wb = [
            mosaic.daylight_wb[0] / max_wb,
            mosaic.daylight_wb[1] / max_wb,
            mosaic.daylight_wb[2] / max_wb,
        ];

        // Accumulate denoised camera-RGB + 64px smoothstep overlap weight
        let mut accum_cam = vec![[0.0f32; 4]; w * h];

        for ty in 0..ny {
            let y0_img = ty * XTRANS_CORE_EDGE;
            let p_ystart = y0_img.max(pad_y);
            let p_yend = (y0_img + XTRANS_CORE_EDGE).min(h + pad_y);
            let ys: Vec<usize> = (0..XTRANS_TILE_EDGE)
                .map(|j| {
                    let sy = j as i64 + (y0_img as i64 - pad_y as i64 - XTRANS_OVERLAP as i64);
                    if (0..h as i64).contains(&sy) {
                        sy as usize
                    } else {
                        reflect_xtrans(sy, low_y, high_y)
                    }
                })
                .collect();

            for tx in 0..nx {
                let x0_img = tx * XTRANS_CORE_EDGE;
                let p_xstart = x0_img.max(pad_x);
                let p_xend = (x0_img + XTRANS_CORE_EDGE).min(w + pad_x);
                let xs: Vec<usize> = (0..XTRANS_TILE_EDGE)
                    .map(|i| {
                        let sx = i as i64 + (x0_img as i64 - pad_x as i64 - XTRANS_OVERLAP as i64);
                        if (0..w as i64).contains(&sx) {
                            sx as usize
                        } else {
                            reflect_xtrans(sx, low_x, high_x)
                        }
                    })
                    .collect();

                let mut input_data = vec![0.0f32; XTRANS_TILE_EDGE * XTRANS_TILE_EDGE];
                input_data
                    .par_chunks_mut(XTRANS_TILE_EDGE)
                    .enumerate()
                    .for_each(|(j, dst_row)| {
                        let y = ys[j];
                        for (i, dst) in dst_row.iter_mut().enumerate() {
                            let x = xs[i];
                            let c = usize::from(pattern[y % 6][x % 6].min(2));
                            let b = mosaic.black_levels[c];
                            let wl = mosaic.white_levels[c].max(b + 1.0);
                            let norm = ((f32::from(mosaic.samples[y * w + x]) - b) / (wl - b)).max(0.0);
                            *dst = vst[c].forward(norm);
                        }
                    });

                let tensor = Tensor::from_array((
                    [1usize, 1, XTRANS_TILE_EDGE, XTRANS_TILE_EDGE],
                    input_data,
                ))
                .context("create X-Trans Greycard input tensor")?;
                let pred = {
                    let outputs = self
                        .session
                        .run(ort::inputs![&tensor])
                        .context("run Greycard X-Trans ONNX tile inference")?;
                    let out_v = outputs
                        .values()
                        .next()
                        .context("Greycard X-Trans returned no output tensor")?;
                    let (shape, vals) = out_v
                        .try_extract_tensor::<f32>()
                        .context("extract Greycard X-Trans output tensor")?;
                    ensure!(
                        shape.as_ref() == [1, 3, XTRANS_TILE_EDGE as i64, XTRANS_TILE_EDGE as i64],
                        "unexpected Greycard X-Trans shape {shape:?}"
                    );
                    vals.to_vec()
                };

                let plane_px = XTRANS_TILE_EDGE * XTRANS_TILE_EDGE;
                let j0 = p_ystart - y0_img + XTRANS_OVERLAP;
                let i0 = p_xstart - x0_img + XTRANS_OVERLAP;
                let y_count = p_yend.saturating_sub(p_ystart);
                let x_count = p_xend.saturating_sub(p_xstart);
                let iy0 = p_ystart - pad_y;
                let ix0 = p_xstart - pad_x;

                for dy in 0..y_count {
                    let wy = if ty > 0 {
                        smoothstep_64(dy)
                    } else if ty + 1 < ny {
                        smoothstep_64(y_count - 1 - dy)
                    } else {
                        1.0
                    };
                    let y = iy0 + dy;
                    let t_row = (j0 + dy) * XTRANS_TILE_EDGE + i0;
                    for dx in 0..x_count {
                        let wx = if tx > 0 {
                            smoothstep_64(dx)
                        } else if tx + 1 < nx {
                            smoothstep_64(x_count - 1 - dx)
                        } else {
                            1.0
                        };
                        let x = ix0 + dx;
                        // 3×3 neighborhood clip fallback (`>= 0.98` white level)
                        let mut nb_max = 0.0f32;
                        for oy in -1..=1isize {
                            let ny_p = (y as isize + oy).clamp(0, (h - 1) as isize) as usize;
                            for ox in -1..=1isize {
                                let nx_p = (x as isize + ox).clamp(0, (w - 1) as isize) as usize;
                                let nc = usize::from(pattern[ny_p % 6][nx_p % 6].min(2));
                                let b = mosaic.black_levels[nc];
                                let wl = mosaic.white_levels[nc].max(b + 1.0);
                                nb_max = nb_max.max((f32::from(mosaic.samples[ny_p * w + nx_p]) - b) / (wl - b));
                            }
                        }
                        let clip_t = ((nb_max - 0.72) / (0.98 - 0.72)).clamp(0.0, 1.0);
                        let clip_w = clip_t * clip_t * (3.0 - 2.0 * clip_t);
                        let nc = usize::from(pattern[y % 6][x % 6].min(2));
                        let orig = ((f32::from(mosaic.samples[y * w + x]) - mosaic.black_levels[nc])
                            / (mosaic.white_levels[nc] - mosaic.black_levels[nc]).max(1.0))
                        .max(0.0);

                        let q = t_row + dx;
                        let wt = wx.min(wy);
                        let dst = &mut accum_cam[y * w + x];
                        for c in 0..3 {
                            let d = pred[c * plane_px + q];
                            let clean = vst[c].inverse_clean(d);
                            let blended = clean * (1.0 - clip_w) + orig * clip_w;
                            dst[c] += blended * rel_wb[c] * wt;
                        }
                        dst[3] += wt;
                    }
                }
            }
        }

        // Normalize overlap weights, blend with base reference if 0 <= amount < 1, apply gain/matrix/orientation
        let blend_amt = amount.clamp(0.0, 1.0);
        let ref_dev = (blend_amt < 0.999)
            .then(|| pm_engine::rawler_loader::develop_mosaic_cpu(mosaic));
        let withheld_ev = mosaic.optical.as_ref().map_or(0.0, |o| o.withheld_exposure_ev);
        let dr_gain = if withheld_ev > 0.0 { 2.0f32.powf(withheld_ev) } else { 1.0 };

        let flip = mosaic.orientation;
        let transpose = (flip & 4) != 0;
        let flip_h = (flip & 1) != 0;
        let flip_v = (flip & 2) != 0;
        let (ow, oh) = if transpose { (h, w) } else { (w, h) };
        let one = f16::from_f32(1.0).to_le_bytes();
        let mut pixels_f16 = vec![0u8; ow * oh * 8];
        let rc = mosaic.rgb_cam;

        pixels_f16
            .par_chunks_mut(ow * 8)
            .enumerate()
            .for_each(|(oy, dst_row)| {
                for (ox, px) in dst_row.chunks_exact_mut(8).enumerate() {
                    let (mut sx, mut sy) = if transpose { (oy, ox) } else { (ox, oy) };
                    if flip_h {
                        sx = w - 1 - sx;
                    }
                    if flip_v {
                        sy = h - 1 - sy;
                    }
                    let a = accum_cam[sy * w + sx];
                    let denom = a[3].max(1e-6);
                    let cam = [a[0] / denom, a[1] / denom, a[2] / denom];
                    for c in 0..3 {
                        let lin = (rc[c][0] * cam[0] + rc[c][1] * cam[1] + rc[c][2] * cam[2])
                            .max(0.0)
                            * dr_gain;
                        let val = if let Some(ref_im) = &ref_dev {
                            let r16 = ref_im.rgb16[(oy * ow + ox) * 3 + c] as f32 / 65535.0;
                            r16 + (lin - r16) * blend_amt
                        } else {
                            lin
                        };
                        let bytes = f16::from_f32(val).to_le_bytes();
                        px[c * 2] = bytes[0];
                        px[c * 2 + 1] = bytes[1];
                    }
                    px[6..8].copy_from_slice(&one);
                }
            });

        Ok(DecodedImage {
            width: ow as u32,
            height: oh as u32,
            pixels_f16,
            encoding: SourceEncoding::LinearSrgb,
            as_shot_wb: mosaic.as_shot_wb,
            format: format!("RAW · {} {} (Greycard X-Trans AI)", mosaic.make, mosaic.model),
            exif: pm_engine::ExifInfo::default(),
            optical: mosaic.optical.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn xtrans_phase_alignment_handles_all_36_shifts_and_anscombe_roundtrips() {
        for sy in 0..6 {
            for sx in 0..6 {
                let mut shifted = [[0u8; 6]; 6];
                for y in 0..6 {
                    for x in 0..6 {
                        shifted[y][x] = XTRANS_TEMPLATE[(y + sy) % 6][(x + sx) % 6];
                    }
                }
                let (px, py) = align_xtrans_phase(&shifted).unwrap();
                assert!(
                    (0..6).all(|y| (0..6).all(|x| shifted[(y + py) % 6][(x + px) % 6] == XTRANS_TEMPLATE[y][x]))
                );
            }
        }
        let st = AnscombeStabilizer { shot: 0.002, shift: 0.01 };
        for v in [0.0f32, 0.05, 0.25, 0.75, 1.0] {
            let err = (st.inverse_clean(st.forward(v)) - v).abs();
            assert!(err < 1e-5, "Anscombe roundtrip error {err} for {v}");
        }
        assert!(smoothstep_64(0) < 0.02);
        assert!((smoothstep_64(64) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn greycard_xtrans_onnx_runs_real_active_area_xtrans_dng_when_installed() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf();
        let model = root.join("models/pretrained/raw/xtrans-fast.onnx");
        let dng = root.join("ml/build/research_calibraw/data/formats/image/active-area-xtrans.dng");
        let ort_so = root.join("models/onnxruntime-gpu/lib/libonnxruntime.so");
        if !model.is_file() || !dng.is_file() {
            return;
        }
        if ort_so.is_file() {
            let _ = crate::session::configure_ort_library(&ort_so);
        } else if std::env::var_os("ORT_DYLIB_PATH").is_none() {
            return;
        }
        let mosaic = pm_engine::raw::acquire_raw_mosaic(&dng).expect("acquire X-Trans DNG");
        let mut runner = GreycardXTransDenoise::new_cpu(model.to_str().unwrap())
            .expect("load Greycard xtrans-fast.onnx on CPU");
        let out = runner.denoise_mosaic(&mosaic, 1.0).expect("denoise X-Trans DNG");
        assert_eq!(out.width, mosaic.width);
        assert_eq!(out.height, mosaic.height);
        assert_eq!(out.pixels_f16.len(), (out.width * out.height * 8) as usize);
        assert!(out.pixels_f16.chunks_exact(8).all(|px| {
            f16::from_le_bytes([px[0], px[1]]).to_f32().is_finite()
                && f16::from_le_bytes([px[2], px[3]]).to_f32().is_finite()
                && f16::from_le_bytes([px[4], px[5]]).to_f32().is_finite()
        }));
    }
}
