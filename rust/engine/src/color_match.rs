//! Zero-pixel 200-byte CIE Lab D65 Reference Color Match statistics and skin-protected transfer.
//!
//! Extracts compact 7-quantile L* + (a*, b*) mean/std statistics (~48 B binary / <= 200 B JSON)
//! from any reference photo without retaining a single reference pixel or file path.
//! Matches `s7_color_finish.wgsl::apply_color_match` 1:1 on CPU and GPU.

use std::{path::Path, sync::Arc};

use anyhow::{ensure, Context, Result};
use half::f16;

use crate::{DecodedImage, SourceEncoding};

/// Spatial AI Color Match sidecar data passed from `pm-ai` through `pm-engine` to `pm-gpu-engine`.
#[derive(Clone, Debug, PartialEq)]
pub struct AiColorMatchData {
    pub lut_size: u32,
    /// Baked `(identity + delta_lut).clamp(0, 1)` table (`17^3 * 3 = 14,739` floats, R-fastest `[b, g, r, 3]`).
    pub lut_rgb: Arc<[f32]>,
    pub grid_d: u32,
    pub grid_h: u32,
    pub grid_w: u32,
    /// Row-major `ΔW(9) + b(3)` (`8 * 16 * 16 * 12 = 24,576` floats).
    pub grid_affine: Arc<[f32]>,
    pub content_hash: u64,
}

impl AiColorMatchData {
    /// Bake `identity_17 + delta_lut` `[17, 17, 17, 3]` and validate `grid_affine` `[8, 16, 16, 12]`.
    pub fn from_raw_outputs(delta_lut: &[f32], bilateral_grid: &[f32], content_hash: u64) -> Result<Self> {
        const N: usize = 17;
        const GD: usize = 8;
        const GH: usize = 16;
        const GW: usize = 16;
        ensure!(
            delta_lut.len() == N * N * N * 3,
            "delta_lut length {} != {}",
            delta_lut.len(),
            N * N * N * 3
        );
        ensure!(
            bilateral_grid.len() == GD * GH * GW * 12,
            "bilateral_grid length {} != {}",
            bilateral_grid.len(),
            GD * GH * GW * 12
        );
        ensure!(
            delta_lut.iter().chain(bilateral_grid.iter()).all(|v| v.is_finite()),
            "AI color match output contains non-finite value"
        );
        let mut lut_rgb = Vec::with_capacity(N * N * N * 3);
        let denom = (N - 1) as f32;
        for b in 0..N {
            let bf = b as f32 / denom;
            for g in 0..N {
                let gf = g as f32 / denom;
                for r in 0..N {
                    let rf = r as f32 / denom;
                    let idx = ((b * N + g) * N + r) * 3;
                    lut_rgb.push((rf + delta_lut[idx]).clamp(0.0, 1.0));
                    lut_rgb.push((gf + delta_lut[idx + 1]).clamp(0.0, 1.0));
                    lut_rgb.push((bf + delta_lut[idx + 2]).clamp(0.0, 1.0));
                }
            }
        }
        Ok(Self {
            lut_size: N as u32,
            lut_rgb: Arc::from(lut_rgb),
            grid_d: GD as u32,
            grid_h: GH as u32,
            grid_w: GW as u32,
            grid_affine: Arc::from(bilateral_grid.to_vec()),
            content_hash: content_hash.max(1),
        })
    }

    /// 1:1 CPU reference pixel evaluation matching `s7_color_finish.wgsl::apply_color_match`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_pixel_cpu(
        &self,
        srgb: [f32; 3],
        uv: [f32; 2],
        strength: f32,
        tone_scale: f32,
        color_scale: f32,
        skin_protect: f32,
        skin_weight: f32,
    ) -> [f32; 3] {
        let strength = strength.clamp(0.0, 1.0);
        if strength <= 1e-4 {
            return srgb;
        }
        let clamped_in = [
            srgb[0].clamp(0.0, 1.0),
            srgb[1].clamp(0.0, 1.0),
            srgb[2].clamp(0.0, 1.0),
        ];
        let c_lut = sample_lut_3d_tetra_cpu(&self.lut_rgb, self.lut_size as usize, clamped_in);
        let luma = (0.2126 * clamped_in[0] + 0.7152 * clamped_in[1] + 0.0722 * clamped_in[2]).clamp(0.0, 1.0);
        let cand = sample_bilateral_affine_cpu(
            &self.grid_affine,
            self.grid_d as usize,
            self.grid_h as usize,
            self.grid_w as usize,
            [uv[0].clamp(0.0, 1.0), uv[1].clamp(0.0, 1.0)],
            luma,
            c_lut,
        );
        let src_lab = srgb_to_lab_d65(srgb);
        let cand_lab = srgb_to_lab_d65(cand);
        let prot = skin_protect.clamp(0.0, 1.0);
        let sw = skin_weight.clamp(0.0, 1.0);
        let l_mix = strength * tone_scale.clamp(0.0, 2.0) * (1.0 - 0.30 * prot * sw);
        let ab_mix = strength * color_scale.clamp(0.0, 2.0) * (1.0 - (prot * 1.35).clamp(0.0, 0.96) * sw);
        let out_l = (src_lab[0] + (cand_lab[0] - src_lab[0]) * l_mix).clamp(0.0, 100.0);
        let out_a = src_lab[1] + (cand_lab[1] - src_lab[1]) * ab_mix;
        let out_b = src_lab[2] + (cand_lab[2] - src_lab[2]) * ab_mix;
        lab_d65_to_srgb([out_l, out_a, out_b])
    }
}

fn lut_at(lut: &[f32], n: usize, r: usize, g: usize, b: usize) -> [f32; 3] {
    let idx = (r + (g + b * n) * n) * 3;
    [lut[idx], lut[idx + 1], lut[idx + 2]]
}

fn sample_lut_3d_tetra_cpu(lut: &[f32], n: usize, srgb: [f32; 3]) -> [f32; 3] {
    let scale = (n - 1) as f32;
    let sr = srgb[0] * scale;
    let sg = srgb[1] * scale;
    let sb = srgb[2] * scale;
    let r0 = (sr.floor() as usize).min(n - 1);
    let g0 = (sg.floor() as usize).min(n - 1);
    let b0 = (sb.floor() as usize).min(n - 1);
    let r1 = (r0 + 1).min(n - 1);
    let g1 = (g0 + 1).min(n - 1);
    let b1 = (b0 + 1).min(n - 1);
    let fr = sr - r0 as f32;
    let fg = sg - g0 as f32;
    let fb = sb - b0 as f32;

    let c000 = lut_at(lut, n, r0, g0, b0);
    let c111 = lut_at(lut, n, r1, g1, b1);
    let (c_a, c_b, wa, wb, wc) = if fr >= fg {
        if fg >= fb {
            (lut_at(lut, n, r1, g0, b0), lut_at(lut, n, r1, g1, b0), fr - fg, fg - fb, fb)
        } else if fr >= fb {
            (lut_at(lut, n, r1, g0, b0), lut_at(lut, n, r1, g0, b1), fr - fb, fb - fg, fg)
        } else {
            (lut_at(lut, n, r0, g0, b1), lut_at(lut, n, r1, g0, b1), fb - fr, fr - fg, fg)
        }
    } else if fb > fg {
        (lut_at(lut, n, r0, g0, b1), lut_at(lut, n, r0, g1, b1), fb - fg, fg - fr, fr)
    } else if fb > fr {
        (lut_at(lut, n, r0, g1, b0), lut_at(lut, n, r0, g1, b1), fg - fb, fb - fr, fr)
    } else {
        (lut_at(lut, n, r0, g1, b0), lut_at(lut, n, r1, g1, b0), fg - fr, fr - fb, fb)
    };
    let w0 = 1.0 - wa - wb - wc;
    [
        (c000[0] * w0 + c_a[0] * wa + c_b[0] * wb + c111[0] * wc).clamp(0.0, 1.0),
        (c000[1] * w0 + c_a[1] * wa + c_b[1] * wb + c111[1] * wc).clamp(0.0, 1.0),
        (c000[2] * w0 + c_a[2] * wa + c_b[2] * wb + c111[2] * wc).clamp(0.0, 1.0),
    ]
}

fn sample_bilateral_affine_cpu(
    grid: &[f32],
    gd: usize,
    gh: usize,
    gw: usize,
    uv: [f32; 2],
    luma: f32,
    c_lut: [f32; 3],
) -> [f32; 3] {
    let fx = (uv[0] * gw as f32 - 0.5).clamp(0.0, (gw - 1) as f32);
    let fy = (uv[1] * gh as f32 - 0.5).clamp(0.0, (gh - 1) as f32);
    let fz = luma.clamp(0.0, 1.0) * (gd - 1) as f32;
    let x0 = (fx.floor() as usize).min(gw - 1);
    let y0 = (fy.floor() as usize).min(gh - 1);
    let z0 = (fz.floor() as usize).min(gd - 1);
    let x1 = (x0 + 1).min(gw - 1);
    let y1 = (y0 + 1).min(gh - 1);
    let z1 = (z0 + 1).min(gd - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let tz = fz - z0 as f32;

    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let s000 = ((z0 * gh + y0) * gw + x0) * 12;
    let s001 = ((z0 * gh + y0) * gw + x1) * 12;
    let s010 = ((z0 * gh + y1) * gw + x0) * 12;
    let s011 = ((z0 * gh + y1) * gw + x1) * 12;
    let s100 = ((z1 * gh + y0) * gw + x0) * 12;
    let s101 = ((z1 * gh + y0) * gw + x1) * 12;
    let s110 = ((z1 * gh + y1) * gw + x0) * 12;
    let s111 = ((z1 * gh + y1) * gw + x1) * 12;
    let mut aff = [0.0_f32; 12];
    for k in 0..12 {
        let a00 = mix(grid[s000 + k], grid[s001 + k], tx);
        let a01 = mix(grid[s010 + k], grid[s011 + k], tx);
        let a10 = mix(grid[s100 + k], grid[s101 + k], tx);
        let a11 = mix(grid[s110 + k], grid[s111 + k], tx);
        aff[k] = mix(mix(a00, a01, ty), mix(a10, a11, ty), tz);
    }
    [
        (c_lut[0] + aff[0] * c_lut[0] + aff[1] * c_lut[1] + aff[2] * c_lut[2] + aff[9]).clamp(0.0, 1.0),
        (c_lut[1] + aff[3] * c_lut[0] + aff[4] * c_lut[1] + aff[5] * c_lut[2] + aff[10]).clamp(0.0, 1.0),
        (c_lut[2] + aff[6] * c_lut[0] + aff[7] * c_lut[1] + aff[8] * c_lut[2] + aff[11]).clamp(0.0, 1.0),
    ]
}

/// Quantile probabilities `[2%, 10%, 25%, 50%, 75%, 90%, 98%]` for monotone L* tone matching.
pub const LAB_L_QUANTILES: [f32; 7] = [0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98];

/// Compact zero-pixel CIE Lab D65 distribution descriptor (48 bytes binary, <= 200 bytes JSON).
/// All fields are finite `f32` values so `AdjustParams` stays `Copy` and passes strict numeric validation.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct ColorMatchStats {
    /// `0.0` = inactive/empty, `1.0` = valid reference statistics.
    pub valid: f32,
    /// Seven ordered CIE `L*` quantiles `[p02, p10, p25, p50, p75, p90, p98]` in `0.0..=100.0`.
    pub l_quantiles: [f32; 7],
    /// Mean of CIE `a*`.
    pub a_mean: f32,
    /// Standard deviation of CIE `a*`.
    pub a_std: f32,
    /// Mean of CIE `b*`.
    pub b_mean: f32,
    /// Standard deviation of CIE `b*`.
    pub b_std: f32,
}

impl Default for ColorMatchStats {
    fn default() -> Self {
        Self {
            valid: 0.0,
            l_quantiles: [2.0, 10.0, 25.0, 50.0, 75.0, 90.0, 98.0],
            a_mean: 0.0,
            a_std: 10.0,
            b_mean: 0.0,
            b_std: 10.0,
        }
    }
}

impl ColorMatchStats {
    /// Returns true when this descriptor contains valid, non-degenerate reference statistics.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.valid > 0.5 && self.l_quantiles[6] > self.l_quantiles[0] + 1e-3
    }

    /// Validate all fields for finiteness and domain bounds.
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.valid.is_finite() && (self.valid == 0.0 || self.valid == 1.0),
            "colorMatchStats.valid must be 0 or 1"
        );
        for (i, &q) in self.l_quantiles.iter().enumerate() {
            ensure!(
                q.is_finite() && (0.0..=100.0).contains(&q),
                "colorMatchStats.lQuantiles[{i}] out of 0..=100"
            );
            if i > 0 {
                ensure!(
                    q >= self.l_quantiles[i - 1],
                    "colorMatchStats.lQuantiles must be non-decreasing"
                );
            }
        }
        ensure!(
            self.a_mean.is_finite()
                && self.b_mean.is_finite()
                && (-140.0..=140.0).contains(&self.a_mean)
                && (-140.0..=140.0).contains(&self.b_mean),
            "colorMatchStats a/b mean out of range"
        );
        ensure!(
            self.a_std.is_finite()
                && self.b_std.is_finite()
                && (0.0..=140.0).contains(&self.a_std)
                && (0.0..=140.0).contains(&self.b_std),
            "colorMatchStats a/b std out of range"
        );
        Ok(())
    }

    /// Quantize fields to 2 decimal places so compact JSON serialization stays <= 200 bytes.
    pub fn quantized_for_preset(&self) -> Self {
        let q2 = |v: f32| (v * 100.0).round() / 100.0;
        let mut lq = self.l_quantiles.map(q2);
        for i in 1..7 {
            if lq[i] < lq[i - 1] {
                lq[i] = lq[i - 1];
            }
        }
        Self {
            valid: if self.valid > 0.5 { 1.0 } else { 0.0 },
            l_quantiles: lq,
            a_mean: q2(self.a_mean),
            a_std: q2(self.a_std).max(0.01),
            b_mean: q2(self.b_mean),
            b_std: q2(self.b_std).max(0.01),
        }
    }

    /// Extract Lab 7-quantile + (a*, b*) mean/std from packed 8-bit sRGB pixels (`channels >= 3`).
    pub fn from_srgb_u8(pixels: &[u8], channels: usize, width: u32, height: u32) -> Result<Self> {
        ensure!(
            channels >= 3 && width > 0 && height > 0,
            "invalid image geometry for color match extraction"
        );
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(channels))
            .context("color match pixel buffer size overflow")?;
        ensure!(
            pixels.len() >= expected,
            "pixel buffer too small for {width}x{height}x{channels}"
        );

        // Deterministic stride sampling onto <= 256x256 grid (<= 65,536 samples, < 2 ms).
        let step_x = ((width as usize) / 256).max(1);
        let step_y = ((height as usize) / 256).max(1);
        let est = ((width as usize) / step_x + 1) * ((height as usize) / step_y + 1);
        let mut ls = Vec::with_capacity(est);
        let mut sum_a = 0.0_f64;
        let mut sum_a2 = 0.0_f64;
        let mut sum_b = 0.0_f64;
        let mut sum_b2 = 0.0_f64;

        let mut y = 0usize;
        while y < height as usize {
            let row = y * width as usize * channels;
            let mut x = 0usize;
            while x < width as usize {
                let off = row + x * channels;
                let srgb = [
                    pixels[off] as f32 / 255.0,
                    pixels[off + 1] as f32 / 255.0,
                    pixels[off + 2] as f32 / 255.0,
                ];
                let [l, a, b] = srgb_to_lab_d65(srgb);
                ls.push(l);
                let ad = f64::from(a);
                let bd = f64::from(b);
                sum_a += ad;
                sum_a2 += ad * ad;
                sum_b += bd;
                sum_b2 += bd * bd;
                x += step_x;
            }
            y += step_y;
        }
        finalize_stats(ls, sum_a, sum_a2, sum_b, sum_b2)
    }

    /// Extract Lab statistics directly from a decoded RGBA-f16 engine image (LinearSrgb or GammaSrgb).
    pub fn from_decoded_image(decoded: &DecodedImage) -> Result<Self> {
        let width = decoded.width as usize;
        let height = decoded.height as usize;
        ensure!(width > 0 && height > 0, "empty decoded image");
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(8))
            .context("decoded image size overflow")?;
        ensure!(
            decoded.pixels_f16.len() >= expected,
            "decoded RGBA-f16 buffer shorter than dimensions"
        );
        let is_linear = decoded.encoding == SourceEncoding::LinearSrgb;
        // Exact S5 RAW film-shoulder exposure reference (`wgpu_params.rs::pack_tone`)
        let source_y = (-(0.7 - decoded.exif.exposure_bias.clamp(-5.0, 5.0))).exp2();
        let denom_y = (source_y + 0.000244140625_f32).max(1.0 / 65536.0);

        let step_x = (width / 256).max(1);
        let step_y = (height / 256).max(1);
        let est = (width / step_x + 1) * (height / step_y + 1);
        let mut ls = Vec::with_capacity(est);
        let mut sum_a = 0.0_f64;
        let mut sum_a2 = 0.0_f64;
        let mut sum_b = 0.0_f64;
        let mut sum_b2 = 0.0_f64;

        let mut y = 0usize;
        while y < height {
            let row = y * width * 8;
            let mut x = 0usize;
            while x < width {
                let off = row + x * 8;
                let r = f16::from_le_bytes([decoded.pixels_f16[off], decoded.pixels_f16[off + 1]]).to_f32();
                let g = f16::from_le_bytes([decoded.pixels_f16[off + 2], decoded.pixels_f16[off + 3]]).to_f32();
                let b = f16::from_le_bytes([decoded.pixels_f16[off + 4], decoded.pixels_f16[off + 5]]).to_f32();
                let lin = if is_linear {
                    // Exact match to `s5_tone_local.wgsl` neutral RAW film shoulder so
                    // source stats match the display sRGB tones entering S7 color match 1:1.
                    let clean = [r.max(0.0), g.max(0.0), b.max(0.0)];
                    let y_lin = 0.30 * clean[0] + 0.59 * clean[1] + 0.11 * clean[2];
                    let scene = (y_lin + 0.000244140625_f32) / denom_y;
                    let film = (0.0014263709_f32 + scene).powf(1.5);
                    let mapped_y = (film / (0.35435542_f32 + film)).clamp(0.0, 1.0);
                    if y_lin > 1.0 / 65536.0 {
                        let scale = mapped_y / y_lin;
                        [
                            (clean[0] * scale).clamp(0.0, 1.0),
                            (clean[1] * scale).clamp(0.0, 1.0),
                            (clean[2] * scale).clamp(0.0, 1.0),
                        ]
                    } else {
                        [mapped_y, mapped_y, mapped_y]
                    }
                } else {
                    [
                        srgb_to_linear_ch(r.clamp(0.0, 1.0)),
                        srgb_to_linear_ch(g.clamp(0.0, 1.0)),
                        srgb_to_linear_ch(b.clamp(0.0, 1.0)),
                    ]
                };
                let [l, a, bv] = linear_srgb_to_lab_d65(lin);
                ls.push(l);
                let ad = f64::from(a);
                let bd = f64::from(bv);
                sum_a += ad;
                sum_a2 += ad * ad;
                sum_b += bd;
                sum_b2 += bd * bd;
                x += step_x;
            }
            y += step_y;
        }
        finalize_stats(ls, sum_a, sum_a2, sum_b, sum_b2)
    }

    /// Extract 200B Lab reference color statistics from any image file on disk (JPEG/PNG/TIFF/WebP/RAW).
    pub fn from_image_file(path: &Path) -> Result<Self> {
        if let Ok(img) = image::open(path) {
            let rgb = img.to_rgb8();
            return Self::from_srgb_u8(rgb.as_raw(), 3, rgb.width(), rgb.height());
        }
        let decoded = crate::decode::decode_file(path)
            .with_context(|| format!("decode reference color image {}", path.display()))?;
        Self::from_decoded_image(&decoded)
    }

    /// CPU reference pixel transfer matching `s7_color_finish.wgsl::apply_color_match` 1:1.
    pub fn apply_pixel_cpu(
        &self,
        src: &Self,
        srgb: [f32; 3],
        strength: f32,
        skin_protect: f32,
        skin_weight: f32,
    ) -> [f32; 3] {
        let strength = strength.clamp(0.0, 1.0);
        if strength <= 1e-4 || !self.is_active() || !src.is_active() {
            return srgb;
        }
        let [l, a, b] = srgb_to_lab_d65(srgb);
        let dl_raw = eval_quantile_l_transfer(l, &src.l_quantiles, &self.l_quantiles) - l;
        let dl = 20.0 * (dl_raw / 20.0).tanh();
        let scale_a = (self.a_std / src.a_std.max(2.0)).clamp(0.55, 1.65);
        let scale_b = (self.b_std / src.b_std.max(2.0)).clamp(0.55, 1.65);
        let da_raw = ((a - src.a_mean) * scale_a + self.a_mean) - a;
        let db_raw = ((b - src.b_mean) * scale_b + self.b_mean) - b;
        let da = 34.0 * (da_raw / 34.0).tanh();
        let db = 34.0 * (db_raw / 34.0).tanh();

        let prot = skin_protect.clamp(0.0, 1.0);
        let sw = skin_weight.clamp(0.0, 1.0);
        let ab_mix = strength * (1.0 - (prot * 1.35).clamp(0.0, 0.96) * sw);
        let l_mix = strength * 0.55 * (1.0 - 0.30 * prot * sw);

        let out_l = (l + dl * l_mix).clamp(0.0, 100.0);
        let out_a = a + da * ab_mix;
        let out_b = b + db * ab_mix;
        lab_d65_to_srgb([out_l, out_a, out_b])
    }
}

fn finalize_stats(
    mut ls: Vec<f32>,
    sum_a: f64,
    sum_a2: f64,
    sum_b: f64,
    sum_b2: f64,
) -> Result<ColorMatchStats> {
    ensure!(!ls.is_empty(), "no valid samples extracted for color match");
    ls.sort_by(|x, y| x.total_cmp(y));
    let n = ls.len();
    let nf = n as f64;
    let mut l_quantiles = [0.0_f32; 7];
    for (i, &p) in LAB_L_QUANTILES.iter().enumerate() {
        let pos = (p * (n.saturating_sub(1) as f32)).clamp(0.0, (n - 1) as f32);
        let lo = pos.floor() as usize;
        let hi = (lo + 1).min(n - 1);
        let frac = pos - lo as f32;
        l_quantiles[i] = (ls[lo] + (ls[hi] - ls[lo]) * frac).clamp(0.0, 100.0);
    }
    // Ensure strictly non-degenerate span even on nearly flat images
    if l_quantiles[6] <= l_quantiles[0] + 0.5 {
        let mid = l_quantiles[3].clamp(2.0, 98.0);
        for (i, &p) in LAB_L_QUANTILES.iter().enumerate() {
            l_quantiles[i] = (mid + (p - 0.5) * 4.0).clamp(0.0, 100.0);
        }
    }
    let a_mean = (sum_a / nf) as f32;
    let b_mean = (sum_b / nf) as f32;
    let a_var = (sum_a2 / nf - f64::from(a_mean) * f64::from(a_mean)).max(0.0);
    let b_var = (sum_b2 / nf - f64::from(b_mean) * f64::from(b_mean)).max(0.0);
    let stats = ColorMatchStats {
        valid: 1.0,
        l_quantiles,
        a_mean: a_mean.clamp(-128.0, 128.0),
        a_std: (a_var.sqrt() as f32).clamp(0.5, 128.0),
        b_mean: b_mean.clamp(-128.0, 128.0),
        b_std: (b_var.sqrt() as f32).clamp(0.5, 128.0),
    }
    .quantized_for_preset();
    stats.validate()?;
    Ok(stats)
}

#[inline]
fn srgb_to_linear_ch(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb_ch(v: f32) -> f32 {
    let x = v.clamp(0.0, 1.0);
    if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
pub fn linear_srgb_to_lab_d65(lin: [f32; 3]) -> [f32; 3] {
    let x = (0.4124564 * lin[0] + 0.3575761 * lin[1] + 0.1804375 * lin[2]) / 0.95047;
    let y = 0.2126729 * lin[0] + 0.7151522 * lin[1] + 0.0721750 * lin[2];
    let z = (0.0193339 * lin[0] + 0.1191920 * lin[1] + 0.9503041 * lin[2]) / 1.08883;
    let f = |t: f32| {
        let t = t.max(0.0);
        if t > 0.008856452 {
            t.cbrt()
        } else {
            7.787037 * t + 16.0 / 116.0
        }
    };
    let fx = f(x);
    let fy = f(y);
    let fz = f(z);
    [116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)]
}

#[inline]
pub fn srgb_to_lab_d65(srgb: [f32; 3]) -> [f32; 3] {
    linear_srgb_to_lab_d65([
        srgb_to_linear_ch(srgb[0]),
        srgb_to_linear_ch(srgb[1]),
        srgb_to_linear_ch(srgb[2]),
    ])
}

#[inline]
pub fn lab_d65_to_srgb(lab: [f32; 3]) -> [f32; 3] {
    let fy = (lab[0] + 16.0) / 116.0;
    let fx = fy + lab[1] / 500.0;
    let fz = fy - lab[2] / 200.0;
    let inv = |t: f32| {
        if t > 0.20689655 {
            t * t * t
        } else {
            (t - 16.0 / 116.0) / 7.787037
        }
    };
    let x = inv(fx) * 0.95047;
    let y = inv(fy);
    let z = inv(fz) * 1.08883;
    let r = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
    let g = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
    let b = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;
    [
        linear_to_srgb_ch(r),
        linear_to_srgb_ch(g),
        linear_to_srgb_ch(b),
    ]
}

#[inline]
pub fn eval_quantile_l_transfer(l: f32, src_q: &[f32; 7], ref_q: &[f32; 7]) -> f32 {
    if l <= src_q[0] {
        let t = (l / src_q[0].max(1e-3)).clamp(0.0, 1.0);
        return ref_q[0] * t;
    }
    if l >= src_q[6] {
        let span = (100.0 - src_q[6]).max(1e-3);
        let t = ((l - src_q[6]) / span).clamp(0.0, 1.0);
        return ref_q[6] + (100.0 - ref_q[6]) * t;
    }
    for i in 0..6 {
        if l <= src_q[i + 1] {
            let span = (src_q[i + 1] - src_q[i]).max(1e-3);
            let t = ((l - src_q[i]) / span).clamp(0.0, 1.0);
            return ref_q[i] + (ref_q[i + 1] - ref_q[i]) * t;
        }
    }
    ref_q[6]
}
