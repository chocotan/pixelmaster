//! Zero-pixel 200-byte CIE Lab D65 Reference Color Match statistics and skin-protected transfer.
//!
//! Extracts compact 7-quantile L* + (a*, b*) mean/std statistics (~48 B binary / <= 200 B JSON)
//! from any reference photo without retaining a single reference pixel or file path.
//! Matches `s7_color_finish.wgsl::apply_color_match` 1:1 on CPU and GPU.

use std::path::Path;

use anyhow::{ensure, Context, Result};
use half::f16;

use crate::{DecodedImage, SourceEncoding};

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
