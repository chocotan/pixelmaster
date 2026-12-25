//! Single-source CPU/GPU radial optical correction LUT contract (`@binding(7)` in S1).
//!
//! All optical providers (RAW embedded Sony/Fuji/DNG, Lensfun v1/v2, user LCP) bake into
//! this unified 4,160-byte radial table so WGSL stays branch-free and CPU inverse backmap
//! (AI masks, liquify, 100MP tiled export) remains mathematically identical to the GPU.

use std::hash::{Hash, Hasher};

pub const OPTICAL_LUT_TAPS: usize = 256;

/// Fixed 4,160-byte (48B header + 4 * 1,024B tables, 16-byte aligned) optical LUT shared
/// between `pm-render-contract`, `pm-engine`, `pm-gpu-engine`, and `s1_geometry.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OpticalCorrectionLut {
    /// Bitmask: `FLAG_DISTORTION | FLAG_TCA | FLAG_VIGNETTE | FLAG_TANGENTIAL`.
    pub flags: u32,
    /// Inscribed no-black-border zoom scale (`<= 1.0`, identity `1.0`).
    pub auto_crop_scale: f32,
    /// Optical center in decoded full-source pixel-boundary coordinates `[0..width, 0..height]`.
    /// Compensates asymmetric `crop_bounds` margins and 90-degree orientation flips.
    pub optical_center_px: [f32; 2],
    /// Reciprocal normalization radius for distortion & TCA (`1.0 / norm_radius_px`).
    pub inv_r_dist_px: f32,
    /// Maximum normalized radius covered by `distortion_scale` / `tca_*_scale` (index 255).
    pub r_max_dist: f32,
    /// Reciprocal normalization radius for vignetting (`1.0 / half_diag_px`).
    pub inv_r_vig_px: f32,
    /// Maximum normalized radius covered by `vignette_gain` (index 255).
    pub r_max_vig: f32,
    /// Reserved tangential distortion `[p1, p2]` for Phase 3 LCP; must be `[0.0, 0.0]` in Phase 1.
    pub tangential: [f32; 2],
    /// Explicit 16-byte alignment padding; always `[0.0, 0.0]`.
    pub _pad: [f32; 2],
    /// Radial ratio `r_d / r_u`; `r * distortion_scale(r)` must be strictly increasing.
    pub distortion_scale: [f32; OPTICAL_LUT_TAPS],
    /// Radial ratio `r_R / r_G` applied on top of undistorted sensor coordinates.
    pub tca_r_scale: [f32; OPTICAL_LUT_TAPS],
    /// Radial ratio `r_B / r_G` applied on top of undistorted sensor coordinates.
    pub tca_b_scale: [f32; OPTICAL_LUT_TAPS],
    /// Linear-light multiplicative vignetting gain clamped to `[0.25, 4.0]`.
    pub vignette_gain: [f32; OPTICAL_LUT_TAPS],
}

impl OpticalCorrectionLut {
    pub const HEADER_BYTES: usize = 48;
    pub const BYTE_SIZE: usize = Self::HEADER_BYTES + 4 * OPTICAL_LUT_TAPS * 4;
    pub const FLAG_DISTORTION: u32 = 1 << 0;
    pub const FLAG_TCA: u32 = 1 << 1;
    pub const FLAG_VIGNETTE: u32 = 1 << 2;
    pub const FLAG_TANGENTIAL: u32 = 1 << 3;
    pub const MIN_VIGNETTE_GAIN: f32 = 0.25;
    pub const MAX_VIGNETTE_GAIN: f32 = 4.0;

    /// Identity table that leaves every coordinate and linear pixel value unchanged.
    pub fn identity(width: u32, height: u32) -> Self {
        let w = width.max(1) as f32;
        let h = height.max(1) as f32;
        let half_short = (w.min(h) * 0.5).max(1.0);
        let half_diag = (w * w + h * h).sqrt() * 0.5;
        let r_max_dist = (half_diag / half_short).max(1.0);
        Self {
            flags: 0,
            auto_crop_scale: 1.0,
            optical_center_px: [w * 0.5, h * 0.5],
            inv_r_dist_px: 1.0 / half_short,
            r_max_dist,
            inv_r_vig_px: 1.0 / half_diag.max(1.0),
            r_max_vig: 1.0,
            tangential: [0.0, 0.0],
            _pad: [0.0, 0.0],
            distortion_scale: [1.0; OPTICAL_LUT_TAPS],
            tca_r_scale: [1.0; OPTICAL_LUT_TAPS],
            tca_b_scale: [1.0; OPTICAL_LUT_TAPS],
            vignette_gain: [1.0; OPTICAL_LUT_TAPS],
        }
    }

    #[inline]
    pub fn has_distortion(&self) -> bool {
        (self.flags & Self::FLAG_DISTORTION) != 0
    }

    #[inline]
    pub fn has_tca(&self) -> bool {
        (self.flags & Self::FLAG_TCA) != 0
    }

    #[inline]
    pub fn has_vignette(&self) -> bool {
        (self.flags & Self::FLAG_VIGNETTE) != 0
    }

    #[inline]
    pub fn has_geometry_warp(&self) -> bool {
        self.has_distortion() || (self.auto_crop_scale - 1.0).abs() > 1e-6
    }

    #[inline]
    pub fn is_identity(&self) -> bool {
        self.flags == 0 && (self.auto_crop_scale - 1.0).abs() <= 1e-6
    }

    /// Validate finiteness, bounds, radial monotonicity, and Phase-1 zero tangential invariant.
    pub fn validate(&self) -> Result<(), &'static str> {
        if (self.flags & !0b1111) != 0 {
            return Err("optical LUT has unknown flag bits");
        }
        if (self.flags & Self::FLAG_TANGENTIAL) != 0
            || self.tangential[0] != 0.0
            || self.tangential[1] != 0.0
        {
            return Err("tangential optical distortion is reserved and must be zero in Phase 1");
        }
        let scalars = [
            self.auto_crop_scale,
            self.optical_center_px[0],
            self.optical_center_px[1],
            self.inv_r_dist_px,
            self.r_max_dist,
            self.inv_r_vig_px,
            self.r_max_vig,
        ];
        if !scalars.into_iter().all(f32::is_finite) {
            return Err("optical LUT header contains non-finite value");
        }
        if !(0.05..=1.0).contains(&self.auto_crop_scale) {
            return Err("optical LUT auto_crop_scale out of 0.05..=1.0");
        }
        if self.inv_r_dist_px <= 0.0
            || self.r_max_dist <= 0.0
            || self.inv_r_vig_px <= 0.0
            || self.r_max_vig <= 0.0
        {
            return Err("optical LUT radii must be strictly positive");
        }
        let mut prev_mapped = -1.0_f64;
        let denom = (OPTICAL_LUT_TAPS - 1) as f64;
        for i in 0..OPTICAL_LUT_TAPS {
            let d = self.distortion_scale[i];
            let tr = self.tca_r_scale[i];
            let tb = self.tca_b_scale[i];
            let v = self.vignette_gain[i];
            if !d.is_finite() || !(0.05..=4.0).contains(&d) {
                return Err("optical LUT distortion_scale out of bounds");
            }
            if !tr.is_finite() || !(0.5..=2.0).contains(&tr) || !tb.is_finite() || !(0.5..=2.0).contains(&tb) {
                return Err("optical LUT tca scale out of bounds");
            }
            if !v.is_finite() || !(Self::MIN_VIGNETTE_GAIN..=Self::MAX_VIGNETTE_GAIN).contains(&v) {
                return Err("optical LUT vignette_gain out of bounds");
            }
            let r = (i as f64 / denom) * self.r_max_dist as f64;
            let mapped = r * d as f64;
            if i > 0 && mapped <= prev_mapped + 1e-7 {
                return Err("optical LUT radial distortion map is not strictly increasing");
            }
            prev_mapped = mapped;
        }
        Ok(())
    }

    /// Deterministic bit-level content hash for GPU cache keys, `source_fields`, and SDK digests.
    pub fn content_hash(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        let bits = |v: f32| if v == 0.0 { 0u32 } else { v.to_bits() };
        self.flags.hash(&mut h);
        bits(self.auto_crop_scale).hash(&mut h);
        bits(self.optical_center_px[0]).hash(&mut h);
        bits(self.optical_center_px[1]).hash(&mut h);
        bits(self.inv_r_dist_px).hash(&mut h);
        bits(self.r_max_dist).hash(&mut h);
        bits(self.inv_r_vig_px).hash(&mut h);
        bits(self.r_max_vig).hash(&mut h);
        bits(self.tangential[0]).hash(&mut h);
        bits(self.tangential[1]).hash(&mut h);
        for table in [
            &self.distortion_scale,
            &self.tca_r_scale,
            &self.tca_b_scale,
            &self.vignette_gain,
        ] {
            for &v in table {
                bits(v).hash(&mut h);
            }
        }
        h.finish()
    }

    /// Serialize to exact little-endian GPU storage buffer bytes matching WGSL `OpticalLut`.
    pub fn to_le_bytes(&self) -> [u8; Self::BYTE_SIZE] {
        let mut out = [0u8; Self::BYTE_SIZE];
        let mut off = 0usize;
        out[off..off + 4].copy_from_slice(&self.flags.to_le_bytes());
        off += 4;
        for v in [
            self.auto_crop_scale,
            self.optical_center_px[0],
            self.optical_center_px[1],
            self.inv_r_dist_px,
            self.r_max_dist,
            self.inv_r_vig_px,
            self.r_max_vig,
            self.tangential[0],
            self.tangential[1],
            0.0,
            0.0,
        ] {
            out[off..off + 4].copy_from_slice(&v.to_le_bytes());
            off += 4;
        }
        debug_assert_eq!(off, Self::HEADER_BYTES);
        for table in [
            &self.distortion_scale,
            &self.tca_r_scale,
            &self.tca_b_scale,
            &self.vignette_gain,
        ] {
            for &v in table {
                out[off..off + 4].copy_from_slice(&v.to_le_bytes());
                off += 4;
            }
        }
        debug_assert_eq!(off, Self::BYTE_SIZE);
        out
    }

    #[inline]
    pub fn eval_distortion_scale(&self, r_norm: f32) -> f32 {
        sample_lut_f32(&self.distortion_scale, r_norm, self.r_max_dist)
    }

    #[inline]
    pub fn eval_tca_r_scale(&self, r_norm: f32) -> f32 {
        sample_lut_f32(&self.tca_r_scale, r_norm, self.r_max_dist)
    }

    #[inline]
    pub fn eval_tca_b_scale(&self, r_norm: f32) -> f32 {
        sample_lut_f32(&self.tca_b_scale, r_norm, self.r_max_dist)
    }

    #[inline]
    pub fn eval_vignette_gain(&self, r_norm: f32) -> f32 {
        sample_lut_f32(&self.vignette_gain, r_norm, self.r_max_vig)
    }
}

#[inline]
fn sample_lut_f32(table: &[f32; OPTICAL_LUT_TAPS], r_norm: f32, r_max: f32) -> f32 {
    let last = (OPTICAL_LUT_TAPS - 1) as f32;
    let u = (r_norm / r_max).clamp(0.0, 1.0) * last;
    let i0 = (u.floor() as usize).min(OPTICAL_LUT_TAPS - 1);
    let i1 = (i0 + 1).min(OPTICAL_LUT_TAPS - 1);
    let t = u - i0 as f32;
    table[i0] + (table[i1] - table[i0]) * t
}

#[inline]
fn sample_lut_f64(table: &[f32; OPTICAL_LUT_TAPS], r_norm: f64, r_max: f64) -> f64 {
    let last = (OPTICAL_LUT_TAPS - 1) as f64;
    let u = (r_norm / r_max).clamp(0.0, 1.0) * last;
    let i0 = (u.floor() as usize).min(OPTICAL_LUT_TAPS - 1);
    let i1 = (i0 + 1).min(OPTICAL_LUT_TAPS - 1);
    let t = u - i0 as f64;
    let a = table[i0] as f64;
    let b = table[i1] as f64;
    a + (b - a) * t
}

/// Output pixel-boundary coordinate -> distorted sensor pixel-boundary coordinate.
/// Exact mirror of `s1_geometry.wgsl::apply_optical_distortion`.
pub fn optical_backmap(p: [f32; 2], lut: &OpticalCorrectionLut) -> [f32; 2] {
    if !lut.has_geometry_warp() {
        return p;
    }
    let dx = (p[0] - lut.optical_center_px[0]) * lut.auto_crop_scale;
    let dy = (p[1] - lut.optical_center_px[1]) * lut.auto_crop_scale;
    let scale = if lut.has_distortion() {
        let r_norm = (dx * dx + dy * dy).sqrt() * lut.inv_r_dist_px;
        lut.eval_distortion_scale(r_norm)
    } else {
        1.0
    };
    [
        lut.optical_center_px[0] + dx * scale,
        lut.optical_center_px[1] + dy * scale,
    ]
}

/// Exact inverse of `optical_backmap` via polar 1D bisection (48 steps).
pub fn optical_inverse_backmap(p: [f64; 2], lut: &OpticalCorrectionLut) -> [f64; 2] {
    if !lut.has_geometry_warp() {
        return p;
    }
    let cx = lut.optical_center_px[0] as f64;
    let cy = lut.optical_center_px[1] as f64;
    let qx = p[0] - cx;
    let qy = p[1] - cy;
    let (dx, dy) = if lut.has_distortion() {
        let inv_r = lut.inv_r_dist_px as f64;
        let r_max = lut.r_max_dist as f64;
        let r_d = (qx * qx + qy * qy).sqrt() * inv_r;
        if r_d <= 1e-12 {
            (qx, qy)
        } else {
            let radial = |r_u: f64| r_u * sample_lut_f64(&lut.distortion_scale, r_u, r_max);
            let mut lo = 0.0_f64;
            let tail_scale = (lut.distortion_scale[OPTICAL_LUT_TAPS - 1] as f64).max(0.05);
            let mut hi = (r_d / tail_scale).max(r_max);
            for _ in 0..16 {
                if radial(hi) >= r_d {
                    break;
                }
                hi *= 2.0;
            }
            for _ in 0..48 {
                let mid = (lo + hi) * 0.5;
                if radial(mid) < r_d {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let r_u = (lo + hi) * 0.5;
            let factor = r_u / r_d;
            (qx * factor, qy * factor)
        }
    } else {
        (qx, qy)
    };
    let inv_crop = 1.0 / (lut.auto_crop_scale as f64).max(0.05);
    [cx + dx * inv_crop, cy + dy * inv_crop]
}

/// Compute maximum inscribed scale `<= 1.0` so all 4 edges of `[0..w, 0..h]` map strictly inside
/// `[margin..w-margin, margin..h-margin]` after radial distortion.
pub fn solve_auto_crop_scale(size: [f32; 2], lut: &OpticalCorrectionLut) -> f32 {
    if !lut.has_distortion() {
        return 1.0;
    }
    let w = size[0].max(2.0);
    let h = size[1].max(2.0);
    let margin = 1.5_f32.min(w * 0.05).min(h * 0.05);
    let inside = |p: [f32; 2], scale: f32| -> bool {
        let dx = (p[0] - lut.optical_center_px[0]) * scale;
        let dy = (p[1] - lut.optical_center_px[1]) * scale;
        let r_norm = (dx * dx + dy * dy).sqrt() * lut.inv_r_dist_px;
        let s = lut.eval_distortion_scale(r_norm);
        let sx = lut.optical_center_px[0] + dx * s;
        let sy = lut.optical_center_px[1] + dy * s;
        sx >= margin && sx <= w - margin && sy >= margin && sy <= h - margin
    };

    const SAMPLES: usize = 64;
    let mut min_scale = 1.0_f32;
    let mut check_point = |p: [f32; 2]| {
        if inside(p, min_scale) {
            return;
        }
        let mut lo = 0.25_f32;
        let mut hi = min_scale;
        for _ in 0..24 {
            let mid = (lo + hi) * 0.5;
            if inside(p, mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        min_scale = min_scale.min(lo);
    };
    for i in 0..=SAMPLES {
        let t = i as f32 / SAMPLES as f32;
        check_point([w * t, 0.0]);
        check_point([w * t, h]);
        check_point([0.0, h * t]);
        check_point([w, h * t]);
    }
    min_scale.clamp(0.25, 1.0)
}
