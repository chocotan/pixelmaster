//! S7 parameters. Slider units match the Halide parameter block, except grading/point
//! colors, which are already converted to OKLab by the engine's existing packers.
use anyhow::{ensure, Result};

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default)]
pub struct PointColor {
    /// Sample lightness/chroma/hue (radians), variance.
    pub sample: [f32; 4],
    /// Hue radians, relative chroma, lightness, unused.
    pub adjustment: [f32; 4],
    /// Hue/chroma/lightness widths, unused.
    pub widths: [f32; 4],
}
unsafe impl bytemuck::Zeroable for PointColor {}
unsafe impl bytemuck::Pod for PointColor {}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug)]
pub struct ColorParams {
    /// Saturation, vibrance, fade, soft glow (slider units).
    pub controls: [f32; 4],
    /// Grain amount, grain size, roughness, RAW default chroma enabled.
    pub finish: [f32; 4],
    /// Amount, midpoint (slider units), feather and roundness (normalized).
    pub vignette: [f32; 4],
    /// Highlights, style, unused, unused.
    pub vignette_extra: [f32; 4],
    /// Shadows/midtones/highlights/global: da, db, dL, unused.
    pub grading: [[f32; 4]; 4],
    /// Grading enabled, blending, balance, black-and-white enabled.
    pub grade_control: [f32; 4],
    pub bw_mix: [[f32; 4]; 2],
    pub calibration_sat: [f32; 4],
    /// Eight nonuniform Native bands: hue/saturation/lightness sliders.
    pub hsl: [[f32; 4]; 8],
    pub points: [PointColor; 8],
    /// Apply curve, point count, reserved, reserved (set by the pass).
    pub config: [u32; 4],
    /// Full output canvas width/height and tile origin, in preview pixels.
    pub canvas: [f32; 4],
    /// Shadows/darks/lights/highlights parametric curve sliders.
    pub parametric: [f32; 4],
    pub parametric_splits: [f32; 4],
    /// Guide pixel coordinates = (output center * xy) + zw - 0.5.
    /// Zero xy selects the source-guide/output extent ratio.
    pub guide_transform: [f32; 4],
    /// x: pass-controlled map presence; y > 0.5: map RG is S1 normalized source
    /// centers, converted to guide pixels as RG * guide_dimensions - 0.5;
    /// z: Creative Look blend strength (`0..1`); w: Creative Look 3D LUT edge size (`0` = off).
    pub guide_options: [f32; 4],
}
unsafe impl bytemuck::Zeroable for ColorParams {}
unsafe impl bytemuck::Pod for ColorParams {}
impl Default for ColorParams {
    fn default() -> Self {
        Self {
            controls: [0.; 4],
            finish: [0., 1., 0.5, 0.],
            vignette: [0., 50., 0.5, 0.],
            vignette_extra: [0.; 4],
            grading: [[0.; 4]; 4],
            grade_control: [0., 0.5, 0., 0.],
            bw_mix: [[0.; 4]; 2],
            calibration_sat: [0.; 4],
            hsl: [[0.; 4]; 8],
            points: [PointColor::default(); 8],
            config: [0; 4],
            canvas: [1., 1., 0., 0.],
            parametric: [0.; 4],
            parametric_splits: [0.25, 0.5, 0.75, 0.],
            guide_transform: [0.; 4],
            guide_options: [0.; 4],
        }
    }
}
impl ColorParams {
    pub fn validate(&self) -> Result<()> {
        // config contains integers, so check each floating-point region explicitly.
        ensure!(
            self.config[1] <= 8,
            "S7 supports at most eight point colors"
        );
        let words: &[f32] = bytemuck::cast_slice(std::slice::from_ref(self));
        let offset = std::mem::offset_of!(ColorParams, config) / 4;
        ensure!(
            words
                .iter()
                .enumerate()
                .all(|(i, v)| (offset..offset + 4).contains(&i) || v.is_finite()),
            "S7 non-finite parameter"
        );
        ensure!(
            self.canvas[0] >= 1. && self.canvas[1] >= 1.,
            "S7 invalid canvas"
        );
        Ok(())
    }
}

/// Global 3D LUT payload appended onto S7 binding 4 (`luts: array<f32>`).
#[derive(Clone, Debug)]
pub struct GlobalLutSidecar {
    pub size: u32,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
    /// Input color space code: `0=Srgb`, `1=Linear`, `2=ProPhotoRgb`, `3=SLog3`, `4=ArriLogC3`.
    pub input_color_space: u32,
    /// Tightly packed R-fastest RGB32F cube (`size^3 * 3` floats).
    pub rgb: std::sync::Arc<[f32]>,
    pub content_hash: u64,
}

/// Native Sony SR2 / donor `.ARW` Creative Look 3D LUT payload appended after `global_lut`.
#[derive(Clone, Debug)]
pub struct CreativeLookSidecar {
    pub size: u32,
    /// Tightly packed R-fastest RGB32F cube (`size^3 * 3` floats, display sRGB `[0, 1]`).
    pub rgb: std::sync::Arc<[f32]>,
    pub content_hash: u64,
}

/// Source + reference Lab 7-quantile + (a*, b*) transfer parameters for S7 Color Match.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorMatchTransfer {
    pub src_l_q: [f32; 7],
    pub ref_l_q: [f32; 7],
    pub src_ab_mean: [f32; 2],
    pub src_ab_std: [f32; 2],
    pub ref_ab_mean: [f32; 2],
    pub ref_ab_std: [f32; 2],
    pub tone_scale: f32,
    pub color_scale: f32,
}

/// Spatial AI Color Match payload: baked 17^3 3D LUT + 8x16x16x12 bilateral affine grid.
#[derive(Clone, Debug)]
pub struct AiColorMatchSidecar {
    pub lut_size: u32,
    /// Identity + residual 3D LUT (`lut_size^3 * 3` floats, R-fastest `[b, g, r, 3]`, `[0, 1]`).
    pub lut_rgb: std::sync::Arc<[f32]>,
    pub grid_d: u32,
    pub grid_h: u32,
    pub grid_w: u32,
    /// Row-major `ΔW(9) + b(3)` (`grid_d * grid_h * grid_w * 12` floats).
    pub grid_affine: std::sync::Arc<[f32]>,
    pub tone_scale: f32,
    pub color_scale: f32,
    pub content_hash: u64,
}

/// Sample-major master/R/G/B LUT generated by the existing monotone Hermite code,
/// plus optional global 3D film LUT, 200B Lab / Spatial AI color-match tail, and Creative Look 3D LUT.
#[derive(Clone, Debug)]
pub struct ColorSidecars {
    pub curves: Vec<[f32; 4]>,
    pub global_lut: Option<GlobalLutSidecar>,
    pub color_match: Option<ColorMatchTransfer>,
    pub ai_color_match: Option<AiColorMatchSidecar>,
    pub creative_look: Option<CreativeLookSidecar>,
}
impl Default for ColorSidecars {
    fn default() -> Self {
        Self {
            curves: (0..256).map(|i| [i as f32 / 255.; 4]).collect(),
            global_lut: None,
            color_match: None,
            ai_color_match: None,
            creative_look: None,
        }
    }
}
impl ColorSidecars {
    pub fn has_tail(&self) -> bool {
        self.global_lut.is_some()
            || self.color_match.is_some()
            || self.ai_color_match.is_some()
            || self.creative_look.is_some()
    }
    pub fn packed_float_len(&self) -> usize {
        let base = 514 + 1024 + self.curves.len() * 4;
        if !self.has_tail() {
            return base;
        }
        let cm_extra = if let Some(ai) = &self.ai_color_match {
            6 + ai.lut_rgb.len() + ai.grid_affine.len()
        } else if self.color_match.is_some() {
            2
        } else {
            0
        };
        base + 32
            + self.global_lut.as_ref().map_or(0, |l| l.rgb.len())
            + self.creative_look.as_ref().map_or(0, |l| l.rgb.len())
            + cm_extra
    }
    pub fn packed_byte_len(&self) -> u64 {
        (self.packed_float_len() as u64) * 4
    }
    pub fn extra_fingerprint(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        if let Some(lut) = &self.global_lut {
            1u8.hash(&mut h);
            lut.size.hash(&mut h);
            lut.input_color_space.hash(&mut h);
            lut.content_hash.hash(&mut h);
            for v in lut.domain_min.iter().chain(lut.domain_max.iter()) {
                v.to_bits().hash(&mut h);
            }
        } else {
            0u8.hash(&mut h);
        }
        if let Some(cm) = &self.color_match {
            1u8.hash(&mut h);
            for v in cm
                .src_l_q
                .iter()
                .chain(cm.ref_l_q.iter())
                .chain(cm.src_ab_mean.iter())
                .chain(cm.src_ab_std.iter())
                .chain(cm.ref_ab_mean.iter())
                .chain(cm.ref_ab_std.iter())
                .chain([cm.tone_scale, cm.color_scale].iter())
            {
                v.to_bits().hash(&mut h);
            }
        } else {
            0u8.hash(&mut h);
        }
        if let Some(ai) = &self.ai_color_match {
            1u8.hash(&mut h);
            ai.lut_size.hash(&mut h);
            ai.grid_d.hash(&mut h);
            ai.grid_h.hash(&mut h);
            ai.grid_w.hash(&mut h);
            ai.tone_scale.to_bits().hash(&mut h);
            ai.color_scale.to_bits().hash(&mut h);
            ai.content_hash.hash(&mut h);
        } else {
            0u8.hash(&mut h);
        }
        if let Some(cl) = &self.creative_look {
            1u8.hash(&mut h);
            cl.size.hash(&mut h);
            cl.content_hash.hash(&mut h);
        } else {
            0u8.hash(&mut h);
        }
        h.finish()
    }
    pub fn validate(&self) -> Result<()> {
        ensure!(
            (2..=65536).contains(&self.curves.len()),
            "S7 invalid curve LUT length"
        );
        ensure!(
            self.curves
                .iter()
                .flatten()
                .all(|x| x.is_finite() && x.abs() <= 65504.),
            "S7 invalid curve LUT value"
        );
        if let Some(lut) = &self.global_lut {
            ensure!(
                (2..=65).contains(&lut.size),
                "S7 global 3D LUT size must be in 2..=65"
            );
            ensure!(
                lut.input_color_space <= 4,
                "S7 global 3D LUT input color space must be in 0..=4"
            );
            let expected = (lut.size as usize).pow(3) * 3;
            ensure!(
                lut.rgb.len() == expected,
                "S7 global 3D LUT element count mismatch"
            );
            for c in 0..3 {
                ensure!(
                    lut.domain_min[c].is_finite()
                        && lut.domain_max[c].is_finite()
                        && lut.domain_max[c] > lut.domain_min[c],
                    "S7 global 3D LUT invalid domain"
                );
            }
        }
        if let Some(cm) = &self.color_match {
            let all_finite = cm
                .src_l_q
                .iter()
                .chain(cm.ref_l_q.iter())
                .chain(cm.src_ab_mean.iter())
                .chain(cm.src_ab_std.iter())
                .chain(cm.ref_ab_mean.iter())
                .chain(cm.ref_ab_std.iter())
                .chain([cm.tone_scale, cm.color_scale].iter())
                .all(|v| v.is_finite());
            ensure!(all_finite, "S7 color match transfer contains non-finite value");
        }
        if let Some(ai) = &self.ai_color_match {
            ensure!((2..=33).contains(&ai.lut_size), "S7 AI color match LUT size invalid");
            ensure!(
                ai.grid_d >= 2 && ai.grid_h >= 2 && ai.grid_w >= 2,
                "S7 AI color match bilateral grid dimensions invalid"
            );
            let exp_lut = (ai.lut_size as usize).pow(3) * 3;
            let exp_grid = (ai.grid_d as usize) * (ai.grid_h as usize) * (ai.grid_w as usize) * 12;
            ensure!(ai.lut_rgb.len() == exp_lut, "S7 AI color match LUT length mismatch");
            ensure!(ai.grid_affine.len() == exp_grid, "S7 AI color match grid length mismatch");
            ensure!(
                ai.tone_scale.is_finite()
                    && ai.color_scale.is_finite()
                    && ai.lut_rgb.iter().chain(ai.grid_affine.iter()).all(|v| v.is_finite()),
                "S7 AI color match contains non-finite value"
            );
        }
        if let Some(cl) = &self.creative_look {
            ensure!(
                (2..=65).contains(&cl.size),
                "S7 creative look 3D LUT size must be in 2..=65"
            );
            let expected = (cl.size as usize).pow(3) * 3;
            ensure!(
                cl.rgb.len() == expected,
                "S7 creative look 3D LUT element count mismatch"
            );
        }
        Ok(())
    }
    pub(crate) fn packed(&self, params: &ColorParams) -> Vec<f32> {
        let mut values = Vec::with_capacity(self.packed_float_len());
        values.extend(
            include_bytes!("../../assets/native-ei-ek.f32le")
                .chunks_exact(4)
                .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap())),
        );
        values.extend(parametric_lut(params));
        values.extend(self.curves.iter().flatten().copied());
        if self.has_tail() {
            let mut header = [0.0_f32; 32];
            if let Some(cm) = &self.color_match {
                header[0..7].copy_from_slice(&cm.src_l_q);
                header[7..14].copy_from_slice(&cm.ref_l_q);
                header[14..16].copy_from_slice(&cm.src_ab_mean);
                header[16..18].copy_from_slice(&cm.src_ab_std);
                header[18..20].copy_from_slice(&cm.ref_ab_mean);
                header[20..22].copy_from_slice(&cm.ref_ab_std);
                header[28] = 1.0;
            }
            if self.ai_color_match.is_some() {
                header[28] = 2.0;
            }
            if let Some(lut) = &self.global_lut {
                header[22..25].copy_from_slice(&lut.domain_min);
                header[25..28].copy_from_slice(&lut.domain_max);
                header[29] = 1.0;
                header[30] = lut.size as f32;
                header[31] = lut.input_color_space as f32;
            } else {
                header[25..28].copy_from_slice(&[1.0, 1.0, 1.0]);
            }
            values.extend_from_slice(&header);
            if let Some(lut) = &self.global_lut {
                values.extend_from_slice(&lut.rgb);
            }
            if let Some(cl) = &self.creative_look {
                values.extend_from_slice(&cl.rgb);
            }
            if let Some(ai) = &self.ai_color_match {
                values.extend_from_slice(&[
                    ai.tone_scale,
                    ai.color_scale,
                    ai.lut_size as f32,
                    ai.grid_d as f32,
                    ai.grid_h as f32,
                    ai.grid_w as f32,
                ]);
                values.extend_from_slice(&ai.lut_rgb);
                values.extend_from_slice(&ai.grid_affine);
            } else if let Some(cm) = &self.color_match {
                values.extend_from_slice(&[cm.tone_scale, cm.color_scale]);
            }
        }
        values
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn measured_tables_and_packed_offsets_are_stable() {
        let packed = ColorSidecars::default().packed(&ColorParams::default());
        assert_eq!(packed.len(), 1538 + 256 * 4);
        assert_eq!(packed[0], 0.);
        assert_eq!(packed[256], 1.);
        assert_eq!(packed[257], 0.);
        assert_eq!(packed[513], 1.);
        assert_eq!(packed[514], 0.);
        assert_eq!(packed[1537], 1.);
        for table in [&packed[..257], &packed[257..514]] {
            assert!(table.windows(2).all(|w| w[0] <= w[1]));
        }
    }
}

fn decode(x: f32) -> f32 {
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}
fn encode(x: f32) -> f32 {
    if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1. / 2.4) - 0.055
    }
}
fn quad(t: f32) -> f32 {
    0.5 * t * t + 1.5 * t + 1.
}
fn dark(v: f32) -> [f32; 2] {
    let v = v.clamp(-100., 100.);
    [
        quad(if v >= 0. {
            v / 100.
        } else if v >= -50. {
            v * 1.8 / 100.
        } else {
            ((v + 50.) * 0.2 - 90.) / 100.
        }),
        if v < -50. {
            quad((2. * v + 100.) / 100.)
        } else {
            1.
        },
    ]
}
fn light(v: f32) -> [f32; 2] {
    let v = v.clamp(-100., 100.);
    [
        quad(if v <= 0. {
            -v / 100.
        } else if v <= 50. {
            -v * 1.8 / 100.
        } else {
            ((50. - v) * 0.2 - 90.) / 100.
        }),
        if v > 50. {
            quad((100. - 2. * v) / 100.)
        } else {
            1.
        },
    ]
}
fn hermite(t: f32, m0: f32, m1: f32) -> f32 {
    t * (t * t + (1. - t) * (m0 + (3. - m0 - m1) * t))
}
/// Exact dual-Hermite/Schlick construction from composition::parametric_curve.
pub fn parametric_lut(p: &ColorParams) -> Vec<f32> {
    if p.parametric == [0.; 4] {
        return (0..1024).map(|i| i as f32 / 1023.).collect();
    }
    let s0 = decode(p.parametric_splits[0].clamp(0.01, 0.96)).max(1e-4);
    let s1 = decode(p.parametric_splits[1].clamp(0.02, 0.98)).clamp(s0 + 1e-4, 1. - 2e-4);
    let s2 = decode(p.parametric_splits[2].clamp(0.03, 0.99)).clamp(s1 + 1e-4, 1. - 1e-4);
    let r0 = (s0 / s1).clamp(1e-4, 1. - 1e-4);
    let r2 = ((s2 - s1) / (1. - s1)).clamp(1e-4, 1. - 1e-4);
    let k0 = (1. - r0) / r0;
    let k1 = (1. - s1) / s1;
    let k2 = (1. - r2) / r2;
    let ms = dark(p.parametric[0]);
    let md = dark(p.parametric[1]);
    let ml = light(p.parametric[2]);
    let mh = light(p.parametric[3]);
    let mut out = Vec::with_capacity(1024);
    let mut last = 0.0f32;
    for i in 0..1024 {
        let x = decode(i as f32 / 1023.);
        let ul = (x / s1).clamp(0., 1.);
        let uh = ((x - s1) / (1. - s1)).clamp(0., 1.);
        let bl = k0 * ul / (k0 * ul + 1. - ul).max(1e-6);
        let bh = k2 * uh / (k2 * uh + 1. - uh).max(1e-6);
        let lo = hermite(hermite(bl, ms[0], 1.), ms[1], 1.);
        let hi = hermite(hermite(bh, 1., mh[0]), 1., mh[1]);
        let lower = lo / (k0 * (1. - lo) + lo).max(1e-6) * s1;
        let upper = s1 + hi / (k2 * (1. - hi) + hi).max(1e-6) * (1. - s1);
        let y = if x < s1 { lower } else { upper };
        let y = y.clamp(0., 1.);
        let yb = k1 * y / (k1 * y + 1. - y).max(1e-6);
        let z = hermite(hermite(yb, md[0], ml[0]), md[1], ml[1]);
        let zu = (z / (k1 * (1. - z) + z).max(1e-6)).clamp(0., 1.);
        let result = if i == 0 {
            0.
        } else if i == 1023 {
            1.
        } else {
            encode(zu).clamp(0., 1.)
        };
        last = last.max(result);
        out.push(last);
    }
    out
}
