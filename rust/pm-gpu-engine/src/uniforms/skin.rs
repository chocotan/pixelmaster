//! S4's typed public controls. Percentages use the existing AdjustParams units.
use anyhow::{ensure, Result};
use pm_render_contract::semantics::PERSON_SLOTS;

pub use pm_render_contract::semantics::ActiveFace;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum SkinPreset {
    #[default]
    None = 0,
    Preset1,
    Preset2,
    Preset3,
    Preset4,
    Preset5,
    Preset6,
    Preset7,
    Preset8,
}
impl TryFrom<u8> for SkinPreset {
    type Error = anyhow::Error;
    fn try_from(value: u8) -> Result<Self> {
        Ok(match value {
            0 => Self::None,
            1 => Self::Preset1,
            2 => Self::Preset2,
            3 => Self::Preset3,
            4 => Self::Preset4,
            5 => Self::Preset5,
            6 => Self::Preset6,
            7 => Self::Preset7,
            8 => Self::Preset8,
            _ => anyhow::bail!("skin preset must be 0..8"),
        })
    }
}

/// Produced from the original <=512 source mip (denoise-blended when applicable),
/// BEFORE S1/S3. Nearest source-mask samples select max(face*(1-protection),
/// body*(1-protection)) > .5; HSV Value `max(R, G, B)` in gamma sRGB bytes
/// (matching the reference pipeline), F64 sum, F32 result.
/// Also records whole-image 32x32 monochrome detection (`max - min <= 10`,
/// matching the reference pipeline) for S4 `SKIN_GREY` protection.
/// The global mean defaults to 160 when fewer than 16 samples qualify.
#[derive(Clone, Copy, Debug)]
pub struct SkinToneStats {
    mean_luma_srgb_byte: f32,
    is_grey: bool,
    /// Present only for all-people analysis with reliable samples. Each entry is
    /// indexed by semantic owner, never by the face detection index.
    pub(crate) owner_means: Option<[f32; PERSON_SLOTS]>,
}
impl SkinToneStats {
    pub(crate) const MIN_SAMPLES: u32 = 16;
    const FALLBACK_MEAN: f32 = 160.0;

    pub(crate) fn from_samples(sum: f64, samples: u32, is_grey: bool) -> Result<Self> {
        let mean = if samples < Self::MIN_SAMPLES {
            Self::FALLBACK_MEAN
        } else {
            (sum / f64::from(samples)) as f32
        };
        Self::with_grey(mean.clamp(0.0, 255.0), is_grey)
    }

    pub fn new(mean_luma_srgb_byte: f32) -> Result<Self> {
        Self::with_grey(mean_luma_srgb_byte, false)
    }
    pub fn with_grey(mean_luma_srgb_byte: f32, is_grey: bool) -> Result<Self> {
        ensure!(
            mean_luma_srgb_byte.is_finite() && (0.0..=255.0).contains(&mean_luma_srgb_byte),
            "skin mean value must be finite gamma sRGB byte-value in 0..255"
        );
        Ok(Self {
            mean_luma_srgb_byte,
            is_grey,
            owner_means: None,
        })
    }
    pub fn mean_luma(self) -> f32 {
        self.mean_luma_srgb_byte
    }
    pub fn is_grey(self) -> bool {
        self.is_grey
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SkinToneParams {
    pub whiten: f32,
    pub ruddy: f32,
    pub temperature: f32,
    pub tint: f32,
    /// S4's signed (-100..=100) perceptual Oklab skin lightness adjustment (not consumed by S3).
    pub face_bright: f32,
    pub translucency: f32,
    pub preset: SkinPreset,
    pub preset_amount: f32,
    pub active_face: ActiveFace,
}
impl SkinToneParams {
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("whiten", self.whiten),
            ("ruddy", self.ruddy),
            ("translucency", self.translucency),
            ("preset_amount", self.preset_amount),
        ] {
            ensure!(
                value.is_finite() && (0.0..=100.0).contains(&value),
                "{name} must be finite in 0..100"
            );
        }
        for (name, value) in [
            ("temperature", self.temperature),
            ("tint", self.tint),
            ("face_bright", self.face_bright),
        ] {
            ensure!(
                value.is_finite() && (-100.0..=100.0).contains(&value),
                "{name} must be finite in -100..100"
            );
        }
        Ok(())
    }
    pub fn preset_strength(&self) -> f32 {
        if self.preset == SkinPreset::None {
            0.0
        } else {
            self.preset_amount / 100.0
        }
    }
    pub fn is_identity(&self) -> bool {
        [
            self.whiten / 100.0,
            self.ruddy / 100.0,
            self.temperature.abs() / 100.0,
            self.tint.abs() / 100.0,
            self.face_bright.abs() / 100.0,
            self.translucency / 100.0,
            self.preset_strength(),
        ]
        .iter()
        .all(|v| *v <= 0.001)
    }
    pub fn needs_stats(&self) -> bool {
        self.translucency / 100.0 > 0.001
    }

    pub fn pack(&self, stats: Option<SkinToneStats>) -> Result<SkinToneUniform> {
        self.validate()?;
        ensure!(
            !self.needs_stats() || stats.is_some(),
            "active translucency requires source skin mean statistics"
        );
        let tr = translucency(
            self.translucency,
            stats.map_or(SkinToneStats::FALLBACK_MEAN, SkinToneStats::mean_luma),
        );
        let mut packed = SkinToneUniform {
            amounts: [
                self.whiten / 100.0,
                self.ruddy / 100.0,
                self.temperature.abs() / 100.0,
                self.tint.abs() / 100.0,
            ],
            finishing: [
                self.face_bright / 100.0,
                self.translucency,
                self.preset_strength(),
                self.preset as u8 as f32,
            ],
            face_mask: [0; 4],
            local_mask: [0; 4],
            translucency_hsl: [tr.2[0], tr.2[1], tr.2[2], 0.0],
            preset_hsl: [[0.0; 4]; 8],
            // Retain LUT direction bits, monochrome SKIN_GREY flag, and signed face_bright direction.
            curve_rows: [
                tr.0 as u32,
                tr.1 as u32,
                0,
                u32::from(self.temperature < 0.0)
                    | (u32::from(self.tint < 0.0) << 1)
                    | (u32::from(stats.is_some_and(SkinToneStats::is_grey)) << 2)
                    | (u32::from(self.face_bright < 0.0) << 3),
            ],
        };
        const PRESETS: [[[f32; 3]; 3]; 8] = [
            [[5., 15., -3.], [1., -15., 13.], [0., -10., 8.]],
            [[-8., 8., -5.], [5., -8., 8.], [0., 0., 0.]],
            [[8., 6., 0.], [0., -18., 23.], [0., 0., 0.]],
            [[-8., 8., -5.], [5., -8., 8.], [0., 0., 0.]],
            [[0., 8., 0.], [5., 14., -11.], [-6., 0., 0.]],
            [[0., 8., 0.], [-4., 8., -11.], [0., 0., 0.]],
            [[2., 0., -5.], [-9., 6., -13.], [-8., -8., 0.]],
            [[0., 12., 0.], [-10., 19., -11.], [-5., 0., 0.]],
        ];
        let strength = self.preset_strength();
        if strength > 0.001 {
            for (slot, sector) in packed
                .preset_hsl
                .iter_mut()
                .zip(PRESETS[self.preset as usize - 1])
            {
                // The full-strength palette keeps signed lightness. Below the
                // double threshold the worker truncates the scaled integers.
                let scaled = if f64::from(strength) < 0.9999 {
                    let [h, s, l] = sector.map(|v| (v * strength) as i32);
                    [
                        h.clamp(-100, 100) as f32,
                        s.clamp(-100, 100) as f32,
                        l.clamp(0, 100) as f32,
                    ]
                } else {
                    sector
                };
                slot[..3].copy_from_slice(&scaled);
                if scaled != [0.; 3] {
                    packed.curve_rows[3] |= 16;
                }
            }
        }
        Ok(packed)
    }
}

/// Adaptive skin translucency parameter table aligned to the reference pipeline
/// (degree table and HSV-V multiplier interpolation).
/// - `deg <= 90`: `C` uses trunc-toward-zero `cvttsd2si(val + 0.5)`; `S` is `0.0`.
/// - `deg > 90`: direct fast-path `B=2, C=-30, H=2, S=-5, L=55` bypassing the S clamp.
/// - `L_eff`: rounded with `+ 0.5` after HSV-V multiplier interpolation.
pub fn translucency(degree: f32, source_mean: f32) -> (usize, usize, [f32; 3]) {
    if degree <= 0.0 {
        return (0, 18, [0.0, 0.0, 0.0]);
    }
    let deg = f64::from(degree.clamp(0.0, 100.0));
    let d10 = deg * 0.1;
    let b = if deg > 90.0 {
        2
    } else {
        ((d10.clamp(5.0, 6.0) - 6.5) + d10.clamp(2.0, 3.0)).floor() as usize
    };
    let c = if deg > 90.0 {
        -30
    } else {
        ((-0.3 * deg) + 0.5) as i32
    };
    let h = if deg > 90.0 {
        2.0
    } else {
        ((d10.clamp(6.0, 7.0) - 5.5) + d10.clamp(0.0, 1.0)).floor() as f32
    };
    let s = if deg > 90.0 { -5.0 } else { 0.0 };
    let l = if deg > 90.0 {
        55.0f64
    } else {
        let value = if deg > 50.0 {
            deg * 0.6 - 5.0
        } else {
            deg * 0.5
        };
        (value + 0.5).floor()
    };
    let avg = if source_mean > 1.0 {
        f64::from(source_mean.clamp(0.0, 255.0))
    } else {
        f64::from(SkinToneStats::FALLBACK_MEAN)
    };
    const KNOTS: [(f64, f64); 7] = [
        (0.0, 1.15),
        (130.0, 1.10),
        (140.0, 1.05),
        (160.0, 1.00),
        (180.0, 0.90),
        (200.0, 0.95),
        (255.0, 0.80),
    ];
    let mut mul = KNOTS[6].1;
    for win in KNOTS.windows(2) {
        let (x0, y0) = win[0];
        let (x1, y1) = win[1];
        if avg <= x1 {
            let t = (avg - x0) / (x1 - x0);
            mul = y0 + t * (y1 - y0);
            break;
        }
    }
    let arg = if c < 0 {
        ((c as f32 * 0.5 - 0.5) as i32).clamp(-15, 0)
    } else {
        0
    };
    let l_eff = ((l * mul + 0.5).floor() as f32).clamp(0.0, 100.0);
    (b.min(2), (18 + arg).clamp(3, 18) as usize, [h, s, l_eff])
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct SkinToneUniform {
    pub amounts: [f32; 4],
    pub finishing: [f32; 4],
    pub face_mask: [u32; 4],
    pub local_mask: [u32; 4],
    pub translucency_hsl: [f32; 4],
    pub preset_hsl: [[f32; 4]; 8],
    /// Brightness row, contrast row, output precision (0=F16,1=F32), flags (bit0=cold,
    /// bit1=green, bit2=is_grey, bit3=face_bright<0, bit4=nonempty preset palette).
    pub curve_rows: [u32; 4],
}
unsafe impl bytemuck::Zeroable for SkinToneUniform {}
unsafe impl bytemuck::Pod for SkinToneUniform {}
