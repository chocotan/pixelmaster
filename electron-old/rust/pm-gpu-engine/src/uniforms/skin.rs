//! S4's typed public controls. Percentages use the existing AdjustParams units.
use anyhow::{ensure, Result};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ActiveFace {
    #[default]
    All,
    Index(u32),
}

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
/// body*(1-protection)) > .5; Rec601 gamma sRGB byte-luma, F64 sum, F32 result.
/// The legacy producer explicitly reports 160 when fewer than 16 samples exist.
#[derive(Clone, Copy, Debug)]
pub struct SkinToneStats {
    mean_luma_srgb_byte: f32,
}
impl SkinToneStats {
    pub fn new(mean_luma_srgb_byte: f32) -> Result<Self> {
        ensure!(
            mean_luma_srgb_byte.is_finite() && (0.0..=255.0).contains(&mean_luma_srgb_byte),
            "skin mean luma must be finite gamma sRGB byte-luma in 0..255"
        );
        Ok(Self {
            mean_luma_srgb_byte,
        })
    }
    pub fn mean_luma(self) -> f32 {
        self.mean_luma_srgb_byte
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SkinToneParams {
    pub whiten: f32,
    pub ruddy: f32,
    pub temperature: f32,
    pub tint: f32,
    /// S4's late lightness LUT. S3 independently consumes this same product field.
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
            ("face_bright", self.face_bright),
            ("translucency", self.translucency),
            ("preset_amount", self.preset_amount),
        ] {
            ensure!(
                value.is_finite() && (0.0..=100.0).contains(&value),
                "{name} must be finite in 0..100"
            );
        }
        for (name, value) in [("temperature", self.temperature), ("tint", self.tint)] {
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
            self.face_bright / 100.0,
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
            stats.map_or(160.0, SkinToneStats::mean_luma),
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
            // Strength is unsigned; retain LUT direction in both core and standalone node keys.
            curve_rows: [
                tr.0 as u32,
                tr.1 as u32,
                0,
                u32::from(self.temperature < 0.0) | (u32::from(self.tint < 0.0) << 1),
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
        if self.preset != SkinPreset::None {
            for (slot, sector) in packed
                .preset_hsl
                .iter_mut()
                .zip(PRESETS[self.preset as usize - 1])
            {
                for c in 0..3 {
                    slot[c] = sector[c] * self.preset_strength();
                }
            }
        }
        Ok(packed)
    }
}

/// Halide 21 SSE41 folds lerps into six affine pieces BEFORE the final floor.
/// Keep each native F32 multiply/add separate; see ml/tools/explain_skin_tone_lowering.py.
pub fn translucency(degree: f32, source_mean: f32) -> (usize, usize, [f32; 3]) {
    let d10 = degree * 0.1;
    let b = if degree > 90.0 {
        2
    } else {
        ((d10.clamp(5.0, 6.0) - 6.5) + d10.clamp(2.0, 3.0)).floor() as usize
    };
    let c = if degree > 90.0 {
        -30
    } else {
        (-0.3 * degree).round_ties_even() as i32
    };
    let h = if degree > 90.0 {
        2.0
    } else {
        ((d10.clamp(6.0, 7.0) - 5.5) + d10.clamp(0.0, 1.0)).floor()
    };
    let s = if degree > 90.0 {
        -5.0
    } else {
        (-0.1 * degree).max(-5.0).round_ties_even()
    };
    let l = if degree > 90.0 {
        55.0
    } else {
        let value = if degree > 50.0 {
            degree * 0.6 + f32::from_bits(0xc0a0_0004)
        } else {
            degree * 0.5
        };
        (value + 0.5).floor()
    };
    let avg = if source_mean > 1.0 {
        source_mean.clamp(0.0, 255.0)
    } else {
        160.0
    };
    let mul = if avg <= 130.0 {
        f32::from_bits(0x3f93_3333) - avg * f32::from_bits(0x39c9_a620)
    } else if avg <= 140.0 {
        f32::from_bits(0x3fe0_0008) - avg * f32::from_bits(0x3ba3_d720)
    } else if avg <= 160.0 {
        f32::from_bits(0x3fb3_3330) - avg * f32::from_bits(0x3b23_d700)
    } else if avg <= 180.0 {
        f32::from_bits(0x3fe6_6668) - avg * f32::from_bits(0x3ba3_d710)
    } else if avg <= 200.0 {
        avg * f32::from_bits(0x3b23_d710) + f32::from_bits(0x3ee6_6660)
    } else {
        f32::from_bits(0x3fbf_6b0e) - avg * f32::from_bits(0x3b32_bc04)
    };
    let arg = if c < 0 {
        ((c as f32 * 0.5 - 0.5) as i32).clamp(-15, 0)
    } else {
        0
    };
    (
        b.min(2),
        (18 + arg).clamp(3, 18) as usize,
        [h, s, (l * mul).floor().clamp(0.0, 100.0)],
    )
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
    /// Brightness row, contrast row, output precision (0=F16,1=F32), LUT direction bits (cold/green).
    pub curve_rows: [u32; 4],
}
unsafe impl bytemuck::Zeroable for SkinToneUniform {}
unsafe impl bytemuck::Pod for SkinToneUniform {}
