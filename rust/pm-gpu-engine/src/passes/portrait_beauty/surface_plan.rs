use super::resource_plan::MaskCoverage;
use crate::{texture_pool::TextureKey, uniforms::beauty::surface::SurfaceParams};
use anyhow::{ensure, Result};
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(usize)]
pub enum SurfaceImage {
    Source,
    Masks,
    TemporaryA,
    TemporaryB,
    Fine,
    Coarse,
    Regional,
    Wide,
}
#[derive(Clone, Copy, Debug)]
pub struct SurfaceStage {
    pub entry: &'static str,
    pub source: Option<SurfaceImage>,
    pub output: Option<SurfaceImage>,
    /// Radius, stride, integer rounding offset, vertical flag.
    pub blur: [u32; 4],
}
#[derive(Clone, Copy, Debug)]
pub struct SurfaceAllocation {
    pub id: SurfaceImage,
    pub key: TextureKey,
    pub first_dispatch: u8,
    pub last_dispatch: u8,
    pub halo: u32,
}
#[derive(Clone, Debug)]
pub struct SurfacePlan {
    pub width: u32,
    pub height: u32,
    pub images: Vec<SurfaceAllocation>,
    pub stages: Vec<SurfaceStage>,
}
impl SurfacePlan {
    pub fn new(
        width: u32,
        height: u32,
        params: &SurfaceParams,
        coverage: MaskCoverage,
    ) -> Result<Self> {
        params.validate()?;
        Self::build(width,height,!params.is_identity()&&coverage!=MaskCoverage::Empty)
    }
    pub fn references(width:u32,height:u32,coverage:MaskCoverage)->Result<Self> {
        let mut p=Self::build(width,height,coverage!=MaskCoverage::Empty)?;
        if !p.is_identity() {p.stages.pop();for image in &mut p.images {if !matches!(image.id,SurfaceImage::TemporaryA|SurfaceImage::TemporaryB) {image.last_dispatch=u8::MAX;}}}
        Ok(p)
    }
    fn build(width:u32,height:u32,active:bool)->Result<Self> {
        ensure!(width > 0 && height > 0, "S3 empty surface canvas");
        let mut plan = Self {
            width,
            height,
            images: Vec::new(),
            stages: Vec::new(),
        };
        if !active {
            return Ok(plan);
        }
        ensure!(
            width.max(height) <= 16384 && u64::from(width) * u64::from(height) <= 100_000_000,
            "S3 surface canvas exceeds source envelope"
        );
        use SurfaceImage::*;
        plan.stages.push(SurfaceStage {
            entry: "prepare",
            source: None,
            output: Some(Source),
            blur: [0; 4],
        });
        let scale = (width.min(height) as f32 / 1366.).clamp(1., 4.);
        let stride = scale.round_ties_even() as u32;
        let (fine_r1, fine_r2, fine_s2) = if stride == 1 {
            (dense_triangular_radius(triangular_sigma(3, 1) * scale, 3, 6), 0, 0)
        } else {
            dilated_triangular_schedule(triangular_sigma(3, 1) * scale, 3..=6, 1..=4, 4, 15)
        };
        let (coarse_r1, coarse_r2, coarse_s2) = if stride == 1 {
            (dense_triangular_radius(triangular_sigma(9, 1) * scale, 9, 15), 0, 0)
        } else {
            dilated_triangular_schedule(triangular_sigma(9, 1) * scale, 8..=14, 2..=4, 12, 36)
        };
        let mut lowpass = |source, final_image, r1, r2, s2| {
            plan.stages.push(SurfaceStage {
                entry: "triangular",
                source: Some(source),
                output: Some(TemporaryA),
                blur: [r1, 1, 0, 0],
            });
            plan.stages.push(SurfaceStage {
                entry: "triangular",
                source: Some(TemporaryA),
                output: Some(if stride > 1 { TemporaryB } else { final_image }),
                blur: [r1, 1, 0, 1],
            });
            if stride > 1 {
                let offset = ((r2 + 1) * (r2 + 1)) / 2;
                plan.stages.push(SurfaceStage {
                    entry: "triangular",
                    source: Some(TemporaryB),
                    output: Some(TemporaryA),
                    blur: [r2, s2, offset, 0],
                });
                plan.stages.push(SurfaceStage {
                    entry: "triangular",
                    source: Some(TemporaryA),
                    output: Some(final_image),
                    blur: [r2, s2, offset, 1],
                });
            }
        };
        lowpass(Source, Fine, fine_r1, fine_r2, fine_s2);
        lowpass(Fine, Coarse, coarse_r1, coarse_r2, coarse_s2);
        plan.stages.push(SurfaceStage {
            entry: "skin_reference",
            source: None,
            output: Some(Regional),
            blur: [0; 4],
        });
        plan.stages.push(SurfaceStage {
            entry: "skin_wide",
            source: None,
            output: Some(Wide),
            blur: [0; 4],
        });
        plan.stages.push(SurfaceStage {
            entry: "finish",
            source: None,
            output: None,
            blur: [0; 4],
        });
        let last = plan.stages.len() as u8 - 1;
        let coarse = if stride > 1 { 8 } else { 4 };
        let halo_fine = fine_r1 + fine_r2 * fine_s2;
        let halo_coarse = halo_fine + coarse_r1 + coarse_r2 * coarse_s2;
        let regional_halo = halo_coarse + 2 * (width.min(height) / 320).clamp(4, 16);
        let wide_halo = regional_halo + 2 * (width.min(height) / 96).clamp(4, 48);
        let key = TextureKey {
            width,
            height,
            format: wgpu::TextureFormat::Rgba8Uint,
        };
        plan.images = [
            (Source, 0, last, 0),
            (Masks, 0, last, 0),
            (TemporaryA, 1, coarse, halo_coarse),
            (TemporaryB, 2, coarse, halo_coarse),
            (Fine, if stride > 1 { 4 } else { 2 }, last, halo_fine),
            (Coarse, coarse, last, halo_coarse),
            (Regional, last - 2, last, regional_halo),
            (Wide, last - 1, last, wide_halo),
        ]
        .into_iter()
        .map(
            |(id, first_dispatch, last_dispatch, halo)| SurfaceAllocation {
                id,
                key,
                first_dispatch,
                last_dispatch,
                halo,
            },
        )
        .collect();
        Ok(plan)
    }
    pub fn is_identity(&self) -> bool {
        self.stages.is_empty()
    }
    pub fn allocation_slot(&self, id: SurfaceImage) -> usize {
        [0, 1, 2, 3, 4, 5, 2, 3][id as usize]
    }
    pub fn allocation_keys(&self) -> Vec<TextureKey> {
        if self.is_identity() {
            Vec::new()
        } else {
            vec![self.images[0].key; 6]
        }
    }
    pub fn asset_bytes(&self) -> u64 {
        if self.stages.last().is_none_or(|s|!matches!(s.entry,"finish"|"finish_byte")) {
            0
        } else {
            super::surface_lut::SURFACE_HIGH_LUT_BYTES
        }
    }
    pub fn temporary_bytes(&self) -> u64 {
        self.allocation_keys().len() as u64 * u64::from(self.width) * u64::from(self.height) * 4
    }
}
pub struct SurfaceResources<'a> {
    pub images: [&'a wgpu::Texture; 8],
    /// Read-only 64KiB packed-u8 high_frequency_codes(), explicitly budgeted by caller.
    pub high_lut: &'a wgpu::Buffer,
    pub high_lut_revision: u64,
}
impl SurfaceResources<'_> {
    pub fn get(&self, id: SurfaceImage) -> &wgpu::Texture {
        self.images[id as usize]
    }
    pub fn validate(&self, plan: &SurfacePlan) -> Result<()> {
        ensure!(
            self.high_lut_revision > 0
                && self.high_lut.size() == super::surface_lut::SURFACE_HIGH_LUT_BYTES
                && self.high_lut.usage().contains(wgpu::BufferUsages::STORAGE),
            "S3 surface missing/revisionless/invalid high-frequency encoding LUT"
        );
        validate_images(&self.images,plan)
    }
}
pub struct SurfaceReferenceResources<'a> {pub images:[&'a wgpu::Texture;8]}
impl SurfaceReferenceResources<'_> {
    pub fn get(&self,id:SurfaceImage)->&wgpu::Texture {self.images[id as usize]}
    pub fn validate(&self,plan:&SurfacePlan)->Result<()> {validate_images(&self.images,plan)}
}
fn validate_images(images:&[&wgpu::Texture;8],plan:&SurfacePlan)->Result<()> {
        if plan.is_identity() {return Ok(());}
        for image in &plan.images {
            let t = images[image.id as usize];
            ensure!(
                t.usage().contains(
                    wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING
                ),
                "S3 surface scratch must be sampleable and writable"
            );
            ensure!(
                (t.width(), t.height(), t.format())
                    == (image.key.width, image.key.height, image.key.format),
                "S3 surface resource {:?} extent/format mismatch",
                image.id
            );
        }
        for i in 0..8 {
            for j in i + 1..8 {
                let a = plan.images[i];
                let b = plan.images[j];
                if a.first_dispatch <= b.last_dispatch && b.first_dispatch <= a.last_dispatch {
                    ensure!(
                        images[i] != images[j],
                        "S3 surface overlapping scratch cannot alias"
                    );
                }
            }
        }
        Ok(())
}

/// Standard deviation of a 1D triangular kernel `w[k] = r + 1 - |k|` with tap stride `s`.
fn triangular_sigma(radius: u32, stride: u32) -> f32 {
    let r = radius as f32;
    (stride as f32) * (r * (r + 2.) / 6.).sqrt()
}

/// Dense single-pass radius matching `target_sigma`, preserving exact legacy `(3, 9)` at `scale == 1.0`.
fn dense_triangular_radius(target_sigma: f32, r_min: u32, r_max: u32) -> u32 {
    let r = ((1. + 6. * target_sigma * target_sigma).sqrt() - 1.).round_ties_even() as u32;
    r.clamp(r_min, r_max)
}

/// Anti-aliased (`s2 <= r1 + 1`) 2-pass triangular schedule with bounded single-stage halo `r2 * s2 <= max_halo`.
fn dilated_triangular_schedule(
    target_sigma: f32,
    r1_range: std::ops::RangeInclusive<u32>,
    r2_range: std::ops::RangeInclusive<u32>,
    s2_max: u32,
    max_halo: u32,
) -> (u32, u32, u32) {
    let mut best: Option<((u32, u32, u32), (u32, u32, u32))> = None;
    for r1 in r1_range {
        let var1 = triangular_sigma(r1, 1).powi(2);
        let s_hi = s2_max.min(r1 + 1);
        for r2 in r2_range.clone() {
            for s2 in 2..=s_hi {
                if r2 * s2 > max_halo {
                    continue;
                }
                let sigma = (var1 + triangular_sigma(r2, s2).powi(2)).sqrt();
                let err_key = ((sigma - target_sigma).abs() * 10_000.).round() as u32;
                let key = (err_key, r1 + r2, s2);
                if best.is_none_or(|(best_key, _)| key < best_key) {
                    best = Some((key, (r1, r2, s2)));
                }
            }
        }
    }
    best.expect("valid dilated triangular schedule").1
}
