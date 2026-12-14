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
        let stride = (width.min(height) as f32 / 1366.)
            .clamp(1., 4.)
            .round_ties_even() as u32;
        let mut lowpass = |source, final_image, radius, extra_stride| {
            plan.stages.push(SurfaceStage {
                entry: "triangular",
                source: Some(source),
                output: Some(TemporaryA),
                blur: [radius, 1, 0, 0],
            });
            plan.stages.push(SurfaceStage {
                entry: "triangular",
                source: Some(TemporaryA),
                output: Some(if stride > 1 { TemporaryB } else { final_image }),
                blur: [radius, 1, 0, 1],
            });
            if stride > 1 {
                plan.stages.push(SurfaceStage {
                    entry: "triangular",
                    source: Some(TemporaryB),
                    output: Some(TemporaryA),
                    blur: [3, extra_stride, 8, 0],
                });
                plan.stages.push(SurfaceStage {
                    entry: "triangular",
                    source: Some(TemporaryA),
                    output: Some(final_image),
                    blur: [3, extra_stride, 8, 1],
                });
            }
        };
        lowpass(Source, Fine, 3, stride);
        lowpass(Fine, Coarse, 9, stride * 3);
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
        let halo_fine = 3 + if stride > 1 { 3 * stride } else { 0 };
        let halo_coarse = halo_fine + 9 + if stride > 1 { 9 * stride } else { 0 };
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
