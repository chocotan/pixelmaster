use super::super::{
    resource_plan::MaskCoverage,
    surface_plan::{SurfaceImage, SurfacePlan, SurfaceReferenceResources},
};
use super::{UnificationByteState, UnificationInputs, UnificationParams};
use crate::texture_pool::{PoolTexture, TextureKey, TexturePool};
use anyhow::{ensure, Result};
#[derive(Clone, Debug)]
pub struct UnificationPlan {
    pub references: SurfacePlan,
    /// Six lifetime-reused reference images, 2x12 rows, 2x1 dominant, byte output.
    pub allocation_keys: Vec<TextureKey>,
}
impl UnificationPlan {
    pub fn new(w: u32, h: u32, p: &UnificationParams, coverage: MaskCoverage) -> Result<Self> {
        p.validate()?;
        let references = SurfacePlan::references(w, h, if p.is_identity() { MaskCoverage::Empty } else { coverage })?;
        let mut keys = references.allocation_keys();
        if !references.is_identity() {
            keys.extend([
                TextureKey {
                    width: 2,
                    height: 12,
                    format: wgpu::TextureFormat::Rgba32Float,
                },
                TextureKey {
                    width: 2,
                    height: 1,
                    format: wgpu::TextureFormat::Rgba32Float,
                },
                TextureKey {
                    width: w,
                    height: h,
                    format: wgpu::TextureFormat::Rgba8Uint,
                },
            ]);
        }
        Ok(Self {
            references,
            allocation_keys: keys,
        })
    }
    pub fn is_identity(&self) -> bool {
        self.allocation_keys.is_empty()
    }
    pub fn temporary_bytes(&self) -> u64 {
        self.allocation_keys
            .iter()
            .map(|k| {
                u64::from(k.width)
                    * u64::from(k.height)
                    * if k.format == wgpu::TextureFormat::Rgba32Float {
                        16
                    } else {
                        4
                    }
            })
            .sum()
    }
    pub fn source_halo(&self) -> u32 {
        self.references.images.iter().map(|i| i.halo).max().unwrap_or(0)
    }
    pub fn requires_global_reduction(&self) -> bool {
        !self.is_identity()
    }
    /// Uses the caller's shared 384 MiB pool; failed partial allocation is rolled back.
    pub fn allocate(&self, device: &wgpu::Device, pool: &mut TexturePool) -> Result<Vec<PoolTexture>> {
        let mut out = Vec::new();
        for key in &self.allocation_keys {
            match pool.acquire(device, *key) {
                Ok(t) => out.push(t),
                Err(error) => {
                    for t in out {
                        pool.discard(t);
                    }
                    return Err(error);
                }
            }
        }
        Ok(out)
    }
}
pub struct UnificationResources<'a> {
    pub images: Vec<&'a wgpu::Texture>,
}
impl<'a> UnificationResources<'a> {
    pub fn validate(&self, device: &wgpu::Device, p: &UnificationPlan) -> Result<()> {
        ensure!(
            self.images.len() == p.allocation_keys.len(),
            "S3 unification missing caller-budgeted images"
        );
        for (i, (t, k)) in self.images.iter().zip(&p.allocation_keys).enumerate() {
            super::inputs::validate_texture(device, t)?;
            ensure!(
                (t.width(), t.height(), t.format()) == (k.width, k.height, k.format)
                    && t.usage()
                        .contains(wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING),
                "S3 unification scratch extent/format/usage mismatch"
            );
            ensure!(
                self.images[..i].iter().all(|v| *v != *t),
                "S3 unification physical scratch aliases"
            );
        }
        if !p.is_identity() {
            self.references(p).validate(&p.references)?;
        }
        Ok(())
    }
    pub fn references(&self, p: &UnificationPlan) -> SurfaceReferenceResources<'a> {
        SurfaceReferenceResources {
            images: std::array::from_fn(|i| self.images[p.references.allocation_slot(image_from_index(i))]),
        }
    }
    pub fn byte_state(&self, p: &UnificationPlan, inputs: &UnificationInputs<'_>) -> UnificationByteState<'a> {
        let refs = self.references(p).images;
        use SurfaceImage::*;
        UnificationByteState {
            water_rgb: self.images[0],
            masks: refs[Masks as usize],
            fine: refs[Fine as usize],
            coarse: refs[Coarse as usize],
            regional: refs[Regional as usize],
            wide: refs[Wide as usize],
            dominant: self.images[7],
            key: inputs.expected_key,
            geometry_revision: inputs.beauty.geometry_revision,
        }
    }
}
fn image_from_index(i: usize) -> SurfaceImage {
    use SurfaceImage::*;
    [Source, Masks, TemporaryA, TemporaryB, Fine, Coarse, Regional, Wide][i]
}
