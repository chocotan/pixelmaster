use crate::{texture_pool::TextureKey, uniforms::beauty::BeautyParams};
use anyhow::{ensure, Result};
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[repr(usize)]
pub enum ImageId {
    SourceBytes,
    Masks,
    DecomposeH,
    DecomposeV,
    SurfaceH,
    SurfaceV,
    Reconstructed,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MaskCoverage {
    Empty,
    Present,
}
#[derive(Clone, Copy, Debug)]
pub struct TemporaryImage {
    pub id: ImageId,
    pub key: TextureKey,
    pub first_dispatch: u8,
    pub last_dispatch: u8,
    /// Source dependency in pixels per side, before image-edge repetition.
    pub halo: u32,
}
#[derive(Clone, Debug)]
pub struct BeautyResourcePlan {
    pub width: u32,
    pub height: u32,
    pub images: Vec<TemporaryImage>,
    pub dispatches: u8,
}
impl BeautyResourcePlan {
    /// This first S3 plugin requires a full canvas. Cropped tiles must be supplied
    /// with complete halo evaluation by a later tiled scheduler, not edge repeated.
    pub fn new(
        width: u32,
        height: u32,
        params: &BeautyParams,
        coverage: MaskCoverage,
    ) -> Result<Self> {
        params.validate()?;
        ensure!(width > 0 && height > 0, "S3 empty canvas");
        let mut plan = Self {
            width,
            height,
            images: Vec::new(),
            dispatches: 0,
        };
        if coverage == MaskCoverage::Empty || params.is_identity() {
            return Ok(plan);
        }
        ensure!(
            params.unsupported().is_empty(),
            "S3 controls not yet migrated: {:?}",
            params.unsupported()
        );
        ensure!(
            u64::from(width) * u64::from(height) <= 100_000_000,
            "S3 canvas exceeds shared source envelope"
        );
        let scale = (width.min(height) as f32 / 1024.).clamp(0.75, 4.);
        let dec = (6. * scale.clamp(0.75, 4.5)).ceil() as u32;
        let surface = super::blur::FrequencyUniform::new(width, height, params).surface_halo();
        let key = TextureKey {
            width,
            height,
            format: wgpu::TextureFormat::Rgba8Uint,
        };
        plan.images = [
            (ImageId::SourceBytes, 0, 5, 0),
            (ImageId::Masks, 0, 6, 0),
            (ImageId::DecomposeH, 1, 2, dec),
            (ImageId::DecomposeV, 2, 5, dec),
            (ImageId::SurfaceH, 3, 4, dec + surface),
            (ImageId::SurfaceV, 4, 5, dec + surface),
            (ImageId::Reconstructed, 5, 6, dec + surface),
        ]
        .into_iter()
        .map(|(id, first_dispatch, last_dispatch, halo)| TemporaryImage {
            id,
            key,
            first_dispatch,
            last_dispatch,
            halo,
        })
        .collect();
        plan.dispatches = 7;
        Ok(plan)
    }
    /// Three disjoint byte intermediates share slot 2. Inclusive lifetime ends
    /// prohibit reusing a source as its own destination in the same dispatch.
    pub fn allocation_slot(&self, id: ImageId) -> usize {
        [0, 1, 2, 3, 2, 4, 2][id as usize]
    }
    pub fn allocation_keys(&self) -> Vec<TextureKey> {
        if self.is_identity() {
            Vec::new()
        } else {
            vec![self.images[0].key; 5]
        }
    }
    pub fn temporary_bytes(&self) -> u64 {
        self.allocation_keys()
            .iter()
            .map(|key| u64::from(key.width) * u64::from(key.height) * 4)
            .sum()
    }
    pub fn is_identity(&self) -> bool {
        self.dispatches == 0
    }
}
/// Caller-owned pool leases; no texture creation occurs inside S3.
pub struct BeautyResources<'a> {
    pub images: [&'a wgpu::Texture; 7],
}
impl BeautyResources<'_> {
    pub fn get(&self, id: ImageId) -> &wgpu::Texture {
        self.images[id as usize]
    }
    pub fn validate(&self, plan: &BeautyResourcePlan) -> Result<()> {
        for image in &plan.images {
            let texture = self.get(image.id);
            ensure!(
                (texture.width(), texture.height(), texture.format())
                    == (image.key.width, image.key.height, image.key.format),
                "S3 {:?} extent/format mismatch",
                image.id
            );
            ensure!(
                texture.usage().contains(
                    wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING
                ),
                "S3 scratch must be readable and writable"
            );
        }
        for i in 0..7 {
            for j in i + 1..7 {
                let a = &plan.images[i];
                let b = &plan.images[j];
                if a.first_dispatch <= b.last_dispatch && b.first_dispatch <= a.last_dispatch {
                    ensure!(
                        self.images[i] != self.images[j],
                        "S3 overlapping image lifetimes must not alias"
                    );
                }
            }
        }
        Ok(())
    }
}
