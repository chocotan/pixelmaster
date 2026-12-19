//! Full S1 crop/lens/stretch/flow sampling into a linear RGBA16F graph texture.
use crate::uniforms::geometry::GeometryParams;
use anyhow::{ensure, Result};
use std::hash::{Hash, Hasher};
use wgpu::util::DeviceExt;

/// Caller increments revision after every content change, including same-size updates.
#[derive(Clone, Copy)]
pub struct GeometryTexture<'a> {
    pub texture: &'a wgpu::Texture,
    pub revision: u64,
}

// Binding 3: RG32F stores source pixels; only HeadNarrow 222 publishes normalized RGBA32F.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum WarpKernel {
    Dense,
    NormalizedCatmull9,
}

impl WarpKernel {
    fn for_warp(warp: Option<GeometryTexture<'_>>) -> Self {
        if warp.is_some_and(|r| r.texture.format() == wgpu::TextureFormat::Rgba32Float) {
            Self::NormalizedCatmull9
        } else {
            Self::Dense
        }
    }

    pub(crate) fn validate(warp: Option<GeometryTexture<'_>>, full: [u32; 2]) -> Result<Self> {
        let kernel = Self::for_warp(warp);
        if let Some(GeometryTexture { texture, .. }) = warp {
            match kernel {
                Self::Dense => ensure!(
                    texture.format() == wgpu::TextureFormat::Rg32Float,
                    "S1 warp must be pixel RG32F or normalized RGBA32F"
                ),
                Self::NormalizedCatmull9 => ensure!(
                    [texture.width(), texture.height()] == full.map(|n| n / 4)
                        && texture.mip_level_count() == 1,
                    "S1 normalized 222 warp must be a single full-source quarter-resolution field"
                ),
            }
        }
        Ok(kernel)
    }
}

/// Device-owned read-only storage buffer binding for the unified S1 optical correction LUT.
#[derive(Clone, Copy)]
pub struct OpticalLutBinding<'a> {
    pub owner: &'a wgpu::Device,
    pub buffer: &'a wgpu::Buffer,
    pub revision: u64,
    pub content_hash: u64,
}

impl<'a> OpticalLutBinding<'a> {
    pub fn new(
        owner: &'a wgpu::Device,
        buffer: &'a wgpu::Buffer,
        revision: u64,
        content_hash: u64,
    ) -> Self {
        Self {
            owner,
            buffer,
            revision,
            content_hash,
        }
    }

    pub(crate) fn validate(self, device: &wgpu::Device) -> Result<()> {
        ensure!(
            std::ptr::eq(self.owner, device),
            "S1 optical LUT buffer belongs to a different device"
        );
        ensure!(
            self.buffer.size() >= pm_render_contract::OpticalCorrectionLut::BYTE_SIZE as u64,
            "S1 optical LUT buffer smaller than OpticalCorrectionLut::BYTE_SIZE"
        );
        ensure!(
            self.buffer.usage().contains(wgpu::BufferUsages::STORAGE),
            "S1 optical LUT buffer is not a storage binding"
        );
        Ok(())
    }
}

pub(super) fn create_identity_optical_lut(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    let bytes = pm_render_contract::OpticalCorrectionLut::identity(1, 1).to_le_bytes();
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: &bytes,
        usage: wgpu::BufferUsages::STORAGE,
    })
}

#[derive(Clone)]
pub struct GeometryPass {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    catmull9_linear: wgpu::ComputePipeline,
    linear_sampler: wgpu::Sampler,
    output_format: wgpu::TextureFormat,
    zero_warp: wgpu::Texture,
    zero_mask: wgpu::Texture,
    // Constant 1x1 RGBA32F storage binding (16 logical bytes); never written when disabled.
    zero_fields: wgpu::Texture,
    identity_optical_lut: wgpu::Buffer,
}

mod pipeline;
mod encode;
pub mod window;
pub mod source_bounds_gpu;
mod factory;
pub use factory::SourceWindowFactory;

impl GeometryPass {
    /// Fallback textures (8B warp + 4B mask + 16B fields) + identity optical LUT storage buffer.
    pub const IMMUTABLE_ASSET_BYTES: u64 =
        28 + pm_render_contract::OpticalCorrectionLut::BYTE_SIZE as u64;

    /// Exact render source used by the factory; F16 rounds only the image store, never fields.
    pub fn shader_source_for_format(format: wgpu::TextureFormat) -> Result<String> {
        Self::shader_source_from_components(include_str!("../shaders/s1_geometry.wgsl"), format)
    }
    /// Parent registry can read the real disk component and assert equality with production.
    pub fn shader_source_from_components(source: &str, format: wgpu::TextureFormat) -> Result<String> {
        match format {
            wgpu::TextureFormat::Rgba32Float => Ok(source.replace(
                "texture_storage_2d<rgba16float, write>", "texture_storage_2d<rgba32float, write>")),
            wgpu::TextureFormat::Rgba16Float => Ok(crate::passes::precision::nearest_even_fp16(source, "output")),
            _ => anyhow::bail!("S1 output must be linear RGBA16/32F"),
        }
    }

    /// Hash geometry plus selected mip and external content revisions for a graph node key.
    /// Source identity is supplied separately because equal-size source replacements invalidate S1.
    pub fn cache_key(
        params: &GeometryParams,
        source_revision: u64,
        source_size: [u32; 2],
        output_size: [u32; 2],
        warp: Option<GeometryTexture<'_>>,
        person_mask: Option<GeometryTexture<'_>>,
    ) -> u64 {
        Self::cache_key_with_optical(
            params,
            source_revision,
            source_size,
            output_size,
            warp,
            person_mask,
            None,
        )
    }

    /// Hash geometry, mip, warp/person-mask and optional optical LUT identity for a graph node key.
    pub fn cache_key_with_optical(
        params: &GeometryParams,
        source_revision: u64,
        source_size: [u32; 2],
        output_size: [u32; 2],
        warp: Option<GeometryTexture<'_>>,
        person_mask: Option<GeometryTexture<'_>>,
        optical_lut: Option<OpticalLutBinding<'_>>,
    ) -> u64 {
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        params.hash(&mut hash);
        source_revision.hash(&mut hash);
        source_size.hash(&mut hash);
        output_size.hash(&mut hash);
        WarpKernel::for_warp(warp).hash(&mut hash);
        for resource in [warp, person_mask] {
            resource.is_some().hash(&mut hash);
            if let Some(resource) = resource {
                resource.texture.hash(&mut hash);
                resource.revision.hash(&mut hash);
                resource.texture.width().hash(&mut hash);
                resource.texture.height().hash(&mut hash);
                resource.texture.format().hash(&mut hash);
            }
        }
        optical_lut.is_some().hash(&mut hash);
        if let Some(lut) = optical_lut {
            lut.revision.hash(&mut hash);
            lut.content_hash.hash(&mut hash);
        }
        hash.finish()
    }

    /// Extends the original key with halo and auxiliary-output presence.
    pub fn cache_key_with_fields(
        params: &GeometryParams,
        source_revision: u64,
        source_size: [u32; 2],
        output_size: [u32; 2],
        warp: Option<GeometryTexture<'_>>,
        person_mask: Option<GeometryTexture<'_>>,
        halo: u32,
        emit_fields: bool,
    ) -> u64 {
        Self::cache_key_with_fields_and_optical(
            params,
            source_revision,
            source_size,
            output_size,
            warp,
            person_mask,
            None,
            halo,
            emit_fields,
        )
    }

    /// Extends `cache_key_with_optical` with halo and auxiliary-output presence.
    #[allow(clippy::too_many_arguments)]
    pub fn cache_key_with_fields_and_optical(
        params: &GeometryParams,
        source_revision: u64,
        source_size: [u32; 2],
        output_size: [u32; 2],
        warp: Option<GeometryTexture<'_>>,
        person_mask: Option<GeometryTexture<'_>>,
        optical_lut: Option<OpticalLutBinding<'_>>,
        halo: u32,
        emit_fields: bool,
    ) -> u64 {
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        Self::cache_key_with_optical(
            params,
            source_revision,
            source_size,
            output_size,
            warp,
            person_mask,
            optical_lut,
        )
        .hash(&mut hash);
        halo.hash(&mut hash);
        emit_fields.hash(&mut hash);
        hash.finish()
    }
}
