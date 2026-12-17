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

#[derive(Clone)]
pub struct GeometryPass {
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    output_format: wgpu::TextureFormat,
    zero_warp: wgpu::Texture,
    zero_mask: wgpu::Texture,
    // Constant 1x1 RGBA32F storage binding (16 logical bytes); never written when disabled.
    zero_fields: wgpu::Texture,
}

mod pipeline;
mod encode;
pub mod window;
pub mod source_bounds_gpu;
mod factory;
pub use factory::SourceWindowFactory;

impl GeometryPass {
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
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        params.hash(&mut hash);
        source_revision.hash(&mut hash);
        source_size.hash(&mut hash);
        output_size.hash(&mut hash);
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
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        Self::cache_key(
            params,
            source_revision,
            source_size,
            output_size,
            warp,
            person_mask,
        )
        .hash(&mut hash);
        halo.hash(&mut hash);
        emit_fields.hash(&mut hash);
        hash.finish()
    }

}
