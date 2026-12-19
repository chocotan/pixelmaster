//! Exact production warp_cache.cpp construction, emitted as S1-compatible RG32F.
#[path = "../../sidecars/warp.rs"]
pub mod resources;
mod pipeline;

pub use pipeline::WarpBuild;
pub use resources::{DenseWarp, GeometryAnchors, WarpContent, WarpSlot};
use crate::{texture_pool::TextureKey, uniforms::warp::WarpBuildParams};
use anyhow::{ensure, Result};
use std::hash::{Hash, Hasher};

pub const SHADER_COMPONENTS: &[&str] = &[
    "aux_warp_common.wgsl", "aux_warp_mls.wgsl", "aux_warp_analytic.wgsl",
];
pub fn shader_source() -> &'static str { SHADER }

pub const SHADER: &str = concat!(
    include_str!("../../shaders/aux_warp_common.wgsl"),
    include_str!("../../shaders/aux_warp_mls.wgsl"),
    include_str!("../../shaders/aux_warp_analytic.wgsl"),
);

#[derive(Clone, Copy, Debug)]
pub struct WarpResourcePlan {
    pub output: TextureKey,
    pub row_bytes: u32,
    /// Transient output + anchors/bounds/uniform buffers; owner adds to other reservations.
    pub required_buffer_bytes: u64,
    pub output_buffer_bytes: u64,
    pub output_texture_bytes: u64,
}

impl WarpBuild {
    pub fn resource_plan(params: &WarpBuildParams, anchor_count: u32) -> Result<WarpResourcePlan> {
        params.validate()?;
        ensure!(anchor_count as usize <= GeometryAnchors::MAX_ROWS, "geometry anchor count exceeds {}", GeometryAnchors::MAX_ROWS);
        let row_bytes = (params.field_size[0]*8).div_ceil(256)*256;
        let output_buffer_bytes = u64::from(row_bytes)*u64::from(params.field_size[1]);
        Ok(WarpResourcePlan {
            output: TextureKey { width: params.field_size[0], height: params.field_size[1], format: wgpu::TextureFormat::Rg32Float },
            row_bytes,
            required_buffer_bytes: output_buffer_bytes + GeometryAnchors::buffer_bytes(anchor_count as usize) + 48,
            output_buffer_bytes,
            output_texture_bytes: u64::from(params.field_size[0])*u64::from(params.field_size[1])*8,
        })
    }

    /// Includes complete raw anchor bytes, source identity, revision, region and output layout.
    pub fn cache_key(params: &WarpBuildParams, anchors: &GeometryAnchors, source_id: u64, revision: u64) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        params.hash(&mut h);
        anchors.signature().hash(&mut h);
        source_id.hash(&mut h);
        revision.hash(&mut h);
        h.finish()
    }
}
