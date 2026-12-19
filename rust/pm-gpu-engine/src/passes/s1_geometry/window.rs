//! Explicit full-source/full-canvas/render/mip/window domains. No resolution inference.
use super::{GeometryParams, GeometryTexture};
pub use super::OpticalLutBinding;
use crate::export::{SourceDescriptor, SourceWindow};
use anyhow::{ensure, Result};
use pm_render_contract::{RenderExtent, SourceEncoding};
use std::hash::{Hash, Hasher};

/// Explicit device ownership witness for the new window API. Stamp at texture creation;
/// wgpu 24's raw handle equality alone is not unique across independent Instances.
#[derive(Clone, Copy)]
pub struct GeometryWindowTexture<'a> {
    owner: &'a wgpu::Device,
    texture: &'a wgpu::Texture,
    revision: u64,
}
impl<'a> GeometryWindowTexture<'a> {
    /// `owner` is the canonical device reference used to create `texture`.
    /// Keep that reference with external textures; do not restamp a foreign raw handle.
    pub fn new(owner: &'a wgpu::Device, texture: &'a wgpu::Texture, revision: u64) -> Self {
        Self { owner, texture, revision }
    }
    pub fn texture(self) -> &'a wgpu::Texture { self.texture }
    pub(super) fn validate_owner(self, device: &wgpu::Device) -> Result<()> {
        ensure!(std::ptr::eq(self.owner, device), "S1 window texture belongs to a different device"); Ok(())
    }
    pub(super) fn legacy(self) -> GeometryTexture<'a> { GeometryTexture { texture: self.texture, revision: self.revision } }
}
pub(super) fn validate_owners(
    device: &wgpu::Device,
    warp: Option<GeometryWindowTexture<'_>>,
    mask: Option<GeometryWindowTexture<'_>>,
    optical_lut: Option<OpticalLutBinding<'_>>,
) -> Result<()> {
    for texture in [warp, mask].into_iter().flatten() {
        texture.validate_owner(device)?;
    }
    if let Some(opt) = optical_lut {
        opt.validate(device)?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct WholeSourceMip {
    pub extent: [u32; 2],
    pub level: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GeometryWindowDomain {
    pub geometry: GeometryParams,
    /// Signed R, independent of core O and full canvas C; may include a true halo.
    pub render_origin: [i32; 2],
    pub render_extent: [u32; 2],
    pub mip: WholeSourceMip,
}
impl GeometryWindowDomain {
    pub fn validate(&self) -> Result<()> {
        self.geometry.validate([1, 1])?;
        let max_level = u32::BITS - (self.geometry.full_size[0].max(self.geometry.full_size[1]) - 1).leading_zeros();
        ensure!(self.mip.level <= max_level && self.mip.level < 32, "S1 invalid whole mip id");
        let divisor = 1u64 << self.mip.level;
        let expected = self.geometry.full_size.map(|v| u64::from(v).div_ceil(divisor) as u32);
        ensure!(self.mip.extent == expected, "S1 whole mip extent does not match full source/id");
        for axis in 0..2 {
            let start = i64::from(self.render_origin[axis]);
            let end = start + i64::from(self.render_extent[axis]);
            ensure!(self.render_extent[axis] > 0 && start >= -(1 << 24) && end <= (1 << 24)
                && self.geometry.full_size[axis] <= (1 << 24)
                && self.geometry.canvas_size[axis] <= (1 << 24),
                "S1 dimensions/origin exceed exact F32 pixel-center domain");
        }
        Ok(())
    }
    pub(super) fn words(&self, window: SourceWindow, warp: &wgpu::Texture, mask: &wgpu::Texture) -> [f32; 44] {
        let mut words = [0.0; 44];
        words[..36].copy_from_slice(&self.geometry.words(self.mip.extent));
        words[4..6].copy_from_slice(&self.render_origin.map(|v| v as f32));
        words[24..28].copy_from_slice(&[
            mask.width() as f32 / self.geometry.full_size[0] as f32,
            mask.height() as f32 / self.geometry.full_size[1] as f32,
            warp.width() as f32 / self.geometry.full_size[0] as f32,
            warp.height() as f32 / self.geometry.full_size[1] as f32,
        ]);
        words[36..38].copy_from_slice(&self.mip.extent.map(|v| v as f32));
        words[38..40].copy_from_slice(&window.origin.map(|v| v as f32));
        words[40..44].copy_from_slice(&[self.render_extent[0] as f32, self.render_extent[1] as f32,
            window.extent.width as f32, window.extent.height as f32]);
        words
    }
    pub(super) fn key(
        &self,
        descriptor: SourceDescriptor,
        warp: Option<GeometryTexture<'_>>,
        mask: Option<GeometryTexture<'_>>,
        optical_lut: Option<OpticalLutBinding<'_>>,
    ) -> u64 {
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        super::GeometryPass::cache_key_with_optical(
            &self.geometry,
            descriptor.identity.1,
            self.mip.extent,
            self.render_extent,
            warp,
            mask,
            optical_lut,
        )
        .hash(&mut hash);
        descriptor.identity.hash(&mut hash);
        descriptor.element_type.hash(&mut hash);
        self.render_origin.hash(&mut hash);
        self.mip.hash(&mut hash);
        hash.finish()
    }
    pub(super) fn validate_source(&self, source: SourceDescriptor) -> Result<()> {
        self.validate()?;
        source.validate()?;
        ensure!(source.encoding == SourceEncoding::LinearSrgb
            && [source.extent.width, source.extent.height] == self.mip.extent,
            "S1 window reader must provide the original selected linear mip bytes");
        Ok(())
    }
}

/// Only GPU preflight can construct this proof. Integer tap extrema already include support.
#[derive(Clone, Debug)]
pub struct SourceWindowBinding<'a> {
    pub(super) device: &'a wgpu::Device,
    pub(super) domain: GeometryWindowDomain,
    pub(super) descriptor: SourceDescriptor,
    pub(super) window: SourceWindow,
    pub(super) geometry_key: u64,
    pub(super) tap_count: u32,
}
impl SourceWindowBinding<'_> {
    pub fn domain(&self) -> &GeometryWindowDomain { &self.domain }
    pub fn descriptor(&self) -> SourceDescriptor { self.descriptor }
    pub fn window(&self) -> SourceWindow { self.window }
    /// Enlarge/reposition an upload only when it still contains every preflighted integer tap.
    pub fn with_window(&self, window: SourceWindow) -> Result<Self> {
        window.validate(self.descriptor.extent)?;
        let extent = [window.extent.width, window.extent.height];
        let required = [self.window.extent.width, self.window.extent.height];
        ensure!((0..2).all(|i| window.origin[i] <= self.window.origin[i]
            && window.origin[i] + extent[i] >= self.window.origin[i] + required[i]),
            "S1 source window omits required integer taps");
        let mut binding = self.clone(); binding.window = window; Ok(binding)
    }
    pub fn tap_count(&self) -> u32 { self.tap_count }
    pub fn cache_key(&self, output_format: wgpu::TextureFormat, fields: bool) -> u64 {
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        self.geometry_key.hash(&mut hash);
        (std::ptr::from_ref(self.device) as usize).hash(&mut hash);
        self.window.origin.hash(&mut hash);
        [self.window.extent.width, self.window.extent.height].hash(&mut hash);
        output_format.hash(&mut hash);
        fields.hash(&mut hash);
        hash.finish()
    }
    pub(super) fn validate_resources(
        &self,
        device: &wgpu::Device,
        warp: Option<GeometryTexture<'_>>,
        mask: Option<GeometryTexture<'_>>,
        optical_lut: Option<OpticalLutBinding<'_>>,
    ) -> Result<()> {
        ensure!(std::ptr::eq(device, self.device), "S1 source bounds belong to a different device");
        ensure!(
            self.geometry_key == self.domain.key(self.descriptor, warp, mask, optical_lut),
            "S1 stale source bounds: geometry/warp/person-mask/optical-lut revision changed"
        );
        Ok(())
    }
    pub(super) fn validate_input(
        &self,
        input: &wgpu::Texture,
        params: &GeometryParams,
        output: [u32; 2],
        warp: Option<GeometryTexture<'_>>,
        mask: Option<GeometryTexture<'_>>,
        optical_lut: Option<OpticalLutBinding<'_>>,
    ) -> Result<()> {
        self.domain.validate_source(self.descriptor)?;
        ensure!(*params == self.domain.geometry && output == self.domain.render_extent,
            "S1 source-window geometry/render domain mismatch");
        ensure!(
            self.geometry_key == self.domain.key(self.descriptor, warp, mask, optical_lut),
            "S1 stale source-window sidecars"
        );
        let format = match self.descriptor.element_type {
            pm_render_contract::ElementType::F16 => wgpu::TextureFormat::Rgba16Float,
            _ => wgpu::TextureFormat::Rgba32Float,
        };
        ensure!([input.width(), input.height()] == [self.window.extent.width, self.window.extent.height]
            && input.format() == format && input.mip_level_count() == 1,
            "S1 uploaded window shape/precision mismatch");
        Ok(())
    }
}

pub(super) fn full_window(mip: WholeSourceMip) -> Result<SourceWindow> {
    Ok(SourceWindow { origin: [0, 0], extent: RenderExtent::source(mip.extent[0], mip.extent[1])? })
}

/// Reserves non-pool buffers, input sidecars and declared host retention before any work.
/// The pool's existing texture/staging/sidecar reservations are never overwritten.
#[derive(Clone, Copy, Debug)]
pub struct SourceWindowBudget {
    pub resident_host_bytes: u64,
    pub host_limit: u64,
}
impl Default for SourceWindowBudget {
    fn default() -> Self { Self { resident_host_bytes: 0, host_limit: crate::texture_pool::DEFAULT_TEXTURE_BUDGET } }
}
pub(super) struct Reservation<'a> {
    pool: &'a mut crate::texture_pool::TexturePool,
    previous: u64,
}
impl<'a> Reservation<'a> {
    pub(super) fn new(pool: &'a mut crate::texture_pool::TexturePool, gpu: u64, host: u64, budget: SourceWindowBudget) -> Result<Self> {
        ensure!(budget.resident_host_bytes.checked_add(host).is_some_and(|v| v <= budget.host_limit), "S1 host source-window budget exceeded");
        // Contract/export pools keep the global 384 MiB cap. The interactive engine pool is
        // intentionally unbounded (limit == u64::MAX): real device allocation failure is the
        // limit there, and the caller already trims caches and retries once on budget errors.
        let cap = if pool.limit_bytes() == u64::MAX {
            u64::MAX
        } else {
            crate::texture_pool::DEFAULT_TEXTURE_BUDGET
        };
        ensure!(
            pool.allocated_bytes().checked_add(gpu).is_some_and(|v| v <= cap),
            "S1 exceeds the {} MiB export/contract GPU budget (add={gpu}, {})",
            cap >> 20,
            pool.debug_stats()
        );
        let previous = pool.pipeline_asset_bytes();
        pool.reserve_pipeline_assets(previous.checked_add(gpu).ok_or_else(|| anyhow::anyhow!("S1 reservation overflow"))?)?;
        Ok(Self { pool, previous })
    }
    pub(super) fn pool(&mut self) -> &mut crate::texture_pool::TexturePool { self.pool }
}
impl Drop for Reservation<'_> {
    fn drop(&mut self) { self.pool.reserve_pipeline_assets(self.previous).expect("S1 release only shrinks its own reservation"); }
}

pub(super) fn sidecar_bytes(
    warp: Option<GeometryTexture<'_>>,
    mask: Option<GeometryTexture<'_>>,
    optical_lut: Option<OpticalLutBinding<'_>>,
) -> u64 {
    warp.map_or(0, |r| {
        let bpp = if r.texture.format() == wgpu::TextureFormat::Rgba32Float { 16 } else { 8 };
        u64::from(r.texture.width()) * u64::from(r.texture.height()) * bpp
    })
        + mask.map_or(0, |r| u64::from(r.texture.width()) * u64::from(r.texture.height()) * 4)
        + optical_lut.map_or(0, |o| o.buffer.size())
}
