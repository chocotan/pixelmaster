//! GPU-only all-pixel/all-integer-tap bounds. CPU reads 32 bytes, never renders an image.
use super::{create_identity_optical_lut, window::*, GeometryTexture, OpticalLutBinding, WarpKernel};
use crate::{export::{SourceDescriptor, SourceWindow}, texture_pool::TexturePool, GpuContext};
use anyhow::{ensure, Context, Result};
use std::sync::atomic::{AtomicBool, Ordering};
use wgpu::util::DeviceExt;

pub const BOUNDS_GPU_BYTES: u64 = 56 + 176 + 32 + 32;
pub const BOUNDS_HOST_BYTES: u64 = 176 + 32 + 32 + 32;
pub const SOURCE_BOUNDS_SHADER_COMPONENTS: &[&str] = &["s1_geometry.wgsl", "s1_source_bounds.wgsl"];

/// Exact production composition, also exposed for the parent's shared Naga registry.
pub fn shader_source() -> String {
    shader_from_components(include_str!("../../shaders/s1_geometry.wgsl"),
        include_str!("../../shaders/s1_source_bounds.wgsl"))
}
pub fn shader_from_components(base: &str, bounds: &str) -> String {
    let start = base.find("fn source_at(").expect("S1 integer consumer");
    // Strip the filtering sampler too. Each Catmull9 bilinear(tap) now visits four source_at calls.
    let end = start + base[start..].find("fn bilinear(").expect("S1 bilinear caller");
    let entry = bounds.find("@compute").expect("S1 bounds entry");
    let render = base.find("@compute").expect("S1 render entry");
    let mut source = base[..render].to_owned();
    source.replace_range(start..end, &bounds[..entry]);
    source.push_str(&bounds[entry..]);
    source
}

#[derive(Clone)]
pub(crate) struct SourceBoundsPipeline {
    pipeline: wgpu::ComputePipeline,
    zero_warp: wgpu::Texture,
    zero_mask: wgpu::Texture,
    identity_optical_lut: wgpu::Buffer,
}
impl SourceBoundsPipeline {
    pub(crate) fn new(device: &wgpu::Device) -> Result<Self> {
        Self::new_cached(device, None)
    }
    pub(crate) fn new_cached(
        device: &wgpu::Device,
        cache: Option<&wgpu::PipelineCache>,
    ) -> Result<Self> {
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("S1 all-tap bounds production composition"),
            source: wgpu::ShaderSource::Wgsl(shader_source().into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("S1 integer bounds reduction"), layout: None, module: &module,
            entry_point: Some("bounds_main"), compilation_options: Default::default(), cache,
        });
        if let Some(error) = pollster::block_on(device.pop_error_scope()) { anyhow::bail!("S1 bounds shader: {error}"); }
        let zero = |format| device.create_texture(&wgpu::TextureDescriptor {
            label: Some("S1 bounds absent sidecar"), size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2,
            format, usage: wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
        });
        Ok(Self {
            pipeline,
            zero_warp: zero(wgpu::TextureFormat::Rg32Float),
            zero_mask: zero(wgpu::TextureFormat::Rgba8Unorm),
            identity_optical_lut: create_identity_optical_lut(device, "S1 bounds identity optical LUT"),
        })
    }
}

pub struct SourceBoundsGpu<'a> {
    device: &'a wgpu::Device,
    pipeline: wgpu::ComputePipeline,
    zero_warp: wgpu::Texture,
    zero_mask: wgpu::Texture,
    identity_optical_lut: wgpu::Buffer,
}
impl<'a> SourceBoundsGpu<'a> {
    pub fn new(device: &'a wgpu::Device) -> Result<Self> {
        Ok(Self::from_pipeline(device, &SourceBoundsPipeline::new(device)?))
    }
    pub(crate) fn from_pipeline(device: &'a wgpu::Device, cached: &SourceBoundsPipeline) -> Self {
        Self {
            device,
            pipeline: cached.pipeline.clone(),
            zero_warp: cached.zero_warp.clone(),
            zero_mask: cached.zero_mask.clone(),
            identity_optical_lut: cached.identity_optical_lut.clone(),
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub fn preflight(&self, ctx: &GpuContext, pool: &mut TexturePool, domain: GeometryWindowDomain,
        source: SourceDescriptor, warp: Option<GeometryWindowTexture<'_>>, mask: Option<GeometryWindowTexture<'_>>,
        budget: SourceWindowBudget, cancelled: &AtomicBool) -> Result<SourceWindowBinding<'a>> {
        self.preflight_inner(ctx, pool, domain, source, warp, mask, None, budget, cancelled, true)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn preflight_with_optical(&self, ctx: &GpuContext, pool: &mut TexturePool, domain: GeometryWindowDomain,
        source: SourceDescriptor, warp: Option<GeometryWindowTexture<'_>>, mask: Option<GeometryWindowTexture<'_>>,
        optical_lut: Option<OpticalLutBinding<'_>>,
        budget: SourceWindowBudget, cancelled: &AtomicBool) -> Result<SourceWindowBinding<'a>> {
        self.preflight_inner(ctx, pool, domain, source, warp, mask, optical_lut, budget, cancelled, true)
    }
    /// Variant for callers whose `warp`, `mask`, and `optical_lut` sidecars already reside inside `pool`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn preflight_pooled_with_optical(&self, ctx: &GpuContext, pool: &mut TexturePool, domain: GeometryWindowDomain,
        source: SourceDescriptor, warp: Option<GeometryWindowTexture<'_>>, mask: Option<GeometryWindowTexture<'_>>,
        optical_lut: Option<OpticalLutBinding<'_>>,
        budget: SourceWindowBudget, cancelled: &AtomicBool) -> Result<SourceWindowBinding<'a>> {
        self.preflight_inner(ctx, pool, domain, source, warp, mask, optical_lut, budget, cancelled, false)
    }
    #[allow(clippy::too_many_arguments)]
    fn preflight_inner(&self, ctx: &GpuContext, pool: &mut TexturePool, domain: GeometryWindowDomain,
        source: SourceDescriptor, warp: Option<GeometryWindowTexture<'_>>, mask: Option<GeometryWindowTexture<'_>>,
        optical_lut: Option<OpticalLutBinding<'_>>,
        budget: SourceWindowBudget, cancelled: &AtomicBool, count_external_sidecars: bool) -> Result<SourceWindowBinding<'a>> {
        validate_owners(self.device, warp, mask, optical_lut)?;
        let warp = warp.map(|r| r.legacy()); let mask = mask.map(|r| r.legacy());
        domain.validate_source(source)?;
        let words = self.reduce(ctx, pool, &domain, full_window(domain.mip)?, warp, mask, optical_lut, budget, cancelled, count_external_sidecars)?;
        ensure!(words[4] > 0 && words[5] == 0, "S1 empty/invalid full-mip tap bounds");
        let lo = [words[0], words[1]];
        let hi = [words[2], words[3]];
        ensure!((0..2).all(|i| lo[i] <= hi[i] && hi[i] < domain.mip.extent[i]), "S1 corrupt integer tap bounds");
        // These are clamped INTEGER taps, so no second bilinear/Catmull support expansion.
        let window = SourceWindow { origin: lo,
            extent: pm_render_contract::RenderExtent::source(hi[0] - lo[0] + 1, hi[1] - lo[1] + 1)? };
        Ok(SourceWindowBinding { device: self.device, domain, descriptor: source, window,
            geometry_key: domain.key(source, warp, mask, optical_lut), tap_count: words[4] })
    }
    /// Diagnostic proof uses the same real tap consumer, including zero-weight Catmull taps.
    /// A deliberately undersized rectangle must report escaping taps, never edge-clamp them.
    #[allow(clippy::too_many_arguments)]
    pub fn escaping_taps(&self, ctx: &GpuContext, pool: &mut TexturePool, binding: &SourceWindowBinding,
        window: SourceWindow, warp: Option<GeometryWindowTexture<'_>>, mask: Option<GeometryWindowTexture<'_>>,
        budget: SourceWindowBudget, cancelled: &AtomicBool) -> Result<u32> {
        self.escaping_taps_with_optical(ctx, pool, binding, window, warp, mask, None, budget, cancelled)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn escaping_taps_with_optical(&self, ctx: &GpuContext, pool: &mut TexturePool, binding: &SourceWindowBinding,
        window: SourceWindow, warp: Option<GeometryWindowTexture<'_>>, mask: Option<GeometryWindowTexture<'_>>,
        optical_lut: Option<OpticalLutBinding<'_>>,
        budget: SourceWindowBudget, cancelled: &AtomicBool) -> Result<u32> {
        validate_owners(self.device, warp, mask, optical_lut)?;
        let warp = warp.map(|r| r.legacy()); let mask = mask.map(|r| r.legacy());
        binding.validate_resources(&ctx.device, warp, mask, optical_lut)?;
        window.validate(binding.descriptor.extent)?;
        Ok(self.reduce(ctx, pool, &binding.domain, window, warp, mask, optical_lut, budget, cancelled, true)?[5])
    }
    #[allow(clippy::too_many_arguments)]
    fn reduce(&self, ctx: &GpuContext, pool: &mut TexturePool, domain: &GeometryWindowDomain,
        window: SourceWindow, warp: Option<GeometryTexture<'_>>, mask: Option<GeometryTexture<'_>>,
        optical_lut: Option<OpticalLutBinding<'_>>,
        budget: SourceWindowBudget, cancelled: &AtomicBool, count_external_sidecars: bool) -> Result<[u32; 8]> {
        ensure!(std::ptr::eq(&ctx.device, self.device), "S1 bounds factory belongs to a different device");
        if let Some(opt) = optical_lut {
            opt.validate(self.device)?;
        }
        ctx.check()?; check_cancel(cancelled)?; domain.validate()?;
        let limit = ctx.device.limits().max_compute_workgroups_per_dimension;
        ensure!(domain.render_extent.into_iter().all(|v| v.div_ceil(8) <= limit), "S1 bounds dispatch exceeds device limit");
        let normalized = WarpKernel::validate(warp, domain.geometry.full_size)? == WarpKernel::NormalizedCatmull9;
        // At most 36 base + 32 TCA + 84 blur taps per pixel, including zero-weight neighbors.
        ensure!(u64::from(domain.render_extent[0]) * u64::from(domain.render_extent[1]) <= u64::from(u32::MAX) / 256,
            "S1 bounds tap counter would overflow; shrink render core");
        let external_sidecars = if count_external_sidecars { sidecar_bytes(warp, mask, optical_lut) } else { 0 };
        let _reservation = Reservation::new(pool, BOUNDS_GPU_BYTES + external_sidecars, BOUNDS_HOST_BYTES, budget)?;
        let flow = warp.map_or(&self.zero_warp, |r| r.texture);
        let person = mask.map_or(&self.zero_mask, |r| r.texture);
        ensure!(person.format() == wgpu::TextureFormat::Rgba8Unorm, "S1 bounds person mask must be RGBA8Unorm");
        for texture in [flow, person] {
            ensure!(texture.dimension() == wgpu::TextureDimension::D2
                && texture.depth_or_array_layers() == 1 && texture.sample_count() == 1 && texture.mip_level_count() == 1
                && texture.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING), "S1 bounds sidecar format/shape/usage mismatch");
        }
        let mut words = domain.words(window, flow, person);
        words[15] = u8::from(normalized) as f32;
        let uniform = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("S1 full geometry bounds uniform"), contents: bytemuck::cast_slice(&words),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let initial: [i32; 8] = [i32::MAX, i32::MAX, -1, -1, 0, 0, 0, 0];
        let scratch = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("S1 32-byte integer bounds reduction"), contents: bytemuck::cast_slice(&initial),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        });
        let readback = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("S1 32-byte bounds readback"), size: 32,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
        });
        let optical_buffer = optical_lut.map_or(&self.identity_optical_lut, |o| o.buffer);
        ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let views = [flow, person].map(|t| t.create_view(&Default::default()));
        let bindings = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("S1 bounds sidecars, no source image"), layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 2, resource: uniform.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&views[0]) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&views[1]) },
                wgpu::BindGroupEntry { binding: 6, resource: scratch.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: optical_buffer.as_entire_binding() },
            ],
        });
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline); pass.set_bind_group(0, &bindings, &[]);
            pass.dispatch_workgroups(domain.render_extent[0].div_ceil(8), domain.render_extent[1].div_ceil(8), 1);
        }
        encoder.copy_buffer_to_buffer(&scratch, 0, &readback, 0, 32);
        if let Some(error) = pollster::block_on(ctx.device.pop_error_scope()) { anyhow::bail!("S1 bounds resources/device: {error}"); }
        check_cancel(cancelled)?;
        ctx.queue.submit(Some(encoder.finish()));
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        ctx.device.poll(wgpu::Maintain::Wait);
        rx.recv().context("S1 bounds map callback missing")??;
        let mapped = readback.slice(..).get_mapped_range();
        let result = std::array::from_fn(|i| u32::from_le_bytes(mapped[i * 4..i * 4 + 4].try_into().unwrap()));
        drop(mapped); readback.unmap();
        ctx.check()?; check_cancel(cancelled)?;
        Ok(result)
    }
}
pub(super) fn check_cancel(cancelled: &AtomicBool) -> Result<()> {
    ensure!(!cancelled.load(Ordering::Acquire), "S1 source-window operation cancelled"); Ok(())
}
