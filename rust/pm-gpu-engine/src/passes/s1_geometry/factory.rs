//! Explicit original-density source-window factory; this owns only S1, not a graph export.
use super::{window::*, source_bounds_gpu::{check_cancel, SourceBoundsGpu}, GeometryPass};
use crate::{export::SourceReader, texture_pool::TexturePool, GpuContext};
use anyhow::{ensure, Result};
use std::sync::atomic::AtomicBool;

pub struct SourceWindowFactory<'a> {
    device: &'a wgpu::Device,
    geometry: GeometryPass,
    bounds: SourceBoundsGpu<'a>,
}
impl<'a> SourceWindowFactory<'a> {
    pub fn new(device: &'a wgpu::Device, output_format: wgpu::TextureFormat) -> Result<Self> {
        ensure!(matches!(output_format, wgpu::TextureFormat::Rgba16Float | wgpu::TextureFormat::Rgba32Float),
            "S1 source-window output must be linear RGBA16/32F");
        let bounds = SourceBoundsGpu::new(device)?;
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let geometry = GeometryPass::new_for_format(device, output_format);
        if let Some(error) = pollster::block_on(device.pop_error_scope()) { anyhow::bail!("S1 source-window geometry pipeline: {error}"); }
        Ok(Self { device, geometry, bounds })
    }
    pub(crate) fn from_cached(device: &'a wgpu::Device, geometry: GeometryPass, bounds: SourceBoundsGpu<'a>) -> Self {
        Self { device, geometry, bounds }
    }
    pub fn bounds(&self) -> &SourceBoundsGpu<'a> { &self.bounds }
    #[allow(clippy::too_many_arguments)]
    pub fn preflight(&self, ctx: &GpuContext, pool: &mut TexturePool, domain: GeometryWindowDomain,
        source: crate::export::SourceDescriptor, warp: Option<GeometryWindowTexture<'_>>, mask: Option<GeometryWindowTexture<'_>>,
        budget: SourceWindowBudget, cancelled: &AtomicBool) -> Result<SourceWindowBinding<'a>> {
        self.bounds.preflight_with_optical(ctx, pool, domain, source, warp, mask, None, budget, cancelled)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn preflight_with_optical(&self, ctx: &GpuContext, pool: &mut TexturePool, domain: GeometryWindowDomain,
        source: crate::export::SourceDescriptor, warp: Option<GeometryWindowTexture<'_>>, mask: Option<GeometryWindowTexture<'_>>,
        optical_lut: Option<OpticalLutBinding<'_>>,
        budget: SourceWindowBudget, cancelled: &AtomicBool) -> Result<SourceWindowBinding<'a>> {
        self.bounds.preflight_with_optical(ctx, pool, domain, source, warp, mask, optical_lut, budget, cancelled)
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn preflight_pooled_with_optical(&self, ctx: &GpuContext, pool: &mut TexturePool, domain: GeometryWindowDomain,
        source: crate::export::SourceDescriptor, warp: Option<GeometryWindowTexture<'_>>, mask: Option<GeometryWindowTexture<'_>>,
        optical_lut: Option<OpticalLutBinding<'_>>,
        budget: SourceWindowBudget, cancelled: &AtomicBool) -> Result<SourceWindowBinding<'a>> {
        self.bounds.preflight_pooled_with_optical(ctx, pool, domain, source, warp, mask, optical_lut, budget, cancelled)
    }
    /// Reserves before CPU original-byte gather / upload / S1 dispatch. Submits and waits before
    /// releasing window+staging. Caller retains and budgets outputs in its original pool.
    /// Fields cover the signed render rectangle and remain normalized FULL-source F32 coordinates.
    #[allow(clippy::too_many_arguments)]
    pub fn render(&self, ctx: &GpuContext, pool: &mut TexturePool, binding: &SourceWindowBinding,
        reader: &mut (impl SourceReader + ?Sized), output: GeometryWindowTexture<'_>, fields: Option<GeometryWindowTexture<'_>>,
        warp: Option<GeometryWindowTexture<'_>>, mask: Option<GeometryWindowTexture<'_>>,
        budget: SourceWindowBudget, cancelled: &AtomicBool) -> Result<()> {
        self.render_inner(ctx, pool, binding, reader, output, fields, warp, mask, None, budget, cancelled, true)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_optical(&self, ctx: &GpuContext, pool: &mut TexturePool, binding: &SourceWindowBinding,
        reader: &mut (impl SourceReader + ?Sized), output: GeometryWindowTexture<'_>, fields: Option<GeometryWindowTexture<'_>>,
        warp: Option<GeometryWindowTexture<'_>>, mask: Option<GeometryWindowTexture<'_>>,
        optical_lut: Option<OpticalLutBinding<'_>>,
        budget: SourceWindowBudget, cancelled: &AtomicBool) -> Result<()> {
        self.render_inner(ctx, pool, binding, reader, output, fields, warp, mask, optical_lut, budget, cancelled, true)
    }
    /// Variant for callers whose `output`/`fields` textures were already acquired from `pool` (`batch.acquire`).
    #[allow(clippy::too_many_arguments)]
    pub fn render_pooled(&self, ctx: &GpuContext, pool: &mut TexturePool, binding: &SourceWindowBinding,
        reader: &mut (impl SourceReader + ?Sized), output: GeometryWindowTexture<'_>, fields: Option<GeometryWindowTexture<'_>>,
        warp: Option<GeometryWindowTexture<'_>>, mask: Option<GeometryWindowTexture<'_>>,
        budget: SourceWindowBudget, cancelled: &AtomicBool) -> Result<()> {
        self.render_inner(ctx, pool, binding, reader, output, fields, warp, mask, None, budget, cancelled, false)
    }
    #[allow(clippy::too_many_arguments)]
    pub fn render_pooled_with_optical(&self, ctx: &GpuContext, pool: &mut TexturePool, binding: &SourceWindowBinding,
        reader: &mut (impl SourceReader + ?Sized), output: GeometryWindowTexture<'_>, fields: Option<GeometryWindowTexture<'_>>,
        warp: Option<GeometryWindowTexture<'_>>, mask: Option<GeometryWindowTexture<'_>>,
        optical_lut: Option<OpticalLutBinding<'_>>,
        budget: SourceWindowBudget, cancelled: &AtomicBool) -> Result<()> {
        self.render_inner(ctx, pool, binding, reader, output, fields, warp, mask, optical_lut, budget, cancelled, false)
    }
    #[allow(clippy::too_many_arguments)]
    fn render_inner(&self, ctx: &GpuContext, pool: &mut TexturePool, binding: &SourceWindowBinding,
        reader: &mut (impl SourceReader + ?Sized), output: GeometryWindowTexture<'_>, fields: Option<GeometryWindowTexture<'_>>,
        warp: Option<GeometryWindowTexture<'_>>, mask: Option<GeometryWindowTexture<'_>>,
        optical_lut: Option<OpticalLutBinding<'_>>,
        budget: SourceWindowBudget, cancelled: &AtomicBool, count_external_outputs: bool) -> Result<()> {
        ensure!(std::ptr::eq(&ctx.device, self.device), "S1 source-window factory belongs to a different device");
        output.validate_owner(self.device)?;
        if let Some(fields) = fields { fields.validate_owner(self.device)?; }
        validate_owners(self.device, warp, mask, optical_lut)?;
        let output = output.texture(); let fields = fields.map(|r| r.texture());
        let warp = warp.map(|r| r.legacy()); let mask = mask.map(|r| r.legacy());
        ctx.check()?; check_cancel(cancelled)?;
        binding.validate_resources(&ctx.device, warp, mask, optical_lut)?;
        ensure!(reader.descriptor() == binding.descriptor, "S1 stale source reader before gather");
        ensure!([output.width(), output.height()] == binding.domain.render_extent
            && output.format() == self.geometry.output_format && output.mip_level_count() == 1,
            "S1 source-window output domain/precision mismatch");
        let limit = ctx.device.limits().max_texture_dimension_2d;
        ensure!(binding.window.extent.width.max(binding.window.extent.height) <= limit,
            "S1 source window exceeds device extent; shrink core or report unsupported budget");
        if let Some(fields) = fields {
            ensure!(fields.format() == wgpu::TextureFormat::Rgba32Float && fields.mip_level_count() == 1
                && [fields.width(), fields.height()] == binding.domain.render_extent,
                "S1 source fields must match the render domain in F32");
        }
        for live in [warp.map(|r| r.texture), mask.map(|r| r.texture)].into_iter().flatten() {
            ensure!(live != output && fields != Some(live), "S1 window output/fields alias a live sidecar");
        }
        ensure!(fields != Some(output), "S1 output and source fields must differ");
        let bytes = u64::try_from(binding.window.byte_len(binding.descriptor)?)?;
        let bpp = binding.descriptor.bytes_per_pixel()?;
        let tight_row = u64::from(binding.window.extent.width) * bpp;
        let pitch = tight_row.div_ceil(256) * 256;
        let staging_bytes = pitch * u64::from(binding.window.extent.height);
        // Only charge outputs/sidecars as external when caller owns them outside `pool`.
        let (external_output, external_sidecars) = if count_external_outputs {
            (
                texture_bytes(output)? + fields.map(texture_bytes).transpose()?.unwrap_or(0),
                sidecar_bytes(warp, mask, optical_lut),
            )
        } else {
            (0, 0)
        };
        let nonpool = 56 + 176 + staging_bytes + external_sidecars + external_output;
        let mut reservation = Reservation::new(pool, nonpool + bytes, bytes + staging_bytes + 176, budget)?;
        let format = if bpp == 8 { wgpu::TextureFormat::Rgba16Float } else { wgpu::TextureFormat::Rgba32Float };
        // Window texture is directly owned under this reservation, not an untracked pool lease.
        let input = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("S1 original-density source window"),
            size: wgpu::Extent3d { width: binding.window.extent.width, height: binding.window.extent.height, depth_or_array_layers: 1 },
            mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING, view_formats: &[],
        });
        let mut gathered = Vec::new(); gathered.try_reserve_exact(bytes as usize)?; gathered.resize(bytes as usize, 0);
        reader.read_window(binding.window, &mut gathered)?;
        ensure!(reader.descriptor() == binding.descriptor, "S1 source changed during original-byte gather");
        check_cancel(cancelled)?;
        let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("S1 caller-budgeted aligned original bytes"), size: staging_bytes,
            usage: wgpu::BufferUsages::COPY_SRC, mapped_at_creation: true,
        });
        {
            let mut mapped = staging.slice(..).get_mapped_range_mut();
            for (src, dst) in gathered.chunks_exact(tight_row as usize).zip(mapped.chunks_exact_mut(pitch as usize)) {
                dst[..tight_row as usize].copy_from_slice(src);
            }
        }
        staging.unmap(); drop(gathered);
        ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_texture(wgpu::TexelCopyBufferInfo { buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(pitch as u32), rows_per_image: Some(input.height()) } },
            wgpu::TexelCopyTextureInfo { texture: &input, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }, input.size());
        let encoded = self.geometry.encode_field_domain(&ctx.device, &mut encoder, &input, output,
            &binding.domain.geometry, warp, mask, optical_lut, 0, fields, true, Some(binding));
        let validation = pollster::block_on(ctx.device.pop_error_scope());
        encoded?;
        if let Some(error) = validation { anyhow::bail!("S1 source-window resources/device: {error}"); }
        ensure!(reader.descriptor() == binding.descriptor, "S1 source changed before submission");
        check_cancel(cancelled)?;
        ctx.queue.submit(Some(encoder.finish())); ctx.device.poll(wgpu::Maintain::Wait);
        ctx.check()?; check_cancel(cancelled)?;
        input.destroy(); staging.destroy();
        // Keep the caller pool exclusively borrowed until all commands have completed.
        let _ = reservation.pool();
        Ok(())
    }
}
fn texture_bytes(texture: &wgpu::Texture) -> Result<u64> {
    let bpp = match texture.format() {
        wgpu::TextureFormat::Rgba16Float => 8,
        wgpu::TextureFormat::Rgba32Float => 16,
        _ => anyhow::bail!("S1 output/fields format is invalid"),
    };
    Ok(u64::from(texture.width()) * u64::from(texture.height()) * bpp)
}
