//! Candidate-only allocation/submission. The packed STORAGE output has no readback usage.
use super::Resident;
use crate::{
    aux::{
        custom_mask::{upload_source, CustomMaskPass, PreparedMask},
        local_controls::PackedMask,
    },
    staging_ring::{padded_bytes_per_row, StagingRing},
    texture_pool::TexturePool,
    GpuContext,
};
use anyhow::{ensure, Result};
use pm_render_contract::SourceEncoding;

#[allow(clippy::too_many_arguments)]
pub(super) fn generate(
    ctx: &GpuContext,
    pool: &mut TexturePool,
    old: u64,
    pass: &CustomMaskPass,
    prepared: &PreparedMask,
    host: &[u8],
    encoding: SourceEncoding,
    reader: Option<&crate::passes::s0_source_pyramid::SharedSourceReader>,
    semantics: Option<PackedMask<'_>>,
    raster_planes: Option<&wgpu::Buffer>,
) -> Result<(Resident, Option<Vec<u8>>)> {
    ctx.check()?;
    let plan = prepared.resource_plan_with_length(semantics.map(|m| m.metadata), semantics.map(|m|m.byte_len))?;
    let descriptor = prepared.request().overlay_descriptor()?;
    let readback = descriptor.map_or(Ok(0), |d| {
        padded_bytes_per_row(d.width).map(|row| u64::from(row) * u64::from(d.height))
    })?;
    let limits = ctx.device.limits();
    let (w, h) = prepared.source_extent();
    ensure!(
        plan.bank_bytes <= u64::from(limits.max_storage_buffer_binding_size)
            && plan.bank_bytes.max(readback) <= limits.max_buffer_size
            && w.max(h) <= limits.max_texture_dimension_2d
            && descriptor.is_none_or(|d| d.width.max(d.height) <= limits.max_texture_dimension_2d),
        "custom document exceeds adapter resource limits"
    );
    // Semantic input is already counted in old; all transients/readback coexist with old/new banks.
    let candidate = plan.total_bytes
        - if semantics.is_some() {
            plan.semantic_bytes
        } else {
            0
        };
    let peak = old
        .checked_add(candidate)
        .and_then(|n| n.checked_add(readback))
        .ok_or_else(|| anyhow::anyhow!("custom document peak overflow"))?;
    pool.reserve_sidecars(peak)?;
    ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let result = (|| {
        let source = texture(ctx, w, h, true);
        let view = if let Some(reader)=reader {
            upload_reader(ctx,prepared,&source,reader,encoding)?
        } else { upload_source(
            &ctx.queue,
            prepared,
            &source,
            host,
            encoding,
            plan.source_bytes,
        )? };
        let metadata = prepared.metadata();
        let buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("source-owned custom GPU packed bank"),
            size: plan.bank_bytes,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let overlay = descriptor.map(|d| texture(ctx, d.width, d.height, false));
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        pass.encode_with_rasters(
            &ctx.device,
            &mut encoder,
            prepared,
            &view,
            semantics,
            raster_planes,
            PackedMask {
                buffer: &buffer,
                metadata,
                byte_len: metadata.byte_len()?,
            },
            overlay.as_ref(),
            plan.total_bytes,
        )?;
        let rgba = if let Some(overlay) = &overlay {
            Some(StagingRing::default().read_rgba(
                &ctx.device,
                &ctx.queue,
                encoder,
                overlay,
                overlay.width(),
                overlay.height(),
            )?)
        } else {
            ctx.queue.submit([encoder.finish()]);
            ctx.device.poll(wgpu::Maintain::Wait);
            None
        };
        Ok((
            Resident {
                key: prepared.key(),
                buffer,
                metadata,
            },
            rgba,
        ))
    })();
    ctx.queue.submit([]);
    ctx.device.poll(wgpu::Maintain::Wait);
    let validation = pollster::block_on(ctx.device.pop_error_scope());
    let memory = pollster::block_on(ctx.device.pop_error_scope());
    let result = result.and_then(|candidate| {
        ensure!(
            validation.is_none() && memory.is_none(),
            "custom document GPU failed: {validation:?} {memory:?}"
        );
        ctx.check()?;
        Ok(candidate)
    });
    pool.reserve_sidecars(old + if result.is_ok() { plan.bank_bytes } else { 0 })?;
    result
}
pub(super) fn render_overlay(
    ctx: &GpuContext,
    pool: &mut TexturePool,
    old: u64,
    pass: &CustomMaskPass,
    prepared: &PreparedMask,
    resident: &Resident,
) -> Result<Option<Vec<u8>>> {
    ctx.check()?;
    let Some(descriptor) = prepared.request().overlay_descriptor()? else {
        return Ok(None);
    };
    let readback = padded_bytes_per_row(descriptor.width)
        .map(|row| u64::from(row) * u64::from(descriptor.height))?;
    let overlay_bytes = u64::from(descriptor.width) * u64::from(descriptor.height) * 4 + 48;
    let limits = ctx.device.limits();
    ensure!(
        readback <= limits.max_buffer_size
            && descriptor.width.max(descriptor.height) <= limits.max_texture_dimension_2d,
        "custom overlay exceeds adapter resource limits"
    );
    let peak = old
        .checked_add(overlay_bytes)
        .and_then(|n| n.checked_add(readback))
        .ok_or_else(|| anyhow::anyhow!("custom overlay peak overflow"))?;
    pool.reserve_sidecars(peak)?;
    ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let result = (|| {
        let overlay = texture(ctx, descriptor.width, descriptor.height, false);
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        pass.encode_overlay(
            &ctx.device,
            &mut encoder,
            prepared,
            PackedMask {
                buffer: &resident.buffer,
                metadata: resident.metadata,
                byte_len: resident.metadata.byte_len()?,
            },
            &overlay,
        )?;
        let rgba = StagingRing::default().read_rgba(
            &ctx.device,
            &ctx.queue,
            encoder,
            &overlay,
            overlay.width(),
            overlay.height(),
        )?;
        Ok(Some(rgba))
    })();
    ctx.queue.submit([]);
    ctx.device.poll(wgpu::Maintain::Wait);
    let validation = pollster::block_on(ctx.device.pop_error_scope());
    let memory = pollster::block_on(ctx.device.pop_error_scope());
    let result = result.and_then(|rgba| {
        ensure!(
            validation.is_none() && memory.is_none(),
            "custom overlay GPU failed: {validation:?} {memory:?}"
        );
        ctx.check()?;
        Ok(rgba)
    });
    pool.reserve_sidecars(old)?;
    result
}
fn upload_reader<'a>(ctx:&GpuContext,prepared:&PreparedMask,texture:&'a wgpu::Texture,
    shared:&crate::passes::s0_source_pyramid::SharedSourceReader,encoding:SourceEncoding,
)->Result<crate::aux::custom_mask::SourceView<'a>> {
    use crate::export::SourceWindow;
    use pm_render_contract::{ElementType,RenderExtent};
    let mut reader=shared.lock().map_err(|_|anyhow::anyhow!("custom source reader poisoned"))?;
    let d=reader.descriptor();d.validate()?;let request=prepared.request();
    ensure!(d.element_type==ElementType::F32 && d.extent==RenderExtent{width:request.source_width,height:request.source_height}
        && encoding==SourceEncoding::LinearSrgb,"custom native F32 source descriptor differs");
    let (w,h)=prepared.source_extent();
    let mut pixels=Vec::<[f32;4]>::new();pixels.try_reserve_exact(w as usize*h as usize)?;
    let mut row=Vec::new();row.try_reserve_exact(d.extent.width as usize*16)?;row.resize(d.extent.width as usize*16,0);
    for y in 0..h {
        let iy=(((y as f32+0.5)*d.extent.height as f32/h as f32).floor()as u32).min(d.extent.height-1);
        ensure!(reader.descriptor()==d,"custom source reader changed");
        reader.read_window(SourceWindow{origin:[0,iy],extent:RenderExtent{width:d.extent.width,height:1}},&mut row)?;
        for x in 0..w {
            let ix=(((x as f32+0.5)*d.extent.width as f32/w as f32).floor()as u32).min(d.extent.width-1)as usize;
            let p=std::array::from_fn(|c| {let offset=ix*16+c*4;let v=f32::from_le_bytes(row[offset..offset+4].try_into().unwrap());
                if !v.is_finite(){0.}else if c==3 {v.clamp(0.,1.)}else{v.max(0.)}});
            pixels.push(p);
        }
    }
    ensure!(reader.descriptor()==d,"custom source reader changed");
    ctx.queue.write_texture(texture.as_image_copy(),bytemuck::cast_slice(&pixels),wgpu::TexelCopyBufferLayout{
        offset:0,bytes_per_row:Some(w*16),rows_per_image:Some(h)},texture.size());
    Ok(crate::aux::custom_mask::SourceView{texture,source_identity:(request.source_id,request.source_revision),original_encoding:encoding})
}
fn texture(ctx: &GpuContext, width: u32, height: u32, source: bool) -> wgpu::Texture {
    ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("custom document transient"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: if source {
            wgpu::TextureFormat::Rgba32Float
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        },
        usage: if source {
            wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING
        } else {
            wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC
        },
        view_formats: &[],
    })
}
