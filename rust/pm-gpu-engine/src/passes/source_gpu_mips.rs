//! Original-density S0 windows reuse the exact SourceMip WGSL without a full F32 source.
use super::*;
use crate::{export::{product_renderer::{source_mip_shader_source, OriginalLinearReader},
    SliceSource, SourceDescriptor, SourceReader, SourceWindow}, staging_ring::StagingRing, GpuContext};
use pm_render_contract::ElementType;
use wgpu::util::DeviceExt;

const WINDOW_EDGE: u32 = 1024;

impl SourcePyramid {
    pub(crate) fn working_source(&self, ctx: &GpuContext, pool: &mut TexturePool,
        out_width: u32, out_height: u32, wide: bool) -> Result<SourceUpload> {
        let (_, _, level) = self.preview_level(out_width, out_height);
        if self.is_f32() || self.width.max(self.height) <= MAX_PROXY_DIMENSION
            || (!wide && level == 0 && self.encoding == SourceEncoding::LinearSrgb)
            || self.linear_mips.iter().any(|m| m.mip == level) {
            return if wide { self.linear_preview_source_f32(out_width, out_height) }
                else { self.linear_preview_source(out_width, out_height) };
        }
        if !self.is_f32() && !self.host.is_empty() {
            return self.host_reduced_source(level, wide);
        }
        SourceGpuMips::new(ctx)?.reduce(ctx, pool, &mut OriginalLinearReader::new(self), level, wide)
    }
    pub(crate) fn preview_source_gpu(&self, ctx: &GpuContext, pool: &mut TexturePool,
        out_width: u32, out_height: u32) -> Result<SourceUpload> {
        if self.preview_level(out_width, out_height).2 == 0 || self.is_f32()
            || self.width.max(self.height) <= MAX_PROXY_DIMENSION {
            self.preview_source(out_width, out_height)
        } else { self.working_source(ctx, pool, out_width, out_height, true) }
    }
    pub(crate) fn upload_source_proxies(&mut self, ctx: &GpuContext, pool: &mut TexturePool) -> Result<()> {
        if self.is_f32() || !self.linear_mips.is_empty() || self.width.max(self.height) <= MAX_PROXY_DIMENSION {
            return self.upload_proxies(&ctx.device, &ctx.queue, pool);
        }
        ensure!(self.mips.is_empty() && self.linear_mips.is_empty(), "source proxies already uploaded");
        ctx.check()?;
        let mut level = 0;
        while self.width.div_ceil(1 << level).max(self.height.div_ceil(1 << level)) > MAX_PROXY_DIMENSION { level += 1; }
        let mut textures = Vec::new();
        let mut cache = Vec::new();
        if !self.is_f32() && !self.host.is_empty() {
            // Compute mips 1..N once on CPU in parallel and batch-upload without blocking or eager L0 upload.
            let first = self.host_reduced_source(level, true)?;
            let mut cur_w = first.width;
            let mut cur_h = first.height;
            let mut cur_mip = first.mip;
            let mut cur_px: Vec<[f32; 4]> = bytemuck::cast_slice::<u8, [f32; 4]>(&first.bytes).to_vec();
            let pack_f16 = |pixels: &[[f32; 4]]| -> Vec<u8> {
                let mut out = vec![0u8; pixels.len() * 8];
                let threads = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(8);
                if pixels.len() >= 16384 && threads > 1 {
                    let chunk_px = pixels.len().div_ceil(threads);
                    std::thread::scope(|s| {
                        for (src, dst) in pixels.chunks(chunk_px).zip(out.chunks_mut(chunk_px * 8)) {
                            s.spawn(move || {
                                for (px, slot) in src.iter().zip(dst.chunks_exact_mut(8)) {
                                    for (c, &v) in px.iter().enumerate() {
                                        let b = f16::from_f32(v.min(65504.0)).to_le_bytes();
                                        slot[c * 2] = b[0];
                                        slot[c * 2 + 1] = b[1];
                                    }
                                }
                            });
                        }
                    });
                } else {
                    for (px, slot) in pixels.iter().zip(out.chunks_exact_mut(8)) {
                        for (c, &v) in px.iter().enumerate() {
                            let b = f16::from_f32(v.min(65504.0)).to_le_bytes();
                            slot[c * 2] = b[0];
                            slot[c * 2 + 1] = b[1];
                        }
                    }
                }
                out
            };
            let should_defer_gpu_mips = pool.should_defer_preview_mips();
            let sync_each_mip = pool.is_pressure_or_export_active();
            let write_mip_striped = |tex: &mut PoolTexture, pool: &mut TexturePool, f16_bytes: &[u8], w: u32, h: u32| -> Result<()> {
                const STRIP_ROWS: u32 = 512;
                let row_bytes = w as usize * 8;
                let mut y = 0u32;
                while y < h {
                    let strip_h = STRIP_ROWS.min(h - y);
                    let start = y as usize * row_bytes;
                    let end = (y + strip_h) as usize * row_bytes;
                    let mut transfer = pool.reserve_transfer((end - start) as u64)?;
                    ctx.queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &tex.texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d { x: 0, y, z: 0 },
                            aspect: wgpu::TextureAspect::All,
                        },
                        &f16_bytes[start..end],
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(row_bytes as u32),
                            rows_per_image: Some(strip_h),
                        },
                        wgpu::Extent3d {
                            width: w,
                            height: strip_h,
                            depth_or_array_layers: 1,
                        },
                    );
                    let idx = ctx.queue.submit([]);
                    pool.confirm_upload(
                        std::slice::from_mut(tex),
                        std::slice::from_mut(&mut transfer),
                    );
                    if sync_each_mip {
                        ctx.device.poll(wgpu::Maintain::WaitForSubmissionIndex(idx));
                    }
                    drop(transfer);
                    y += strip_h;
                }
                Ok(())
            };
            let result = (|| {
                if !should_defer_gpu_mips {
                    let first_f16 = pack_f16(&cur_px);
                    let mut tex = pool.acquire(&ctx.device, TextureKey {
                        width: cur_w, height: cur_h, format: wgpu::TextureFormat::Rgba16Float,
                    })?;
                    let upload_res = write_mip_striped(&mut tex, pool, &first_f16, cur_w, cur_h);
                    textures.push(tex);
                    upload_res?;
                }
                cache.push(first);
                while !(cur_w == 1 && cur_h == 1) {
                    (cur_px, cur_w, cur_h) = downsample(&cur_px, cur_w, cur_h);
                    cur_mip += 1;
                    if !should_defer_gpu_mips {
                        let f16_bytes = pack_f16(&cur_px);
                        let mut tex = pool.acquire(&ctx.device, TextureKey {
                            width: cur_w, height: cur_h, format: wgpu::TextureFormat::Rgba16Float,
                        })?;
                        let upload_res = write_mip_striped(&mut tex, pool, &f16_bytes, cur_w, cur_h);
                        textures.push(tex);
                        upload_res?;
                    }
                    let f32_bytes: Vec<u8> = bytemuck::cast_slice::<[f32; 4], u8>(&cur_px).to_vec();
                    cache.push(SourceUpload {
                        bytes: f32_bytes.into(),
                        width: cur_w,
                        height: cur_h,
                        mip: cur_mip,
                        encoding: SourceEncoding::LinearSrgb,
                        format: wgpu::TextureFormat::Rgba32Float,
                    });
                }
                ctx.check()
            })();
            if let Err(error) = result.and_then(|_| ctx.check()) {
                for texture in textures { pool.discard(texture); }
                return Err(error);
            }
            self.mips = textures;
            self.linear_mips = cache;
            return Ok(());
        }
        let reducer = SourceGpuMips::new(ctx)?;
        let result = (|| {
            let mut mip = reducer.reduce(ctx, pool, &mut OriginalLinearReader::new(self), level, true)?;
            loop {
                textures.push(pool.acquire(&ctx.device, TextureKey { width: mip.width, height: mip.height,
                    format: wgpu::TextureFormat::Rgba16Float })?);
                reducer.upload_proxy(ctx, pool, textures.last_mut().unwrap(), &mip)?;
                cache.push(mip);
                let previous = cache.last().unwrap();
                if previous.width == 1 && previous.height == 1 { break; }
                let descriptor = SourceDescriptor { extent: RenderExtent { width: previous.width, height: previous.height },
                    identity: self.identity, encoding: SourceEncoding::LinearSrgb, element_type: ElementType::F32 };
                let mut reader = SliceSource::new(descriptor, &previous.bytes, previous.width as usize * 16)?;
                mip = reducer.reduce(ctx, pool, &mut reader, 1, true)?;
                mip.mip = previous.mip + 1;
            }
            ctx.check()
        })();
        ctx.queue.submit([]); ctx.device.poll(wgpu::Maintain::Wait);
        if let Err(error) = result.and_then(|_| ctx.check()) {
            for texture in textures { pool.discard(texture); }
            return Err(error);
        }
        self.mips = textures;
        self.linear_mips = cache;
        Ok(())
    }
}

struct SourceGpuMips { pipeline: wgpu::ComputePipeline }
impl SourceGpuMips {
    fn new(ctx: &GpuContext) -> Result<Self> {
        let pipeline = ctx.with_validation_scope("SourceMip", |device, _| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("S0 bounded SourceMip"),
                source: wgpu::ShaderSource::Wgsl(source_mip_shader_source().into()),
            });
            Ok(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("S0 SourceMip"),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: ctx.pipeline_cache(),
            }))
        })?;
        ctx.mark_pipeline_cache_dirty();
        Ok(Self { pipeline })
    }
    fn reduce(&self, ctx: &GpuContext, pool: &mut TexturePool, source: &mut dyn SourceReader, levels: u32, wide: bool) -> Result<SourceUpload> {
        let descriptor = source.descriptor(); descriptor.validate()?;
        ensure!(descriptor.encoding == SourceEncoding::LinearSrgb && descriptor.element_type == ElementType::F32
            && levels <= 10, "S0 SourceMip requires bounded linear F32 windows");
        let scale = 1 << levels;
        let (width, height) = (descriptor.extent.width.div_ceil(scale), descriptor.extent.height.div_ceil(scale));
        let edge = WINDOW_EDGE / scale;
        let bpp = if wide { 16 } else { 8 };
        // Trusted-length collection allocates the retained Arc directly, without a proxy-sized Vec clone.
        let mut bytes: Arc<[u8]> = std::iter::repeat_n(0, width as usize * height as usize * bpp).collect();
        let output = Arc::get_mut(&mut bytes).unwrap();
        for y in (0..height).step_by(edge as usize) {
            for x in (0..width).step_by(edge as usize) {
                ctx.check()?;
                ensure!(source.descriptor() == descriptor, "S0 source descriptor changed before gather");
                let window = SourceWindow { origin: [x * scale, y * scale], extent: RenderExtent {
                    width: ((width - x).min(edge) * scale).min(descriptor.extent.width - x * scale),
                    height: ((height - y).min(edge) * scale).min(descriptor.extent.height - y * scale),
                }};
                let mut input = vec![0; window.byte_len(descriptor)?];
                source.read_window(window, &mut input)?;
                ensure!(source.descriptor() == descriptor && input.chunks_exact(4).all(|v| f32::from_le_bytes(v.try_into().unwrap()).is_finite()),
                    "S0 source changed/nonfinite during gather");
                let mut textures = Vec::new();
                let result = (|| {
                    for level in 0..=levels {
                        textures.push(pool.acquire(&ctx.device, TextureKey { width: window.extent.width.div_ceil(1 << level),
                            height: window.extent.height.div_ceil(1 << level), format: wgpu::TextureFormat::Rgba32Float })?);
                    }
                    upload(ctx, pool, &mut textures[0], [0, 0], window.extent, 16, |mapped, pitch| {
                        for (src, dst) in input.chunks_exact(window.extent.width as usize * 16).zip(mapped.chunks_exact_mut(pitch)) {
                            dst[..src.len()].copy_from_slice(src);
                        }
                    })?;
                    let _uniforms = pool.reserve_external(u64::from(levels) * 32)?;
                    let mut encoder = ctx.device.create_command_encoder(&Default::default());
                    for level in 0..levels {
                        let (input, target) = (&textures[level as usize].texture, &textures[level as usize + 1].texture);
                        let words = [window.origin[0] >> (level + 1), window.origin[1] >> (level + 1),
                            window.origin[0] >> level, window.origin[1] >> level,
                            descriptor.extent.width.div_ceil(1 << level), descriptor.extent.height.div_ceil(1 << level),
                            target.width(), target.height()];
                        let uniform = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                            label: Some("S0 SourceMip global domain"), contents: bytemuck::cast_slice(&words), usage: wgpu::BufferUsages::UNIFORM,
                        });
                        let views = [input, target].map(|t| t.create_view(&Default::default()));
                        let bindings = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                            label: Some("S0 SourceMip window"), layout: &self.pipeline.get_bind_group_layout(0), entries: &[
                                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&views[0]) },
                                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&views[1]) },
                                wgpu::BindGroupEntry { binding: 2, resource: uniform.as_entire_binding() },
                            ],
                        });
                        let mut pass = encoder.begin_compute_pass(&Default::default());
                        pass.set_pipeline(&self.pipeline); pass.set_bind_group(0, &bindings, &[]);
                        pass.dispatch_workgroups(target.width().div_ceil(8), target.height().div_ceil(8), 1);
                    }
                    let target = &textures.last().unwrap().texture;
                    let mut staging = StagingRing::default();
                    let _readback = pool.reserve_transfer(staging.projected_bytes_for_format(target.width(), target.height(), target.format())?)?;
                    ctx.check()?;
                    let pixels = staging.read_texture(&ctx.device, &ctx.queue, encoder, target, target.width(), target.height());
                    staging.trim();
                    let pixels = pixels?;
                    ctx.check()?;
                    ensure!(source.descriptor() == descriptor, "S0 source descriptor changed after GPU reduction");
                    for (row, src) in pixels.chunks_exact(target.width() as usize * 16).enumerate() {
                        let offset = ((y as usize + row) * width as usize + x as usize) * bpp;
                        if wide { output[offset..offset + src.len()].copy_from_slice(src); }
                        else {
                            for (v, dst) in src.chunks_exact(4).zip(output[offset..offset + src.len() / 2].chunks_exact_mut(2)) {
                                dst.copy_from_slice(&f16::from_f32(f32::from_le_bytes(v.try_into().unwrap()).min(65504.0)).to_le_bytes());
                            }
                        }
                    }
                    Ok(())
                })();
                ctx.queue.submit([]); ctx.device.poll(wgpu::Maintain::Wait);
                for texture in textures { pool.discard(texture); }
                result?;
            }
        }
        Ok(SourceUpload { bytes, width, height, mip: levels, encoding: SourceEncoding::LinearSrgb,
            format: if wide { wgpu::TextureFormat::Rgba32Float } else { wgpu::TextureFormat::Rgba16Float } })
    }
    fn upload_proxy(&self, ctx: &GpuContext, pool: &mut TexturePool, texture: &mut PoolTexture, mip: &SourceUpload) -> Result<()> {
        for y in (0..mip.height).step_by(WINDOW_EDGE as usize) {
            for x in (0..mip.width).step_by(WINDOW_EDGE as usize) {
                let extent = RenderExtent { width: (mip.width - x).min(WINDOW_EDGE), height: (mip.height - y).min(WINDOW_EDGE) };
                upload(ctx, pool, texture, [x, y], extent, 8, |mapped, pitch| {
                    for (row, dst) in mapped.chunks_exact_mut(pitch).enumerate() {
                        let offset = ((y as usize + row) * mip.width as usize + x as usize) * 16;
                        for (value, out) in mip.bytes[offset..offset + extent.width as usize * 16].chunks_exact(4).zip(dst.chunks_exact_mut(2)) {
                            out.copy_from_slice(&f16::from_f32(f32::from_le_bytes(value.try_into().unwrap()).min(65504.0)).to_le_bytes());
                        }
                    }
                })?;
            }
        }
        Ok(())
    }
}

pub(super) fn narrow_upload(cached: SourceUpload) -> SourceUpload {
    SourceUpload {
        bytes: cached.bytes.chunks_exact(4).flat_map(|v|
            f16::from_f32(f32::from_le_bytes(v.try_into().unwrap()).min(65504.0)).to_le_bytes())
            .collect::<Vec<_>>().into(),
        format: wgpu::TextureFormat::Rgba16Float,
        ..cached
    }
}

fn upload(ctx: &GpuContext, pool: &mut TexturePool, texture: &mut PoolTexture, origin: [u32; 2], extent: RenderExtent,
    bpp: u32, fill: impl FnOnce(&mut [u8], usize)) -> Result<()> {
    ctx.check()?;
    let pitch = (extent.width * bpp).div_ceil(256) * 256;
    let size = u64::from(pitch) * u64::from(extent.height);
    let mut charge = pool.reserve_transfer(size)?;
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("S0 bounded source upload"), size, usage: wgpu::BufferUsages::COPY_SRC, mapped_at_creation: true,
    });
    ctx.check()?;
    fill(&mut staging.slice(..).get_mapped_range_mut(), pitch as usize);
    staging.unmap();
    let mut encoder = ctx.device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_texture(wgpu::TexelCopyBufferInfo { buffer: &staging,
        layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(pitch), rows_per_image: Some(extent.height) } },
        wgpu::TexelCopyTextureInfo { texture: &texture.texture, mip_level: 0, origin: wgpu::Origin3d { x: origin[0], y: origin[1], z: 0 }, aspect: wgpu::TextureAspect::All },
        wgpu::Extent3d { width: extent.width, height: extent.height, depth_or_array_layers: 1 });
    ctx.queue.submit([encoder.finish()]);
    pool.confirm_upload(std::slice::from_mut(texture), std::slice::from_mut(&mut charge));
    ctx.device.poll(wgpu::Maintain::Wait);
    staging.destroy(); ctx.check()
}
