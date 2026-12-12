use super::{gpu, ExportPoint, JobSnapshot, JobSnapshotCurrent, RasterReader, Reservation, TypedRaster};
use crate::{export::{portrait_checkpoint::{CheckpointLedger, CheckpointMemory}, Halo,
    SourceDescriptor, SourceReader, SourceWindow, TilePlan}, passes::s0_source_pyramid::SourcePyramid,
    texture_pool::{TextureKey, TexturePool}, GpuContext};
use anyhow::{ensure, Result};
use pm_render_contract::{ElementType, RenderExtent, SourceEncoding};
use std::sync::Arc;
use wgpu::util::DeviceExt;

pub fn source_mip_shader_source() -> &'static str { include_str!("source_mip.wgsl") }

/// Read-only SourceBuild hook: same finite cleanup/gamma conversion as existing S0,
/// preserving the original resident F16 or F32 reader without a full F32 host clone.
pub struct OriginalLinearReader<'a> { source: &'a SourcePyramid, identity: (u64, u64, u64) }
impl<'a> OriginalLinearReader<'a> {
    pub fn new(source: &'a SourcePyramid) -> Self { Self { source, identity: source.content_identity() } }
}
impl SourceReader for OriginalLinearReader<'_> {
    fn descriptor(&self) -> SourceDescriptor { SourceDescriptor { extent: RenderExtent { width: self.source.width, height: self.source.height },
        identity: self.source.identity, encoding: SourceEncoding::LinearSrgb, element_type: ElementType::F32 } }
    fn read_window(&mut self, window: SourceWindow, destination: &mut [u8]) -> Result<()> {
        ensure!(self.identity == self.source.content_identity() && destination.len() == window.byte_len(self.descriptor())?,
            "original SourceBuild identity/layout changed");
        if let Some(shared) = self.source.reader_backing() {
            let mut reader = shared.lock().map_err(|_| anyhow::anyhow!("original F32 source reader poisoned"))?;
            let descriptor = reader.descriptor();
            ensure!(descriptor.extent == self.descriptor().extent && descriptor.element_type == ElementType::F32
                && descriptor.encoding == SourceEncoding::LinearSrgb, "original F32 reader backing differs");
            reader.read_window(window, destination)?;
            ensure!(reader.descriptor() == descriptor && destination.chunks_exact(4).all(|b| f32::from_le_bytes(b.try_into().unwrap()).is_finite()),
                "original F32 reader changed/nonfinite during gather");
            return Ok(());
        }
        let stride = window.extent.width as usize * 16;
        for (dy, row) in destination.chunks_exact_mut(stride).enumerate() {
            for (dx, pixel) in row.chunks_exact_mut(16).enumerate() {
                let rgba = self.source.try_pixel(window.origin[0] + dx as u32, window.origin[1] + dy as u32)?;
                ensure!(rgba.iter().all(|v| v.is_finite()), "nonfinite original SourceBuild window");
                for (value, bytes) in rgba.iter().zip(pixel.chunks_exact_mut(4)) { bytes.copy_from_slice(&value.to_le_bytes()); }
            }
        }
        ensure!(self.identity == self.source.content_identity(), "original source changed during gather"); Ok(())
    }
}
/// Core's narrow original producer: existing S0 linear decode and the original F16 storage boundary.
pub(crate) struct OriginalLinear16Reader<'a> {source:&'a SourcePyramid,identity:(u64,u64,u64)}
impl<'a> OriginalLinear16Reader<'a> {pub fn new(source:&'a SourcePyramid)->Self {Self {source,identity:source.content_identity()}}}
impl SourceReader for OriginalLinear16Reader<'_> {
    fn descriptor(&self)->SourceDescriptor {SourceDescriptor {extent:RenderExtent {width:self.source.width,height:self.source.height},identity:self.source.identity,encoding:SourceEncoding::LinearSrgb,element_type:ElementType::F16}}
    fn read_window(&mut self,w:SourceWindow,out:&mut[u8])->Result<()> {
        ensure!(!self.source.is_f32()&&self.source.content_identity()==self.identity&&out.len()==w.byte_len(self.descriptor())?,"narrow original source identity/layout differs");
        let expected_host_bytes = self.source.width as usize * self.source.height as usize * 8;
        ensure!(self.source.host.len() == expected_host_bytes, "narrow original source backing mismatch");
        let src_stride = self.source.width as usize * 8;
        let dst_stride = w.extent.width as usize * 8;
        let ox_bytes = w.origin[0] as usize * 8;
        let rgb_lut = crate::passes::s0_source_pyramid::f16_linear_u16_lut(self.source.encoding == SourceEncoding::GammaSrgb);
        let alpha_lut = crate::passes::s0_source_pyramid::f16_linear_u16_lut(false);
        let convert_rows = |y0: usize, dst: &mut [u8]| {
            for (dy, row) in dst.chunks_exact_mut(dst_stride).enumerate() {
                let src_start = (w.origin[1] as usize + y0 + dy) * src_stride + ox_bytes;
                let src_row = &self.source.host[src_start..src_start + dst_stride];
                for (src_px, dst_px) in src_row.chunks_exact(8).zip(row.chunks_exact_mut(8)) {
                    for c in 0..3 {
                        let i = c * 2;
                        let bits = rgb_lut[u16::from_le_bytes([src_px[i], src_px[i + 1]]) as usize];
                        dst_px[i..i + 2].copy_from_slice(&bits.to_le_bytes());
                    }
                    let a_bits = alpha_lut[u16::from_le_bytes([src_px[6], src_px[7]]) as usize];
                    dst_px[6..8].copy_from_slice(&a_bits.to_le_bytes());
                }
            }
        };
        if w.extent.pixels() >= 131_072 && w.extent.height >= 8 {
            let workers = std::thread::available_parallelism().map_or(1, usize::from).min(8);
            let rows_per_chunk = (w.extent.height as usize).div_ceil(workers).max(1);
            std::thread::scope(|scope| {
                for (ci, chunk) in out.chunks_mut(rows_per_chunk * dst_stride).enumerate() {
                    let y0 = ci * rows_per_chunk;
                    scope.spawn(move || convert_rows(y0, chunk));
                }
            });
        } else {
            convert_rows(0, out);
        }
        Ok(())
    }
}
/// Selected original-density mip and global guide mip. Level zero stays in the source reader.
pub struct SourceMipSet { pub selected: Option<RasterReader>, pub guide: RasterReader, pub guide_level: u32 }

pub struct SourceMipFactory { pipeline: wgpu::ComputePipeline }
impl SourceMipFactory {
    pub fn new(ctx: &GpuContext) -> Result<Self> {
        ctx.check()?;
        let pipeline = ctx.with_validation_scope("SourceMip", |device, _| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("product original SourceMip bounded addressing"),
                source: wgpu::ShaderSource::Wgsl(source_mip_shader_source().into()),
            });
            Ok(device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("product SourceMip"),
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
    /// Real GPU 2x2 reduction of the immutable whole mip, each upload/readback bounded.
    /// Source0 never becomes a GPU whole-frame texture. Odd ceil-half taps use global clamp.
    #[allow(clippy::too_many_arguments)]
    pub fn reduce(&self, ctx: &GpuContext, pool: &mut TexturePool, source: &mut dyn SourceReader,
        directory: &std::path::Path, edge: u32, ledger: Arc<dyn CheckpointLedger>,
        snapshot: &JobSnapshot, current: &impl JobSnapshotCurrent) -> Result<RasterReader> {
        let descriptor = source.descriptor(); descriptor.validate()?;
        ensure!(descriptor.encoding == SourceEncoding::LinearSrgb && descriptor.element_type == ElementType::F32
            && descriptor.identity == (snapshot.revisions.source_id, snapshot.revisions.source_revision), "SourceMip requires the actual original linear F32 producer");
        ensure!((1..=512).contains(&edge), "SourceMip output edge must be 1..512");
        let extent = RenderExtent::source(descriptor.extent.width.div_ceil(2), descriptor.extent.height.div_ceil(2))?;
        let output_descriptor = SourceDescriptor { extent, ..descriptor };
        let plan = TilePlan::new(extent, edge, Halo::new(0)?)?;
        let mut raster = TypedRaster::create(directory, output_descriptor, plan, ledger.clone())?;
        for tile in plan.tiles() {
            current.check(snapshot, ExportPoint::BeforeTile)?;
            ensure!(source.descriptor() == descriptor, "SourceMip source changed before gather");
            let origin = [tile.region.origin_x * 2, tile.region.origin_y * 2];
            let input_window = SourceWindow { origin, extent: RenderExtent {
                width: (tile.region.extent.width * 2).min(descriptor.extent.width - origin[0]),
                height: (tile.region.extent.height * 2).min(descriptor.extent.height - origin[1]),
            }};
            let input_bytes = input_window.byte_len(descriptor)?;
            let _gather = Reservation::new(ledger.clone(), CheckpointMemory { host_bytes: input_bytes as u64, ..Default::default() })?;
            let mut bytes = vec![0; input_bytes];
            current.check(snapshot, ExportPoint::BeforeGather)?;
            source.read_window(input_window, &mut bytes)?;
            ensure!(source.descriptor() == descriptor && bytes.chunks_exact(4).all(|v| f32::from_le_bytes(v.try_into().unwrap()).is_finite()),
                "SourceMip input changed/nonfinite");
            current.check(snapshot, ExportPoint::AfterGather)?;
            let keys = [input_window.extent, extent_for_tile(tile)].map(|e| TextureKey { width: e.width, height: e.height, format: wgpu::TextureFormat::Rgba32Float });
            gpu::with_textures(ctx, pool, &keys, |pool, textures| {
                gpu::upload(ctx, pool, &textures[0].texture, &bytes, 16, ledger.clone(), &mut || current.check(snapshot, ExportPoint::BeforeUpload))?;
                let _uniform_charge = pool.reserve_external(32)?;
                let words = [tile.region.origin_x, tile.region.origin_y, origin[0], origin[1],
                    descriptor.extent.width, descriptor.extent.height, tile.region.extent.width, tile.region.extent.height];
                let uniform = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("SourceMip F/C/O/W"), contents: bytemuck::cast_slice(&words), usage: wgpu::BufferUsages::UNIFORM,
                });
                let views = textures.iter().map(|t| t.texture.create_view(&Default::default())).collect::<Vec<_>>();
                let bindings = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("SourceMip window"), layout: &self.pipeline.get_bind_group_layout(0), entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&views[0]) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&views[1]) },
                    wgpu::BindGroupEntry { binding: 2, resource: uniform.as_entire_binding() },
                ]});
                let mut encoder = ctx.device.create_command_encoder(&Default::default());
                {
                    let mut pass = encoder.begin_compute_pass(&Default::default()); pass.set_pipeline(&self.pipeline); pass.set_bind_group(0, &bindings, &[]);
                    pass.dispatch_workgroups(tile.region.extent.width.div_ceil(8), tile.region.extent.height.div_ceil(8), 1);
                }
                current.check(snapshot, ExportPoint::BeforeSubmit)?; ctx.check()?;
                ensure!(source.descriptor() == descriptor, "SourceMip source changed before submit");
                ctx.queue.submit([encoder.finish()]); ctx.device.poll(wgpu::Maintain::Wait); ctx.check()?;
                let output = gpu::readback(ctx, pool, &textures[1].texture, 16, ledger.clone(), &mut || current.check(snapshot, ExportPoint::AfterGpu))?;
                raster.write_next(SourceWindow { origin: [tile.region.origin_x, tile.region.origin_y], extent: tile.region.extent }, &output.bytes)
            })?;
        }
        current.check(snapshot, ExportPoint::AfterGpu)?; raster.seal()
    }
    /// Generate each level once and unlink intermediate levels at their last use.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare(&self, ctx: &GpuContext, pool: &mut TexturePool, original: &mut dyn SourceReader,
        selected_level: u32, directory: &std::path::Path, edge: u32,
        ledger: Arc<dyn CheckpointLedger>, snapshot: &JobSnapshot, current: &impl JobSnapshotCurrent) -> Result<SourceMipSet> {
        let full = original.descriptor().extent;
        let mut guide_extent = full; let mut guide_level = 0;
        while guide_extent.width.max(guide_extent.height) > 512 {
            guide_extent = RenderExtent { width: guide_extent.width.div_ceil(2), height: guide_extent.height.div_ceil(2) }; guide_level += 1;
        }
        let max_level = u32::BITS - (full.width.max(full.height) - 1).leading_zeros();
        ensure!(selected_level <= max_level, "selected source mip outside whole pyramid");
        let mut previous: Option<RasterReader> = None; let mut selected = None; let mut guide = None;
        for level in 1..=selected_level.max(guide_level) {
            let input: &mut dyn SourceReader = match previous.as_mut() { Some(r) => r, None => original };
            let result = self.reduce(ctx, pool, input, directory, edge, ledger.clone(), snapshot, current)?;
            if level == selected_level { selected = Some(result.clone()); }
            if level == guide_level { guide = Some(result.clone()); }
            previous = Some(result);
        }
        // A small source still needs a typed ORIGINAL guide, without averaging it down.
        if guide_level == 0 { guide = Some(copy_original(original, directory, edge, ledger, snapshot, current)?); }
        Ok(SourceMipSet { selected, guide: guide.expect("guide level generated"), guide_level })
    }
}
fn extent_for_tile(tile: crate::export::Tile) -> RenderExtent { tile.region.extent }
fn copy_original(source: &mut dyn SourceReader, directory: &std::path::Path, edge: u32,
    ledger: Arc<dyn CheckpointLedger>, snapshot: &JobSnapshot, current: &impl JobSnapshotCurrent) -> Result<RasterReader> {
    let d = source.descriptor(); let plan = TilePlan::new(d.extent, edge, Halo::new(0)?)?;
    let mut raster = TypedRaster::create(directory, d, plan, ledger.clone())?;
    for tile in plan.tiles() {
        let window = SourceWindow { origin: [tile.region.origin_x, tile.region.origin_y], extent: tile.region.extent };
        let _host = Reservation::new(ledger.clone(), CheckpointMemory { host_bytes: window.byte_len(d)? as u64, ..Default::default() })?;
        current.check(snapshot, ExportPoint::BeforeGather)?;
        let mut bytes = vec![0; window.byte_len(d)?]; source.read_window(window, &mut bytes)?;
        ensure!(source.descriptor() == d, "guide source changed during gather");
        current.check(snapshot, ExportPoint::AfterGather)?; raster.write_next(window, &bytes)?;
    }
    raster.seal()
}
