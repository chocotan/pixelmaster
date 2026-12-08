use super::{gpu, ExportPoint, JobSnapshot, JobSnapshotCurrent, Reservation};
use crate::{export::{portrait_checkpoint::{CheckpointLedger, CheckpointMemory}, SourceDescriptor, SourceReader, SourceWindow},
    passes::s2_denoise_dehaze::{DenoiseDehazePass, GuideScratch, guide_scratch_extents},
    texture_pool::{ExternalReservation, TextureKey, TexturePool}, GpuContext};
use anyhow::{ensure, Result};
use pm_render_contract::{ElementType, RenderExtent, SourceEncoding};
use std::sync::Arc;

/// Actual FULL original-source guide. The output stays under the caller's pool reservation.
pub struct GlobalDetailGuide {
    texture: wgpu::Texture,
    pub source: SourceDescriptor,
    pub mip_level: u32,
    pub snapshot: JobSnapshot,
    _gpu: ExternalReservation,
    _ledger: Reservation,
}
impl GlobalDetailGuide { pub fn texture(&self) -> &wgpu::Texture { &self.texture } }
impl Drop for GlobalDetailGuide { fn drop(&mut self) { self.texture.destroy(); } }

#[allow(clippy::too_many_arguments)]
pub fn prepare_detail_guide(ctx: &GpuContext, pool: &mut TexturePool, pass: &DenoiseDehazePass,
    mip: &mut dyn SourceReader, full_source: RenderExtent, mip_level: u32,
    ledger: Arc<dyn CheckpointLedger>, snapshot: &JobSnapshot, current: &impl JobSnapshotCurrent) -> Result<GlobalDetailGuide> {
    let source = mip.descriptor(); source.validate()?;
    ensure!(mip_level < 32 && source.extent.width.max(source.extent.height) <= 512
        && source.extent == RenderExtent { width: full_source.width.div_ceil(1 << mip_level), height: full_source.height.div_ceil(1 << mip_level) }
        && (mip_level == 0 || full_source.width.div_ceil(1 << (mip_level - 1)).max(full_source.height.div_ceil(1 << (mip_level - 1))) > 512)
        && source.element_type == ElementType::F32 && source.encoding == SourceEncoding::LinearSrgb
        && source.identity == (snapshot.revisions.source_id, snapshot.revisions.source_revision), "guide must use the real first whole-source <=512 mip");
    let extents = guide_scratch_extents(source.extent.width, source.extent.height)?;
    let bytes = source.extent.pixels() * 16;
    let _gather = Reservation::new(ledger.clone(), CheckpointMemory { host_bytes: bytes, ..Default::default() })?;
    let mut input = vec![0; bytes as usize];
    current.check(snapshot, ExportPoint::BeforeGather)?;
    mip.read_window(SourceWindow { origin: [0, 0], extent: source.extent }, &mut input)?;
    ensure!(mip.descriptor() == source, "global guide mip changed during gather");
    current.check(snapshot, ExportPoint::AfterGather)?;
    let gpu_charge = pool.reserve_external(bytes)?;
    let ledger_charge = Reservation::new(ledger.clone(), CheckpointMemory { texture_bytes: bytes, ..Default::default() })?;
    let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("production immutable global DetailGuide"),
        size: wgpu::Extent3d { width: source.extent.width, height: source.extent.height, depth_or_array_layers: 1 },
        mip_level_count: 1, sample_count: 1, dimension: wgpu::TextureDimension::D2, format: wgpu::TextureFormat::Rgba32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let candidate = GlobalDetailGuide { texture, source, mip_level, snapshot: snapshot.clone(), _gpu: gpu_charge, _ledger: ledger_charge };
    let keys = std::iter::once((source.extent.width, source.extent.height)).chain(extents).map(|(width,height)| TextureKey {
        width, height, format: wgpu::TextureFormat::Rgba32Float,
    }).collect::<Vec<_>>();
    gpu::with_textures(ctx, pool, &keys, |pool, scratch| {
        gpu::upload(ctx, pool, &scratch[0].texture, &input, 16, ledger, &mut || current.check(snapshot, ExportPoint::BeforeUpload))?;
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        pass.encode_guide(&ctx.device, &mut encoder, &scratch[0].texture, candidate.texture(), &GuideScratch {
            horizontal_stats: &scratch[1].texture, coefficients: &scratch[2].texture, horizontal_coefficients: &scratch[3].texture,
        })?;
        current.check(snapshot, ExportPoint::BeforeSubmit)?; ctx.check()?;
        ctx.queue.submit([encoder.finish()]); ctx.device.poll(wgpu::Maintain::Wait); ctx.check()?;
        current.check(snapshot, ExportPoint::AfterGpu)
    })?;
    Ok(candidate)
}
#[derive(Clone, Debug)]
pub struct GlobalToneStatistics { pub source: SourceDescriptor, pub snapshot: JobSnapshot, pub ev: [f32; 3] }
/// Reuses the ORIGINAL SourceAnalysis producer; never measures a tile/warped/beautified canvas.
pub fn measure_tone_statistics(source: &mut dyn SourceReader, snapshot: &JobSnapshot,
    current: &impl JobSnapshotCurrent) -> Result<GlobalToneStatistics> {
    let descriptor = source.descriptor(); descriptor.validate()?;
    ensure!(descriptor.encoding == SourceEncoding::LinearSrgb && descriptor.element_type == ElementType::F32
        && descriptor.identity == (snapshot.revisions.source_id, snapshot.revisions.source_revision), "tone analysis requires actual original linear source");
    current.check(snapshot, ExportPoint::BeforeGather)?;
    let ev = crate::source_statistics::source_tone_statistics_reader(descriptor.extent.width, descriptor.extent.height, |x,y| {
        ensure!(source.descriptor() == descriptor, "source changed during full-canvas tone analysis");
        let mut bytes = [0;16]; source.read_window(SourceWindow { origin: [x,y], extent: RenderExtent { width:1, height:1 } }, &mut bytes)?;
        Ok(std::array::from_fn(|c| f32::from_le_bytes(bytes[c*4..c*4+4].try_into().unwrap())))
    })?;
    ensure!(source.descriptor() == descriptor, "source changed after global tone analysis");
    current.check(snapshot, ExportPoint::AfterGather)?;
    Ok(GlobalToneStatistics { source: descriptor, snapshot: snapshot.clone(), ev })
}
