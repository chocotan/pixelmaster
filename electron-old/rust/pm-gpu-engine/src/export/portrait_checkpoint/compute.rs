use super::{
    gpu::WindowGpu, input::byte_len, plan::gather, ByteSpool, CheckpointCandidate, CheckpointEpoch,
    CheckpointMemory, CheckpointPlan, CheckpointStats, PreparedCanvas,
};
use crate::{
    passes::portrait_beauty::surface_plan::SurfaceImage, texture_pool::TexturePool, GpuContext,
};
use anyhow::{ensure, Result};
use std::path::Path;
fn check(
    ctx: &GpuContext,
    input: &PreparedCanvas<'_>,
    epoch: &CheckpointEpoch,
    external: &mut impl FnMut(&CheckpointEpoch) -> Result<()>,
) -> Result<()> {
    ctx.check()?;
    input.check(epoch)?;
    external(epoch)?;
    ctx.check()?;
    input.check(epoch)
}
impl CheckpointPlan {
    pub(super) fn run_reserved(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        input: &mut PreparedCanvas<'_>,
        directory: &Path,
        memory: &CheckpointMemory,
        reservation: std::sync::Arc<super::Reservation>,
        external: &mut impl FnMut(&CheckpointEpoch) -> Result<()>,
    ) -> Result<CheckpointCandidate> {
        check(ctx, input, &self.epoch, external)?;
        let base = pool.pipeline_asset_bytes();
        ensure!(
            pool.allocated_bytes()
                .checked_add(memory.buffer_bytes)
                .and_then(|v| v.checked_add(memory.texture_bytes))
                .is_some_and(|v| v <= crate::texture_pool::DEFAULT_TEXTURE_BUDGET),
            "checkpoint + caller residents exceed global 384 MiB"
        );
        pool.reserve_pipeline_assets(
            base.checked_add(memory.buffer_bytes)
                .ok_or_else(|| anyhow::anyhow!("checkpoint pool reservation overflow"))?,
        )?;
        let result = (|| {
            let mut candidate = CheckpointCandidate {
                epoch: self.epoch.clone(),
                images: std::array::from_fn(|_| None),
                reservation,
                stats: CheckpointStats {
                    host_reserved_bytes: memory.host_bytes,
                    spool_peak_bytes: memory.spool_bytes,
                    ..Default::default()
                },
            };
            if self.surface.is_identity() {
                return Ok(candidate);
            }
            ensure!(
                directory.is_dir(),
                "checkpoint spool directory must already exist"
            );
            let gpu = WindowGpu::new(ctx)?;
            for (index, stage) in self.stages().iter().enumerate() {
                check(ctx, input, &self.epoch, external)?;
                let out = stage
                    .output
                    .ok_or_else(|| anyhow::anyhow!("checkpoint stage missing output"))?;
                let mut spool = ByteSpool::create(
                    &directory.join(format!("original-stage-{index:02}.rgba8")),
                    self.descriptor(),
                    self.edge,
                    Some(candidate.reservation.clone()),
                )?;
                for core in self.windows() {
                    check(ctx, input, &self.epoch, external)?;
                    let window = self.input_window(stage, core)?;
                    let id = stage.source.unwrap_or(if stage.entry == "skin_reference" {
                        SurfaceImage::Coarse
                    } else {
                        SurfaceImage::Regional
                    });
                    let source = if id == SurfaceImage::Source {
                        gather(input.source, self.descriptor(), window)?
                    } else {
                        gather(
                            candidate.images[id as usize]
                                .as_mut()
                                .ok_or_else(|| anyhow::anyhow!("checkpoint input stage missing"))?,
                            self.descriptor(),
                            window,
                        )?
                    };
                    check(ctx, input, &self.epoch, external)?;
                    let masks = if matches!(stage.entry, "skin_reference" | "skin_wide") {
                        let mut bytes = vec![0; byte_len(window, self.epoch.descriptor(true))?];
                        input.masks.read(window, &mut bytes)?;
                        check(ctx, input, &self.epoch, external)?;
                        Some(bytes)
                    } else {
                        None
                    };
                    let bytes = gpu.render(
                        ctx,
                        pool,
                        stage,
                        self.epoch.key.canvas,
                        core,
                        window,
                        &source,
                        masks.as_deref(),
                        &mut || check(ctx, input, &self.epoch, external),
                    )?;
                    check(ctx, input, &self.epoch, external)?;
                    spool.write_next(core, &bytes)?;
                    check(ctx, input, &self.epoch, external)?;
                    candidate.stats.tiles += 1;
                    candidate.stats.pixels_written += core.extent.pixels();
                }
                check(ctx, input, &self.epoch, external)?;
                spool.seal()?;
                check(ctx, input, &self.epoch, external)?;
                candidate.images[out as usize] = Some(spool);
                for id in [SurfaceImage::TemporaryA, SurfaceImage::TemporaryB] {
                    if !self.needed_later(id, index) {
                        candidate.images[id as usize] = None;
                    }
                }
                candidate.stats.stages += 1;
            }
            for id in [
                SurfaceImage::Fine,
                SurfaceImage::Coarse,
                SurfaceImage::Regional,
                SurfaceImage::Wide,
            ] {
                ensure!(
                    candidate.images[id as usize].is_some(),
                    "incomplete checkpoint references"
                );
            }
            check(ctx, input, &self.epoch, external)?;
            candidate.stats.pool_peak_bytes = pool.peak_allocated_bytes();
            Ok(candidate)
        })();
        let release = pool.reserve_pipeline_assets(base);
        release?;
        result
    }
}
