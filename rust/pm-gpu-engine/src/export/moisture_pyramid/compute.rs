use super::{
    gpu::{PyramidGpu, Upload},
    plan::GatherWindow,
    spool::{PackedDescriptor, PackedSpool},
    NativeYuv, PreMoistureWorking, PyramidCandidate, PyramidEpoch, PyramidLevel, PyramidPlan,
    PyramidStats, Reservation,
};
use crate::{
    export::{portrait_checkpoint::CheckpointMemory, SourceWindow},
    texture_pool::{TexturePool, DEFAULT_TEXTURE_BUDGET},
    GpuContext,
};
use anyhow::{ensure, Result};
use pm_render_contract::RenderExtent;
use std::{path::Path, sync::Arc};
fn check(
    ctx: &GpuContext,
    working: &PreMoistureWorking<'_>,
    epoch: &PyramidEpoch,
    guard: &mut impl FnMut(&PyramidEpoch) -> Result<()>,
) -> Result<()> {
    ctx.check()?;
    working.check(epoch)?;
    guard(epoch)?;
    ctx.check()?;
    working.check(epoch)
}
pub(super) fn gather_packed(
    spool: &mut PackedSpool,
    gather: GatherWindow,
) -> Result<Vec<NativeYuv>> {
    let mut words = vec![NativeYuv::default(); gather.pixels() as usize];
    let normal = gather.window.extent.pixels() as usize;
    spool.read(gather.window, &mut words[..normal])?;
    let strip_end = normal + gather.strip_height as usize;
    spool.read(
        SourceWindow {
            origin: [0, gather.strip_y],
            extent: RenderExtent {
                width: 1,
                height: gather.strip_height,
            },
        },
        &mut words[normal..strip_end],
    )?;
    let extent = spool.extent();
    spool.read(
        SourceWindow {
            origin: [extent.width - 1, extent.height - 1],
            extent: RenderExtent {
                width: 1,
                height: 1,
            },
        },
        &mut words[strip_end..],
    )?;
    Ok(words)
}
impl PyramidPlan {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_reserved(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        working: &mut PreMoistureWorking<'_>,
        directory: &Path,
        memory: CheckpointMemory,
        reservation: Arc<Reservation>,
        guard: &mut impl FnMut(&PyramidEpoch) -> Result<()>,
    ) -> Result<PyramidCandidate> {
        check(ctx, working, &self.epoch, guard)?;
        ensure!(
            cfg!(any(unix, target_os = "windows")) && cfg!(target_endian = "little"),
            "native packed spool requires verified little-endian private backing"
        );
        ensure!(directory.is_dir(), "pyramid private directory must exist");
        ensure!(
            pool.allocated_bytes()
                .checked_add(memory.buffer_bytes)
                .and_then(|n| n.checked_add(memory.texture_bytes))
                .is_some_and(|n| n <= DEFAULT_TEXTURE_BUDGET),
            "pyramid plus caller residents exceed 384MiB"
        );
        let base = pool.pipeline_asset_bytes();
        pool.reserve_pipeline_assets(
            base.checked_add(memory.buffer_bytes)
                .ok_or_else(|| anyhow::anyhow!("pyramid GPU reservation overflow"))?,
        )?;
        let result = (|| {
            let gpu = PyramidGpu::new(ctx)?;
            let mut candidate = PyramidCandidate {
                epoch: self.epoch.clone(),
                levels: std::array::from_fn(|_| None),
                stats: PyramidStats {
                    host_reserved_bytes: memory.host_bytes,
                    spool_reserved_bytes: memory.spool_bytes,
                    ..Default::default()
                },
                reservation,
            };
            for stage in self.stages {
                check(ctx, working, &self.epoch, guard)?;
                let lv = stage.level as usize;
                let mut spool = PackedSpool::create(
                    &directory.join(format!("moisture-level-{lv}.native2word")),
                    PackedDescriptor {
                        epoch: self.epoch.clone(),
                        level: stage.level,
                        extent: stage.extent,
                    },
                    self.edge,
                    candidate.reservation.clone(),
                )?;
                for core in self.windows(stage.level) {
                    check(ctx, working, &self.epoch, guard)?;
                    let input = if lv == 0 {
                        self.epoch.working_descriptor().extent
                    } else {
                        self.stages[lv - 1].extent
                    };
                    let gather = if lv == 0 {
                        GatherWindow {
                            window: self.build_window(core),
                            strip_y: 0,
                            strip_height: 0,
                        }
                    } else {
                        Self::down_window(input, core)
                    };
                    let (bytes, words) = if stage.level == PyramidLevel::Level0 {
                        (Some(working.gather(gather.window)?), None)
                    } else {
                        (
                            None,
                            Some(gather_packed(
                                candidate.levels[lv - 1].as_mut().ok_or_else(|| {
                                    anyhow::anyhow!("missing preceding packed level")
                                })?,
                                gather,
                            )?),
                        )
                    };
                    check(ctx, working, &self.epoch, guard)?;
                    let upload = if let Some(b) = &bytes {
                        Upload::Working(b)
                    } else {
                        Upload::Packed(words.as_ref().unwrap())
                    };
                    let out = gpu.render(
                        ctx,
                        pool,
                        stage,
                        self.epoch.prepared.key.canvas,
                        input,
                        core,
                        gather,
                        upload,
                        &mut || check(ctx, working, &self.epoch, guard),
                    )?;
                    check(ctx, working, &self.epoch, guard)?;
                    spool.write_next(core, &out)?;
                    check(ctx, working, &self.epoch, guard)?;
                    candidate.stats.tiles += 1;
                    candidate.stats.stage_pixels[lv] += core.extent.pixels();
                }
                check(ctx, working, &self.epoch, guard)?;
                spool.seal()?;
                check(ctx, working, &self.epoch, guard)?;
                candidate.levels[lv] = Some(spool);
            }
            candidate.check()?;
            check(ctx, working, &self.epoch, guard)?;
            candidate.stats.pool_peak_bytes = pool.peak_allocated_bytes();
            Ok(candidate)
        })();
        pool.reserve_pipeline_assets(base)?;
        result
    }
}
