use super::super::{job::readback::Readback, RawDenoisePass, RawJobKey, RawResources};
use super::{
    cache::PredictionCache, F32Spool, ImageEpoch, ImageStats, RawImageCandidate, RawImagePlan,
};
use crate::{
    aux::ai_region::{
        HostTensorBridge, OwnedModelExecutor, OwnedPreparedAiInput, OwnedTensorBundle,
        PrivateAiJob, TensorValues,
    },
    export::SourceReader,
    GpuContext,
};
use anyhow::{ensure, Context, Result};
use pm_render_contract::{TensorDirection, TensorModel};
use pm_render_contract::raw_timing::{measure, RawPhase, RawTimer};
use std::path::Path;

pub(super) fn scoped<T>(ctx: &GpuContext, compute: impl FnOnce() -> Result<T>) -> Result<T> {
    ctx.check()?;
    ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let result = compute();
    ctx.device.poll(wgpu::Maintain::Wait);
    let validation = pollster::block_on(ctx.device.pop_error_scope());
    let oom = pollster::block_on(ctx.device.pop_error_scope());
    ensure!(
        validation.is_none() && oom.is_none(),
        "RAW image GPU failure: {validation:?} {oom:?}"
    );
    ctx.check()?;
    result
}
pub(super) fn guard(
    ctx: &GpuContext,
    bridge: &HostTensorBridge,
    job: &PrivateAiJob,
    epoch: &ImageEpoch,
    external: &mut impl FnMut(&ImageEpoch) -> Result<()>,
) -> Result<()> {
    ctx.check()?;
    bridge.check_private_job(job)?;
    external(epoch)?;
    bridge.check_private_job(job)?;
    ctx.check()
}
pub(super) fn check_original(epoch: &ImageEpoch, original: &dyn SourceReader) -> Result<()> {
    let d = original.descriptor();
    d.validate()?;
    ensure!(
        d.identity == (epoch.raw.source_id, epoch.raw.revision)
            && d.extent.width == epoch.metadata.crop[2]
            && d.extent.height == epoch.metadata.crop[3]
            && d.element_type == pm_render_contract::ElementType::F32
            && d.encoding == pm_render_contract::SourceEncoding::LinearSrgb,
        "original developed reader source/revision/crop/layout mismatch"
    );
    Ok(())
}
impl RawImagePlan {
    pub(super) fn run_reserved(
        &self,
        ctx: &GpuContext,
        pass: &RawDenoisePass,
        bridge: &HostTensorBridge,
        executor: &mut dyn OwnedModelExecutor,
        raw: &[u16],
        original: &mut dyn SourceReader,
        path: &Path,
        disk:Option<std::sync::Arc<dyn super::RawDiskLease>>,
        external: &mut impl FnMut(&ImageEpoch) -> Result<()>,
    ) -> Result<RawImageCandidate> {
        external(&self.epoch)?;
        check_original(&self.epoch, original)?;
        ensure!(
            raw.len() as u64 * 2 == self.epoch.raw.byte_len
                && executor.model() == TensorModel::RawNindBayer,
            "RAW image original length/model mismatch"
        );
        let job = bridge.begin_private_job(self.epoch.transaction.clone())?;
        let result = (|| {
            guard(ctx, bridge, &job, &self.epoch, external)?;
            let memory = self.memory_plan()?;
            let mut spool = measure(RawPhase::SpoolWrite, ||
                F32Spool::create_with_disk(path, self.descriptor(), self.edge, disk))?;
            let mut cache = PredictionCache::new(executor, &self.epoch, self.cache_bytes);
            let mut stats = ImageStats {
                gpu_peak_bytes: memory.gpu_bytes,
                host_peak_reserved_bytes: memory.host_bytes,
                spool_peak_bytes: memory.spool_bytes,
                ..Default::default()
            };
            let mut request = self.epoch.transaction.request_id;
            let mut receipt = None;
            let key = RawJobKey {
                source_id: self.epoch.raw.source_id,
                source_revision: self.epoch.raw.revision,
                ai_revision: self.epoch.transaction.ai_revision,
            };
            for window in self.windows() {
                guard(ctx, bridge, &job, &self.epoch, external)?;
                check_original(&self.epoch, original)?;
                let prepare_timing = RawTimer::start(RawPhase::WindowPrepare);
                let p = self.prepared(window)?;
                let r = p.resource_plan();
                let (mut resources, readback) = scoped(ctx, || {
                    let mut resources = RawResources::new(&ctx.device, p.clone(), r.total_bytes)?;
                    let readback = Readback::new(ctx, r.readback_bytes)?;
                    resources.begin(&ctx.device, &ctx.queue, key)?;
                    Ok((resources, readback))
                })?;
                prepare_timing.finish(true);
                guard(ctx, bridge, &job, &self.epoch, external)?;
                for tile in p.tile_indices() {
                    let t = self.transaction(&p, *tile, request)?;
                    request = request
                        .checked_add(1)
                        .context("RAW image request overflow")?;
                    let ticket = bridge.begin_private_ticket(&job, t.clone())?;
                    scoped(ctx, || {
                        guard(ctx, bridge, &job, &self.epoch, external)?;
                        measure(RawPhase::WindowPrepare, ||
                            pass.prepare(&ctx.device, &ctx.queue, &mut resources, key, *tile, raw))?;
                        let input = resources.model_input(key)?;
                        let values = measure(RawPhase::InputReadback, ||
                            readback.read(ctx, input.buffer, input.byte_len))?;
                        guard(ctx, bridge, &job, &self.epoch, external)?;
                        let bundle = OwnedTensorBundle::pack(
                            &t,
                            TensorDirection::Input,
                            vec![TensorValues {
                                slot: 0,
                                shape: input.shape.to_vec(),
                                values,
                            }],
                        )?;
                        let prediction = bridge.execute(
                            &ticket,
                            &mut cache,
                            OwnedPreparedAiInput {
                                transaction: t,
                                bundle,
                            },
                        )?;
                        guard(ctx, bridge, &job, &self.epoch, external)?;
                        let (shape, values) = prediction.nchw(0)?;
                        ensure!(
                            shape == [1, 3, 1024, 1024],
                            "RAW image prediction shape mismatch"
                        );
                        measure(RawPhase::OutputUpload, ||
                            pass.finish(&ctx.device, &ctx.queue, &mut resources, key, *tile, values))?;
                        Ok(())
                    })?;
                    guard(ctx, bridge, &job, &self.epoch, external)?;
                    receipt = Some(bridge.checkpoint_private(&job, &[ticket])?);
                }
                let cleaned = measure(RawPhase::Develop, || scoped(ctx, || {
                    guard(ctx, bridge, &job, &self.epoch, external)?;
                    pass.develop(&ctx.device, &ctx.queue, &mut resources, key)?;
                    let values = readback.read(ctx, resources.cleaned(key)?, r.cleaned_bytes)?;
                    guard(ctx, bridge, &job, &self.epoch, external)?;
                    Ok(values)
                }))?;
                guard(ctx, bridge, &job, &self.epoch, external)?;
                measure(RawPhase::SpoolWrite, || spool.write_next(window, &cleaned))?;
                guard(ctx, bridge, &job, &self.epoch, external)?;
                stats.rois += 1;
                stats.pixels_written += window.extent.pixels();
                // GPU work is drained before this ROI's buffers/reservation are reused.
            }
            measure(RawPhase::SpoolWrite, || spool.seal())?;
            guard(ctx, bridge, &job, &self.epoch, external)?;
            let receipt = receipt.context("RAW image missing checkpoints")?;
            bridge.check_private_receipt(&job, &receipt)?;
            stats.predictions = cache.stats.clone();
            let lease = std::sync::Arc::new(super::JobLease {
                token: job.clone(),
                cleaned: spool.ownership.clone(),
            });
            Ok(RawImageCandidate {
                epoch: self.epoch.clone(),
                job: job.clone(),
                receipt,
                cleaned: spool,
                stats,
                lease,
            })
        })();
        if result.is_err() {
            let _ = bridge.discard_private(&job);
        }
        result
    }
}
