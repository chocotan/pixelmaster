use super::super::{job::readback::Readback, RawDenoisePass, RawJobKey, RawResources};
use super::{
    compute::{check_original, guard, scoped},
    F32Spool, ImageEpoch, ImageLedger, RawImageCandidate, RawImagePlan, RawImageReplay,
};
use crate::{aux::ai_region::HostTensorBridge, export::SourceReader, GpuContext};
use anyhow::{ensure, Result};
use std::path::Path;
use pm_render_contract::raw_timing::{measure, RawPhase, RawTimer};

#[derive(Default)]
pub(crate) struct ReplayWorkspace(Option<(RawResources, Readback)>);
impl ReplayWorkspace {
    pub(crate) fn prepare(&mut self, ctx: &GpuContext, prepared: super::super::PreparedRaw,
        key: RawJobKey) -> Result<(&mut RawResources, &Readback)> {
        if self.0.as_ref().is_some_and(|(resources, _)| !resources.prepared().replay_compatible(&prepared)) {
            // Drop the previous window before reserving its replacement under the same ledger.
            self.0 = None;
        }
        if self.0.is_none() {
            let plan = prepared.resource_plan();
            self.0 = Some((RawResources::new(&ctx.device, prepared.clone(), plan.total_bytes)?,
                Readback::new(ctx, plan.readback_bytes)?));
        }
        let (resources, readback) = self.0.as_mut().unwrap();
        resources.retarget_replay(prepared)?;
        resources.begin(&ctx.device, &ctx.queue, key)?;
        Ok((resources, readback))
    }
}

fn read(reader: &mut dyn SourceReader, window: crate::export::SourceWindow) -> Result<Vec<f32>> {
    let count = window.byte_len(reader.descriptor())? / 4;
    let mut values = Vec::new();
    values.try_reserve_exact(count)?;
    values.resize(count, 0.0f32);
    reader.read_window(window, bytemuck::cast_slice_mut(&mut values))?;
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "RAW replay reader contains nonfinite values"
    );
    Ok(values)
}
impl RawImagePlan {
    /// No model execution. Replay reads amount-independent F32 cleaned pixels and
    /// the caller's original developed reader, then uses the existing GPU blend.
    /// Parent must acquire disk quota for the replay before this call, independently
    /// of ImageLedger, and retain it until the published/private spool is removed.
    pub fn replay(
        &self,
        candidate: &mut RawImageCandidate,
        ctx: &GpuContext,
        pass: &RawDenoisePass,
        bridge: &HostTensorBridge,
        original: &mut dyn SourceReader,
        amount: f32,
        path: &Path,
        ledger: &mut dyn ImageLedger,
        external: impl FnMut(&ImageEpoch) -> Result<()>,
    ) -> Result<RawImageReplay> {
        self.replay_with_disk(candidate,ctx,pass,bridge,original,amount,path,None,ledger,external)
    }
    pub fn replay_with_disk(
        &self,candidate:&mut RawImageCandidate,ctx:&GpuContext,pass:&RawDenoisePass,
        bridge:&HostTensorBridge,original:&mut dyn SourceReader,amount:f32,path:&Path,
        disk:Option<std::sync::Arc<dyn super::RawDiskLease>>,ledger:&mut dyn ImageLedger,
        mut external:impl FnMut(&ImageEpoch)->Result<()>,
    )->Result<RawImageReplay> {
        let timing = RawTimer::start(RawPhase::Replay);
        let memory = self.memory_plan()?;
        if let Err(error) = ledger.reserve(&memory) {
            let _ = bridge.discard_private(&candidate.job);
            candidate.lease.discard();
            return Err(error);
        }
        let result = (|| {
            ensure!(
                candidate.epoch == self.epoch
                    && amount.is_finite()
                    && (0.0..=1.0).contains(&amount),
                "RAW replay epoch/amount mismatch"
            );
            bridge.check_private_receipt(&candidate.job, &candidate.receipt)?;
            check_original(&self.epoch, original)?;
            guard(ctx, bridge, &candidate.job, &self.epoch, &mut external)?;
            let profile=scoped(ctx,||self.dcp().map(|p|measure(RawPhase::DcpPrepare, || crate::raw_publication::dcp::DcpPass::new_cached(&ctx.device,&ctx.queue,p.clone(),ctx.pipeline_cache()))).transpose())?;
            let mut spool = measure(RawPhase::ReplaySpoolWrite, ||
                F32Spool::create_with_disk(path, self.descriptor(), self.edge, disk))?;
            let key = RawJobKey {
                source_id: self.epoch.raw.source_id,
                source_revision: self.epoch.raw.revision,
                ai_revision: self.epoch.transaction.ai_revision,
            };
            let mut workspace = ReplayWorkspace::default();
            for window in self.windows() {
                guard(ctx, bridge, &candidate.job, &self.epoch, &mut external)?;
                check_original(&self.epoch, original)?;
                let cleaned = measure(RawPhase::SourceRead, || read(&mut candidate.cleaned, window))?;
                guard(ctx, bridge, &candidate.job, &self.epoch, &mut external)?;
                let base = measure(RawPhase::SourceRead, || read(original, window))?;
                check_original(&self.epoch, original)?;
                guard(ctx, bridge, &candidate.job, &self.epoch, &mut external)?;
                let p = self.prepared(window)?;
                let blended_bytes = p.resource_plan().blended_bytes;
                let blended = measure(RawPhase::BlendReadback, || scoped(ctx, || {
                    let (resources, readback) = workspace.prepare(ctx, p, key)?;
                    guard(ctx, bridge, &candidate.job, &self.epoch, &mut external)?;
                    let output = pass.blend_profiled_cleaned(&ctx.device,&ctx.queue,resources,key,
                        &cleaned,&base,amount,profile.as_ref())?;
                    let output = readback.read(ctx, output, blended_bytes)?;
                    guard(ctx, bridge, &candidate.job, &self.epoch, &mut external)?;
                    Ok(output)
                }))?;
                guard(ctx, bridge, &candidate.job, &self.epoch, &mut external)?;
                measure(RawPhase::ReplaySpoolWrite, || spool.write_next(window, &blended))?;
                guard(ctx, bridge, &candidate.job, &self.epoch, &mut external)?;
            }
            measure(RawPhase::ReplaySpoolWrite, || spool.seal())?;
            guard(ctx, bridge, &candidate.job, &self.epoch, &mut external)?;
            bridge.check_private_receipt(&candidate.job, &candidate.receipt)?;
            Ok(RawImageReplay {
                epoch: self.epoch.clone(),
                job: candidate.job.clone(),
                receipt: candidate.receipt.clone(),
                pixels: spool,
                amount,
                lease: candidate.lease.clone(),
            })
        })();
        ledger.release(&memory);
        if result.is_err() {
            let _ = bridge.discard_private(&candidate.job);
            candidate.lease.discard();
        }
        timing.finish(result.is_ok());
        result
    }
}
