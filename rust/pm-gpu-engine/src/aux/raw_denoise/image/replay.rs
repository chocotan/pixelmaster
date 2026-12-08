use super::super::{job::readback::Readback, RawDenoisePass, RawJobKey, RawResources};
use super::{
    compute::{check_original, guard, scoped},
    F32Spool, ImageEpoch, ImageLedger, RawImageCandidate, RawImagePlan, RawImageReplay,
};
use crate::{aux::ai_region::HostTensorBridge, export::SourceReader, GpuContext};
use anyhow::{ensure, Result};
use std::path::Path;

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
            let profile=scoped(ctx,||self.dcp().map(|p|crate::raw_publication::dcp::DcpPass::new(&ctx.device,&ctx.queue,p.clone())).transpose())?;
            let mut spool = F32Spool::create_with_disk(path, self.descriptor(), self.edge, disk)?;
            let key = RawJobKey {
                source_id: self.epoch.raw.source_id,
                source_revision: self.epoch.raw.revision,
                ai_revision: self.epoch.transaction.ai_revision,
            };
            for window in self.windows() {
                guard(ctx, bridge, &candidate.job, &self.epoch, &mut external)?;
                check_original(&self.epoch, original)?;
                let cleaned = read(&mut candidate.cleaned, window)?;
                guard(ctx, bridge, &candidate.job, &self.epoch, &mut external)?;
                let base = read(original, window)?;
                check_original(&self.epoch, original)?;
                guard(ctx, bridge, &candidate.job, &self.epoch, &mut external)?;
                let p = self.prepared(window)?;
                let r = p.resource_plan();
                let blended = scoped(ctx, || {
                    let mut resources = RawResources::new(&ctx.device, p.clone(), r.total_bytes)?;
                    let readback = Readback::new(ctx, r.readback_bytes)?;
                    resources.begin(&ctx.device, &ctx.queue, key)?;
                    guard(ctx, bridge, &candidate.job, &self.epoch, &mut external)?;
                    let output = pass.blend_profiled_cleaned(&ctx.device,&ctx.queue,&mut resources,key,
                        &cleaned,&base,amount,profile.as_ref())?;
                    let output = readback.read(ctx, output, r.blended_bytes)?;
                    guard(ctx, bridge, &candidate.job, &self.epoch, &mut external)?;
                    Ok(output)
                })?;
                guard(ctx, bridge, &candidate.job, &self.epoch, &mut external)?;
                spool.write_next(window, &blended)?;
                guard(ctx, bridge, &candidate.job, &self.epoch, &mut external)?;
            }
            spool.seal()?;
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
        result
    }
}
