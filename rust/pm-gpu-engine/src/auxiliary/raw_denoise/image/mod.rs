//! Bounded full-crop RAW computation. Results remain private until a parent-locked
//! receipt callback accepts them; this component does not install a SourcePyramid.
mod cache;
mod compute;
mod dcp;
mod plan;
mod replay;
pub(crate) use replay::ReplayWorkspace;
mod spool;
#[cfg(all(test, unix, not(target_os = "linux")))]
mod tests;
#[cfg(all(test, target_os = "linux"))]
#[path = "linux_tests.rs"]
mod tests;

use super::RawDenoisePass;
use crate::{
    aux::ai_region::{HostTensorBridge, OwnedModelExecutor, PrivateAiJob, PrivateBatchReceipt},
    export::SourceReader,
    GpuContext,
};
use anyhow::Result;
pub use cache::PredictionStats;
pub use plan::{ImageLedger, ImageMemoryPlan, RawImagePlan, RawPublicationKey};
use pm_render_contract::{AiTransaction, BayerMetadata, MappingDescriptor};
pub use spool::{F32Spool, RawDiskLease};
use std::{path::Path, sync::Arc};

pub(super) struct JobLease {
    token: PrivateAiJob,
    cleaned: Arc<spool::SpoolOwnership>,
}
impl JobLease {
    fn discard(&self) {
        self.token.invalidate();
        self.cleaned.discard();
    }
}
impl Drop for JobLease {
    fn drop(&mut self) {
        self.discard();
    }
}

/// Caller-pinned identity of the already-created session and its exact weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelIdentity {
    pub session: u64,
    pub weights_sha256: [u8; 32],
}

/// Immutable complete input keys passed at every external epoch guard.
#[derive(Clone, Debug, PartialEq)]
pub struct ImageEpoch {
    pub transaction: AiTransaction,
    pub raw: MappingDescriptor,
    pub metadata: BayerMetadata,
    pub model: ModelIdentity,
}

#[derive(Clone, Debug, Default)]
pub struct ImageStats {
    pub rois: u64,
    pub pixels_written: u64,
    pub predictions: PredictionStats,
    pub gpu_peak_bytes: u64,
    pub host_peak_reserved_bytes: u64,
    pub spool_peak_bytes: u64,
}

/// Complete, tight interleaved RGBA F32 cleaned crop, independent of amount.
/// Original U16, metadata and developedSourceReader stay caller-owned and unchanged.
/// Dropping a candidate discards its private spool; Linux bytes have no pathname.
pub struct RawImageCandidate {
    pub(super) epoch: ImageEpoch,
    pub(super) job: PrivateAiJob,
    pub(super) receipt: PrivateBatchReceipt,
    pub(super) cleaned: F32Spool,
    pub(super) stats: ImageStats,
    pub(super) lease: Arc<JobLease>,
}
impl RawImageCandidate {
    pub fn epoch(&self) -> &ImageEpoch {
        &self.epoch
    }
    pub fn cleaned(&mut self) -> &mut F32Spool {
        &mut self.cleaned
    }
    pub fn stats(&self) -> &ImageStats {
        &self.stats
    }
    pub fn receipt(&self) -> &PrivateBatchReceipt {
        &self.receipt
    }
}
impl RawImagePlan {
    /// `path` selects explicit caller storage and a collision guard, never implicit /tmp.
    /// Linux uses an anonymous inode in its parent; `path` does not address the bytes.
    /// `original` is the unchanged developed cropped source, including its stride handling.
    /// Guard releases parent locks before returning; final acceptance uses publish_private.
    /// Parent must acquire disk quota before run and retain it with the spools;
    /// ImageLedger covers transient GPU/host reservations, not retained disk files.
    pub fn run(
        &self,
        ctx: &GpuContext,
        pass: &RawDenoisePass,
        bridge: &HostTensorBridge,
        executor: &mut dyn OwnedModelExecutor,
        raw: &[u16],
        original: &mut dyn SourceReader,
        path: &Path,
        ledger: &mut dyn ImageLedger,
        guard: impl FnMut(&ImageEpoch) -> Result<()>,
    ) -> Result<RawImageCandidate> {
        self.run_with_disk(ctx,pass,bridge,executor,raw,original,path,None,ledger,guard)
    }
    /// The parent reserves disk BEFORE calling. Lease binds at exclusive open
    /// and remains owned by the last SpoolOwnership FD, including failed jobs.
    pub fn run_with_disk(
        &self,ctx:&GpuContext,pass:&RawDenoisePass,bridge:&HostTensorBridge,
        executor:&mut dyn OwnedModelExecutor,raw:&[u16],original:&mut dyn SourceReader,
        path:&Path,disk:Option<Arc<dyn RawDiskLease>>,ledger:&mut dyn ImageLedger,
        mut guard:impl FnMut(&ImageEpoch)->Result<()>,
    )->Result<RawImageCandidate> {
        let memory = self.memory_plan()?;
        ledger.reserve(&memory)?;
        let result =
            self.run_reserved(ctx, pass, bridge, executor, raw, original, path, disk, &mut guard);
        ledger.release(&memory);
        result
    }
}

/// A complete blended candidate, still private. Keep the parent publication lock
/// around `publish`; its callback must fail without changing old accepted data.
pub struct RawImageReplay {
    pub(super) epoch: ImageEpoch,
    pub(super) job: PrivateAiJob,
    pub(super) receipt: PrivateBatchReceipt,
    pub(super) pixels: F32Spool,
    pub(super) amount: f32,
    pub(super) lease: Arc<JobLease>,
}
impl RawImageReplay {
    pub fn amount(&self) -> f32 {
        self.amount
    }
    pub fn pixels(&mut self) -> &mut F32Spool {
        &mut self.pixels
    }
    pub fn publish<R>(
        self,
        ctx: &GpuContext,
        bridge: &HostTensorBridge,
        publish_under_parent_lock: impl FnOnce(&ImageEpoch, f32, F32Spool) -> Result<R>,
    ) -> Result<R> {
        let Self {
            epoch,
            job,
            receipt,
            pixels,
            lease,
            amount,
        } = self;
        let result = bridge.publish_private(&job, &receipt, || {
            ctx.check()?;
            publish_under_parent_lock(&epoch, amount, pixels)
        });
        if result.is_err() {
            lease.discard();
        }
        drop(lease);
        result
    }
}
