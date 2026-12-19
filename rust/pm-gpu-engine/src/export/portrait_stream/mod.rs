//! Bounded execution of the production S3 byte DAG, with immutable window IO
//! and exact integer row accumulation at the HLF global reduction boundary.
mod compute;
mod hlf;
mod globals;
pub(crate) mod gpu;
mod input;
mod plan;
mod shader;
mod sparse;
mod spool;
#[cfg(test)]
#[path="../../../tests/portrait_stream/hlf_bounded.rs"]
mod hlf_bounded;
use crate::{
    export::{
        portrait_checkpoint::{CheckpointLedger, CheckpointMemory},
        SourceWindow,
    },
    texture_pool::TexturePool,
    GpuContext,
};
use anyhow::{ensure, Result};
pub(crate) use input::pack_taps;
pub use input::{SemanticDescriptor, SemanticReader, StreamEpoch, StreamInputs, StreamPins};
pub use plan::{PipelineReadout, PortraitStreamPlan};
pub use shader::{actual_shader_sources, shader_sources_from_components};
pub use spool::{OutputReader, PlaneDescriptor, PlaneKind};
use std::{
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

pub(super) struct Lease {
    ledger: Arc<dyn CheckpointLedger>,
    memory: CheckpointMemory,
    retain: AtomicBool,
}
impl Lease {
    fn new(ledger: Arc<dyn CheckpointLedger>, memory: CheckpointMemory) -> Result<Arc<Self>> {
        ledger.reserve(&memory)?;
        Ok(Arc::new(Self {
            ledger,
            memory,
            retain: AtomicBool::new(false),
        }))
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        if !self.retain.load(Ordering::Acquire) {
            self.ledger.release(&self.memory);
        }
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StreamPoint {
    BeforeStage,
    BeforeGather,
    GpuProgress,
    AfterGpu,
    AfterSeal,
    BeforePublish,
}
#[derive(Clone, Copy, Debug)]
pub struct StreamEvent<'a> {
    pub ordinal: usize,
    pub entry: &'static str,
    pub point: StreamPoint,
    pub window: Option<SourceWindow>,
    pub image: Option<usize>,
    pub bytes: Option<&'a [u8]>,
}
impl StreamEvent<'_> {
    pub(super) fn at(
        ordinal: usize,
        entry: &'static str,
        point: StreamPoint,
        window: Option<SourceWindow>,
    ) -> Self {
        Self {
            ordinal,
            entry,
            point,
            window,
            image: None,
            bytes: None,
        }
    }
}
#[derive(Clone, Debug, Default)]
pub struct StreamStats {
    pub stage_pixels: Vec<(usize, &'static str, u64)>,
    pub tiles: u64,
    pub pool_peak_bytes: u64,
    pub host_reserved_bytes: u64,
}
/// Private complete linear output. Failure paths cannot reach any Frame/Graph/cache mutation.
pub struct StreamCandidate<'ctx> {
    epoch: StreamEpoch,
    device: &'ctx wgpu::Device,
    output: spool::Spool,
    stats: StreamStats,
    host: Arc<Lease>,
}
impl StreamCandidate<'_> {
    pub fn epoch(&self) -> &StreamEpoch {
        &self.epoch
    }
    pub fn stats(&self) -> &StreamStats {
        &self.stats
    }
    pub fn uses_ledger(&self, ledger: &Arc<dyn CheckpointLedger>) -> bool {
        Arc::ptr_eq(&self.host.ledger, ledger)
    }
    pub fn output(&mut self) -> Result<OutputReader<'_>> {
        self.output.output(&self.epoch)
    }
    /// Caller holds its publication lock throughout all current guards and the one replacement.
    pub fn accept<R>(
        self,
        ctx: &GpuContext,
        current: &StreamEpoch,
        inputs: &StreamInputs<'_>,
        mut guard: impl FnMut(&StreamEpoch, StreamEvent<'_>) -> Result<()>,
        publish_under_lock: impl FnOnce(Self) -> Result<R>,
    ) -> Result<R> {
        ctx.check()?;
        ensure!(
            std::ptr::eq(&ctx.device, self.device),
            "stream candidate belongs to another device"
        );
        self.epoch.require(current)?;
        inputs.verify(&self.epoch)?;
        self.output.check()?;
        guard(
            &self.epoch,
            StreamEvent::at(usize::MAX, "publish", StreamPoint::BeforePublish, None),
        )?;
        ctx.check()?;
        self.epoch.require(current)?;
        inputs.verify(&self.epoch)?;
        self.output.check()?;
        publish_under_lock(self)
    }
}
impl PortraitStreamPlan {
    /// Caller passes ONE pool, the SAME Arc ledger as source/old accepted/global data,
    /// and an existing private spool directory. Guards include cancellation/current IO state.
    #[allow(clippy::too_many_arguments)]
    pub fn run<'ctx>(
        &self,
        ctx: &'ctx GpuContext,
        pool: &mut TexturePool,
        inputs: &mut StreamInputs<'_>,
        directory: &Path,
        ledger: Arc<dyn CheckpointLedger>,
        mut guard: impl FnMut(&StreamEpoch, StreamEvent<'_>) -> Result<()>,
    ) -> Result<StreamCandidate<'ctx>> {
        inputs.verify(&self.epoch)?;
        ctx.check()?;
        ensure!(
            directory.is_dir() && cfg!(target_endian = "little"),
            "stream requires existing private directory and little-endian native bytes"
        );
        let memory = self.memory_plan()?;
        let host = Lease::new(
            ledger.clone(),
            CheckpointMemory {
                host_bytes: memory.host_bytes,
                ..Default::default()
            },
        )?;
        let _gpu_ledger = Lease::new(
            ledger.clone(),
            CheckpointMemory {
                texture_bytes: memory.texture_bytes,
                buffer_bytes: memory.buffer_bytes,
                ..Default::default()
            },
        )?;
        pool.trim(true);
        ensure!(
            pool.allocated_bytes()
                .checked_add(memory.texture_bytes + memory.buffer_bytes)
                .is_some_and(|n| n <= crate::texture_pool::DEFAULT_TEXTURE_BUDGET),
            "stream and caller residents exceed global 384MiB"
        );
        let _buffers = pool.reserve_external(memory.buffer_bytes)?;
        let gpu = gpu::WindowGpu::new(ctx, self.has_hlf())?;
        self.execute(ctx, pool, inputs, directory, ledger, host, &gpu, &mut guard)
    }
}
