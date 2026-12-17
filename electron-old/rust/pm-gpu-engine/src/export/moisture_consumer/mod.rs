//! Bounded complete native Moisture consumer, after the Task105 ORIGINAL pyramid.
//! CPU performs immutable window IO; all image arithmetic stays in production WGSL.
mod compute;
pub(crate) mod gpu;
mod input;
mod plan;
mod shader;
mod spool;
use crate::{
    export::{
        moisture_pyramid::{PyramidCandidate, PyramidLevel},
        portrait_checkpoint::{CheckpointLedger, CheckpointMemory},
        SourceWindow,
    },
    texture_pool::TexturePool,
    GpuContext,
};
use anyhow::{ensure, Result};
pub use input::{ConsumerEpoch, ConsumerInputs, MaskProjection, VerifiedReader};
pub use plan::{ConsumerPlan, ConsumerStage, PlaneFootprint};
pub use shader::{actual_shader_sources, shader_sources_from_components};
pub use spool::{PlaneDescriptor, PlaneKind, PlaneReader, WorkingReader};
use std::{
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ConsumerPoint {
    BeforeStage,
    BeforeGather,
    GpuProgress,
    AfterGpu,
    AfterSeal,
    BeforePublish,
}
#[derive(Clone, Copy, Debug)]
pub struct ConsumerEvent {
    pub ordinal: usize,
    pub entry: &'static str,
    pub point: ConsumerPoint,
    pub window: Option<SourceWindow>,
}
struct Reservation {
    ledger: Arc<dyn CheckpointLedger>,
    memory: CheckpointMemory,
    cleanup_failed: AtomicBool,
}
impl Drop for Reservation {
    fn drop(&mut self) {
        if !self.cleanup_failed.load(Ordering::Relaxed) {
            self.ledger.release(&self.memory);
        }
    }
}
#[derive(Clone, Debug, Default)]
pub struct ConsumerStats {
    pub stage_pixels: Vec<(usize, &'static str, u64)>,
    pub tiles: u64,
    pub pool_peak_bytes: u64,
    pub host_reserved_bytes: u64,
    pub spool_reserved_bytes: u64,
}
/// Complete private candidate. All spools (including Task105) remain leased until
/// the published reader is dropped. Legacy Unix unknown deletion retains disk charge.
pub struct ConsumerCandidate<'ctx> {
    epoch: ConsumerEpoch,
    device: &'ctx wgpu::Device,
    pyramid: PyramidCandidate,
    planes: Vec<Option<spool::PlaneSpool>>,
    output: Option<spool::PlaneSpool>,
    stats: ConsumerStats,
    reservation: Arc<Reservation>,
}
impl ConsumerCandidate<'_> {
    pub fn epoch(&self) -> &ConsumerEpoch {
        &self.epoch
    }
    pub fn stats(&self) -> &ConsumerStats {
        &self.stats
    }
    pub fn uses_ledger(&self, ledger: &Arc<dyn CheckpointLedger>) -> bool {
        Arc::ptr_eq(&self.reservation.ledger, ledger)
    }
    fn check(&mut self) -> Result<()> {
        self.epoch.pyramid.require(self.pyramid.epoch())?;
        for level in PyramidLevel::ALL {
            self.pyramid.level(level)?;
        }
        for image in self.planes.iter().flatten() {
            image.check()?;
        }
        self.output
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("incomplete moisture consumer"))?
            .check()
    }
    pub fn working(&mut self) -> Result<WorkingReader<'_>> {
        self.check()?;
        self.output.as_mut().unwrap().working(&self.epoch)
    }
    /// Readonly packed intermediate output for comparison, never writable feedback.
    pub fn plane(&mut self, image: usize) -> Result<PlaneReader<'_>> {
        self.check()?;
        Ok(self
            .planes
            .get_mut(image)
            .and_then(Option::as_mut)
            .ok_or_else(|| anyhow::anyhow!("not a materialized consumer plane"))?
            .reader())
    }
    /// Hold the caller publication lock through require/current source/rules8 checks
    /// and replacement. Failure never invokes publish or mutates the old accepted value.
    pub fn accept<R>(
        mut self,
        ctx: &GpuContext,
        current: &ConsumerEpoch,
        inputs: &ConsumerInputs<'_>,
        guard: impl FnOnce(&ConsumerEpoch, ConsumerEvent) -> Result<()>,
        publish_under_lock: impl FnOnce(Self) -> Result<R>,
    ) -> Result<R> {
        ctx.check()?;
        ensure!(
            std::ptr::eq(self.device, &ctx.device),
            "consumer candidate belongs to another device"
        );
        self.epoch.require(current)?;
        inputs.verify(&self.epoch)?;
        self.check()?;
        guard(
            &self.epoch,
            ConsumerEvent {
                ordinal: usize::MAX,
                entry: "publish",
                point: ConsumerPoint::BeforePublish,
                window: None,
            },
        )?;
        ctx.check()?;
        self.epoch.require(current)?;
        inputs.verify(&self.epoch)?;
        self.check()?;
        publish_under_lock(self)
    }
}
impl ConsumerPlan {
    /// Pass the caller's ONE pool and SAME Arc ledger used for Task105 and any old
    /// accepted consumers. The owned Task105 candidate is retained through publish.
    #[allow(clippy::too_many_arguments)]
    pub fn run<'ctx>(
        &self,
        ctx: &'ctx GpuContext,
        pool: &mut TexturePool,
        pyramid: PyramidCandidate,
        inputs: &mut ConsumerInputs<'_>,
        directory: &Path,
        ledger: Arc<dyn CheckpointLedger>,
        mut guard: impl FnMut(&ConsumerEpoch, ConsumerEvent) -> Result<()>,
    ) -> Result<ConsumerCandidate<'ctx>> {
        ensure!(
            pyramid.uses_ledger(&ledger),
            "moisture pyramid and consumer require the same Arc ledger"
        );
        inputs.verify(&self.epoch)?;
        ctx.check()?;
        let memory = self.memory_plan()?;
        ledger.reserve(&memory)?;
        let reservation = Arc::new(Reservation {
            ledger,
            memory,
            cleanup_failed: AtomicBool::new(false),
        });
        self.run_reserved(
            ctx,
            pool,
            pyramid,
            inputs,
            directory,
            reservation,
            &mut guard,
        )
    }
}
