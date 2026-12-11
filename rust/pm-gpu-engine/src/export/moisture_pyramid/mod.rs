//! Bounded native ORIGINAL Moisture integer pyramid, levels 0..4 only.
//! Input is the PRE-MOISTURE working-byte checkpoint, never ORIGINAL Regional.
mod compute;
pub(crate) mod gpu;
mod input;
mod plan;
mod shader;
mod spool;
#[cfg(test)]
#[path = "../../../tests/moisture_pyramid/gpu.rs"]
mod tests;

use crate::{
    export::portrait_checkpoint::{CheckpointLedger, CheckpointMemory},
    texture_pool::TexturePool,
    GpuContext,
};
use anyhow::{ensure, Result};
pub use input::{PreMoistureWorking, PyramidEpoch};
pub use plan::{PyramidPlan, PyramidStage};
pub use shader::{actual_shader_source, shader_source_from_components};
pub use spool::{PackedDescriptor, PackedLevelReader};
use std::{
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PyramidLevel {
    Level0,
    Level1,
    Level2,
    Level3,
    Level4,
}
impl PyramidLevel {
    pub const ALL: [Self; 5] = [
        Self::Level0,
        Self::Level1,
        Self::Level2,
        Self::Level3,
        Self::Level4,
    ];
}
/// Exactly native pack(i16 Y, i16 U, i16 V): [Y | U<<16, V & 65535].
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct NativeYuv {
    words: [u32; 2],
}
unsafe impl bytemuck::Zeroable for NativeYuv {}
unsafe impl bytemuck::Pod for NativeYuv {}
impl NativeYuv {
    pub fn words(&self) -> &[u32; 2] {
        &self.words
    }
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
pub struct PyramidStats {
    pub stage_pixels: [u64; 5],
    pub tiles: u64,
    pub pool_peak_bytes: u64,
    pub host_reserved_bytes: u64,
    pub spool_reserved_bytes: u64,
}
/// Private complete candidate. Caller holds its publication lock across accept.
/// Backing FDs drop before the reservation; legacy Unix unknown cleanup retains charge.
pub struct PyramidCandidate {
    epoch: PyramidEpoch,
    levels: [Option<spool::PackedSpool>; 5],
    stats: PyramidStats,
    reservation: Arc<Reservation>,
}
impl PyramidCandidate {
    pub fn epoch(&self) -> &PyramidEpoch {
        &self.epoch
    }
    pub fn stats(&self) -> &PyramidStats {
        &self.stats
    }
    pub fn uses_ledger(&self, ledger: &Arc<dyn CheckpointLedger>) -> bool {
        Arc::ptr_eq(&self.reservation.ledger, ledger)
    }
    fn check(&self) -> Result<()> {
        ensure!(
            self.levels.iter().all(Option::is_some),
            "incomplete five-level pyramid"
        );
        for spool in self.levels.iter().flatten() {
            spool.check()?;
        }
        Ok(())
    }
    pub fn level(&mut self, level: PyramidLevel) -> Result<PackedLevelReader<'_>> {
        self.check()?;
        Ok(PackedLevelReader {
            spool: self.levels[level as usize].as_mut().unwrap(),
        })
    }
    /// Guard checks source, epoch, device and caller cancellation under the same
    /// publication lock. Failure never invokes publish or alters the old accepted value.
    pub fn accept<R>(
        self,
        ctx: &GpuContext,
        current: &PyramidEpoch,
        working: &PreMoistureWorking<'_>,
        guard: impl FnOnce(&PyramidEpoch) -> Result<()>,
        publish_under_lock: impl FnOnce(Self) -> Result<R>,
    ) -> Result<R> {
        ctx.check()?;
        self.epoch.require(current)?;
        working.check(&self.epoch)?;
        self.check()?;
        guard(&self.epoch)?;
        ctx.check()?;
        working.check(&self.epoch)?;
        self.check()?;
        publish_under_lock(self)
    }
}
impl PyramidPlan {
    /// Use the caller's ONE 384MiB pool and SAME Arc ledger as old accepted data.
    /// Peak HOST reservation and persistent DISK lease survive acceptance until
    /// every owned level is cleaned; GPU reservations end after flushed execution.
    pub fn run(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        working: &mut PreMoistureWorking<'_>,
        directory: &Path,
        ledger: Arc<dyn CheckpointLedger>,
        mut guard: impl FnMut(&PyramidEpoch) -> Result<()>,
    ) -> Result<PyramidCandidate> {
        let memory = self.memory_plan()?;
        ledger.reserve(&memory)?;
        let reservation = Arc::new(Reservation {
            ledger,
            memory: memory.clone(),
            cleanup_failed: AtomicBool::new(false),
        });
        self.run_reserved(
            ctx,
            pool,
            working,
            directory,
            memory,
            reservation,
            &mut guard,
        )
    }
}
