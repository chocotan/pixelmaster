//! Original S3 references from explicitly prepared canvas bytes, never a complete S3 pipeline.
mod compute;
pub(crate) mod gpu;
#[cfg(test)]
#[path = "../../../tests/portrait_checkpoint/gpu.rs"]
mod gpu_tests;
mod input;
mod plan;
mod shader;
mod spool;

use crate::{
    passes::portrait_beauty::surface_plan::SurfaceImage, texture_pool::TexturePool, GpuContext,
};
use anyhow::Result;
pub use input::{CheckpointEpoch, MaskCanvasSourceReader, PreparedCanvas};
pub use plan::{CheckpointLedger, CheckpointMemory, CheckpointPlan};
pub use shader::{actual_shader_source, shader_from_components};
pub use spool::ByteSpool;
use std::{
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OriginalReference {
    Fine,
    Coarse,
    Regional,
    Wide,
}
impl OriginalReference {
    fn image(self) -> SurfaceImage {
        match self {
            Self::Fine => SurfaceImage::Fine,
            Self::Coarse => SurfaceImage::Coarse,
            Self::Regional => SurfaceImage::Regional,
            Self::Wide => SurfaceImage::Wide,
        }
    }
}
#[derive(Clone, Debug, Default)]
pub struct CheckpointStats {
    pub stages: u32,
    pub tiles: u64,
    pub pixels_written: u64,
    pub pool_peak_bytes: u64,
    pub host_reserved_bytes: u64,
    pub spool_peak_bytes: u64,
}
/// A private, complete candidate. Caller keeps the publication lock while checking
/// epoch and replacing its accepted checkpoint; an error never touches that old value.
pub struct CheckpointCandidate {
    epoch: CheckpointEpoch,
    images: [Option<ByteSpool>; 8],
    stats: CheckpointStats,
    // Fields drop in declaration order: close owned backing FDs before release.
    reservation: Arc<Reservation>,
}
impl CheckpointCandidate {
    pub fn epoch(&self) -> &CheckpointEpoch {
        &self.epoch
    }
    pub fn stats(&self) -> &CheckpointStats {
        &self.stats
    }
    pub fn is_empty(&self) -> bool {
        self.images.iter().all(Option::is_none)
    }
    pub fn reference(&mut self, kind: OriginalReference) -> Option<&mut ByteSpool> {
        self.images[kind.image() as usize].as_mut()
    }
    pub fn accept<R>(
        self,
        ctx: &GpuContext,
        current: &CheckpointEpoch,
        publish_under_lock: impl FnOnce(Self) -> Result<R>,
    ) -> Result<R> {
        ctx.check()?;
        self.epoch.require(current)?;
        for image in self.images.iter().flatten() {
            image.check()?;
        }
        publish_under_lock(self)
    }
}
impl CheckpointPlan {
    /// Explicit caller directory. Linux uses anonymous backing with occupied-name
    /// guards; legacy Unix uses create_new files. `pool` is the caller's ONE
    /// pool, already accounting all residents including the previous accepted output.
    /// Host/disk peak reservations remain charged until the last owned spool is
    /// closed, including after accept. GPU pool reservations end with execution.
    pub fn run(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        input: &mut PreparedCanvas<'_>,
        directory: &Path,
        ledger: Arc<dyn CheckpointLedger>,
        mut guard: impl FnMut(&CheckpointEpoch) -> Result<()>,
    ) -> Result<CheckpointCandidate> {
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
            input,
            directory,
            &memory,
            reservation,
            &mut guard,
        )
    }
}
