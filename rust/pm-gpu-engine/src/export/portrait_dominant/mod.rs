//! Bounded Native 12x12 global target from ORIGINAL Regional and native masks only.
pub(crate) mod gpu;
mod input;
mod plan;
mod shader;
#[cfg(test)]
#[path = "../../../tests/portrait_dominant/gpu.rs"]
mod tests;

use crate::{
    export::portrait_checkpoint::{CheckpointEpoch, CheckpointLedger, CheckpointMemory},
    texture_pool::TexturePool,
    GpuContext,
};
use anyhow::{ensure, Result};
pub use input::DominantInputs;
pub use plan::DominantPlan;
pub use shader::{actual_shader_sources, actual_shader_sources_with_arithmetic, shader_sources_from_components, shader_sources_from_components_with_arithmetic};
use crate::passes::portrait_beauty::NativeArithmetic;
use std::sync::Arc;

struct Reservation {
    ledger: Arc<dyn CheckpointLedger>,
    memory: CheckpointMemory,
}
impl Drop for Reservation {
    fn drop(&mut self) {
        self.ledger.release(&self.memory);
    }
}
/// Native bank order: face RGB/confidence, then body RGB/confidence; 32 bytes.
#[repr(transparent)]
#[derive(Debug)]
pub struct DominantValue([f32; 8]);
impl DominantValue {
    pub fn values(&self) -> &[f32; 8] {
        &self.0
    }
    pub fn bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.0)
    }
}
pub struct DominantCandidate {
    epoch: CheckpointEpoch,
    arithmetic: NativeArithmetic,
    value: DominantValue,
    _reservation: Reservation,
}
impl DominantCandidate {
    pub fn epoch(&self) -> &CheckpointEpoch {
        &self.epoch
    }
    pub fn arithmetic(&self) -> NativeArithmetic {
        self.arithmetic
    }
    pub fn value(&self) -> &DominantValue {
        &self.value
    }
    pub fn accept<R>(
        self,
        ctx: &GpuContext,
        current: &CheckpointEpoch,
        publish_under_lock: impl FnOnce(Self) -> Result<R>,
    ) -> Result<R> {
        self.accept_with_arithmetic(ctx, current, NativeArithmetic::HostFma, publish_under_lock)
    }
    pub fn accept_with_arithmetic<R>(
        self,
        ctx: &GpuContext,
        current: &CheckpointEpoch,
        arithmetic: NativeArithmetic,
        publish_under_lock: impl FnOnce(Self) -> Result<R>,
    ) -> Result<R> {
        ctx.check()?;
        self.epoch.require(current)?;
        ensure!(self.arithmetic == arithmetic, "dominant arithmetic contract mismatch");
        publish_under_lock(self)
    }
}
impl DominantPlan {
    /// Same caller Arc ledger and ONE pool as the retained checkpoint/old target.
    /// Conservatively retain peak HOST payload until candidate/accepted drop;
    /// GPU reservations end at execution, and no textures escape this call.
    pub fn run(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        input: &mut DominantInputs<'_>,
        ledger: Arc<dyn CheckpointLedger>,
        mut guard: impl FnMut(&CheckpointEpoch) -> Result<()>,
    ) -> Result<DominantCandidate> {
        let memory = self.memory_plan();
        ledger.reserve(&memory)?;
        let reservation = Reservation {
            ledger,
            memory: memory.clone(),
        };
        let base = pool.pipeline_asset_bytes();
        ensure!(
            pool.allocated_bytes()
                .checked_add(memory.buffer_bytes + memory.texture_bytes)
                .is_some_and(|n| n <= crate::texture_pool::DEFAULT_TEXTURE_BUDGET),
            "dominant plus caller residents exceed global 384 MiB"
        );
        pool.reserve_pipeline_assets(
            base.checked_add(memory.buffer_bytes)
                .ok_or_else(|| anyhow::anyhow!("dominant reservation overflow"))?,
        )?;
        let result = (|| {
            input.check(&self.epoch)?;
            guard(&self.epoch)?;
            ctx.check()?;
            let gpu = gpu::DominantGpu::with_arithmetic(ctx, self.arithmetic)?;
            let mut check = || {
                ctx.check()?;
                guard(&self.epoch)
            };
            let points = gpu.coordinates(ctx, self.epoch.key.canvas, &mut check)?;
            input.check(&self.epoch)?;
            let (regional, masks) = input.gather(&self.epoch, &points, &mut check)?;
            let values = gpu.reduce(ctx, pool, &regional, &masks, &mut check)?;
            input.check(&self.epoch)?;
            check()?;
            ensure!(
                values.iter().all(|v| v.is_finite())
                    && [values[3], values[7]]
                        .iter()
                        .all(|v| (0. ..=1.).contains(v)),
                "nonfinite/invalid dominant F32 boundary"
            );
            Ok(DominantCandidate {
                epoch: self.epoch.clone(),
                arithmetic: self.arithmetic,
                value: DominantValue(values),
                _reservation: reservation,
            })
        })();
        pool.reserve_pipeline_assets(base)?;
        result
    }
}
