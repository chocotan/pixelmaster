use crate::aux::local_controls::{upload_mask, MaskMetadata, PackedMask, UploadedMask};
use crate::{texture_pool::TexturePool, GpuContext};
use anyhow::{ensure, Result};
use std::sync::Arc;

pub(super) struct MaskSlot {
    pub metadata: MaskMetadata,
    pub host: Arc<[u8]>,
    pub gpu: Option<UploadedMask>,
}
impl Default for MaskSlot {
    fn default() -> Self {
        Self::fallback()
    }
}
impl MaskSlot {
    pub fn candidate(metadata: MaskMetadata, bytes: &[u8], custom: bool) -> Result<Self> {
        metadata.validate_bytes(bytes)?;
        ensure!(
            !custom || metadata.channels <= pm_render_contract::CUSTOM_MASK_SLOTS as u32,
            "custom bank requires 1..{} channels",
            pm_render_contract::CUSTOM_MASK_SLOTS
        );
        Ok(Self {
            metadata,
            host: Arc::from(bytes),
            gpu: None,
        })
    }
    pub fn fallback() -> Self {
        Self {
            metadata: MaskMetadata {
                width: 1,
                height: 1,
                channels: 20,
            },
            host: Arc::from([0u8; 20]),
            gpu: None,
        }
    }
    pub fn bytes(&self) -> u64 {
        self.gpu.as_ref().map_or(0, UploadedMask::allocated_bytes)
    }
    pub fn pending_bytes(&self) -> u64 {
        if self.gpu.is_none() { (self.host.len() as u64).div_ceil(4) * 4 } else { 0 }
    }
    pub fn upload_bytes(&self, ctx: &GpuContext) -> Result<u64> {
        let bytes = (self.host.len() as u64).div_ceil(4)*4;
        ensure!(
            bytes <= u64::from(ctx.device.limits().max_storage_buffer_binding_size)
                && bytes <= ctx.device.limits().max_buffer_size,
            "mask exceeds adapter storage capacity"
        );
        Ok(bytes)
    }
    pub fn packed(&self) -> PackedMask<'_> {
        self.gpu.as_ref().expect("resident sidecar").as_mask()
    }
    pub fn upload(&self, ctx: &GpuContext) -> Result<UploadedMask> {
        upload_mask(&ctx.device, self.metadata, &self.host, (self.host.len() as u64).div_ceil(4)*4)
    }
}

/// No cache owner changes until a validated host producer has been committed.
pub(super) fn reclaim_plan(
    pool: &TexturePool,
    cache: Option<&crate::graph::cache::NodeHashCache>,
    old_bytes: u64,
    new_bytes: u64,
) -> Result<u64> {
    let peak = old_bytes.checked_add(new_bytes)
        .ok_or_else(|| anyhow::anyhow!("sidecar peak overflow"))?;
    let deficit = pool.sidecar_deficit(peak);
    ensure!(
        deficit <= cache.map_or(0, |cache| cache.reclaimable_bytes()),
        "sidecar peak exceeds texture budget: {deficit} bytes cannot be reclaimed"
    );
    Ok(deficit)
}

pub(super) fn reclaim_committed(
    cache: Option<&mut crate::graph::cache::NodeHashCache>,
    pool: &mut TexturePool,
    bytes: u64,
) {
    if bytes == 0 { return; }
    let cache = cache.expect("reclaim plan requires a node cache");
    let before = pool.allocated_bytes();
    while before - pool.allocated_bytes() < bytes {
        assert!(cache.evict_oldest(&[], pool), "preflight counted these same owned nodes");
    }
}

/// Reserves coexisting old/new bytes; publishes nothing before both upload scopes succeed.
pub(super) fn upload_candidates(
    ctx: &GpuContext,
    pool: &mut TexturePool,
    old_bytes: u64,
    slots: &[&MaskSlot],
) -> Result<Vec<UploadedMask>> {
    ctx.check()?;
    let new_bytes = slots.iter().try_fold(0u64, |total, slot| {
        let bytes = slot.upload_bytes(ctx)?;
        total
            .checked_add(bytes)
            .ok_or_else(|| anyhow::anyhow!("sidecar byte count overflow"))
    })?;
    super::buffers::stage_upload(ctx, pool, old_bytes, new_bytes, "mask upload", || {
        slots.iter().map(|slot| slot.upload(ctx)).collect()
    })
}
