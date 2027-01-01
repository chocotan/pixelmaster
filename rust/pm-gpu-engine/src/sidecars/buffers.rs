use crate::{texture_pool::TexturePool, GpuContext};
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;

/// Charge coexisting old and candidate bytes. The caller settles the replacement.
pub(super) fn upload(
    ctx: &GpuContext,
    pool: &mut TexturePool,
    old: u64,
    bytes: &[u8],
    label: &str,
) -> Result<wgpu::Buffer> {
    let size = (bytes.len() as u64).div_ceil(4) * 4;
    ensure!(
        size > 0
            && size <= ctx.device.limits().max_buffer_size
            && size <= u64::from(ctx.device.limits().max_storage_buffer_binding_size),
        "sidecar exceeds adapter buffer capacity"
    );
    stage_upload(ctx, pool, old, size, label, || {
        Ok(ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE,
            }))
    })
}

/// Flush every queued write even on an encoding error. Device validation and
/// cancellation must finish before a caller sees a publishable candidate.
pub(super) fn stage_upload<T>(
    ctx: &GpuContext,
    pool: &mut TexturePool,
    old: u64,
    size: u64,
    label: &str,
    create: impl FnOnce() -> Result<T>,
) -> Result<T> {
    ctx.check_cancellation()?;
    pool.reserve_sidecars(
        old.checked_add(size)
            .ok_or_else(|| anyhow::anyhow!("{label} peak overflow"))?,
    )?;
    let result = ctx.with_validation_and_oom_scope(label, |_, _| {
        let result = create();
        ctx.queue.submit([]);
        result
    });
    pool.confirm_allocations();
    let result = result.and_then(|candidate| {
        ctx.check_cancellation()?;
        Ok(candidate)
    });
    if result.is_err() {
        pool.reserve_sidecars(old)?;
    }
    result
}
