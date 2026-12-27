use crate::{texture_pool::TexturePool, GpuContext};
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;
/// One transaction, including coexisting old/candidate bytes. Caller publishes then shrinks.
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
    pool.reserve_sidecars(
        old.checked_add(size)
            .ok_or_else(|| anyhow::anyhow!("sidecar peak overflow"))?,
    )?;
    ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
    let buffer = ctx.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytes,
        usage: wgpu::BufferUsages::STORAGE,
    });
    ctx.queue.submit([]);
    ctx.device.poll(wgpu::Maintain::Wait);
    pool.confirm_allocations();
    let validation = pollster::block_on(ctx.device.pop_error_scope());
    let memory = pollster::block_on(ctx.device.pop_error_scope());
    if validation.is_some() || memory.is_some() {
        drop(buffer);
        pool.reserve_sidecars(old)?;
        anyhow::bail!("sidecar upload failed: {validation:?} {memory:?}");
    }
    if let Err(error) = ctx.check() {
        drop(buffer);
        pool.reserve_sidecars(old)?;
        return Err(error);
    }
    Ok(buffer)
}
