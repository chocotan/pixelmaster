use super::Reservation;
use crate::{export::portrait_checkpoint::{CheckpointLedger, CheckpointMemory},
    texture_pool::{PoolTexture, TextureKey, TexturePool, DEFAULT_TEXTURE_BUDGET}, GpuContext};
use anyhow::{ensure, Context, Result};
use std::sync::Arc;

/// Window ownership in the caller's ONE pool; errors discard only this window.
pub(super) fn with_textures<T>(ctx: &GpuContext, pool: &mut TexturePool, keys: &[TextureKey],
    run: impl FnOnce(&mut TexturePool, &[PoolTexture]) -> Result<T>) -> Result<T> {
    ctx.check()?;
    pool.trim(true);
    let mut textures = Vec::with_capacity(keys.len());
    let result = (|| {
        for &key in keys {
            let bpp = match key.format { wgpu::TextureFormat::Rgba32Float => 16, wgpu::TextureFormat::Rgba16Float => 8, _ => 4 };
            let req = u64::from(key.width) * u64::from(key.height) * bpp;
            let alloc = pool.allocated_bytes();
            ensure!(
                alloc.checked_add(req).is_some_and(|n| n <= DEFAULT_TEXTURE_BUDGET),
                "product window exceeds the ONE 384 MiB pool ({}, req={req}, tex={}x{}, keys={})",
                pool.debug_stats(), key.width, key.height, keys.len()
            );
            textures.push(pool.acquire(&ctx.device, key)?);
        }
        run(pool, &textures)
    })();
    // Failed encoders may still have uploaded. Never release a charge before queue completion.
    ctx.queue.submit([]); ctx.device.poll(wgpu::Maintain::Wait);
    pool.confirm_allocations();
    for texture in textures { pool.discard(texture); }
    result
}
pub struct WindowBytes { pub bytes: Vec<u8>, _host: Reservation }
impl WindowBytes {
    pub fn as_slice(&self) -> &[u8] { &self.bytes }
}
pub(super) fn upload(ctx: &GpuContext, pool: &mut TexturePool, texture: &wgpu::Texture,
    bytes: &[u8], bpp: u32, ledger: Arc<dyn CheckpointLedger>,
    guard: &mut dyn FnMut() -> Result<()>) -> Result<()> {
    let row = u64::from(texture.width()) * u64::from(bpp);
    let pitch = row.div_ceil(256) * 256;
    let size = pitch * u64::from(texture.height());
    ensure!(bytes.len() as u64 == row * u64::from(texture.height()), "upload window length differs");
    let _host = Reservation::new(ledger, CheckpointMemory { host_bytes: size, ..Default::default() })?;
    let _gpu = pool.reserve_external(size)?;
    guard()?; ctx.check()?;
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("product explicit window upload"), size, usage: wgpu::BufferUsages::COPY_SRC, mapped_at_creation: true,
    });
    {
        let mut mapped = staging.slice(..).get_mapped_range_mut();
        for (source, dest) in bytes.chunks_exact(row as usize).zip(mapped.chunks_exact_mut(pitch as usize)) {
            dest[..row as usize].copy_from_slice(source);
        }
    }
    staging.unmap();
    let result = (|| {
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_texture(wgpu::TexelCopyBufferInfo { buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(pitch as u32), rows_per_image: Some(texture.height()) } },
            texture.as_image_copy(), texture.size());
        guard()?; ctx.check()?;
        ctx.queue.submit([encoder.finish()]); ctx.device.poll(wgpu::Maintain::Wait);
        pool.confirm_allocations();
        ctx.check()?; guard()
    })();
    staging.destroy(); result
}
pub(super) fn readback(ctx: &GpuContext, pool: &mut TexturePool, texture: &wgpu::Texture,
    bpp: u32, ledger: Arc<dyn CheckpointLedger>, guard: &mut dyn FnMut() -> Result<()>) -> Result<WindowBytes> {
    let row = u64::from(texture.width()) * u64::from(bpp);
    let pitch = row.div_ceil(256) * 256;
    let size = pitch * u64::from(texture.height());
    let length = row * u64::from(texture.height());
    let host = Reservation::new(ledger, CheckpointMemory { host_bytes: size + length, ..Default::default() })?;
    let _gpu = pool.reserve_external(size)?;
    ctx.check()?; guard()?;
    let staging = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("product bounded readback"), size, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
    });
    let result = (|| {
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(pitch as u32), rows_per_image: Some(texture.height()) } }, texture.size());
        guard()?; ctx.queue.submit([encoder.finish()]);
        let (send, recv) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _ = send.send(r); });
        ctx.device.poll(wgpu::Maintain::Wait);
        pool.confirm_allocations();
        recv.recv().context("readback callback disconnected")??;
        ctx.check()?; guard()?;
        let mut bytes = Vec::new(); bytes.try_reserve_exact(length as usize)?;
        {
            let mapped = staging.slice(..).get_mapped_range();
            for source in mapped.chunks_exact(pitch as usize) { bytes.extend_from_slice(&source[..row as usize]); }
        }
        staging.unmap();
        Ok(WindowBytes { bytes, _host: host })
    })();
    staging.destroy(); result
}
