//! Exact RGB atlas bytes, with no unused alpha: ten 64³ tables occupy 7.5 MiB.
use super::{LutId, LutRegistry};
use crate::{texture_pool::TexturePool, GpuContext};
use anyhow::{ensure, Result};
use wgpu::util::DeviceExt;
pub(super) struct PackedBank {
    ids: Vec<LutId>,
    pub buffer: wgpu::Buffer,
    pub touched: u64,
}
impl LutRegistry {
    /// Replaces the S6 makeup bank as one LRU asset. Borrow through queue
    /// submission: S4 nodes must be submitted/dropped before this mutable call.
    pub fn load_rgb_bank(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        ids: &[LutId],
    ) -> Result<&wgpu::Buffer> {
        ctx.check()?;
        ensure!(
            !ids.is_empty() && ids.len() <= 10,
            "packed LUT bank requires 1..10 unique RGB atlases"
        );
        let mut total = 0u64;
        for (i, id) in ids.iter().enumerate() {
            ensure!(
                id.is_makeup_atlas()
                    && !ids[..i].contains(id)
                    && id.metadata().edge == 64
                    && id.source().len() == 512 * 512 * 3,
                "packed LUT bank requires unique 64³ RGB makeup atlases"
            );
            total += id.source().len() as u64;
        }
        ensure!(
            total <= self.budget
                && total <= u64::from(ctx.device.limits().max_storage_buffer_binding_size),
            "packed LUT bank exceeds shared registry/adapter budget"
        );
        self.clock = self.clock.wrapping_add(1);
        if self.rgb_bank.as_ref().is_some_and(|bank| bank.ids == ids) {
            let bank = self.rgb_bank.as_mut().unwrap();
            bank.touched = self.clock;
            return Ok(&bank.buffer);
        }
        if let Some(old) = self.rgb_bank.take() {
            self.bytes -= old.buffer.size();
            old.buffer.destroy();
            self.reserve_total(pool,self.bytes)?;
        }
        self.reserve_new(pool, total)?;
        let bytes: Vec<u8> = ids
            .iter()
            .flat_map(|id| id.source().iter().copied())
            .collect();
        ctx.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let buffer = ctx
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("exact packed RGB LUT bank"),
                contents: &bytes,
                usage: wgpu::BufferUsages::STORAGE,
            });
        let validation = pollster::block_on(ctx.device.pop_error_scope());
        let allocation = pollster::block_on(ctx.device.pop_error_scope());
        if let Some(error) = validation.or(allocation) {
            buffer.destroy();
            self.reserve_total(pool,self.bytes)?;
            anyhow::bail!("packed LUT upload failed: {error}");
        }
        if let Err(error) = ctx.check() {
            buffer.destroy();
            self.reserve_total(pool,self.bytes)?;
            return Err(error);
        }
        self.bytes += buffer.size();
        self.rgb_bank = Some(PackedBank {
            ids: ids.to_vec(),
            buffer,
            touched: self.clock,
        });
        Ok(&self.rgb_bank.as_ref().unwrap().buffer)
    }
    pub fn rgb_bank(&self) -> Option<&wgpu::Buffer> {
        self.rgb_bank.as_ref().map(|bank| &bank.buffer)
    }
}
