use crate::GpuContext;
use anyhow::{ensure, Context, Result};

/// One caller-charged staging allocation reused for every tile and the ROI.
pub(crate) struct Readback(wgpu::Buffer);
impl Readback {
    pub fn new(ctx: &GpuContext, bytes: u64) -> Result<Self> {
        ensure!(
            bytes <= ctx.device.limits().max_buffer_size,
            "RAW staging exceeds device limit"
        );
        Ok(Self(ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("caller-reserved RAW owned staging"),
            size: bytes,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        })))
    }
    pub fn read(&self, ctx: &GpuContext, source: &wgpu::Buffer, bytes: u64) -> Result<Vec<f32>> {
        ensure!(
            bytes > 0 && bytes % 4 == 0 && bytes <= source.size() && bytes <= self.0.size(),
            "RAW readback length exceeds reserved buffers"
        );
        ctx.check()?;
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(source, 0, &self.0, 0, bytes);
        ctx.queue.submit([encoder.finish()]);
        let slice = self.0.slice(..bytes);
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        ctx.device.poll(wgpu::Maintain::Wait);
        rx.recv().context("RAW map callback lost")??;
        let values = {
            let mapped = slice.get_mapped_range();
            mapped
                .chunks_exact(4)
                .map(|b| f32::from_ne_bytes(b.try_into().unwrap()))
                .collect()
        };
        self.0.unmap();
        ctx.check()?;
        Ok(values)
    }
}
