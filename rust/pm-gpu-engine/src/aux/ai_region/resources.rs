use super::{uniform::Uniform, OwnedTensorBundle};
use anyhow::{ensure, Context, Result};
use pm_render_contract::{AiTransaction, TensorBundleDescriptor, TensorDirection};

#[derive(Clone, Debug)]
pub struct ResourcePlan {
    /// GPU allocations owned by this operation; borrowed source/model buffers are excluded.
    pub gpu_bytes: u64,
    pub staging_bytes: u64,
    /// Peak host output plus mapped-readback decoding copy; model allocations are excluded.
    pub host_bytes: u64,
    pub total_bytes: u64,
}
impl ResourcePlan {
    pub(super) fn new(data_bytes: u64, staging_bytes: u64, host_bytes: u64) -> Result<Self> {
        let gpu_bytes = data_bytes
            .checked_add(std::mem::size_of::<Uniform>() as u64)
            .context("AI GPU plan overflow")?;
        let total_bytes = gpu_bytes
            .checked_add(staging_bytes)
            .and_then(|n| n.checked_add(host_bytes))
            .context("AI plan overflow")?;
        Ok(Self {
            gpu_bytes,
            staging_bytes,
            host_bytes,
            total_bytes,
        })
    }
    pub(super) fn check(
        &self,
        device: &wgpu::Device,
        reservation: u64,
        buffers: &[u64],
    ) -> Result<()> {
        ensure!(
            reservation >= self.total_bytes,
            "AI caller reservation is insufficient"
        );
        ensure!(
            buffers.iter().all(|n| *n > 0
                && *n <= device.limits().max_buffer_size
                && *n <= u64::from(device.limits().max_storage_buffer_binding_size)),
            "AI buffers exceed device storage limits"
        );
        Ok(())
    }
}
/// Owned GPU tensor; readback yields an immutable Arc<[f32]> with existing descriptors.
pub struct GpuPreparedTensor {
    pub(super) transaction: AiTransaction,
    pub(super) descriptor: TensorBundleDescriptor,
    pub(super) buffer: wgpu::Buffer,
    pub(super) native_aot: bool,
}
impl GpuPreparedTensor {
    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buffer
    }
    pub fn descriptor(&self) -> &TensorBundleDescriptor {
        &self.descriptor
    }
    /// Development AOT oracle replay only; this cannot construct a production owned input.
    pub fn readback_aot_prototype(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        reserved_bytes: u64,
    ) -> Result<Vec<f32>> {
        ensure!(self.native_aot, "not an explicit AOT prototype plan");
        ensure!(
            reserved_bytes >= self.descriptor.byte_len * 2,
            "AI tensor readback/host reservation insufficient"
        );
        read_f32(device, queue, &self.buffer)
    }
    pub fn readback(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        reserved_bytes: u64,
    ) -> Result<OwnedTensorBundle> {
        ensure!(
            reserved_bytes >= self.descriptor.byte_len * 2,
            "AI tensor readback/host reservation insufficient"
        );
        let values = read_f32(device, queue, &self.buffer)?;
        OwnedTensorBundle::new(
            &self.transaction,
            TensorDirection::Input,
            self.descriptor.clone(),
            values.into(),
        )
    }
}
pub(super) fn storage(device: &wgpu::Device, bytes: u64, label: &'static str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}
pub(super) fn read_f32(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
) -> Result<Vec<f32>> {
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("caller-budgeted AI readback"),
        size: buffer.size(),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
    queue.submit([encoder.finish()]);
    let (tx, rx) = std::sync::mpsc::sync_channel(1);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
    device.poll(wgpu::Maintain::Wait);
    rx.recv().context("AI readback callback lost")??;
    let result = staging
        .slice(..)
        .get_mapped_range()
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    staging.unmap();
    Ok(result)
}
pub(super) fn read_u32(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
) -> Result<Vec<u32>> {
    Ok(read_f32(device, queue, buffer)?
        .into_iter()
        .map(f32::to_bits)
        .collect())
}
