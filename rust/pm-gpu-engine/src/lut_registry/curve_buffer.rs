//! Readonly numeric curve assets share the registry's ownership, LRU and 8 MiB cap.
use super::*;
use std::hash::{Hash, Hasher};
use wgpu::util::DeviceExt;

pub(super) struct CurveBuffer {
    pub buffer: wgpu::Buffer,
    pub touched: u64,
    fingerprint: u64,
}
impl LutRegistry {
    pub fn skin_curve_atlas(&self) -> Option<&wgpu::Buffer> {
        self.skin_curves.as_ref().map(|asset| &asset.buffer)
    }

    /// Immutable F32 storage: ei[257], ek[257], then 19x256 original U8 curve
    /// samples represented exactly as F32. Bytes belong to this registry's lease, not masks.
    pub fn load_skin_curve_atlas(&mut self, context: &GpuContext, pool: &mut TexturePool,
        values: &[f32]) -> Result<()> {
        context.check()?;
        ensure!(values.len() == 514+19*256 && values.iter().all(|v| v.is_finite() && (0.0..=255.0).contains(v))
            && values[..514].iter().all(|v| *v<=1.0), "invalid skin curve atlas layout or values");
        let mut hasher=std::collections::hash_map::DefaultHasher::new();
        bytemuck::cast_slice::<f32,u8>(values).hash(&mut hasher);
        let fingerprint=hasher.finish();
        self.clock=self.clock.wrapping_add(1);
        if let Some(asset)=&mut self.skin_curves {
            ensure!(asset.fingerprint==fingerprint,"immutable skin curve atlas identity changed");
            asset.touched=self.clock;
            return Ok(());
        }
        let bytes=std::mem::size_of_val(values) as u64;
        self.reserve_new(pool,bytes)?;
        context.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        context.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let buffer=context.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label:Some("immutable S4 numeric curves"),contents:bytemuck::cast_slice(values),usage:wgpu::BufferUsages::STORAGE,
        });
        context.queue.submit([]);
        context.device.poll(wgpu::Maintain::Wait);
        let validation=pollster::block_on(context.device.pop_error_scope());
        let memory=pollster::block_on(context.device.pop_error_scope());
        let result=context.check().and_then(|()| {
            ensure!(validation.is_none() && memory.is_none(),"curve upload failed: {validation:?} {memory:?}");
            Ok(())
        });
        if let Err(error)=result {
            buffer.destroy();self.reserve_total(pool,self.bytes)?;return Err(error);
        }
        self.bytes+=buffer.size();
        self.skin_curves=Some(CurveBuffer {buffer,touched:self.clock,fingerprint});
        Ok(())
    }
}
