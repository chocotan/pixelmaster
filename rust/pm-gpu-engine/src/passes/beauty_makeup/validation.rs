use super::{MakeupInputs, MakeupParams};
use crate::aux::local_controls::PackedMask;
use anyhow::{ensure, Result};
fn mask(device: &wgpu::Device, value: PackedMask<'_>, channels: u32) -> Result<()> {
    let expected = value.metadata.byte_len()?;
    let padded = value.metadata.packed_byte_len()?;
    ensure!(
        value.metadata.channels == channels
            && value.byte_len == expected
            && value.buffer.size() >= padded
            && value.buffer.usage().contains(wgpu::BufferUsages::STORAGE)
            && padded <= u64::from(device.limits().max_storage_buffer_binding_size),
        "S6 invalid interleaved U8 {channels}-channel source mask"
    );
    Ok(())
}
pub fn inputs(
    device: &wgpu::Device,
    params: &MakeupParams,
    inputs: MakeupInputs<'_>,
) -> Result<()> {
    let m = inputs.masks.ok_or_else(|| {
        anyhow::anyhow!("active S6 requires explicit source-space masks or verified empty coverage")
    })?;
    mask(device, m.face, 4)?;
    if params.needs_semantics() {
        mask(
            device,
            m.semantics.ok_or_else(|| {
                anyhow::anyhow!("active S6 requires four-person x17 semantic bank")
            })?,
            68,
        )?;
    }
    ensure!(
        inputs.geometry.is_some(),
        "active S6 requires S1 normalized source coordinates"
    );
    super::contour::validate(params, inputs.poses)?;
    Ok(())
}
pub fn image(
    texture: &wgpu::Texture,
    extent: [u32; 2],
    format: wgpu::TextureFormat,
    write: bool,
) -> Result<()> {
    let usage = if write {
        wgpu::TextureUsages::STORAGE_BINDING
    } else {
        wgpu::TextureUsages::TEXTURE_BINDING
    };
    ensure!(
        extent.iter().all(|v| *v > 0)
            && [texture.width(), texture.height()] == extent
            && texture.format() == format
            && texture.dimension() == wgpu::TextureDimension::D2
            && texture.depth_or_array_layers() == 1
            && texture.sample_count() == 1
            && texture.mip_level_count() == 1
            && texture.usage().contains(usage),
        "S6 invalid {format:?} texture boundary"
    );
    Ok(())
}
