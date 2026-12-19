use super::{SkinMasks, SkinToneInputs};
use crate::aux::local_controls::PackedMask;
use anyhow::{ensure, Result};

pub fn mask(device: &wgpu::Device, value: PackedMask<'_>, channels: u32) -> Result<()> {
    let padded = value.byte_len.div_ceil(4)*4;
    ensure!(
        (value.metadata.channels == channels || (channels == 68 && value.metadata.is_semantic()))
            && value.metadata.valid_length(value.byte_len)
            && value.buffer.size() >= padded
            && value.buffer.usage().contains(wgpu::BufferUsages::STORAGE)
            && padded <= u64::from(device.limits().max_storage_buffer_binding_size),
        "S4 requires a valid interleaved U8 {channels}-channel source-mask buffer"
    );
    Ok(())
}

pub fn inputs(device: &wgpu::Device, values: SkinToneInputs<'_>) -> Result<()> {
    let SkinMasks {
        face, semantics, ..
    } = values
        .masks
        .ok_or_else(|| anyhow::anyhow!("active S4 requires source-space portrait masks"))?;
    mask(device, face, 4)?;
    if let Some(local) = semantics {
        mask(device, local, 68)?;
    }
    ensure!(
        values.geometry.is_some(),
        "active S4 requires S1 normalized full-source coordinates"
    );
    Ok(())
}

pub fn image(
    texture: &wgpu::Texture,
    extent: [u32; 2],
    output: bool,
    format: wgpu::TextureFormat,
) -> Result<()> {
    let usage = if output {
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
        "S4 requires single-mip {extent:?} 2D {format:?} textures with {usage:?}"
    );
    Ok(())
}
