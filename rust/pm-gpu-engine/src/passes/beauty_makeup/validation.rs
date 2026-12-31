use super::{MakeupInputs, MakeupParams};
use crate::aux::local_controls::PackedMask;
use anyhow::{ensure, Result};
use pm_render_contract::semantics::{FACE_MASK_CHANNELS, SPARSE_CHANNELS};

fn mask(device: &wgpu::Device, value: PackedMask<'_>, semantic: bool) -> Result<()> {
    let meta = value.metadata;
    let kind_ok = if semantic { meta.is_semantic() } else { meta.channels == FACE_MASK_CHANNELS as u32 };
    ensure!(kind_ok && (1..=u64::from(u32::MAX)).contains(&value.byte_len), "S6 invalid mask kind or byte length");
    // Host validation owns the sparse directory. Its channel marker is not a stride.
    if meta.channels == SPARSE_CHANNELS {
        ensure!((1..=i32::MAX as u32).contains(&meta.width) && (1..=i32::MAX as u32).contains(&meta.height)
            && value.byte_len >= u64::from(meta.width) * u64::from(meta.height) + 16,
            "S6 invalid sparse semantic mask");
    } else {
        ensure!(value.byte_len == meta.byte_len()?, "S6 mask byte length differs from metadata");
    }
    let padded = value.byte_len.div_ceil(4) * 4;
    let limits = device.limits();
    ensure!(
        value.buffer.size() >= padded
            && value.buffer.usage().contains(wgpu::BufferUsages::STORAGE)
            && padded <= limits.max_buffer_size
            && padded <= u64::from(limits.max_storage_buffer_binding_size),
        "S6 invalid source mask buffer"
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
    mask(device, m.face, false)?;
    if let Some(semantics) = m.semantics {
        mask(device, semantics, true)?;
    } else {
        ensure!(!params.needs_semantics(), "active S6 requires a source semantic bank");
    }
    let limits = device.limits();
    let uniform = std::mem::size_of::<crate::uniforms::makeup::MakeupUniform>() as u64;
    let eyes = inputs.eye_highlight.map_or(16, |bank| {
        let m = if params.eye_bright > 0. { bank.masks().len() } else { 0 };
        let s = if params.silkworm > 0.1 {
            bank.silkworm_curves().len() * pm_render_contract::eye_highlight::SILKWORM_CURVE_BYTES
        } else {
            0
        };
        (m + s).max(16) as u64
    });
    ensure!(uniform <= u64::from(limits.max_uniform_buffer_binding_size)
        && eyes <= u64::from(limits.max_storage_buffer_binding_size)
        && uniform.max(eyes) <= limits.max_buffer_size, "S6 controls or eye bank exceed device limits");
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
