use super::{CorrectionByteState, CorrectionInputs, CorrectionKey};
use anyhow::{ensure, Result};
pub(super) fn texture(
    device: &wgpu::Device,
    t: &wgpu::Texture,
    extent: [u32; 2],
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> Result<()> {
    ensure!(
        extent
            .iter()
            .all(|v| *v > 0 && *v <= device.limits().max_texture_dimension_2d)
            && t.width() == extent[0]
            && t.height() == extent[1]
            && t.depth_or_array_layers() == 1
            && t.dimension() == wgpu::TextureDimension::D2
            && t.sample_count() == 1
            && t.mip_level_count() == 1
            && t.format() == format
            && t.usage().contains(usage),
        "S3 correction texture extent/format/usage/device bounds mismatch"
    );
    ensure!(
        extent[0].div_ceil(8) <= device.limits().max_compute_workgroups_per_dimension
            && extent[1].div_ceil(8) <= device.limits().max_compute_workgroups_per_dimension,
        "S3 correction dispatch exceeds device bounds"
    );
    Ok(())
}
pub(super) fn linear<'a>(
    device: &wgpu::Device,
    input: &'a wgpu::Texture,
    output: &'a wgpu::Texture,
    i: &CorrectionInputs<'a>,
) -> Result<Vec<&'a wgpu::Texture>> {
    use wgpu::{TextureFormat as F, TextureUsages as U};
    let extent = [input.width(), input.height()];
    i.key.validate()?;
    ensure!(
        i.beauty.canvas == extent
            && i.key.canvas == extent
            && i.beauty.tile_origin == [0, 0]
            && i.beauty.mask_revision == i.key.mask_revision
            && i.beauty.geometry_revision == i.key.geometry_revision,
        "S3 correction stale geometry/mask/canvas or unsupported tiled ROI"
    );
    texture(
        device,
        input,
        extent,
        i.source_precision.format(),
        U::TEXTURE_BINDING,
    )?;
    ensure!(
        matches!(output.format(), F::Rgba16Float | F::Rgba32Float),
        "S3 correction output must be linear RGBA16/32Float"
    );
    texture(device, output, extent, output.format(), U::STORAGE_BINDING)?;
    let mask = i
        .beauty
        .face_mask
        .ok_or_else(|| anyhow::anyhow!("S3 correction missing real face/body/pouch mask"))?;
    let fields = i
        .beauty
        .source_fields
        .ok_or_else(|| anyhow::anyhow!("S3 correction missing normalized source coordinates"))?;
    texture(
        device,
        mask,
        [mask.width(), mask.height()],
        F::Rgba8Unorm,
        U::TEXTURE_BINDING,
    )?;
    ensure!(
        matches!(fields.format(), F::Rg32Float | F::Rgba32Float),
        "S3 correction source coordinates must retain RG32 precision"
    );
    texture(device, fields, extent, fields.format(), U::TEXTURE_BINDING)?;
    let mut external = vec![input, output, mask, fields];
    let protection = i.inpaint.ok_or_else(|| {
        anyhow::anyhow!(
            "S3 correction requires explicit inpaint occupancy, including an actual empty lookup"
        )
    })?;
    protection.key.require_key(i.key)?;
    texture(
        device,
        protection.occupancy,
        [protection.occupancy.width(), protection.occupancy.height()],
        F::Rgba8Uint,
        U::TEXTURE_BINDING,
    )?;
    external.push(protection.occupancy);
    ensure!(
        external.iter().filter(|t| **t == output).count() == 1,
        "S3 correction output aliases live source/mask/fields/lookup"
    );
    Ok(external)
}
pub(super) fn byte<'a>(
    device: &wgpu::Device,
    state: &CorrectionByteState<'a>,
    key: CorrectionKey,
    output: &'a wgpu::Texture,
) -> Result<Vec<&'a wgpu::Texture>> {
    use wgpu::{TextureFormat as F, TextureUsages as U};
    state.key.require_key(key)?;
    let mut external = vec![output];
    for t in [state.source, state.fine, state.coarse, state.masks] {
        texture(device, t, key.canvas, F::Rgba8Uint, U::TEXTURE_BINDING)?;
        ensure!(
            t != output && !external.contains(&t),
            "S3 correction byte attachment aliases live input/output"
        );
        external.push(t);
    }
    texture(device, output, key.canvas, F::Rgba8Uint, U::STORAGE_BINDING)?;
    Ok(external)
}
