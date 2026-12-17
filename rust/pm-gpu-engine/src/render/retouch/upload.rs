use crate::passes::retouch_composite::resize::RetouchRgba8ResizePass;
use crate::passes::retouch_composite::{
    GpuRetouchKeepTexture, GpuRetouchOp, RetouchCompositePass, RetouchKeepTexturePass,
    RetouchRgba8Pass, TransferL3Pass,
};
use crate::staging_ring::StagingRing;
use crate::texture_pool::{PoolTexture, TextureKey, TexturePool};
use crate::GpuContext;
use anyhow::{anyhow, ensure, Result};
use half::f16;

pub(crate) struct RetouchSequenceRuntime {
    pub(super) composite: RetouchCompositePass,
    pub(super) keep_texture: RetouchKeepTexturePass,
    pub(super) transfer_l3: TransferL3Pass,
    pub(super) rgba8: RetouchRgba8Pass,
    pub(super) resize: RetouchRgba8ResizePass,
}

impl RetouchSequenceRuntime {
    pub(crate) fn ensure_initialized<'a>(
        slot: &'a mut Option<Self>,
        ctx: &GpuContext,
        pool: &mut TexturePool,
    ) -> Result<&'a Self> {
        if slot.is_none() {
            let delta = RetouchCompositePass::IMMUTABLE_ASSET_BYTES
                + RetouchKeepTexturePass::IMMUTABLE_ASSET_BYTES;
            pool.reserve_pipeline_asset_delta(delta)?;
            let cache = ctx.pipeline_cache();
            let fmt = wgpu::TextureFormat::Rgba32Float;
            let built = ctx.with_validation_scope("RetouchSequenceRuntime", |device, _| {
                Ok(Self {
                    composite: RetouchCompositePass::with_format_cached(device, fmt, cache)?,
                    keep_texture: RetouchKeepTexturePass::with_format_cached(device, fmt, cache)?,
                    transfer_l3: TransferL3Pass::with_format_cached(device, fmt, cache)?,
                    rgba8: RetouchRgba8Pass::with_format_cached(device, fmt, cache)?,
                    resize: RetouchRgba8ResizePass::new(device, cache)?,
                })
            });
            match built {
                Ok(runtime) => {
                    ctx.mark_pipeline_cache_dirty();
                    *slot = Some(runtime);
                }
                Err(error) => {
                    pool.rollback_pipeline_asset_delta(delta);
                    return Err(error);
                }
            }
        }
        Ok(slot.as_ref().unwrap())
    }
}

pub(super) enum SequenceOutputMode<'a> {
    L3 {
        l3_rgba8: &'a [u8],
        l3_extent: [u32; 2],
        l2_offset: [u32; 2],
        clean_neighborhood: bool,
    },
    Crop {
        rect: [u32; 4],
    },
}

pub(super) fn validate_rgba8_sequence_inputs<'a>(
    base_extent: [u32; 2],
    base_rgba8: &[u8],
    l3_live: Option<(&'a [u8], [u32; 2], [u32; 2], bool)>,
    crop_rect_when_no_l3: [u32; 4],
) -> Result<([u32; 2], SequenceOutputMode<'a>)> {
    let [base_w, base_h] = base_extent;
    ensure!(
        base_w > 0 && base_h > 0,
        "composite_retouch_sequence_rgba8: empty base extent"
    );
    let base_len = usize::try_from(base_w)?
        .checked_mul(usize::try_from(base_h)?)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| anyhow!("composite_retouch_sequence_rgba8: base extent overflow"))?;
    ensure!(
        base_rgba8.len() == base_len,
        "composite_retouch_sequence_rgba8: base_rgba8 length {} != expected {base_len}",
        base_rgba8.len()
    );

    if let Some((l3_rgba8, l3_extent, l2_offset, clean_neighborhood)) = l3_live {
        let [l3_w, l3_h] = l3_extent;
        ensure!(
            l3_w > 0 && l3_h > 0,
            "composite_retouch_sequence_rgba8: empty l3 extent"
        );
        let l3_len = usize::try_from(l3_w)?
            .checked_mul(usize::try_from(l3_h)?)
            .and_then(|px| px.checked_mul(4))
            .ok_or_else(|| anyhow!("composite_retouch_sequence_rgba8: l3 extent overflow"))?;
        ensure!(
            l3_rgba8.len() == l3_len,
            "composite_retouch_sequence_rgba8: l3_rgba8 length {} != expected {l3_len}",
            l3_rgba8.len()
        );
        ensure!(
            l2_offset[0].checked_add(l3_w).is_some_and(|r| r <= base_w)
                && l2_offset[1].checked_add(l3_h).is_some_and(|b| b <= base_h),
            "composite_retouch_sequence_rgba8: l3 region exceeds base extent"
        );
        Ok((
            l3_extent,
            SequenceOutputMode::L3 {
                l3_rgba8,
                l3_extent,
                l2_offset,
                clean_neighborhood,
            },
        ))
    } else {
        let [cx, cy, cw, ch] = crop_rect_when_no_l3;
        ensure!(
            cw > 0 && ch > 0,
            "composite_retouch_sequence_rgba8: empty crop rect"
        );
        ensure!(
            cx.checked_add(cw).is_some_and(|r| r <= base_w)
                && cy.checked_add(ch).is_some_and(|b| b <= base_h),
            "composite_retouch_sequence_rgba8: crop rect exceeds base extent"
        );
        Ok((
            [cw, ch],
            SequenceOutputMode::Crop {
                rect: crop_rect_when_no_l3,
            },
        ))
    }
}

pub(super) fn validate_keep_texture_for_sequence(
    base_extent: [u32; 2],
    ops: &[GpuRetouchOp<'_>],
    active_kt: Option<&GpuRetouchKeepTexture<'_>>,
) -> Result<()> {
    if let Some(kt) = active_kt {
        ensure!(
            kt.after_op_index < ops.len(),
            "composite_retouch_sequence_rgba8_with_keep_texture: after_op_index {} out of bounds (ops.len() = {})",
            kt.after_op_index,
            ops.len()
        );
        if let Some(mask) = kt.face_mask_f32 {
            let expected = usize::try_from(base_extent[0])?
                .checked_mul(usize::try_from(base_extent[1])?)
                .ok_or_else(|| {
                    anyhow!("composite_retouch_sequence_rgba8_with_keep_texture: mask overflow")
                })?;
            ensure!(
                mask.len() == expected,
                "composite_retouch_sequence_rgba8_with_keep_texture: face_mask_f32 length {} != expected {expected}",
                mask.len()
            );
        }
    }
    Ok(())
}

pub(super) fn crop_rgba8_tight(rgba8: &[u8], full_w: u32, rect: [u32; 4]) -> Vec<u8> {
    let [rx, ry, rw, rh] = rect;
    let row_bytes = rw as usize * 4;
    let full_stride = full_w as usize * 4;
    let mut out = vec![0u8; row_bytes * rh as usize];
    for row in 0..rh as usize {
        let from = (ry as usize + row) * full_stride + rx as usize * 4;
        let to = row * row_bytes;
        out[to..to + row_bytes].copy_from_slice(&rgba8[from..from + row_bytes]);
    }
    out
}

pub(super) fn upload_rgba8_pool_tex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pool: &mut TexturePool,
    width: u32,
    height: u32,
    rgba8: &[u8],
) -> Result<PoolTexture> {
    let tex = pool.acquire(
        device,
        TextureKey {
            width,
            height,
            format: wgpu::TextureFormat::Rgba8Unorm,
        },
    )?;
    queue.write_texture(
        tex.texture.as_image_copy(),
        rgba8,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(
                width
                    .checked_mul(4)
                    .ok_or_else(|| anyhow!("row stride overflow"))?,
            ),
            rows_per_image: Some(height),
        },
        tex.texture.size(),
    );
    Ok(tex)
}

pub(super) fn upload_working_rgba(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pool: &mut TexturePool,
    width: u32,
    height: u32,
    rgba: &[f32],
    use_f32: bool,
) -> Result<PoolTexture> {
    let pixels = usize::try_from(width)?
        .checked_mul(usize::try_from(height)?)
        .unwrap();
    let ch = if rgba.len() == pixels * 4 {
        4usize
    } else if rgba.len() == pixels * 3 {
        3usize
    } else {
        anyhow::bail!(
            "retouch working buffer expects {} or {} floats for {width}x{height}, got {}",
            pixels * 3,
            pixels * 4,
            rgba.len()
        );
    };
    let format = if use_f32 {
        wgpu::TextureFormat::Rgba32Float
    } else {
        wgpu::TextureFormat::Rgba16Float
    };
    let tex = pool.acquire(
        device,
        TextureKey {
            width,
            height,
            format,
        },
    )?;
    let bpp = if use_f32 { 16u32 } else { 8u32 };
    let mut bytes = Vec::with_capacity(pixels * bpp as usize);
    for px in rgba.chunks_exact(ch) {
        let p4 = [px[0], px[1], px[2], if ch == 4 { px[3] } else { 1.0 }];
        if use_f32 {
            bytes.extend_from_slice(bytemuck::cast_slice(&p4));
        } else {
            for v in p4 {
                bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
        }
    }
    queue.write_texture(
        tex.texture.as_image_copy(),
        &bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * bpp),
            rows_per_image: Some(height),
        },
        tex.texture.size(),
    );
    Ok(tex)
}

pub(super) fn upload_scalar_pool_tex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    pool: &mut TexturePool,
    width: u32,
    height: u32,
    values: &[f32],
) -> Result<PoolTexture> {
    let pixels = usize::try_from(width)?
        .checked_mul(usize::try_from(height)?)
        .unwrap();
    ensure!(
        values.len() == pixels,
        "scalar mask upload expects {} floats for {width}x{height}, got {}",
        pixels,
        values.len()
    );
    let tex = pool.acquire(
        device,
        TextureKey {
            width,
            height,
            format: wgpu::TextureFormat::R32Float,
        },
    )?;
    queue.write_texture(
        tex.texture.as_image_copy(),
        bytemuck::cast_slice(values),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(
                width
                    .checked_mul(4)
                    .ok_or_else(|| anyhow!("row stride overflow"))?,
            ),
            rows_per_image: Some(height),
        },
        tex.texture.size(),
    );
    Ok(tex)
}

pub(super) fn reserve_rgba8_staging(
    pool: &mut TexturePool,
    staging: &mut StagingRing,
    width: u32,
    height: u32,
) -> Result<()> {
    let projected = staging.projected_bytes(width, height)?;
    if pool.reserve_staging(projected).is_err() {
        staging.trim();
        pool.reserve_staging(0)?;
        let projected = staging.projected_bytes(width, height)?;
        pool.reserve_staging(projected)?;
    }
    Ok(())
}

pub(super) fn decode_readback_rgba(bytes: &[u8], use_f32: bool) -> Vec<f32> {
    if use_f32 {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    } else {
        bytes
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes(c.try_into().unwrap()).to_f32())
            .collect()
    }
}
