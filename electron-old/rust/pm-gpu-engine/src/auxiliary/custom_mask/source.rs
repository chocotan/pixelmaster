use super::PreparedMask;
use anyhow::{ensure, Result};
use half::f16;
use pm_render_contract::SourceEncoding;

/// Exact native sample *locations*: floor((proxy_pixel+.5)*original/proxy).
/// No averaging, mip lookup or rasterization is performed on the host.
pub fn gather_source(
    prepared: &PreparedMask,
    host_rgba_f16: &[u8],
    encoding: SourceEncoding,
) -> Result<Vec<[f32; 4]>> {
    let r = prepared.request();
    ensure!(
        host_rgba_f16.len() as u64 == u64::from(r.source_width) * u64::from(r.source_height) * 8,
        "original RGBA f16 host payload length mismatch"
    );
    if !prepared.ranges {
        return Ok(vec![[0.0; 4]]);
    }
    let (w, h) = prepared.source_extent();
    let mut gathered = Vec::with_capacity(w as usize * h as usize);
    for y in 0..h {
        let iy = (((y as f32 + 0.5) * r.source_height as f32 / h as f32).floor() as u32)
            .min(r.source_height - 1);
        for x in 0..w {
            let ix = (((x as f32 + 0.5) * r.source_width as f32 / w as f32).floor() as u32)
                .min(r.source_width - 1);
            let offset = (u64::from(iy) * u64::from(r.source_width) + u64::from(ix)) as usize * 8;
            gathered.push(std::array::from_fn(|c| {
                let i = offset + c * 2;
                let value = f16::from_le_bytes([host_rgba_f16[i], host_rgba_f16[i + 1]]).to_f32();
                let value = if value.is_finite() {
                    value.max(0.0)
                } else {
                    0.0
                };
                if c == 3 {
                    value.min(1.0)
                } else if encoding == SourceEncoding::GammaSrgb {
                    super::transfer::gamma_to_linear(value)
                } else {
                    value
                }
            }));
        }
    }
    Ok(gathered)
}

/// Created only after validating and uploading a caller-owned, budgeted texture.
/// Values are immutable scene-linear samples, irrespective of original encoding.
pub struct SourceView<'a> {
    pub(crate) texture: &'a wgpu::Texture,
    pub(crate) source_identity: (u64, u64),
    pub original_encoding: SourceEncoding,
}
/// `allowance` is the granted allocation allowance, not remaining pool balance.
/// The host source and document stay caller-owned for trim/rebuild.
pub fn upload_source<'a>(
    queue: &wgpu::Queue,
    prepared: &PreparedMask,
    texture: &'a wgpu::Texture,
    host_rgba_f16: &[u8],
    encoding: SourceEncoding,
    allowance: u64,
) -> Result<SourceView<'a>> {
    let (w, h) = prepared.source_extent();
    ensure!(
        u64::from(w) * u64::from(h) * 16 <= allowance,
        "gather texture exceeds reserved allowance"
    );
    ensure!(
        texture.width() == w
            && texture.height() == h
            && texture.depth_or_array_layers() == 1
            && texture.dimension() == wgpu::TextureDimension::D2
            && texture.mip_level_count() == 1
            && texture.sample_count() == 1
            && texture.format() == wgpu::TextureFormat::Rgba32Float
            && texture
                .usage()
                .contains(wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING),
        "gather source requires exact single-level RGBA32Float COPY_DST/TEXTURE_BINDING texture"
    );
    let gathered = gather_source(prepared, host_rgba_f16, encoding)?;
    queue.write_texture(
        texture.as_image_copy(),
        bytemuck::cast_slice(&gathered),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * 16),
            rows_per_image: Some(h),
        },
        texture.size(),
    );
    let r = prepared.request();
    Ok(SourceView {
        texture,
        source_identity: (r.source_id, r.source_revision),
        original_encoding: encoding,
    })
}
