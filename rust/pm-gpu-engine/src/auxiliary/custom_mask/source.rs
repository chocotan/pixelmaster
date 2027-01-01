use super::PreparedMask;
use anyhow::{ensure, Result};
use half::f16;
use pm_render_contract::{mask_source_texel, SourceEncoding};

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
        let iy = mask_source_texel(y, r.source_height, h);
        for x in 0..w {
            let ix = mask_source_texel(x, r.source_width, w);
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
                    gamma_to_linear(value)
                } else {
                    value
                }
            }));
        }
    }
    Ok(gathered)
}

// Same positive-domain log/exp polynomial and evaluation order
// as s1_basic_sample.wgsl. Standard libm powf moves hard range boundaries.
fn gamma_to_linear(value: f32) -> f32 {
    if value <= 0.04045 {
        return value * (1.0f32 / 12.92f32);
    }
    let value = value * (1.0f32 / 1.055f32) + (0.055f32 / 1.055f32);
    let bits = value.to_bits() as i32;
    let mantissa = bits & 0x007fffff;
    let bias = 127 - (mantissa >> 22);
    let exponent = (bits >> 23) - bias;
    let r = f32::from_bits((mantissa | (bias << 23)) as u32) - 1.0;
    let r2 = r * r;
    let mut even = 0.05111976432738144643f32;
    let mut odd = -0.11793923497136414580f32;
    even = even * r2 + 0.14971993724699017569;
    odd = odd * r2 - 0.16862004708254804686;
    even = even * r2 + 0.19980668101718729313;
    odd = odd * r2 - 0.24991211576292837737;
    even = even * r2 + 0.33333435275479328386;
    odd = odd * r2 - 0.50000106292873236491;
    even = even * r2 + 1.0;
    odd *= r2;
    let logarithm = (odd + exponent as f32 * std::f32::consts::LN_2) + even * r;
    let full = logarithm * 2.4;
    let k = (logarithm * (2.4f32 * std::f32::consts::LOG2_E)).floor();
    let x = full - k * std::f32::consts::LN_2;
    let x2 = x * x;
    even = 0.00031965933071842413;
    odd = 0.00119156835564003744;
    even = even * x2 + 0.00848988645943932717;
    odd = odd * x2 + 0.04160188091348320655;
    even = even * x2 + 0.16667983794100929562;
    odd = odd * x2 + 0.49999899033463041098;
    even = even * x2 + 1.0;
    odd = odd * x2 + 1.0;
    (even * x + odd) * f32::from_bits(((k as i32 + 127) << 23) as u32)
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
