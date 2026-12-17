use anyhow::{ensure, Result};
use half::f16;

/// GPU texture bundle for a single ROI patch (reusable across frames while ROI deltas stay cached).
pub struct RetouchDeltaAtlas {
    pub extent: [u32; 2],
    pub delta: wgpu::Texture,
    pub mask: Option<wgpu::Texture>,
    pub body_mask: Option<wgpu::Texture>,
    pub wocan_mask: Option<wgpu::Texture>,
    pub multihead_masks: Option<wgpu::Texture>,
    pub high_freq: Option<wgpu::Texture>,
}

/// Raw CPU host buffers used to upload a [`RetouchDeltaAtlas`] directly onto GPU (`Rgba16Float` / `R32Float`).
#[derive(Clone, Copy)]
pub struct RetouchAtlasHostSlices<'a> {
    pub extent: [u32; 2],
    /// Tight interleaved RGB (`len = w*h*3`) or RGBA (`len = w*h*4`) `f32` deltas.
    pub delta_f32: &'a [f32],
    pub mask_f32: Option<&'a [f32]>,
    pub mask_u8: Option<&'a [u8]>,
    pub body_mask_f32: Option<&'a [f32]>,
    pub wocan_mask_f32: Option<&'a [f32]>,
    /// Tight interleaved 3-ch (`len = w*h*3`) or 4-ch (`[bm, am, fm, _]`) `f32`.
    pub multihead_f32: Option<&'a [f32]>,
    /// Tight interleaved 3-ch or 4-ch `f32` high-frequency restore residual.
    pub high_freq_f32: Option<&'a [f32]>,
    pub use_f32_delta: bool,
}

fn upload_rgba_f16_or_f32(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    extent: [u32; 2],
    data: &[f32],
    f32_format: bool,
) -> Result<wgpu::Texture> {
    let [w, h] = extent;
    ensure!(w > 0 && h > 0, "{label}: empty texture extent");
    let pixels = usize::try_from(w)?.checked_mul(usize::try_from(h)?).unwrap();
    let channels = if data.len() == pixels * 3 {
        3usize
    } else if data.len() == pixels * 4 {
        4usize
    } else {
        anyhow::bail!(
            "{label}: expected {} or {} floats for {w}x{h}, got {}",
            pixels * 3,
            pixels * 4,
            data.len()
        );
    };
    let format = if f32_format {
        wgpu::TextureFormat::Rgba32Float
    } else {
        wgpu::TextureFormat::Rgba16Float
    };
    let texture = create_sampled_2d(device, label, extent, format);
    let bpp = if f32_format { 16u32 } else { 8u32 };
    let mut bytes = Vec::with_capacity(pixels * bpp as usize);
    for px in data.chunks_exact(channels) {
        let rgba = [px[0], px[1], px[2], if channels == 4 { px[3] } else { 1.0 }];
        if f32_format {
            bytes.extend_from_slice(bytemuck::cast_slice(&rgba));
        } else {
            for v in rgba {
                bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
        }
    }
    queue.write_texture(
        texture.as_image_copy(),
        &bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * bpp),
            rows_per_image: Some(h),
        },
        texture.size(),
    );
    Ok(texture)
}

pub(super) fn upload_scalar_mask(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    extent: [u32; 2],
    f32_vals: Option<&[f32]>,
    u8_vals: Option<&[u8]>,
) -> Result<wgpu::Texture> {
    let [w, h] = extent;
    let pixels = usize::try_from(w)?.checked_mul(usize::try_from(h)?).unwrap();
    match (f32_vals, u8_vals) {
        (Some(floats), _) => {
            ensure!(floats.len() == pixels, "{label}: R32Float length mismatch");
            let tex = create_sampled_2d(device, label, extent, wgpu::TextureFormat::R32Float);
            queue.write_texture(
                tex.as_image_copy(),
                bytemuck::cast_slice(floats),
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                tex.size(),
            );
            Ok(tex)
        }
        (None, Some(bytes)) => {
            ensure!(bytes.len() == pixels, "{label}: R8Unorm length mismatch");
            let tex = create_sampled_2d(device, label, extent, wgpu::TextureFormat::R8Unorm);
            queue.write_texture(
                tex.as_image_copy(),
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w),
                    rows_per_image: Some(h),
                },
                tex.size(),
            );
            Ok(tex)
        }
        (None, None) => anyhow::bail!("{label}: missing scalar mask payload"),
    }
}

pub(super) fn create_sampled_2d(
    device: &wgpu::Device,
    label: &str,
    extent: [u32; 2],
    format: wgpu::TextureFormat,
) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: extent[0],
            height: extent[1],
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

impl RetouchDeltaAtlas {
    pub fn from_slices(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slices: &RetouchAtlasHostSlices<'_>,
    ) -> Result<Self> {
        let delta = upload_rgba_f16_or_f32(
            device,
            queue,
            "RetouchDeltaAtlas::delta",
            slices.extent,
            slices.delta_f32,
            slices.use_f32_delta,
        )?;
        let mask = if slices.mask_f32.is_some() || slices.mask_u8.is_some() {
            Some(upload_scalar_mask(
                device,
                queue,
                "RetouchDeltaAtlas::mask",
                slices.extent,
                slices.mask_f32,
                slices.mask_u8,
            )?)
        } else {
            None
        };
        let body_mask = if let Some(b) = slices.body_mask_f32 {
            Some(upload_scalar_mask(
                device,
                queue,
                "RetouchDeltaAtlas::body_mask",
                slices.extent,
                Some(b),
                None,
            )?)
        } else {
            None
        };
        let wocan_mask = if let Some(w) = slices.wocan_mask_f32 {
            Some(upload_scalar_mask(
                device,
                queue,
                "RetouchDeltaAtlas::wocan_mask",
                slices.extent,
                Some(w),
                None,
            )?)
        } else {
            None
        };
        let multihead_masks = if let Some(mm) = slices.multihead_f32 {
            Some(upload_rgba_f16_or_f32(
                device,
                queue,
                "RetouchDeltaAtlas::multihead",
                slices.extent,
                mm,
                slices.use_f32_delta,
            )?)
        } else {
            None
        };
        let high_freq = if let Some(hf) = slices.high_freq_f32 {
            Some(upload_rgba_f16_or_f32(
                device,
                queue,
                "RetouchDeltaAtlas::high_freq",
                slices.extent,
                hf,
                slices.use_f32_delta,
            )?)
        } else {
            None
        };
        Ok(Self {
            extent: slices.extent,
            delta,
            mask,
            body_mask,
            wocan_mask,
            multihead_masks,
            high_freq,
        })
    }

    pub fn gpu_bytes(&self) -> u64 {
        let tex_bytes = |tex: &wgpu::Texture| -> u64 {
            let bpp = tex
                .format()
                .block_copy_size(Some(wgpu::TextureAspect::All))
                .unwrap_or(4) as u64;
            u64::from(tex.width()) * u64::from(tex.height()) * bpp
        };
        tex_bytes(&self.delta)
            + self.mask.as_ref().map_or(0, tex_bytes)
            + self.body_mask.as_ref().map_or(0, tex_bytes)
            + self.wocan_mask.as_ref().map_or(0, tex_bytes)
            + self.multihead_masks.as_ref().map_or(0, tex_bytes)
            + self.high_freq.as_ref().map_or(0, tex_bytes)
    }
}

/// Typed error returned when an op references `host_slices: None` for an `atlas_key` absent from the GPU LRU cache.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RetouchAtlasCacheMissError {
    pub atlas_key: u64,
}

impl std::fmt::Display for RetouchAtlasCacheMissError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "retouch atlas cache miss: {}", self.atlas_key)
    }
}

impl std::error::Error for RetouchAtlasCacheMissError {}
