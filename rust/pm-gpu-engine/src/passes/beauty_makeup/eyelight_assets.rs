//! Project-authored straight sRGB PNGs. Only the requested asset is decoded and resident.
use crate::{
    texture_pool::{ExternalReservation, TexturePool},
    GpuContext,
};
use anyhow::{ensure, Result};
use half::f16;
use std::{
    io::Cursor,
    sync::{Arc, Mutex},
};

const PNG: [&[u8]; 12] = [
    include_bytes!("../../../assets/eyelight/01_general_01.png"),
    include_bytes!("../../../assets/eyelight/02_general_02.png"),
    include_bytes!("../../../assets/eyelight/03_general_03.png"),
    include_bytes!("../../../assets/eyelight/04_general_04.png"),
    include_bytes!("../../../assets/eyelight/05_general_05.png"),
    include_bytes!("../../../assets/eyelight/06_general_06.png"),
    include_bytes!("../../../assets/eyelight/07_studio_01.png"),
    include_bytes!("../../../assets/eyelight/08_studio_02.png"),
    include_bytes!("../../../assets/eyelight/09_studio_03.png"),
    include_bytes!("../../../assets/eyelight/10_studio_04.png"),
    include_bytes!("../../../assets/eyelight/11_studio_05.png"),
    include_bytes!("../../../assets/eyelight/12_studio_06.png"),
];
const SIZE: u32 = 1024;
const LEVELS: u32 = SIZE.ilog2() + 1;

pub(super) struct Asset {
    id: u32,
    pub view: wgpu::TextureView,
    pub sampler: wgpu::Sampler,
    _charge: ExternalReservation,
}

#[derive(Default)]
pub(super) struct Cache(Mutex<Option<Arc<Asset>>>);

impl Cache {
    pub fn acquire(&self, ctx: &GpuContext, pool: &mut TexturePool, id: u32) -> Result<Arc<Asset>> {
        let mut cache = self
            .0
            .lock()
            .map_err(|_| anyhow::anyhow!("S6 eyelight cache poisoned"))?;
        if let Some(asset) = cache.as_ref().filter(|a| a.id == id) {
            return Ok(asset.clone());
        }
        *cache = None;
        // Inactive S6 variants need a valid filtered binding but no PNG or mesh data.
        let (size, levels) = if id == 0 { (1, 1) } else { (SIZE, LEVELS) };
        let bytes = (0..levels)
            .map(|level| u64::from(size >> level).pow(2) * 8)
            .sum();
        let charge = pool.reserve_external(bytes)?;
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("S6 eyelight linear premultiplied mip chain"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: levels,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        if id != 0 {
            let _staging = pool.reserve_external(bytes)?;
            upload(&ctx.queue, &texture, PNG[(id - 1) as usize])?;
            ctx.queue.submit([]);
        }
        let asset = Arc::new(Asset {
            id,
            view: texture.create_view(&Default::default()),
            sampler: ctx.device.create_sampler(&wgpu::SamplerDescriptor {
                mag_filter: wgpu::FilterMode::Linear,
                min_filter: wgpu::FilterMode::Linear,
                ..Default::default()
            }),
            _charge: charge,
        });
        // The inactive binding belongs to this node only. It must release its
        // pool reservation when the node drops, even if the pass is reused.
        if id != 0 {
            *cache = Some(asset.clone());
        }
        Ok(asset)
    }
}

fn upload(queue: &wgpu::Queue, texture: &wgpu::Texture, bytes: &[u8]) -> Result<()> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes)).read_info()?;
    let mut rgba = vec![0; (SIZE * SIZE * 4) as usize];
    let info = decoder.next_frame(&mut rgba)?;
    ensure!(
        (info.width, info.height, info.color_type, info.bit_depth)
            == (SIZE, SIZE, png::ColorType::Rgba, png::BitDepth::Eight),
        "invalid S6 eyelight asset"
    );
    let linear: [f32; 256] = std::array::from_fn(|i| {
        let x = i as f32 / 255.;
        if x <= 0.04045 {
            x / 12.92
        } else {
            ((x + 0.055) / 1.055).powf(2.4)
        }
    });
    let mut pixels: Vec<[u16; 4]> = rgba
        .chunks_exact(4)
        .map(|p| {
            let a = p[3] as f32 / 255.;
            [
                linear[p[0] as usize] * a,
                linear[p[1] as usize] * a,
                linear[p[2] as usize] * a,
                a,
            ]
            .map(|x| f16::from_f32(x).to_bits())
        })
        .collect();
    for level in 0..LEVELS {
        let n = SIZE >> level;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                mip_level: level,
                ..texture.as_image_copy()
            },
            bytemuck::cast_slice(&pixels),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(n * 8),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: n,
                height: n,
                depth_or_array_layers: 1,
            },
        );
        let w = n as usize;
        for y in 0..w / 2 {
            for x in 0..w / 2 {
                let i = 2 * (y * w + x);
                pixels[y * (w / 2) + x] = std::array::from_fn(|c| {
                    let sum = [i, i + 1, i + w, i + w + 1]
                        .map(|j| f16::from_bits(pixels[j][c]).to_f32())
                        .iter()
                        .sum::<f32>();
                    f16::from_f32(sum * 0.25).to_bits()
                });
            }
        }
        pixels.truncate(w * w / 4);
    }
    Ok(())
}
