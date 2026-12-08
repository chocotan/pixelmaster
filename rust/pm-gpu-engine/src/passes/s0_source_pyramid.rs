use crate::texture_pool::{PoolTexture, TextureKey, TexturePool};
use anyhow::{ensure, Result};
use half::f16;
use pm_render_contract::{RenderExtent, SourceEncoding};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc,
};

const MAX_PROXY_DIMENSION: u32 = 2560;
#[path = "s0_source_reader.rs"]
mod reader;
#[path = "source_gpu_mips.rs"]
mod gpu_mips;
pub use reader::SharedSourceReader;
static NEXT_SOURCE: AtomicU64 = AtomicU64::new(1);

pub struct SourcePyramid {
    /// Sanitized source remains gamma or linear according to `encoding`.
    pub host: Arc<[u8]>,
    pub width: u32,
    pub height: u32,
    pub encoding: SourceEncoding,
    pub identity: (u64, u64),
    pub mips: Vec<PoolTexture>,
    reader: Option<(SharedSourceReader, crate::export::SourceDescriptor)>,
    generation: u64,
    linear_mips: Vec<SourceUpload>,
    alpha_wide: bool,
}

#[derive(Clone)]
pub struct SourceUpload {
    pub bytes: Arc<[u8]>,
    pub width: u32,
    pub height: u32,
    pub mip: u32,
    pub encoding: SourceEncoding,
    pub format: wgpu::TextureFormat,
}

impl SourcePyramid {
    pub(crate) fn from_bounded_reader(reader:SharedSourceReader) -> Result<Self> {
        let descriptor=reader.lock().map_err(|_|anyhow::anyhow!("source reader poisoned"))?.descriptor();
        descriptor.validate()?;
        ensure!(descriptor.element_type==pm_render_contract::ElementType::F32 && descriptor.encoding==SourceEncoding::LinearSrgb,
            "bounded source requires native linear F32 reader");
        struct Original {reader:SharedSourceReader,descriptor:crate::export::SourceDescriptor}
        impl crate::export::SourceReader for Original {
            fn descriptor(&self)->crate::export::SourceDescriptor {self.descriptor}
            fn read_window(&mut self,w:crate::export::SourceWindow,bytes:&mut[u8])->Result<()> {
                ensure!(bytes.len()==w.byte_len(self.descriptor)?,"original source window layout differs");
                let mut reader=self.reader.lock().map_err(|_|anyhow::anyhow!("source reader poisoned"))?;
                ensure!(reader.descriptor()==self.descriptor,"original source descriptor changed");reader.read_window(w,bytes)?;
                ensure!(reader.descriptor()==self.descriptor,"original source descriptor changed");
                for (channel,value) in bytes.chunks_exact_mut(4).enumerate(){let raw=f32::from_le_bytes(value.try_into().unwrap());value.copy_from_slice(&sanitize(raw,channel%4).to_le_bytes());}
                Ok(())
            }
        }
        let reader:SharedSourceReader=Arc::new(std::sync::Mutex::new(Box::new(Original {reader,descriptor})));
        Ok(Self {host:Arc::from([]),width:descriptor.extent.width,height:descriptor.extent.height,encoding:descriptor.encoding,
            identity:descriptor.identity,mips:Vec::new(),reader:Some((reader,descriptor)),generation:NEXT_SOURCE.fetch_add(1,Ordering::Relaxed),
            linear_mips:Vec::new(),alpha_wide:true})
    }
    pub(crate) fn retained_host_bytes(&self) -> u64 {
        self.host.len() as u64 + self.linear_mips.iter().map(|m| m.bytes.len() as u64).sum::<u64>()
    }
    pub fn new(width: u32, height: u32, pixels: &[u8], encoding: SourceEncoding) -> Result<Self> {
        RenderExtent::source(width, height)?;
        ensure!(
            pixels.len() as u64 == u64::from(width) * u64::from(height) * 8,
            "source must contain exactly width * height * 8 RGBA f16 little-endian bytes"
        );
        let mut sanitized = Vec::with_capacity(pixels.len());
        for (channel, bytes) in pixels.chunks_exact(2).enumerate() {
            let value = f16::from_le_bytes([bytes[0], bytes[1]]).to_f32();
            sanitized.extend_from_slice(&f16::from_f32(sanitize(value, channel % 4)).to_le_bytes());
        }
        Ok(Self {
            host: sanitized.into(),
            width,
            height,
            encoding,
            identity: (NEXT_SOURCE.fetch_add(1, Ordering::Relaxed), 1),
            mips: Vec::new(),
            reader: None,
            generation: 0,
            linear_mips: Vec::new(),
            alpha_wide: false,
        })
    }

    pub fn upload_proxies(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &mut TexturePool,
    ) -> Result<()> {
        if self.is_f32() {
            let _staging=pool.reserve_external(self.linear_mips.iter().map(|m|m.bytes.len()as u64).sum())?;
            let result = (|| {
                for mip in &self.linear_mips {
                    let texture = pool.acquire(device, TextureKey { width:mip.width,height:mip.height,format:mip.format })?;
                    write_f16(queue,&texture.texture,mip.width,mip.height,&mip.bytes,16);
                    self.mips.push(texture);
                }
                Ok(())
            })();
            queue.submit([]); device.poll(wgpu::Maintain::Wait);
            if result.is_err() { for texture in self.mips.drain(..) { pool.discard(texture); } }
            return result;
        }
        ensure!(self.width.max(self.height) <= MAX_PROXY_DIMENSION,
            "large source upload requires bounded GPU source proxies");
        let (mut width, mut height, mut level) = (self.width, self.height, 0);
        while width.max(height) > MAX_PROXY_DIMENSION {
            width = width.div_ceil(2);
            height = height.div_ceil(2);
            level += 1;
        }
        let mut linear = self.linear_level(level);
        loop {
            let key = TextureKey {
                width,
                height,
                format: wgpu::TextureFormat::Rgba16Float,
            };
            let texture = match pool.acquire(device, key) {
                Ok(texture) => texture,
                Err(error) => {
                    queue.submit([]);
                    device.poll(wgpu::Maintain::Wait);
                    for texture in self.mips.drain(..) {
                        pool.discard(texture);
                    }
                    return Err(error);
                }
            };
            let bytes: Vec<u8> = linear
                .iter()
                .flatten()
                .flat_map(|value| f16::from_f32(value.min(65504.0)).to_le_bytes())
                .collect();
            write_f16(queue, &texture.texture, width, height, &bytes, 8);
            self.mips.push(texture);
            if width == 1 && height == 1 {
                break;
            }
            (linear, width, height) = downsample(&linear, width, height);
        }
        queue.submit([]);
        device.poll(wgpu::Maintain::Wait);
        Ok(())
    }

    pub fn preview_level(&self, out_width: u32, out_height: u32) -> (u32, u32, u32) {
        preview_level(self.width, self.height, out_width, out_height)
    }

    pub fn preview_source(&self, out_width: u32, out_height: u32) -> Result<SourceUpload> {
        let (width, height, mip) = self.preview_level(out_width, out_height);
        if self.is_f32() { return self.reader_level(mip); }
        if mip == 0 {
            return Ok(SourceUpload {
                bytes: self.host.clone(),
                width,
                height,
                mip,
                encoding: self.encoding,
                format: wgpu::TextureFormat::Rgba16Float,
            });
        }
        if self.width.max(self.height) > MAX_PROXY_DIMENSION { return self.reader_level(mip); }
        let bytes: Vec<u8> = self
            .linear_level(mip)
            .iter()
            .flatten()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        Ok(SourceUpload {
            bytes: bytes.into(),
            width,
            height,
            mip,
            encoding: SourceEncoding::LinearSrgb,
            format: wgpu::TextureFormat::Rgba32Float,
        })
    }

    pub fn guide_source(&self) -> Result<SourceUpload> {
        let (mut width, mut height, mut mip) = (self.width, self.height, 0);
        while width.max(height) > 512 {
            width = width.div_ceil(2);
            height = height.div_ceil(2);
            mip += 1;
        }
        if self.is_f32() || self.width.max(self.height) > MAX_PROXY_DIMENSION { return self.reader_level(mip); }
        let bytes: Vec<u8> = self
            .linear_level(mip)
            .iter()
            .flatten()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        Ok(SourceUpload {
            bytes: bytes.into(),
            width,
            height,
            mip,
            encoding: SourceEncoding::LinearSrgb,
            format: wgpu::TextureFormat::Rgba32Float,
        })
    }

    pub fn linear_preview_source(&self, out_width: u32, out_height: u32) -> Result<SourceUpload> {
        let (width, height, mip) = self.preview_level(out_width, out_height);
        if self.is_f32() { return self.reader_level(mip); }
        if self.width.max(self.height) > MAX_PROXY_DIMENSION
            && !(mip == 0 && self.encoding == SourceEncoding::LinearSrgb) {
            return Ok(gpu_mips::narrow_upload(self.reader_level(mip)?));
        }
        let bytes = if mip == 0 && self.encoding == SourceEncoding::LinearSrgb {
            self.host.clone()
        } else {
            self.linear_level(mip)
                .iter()
                .flatten()
                .flat_map(|value| f16::from_f32(value.min(65504.0)).to_le_bytes())
                .collect::<Vec<_>>()
                .into()
        };
        Ok(SourceUpload {
            bytes,
            width,
            height,
            mip,
            encoding: SourceEncoding::LinearSrgb,
            format: wgpu::TextureFormat::Rgba16Float,
        })
    }

    pub(crate) fn linear_preview_source_f32(
        &self,
        out_width: u32,
        out_height: u32,
    ) -> Result<SourceUpload> {
        let (width, height, mip) = self.preview_level(out_width, out_height);
        if self.is_f32() || self.width.max(self.height) > MAX_PROXY_DIMENSION { return self.reader_level(mip); }
        let bytes: Vec<u8> = self
            .linear_level(mip)
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        Ok(SourceUpload {
            bytes: bytes.into(),
            width,
            height,
            mip,
            encoding: SourceEncoding::LinearSrgb,
            format: wgpu::TextureFormat::Rgba32Float,
        })
    }
    fn linear_level(&self, level: u32) -> Vec<[f32; 4]> {
        if level == 0 {
            return (0..self.height)
                .flat_map(|y| (0..self.width).map(move |x| (x, y)))
                .map(|(x, y)| self.pixel(x, y))
                .collect();
        }
        // Decode directly into the first half-size mip instead of a full f32 original.
        let (mut width, mut height) = (self.width.div_ceil(2), self.height.div_ceil(2));
        let at = |x: u32, y: u32| self.pixel(x.min(self.width - 1), y.min(self.height - 1));
        let mut linear = Vec::with_capacity(width as usize * height as usize);
        for y in 0..height {
            for x in 0..width {
                linear.push(average([
                    at(x * 2, y * 2),
                    at(x * 2 + 1, y * 2),
                    at(x * 2, y * 2 + 1),
                    at(x * 2 + 1, y * 2 + 1),
                ]));
            }
        }
        for _ in 1..level {
            (linear, width, height) = downsample(&linear, width, height);
        }
        linear
    }

    pub(crate) fn pixel(&self, x: u32, y: u32) -> [f32; 4] {
        let offset = (y as usize * self.width as usize + x as usize) * 8;
        let mut result = [0.0; 4];
        for (channel, value) in result.iter_mut().enumerate() {
            let index = offset + channel * 2;
            *value = f16::from_le_bytes([self.host[index], self.host[index + 1]]).to_f32();
            if channel < 3 && self.encoding == SourceEncoding::GammaSrgb {
                *value = gamma_to_linear(*value);
            }
        }
        result
    }

    pub fn release_mips(&mut self, pool: &mut TexturePool) {
        for texture in self.mips.drain(..) {
            pool.recycle(texture);
        }
    }
}

pub fn write_f16(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    bytes: &[u8],
    pixel_bytes: u32,
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * pixel_bytes),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

fn preview_level(mut width: u32, mut height: u32, out_w: u32, out_h: u32) -> (u32, u32, u32) {
    let mut mip = 0;
    while mip < 14 && (width > out_w * 2 || height > out_h * 2) {
        width = width.div_ceil(2);
        height = height.div_ceil(2);
        mip += 1;
    }
    (width, height, mip)
}

fn sanitize(value: f32, channel: usize) -> f32 {
    let value = if value.is_finite() { value } else { 0.0 };
    if channel == 3 {
        value.clamp(0.0, 1.0)
    } else {
        value.max(0.0)
    }
}

pub(crate) fn gamma_to_linear(value: f32) -> f32 {
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn average(pixels: [[f32; 4]; 4]) -> [f32; 4] {
    std::array::from_fn(|c| (pixels[0][c] + pixels[1][c] + pixels[2][c] + pixels[3][c]) * 0.25)
}

fn downsample(input: &[[f32; 4]], width: u32, height: u32) -> (Vec<[f32; 4]>, u32, u32) {
    // SourceMip averages 2x2; source_bridge allocates ceil-half dimensions and repeats edges.
    let (out_w, out_h) = (width.div_ceil(2), height.div_ceil(2));
    let at = |x: u32, y: u32| input[(y.min(height - 1) * width + x.min(width - 1)) as usize];
    let mut output = Vec::with_capacity(out_w as usize * out_h as usize);
    for y in 0..out_h {
        for x in 0..out_w {
            output.push(average([
                at(x * 2, y * 2),
                at(x * 2 + 1, y * 2),
                at(x * 2, y * 2 + 1),
                at(x * 2 + 1, y * 2 + 1),
            ]));
        }
    }
    (output, out_w, out_h)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|v| f16::from_f32(*v).to_le_bytes())
            .collect()
    }

    #[test]
    fn validates_source_and_preserves_f16_encoding() {
        for (w, h, data) in [
            (0, 1, vec![]),
            (1, 0, vec![]),
            (1, 1, vec![0; 7]),
            (1, 1, vec![0; 9]),
            (16385, 1, vec![]),
            (16384, 16384, vec![]),
        ] {
            assert!(SourcePyramid::new(w, h, &data, SourceEncoding::LinearSrgb).is_err());
        }
        let raw = bytes(&[0.5, 0.25, 2.0, 1.0]);
        let source = SourcePyramid::new(1, 1, &raw, SourceEncoding::GammaSrgb).unwrap();
        assert_eq!(&*source.host, &raw);
        assert!((source.pixel(0, 0)[0] - 0.21404114).abs() < 1e-6);
        let linear = SourcePyramid::new(1, 1, &raw, SourceEncoding::LinearSrgb).unwrap();
        assert_eq!(linear.pixel(0, 0), [0.5, 0.25, 2.0, 1.0]);
        assert_ne!(source.identity, linear.identity);
    }

    #[test]
    fn nonfinite_negative_and_alpha_follow_halide() {
        let source = SourcePyramid::new(
            2,
            1,
            &bytes(&[
                f32::NAN,
                f32::INFINITY,
                -2.0,
                3.0,
                2.0,
                -f32::INFINITY,
                0.5,
                -1.0,
            ]),
            SourceEncoding::LinearSrgb,
        )
        .unwrap();
        assert_eq!(source.pixel(0, 0), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(source.pixel(1, 0), [2.0, 0.0, 0.5, 0.0]);
    }

    #[test]
    fn mip_is_box_average_with_ceil_odd_dimensions_and_edge_repeat() {
        let input: Vec<_> = (0..15).map(|v| [v as f32; 4]).collect();
        let (output, w, h) = downsample(&input, 5, 3);
        assert_eq!((w, h), (3, 2));
        assert_eq!(
            output,
            vec![[3.0; 4], [5.0; 4], [6.5; 4], [10.5; 4], [12.5; 4], [14.0; 4]]
        );
        let (output, w, h) = downsample(&[[2.0; 4], [4.0; 4], [99.0; 4]], 1, 3);
        assert_eq!((w, h), (1, 2));
        assert_eq!(output, vec![[3.0; 4], [99.0; 4]]);
    }

    #[test]
    fn preview_mip_matches_source_bridge_threshold_and_dimensions() {
        assert_eq!(preview_level(131, 7, 65, 7), (66, 4, 1));
        assert_eq!(preview_level(130, 7, 65, 7), (130, 7, 0));
        assert_eq!(preview_level(9, 7, 1, 1), (2, 1, 3));
        let source = SourcePyramid::new(
            3,
            1,
            &bytes(&[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 1.0]),
            SourceEncoding::GammaSrgb,
        )
        .unwrap();
        let upload = source.preview_source(1, 1).unwrap();
        assert_eq!((upload.width, upload.height, upload.mip), (2, 1, 1));
        assert_eq!(upload.format, wgpu::TextureFormat::Rgba32Float);
        assert_eq!(upload.encoding, SourceEncoding::LinearSrgb);
        assert_eq!(
            f32::from_le_bytes(upload.bytes[..4].try_into().unwrap()),
            0.5
        );
    }
}
