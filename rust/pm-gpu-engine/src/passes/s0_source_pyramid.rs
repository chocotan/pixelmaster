use crate::texture_pool::{PoolTexture, TextureKey, TexturePool};
use anyhow::{ensure, Result};
use half::f16;
use pm_render_contract::{RenderExtent, SourceEncoding};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Arc, OnceLock,
};

// A 2560px preview may select a source mip up to 5120px (the exact 2x sampler rule).
pub(crate) const MAX_PROXY_DIMENSION: u32 = 5120;
#[path = "s0_source_reader.rs"]
mod reader;
#[path = "source_gpu_mips.rs"]
mod gpu_mips;
#[path = "raw_owned_source.rs"]
mod raw_owned_source;
pub(crate) use raw_owned_source::RetainedSource;
pub(super) use reader::Rows;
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
    raw_host: Option<Arc<crate::raw_publication::RawHostReservation>>,
    lazy_blend: Option<Arc<crate::raw_publication::LazyBlendProxy>>,
    cached_tone_stats: Arc<std::sync::Mutex<Option<[f32; 3]>>>,
    cached_alpha_wide: Arc<OnceLock<bool>>,
    cached_reduced_sources: Arc<std::sync::Mutex<Vec<(u32, bool, SourceUpload)>>>,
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
            linear_mips:Vec::new(),alpha_wide:true,raw_host:None,lazy_blend:None,cached_tone_stats:Arc::new(std::sync::Mutex::new(None)),cached_alpha_wide:Arc::new(OnceLock::new()),cached_reduced_sources:Arc::new(std::sync::Mutex::new(Vec::new()))})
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
        let rgb_lut = f16_sanitize_u16_lut(false);
        let alpha_lut = f16_sanitize_u16_lut(true);
        let mut sanitized = vec![0u8; pixels.len()];
        let workers = if pixels.len() >= 262_144 {
            std::thread::available_parallelism().map_or(1, usize::from).min(8)
        } else {
            1
        };
        let chunk_px = (pixels.len() / 8).div_ceil(workers).max(1);
        let alpha_wide = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            let alpha_ref = &alpha_wide;
            for (src_chunk, dst_chunk) in pixels
                .chunks(chunk_px * 8)
                .zip(sanitized.chunks_mut(chunk_px * 8))
            {
                scope.spawn(move || {
                    let mut local_alpha_wide = false;
                    for (src_px, dst_px) in src_chunk
                        .chunks_exact(8)
                        .zip(dst_chunk.chunks_exact_mut(8))
                    {
                        for c in 0..3 {
                            let idx = c * 2;
                            let bits = rgb_lut[u16::from_le_bytes([src_px[idx], src_px[idx + 1]]) as usize];
                            dst_px[idx..idx + 2].copy_from_slice(&bits.to_le_bytes());
                        }
                        let a_bits = alpha_lut[u16::from_le_bytes([src_px[6], src_px[7]]) as usize];
                        if a_bits != 0x3c00 {
                            local_alpha_wide = true;
                        }
                        dst_px[6..8].copy_from_slice(&a_bits.to_le_bytes());
                    }
                    if local_alpha_wide {
                        alpha_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                });
            }
        });
        let alpha_wide = alpha_wide.load(std::sync::atomic::Ordering::Relaxed);
        let cached_alpha = OnceLock::new();
        let _ = cached_alpha.set(alpha_wide);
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
            alpha_wide,
            raw_host: None,
            lazy_blend: None,
            cached_tone_stats: Arc::new(std::sync::Mutex::new(None)),
            cached_alpha_wide: Arc::new(cached_alpha),
            cached_reduced_sources: Arc::new(std::sync::Mutex::new(Vec::new())),
        })
    }

    /// Construct directly from host-validated finite non-negative RGBA-f16 bytes
    /// (for RAW decodes generated via finite `u16_to_f16_lut` + unit alpha),
    /// eliminating the 360 MiB sanitize reallocation and LUT rescan.
    pub fn from_pre_sanitized(
        width: u32,
        height: u32,
        pixels: &[u8],
        encoding: SourceEncoding,
        alpha_wide: bool,
    ) -> Result<Self> {
        RenderExtent::source(width, height)?;
        ensure!(
            pixels.len() as u64 == u64::from(width) * u64::from(height) * 8,
            "source must contain exactly width * height * 8 RGBA f16 little-endian bytes"
        );
        let cached_alpha = OnceLock::new();
        let _ = cached_alpha.set(alpha_wide);
        Ok(Self {
            host: Arc::from(pixels),
            width,
            height,
            encoding,
            identity: (NEXT_SOURCE.fetch_add(1, Ordering::Relaxed), 1),
            mips: Vec::new(),
            reader: None,
            generation: 0,
            linear_mips: Vec::new(),
            alpha_wide,
            raw_host: None,
            lazy_blend: None,
            cached_tone_stats: Arc::new(std::sync::Mutex::new(None)),
            cached_alpha_wide: Arc::new(cached_alpha),
            cached_reduced_sources: Arc::new(std::sync::Mutex::new(Vec::new())),
        })
    }

    pub fn upload_proxies(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pool: &mut TexturePool,
    ) -> Result<()> {
        ensure!(self.mips.is_empty(), "source proxies already uploaded");
        // Under tight-VRAM export, skip uploading preview-only GPU mips for resident f16 sources
        // (bounded tiled export gathers directly from `self.host` and computes guide mips on demand).
        if pool.should_defer_preview_mips() && !self.is_f32() && !self.host.is_empty() {
            return Ok(());
        }
        let sync_each_mip = pool.is_pressure_or_export_active();
        let mut textures = Vec::new();
        let mut write = |key: TextureKey, bytes: &[u8], bpp: u32| -> Result<()> {
            let mut texture = pool.acquire(device, key)?;
            let upload_res = (|| -> Result<()> {
                const STRIP_ROWS: u32 = 512;
                let row_bytes = key.width as usize * bpp as usize;
                let mut y = 0u32;
                while y < key.height {
                    let strip_h = STRIP_ROWS.min(key.height - y);
                    let start = y as usize * row_bytes;
                    let end = (y + strip_h) as usize * row_bytes;
                    let mut transfer = pool.reserve_transfer((end - start) as u64)?;
                    queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &texture.texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d { x: 0, y, z: 0 },
                            aspect: wgpu::TextureAspect::All,
                        },
                        &bytes[start..end],
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(row_bytes as u32),
                            rows_per_image: Some(strip_h),
                        },
                        wgpu::Extent3d {
                            width: key.width,
                            height: strip_h,
                            depth_or_array_layers: 1,
                        },
                    );
                    let idx = queue.submit([]);
                    pool.confirm_upload(
                        std::slice::from_mut(&mut texture),
                        std::slice::from_mut(&mut transfer),
                    );
                    if sync_each_mip {
                        device.poll(wgpu::Maintain::WaitForSubmissionIndex(idx));
                    }
                    drop(transfer);
                    y += strip_h;
                }
                Ok(())
            })();
            textures.push(texture);
            upload_res
        };
        let result = (|| -> Result<()> {
            if self.is_f32() || !self.linear_mips.is_empty() {
                for mip in &self.linear_mips {
                    let upload = if self.is_f32() { mip.clone() } else { gpu_mips::narrow_upload(mip.clone()) };
                    let key = TextureKey { width: upload.width, height: upload.height, format: upload.format };
                    write(key, &upload.bytes, if self.is_f32() { 16 } else { 8 })?;
                }
                return Ok(());
            }
            ensure!(self.width.max(self.height) <= MAX_PROXY_DIMENSION,
                "large source upload requires bounded GPU source proxies");
            // Upload Mip 0 directly without a full-resolution `linear_level(0)` allocation:
            // LinearSrgb already sits in `self.host`, while GammaSrgb uses parallel LUT rows.
            let mip0_key = TextureKey { width: self.width, height: self.height, format: wgpu::TextureFormat::Rgba16Float };
            if self.encoding == SourceEncoding::LinearSrgb {
                write(mip0_key, &self.host, 8)?;
            } else {
                let mip0 = self.host_reduced_source(0, false)?;
                write(mip0_key, &mip0.bytes, 8)?;
            }
            if self.width > 1 || self.height > 1 {
                let first = self.host_reduced_source(1, true)?;
                let (mut width, mut height) = (first.width, first.height);
                let mut linear: Vec<[f32; 4]> =
                    bytemuck::cast_slice::<u8, [f32; 4]>(&first.bytes).to_vec();
                loop {
                    let key = TextureKey { width, height, format: wgpu::TextureFormat::Rgba16Float };
                    let bytes = pack_f16_rgba_parallel(&linear);
                    write(key, &bytes, 8)?;
                    if width == 1 && height == 1 { break; }
                    (linear, width, height) = downsample(&linear, width, height);
                }
            }
            Ok(())
        })();
        if let Err(error) = result {
            for texture in textures { pool.discard(texture); }
            return Err(error);
        }
        self.mips = textures;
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
        if !self.host.is_empty() && mip <= 10 {
            return self.host_reduced_source(mip, true);
        }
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
        if !(mip == 0 && self.encoding == SourceEncoding::LinearSrgb)
            && !self.host.is_empty()
            && mip <= 10
        {
            return self.host_reduced_source(mip, false);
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
        if !self.host.is_empty() && mip <= 10 {
            return self.host_reduced_source(mip, true);
        }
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

    pub(crate) fn host_reduced_source(&self, level: u32, wide: bool) -> Result<SourceUpload> {
        ensure!(
            !self.is_f32() && !self.host.is_empty() && level <= 10,
            "host reduced source requires resident f16 source and mip <= 10"
        );
        if level > 0 {
            if let Some((_, _, cached)) = self
                .cached_reduced_sources
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .iter()
                .find(|(l, w, _)| *l == level && *w == wide)
            {
                return Ok(cached.clone());
            }
        }
        let scale = 1usize << level;
        let out_w = self.width.div_ceil(scale as u32);
        let out_h = self.height.div_ceil(scale as u32);
        let bpp = if wide { 16usize } else { 8usize };
        let rgb_lut = f16_to_f32_lut(self.encoding == SourceEncoding::GammaSrgb);
        let alpha_lut = f16_to_f32_lut(false);
        let mut bytes: Arc<[u8]> =
            std::iter::repeat_n(0u8, out_w as usize * out_h as usize * bpp).collect();
        let out = Arc::get_mut(&mut bytes).unwrap();
        let w = self.width as usize;
        let h = self.height as usize;

        if level == 0 {
            let workers = std::thread::available_parallelism().map_or(1, usize::from).min(8);
            let pixels = w * h;
            let chunk_px = pixels.div_ceil(workers).max(1);
            std::thread::scope(|scope| {
                for (src_chunk, dst_chunk) in self
                    .host
                    .chunks(chunk_px * 8)
                    .zip(out.chunks_mut(chunk_px * bpp))
                {
                    scope.spawn(move || {
                        for (src, dst) in src_chunk.chunks_exact(8).zip(dst_chunk.chunks_exact_mut(bpp)) {
                            let px = [
                                rgb_lut[u16::from_le_bytes([src[0], src[1]]) as usize],
                                rgb_lut[u16::from_le_bytes([src[2], src[3]]) as usize],
                                rgb_lut[u16::from_le_bytes([src[4], src[5]]) as usize],
                                alpha_lut[u16::from_le_bytes([src[6], src[7]]) as usize],
                            ];
                            write_pixel_bytes(px, dst, wide);
                        }
                    });
                }
            });
        } else {
            const STRIP_OUT_ROWS: usize = 16;
            let workers=std::thread::available_parallelism().map_or(1,usize::from).min(8);
            let rows=(out_h as usize).div_ceil(workers).div_ceil(STRIP_OUT_ROWS)*STRIP_OUT_ROWS;
            std::thread::scope(|scope| {
            for (chunk_index,output) in out.chunks_mut(rows*out_w as usize*bpp).enumerate() {
            scope.spawn(move || {
            let start_row=chunk_index*rows;
            let end_row=(start_row+rows).min(out_h as usize);
            let mut y_out = start_row;
            while y_out < end_row {
                let y_out_end = (y_out + STRIP_OUT_ROWS).min(end_row);
                let src_y0 = y_out * scale;
                let src_y1 = (y_out_end * scale).min(h);
                let src_rows = src_y1 - src_y0;
                let row_slice = &self.host[src_y0 * w * 8..src_y1 * w * 8];
                let mut cur: Vec<[f32; 4]> = Vec::with_capacity(w * src_rows);
                for px_bytes in row_slice.chunks_exact(8) {
                    cur.push([
                        rgb_lut[u16::from_le_bytes([px_bytes[0], px_bytes[1]]) as usize],
                        rgb_lut[u16::from_le_bytes([px_bytes[2], px_bytes[3]]) as usize],
                        rgb_lut[u16::from_le_bytes([px_bytes[4], px_bytes[5]]) as usize],
                        alpha_lut[u16::from_le_bytes([px_bytes[6], px_bytes[7]]) as usize],
                    ]);
                }
                let (mut cw, mut ch) = (self.width, src_rows as u32);
                for _ in 0..level {
                    (cur, cw, ch) = downsample(&cur, cw, ch);
                }
                debug_assert_eq!(cw, out_w);
                debug_assert_eq!(ch as usize, y_out_end - y_out);
                let dst_start = (y_out-start_row) * out_w as usize * bpp;
                let dst_end = (y_out_end-start_row) * out_w as usize * bpp;
                for (px, dst) in cur
                    .into_iter()
                    .zip(output[dst_start..dst_end].chunks_exact_mut(bpp))
                {
                    write_pixel_bytes(px, dst, wide);
                }
                y_out = y_out_end;
            }
            });
            }
            });
        }
        let upload = SourceUpload {
            bytes,
            width: out_w,
            height: out_h,
            mip: level,
            encoding: SourceEncoding::LinearSrgb,
            format: if wide {
                wgpu::TextureFormat::Rgba32Float
            } else {
                wgpu::TextureFormat::Rgba16Float
            },
        };
        if level > 0 {
            let mut cache = self.cached_reduced_sources.lock().unwrap_or_else(|p| p.into_inner());
            if !cache.iter().any(|(l, w, _)| *l == level && *w == wide) {
                if cache.len() >= 2 {
                    cache.remove(0);
                }
                cache.push((level, wide, upload.clone()));
            }
        }
        Ok(upload)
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

fn f16_sanitize_u16_lut(alpha: bool) -> &'static [u16; 65536] {
    static RGB_SANITIZE: OnceLock<Box<[u16; 65536]>> = OnceLock::new();
    static ALPHA_SANITIZE: OnceLock<Box<[u16; 65536]>> = OnceLock::new();
    let cell = if alpha { &ALPHA_SANITIZE } else { &RGB_SANITIZE };
    cell.get_or_init(|| {
        let mut table = vec![0u16; 65536];
        let channel = if alpha { 3 } else { 0 };
        for (bits, slot) in table.iter_mut().enumerate() {
            let v = f16::from_bits(bits as u16).to_f32();
            *slot = f16::from_f32(sanitize(v, channel)).to_bits();
        }
        table.into_boxed_slice().try_into().unwrap()
    })
}

pub(crate) fn f16_linear_u16_lut(gamma: bool) -> &'static [u16; 65536] {
    static LINEAR_LUT: OnceLock<Box<[u16; 65536]>> = OnceLock::new();
    static GAMMA_LUT: OnceLock<Box<[u16; 65536]>> = OnceLock::new();
    let cell = if gamma { &GAMMA_LUT } else { &LINEAR_LUT };
    cell.get_or_init(|| {
        let f32_lut = f16_to_f32_lut(gamma);
        let mut table = vec![0u16; 65536];
        for (bits, slot) in table.iter_mut().enumerate() {
            *slot = f16::from_f32(f32_lut[bits].min(65504.0)).to_bits();
        }
        table.into_boxed_slice().try_into().unwrap()
    })
}

fn f16_to_f32_lut(gamma: bool) -> &'static [f32; 65536] {
    static LINEAR_LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    static GAMMA_LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    let cell = if gamma { &GAMMA_LUT } else { &LINEAR_LUT };
    cell.get_or_init(|| {
        let mut table = vec![0.0f32; 65536];
        for (bits, slot) in table.iter_mut().enumerate() {
            let v = f16::from_bits(bits as u16).to_f32();
            *slot = if gamma { gamma_to_linear(v) } else { v };
        }
        table.into_boxed_slice().try_into().unwrap()
    })
}

#[inline]
fn write_pixel_bytes(px: [f32; 4], dst: &mut [u8], wide: bool) {
    if wide {
        for (value, out) in px.into_iter().zip(dst.chunks_exact_mut(4)) {
            out.copy_from_slice(&value.to_le_bytes());
        }
    } else {
        for (value, out) in px.into_iter().zip(dst.chunks_exact_mut(2)) {
            out.copy_from_slice(&f16::from_f32(value.min(65504.0)).to_le_bytes());
        }
    }
}

pub(crate) fn pack_f16_rgba_parallel(pixels: &[[f32; 4]]) -> Vec<u8> {
    let mut out = vec![0u8; pixels.len() * 8];
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8);
    if pixels.len() >= 16384 && threads > 1 {
        let chunk_px = pixels.len().div_ceil(threads);
        std::thread::scope(|s| {
            for (src, dst) in pixels.chunks(chunk_px).zip(out.chunks_mut(chunk_px * 8)) {
                s.spawn(move || {
                    for (px, slot) in src.iter().zip(dst.chunks_exact_mut(8)) {
                        write_pixel_bytes(*px, slot, false);
                    }
                });
            }
        });
    } else {
        for (px, slot) in pixels.iter().zip(out.chunks_exact_mut(8)) {
            write_pixel_bytes(*px, slot, false);
        }
    }
    out
}

pub(crate) fn average(pixels: [[f32; 4]; 4]) -> [f32; 4] {
    std::array::from_fn(|c| (pixels[0][c] + pixels[1][c] + pixels[2][c] + pixels[3][c]) * 0.25)
}

pub(crate) fn downsample(input: &[[f32; 4]], width: u32, height: u32) -> (Vec<[f32; 4]>, u32, u32) {
    // SourceMip averages 2x2; source_bridge allocates ceil-half dimensions and repeats edges.
    let (out_w, out_h) = (width.div_ceil(2), height.div_ceil(2));
    let out_w_usize = out_w as usize;
    let out_h_usize = out_h as usize;
    let mut output = vec![[0.0f32; 4]; out_w_usize * out_h_usize];
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8);
    if out_h_usize >= 64 && out_w_usize * out_h_usize >= 16384 && threads > 1 {
        let chunk_rows = out_h_usize.div_ceil(threads);
        std::thread::scope(|s| {
            for (chunk_idx, out_chunk) in output.chunks_mut(chunk_rows * out_w_usize).enumerate() {
                let y_start = (chunk_idx * chunk_rows) as u32;
                s.spawn(move || {
                    for (local_y, row) in out_chunk.chunks_exact_mut(out_w_usize).enumerate() {
                        let y = y_start + local_y as u32;
                        let sy0 = (y * 2).min(height - 1) as usize * width as usize;
                        let sy1 = (y * 2 + 1).min(height - 1) as usize * width as usize;
                        for x in 0..out_w {
                            let sx0 = (x * 2).min(width - 1) as usize;
                            let sx1 = (x * 2 + 1).min(width - 1) as usize;
                            row[x as usize] = average([
                                input[sy0 + sx0],
                                input[sy0 + sx1],
                                input[sy1 + sx0],
                                input[sy1 + sx1],
                            ]);
                        }
                    }
                });
            }
        });
    } else {
        for y in 0..out_h {
            let sy0 = (y * 2).min(height - 1) as usize * width as usize;
            let sy1 = (y * 2 + 1).min(height - 1) as usize * width as usize;
            let dst = &mut output[y as usize * out_w_usize..(y as usize + 1) * out_w_usize];
            for x in 0..out_w {
                let sx0 = (x * 2).min(width - 1) as usize;
                let sx1 = (x * 2 + 1).min(width - 1) as usize;
                dst[x as usize] = average([
                    input[sy0 + sx0],
                    input[sy0 + sx1],
                    input[sy1 + sx0],
                    input[sy1 + sx1],
                ]);
            }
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

    #[test]
    fn host_reduced_source_matches_linear_level_bit_for_bit() {
        let (w, h) = (7u32, 5u32);
        let raw: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let f = (i as f32 + 0.5) / (w * h) as f32;
                [f, (1.0 - f).max(0.0), (f * 0.7).clamp(0.0, 1.0), if i % 3 == 0 { 0.5 } else { 1.0 }]
                    .into_iter()
                    .flat_map(|v| f16::from_f32(v).to_le_bytes())
            })
            .collect();
        let source = SourcePyramid::new(w, h, &raw, SourceEncoding::GammaSrgb).unwrap();
        for level in 0..=2 {
            let ref_px = source.linear_level(level);
            let fast_f32 = source.host_reduced_source(level, true).unwrap();
            let ref_f32: Vec<u8> = ref_px.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
            assert_eq!(&*fast_f32.bytes, &ref_f32, "f32 mismatch at level {level}");
            let fast_f16 = source.host_reduced_source(level, false).unwrap();
            let ref_f16: Vec<u8> = ref_px
                .iter()
                .flatten()
                .flat_map(|v| f16::from_f32(v.min(65504.0)).to_le_bytes())
                .collect();
            assert_eq!(&*fast_f16.bytes, &ref_f16, "f16 mismatch at level {level}");
        }
    }
}
