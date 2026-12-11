//! Image decode: RAW via LibRaw (decode + AHD demosaic + fixed daylight WB in one
//! pass, same library RawTherapee uses) and raster via image crate.
//! Output is RGBA f16; RAW is linear sRGB and raster remains display-encoded sRGB.
//!
//! M0 note: AHD is LibRaw's mid-quality demosaic. Higher-quality algorithms
//! (AMaZE/RCD, GPU port) are a planned optimization — reference:
//! RawTherapee rtengine/amaze_demosaic_RT.cc / rcd_demosaic.cc.

use anyhow::{Context, Result};
pub use pm_render_contract::SourceEncoding;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, Seek};
use std::path::Path;

pub const SOURCE_DECODER_REVISION: &str = "pm-engine-source-decode-v5";

/// IEC 61966-2-1 sRGB encoding for a linear-light component.
pub fn linear_to_srgb(value: f32) -> f32 {
    let value = value.max(0.0);
    if value <= 0.003_130_8 {
        12.92 * value
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

/// IEC 61966-2-1 sRGB decoding for a display-encoded component.
pub fn srgb_to_linear(value: f32) -> f32 {
    let value = value.max(0.0);
    if value <= 0.040_45 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ExifInfo {
    pub camera: String,
    pub lens: String,
    pub iso: String,
    pub aperture: String,
    pub shutter: String,
    pub focal: String,
    /// EXIF ExposureBiasValue (EV); darktable compensates this by default
    /// (compensate_exposure_bias). 0 when absent or not a RAW.
    #[serde(default)]
    pub exposure_bias: f32,
}

#[derive(Clone, Debug)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    /// RGBA f16 little-endian. See `encoding` for the transfer function.
    pub pixels_f16: Vec<u8>,
    pub encoding: SourceEncoding,
    pub as_shot_wb: Option<crate::raw::AsShotWb>,
    pub format: String,
    pub exif: ExifInfo,
}

impl DecodedImage {
    pub fn is_linear(&self) -> bool {
        self.encoding == SourceEncoding::LinearSrgb
    }
}

const RAW_EXTS: &[&str] = &[
    "arw", "cr2", "cr3", "nef", "nrw", "dng", "orf", "raf", "rw2", "pef", "srw", "x3f", "erf",
    "kdc", "mrw", "raw", "rwl", "iiq",
];

/// Stable decoder branch used for source fingerprinting.
pub fn source_decoder_route(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .and_then(|value| value.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    if RAW_EXTS.contains(&ext.as_str()) {
        "libraw"
    } else {
        "raster"
    }
}

fn encode_jpeg(rgb: &[u8], w: u32, h: u32, quality: u8) -> Result<Vec<u8>> {
    let mut out = std::io::Cursor::new(Vec::new());
    let enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, quality);
    image::ImageEncoder::write_image(enc, rgb, w, h, image::ExtendedColorType::Rgb8.into())?;
    Ok(out.into_inner())
}

fn thumbnail_cache_dir() -> Option<std::path::PathBuf> {
    if let Ok(explicit) = std::env::var("PM_THUMB_CACHE_DIR") {
        if !explicit.is_empty() {
            return Some(std::path::PathBuf::from(explicit));
        }
    }
    #[cfg(target_os = "macos")]
    {
        std::env::var_os("HOME").map(|h| {
            std::path::PathBuf::from(h)
                .join("Library")
                .join("Caches")
                .join("pixelmaster")
                .join("thumbs")
        })
    }
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("APPDATA"))
            .map(|d| std::path::PathBuf::from(d).join("pixelmaster").join("thumbs"))
    }
    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    {
        std::env::var_os("XDG_CACHE_HOME")
            .map(std::path::PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache")))
            .map(|d| d.join("pixelmaster").join("thumbs"))
    }
}

fn thumbnail_cache_key(path: &Path, max_dim: u32) -> Option<String> {
    let meta = std::fs::metadata(path).ok()?;
    let len = meta.len();
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| (d.as_secs(), d.subsec_nanos()))
        .unwrap_or((0, 0));
    let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    // 128-bit dual FNV-1a digest for collision-free, zero-dependency cache filenames.
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
            h2 = h2.wrapping_mul(0x0000_0100_0000_01b3) ^ (b as u64).wrapping_add(0x9e37);
        }
    };
    feed(b"v2-exif-fit");
    feed(canonical.to_string_lossy().as_bytes());
    feed(&len.to_le_bytes());
    feed(&mtime.0.to_le_bytes());
    feed(&mtime.1.to_le_bytes());
    feed(&max_dim.to_le_bytes());
    Some(format!("{h1:016x}{h2:016x}.jpg"))
}

struct ThumbGate {
    active: std::sync::Mutex<usize>,
    cv: std::sync::Condvar,
}

struct ThumbSlotGuard(&'static ThumbGate);

impl Drop for ThumbSlotGuard {
    fn drop(&mut self) {
        let mut active = self.0.active.lock().unwrap_or_else(|e| e.into_inner());
        *active = active.saturating_sub(1);
        drop(active);
        self.0.cv.notify_one();
    }
}

fn acquire_thumb_slot() -> ThumbSlotGuard {
    use std::sync::{Condvar, Mutex, OnceLock};
    const MAX_CONCURRENT_THUMBS: usize = 2;
    static GATE: OnceLock<ThumbGate> = OnceLock::new();
    let gate = GATE.get_or_init(|| ThumbGate {
        active: Mutex::new(0),
        cv: Condvar::new(),
    });
    let mut active = gate.active.lock().unwrap_or_else(|e| e.into_inner());
    while *active >= MAX_CONCURRENT_THUMBS {
        active = gate.cv.wait(active).unwrap_or_else(|e| e.into_inner());
    }
    *active += 1;
    ThumbSlotGuard(gate)
}

fn apply_exif_orientation(
    mut img: image::DynamicImage,
    orientation: u16,
) -> image::DynamicImage {
    if orientation != 1 {
        if let Some(ori) =
            image::metadata::Orientation::from_exif(orientation.min(u8::MAX as u16) as u8)
        {
            img.apply_orientation(ori);
        }
    }
    img
}

fn encode_oriented_jpeg_thumbnail(
    img: image::DynamicImage,
    orientation: u16,
    max_dim: u32,
) -> Result<Vec<u8>> {
    let oriented = apply_exif_orientation(img, orientation);
    let t = oriented.thumbnail(max_dim, max_dim).to_rgb8();
    encode_jpeg(t.as_raw(), t.width(), t.height(), 82)
}

fn fit_embedded_jpeg_thumbnail(jpg: Vec<u8>, max_dim: u32) -> Result<Vec<u8>> {
    let orientation = read_source_orientation(&mut std::io::Cursor::new(&jpg));
    let dims = image::ImageReader::with_format(std::io::Cursor::new(&jpg), image::ImageFormat::Jpeg)
        .into_dimensions()
        .ok();
    if orientation == 1 && dims.is_some_and(|(w, h)| w.max(h) <= max_dim) {
        return Ok(jpg);
    }
    let img = image::ImageReader::with_format(std::io::Cursor::new(&jpg), image::ImageFormat::Jpeg)
        .decode()?;
    encode_oriented_jpeg_thumbnail(img, orientation, max_dim)
}

/// Small JPEG thumbnail for a photo path with persistent cross-platform disk caching.
/// RAW: embedded preview first (resized to `max_dim`), full background decode as fallback.
pub fn thumbnail(path: &Path, max_dim: u32) -> Result<Vec<u8>> {
    let cache_path = thumbnail_cache_dir()
        .zip(thumbnail_cache_key(path, max_dim))
        .map(|(dir, key)| dir.join(key));
    if let Some(cp) = &cache_path {
        if let Ok(bytes) = std::fs::read(cp) {
            if bytes.len() > 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
                return Ok(bytes);
            }
        }
    }
    let max_dim = max_dim.max(1);
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    let jpg = if RAW_EXTS.contains(&ext.as_str()) {
        // Isolate fast camera-embedded JPEG extraction from the heavy full-RAW decode gate.
        let slot = acquire_thumb_slot();
        if let Some(jpg) = crate::raw::extract_thumb_jpeg(path) {
            let fitted = fit_embedded_jpeg_thumbnail(jpg, max_dim)?;
            drop(slot);
            fitted
        } else {
            drop(slot);
            let (d, _) = pm_render_contract::memory::in_background(|| decode_file_with_meta(path))?;
            let scale = (d.width.max(d.height) + max_dim - 1) / max_dim;
            let (tw, th) = (d.width / scale, d.height / scale);
            let px = &d.pixels_f16;
            let mut rgb = vec![0u8; (tw * th * 3) as usize];
            for y in 0..th {
                for x in 0..tw {
                    let sx = ((x * scale).min(d.width - 1)) as usize;
                    let sy = ((y * scale).min(d.height - 1)) as usize;
                    let si = (sy * d.width as usize + sx) * 8;
                    let di = ((y * tw + x) * 3) as usize;
                    for c in 0..3 {
                        let v = half::f16::from_le_bytes([px[si + c * 2], px[si + c * 2 + 1]]).to_f32();
                        // LibRaw fallback pixels are linear; JPEG previews are display sRGB.
                        rgb[di + c] = (linear_to_srgb(v.clamp(0.0, 1.0)) * 255.0).round() as u8;
                    }
                }
            }
            encode_jpeg(&rgb, tw, th, 82)?
        }
    } else {
        let _slot = acquire_thumb_slot();
        pm_render_contract::memory::in_background(|| -> Result<Vec<u8>> {
            let _permit = decode_permit();
            let bytes = std::fs::read(path)?;
            let orientation = read_source_orientation(&mut std::io::Cursor::new(&bytes));
            let img = image::ImageReader::new(std::io::Cursor::new(&bytes))
                .with_guessed_format()?
                .decode()?;
            encode_oriented_jpeg_thumbnail(img, orientation, max_dim)
        })?
    };
    if let Some(cp) = cache_path {
        if let Some(parent) = cp.parent() {
            if std::fs::create_dir_all(parent).is_ok() {
                let tmp = cp.with_extension(format!("tmp.{}", std::process::id()));
                if std::fs::write(&tmp, &jpg).is_ok() {
                    let _ = std::fs::rename(&tmp, &cp);
                }
            }
        }
    }
    Ok(jpg)
}

pub fn decode_file(path: &Path) -> Result<DecodedImage> {
    decode_file_with_route(path, path)
}

/// Decode `path` and return RAW camera calibration metadata without acquiring a nested decode permit.
/// Callers (`RawDecodeCoordinator`, `decode_file_with_meta`) hold a single outer permit (`M2`).
pub fn decode_file_with_meta_unlocked(
    path: &Path,
    route_hint: &Path,
) -> Result<(DecodedImage, Option<crate::dcp::RawColorMeta>)> {
    let exif = read_exif(path);
    if source_decoder_route(route_hint) == "libraw" {
        decode_raw_with_meta(path, exif).context("RAW decode failed for pinned input")
    } else {
        Ok((decode_raster(path, exif)?, None))
    }
}

/// Decode `path` and also return RAW camera calibration metadata (`RawColorMeta`)
/// when decoded via LibRaw so `.dcp` camera profiles can be evaluated without re-decoding.
pub fn decode_file_with_meta(path: &Path) -> Result<(DecodedImage, Option<crate::dcp::RawColorMeta>)> {
    let _permit = decode_permit();
    decode_file_with_meta_unlocked(path, path)
}

/// Decode bytes exposed at `path` while selecting the decoder from `route_hint`.
/// This lets qualification tools decode an immutable `/proc/.../fd/...` snapshot
/// without losing the original filename's RAW/raster route.
pub fn decode_file_with_route(path: &Path, route_hint: &Path) -> Result<DecodedImage> {
    let _permit = decode_permit();
    decode_file_with_meta_unlocked(path, route_hint).map(|(img, _)| img)
}

fn decode_permit() -> pm_render_contract::memory::Permit<'static> {
    use pm_render_contract::memory;
    // Dimensions may require the RAW decoder itself. Reserve its whole decode
    // share before opening it, rather than assuming a small compressed file is
    // a small image. Upstream urgent foreground / waiting background semantics.
    let bytes=memory::decode_share(memory::budget());
    if memory::is_background() {memory::work_gate().acquire(bytes)}
    else {memory::work_gate().acquire_urgent(bytes)}
}

/// Read EXIF orientation without decoding pixels. Missing or invalid tags use normal orientation.
pub fn read_source_orientation<R: BufRead + Seek>(reader: &mut R) -> u16 {
    exif::Reader::new()
        .read_from_container(reader)
        .ok()
        .and_then(|exif| {
            exif.get_field(exif::Tag::Orientation, exif::In::PRIMARY)
                .and_then(|field| field.value.get_uint(0))
        })
        .filter(|orientation| (1..=8).contains(orientation))
        .map(|orientation| orientation as u16)
        .unwrap_or(1)
}

fn read_exif(path: &Path) -> ExifInfo {
    let Ok(file) = std::fs::File::open(path) else {
        return ExifInfo::default();
    };
    let mut reader = std::io::BufReader::new(file);
    let Ok(exif) = exif::Reader::new().read_from_container(&mut reader) else {
        return ExifInfo::default();
    };
    let get = |tag: exif::Tag| {
        exif.get_field(tag, exif::In::PRIMARY)
            .map(|f| f.display_value().with_unit(&exif).to_string())
            .unwrap_or_default()
    };
    let bias = match exif
        .get_field(exif::Tag::ExposureBiasValue, exif::In::PRIMARY)
        .map(|field| &field.value)
    {
        Some(exif::Value::SRational(values)) => values
            .first()
            .map(|value| value.to_f64() as f32)
            .unwrap_or(0.0),
        _ => 0.0,
    };
    ExifInfo {
        camera: get(exif::Tag::Model),
        lens: get(exif::Tag::LensModel),
        iso: get(exif::Tag::PhotographicSensitivity),
        aperture: get(exif::Tag::FNumber),
        shutter: get(exif::Tag::ExposureTime),
        focal: get(exif::Tag::FocalLength),
        exposure_bias: bias,
    }
}

fn decode_raw(path: &Path, exif: ExifInfo) -> Result<DecodedImage> {
    decode_raw_with_meta(path, exif).map(|(img, _)| img)
}

fn u16_to_f16_lut() -> &'static [u16] {
    static LUT: std::sync::OnceLock<Box<[u16]>> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        (0..=u16::MAX)
            .map(|v| half::f16::from_f32(v as f32 / 65535.0).to_bits())
            .collect::<Vec<_>>()
            .into_boxed_slice()
    })
}

fn u8_to_f16_lut() -> &'static [u16; 256] {
    static LUT: std::sync::OnceLock<[u16; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        std::array::from_fn(|v| half::f16::from_f32(v as f32 / 255.0).to_bits())
    })
}

fn decode_worker_count() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, 8)
}

fn decode_raw_with_meta(
    path: &Path,
    exif: ExifInfo,
) -> Result<(DecodedImage, Option<crate::dcp::RawColorMeta>)> {
    let raw = crate::raw::develop(path)?;
    let (w, h) = (raw.width as usize, raw.height as usize);
    // LibRaw 旋转输出可能包含传感器遮蔽区黑边（本样本左侧 8.4%）——自动裁剪：
    // 只裁整行/整列都低于近黑阈值的部分，暗光照片的真实暗部不受影响。
    let (x0, y0, x1, y1) = crop_bounds(&raw.rgb16, w, h);
    let (cw, ch) = (x1 - x0, y1 - y0);
    // RGB u16 (linear sRGB) -> RGBA f16 via cached 128 KiB LUT in parallel row stripes.
    let lut = u16_to_f16_lut();
    let one = half::f16::from_f32(1.0).to_le_bytes();
    let mut out = vec![0u8; cw * ch * 8];
    let row_bytes = cw * 8;
    let threads = decode_worker_count();
    let rows_per_chunk = (ch / threads).max(1);
    std::thread::scope(|scope| {
        for (chunk_idx, out_chunk) in out.chunks_mut(rows_per_chunk * row_bytes).enumerate() {
            let start_row = chunk_idx * rows_per_chunk;
            let rgb16 = &raw.rgb16;
            scope.spawn(move || {
                for (dy, dst_row) in out_chunk.chunks_exact_mut(row_bytes).enumerate() {
                    let src_row = &rgb16[((y0 + start_row + dy) * w + x0) * 3..];
                    for (x, dst_px) in dst_row.chunks_exact_mut(8).enumerate() {
                        let s = x * 3;
                        let r = lut[src_row[s] as usize].to_le_bytes();
                        let g = lut[src_row[s + 1] as usize].to_le_bytes();
                        let b = lut[src_row[s + 2] as usize].to_le_bytes();
                        dst_px[0] = r[0];
                        dst_px[1] = r[1];
                        dst_px[2] = g[0];
                        dst_px[3] = g[1];
                        dst_px[4] = b[0];
                        dst_px[5] = b[1];
                        dst_px[6] = one[0];
                        dst_px[7] = one[1];
                    }
                }
            });
        }
    });
    let camera = format!("{} {}", raw.make, raw.model).trim().to_string();
    let meta = crate::dcp::RawColorMeta {
        make: raw.make.clone(),
        model: raw.model.clone(),
        rgb_cam: raw.rgb_cam,
    };
    let decoded = DecodedImage {
        width: cw as u32,
        height: ch as u32,
        pixels_f16: out,
        encoding: SourceEncoding::LinearSrgb,
        as_shot_wb: raw.as_shot_wb,
        format: format!("RAW · {camera}"),
        exif: ExifInfo {
            camera: if exif.camera.is_empty() {
                camera
            } else {
                exif.camera
            },
            exposure_bias: exif.exposure_bias,
            ..exif
        },
    };
    Ok((decoded, Some(meta)))
}

/// Recover the exact existing decoder's oriented black-border crop for a Bayer
/// denoise job. No alternate RGB development or inferred centered crop is used.
pub fn acquire_bayer_for_source(path:&Path,source_width:u32,source_height:u32)->Result<(crate::raw::BayerRaw,[u32;4])> {
    let sensor=crate::raw::acquire_bayer(path)?;
    let developed=crate::raw::develop(path)?;
    let expected=if sensor.orientation&4!=0 {(sensor.height,sensor.width)} else {(sensor.width,sensor.height)};
    anyhow::ensure!((developed.width,developed.height)==expected,"LibRaw developed extent differs from the Bayer orientation");
    let (x0,y0,x1,y1)=crop_bounds(&developed.rgb16,developed.width as usize,developed.height as usize);
    let crop=[x0 as u32,y0 as u32,(x1-x0) as u32,(y1-y0) as u32];
    anyhow::ensure!((crop[2],crop[3])==(source_width,source_height),"Bayer source crop differs from the loaded photograph");
    Ok((sensor,crop))
}

/// Find content bounds, cropping rows/cols that are entirely near-black
/// (LibRaw rotation can leave masked-sensor bars inside the frame).
fn crop_bounds(rgb: &[u16], w: usize, h: usize) -> (usize, usize, usize, usize) {
    // Exact linear-light equivalent of the former 600/65535 display-sRGB threshold.
    const BLACK: u16 = 47;
    let row_black = |y: usize| {
        (0..w).step_by(2).all(|x| {
            let i = (y * w + x) * 3;
            rgb[i] < BLACK && rgb[i + 1] < BLACK && rgb[i + 2] < BLACK
        })
    };
    let col_black = |x: usize| {
        (0..h).step_by(2).all(|y| {
            let i = (y * w + x) * 3;
            rgb[i] < BLACK && rgb[i + 1] < BLACK && rgb[i + 2] < BLACK
        })
    };
    let x0 = (0..w / 4).find(|&x| !col_black(x)).unwrap_or(0);
    let x1 = (3 * w / 4..w)
        .rev()
        .find(|&x| !col_black(x))
        .map(|x| x + 1)
        .unwrap_or(w);
    let y0 = (0..h / 4).find(|&y| !row_black(y)).unwrap_or(0);
    let y1 = (3 * h / 4..h)
        .rev()
        .find(|&y| !row_black(y))
        .map(|y| y + 1)
        .unwrap_or(h);
    (x0, y0, x1.max(x0 + 256), y1.max(y0 + 256))
}

fn parallel_encode_f16<S: Sync>(
    out: &mut [u8],
    src: &[S],
    src_lanes: usize,
    write_px: impl Fn(&[S], &mut [u8]) + Sync,
) {
    let total_px = out.len() / 8;
    if total_px == 0 {
        return;
    }
    let threads = decode_worker_count();
    let px_per_chunk = total_px.div_ceil(threads).max(1);
    std::thread::scope(|scope| {
        for (chunk_idx, out_chunk) in out.chunks_mut(px_per_chunk * 8).enumerate() {
            let src_start = chunk_idx * px_per_chunk * src_lanes;
            let src_len = (out_chunk.len() / 8) * src_lanes;
            let src_chunk = &src[src_start..src_start + src_len];
            let write_px = &write_px;
            scope.spawn(move || {
                for (src_px, dst_px) in src_chunk
                    .chunks_exact(src_lanes)
                    .zip(out_chunk.chunks_exact_mut(8))
                {
                    write_px(src_px, dst_px);
                }
            });
        }
    });
}

fn decode_raster(path: &Path, exif: ExifInfo) -> Result<DecodedImage> {
    let bytes = std::fs::read(path)?;
    let orientation = read_source_orientation(&mut std::io::Cursor::new(&bytes));
    let decoded = image::ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()?
        .decode()?;
    let img = apply_exif_orientation(decoded, orientation);
    let (w, h) = (img.width(), img.height());
    let total_px = w as usize * h as usize;
    let mut out = vec![0u8; total_px * 8];
    match img {
        image::DynamicImage::ImageRgb8(rgb) => {
            let lut = u8_to_f16_lut();
            let one = half::f16::from_f32(1.0).to_le_bytes();
            parallel_encode_f16(&mut out, rgb.as_raw(), 3, |src_px, dst_px| {
                let r = lut[src_px[0] as usize].to_le_bytes();
                let g = lut[src_px[1] as usize].to_le_bytes();
                let b = lut[src_px[2] as usize].to_le_bytes();
                dst_px[0] = r[0];
                dst_px[1] = r[1];
                dst_px[2] = g[0];
                dst_px[3] = g[1];
                dst_px[4] = b[0];
                dst_px[5] = b[1];
                dst_px[6] = one[0];
                dst_px[7] = one[1];
            });
        }
        image::DynamicImage::ImageRgba8(rgba) => {
            let lut = u8_to_f16_lut();
            parallel_encode_f16(&mut out, rgba.as_raw(), 4, |src_px, dst_px| {
                for c in 0..4 {
                    let b = lut[src_px[c] as usize].to_le_bytes();
                    dst_px[c * 2] = b[0];
                    dst_px[c * 2 + 1] = b[1];
                }
            });
        }
        other => {
            let rgba = other.to_rgba32f();
            parallel_encode_f16(&mut out, rgba.as_raw(), 4, |src_px, dst_px| {
                for c in 0..4 {
                    let b = half::f16::from_f32(src_px[c]).to_le_bytes();
                    dst_px[c * 2] = b[0];
                    dst_px[c * 2 + 1] = b[1];
                }
            });
        }
    }
    Ok(DecodedImage {
        width: w,
        height: h,
        pixels_f16: out,
        encoding: SourceEncoding::GammaSrgb,
        as_shot_wb: None,
        format: "Raster".into(),
        exif,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;
    use sha2::{Digest, Sha256};

    #[derive(Debug, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    struct RawGoldenManifest {
        decoder_revision: String,
        cases: Vec<RawGoldenCase>,
    }

    #[derive(Debug, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    struct RawGoldenCase {
        file: String,
        sha256: String,
        width: u32,
        height: u32,
        as_shot_kelvin: f32,
        as_shot_kelvin_tolerance: f32,
        as_shot_tint: f32,
        as_shot_tint_tolerance: f32,
        median_luma: f32,
        median_luma_tolerance: f32,
        max_clipped_fraction: f32,
    }

    fn raw_stats(decoded: &DecodedImage) -> (f32, f32) {
        let pixel_count = decoded.width as usize * decoded.height as usize;
        let stride = (pixel_count / 65_536).max(1);
        let mut samples = Vec::with_capacity(pixel_count / stride + 1);
        let mut clipped = 0usize;
        for pixel in (0..pixel_count).step_by(stride) {
            let offset = pixel * 8;
            let mut rgb = [0.0f32; 3];
            for channel in 0..3 {
                rgb[channel] = half::f16::from_le_bytes([
                    decoded.pixels_f16[offset + channel * 2],
                    decoded.pixels_f16[offset + channel * 2 + 1],
                ])
                .to_f32();
            }
            clipped += usize::from(rgb.iter().any(|value| *value >= 0.999));
            samples.push(rgb[0] * 0.2126 + rgb[1] * 0.7152 + rgb[2] * 0.0722);
        }
        samples.sort_unstable_by(f32::total_cmp);
        (
            samples[samples.len() / 2],
            clipped as f32 / samples.len() as f32,
        )
    }

    #[test]
    fn repository_arw_decodes_as_scene_linear_without_forced_clipping() {
        let local = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../example-arw/DSC08947.ARW");
        let path = if let Some(configured) = std::env::var_os("PM_RAW_CORPUS") {
            let configured = std::path::PathBuf::from(configured);
            if configured.is_dir() {
                eprintln!("PM_RAW_CORPUS directory is covered by the strict manifest test");
                return;
            }
            assert!(
                configured.is_file(),
                "PM_RAW_CORPUS must point to a RAW file or manifested corpus directory: {}",
                configured.display()
            );
            configured
        } else if local.is_file() {
            local
        } else {
            eprintln!("PM_RAW_CORPUS unset; real RAW integration test explicitly skipped");
            return;
        };
        let decoded = decode_file(&path).expect("configured RAW should decode");
        assert_eq!(decoded.encoding, SourceEncoding::LinearSrgb);
        let as_shot = decoded
            .as_shot_wb
            .expect("ARW should expose camera WB metadata");
        assert!((2000.0..=12000.0).contains(&as_shot.kelvin), "{as_shot:?}");
        assert!((-100.0..=100.0).contains(&as_shot.tint), "{as_shot:?}");
        assert!(decoded.width >= 4000 && decoded.height >= 6000);
        assert_eq!(
            decoded.pixels_f16.len(),
            decoded.width as usize * decoded.height as usize * 8
        );

        let (median, clipped_fraction) = raw_stats(&decoded);
        assert!(median < 0.35, "linear median unexpectedly bright: {median}");
        assert!(
            clipped_fraction < 0.01,
            "no-auto-bright RAW has excessive clipping: {clipped_fraction}"
        );
    }

    #[test]
    fn configured_raw_golden_corpus_matches_manifest() {
        let Some(configured) = std::env::var_os("PM_RAW_CORPUS") else {
            eprintln!("PM_RAW_CORPUS unset; strict RAW golden corpus test explicitly skipped");
            return;
        };
        let root = std::path::PathBuf::from(configured);
        if !root.is_dir() {
            eprintln!("PM_RAW_CORPUS is a single file; strict manifest test explicitly skipped");
            return;
        }
        let root = root
            .canonicalize()
            .expect("RAW corpus directory must be readable");
        let manifest_path = root.join("manifest.json");
        let manifest_bytes = std::fs::read(&manifest_path).unwrap_or_else(|error| {
            panic!(
                "configured RAW corpus requires {}: {error}",
                manifest_path.display()
            )
        });
        let manifest: RawGoldenManifest = serde_json::from_slice(&manifest_bytes)
            .expect("RAW corpus manifest must match the documented schema");
        assert_eq!(
            manifest.decoder_revision, SOURCE_DECODER_REVISION,
            "RAW golden values must be regenerated after a decoder-contract revision"
        );
        assert!(
            !manifest.cases.is_empty(),
            "RAW corpus manifest has no cases"
        );

        for case in manifest.cases {
            assert!(
                case.sha256.len() == 64 && case.sha256.bytes().all(|byte| byte.is_ascii_hexdigit()),
                "{} has an invalid SHA-256",
                case.file
            );
            assert!(
                case.width >= 256 && case.height >= 256,
                "{} has implausible dimensions",
                case.file
            );
            assert!(
                case.as_shot_kelvin.is_finite()
                    && (1500.0..=25000.0).contains(&case.as_shot_kelvin),
                "{} has an invalid as-shot Kelvin",
                case.file
            );
            assert!(
                case.as_shot_kelvin_tolerance.is_finite()
                    && (0.0..=250.0).contains(&case.as_shot_kelvin_tolerance),
                "{} Kelvin tolerance must be within 0..=250K",
                case.file
            );
            assert!(
                case.as_shot_tint.is_finite() && (-100.0..=100.0).contains(&case.as_shot_tint),
                "{} has an invalid as-shot tint",
                case.file
            );
            assert!(
                case.as_shot_tint_tolerance.is_finite()
                    && (0.0..=5.0).contains(&case.as_shot_tint_tolerance),
                "{} tint tolerance must be within 0..=5",
                case.file
            );
            assert!(
                case.median_luma.is_finite() && (0.0..=1.0).contains(&case.median_luma),
                "{} has an invalid median luma",
                case.file
            );
            assert!(
                case.median_luma_tolerance.is_finite()
                    && (0.0..=0.02).contains(&case.median_luma_tolerance),
                "{} median-luma tolerance must be within 0..=0.02",
                case.file
            );
            assert!(
                case.max_clipped_fraction.is_finite()
                    && (0.0..=0.05).contains(&case.max_clipped_fraction),
                "{} clipped-fraction limit must be within 0..=0.05",
                case.file
            );
            let candidate = root
                .join(&case.file)
                .canonicalize()
                .unwrap_or_else(|error| {
                    panic!("RAW golden file {} is unreadable: {error}", case.file)
                });
            assert!(
                candidate.starts_with(&root),
                "RAW golden file escapes corpus root: {}",
                case.file
            );
            assert_eq!(
                source_decoder_route(&candidate),
                "libraw",
                "RAW golden case must use a supported RAW extension: {}",
                case.file
            );
            let bytes = std::fs::read(&candidate).expect("RAW golden file must be readable");
            let digest = format!("{:x}", Sha256::digest(&bytes));
            assert_eq!(
                digest.to_ascii_lowercase(),
                case.sha256.to_ascii_lowercase(),
                "RAW golden asset hash changed: {}",
                case.file
            );
            let decoded = decode_file(&candidate).unwrap_or_else(|error| {
                panic!("RAW golden decode failed for {}: {error}", case.file)
            });
            assert_eq!(
                decoded.encoding,
                SourceEncoding::LinearSrgb,
                "{}",
                case.file
            );
            assert_eq!(
                (decoded.width, decoded.height),
                (case.width, case.height),
                "{}",
                case.file
            );
            assert_eq!(
                decoded.pixels_f16.len(),
                decoded.width as usize * decoded.height as usize * 8,
                "{}",
                case.file
            );
            let as_shot = decoded
                .as_shot_wb
                .unwrap_or_else(|| panic!("RAW golden lacks as-shot WB: {}", case.file));
            assert!(
                (as_shot.kelvin - case.as_shot_kelvin).abs() <= case.as_shot_kelvin_tolerance,
                "{} as-shot Kelvin drifted: expected {} +/- {}, got {}",
                case.file,
                case.as_shot_kelvin,
                case.as_shot_kelvin_tolerance,
                as_shot.kelvin
            );
            assert!(
                (as_shot.tint - case.as_shot_tint).abs() <= case.as_shot_tint_tolerance,
                "{} as-shot tint drifted: expected {} +/- {}, got {}",
                case.file,
                case.as_shot_tint,
                case.as_shot_tint_tolerance,
                as_shot.tint
            );
            let (median, clipped_fraction) = raw_stats(&decoded);
            assert!(
                (median - case.median_luma).abs() <= case.median_luma_tolerance,
                "{} median luma drifted: expected {} +/- {}, got {}",
                case.file,
                case.median_luma,
                case.median_luma_tolerance,
                median
            );
            assert!(
                clipped_fraction <= case.max_clipped_fraction,
                "{} clipped fraction {} exceeds {}",
                case.file,
                clipped_fraction,
                case.max_clipped_fraction
            );
        }
    }

    #[test]
    #[ignore = "developer utility: prints one manifest case for a licensed RAW file"]
    fn print_raw_golden_manifest_case() {
        let path = std::env::var_os("PM_RAW_CORPUS")
            .map(std::path::PathBuf::from)
            .expect("set PM_RAW_CORPUS to one RAW file");
        assert!(path.is_file(), "PM_RAW_CORPUS must be one RAW file");
        let bytes = std::fs::read(&path).expect("RAW file must be readable");
        let decoded = decode_file(&path).expect("RAW file must decode");
        let as_shot = decoded.as_shot_wb.expect("RAW file must expose as-shot WB");
        let (median_luma, clipped_fraction) = raw_stats(&decoded);
        let case = serde_json::json!({
            "file": path.file_name().and_then(|name| name.to_str()).expect("UTF-8 file name"),
            "sha256": format!("{:x}", Sha256::digest(&bytes)),
            "width": decoded.width,
            "height": decoded.height,
            "asShotKelvin": as_shot.kelvin,
            "asShotKelvinTolerance": 75.0,
            "asShotTint": as_shot.tint,
            "asShotTintTolerance": 1.0,
            "medianLuma": median_luma,
            "medianLumaTolerance": 0.005,
            "maxClippedFraction": (clipped_fraction + 0.001).max(0.01),
        });
        println!("{}", serde_json::to_string_pretty(&case).unwrap());
    }

    fn jpeg_with_exif_orientation(width: u32, height: u32, orientation: u16) -> Vec<u8> {
        let mut rgb = vec![0u8; (width * height * 3) as usize];
        // Paint top-left pixel red, top-right green, bottom-left blue, bottom-right white.
        for y in 0..height {
            for x in 0..width {
                let i = ((y * width + x) * 3) as usize;
                let color = match (x < width / 2, y < height / 2) {
                    (true, true) => [255, 0, 0],
                    (false, true) => [0, 255, 0],
                    (true, false) => [0, 0, 255],
                    (false, false) => [255, 255, 255],
                };
                rgb[i..i + 3].copy_from_slice(&color);
            }
        }
        let raw_jpg = encode_jpeg(&rgb, width, height, 100).expect("encode jpeg");
        // Insert minimal TIFF/EXIF APP1 header right after SOI (FF D8).
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"Exif\0\0");
        tiff.extend_from_slice(b"MM\x00\x2a\x00\x00\x00\x08");
        tiff.extend_from_slice(&1u16.to_be_bytes());
        tiff.extend_from_slice(&0x0112u16.to_be_bytes());
        tiff.extend_from_slice(&3u16.to_be_bytes()); // SHORT
        tiff.extend_from_slice(&1u32.to_be_bytes());
        tiff.extend_from_slice(&orientation.to_be_bytes());
        tiff.extend_from_slice(&0u16.to_be_bytes());
        tiff.extend_from_slice(&0u32.to_be_bytes());
        let app1_len = (tiff.len() + 2) as u16;
        let mut out = Vec::with_capacity(raw_jpg.len() + tiff.len() + 4);
        out.extend_from_slice(&raw_jpg[..2]);
        out.push(0xFF);
        out.push(0xE1);
        out.extend_from_slice(&app1_len.to_be_bytes());
        out.extend_from_slice(&tiff);
        out.extend_from_slice(&raw_jpg[2..]);
        out
    }

    #[test]
    fn decode_raster_applies_exif_orientation() {
        let dir = tempfile_test_dir("pm_decode_exif");
        let path = dir.join("orient6.jpg");
        std::fs::write(&path, jpeg_with_exif_orientation(16, 8, 6)).unwrap();
        let decoded = decode_file(&path).unwrap();
        // 16x8 rotated 90 deg CW becomes 8x16, and original top-left (red) moves to top-right.
        assert_eq!((decoded.width, decoded.height), (8, 16));
        let top_right = ((0 * decoded.width + (decoded.width - 1)) * 8) as usize;
        let r = half::f16::from_le_bytes([decoded.pixels_f16[top_right], decoded.pixels_f16[top_right + 1]]).to_f32();
        let g = half::f16::from_le_bytes([decoded.pixels_f16[top_right + 2], decoded.pixels_f16[top_right + 3]]).to_f32();
        assert!(r > 0.8 && g < 0.2, "expected rotated red at top-right, got r={r} g={g}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn thumbnail_caps_max_dim_and_applies_exif_orientation() {
        let dir = tempfile_test_dir("pm_thumb_exif");
        let path = dir.join("large_orient6.jpg");
        std::fs::write(&path, jpeg_with_exif_orientation(600, 300, 6)).unwrap();
        let thumb_bytes = thumbnail(&path, 160).unwrap();
        let thumb_img = image::ImageReader::with_format(
            std::io::Cursor::new(&thumb_bytes),
            image::ImageFormat::Jpeg,
        )
        .decode()
        .unwrap();
        assert!(thumb_img.width().max(thumb_img.height()) <= 160);
        assert!(thumb_img.height() > thumb_img.width(), "expected portrait after 90 CW rotation");
        assert_eq!(
            read_source_orientation(&mut std::io::Cursor::new(&thumb_bytes)),
            1
        );
        let _ = std::fs::remove_dir_all(dir);
    }

    fn tempfile_test_dir(prefix: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("{prefix}_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        dir
    }
}
