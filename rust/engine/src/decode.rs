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

pub const SOURCE_DECODER_REVISION: &str = "pm-engine-source-decode-v6";

/// IEC 61966-2-1 sRGB encoding that keeps scene highlights above 1.
pub fn linear_to_srgb(value: f32) -> f32 {
    encode_srgb(value.max(0.0))
}

/// Display transfer for a normalized component. Clamp before the curve to
/// preserve signed zero and propagate NaN, unlike the scene-light entry point.
#[inline]
pub fn linear_to_srgb_clamped(value: f32) -> f32 {
    encode_srgb(value.clamp(0.0, 1.0))
}

#[inline]
fn encode_srgb(value: f32) -> f32 {
    if value <= 0.003_130_8 {
        12.92 * value
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}

/// IEC 61966-2-1 sRGB decoding that keeps extended-range highlights.
pub fn srgb_to_linear(value: f32) -> f32 {
    decode_srgb(value.max(0.0))
}

/// Decode a normalized sRGB component with the same input policy as
/// [`linear_to_srgb_clamped`].
#[inline]
pub(crate) fn srgb_to_linear_clamped(value: f32) -> f32 {
    decode_srgb(value.clamp(0.0, 1.0))
}

#[inline]
fn decode_srgb(value: f32) -> f32 {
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
    pub optical: Option<crate::optical::RawOpticalMeta>,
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

/// Import filters are deliberately narrower than the decoder's raster fallback.
pub fn photo_extensions() -> impl Iterator<Item = &'static str> {
    const RASTER_EXTS: &[&str] = &["jpg", "jpeg", "png", "tif", "tiff", "webp"];
    RASTER_EXTS.iter().chain(RAW_EXTS).copied()
}

/// Used by directory scans. A matching suffix does not guarantee a valid file.
pub fn is_supported_photo_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| photo_extensions().any(|known| known.eq_ignore_ascii_case(ext)))
}

/// Route hint for an unopened photo. Prefer decoded metadata once available.
pub fn is_raw_path(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| RAW_EXTS.iter().any(|known| known.eq_ignore_ascii_case(ext)))
}

/// Stable decoder branch used for source fingerprinting.
pub fn source_decoder_route(path: &Path) -> &'static str {
    if is_raw_path(path) {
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
    const MAX_CONCURRENT_THUMBS: usize = 4;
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

fn decode_thumbnail_pixels(bytes: &[u8], max_dim: u32) -> Result<image::DynamicImage> {
    #[cfg(feature = "turbo")]
    if bytes.starts_with(&[0xff, 0xd8]) {
        if let Some(scaled) = scaled_jpeg(bytes, max_dim) {
            return Ok(scaled);
        }
    }
    #[cfg(not(feature = "turbo"))]
    let _ = max_dim;
    Ok(image::ImageReader::new(std::io::Cursor::new(bytes)).with_guessed_format()?.decode()?)
}

#[cfg(feature = "turbo")]
fn scaled_jpeg(bytes: &[u8], max_dim: u32) -> Option<image::DynamicImage> {
    use turbojpeg::{Decompressor, Image, PixelFormat, ScalingFactor};
    let mut decoder = Decompressor::new().ok()?;
    let header = decoder.read_header(bytes).ok()?;
    let edge = header.width.max(header.height);
    let scale = [ScalingFactor::ONE_EIGHTH, ScalingFactor::ONE_QUARTER, ScalingFactor::ONE_HALF]
        .into_iter().find(|factor| factor.scale(edge) >= max_dim as usize)?;
    decoder.set_scaling_factor(scale).ok()?;
    let (width, height) = (scale.scale(header.width), scale.scale(header.height));
    let pitch = width.checked_mul(3)?;
    let len = pitch.checked_mul(height)?;
    if len > 128 * 1024 * 1024 { return None; }
    let mut pixels = vec![0; len];
    decoder.decompress(bytes, Image {
        pixels: &mut pixels[..], width, pitch, height, format: PixelFormat::RGB,
    }).ok()?;
    image::RgbImage::from_raw(width as u32, height as u32, pixels).map(image::DynamicImage::ImageRgb8)
}

fn fit_embedded_jpeg_thumbnail(jpg: Vec<u8>, max_dim: u32) -> Result<Vec<u8>> {
    let orientation = read_source_orientation(&mut std::io::Cursor::new(&jpg));
    let dims = image::ImageReader::with_format(std::io::Cursor::new(&jpg), image::ImageFormat::Jpeg)
        .into_dimensions()
        .ok();
    if orientation == 1 && dims.is_some_and(|(w, h)| w.max(h) <= max_dim) {
        return Ok(jpg);
    }
    let img = decode_thumbnail_pixels(&jpg, max_dim)?;
    encode_oriented_jpeg_thumbnail(img, orientation, max_dim)
}

/// Generate a JPEG without consulting or populating a cache.
/// RAW: embedded preview first (resized to `max_dim`), full background decode as fallback.
pub fn thumbnail(path: &Path, max_dim: u32) -> Result<Vec<u8>> {
    let max_dim = max_dim.max(1);
    if is_raw_path(path) {
        // Isolate fast camera-embedded JPEG extraction from the heavy full-RAW decode gate.
        let slot = acquire_thumb_slot();
        if let Some(jpg) = crate::raw::extract_thumb_jpeg(path) {
            fit_embedded_jpeg_thumbnail(jpg, max_dim)
        } else {
            drop(slot);
            let (d, _) = pm_render_contract::memory::in_background(|| decode_file_with_meta(path))?;
            let scale = d.width.max(d.height).div_ceil(max_dim);
            let (tw, th) = ((d.width / scale).max(1), (d.height / scale).max(1));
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
            encode_jpeg(&rgb, tw, th, 82)
        }
    } else {
        let _slot = acquire_thumb_slot();
        pm_render_contract::memory::in_background(|| -> Result<Vec<u8>> {
            let _permit = decode_permit();
            let bytes = std::fs::read(path)?;
            let orientation = read_source_orientation(&mut std::io::Cursor::new(&bytes));
            let img = decode_thumbnail_pixels(&bytes, max_dim)?;
            encode_oriented_jpeg_thumbnail(img, orientation, max_dim)
        })
    }
}

pub fn decode_file(path: &Path) -> Result<DecodedImage> {
    decode_file_with_route(path, path)
}

/// Decode `path` and return RAW camera calibration metadata without acquiring a nested decode permit.
/// Callers (`RawDecodeCoordinator`, `decode_file_with_meta_and_route`) hold a single outer permit (`M2`).
pub fn decode_file_with_meta_unlocked(
    path: &Path,
    route_hint: &Path,
) -> Result<(DecodedImage, Option<crate::dcp::RawColorMeta>)> {
    let (exif, exif_focus_distance_m) = read_exif_with_distance(path);
    if is_raw_path(route_hint) {
        decode_raw_with_meta(path, exif, exif_focus_distance_m)
            .context("RAW decode failed for pinned input")
    } else {
        Ok((decode_raster(path, exif)?, None))
    }
}

/// Decode `path` and also return RAW camera calibration metadata (`RawColorMeta`)
/// when decoded via LibRaw so `.dcp` camera profiles can be evaluated without re-decoding.
pub fn decode_file_with_meta(path: &Path) -> Result<(DecodedImage, Option<crate::dcp::RawColorMeta>)> {
    decode_file_with_meta_and_route(path, path)
}

/// Decode a pinned snapshot with its original RAW/raster route and camera metadata.
pub fn decode_file_with_meta_and_route(
    path: &Path,
    route_hint: &Path,
) -> Result<(DecodedImage, Option<crate::dcp::RawColorMeta>)> {
    let _permit = decode_permit();
    decode_file_with_meta_unlocked(path, route_hint)
}

/// Decode bytes exposed at `path` while selecting the decoder from `route_hint`.
/// This lets qualification tools decode an immutable `/proc/.../fd/...` snapshot
/// without losing the original filename's RAW/raster route.
pub fn decode_file_with_route(path: &Path, route_hint: &Path) -> Result<DecodedImage> {
    decode_file_with_meta_and_route(path, route_hint).map(|(img, _)| img)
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

fn extract_exif_ascii(exif: &exif::Exif, tag: exif::Tag) -> String {
    let Some(field) = exif.get_field(tag, exif::In::PRIMARY) else {
        return String::new();
    };
    match &field.value {
        exif::Value::Ascii(vecs) => vecs
            .iter()
            .filter_map(|bytes| {
                let s = String::from_utf8_lossy(bytes);
                let trimmed = s.trim_matches(|c: char| c == '\0' || c.is_ascii_whitespace());
                (!trimmed.is_empty()).then(|| trimmed.to_string())
            })
            .collect::<Vec<_>>()
            .join(" "),
        _ => field
            .display_value()
            .to_string()
            .trim()
            .trim_matches('"')
            .to_string(),
    }
}

fn extract_exif_positive_rational(exif: &exif::Exif, tag: exif::Tag) -> f32 {
    let Some(field) = exif.get_field(tag, exif::In::PRIMARY) else {
        return 0.0;
    };
    match &field.value {
        exif::Value::Rational(values) => values
            .first()
            .filter(|r| r.denom != 0)
            .map(|r| r.to_f64() as f32)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0),
        exif::Value::SRational(values) => values
            .first()
            .filter(|r| r.denom != 0)
            .map(|r| r.to_f64() as f32)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(0.0),
        _ => field
            .value
            .get_uint(0)
            .map(|v| v as f32)
            .filter(|v| *v > 0.0)
            .unwrap_or(0.0),
    }
}

fn extract_exif_subject_distance(exif: &exif::Exif) -> f32 {
    let Some(field) = exif.get_field(exif::Tag::SubjectDistance, exif::In::PRIMARY) else {
        return 0.0;
    };
    match &field.value {
        exif::Value::Rational(values) => match values.first() {
            Some(r) if r.denom == 0 || r.num == 0 => 0.0,
            Some(r) if r.num == u32::MAX => 1000.0,
            Some(r) => {
                let d = r.to_f64() as f32;
                if d.is_finite() && d > 0.0 && d < 1e6 {
                    d
                } else {
                    0.0
                }
            }
            None => 0.0,
        },
        _ => 0.0,
    }
}

fn read_exif_with_distance(path: &Path) -> (ExifInfo, f32) {
    let Some(exif) = crate::exif_export::read_source_exif(path) else {
        return (ExifInfo::default(), 0.0);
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
    let focus_distance_m = extract_exif_subject_distance(&exif);
    let info = ExifInfo {
        camera: get(exif::Tag::Model),
        lens: get(exif::Tag::LensModel),
        iso: get(exif::Tag::PhotographicSensitivity),
        aperture: get(exif::Tag::FNumber),
        shutter: get(exif::Tag::ExposureTime),
        focal: get(exif::Tag::FocalLength),
        exposure_bias: bias,
    };
    (info, focus_distance_m)
}

fn read_raster_optical_meta(
    bytes: &[u8],
    width: u32,
    height: u32,
) -> Option<crate::optical::RawOpticalMeta> {
    let exif = exif::Reader::new()
        .read_from_container(&mut std::io::Cursor::new(bytes))
        .ok()?;
    let camera_make = extract_exif_ascii(&exif, exif::Tag::Make);
    let camera_model = extract_exif_ascii(&exif, exif::Tag::Model);
    let lens_make = extract_exif_ascii(&exif, exif::Tag::LensMake);
    let lens_model = extract_exif_ascii(&exif, exif::Tag::LensModel);
    let focal_mm = extract_exif_positive_rational(&exif, exif::Tag::FocalLength);
    let focal_35mm = exif
        .get_field(exif::Tag::FocalLengthIn35mmFilm, exif::In::PRIMARY)
        .and_then(|f| f.value.get_uint(0))
        .map(|v| v as f32)
        .filter(|v| *v > 0.0)
        .unwrap_or(0.0);
    let aperture = extract_exif_positive_rational(&exif, exif::Tag::FNumber);
    let focus_distance_m = extract_exif_subject_distance(&exif);
    let iso = exif
        .get_field(exif::Tag::PhotographicSensitivity, exif::In::PRIMARY)
        .and_then(|f| f.value.get_uint(0))
        .map(|v| v as f32)
        .filter(|v| *v > 0.0)
        .unwrap_or(0.0);

    let (mut min_focal_mm, mut max_focal_mm, mut max_aperture) = (0.0_f32, 0.0_f32, 0.0_f32);
    if let Some(field) = exif.get_field(exif::Tag::LensSpecification, exif::In::PRIMARY) {
        if let exif::Value::Rational(vals) = &field.value {
            let rat = |idx: usize| -> f32 {
                vals.get(idx)
                    .filter(|r| r.denom != 0)
                    .map(|r| r.to_f64() as f32)
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(0.0)
            };
            min_focal_mm = rat(0);
            max_focal_mm = rat(1);
            max_aperture = rat(2);
        }
    }
    if max_aperture <= 0.0 {
        let apex = extract_exif_positive_rational(&exif, exif::Tag::MaxApertureValue);
        if apex > 0.0 && apex < 20.0 {
            max_aperture = 2.0_f32.powf(apex * 0.5);
        }
    }

    let has_info = !camera_make.is_empty()
        || !camera_model.is_empty()
        || !lens_model.is_empty()
        || focal_mm > 0.0;
    if !has_info {
        return None;
    }

    Some(crate::optical::RawOpticalMeta {
        is_raw: false,
        camera_make,
        camera_model,
        lens_make,
        lens_model,
        lens_id: 0,
        focal_mm,
        focal_35mm,
        aperture,
        focus_distance_m,
        iso,
        min_focal_mm,
        max_focal_mm,
        max_aperture,
        cam_xyz: [[0.0; 3]; 4],
        withheld_exposure_ev: 0.0,
        sensor_crop: crate::optical::SensorCropTransform::identity(width, height),
        sony_embedded: None,
        dng_embedded: None,
    })
}

fn format_focal_mm(focal_mm: f32) -> String {
    if !focal_mm.is_finite() || focal_mm <= 0.0 {
        return String::new();
    }
    if (focal_mm - focal_mm.round()).abs() < 0.05 {
        format!("{} mm", focal_mm.round() as u32)
    } else {
        format!("{focal_mm:.1} mm")
    }
}

fn format_aperture(aperture: f32) -> String {
    if !aperture.is_finite() || aperture <= 0.0 {
        return String::new();
    }
    if (aperture - aperture.round()).abs() < 0.05 {
        format!("f/{}", aperture.round() as u32)
    } else {
        format!("f/{aperture:.1}")
    }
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

fn cached_crop_key(path: &Path) -> Option<(std::path::PathBuf, u64, u128)> {
    let meta = std::fs::metadata(path).ok()?;
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let mt = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos());
    Some((canon, meta.len(), mt))
}

fn raw_crop_cache() -> &'static std::sync::Mutex<std::collections::HashMap<(std::path::PathBuf, u64, u128), ([u32; 2], [u32; 4])>> {
    static CACHE: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<(std::path::PathBuf, u64, u128), ([u32; 2], [u32; 4])>>,
    > = std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

fn record_raw_crop(path: &Path, oriented: [u32; 2], crop: [u32; 4]) {
    let Some(key) = cached_crop_key(path) else { return };
    let mut g = raw_crop_cache().lock().unwrap_or_else(|e| e.into_inner());
    if g.len() >= 128 {
        g.clear();
    }
    g.insert(key, (oriented, crop));
}

#[cfg(feature = "wgpu-backend")]
fn gpu_lmmse_pipeline() -> Option<&'static std::sync::Mutex<Option<(pm_gpu_engine::GpuContext, pm_gpu_engine::passes::s0_raw_demosaic::RawDemosaicPass)>>> {
    static GPU: std::sync::OnceLock<
        Option<std::sync::Mutex<Option<(pm_gpu_engine::GpuContext, pm_gpu_engine::passes::s0_raw_demosaic::RawDemosaicPass)>>>,
    > = std::sync::OnceLock::new();
    GPU.get_or_init(|| {
        let ctx = pm_gpu_engine::GpuContext::new_with_cache_slot(
            pm_gpu_engine::PipelineCacheSlot::Worker,
            pm_gpu_engine::default_gpu_cache_dir(),
        )
        .ok()?;
        let pass = pm_gpu_engine::passes::s0_raw_demosaic::RawDemosaicPass::new(
            &ctx.device,
            ctx.pipeline_cache(),
        );
        Some(std::sync::Mutex::new(Some((ctx, pass))))
    })
    .as_ref()
}

#[cfg(feature = "wgpu-backend")]
fn crop_bounds_rgba_f16(rgba: &[u8], w: usize, h: usize) -> (usize, usize, usize, usize) {
    const BLACK_LIN: f32 = 47.0 / 65535.0;
    let px_dark = |x: usize, y: usize| -> bool {
        let off = (y * w + x) * 8;
        let r = half::f16::from_le_bytes([rgba[off], rgba[off + 1]]).to_f32();
        let g = half::f16::from_le_bytes([rgba[off + 2], rgba[off + 3]]).to_f32();
        let b = half::f16::from_le_bytes([rgba[off + 4], rgba[off + 5]]).to_f32();
        r < BLACK_LIN && g < BLACK_LIN && b < BLACK_LIN
    };
    let row_black = |y: usize| (0..w).step_by(2).all(|x| px_dark(x, y));
    let col_black = |x: usize| (0..h).step_by(2).all(|y| px_dark(x, y));
    let x0 = (0..w / 4).find(|&x| !col_black(x)).unwrap_or(0);
    let x1 = (3 * w / 4..w).rev().find(|&x| !col_black(x)).map(|x| x + 1).unwrap_or(w);
    let y0 = (0..h / 4).find(|&y| !row_black(y)).unwrap_or(0);
    let y1 = (3 * h / 4..h).rev().find(|&y| !row_black(y)).map(|y| y + 1).unwrap_or(h);
    (x0, y0, x1.max(x0 + 256).min(w), y1.max(y0 + 256).min(h))
}

#[cfg(feature = "wgpu-backend")]
fn try_gpu_lmmse_decode_raw(
    path: &Path,
    exif: &ExifInfo,
    exif_focus_distance_m: f32,
) -> Option<(DecodedImage, Option<crate::dcp::RawColorMeta>)> {
    if std::env::var_os("PM_DISABLE_GPU_DEMOSAIC").is_some() {
        return None;
    }
    let mosaic = crate::raw::acquire_raw_mosaic(path).ok()?;
    let crate::raw::CfaPattern::Bayer(pat) = mosaic.pattern else {
        return None;
    };
    let (mut red_x, mut red_y) = (0u32, 0u32);
    for y in 0..2 {
        for x in 0..2 {
            if pat[y][x] == 0 {
                red_x = x as u32;
                red_y = y as u32;
            }
        }
    }
    let gain_grid = mosaic.stage2.as_ref().filter(|s| s.has_deferred_gains()).map(|st2| {
        let edge = 16usize;
        let [ew, eh] = st2.extent;
        let mut grid = Vec::with_capacity(edge * edge);
        for gy in 0..edge {
            let fy = (gy as f64 / (edge - 1) as f64) * eh.max(1) as f64;
            for gx in 0..edge {
                let fx = (gx as f64 / (edge - 1) as f64) * ew.max(1) as f64;
                grid.push([
                    st2.deferred_gain_at(fy, fx, 0),
                    st2.deferred_gain_at(fy, fx, 1),
                    st2.deferred_gain_at(fy, fx, 2),
                    st2.deferred_gain_at(fy, fx, 3),
                ]);
            }
        }
        (edge as u32, edge as u32, grid)
    });
    let withheld_ev = mosaic.optical.as_ref().map_or(0.0, |o| o.withheld_exposure_ev);
    let dr_gain = if withheld_ev > 0.0 { 2.0f32.powf(withheld_ev) } else { 1.0 };
    let params = pm_gpu_engine::passes::s0_raw_demosaic::RawDemosaicParams {
        width: mosaic.width,
        height: mosaic.height,
        red_x,
        red_y,
        crop: [0, 0, mosaic.width, mosaic.height],
        orientation_flip: mosaic.orientation.max(0) as u32,
        black: mosaic.black_levels,
        white: mosaic.white_levels,
        daylight_wb: mosaic.daylight_wb,
        rgb_cam: mosaic.rgb_cam,
        dr_gain,
        gain_grid,
    };
    let guard_lock = gpu_lmmse_pipeline()?;
    let mut guard = guard_lock.lock().ok()?;
    let (ctx, pass) = guard.as_mut()?;
    let (ow, oh, rgba_full) = pass
        .run_bayer_to_rgba_f16(ctx, &mosaic.samples, &params)
        .inspect_err(|error| eprintln!("[pm-engine] GPU RAW demosaic failed, using CPU decode: {error:#}"))
        .ok()?;
    drop(guard);

    let (x0, y0, x1, y1) = crop_bounds_rgba_f16(&rgba_full, ow as usize, oh as usize);
    let (cw, ch) = (x1 - x0, y1 - y0);
    record_raw_crop(path, [ow, oh], [x0 as u32, y0 as u32, cw as u32, ch as u32]);
    let out = if (x0, y0, cw, ch) == (0, 0, ow as usize, oh as usize) {
        rgba_full
    } else {
        let mut cropped = Vec::with_capacity(cw * ch * 8);
        for y in y0..y1 {
            let s = (y * ow as usize + x0) * 8;
            cropped.extend_from_slice(&rgba_full[s..s + cw * 8]);
        }
        cropped
    };

    let camera = format!("{} {}", mosaic.make, mosaic.model).trim().to_string();
    let meta = crate::dcp::RawColorMeta {
        make: mosaic.make.clone(),
        model: mosaic.model.clone(),
        rgb_cam: mosaic.rgb_cam,
    };
    let mut optical = mosaic.optical;
    if let Some(opt) = optical.as_mut() {
        opt.sensor_crop = crate::optical::SensorCropTransform {
            libraw_oriented_size: [ow, oh],
            crop_origin: [x0 as u32, y0 as u32],
            decoded_size: [cw as u32, ch as u32],
        };
        if opt.lens_model.is_empty() && !exif.lens.trim().is_empty() {
            opt.lens_model = exif.lens.trim().trim_matches('"').to_string();
        }
        if opt.focus_distance_m <= 0.0 && exif_focus_distance_m > 0.0 {
            opt.focus_distance_m = exif_focus_distance_m;
        }
    }
    let opt_ref = optical.as_ref();
    let filled_exif = ExifInfo {
        camera: if exif.camera.is_empty() { camera.clone() } else { exif.camera.clone() },
        lens: if exif.lens.is_empty() { opt_ref.map(|o| o.lens_model.clone()).unwrap_or_default() } else { exif.lens.clone() },
        iso: if exif.iso.is_empty() {
            opt_ref.filter(|o| o.iso.is_finite() && o.iso > 0.0).map(|o| format!("{}", o.iso.round() as u32)).unwrap_or_default()
        } else { exif.iso.clone() },
        aperture: if exif.aperture.is_empty() { opt_ref.map(|o| format_aperture(o.aperture)).unwrap_or_default() } else { exif.aperture.clone() },
        shutter: exif.shutter.clone(),
        focal: if exif.focal.is_empty() { opt_ref.map(|o| format_focal_mm(o.focal_mm)).unwrap_or_default() } else { exif.focal.clone() },
        exposure_bias: exif.exposure_bias,
    };
    Some((
        DecodedImage {
            width: cw as u32,
            height: ch as u32,
            pixels_f16: out,
            encoding: SourceEncoding::LinearSrgb,
            as_shot_wb: mosaic.as_shot_wb,
            format: format!("RAW · {camera}"),
            exif: filled_exif,
            optical,
        },
        Some(meta),
    ))
}

fn decode_raw_with_meta(
    path: &Path,
    exif: ExifInfo,
    exif_focus_distance_m: f32,
) -> Result<(DecodedImage, Option<crate::dcp::RawColorMeta>)> {
    #[cfg(feature = "wgpu-backend")]
    if let Some(gpu_decoded) = try_gpu_lmmse_decode_raw(path, &exif, exif_focus_distance_m) {
        return Ok(gpu_decoded);
    }
    let mut raw = crate::raw::develop(path)?;
    let (w, h) = (raw.width as usize, raw.height as usize);
    // LibRaw 旋转输出可能包含传感器遮蔽区黑边（本样本左侧 8.4%）——自动裁剪：
    // 只裁整行/整列都低于近黑阈值的部分，暗光照片的真实暗部不受影响。
    let (x0, y0, x1, y1) = crop_bounds(&raw.rgb16, w, h);
    let (cw, ch) = (x1 - x0, y1 - y0);
    record_raw_crop(path, [w as u32, h as u32], [x0 as u32, y0 as u32, cw as u32, ch as u32]);
    // RGB u16 (linear sRGB) -> RGBA f16 via cached 128 KiB LUT in parallel row stripes.
    let withheld_ev = raw
        .optical
        .as_ref()
        .map_or(0.0, |o| o.withheld_exposure_ev);
    let dr_gain = if withheld_ev > 0.0 {
        2.0f32.powf(withheld_ev)
    } else {
        1.0
    };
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
                    if dr_gain == 1.0 {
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
                    } else {
                        let inv = dr_gain / 65535.0;
                        for (x, dst_px) in dst_row.chunks_exact_mut(8).enumerate() {
                            let s = x * 3;
                            for c in 0..3 {
                                let v = ((src_row[s + c] as f32) * inv).clamp(0.0, 65504.0);
                                let b = half::f16::from_f32(v).to_le_bytes();
                                dst_px[c * 2] = b[0];
                                dst_px[c * 2 + 1] = b[1];
                            }
                            dst_px[6] = one[0];
                            dst_px[7] = one[1];
                        }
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

    if let Some(opt) = raw.optical.as_mut() {
        opt.sensor_crop = crate::optical::SensorCropTransform {
            libraw_oriented_size: [raw.width, raw.height],
            crop_origin: [x0 as u32, y0 as u32],
            decoded_size: [cw as u32, ch as u32],
        };
        if opt.lens_model.is_empty() && !exif.lens.trim().is_empty() {
            opt.lens_model = exif.lens.trim().trim_matches('"').to_string();
        }
        if opt.focus_distance_m <= 0.0 && exif_focus_distance_m > 0.0 {
            opt.focus_distance_m = exif_focus_distance_m;
        }
    }

    let opt_ref = raw.optical.as_ref();
    let filled_exif = ExifInfo {
        camera: if exif.camera.is_empty() {
            camera.clone()
        } else {
            exif.camera
        },
        lens: if exif.lens.is_empty() {
            opt_ref
                .map(|o| o.lens_model.clone())
                .unwrap_or_default()
        } else {
            exif.lens
        },
        iso: if exif.iso.is_empty() {
            opt_ref
                .filter(|o| o.iso.is_finite() && o.iso > 0.0)
                .map(|o| format!("{}", o.iso.round() as u32))
                .unwrap_or_default()
        } else {
            exif.iso
        },
        aperture: if exif.aperture.is_empty() {
            opt_ref
                .map(|o| format_aperture(o.aperture))
                .unwrap_or_default()
        } else {
            exif.aperture
        },
        shutter: exif.shutter,
        focal: if exif.focal.is_empty() {
            opt_ref
                .map(|o| format_focal_mm(o.focal_mm))
                .unwrap_or_default()
        } else {
            exif.focal
        },
        exposure_bias: exif.exposure_bias,
    };

    let decoded = DecodedImage {
        width: cw as u32,
        height: ch as u32,
        pixels_f16: out,
        encoding: SourceEncoding::LinearSrgb,
        as_shot_wb: raw.as_shot_wb,
        format: format!("RAW · {camera}"),
        exif: filled_exif,
        optical: raw.optical,
    };
    Ok((decoded, Some(meta)))
}

/// Recover the exact existing decoder's oriented black-border crop for a Bayer
/// denoise job without triggering a redundant second `raw::develop` when cached or full-frame.
pub fn acquire_bayer_for_source(path:&Path,source_width:u32,source_height:u32)->Result<(crate::raw::BayerRaw,[u32;4])> {
    let sensor=crate::raw::acquire_bayer(path)?;
    let expected=if sensor.orientation&4!=0 {(sensor.height,sensor.width)} else {(sensor.width,sensor.height)};
    if let Some(key) = cached_crop_key(path) {
        if let Some((oriented, crop)) = raw_crop_cache().lock().unwrap_or_else(|e| e.into_inner()).get(&key).copied() {
            if oriented == [expected.0, expected.1] && (crop[2], crop[3]) == (source_width, source_height) {
                return Ok((sensor, crop));
            }
        }
    }
    if expected == (source_width, source_height) {
        return Ok((sensor, [0, 0, source_width, source_height]));
    }
    let developed=crate::raw::develop(path)?;
    anyhow::ensure!((developed.width,developed.height)==expected,"LibRaw developed extent differs from the Bayer orientation");
    let (x0,y0,x1,y1)=crop_bounds(&developed.rgb16,developed.width as usize,developed.height as usize);
    let crop=[x0 as u32,y0 as u32,(x1-x0) as u32,(y1-y0) as u32];
    record_raw_crop(path, [expected.0, expected.1], crop);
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
    (x0, y0, x1.max(x0 + 256).min(w), y1.max(y0 + 256).min(h))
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
    let decoded = image::ImageReader::new(std::io::Cursor::new(&bytes))
        .with_guessed_format()?
        .decode()?;
    let img = apply_exif_orientation(decoded, orientation);
    let (w, h) = (img.width(), img.height());
    let optical = read_raster_optical_meta(&bytes, w, h);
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
        optical,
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
        let top_right = ((decoded.width - 1) * 8) as usize;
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

    #[test]
    fn crop_bounds_clamps_small_images_below_256px() {
        let rgb = vec![1000u16; 48 * 48 * 3];
        let (x0, y0, x1, y1) = crop_bounds(&rgb, 48, 48);
        assert_eq!((x0, y0, x1, y1), (0, 0, 48, 48));
    }

    fn tempfile_test_dir(prefix: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("{prefix}_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        dir
    }
}
