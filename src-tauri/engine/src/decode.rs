//! Image decode: RAW via LibRaw (decode + AHD demosaic + camera WB in one
//! pass, same library RawTherapee uses) and raster via image crate.
//! Output is always RGBA f16 (gamma-encoded, display space).
//!
//! M0 note: AHD is LibRaw's mid-quality demosaic. Higher-quality algorithms
//! (AMaZE/RCD, GPU port) are a planned optimization — reference:
//! RawTherapee rtengine/amaze_demosaic_RT.cc / rcd_demosaic.cc.

use anyhow::{Context, Result};
use serde::Serialize;
use std::io::{BufRead, Seek};
use std::path::Path;

pub const SOURCE_DECODER_REVISION: &str = "pm-engine-source-decode-v1";

#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct ExifInfo {
    pub camera: String,
    pub lens: String,
    pub iso: String,
    pub aperture: String,
    pub shutter: String,
    pub focal: String,
}

pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    /// RGBA f16 little-endian, gamma-encoded
    pub pixels_f16: Vec<u8>,
    pub format: String,
    pub exif: ExifInfo,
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

/// Small JPEG thumbnail for a photo path.
/// RAW: embedded preview first, full decode + nearest downscale as fallback.
pub fn thumbnail(path: &Path, max_dim: u32) -> Result<Vec<u8>> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    if RAW_EXTS.contains(&ext.as_str()) {
        if let Some(jpg) = crate::raw::extract_thumb_jpeg(path) {
            return Ok(jpg);
        }
        let d = decode_raw(path, ExifInfo::default())?;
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
                    rgb[di + c] = (v.clamp(0.0, 1.0).powf(1.0 / 2.2) * 255.0) as u8;
                }
            }
        }
        encode_jpeg(&rgb, tw, th, 82)
    } else {
        let img = image::ImageReader::open(path)?.decode()?;
        let t = img.thumbnail(max_dim, max_dim).to_rgb8();
        encode_jpeg(t.as_raw(), t.width(), t.height(), 82)
    }
}

pub fn decode_file(path: &Path) -> Result<DecodedImage> {
    let exif = read_exif(path);
    if source_decoder_route(path) == "libraw" {
        decode_raw(path, exif).with_context(|| format!("RAW decode failed: {}", path.display()))
    } else {
        decode_raster(path, exif).with_context(|| format!("image decode failed: {}", path.display()))
    }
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
    ExifInfo {
        camera: get(exif::Tag::Model),
        lens: get(exif::Tag::LensModel),
        iso: get(exif::Tag::PhotographicSensitivity),
        aperture: get(exif::Tag::FNumber),
        shutter: get(exif::Tag::ExposureTime),
        focal: get(exif::Tag::FocalLength),
    }
}

fn decode_raw(path: &Path, exif: ExifInfo) -> Result<DecodedImage> {
    let raw = crate::raw::develop(path)?;
    let (w, h) = (raw.width as usize, raw.height as usize);
    // LibRaw 旋转输出可能包含传感器遮蔽区黑边（本样本左侧 8.4%）——自动裁剪：
    // 只裁整行/整列都低于近黑阈值的部分，暗光照片的真实暗部不受影响。
    let (x0, y0, x1, y1) = crop_bounds(&raw.rgb16, w, h);
    let (cw, ch) = (x1 - x0, y1 - y0);
    // RGB u16 (sRGB gamma) -> RGBA f16
    let mut out = vec![0u8; cw * ch * 8];
    for y in 0..ch {
        for x in 0..cw {
            let si = ((y0 + y) * w + (x0 + x)) * 3;
            let di = (y * cw + x) * 8;
            for c in 0..3 {
                let v = half::f16::from_f32(raw.rgb16[si + c] as f32 / 65535.0);
                out[di + c * 2..di + c * 2 + 2].copy_from_slice(&v.to_le_bytes());
            }
            out[di + 6..di + 8].copy_from_slice(&half::f16::from_f32(1.0).to_le_bytes());
        }
    }
    let camera = format!("{} {}", raw.make, raw.model).trim().to_string();
    Ok(DecodedImage {
        width: cw as u32,
        height: ch as u32,
        pixels_f16: out,
        format: format!("RAW · {camera}"),
        exif: ExifInfo {
            camera: if exif.camera.is_empty() { camera } else { exif.camera },
            ..exif
        },
    })
}

/// Find content bounds, cropping rows/cols that are entirely near-black
/// (LibRaw rotation can leave masked-sensor bars inside the frame).
fn crop_bounds(rgb: &[u16], w: usize, h: usize) -> (usize, usize, usize, usize) {
    const BLACK: u16 = 600; // ~0.9% of 65535
    let row_black = |y: usize| (0..w).step_by(2).all(|x| {
        let i = (y * w + x) * 3;
        rgb[i] < BLACK && rgb[i + 1] < BLACK && rgb[i + 2] < BLACK
    });
    let col_black = |x: usize| (0..h).step_by(2).all(|y| {
        let i = (y * w + x) * 3;
        rgb[i] < BLACK && rgb[i + 1] < BLACK && rgb[i + 2] < BLACK
    });
    let x0 = (0..w / 4).find(|&x| !col_black(x)).unwrap_or(0);
    let x1 = (3 * w / 4..w).rev().find(|&x| !col_black(x)).map(|x| x + 1).unwrap_or(w);
    let y0 = (0..h / 4).find(|&y| !row_black(y)).unwrap_or(0);
    let y1 = (3 * h / 4..h).rev().find(|&y| !row_black(y)).map(|y| y + 1).unwrap_or(h);
    (x0, y0, x1.max(x0 + 256), y1.max(y0 + 256))
}

fn decode_raster(path: &Path, exif: ExifInfo) -> Result<DecodedImage> {
    let img = image::open(path)?;
    let rgba = img.to_rgba32f();
    let (w, h) = rgba.dimensions();
    let mut out = vec![0u8; (w * h * 8) as usize];
    for (i, px) in rgba.pixels().enumerate() {
        for c in 0..4 {
            out[i * 8 + c * 2..i * 8 + c * 2 + 2]
                .copy_from_slice(&half::f16::from_f32(px.0[c]).to_le_bytes());
        }
    }
    Ok(DecodedImage {
        width: w,
        height: h,
        pixels_f16: out,
        format: "Raster".into(),
        exif,
    })
}
