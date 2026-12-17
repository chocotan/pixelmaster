//! DNG Camera Profiles (`.dcp`, Adobe DNG Specification Chapter 6):
//! pure-Rust parser, camera-model matcher, and parallel linear-light evaluator.
//!
//! Supports:
//! - Little-endian (`IIRC`) and big-endian (`MMCR`) `.dcp` files up to 64 MiB
//! - `UniqueCameraModel`, `ProfileName`, `BaselineExposureOffset`
//! - Single- and dual-illuminant `ColorMatrix1/2` & `ForwardMatrix1/2` interpolation
//! - 2.5D/3D `ProfileHueSatMapData1/2` (linear or sRGB value encoding)
//! - 3D `ProfileLookTableData` (linear or sRGB value encoding)
//! - `ProfileToneCurve` (monotone cubic spline with hue-preserving RGB application)
//! - Continuous profile amount blending (`0..200%`)

use crate::decode::{linear_to_srgb, srgb_to_linear, DecodedImage};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Largest `.dcp` file accepted (64 MiB).
pub const MAX_DCP_BYTES: u64 = 64 << 20;

// DNG / TIFF tag numbers (DNG Specification 1.6/1.7).
const TAG_UNIQUE_CAMERA_MODEL: u16 = 0xC614;
const TAG_COLOR_MATRIX_1: u16 = 0xC621;
const TAG_COLOR_MATRIX_2: u16 = 0xC622;
const TAG_CALIBRATION_ILLUMINANT_1: u16 = 0xC65A;
const TAG_CALIBRATION_ILLUMINANT_2: u16 = 0xC65B;
const TAG_PROFILE_NAME: u16 = 0xC6F8;
const TAG_PROFILE_HUE_SAT_MAP_DIMS: u16 = 0xC6F9;
const TAG_PROFILE_HUE_SAT_MAP_DATA_1: u16 = 0xC6FA;
const TAG_PROFILE_HUE_SAT_MAP_DATA_2: u16 = 0xC6FB;
const TAG_PROFILE_TONE_CURVE: u16 = 0xC6FC;
const TAG_FORWARD_MATRIX_1: u16 = 0xC714;
const TAG_FORWARD_MATRIX_2: u16 = 0xC715;
const TAG_PROFILE_LOOK_TABLE_DIMS: u16 = 0xC725;
const TAG_PROFILE_LOOK_TABLE_DATA: u16 = 0xC726;
const TAG_PROFILE_HUE_SAT_MAP_ENCODING: u16 = 0xC7A3;
const TAG_PROFILE_LOOK_TABLE_ENCODING: u16 = 0xC7A4;
const TAG_BASELINE_EXPOSURE_OFFSET: u16 = 0xC7A5;

/// Raw color calibration metadata captured during LibRaw development.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize, PartialEq)]
pub struct RawColorMeta {
    pub make: String,
    pub model: String,
    /// LibRaw `color.rgb_cam` 3×3 camera-to-linear-sRGB matrix.
    pub rgb_cam: [[f32; 3]; 3],
}

/// 3D / 2.5D HSV table (`ProfileHueSatMap` or `ProfileLookTable`),
/// stored value-major, hue-middle, saturation-minor as `[hue_shift_deg, sat_scale, val_scale]`.
#[derive(Debug, Clone, PartialEq)]
pub struct HsvTable {
    pub hue_divisions: usize,
    pub sat_divisions: usize,
    pub val_divisions: usize,
    pub srgb_value: bool,
    pub data: Vec<[f32; 3]>,
}

/// Parsed DNG Camera Profile (`.dcp`).
#[derive(Debug, Clone, PartialEq)]
pub struct DcpProfile {
    pub name: String,
    pub camera_model: String,
    pub illuminant: [u16; 2],
    pub color_matrix: [Option<[[f64; 3]; 3]>; 2],
    pub forward_matrix: [Option<[[f64; 3]; 3]>; 2],
    pub hue_sat_map: [Option<HsvTable>; 2],
    pub look_table: Option<HsvTable>,
    pub tone_curve: Option<Vec<[f32; 2]>>,
    pub baseline_exposure_offset: f64,
}

/// Lightweight metadata summary returned to UI layers when scanning `.dcp` directories.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DcpProfileInfo {
    pub id: String,
    pub name: String,
    pub camera_model: String,
    pub path: String,
    pub matched: bool,
    pub dual_illuminant: bool,
    pub has_hue_sat: bool,
    pub has_look_table: bool,
    pub has_tone_curve: bool,
}

/// Check the 4-byte DCP header magic (`IIRC` little-endian or `MMCR` big-endian).
pub fn is_dcp(bytes: &[u8]) -> bool {
    matches!(
        bytes.get(0..4),
        Some([b'I', b'I', b'R', b'C'] | [b'M', b'M', b'C', b'R'])
    )
}

pub fn read_dcp_bytes(path: &Path) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    std::fs::File::open(path)
        .with_context(|| format!("failed to open DCP file {}", path.display()))?
        .take(MAX_DCP_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .with_context(|| format!("failed to read DCP file {}", path.display()))?;
    if bytes.len() as u64 > MAX_DCP_BYTES {
        bail!("DCP profile exceeds 64 MiB limit: {}", path.display());
    }
    Ok(bytes)
}

pub fn load_dcp(path: &Path) -> Result<DcpProfile> {
    let bytes = read_dcp_bytes(path)?;
    let mut prof = parse_dcp(&bytes)
        .with_context(|| format!("failed to parse DCP profile {}", path.display()))?;
    if prof.name.is_empty() {
        prof.name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("DCP Profile")
            .to_string();
    }
    Ok(prof)
}

/// Parse a DNG Camera Profile (`.dcp`) from raw bytes.
pub fn parse_dcp(bytes: &[u8]) -> Result<DcpProfile> {
    if !is_dcp(bytes) {
        bail!("not a DNG camera profile (.dcp)");
    }
    if bytes.len() < 10 {
        bail!("truncated DCP header");
    }
    let le = bytes[0] == b'I';

    let read_u16 = |off: usize| -> Result<u16> {
        let s = bytes
            .get(off..off + 2)
            .ok_or_else(|| anyhow::anyhow!("unexpected EOF reading u16 at {off}"))?;
        Ok(if le {
            u16::from_le_bytes([s[0], s[1]])
        } else {
            u16::from_be_bytes([s[0], s[1]])
        })
    };
    let read_u32 = |off: usize| -> Result<u32> {
        let s = bytes
            .get(off..off + 4)
            .ok_or_else(|| anyhow::anyhow!("unexpected EOF reading u32 at {off}"))?;
        Ok(if le {
            u32::from_le_bytes([s[0], s[1], s[2], s[3]])
        } else {
            u32::from_be_bytes([s[0], s[1], s[2], s[3]])
        })
    };
    let read_i32 = |off: usize| -> Result<i32> { Ok(read_u32(off)? as i32) };
    let read_f32 = |off: usize| -> Result<f32> { Ok(f32::from_bits(read_u32(off)?)) };
    let read_f64 = |off: usize| -> Result<f64> {
        let s = bytes
            .get(off..off + 8)
            .ok_or_else(|| anyhow::anyhow!("unexpected EOF reading f64 at {off}"))?;
        Ok(if le {
            f64::from_le_bytes(s.try_into().unwrap())
        } else {
            f64::from_be_bytes(s.try_into().unwrap())
        })
    };

    let ifd_off = read_u32(4)? as usize;
    let entry_count = read_u16(ifd_off)? as usize;

    #[derive(Clone, Copy)]
    struct Entry {
        ty: u16,
        count: usize,
        val_off: usize,
    }

    let mut entries = std::collections::HashMap::<u16, Entry>::with_capacity(entry_count);
    for i in 0..entry_count {
        let base = ifd_off + 2 + i * 12;
        if base + 12 > bytes.len() {
            bail!("truncated DCP IFD entry {i}");
        }
        let tag = read_u16(base)?;
        let ty = read_u16(base + 2)?;
        let count = read_u32(base + 4)? as usize;
        let elem_size: usize = match ty {
            1 | 2 | 6 | 7 => 1, // BYTE, ASCII, SBYTE, UNDEFINED
            3 | 8 => 2,         // SHORT, SSHORT
            4 | 9 | 11 => 4,    // LONG, SLONG, FLOAT
            5 | 10 | 12 => 8,   // RATIONAL, SRATIONAL, DOUBLE
            _ => continue,
        };
        let total = count
            .checked_mul(elem_size)
            .ok_or_else(|| anyhow::anyhow!("DCP tag 0x{tag:04x} byte length overflow"))?;
        let val_off = if total <= 4 {
            base + 8
        } else {
            read_u32(base + 8)? as usize
        };
        if val_off.checked_add(total).is_none_or(|end| end > bytes.len()) {
            continue;
        }
        entries.insert(tag, Entry { ty, count, val_off });
    }

    let get_string = |tag: u16| -> String {
        let Some(e) = entries.get(&tag) else {
            return String::new();
        };
        let raw = &bytes[e.val_off..e.val_off + e.count];
        let trimmed = raw.split(|&b| b == 0).next().unwrap_or(raw);
        String::from_utf8_lossy(trimmed).trim().to_string()
    };

    let get_u16 = |tag: u16| -> Option<u16> {
        let e = entries.get(&tag)?;
        if e.count == 0 {
            return None;
        }
        match e.ty {
            3 | 8 => read_u16(e.val_off).ok(),
            4 | 9 => read_u32(e.val_off).ok().map(|v| v as u16),
            _ => None,
        }
    };

    let get_u32s = |tag: u16| -> Option<Vec<u32>> {
        let e = entries.get(&tag)?;
        let mut out = Vec::with_capacity(e.count);
        for i in 0..e.count {
            let v = match e.ty {
                3 => read_u16(e.val_off + i * 2).ok()? as u32,
                4 => read_u32(e.val_off + i * 4).ok()?,
                _ => return None,
            };
            out.push(v);
        }
        Some(out)
    };

    let get_f64s = |tag: u16| -> Option<Vec<f64>> {
        let e = entries.get(&tag)?;
        let mut out = Vec::with_capacity(e.count);
        for i in 0..e.count {
            let v = match e.ty {
                3 => read_u16(e.val_off + i * 2).ok()? as f64,
                4 => read_u32(e.val_off + i * 4).ok()? as f64,
                5 => {
                    let n = read_u32(e.val_off + i * 8).ok()? as f64;
                    let d = read_u32(e.val_off + i * 8 + 4).ok()? as f64;
                    if d == 0.0 { 0.0 } else { n / d }
                }
                8 => read_u16(e.val_off + i * 2).ok()? as i16 as f64,
                9 => read_i32(e.val_off + i * 4).ok()? as f64,
                10 => {
                    let n = read_i32(e.val_off + i * 8).ok()? as f64;
                    let d = read_i32(e.val_off + i * 8 + 4).ok()? as f64;
                    if d == 0.0 { 0.0 } else { n / d }
                }
                11 => read_f32(e.val_off + i * 4).ok()? as f64,
                12 => read_f64(e.val_off + i * 8).ok()?,
                _ => return None,
            };
            out.push(v);
        }
        Some(out)
    };

    let parse_mat3 = |tag: u16| -> Option<[[f64; 3]; 3]> {
        let v = get_f64s(tag)?;
        if v.len() != 9 || v.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let m = [
            [v[0], v[1], v[2]],
            [v[3], v[4], v[5]],
            [v[6], v[7], v[8]],
        ];
        (mat3_det(m).abs() > 1e-12).then_some(m)
    };

    let parse_hsv = |dims_tag: u16, data_tag: u16, enc_tag: u16| -> Option<HsvTable> {
        let dims = get_u32s(dims_tag)?;
        if dims.len() != 3 {
            return None;
        }
        let (h, s, v) = (dims[0] as usize, dims[1] as usize, dims[2] as usize);
        if h == 0 || s == 0 || v == 0 || h > 4096 || s > 4096 || v > 4096 {
            return None;
        }
        let n = h.checked_mul(s)?.checked_mul(v)?;
        let raw = get_f64s(data_tag)?;
        if raw.len() != n * 3 || raw.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let srgb_value = get_u32s(enc_tag)
            .and_then(|e| e.first().copied())
            .unwrap_or(0)
            == 1;
        let mut data = Vec::with_capacity(n);
        for chunk in raw.chunks_exact(3) {
            data.push([
                chunk[0] as f32,
                (chunk[1] as f32).max(0.0),
                (chunk[2] as f32).max(0.0),
            ]);
        }
        Some(HsvTable {
            hue_divisions: h,
            sat_divisions: s,
            val_divisions: v,
            srgb_value,
            data,
        })
    };

    let parse_tone_curve = |tag: u16| -> Option<Vec<[f32; 2]>> {
        let raw = get_f64s(tag)?;
        if raw.len() < 4 || raw.len() % 2 != 0 || raw.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let mut pts: Vec<[f32; 2]> = Vec::with_capacity(raw.len() / 2);
        for pair in raw.chunks_exact(2) {
            let x = (pair[0] as f32).clamp(0.0, 1.0);
            let y = (pair[1] as f32).clamp(0.0, 1.0);
            if let Some(prev) = pts.last() {
                if x < prev[0] {
                    return None;
                }
            }
            pts.push([x, y]);
        }
        Some(pts)
    };

    let color_matrix = [
        parse_mat3(TAG_COLOR_MATRIX_1),
        parse_mat3(TAG_COLOR_MATRIX_2),
    ];
    let forward_matrix = [
        parse_mat3(TAG_FORWARD_MATRIX_1),
        parse_mat3(TAG_FORWARD_MATRIX_2),
    ];
    if color_matrix[0].is_none() && forward_matrix[0].is_none() {
        bail!("DCP profile has neither ColorMatrix1 nor ForwardMatrix1");
    }

    let illuminant = [
        get_u16(TAG_CALIBRATION_ILLUMINANT_1).unwrap_or(21),
        get_u16(TAG_CALIBRATION_ILLUMINANT_2).unwrap_or(0),
    ];
    let hue_sat_map = [
        parse_hsv(
            TAG_PROFILE_HUE_SAT_MAP_DIMS,
            TAG_PROFILE_HUE_SAT_MAP_DATA_1,
            TAG_PROFILE_HUE_SAT_MAP_ENCODING,
        ),
        parse_hsv(
            TAG_PROFILE_HUE_SAT_MAP_DIMS,
            TAG_PROFILE_HUE_SAT_MAP_DATA_2,
            TAG_PROFILE_HUE_SAT_MAP_ENCODING,
        ),
    ];
    let look_table = parse_hsv(
        TAG_PROFILE_LOOK_TABLE_DIMS,
        TAG_PROFILE_LOOK_TABLE_DATA,
        TAG_PROFILE_LOOK_TABLE_ENCODING,
    );
    let tone_curve = parse_tone_curve(TAG_PROFILE_TONE_CURVE);
    let baseline_exposure_offset = get_f64s(TAG_BASELINE_EXPOSURE_OFFSET)
        .and_then(|v| v.first().copied())
        .filter(|v| v.is_finite())
        .unwrap_or(0.0)
        .clamp(-4.0, 4.0);

    Ok(DcpProfile {
        name: get_string(TAG_PROFILE_NAME),
        camera_model: get_string(TAG_UNIQUE_CAMERA_MODEL),
        illuminant,
        color_matrix,
        forward_matrix,
        hue_sat_map,
        look_table,
        tone_curve,
        baseline_exposure_offset,
    })
}

/// Normalize a camera make/model string for exact token matching.
fn normalize_model(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_space = false;
        } else if !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim().to_string()
}

/// Check if a `.dcp`'s `UniqueCameraModel` matches a photo's EXIF `make` and `model`.
/// Avoids false prefix collisions (e.g. `SONY ILCE-7` does NOT match `ILCE-7M4`).
pub fn camera_model_matches(dcp_model: &str, make: &str, model: &str) -> bool {
    let dm = normalize_model(dcp_model);
    let mo = normalize_model(model);
    if dm.is_empty() || mo.is_empty() {
        return false;
    }
    if dm == mo {
        return true;
    }
    let mk = normalize_model(make);
    if !mk.is_empty() {
        let full = if mo.starts_with(&mk) {
            mo.clone()
        } else {
            format!("{mk} {mo}")
        };
        if dm == full {
            return true;
        }
        // Handle first make token (e.g. "NIKON CORPORATION" -> "nikon", "FUJIFILM" -> "fujifilm")
        if let Some(first_mk) = mk.split_whitespace().next() {
            let short_full = if mo.starts_with(first_mk) {
                mo.clone()
            } else {
                format!("{first_mk} {mo}")
            };
            if dm == short_full {
                return true;
            }
        }
    }
    // Strip leading make token from dcp_model if photo model omitted make
    if let Some((_, rest)) = dm.split_once(' ') {
        if rest == mo {
            return true;
        }
    }
    false
}

/// Scan directories (recursively up to depth 3) for `.dcp` files and classify camera match.
pub fn scan_dcp_directories(
    dirs: &[PathBuf],
    camera_make: &str,
    camera_model: &str,
) -> Vec<DcpProfileInfo> {
    let mut found = Vec::new();
    let mut seen_paths = HashSet::<PathBuf>::new();

    fn walk(dir: &Path, depth: usize, out: &mut Vec<PathBuf>, seen: &mut HashSet<PathBuf>) {
        if depth > 3 {
            return;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk(&p, depth + 1, out, seen);
            } else if p
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("dcp"))
            {
                let canon = std::fs::canonicalize(&p).unwrap_or(p);
                if seen.insert(canon.clone()) {
                    out.push(canon);
                }
            }
        }
    }

    let mut dcp_paths = Vec::new();
    for d in dirs {
        walk(d, 0, &mut dcp_paths, &mut seen_paths);
    }

    for path in dcp_paths {
        let Ok(prof) = load_dcp(&path) else {
            continue;
        };
        let matched = camera_model_matches(&prof.camera_model, camera_make, camera_model);
        let path_str = path.to_string_lossy().to_string();
        found.push(DcpProfileInfo {
            id: format!("dcp:{path_str}"),
            name: prof.name,
            camera_model: prof.camera_model,
            path: path_str,
            matched,
            dual_illuminant: prof.color_matrix[1].is_some() || prof.forward_matrix[1].is_some(),
            has_hue_sat: prof.hue_sat_map[0].is_some(),
            has_look_table: prof.look_table.is_some(),
            has_tone_curve: prof.tone_curve.is_some(),
        });
    }

    found.sort_by(|a, b| {
        b.matched
            .cmp(&a.matched)
            .then_with(|| a.camera_model.to_lowercase().cmp(&b.camera_model.to_lowercase()))
            .then_with(|| a.name.to_lowercase().cmp(&b.name.to_lowercase()))
    });
    found
}

// =============================================================================
// Color Science & DNG Chapter 6 Evaluation
// =============================================================================

/// CIE D50 white point in XYZ (DNG / ICC PCS).
const D50_XYZ: [f64; 3] = [0.96422, 1.0, 0.82521];

/// Linear sRGB (D65) -> XYZ D65.
const SRGB_TO_XYZ_D65: [[f64; 3]; 3] = [
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
];

/// XYZ D65 -> Linear sRGB (D65).
const XYZ_D65_TO_SRGB: [[f64; 3]; 3] = [
    [3.2404542, -1.5371385, -0.4985314],
    [-0.9692660, 1.8760108, 0.0415560],
    [0.0556434, -0.2040259, 1.0572252],
];

/// Bradford chromatic adaptation: XYZ D65 -> XYZ D50.
const BRADFORD_D65_TO_D50: [[f64; 3]; 3] = [
    [1.0478112, 0.0228866, -0.0501270],
    [0.0295424, 0.9904844, -0.0170491],
    [-0.0092345, 0.0150436, 0.7521316],
];

/// Bradford chromatic adaptation: XYZ D50 -> XYZ D65.
const BRADFORD_D50_TO_D65: [[f64; 3]; 3] = [
    [0.9555766, -0.0230393, 0.0631636],
    [-0.0282895, 1.0099416, 0.0210077],
    [0.0122982, -0.0204830, 1.3299098],
];

/// XYZ D50 -> Linear ProPhoto RGB (ROMM RGB, D50 white point).
const XYZ_D50_TO_PROPHOTO: [[f64; 3]; 3] = [
    [1.3459433, -0.2556075, -0.0511118],
    [-0.5445989, 1.5081673, 0.0205351],
    [0.0000000, 0.0000000, 1.2118128],
];

/// Linear ProPhoto RGB -> XYZ D50.
const PROPHOTO_TO_XYZ_D50: [[f64; 3]; 3] = [
    [0.7976749, 0.1351917, 0.0313534],
    [0.2880402, 0.7118741, 0.0000857],
    [0.0000000, 0.0000000, 0.8252100],
];


mod apply;
#[cfg(feature = "wgpu-backend")]
pub mod gpu;
#[cfg(all(test,feature = "wgpu-backend"))]
mod cleaned_gpu_tests;
use apply::mat3_det;

#[cfg(test)]
mod tests;
