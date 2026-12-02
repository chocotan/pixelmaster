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
#[derive(Debug, Clone)]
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

fn illuminant_kelvin(code: u16) -> f64 {
    match code {
        1 => 5500.0,  // Daylight
        2 => 4200.0,  // Fluorescent
        3 => 2856.0,  // Tungsten
        4 => 5500.0,  // Flash
        9 => 5500.0,  // Fine weather
        10 => 6500.0, // Cloudy
        11 => 7500.0, // Shade
        12 => 6500.0, // Daylight fluorescent
        13 => 5000.0, // Day white fluorescent
        14 => 4200.0, // Cool white fluorescent
        15 => 3450.0, // White fluorescent
        17 => 2856.0, // Standard light A
        18 => 4874.0, // Standard light B
        19 => 6774.0, // Standard light C
        20 => 5503.0, // D55
        21 => 6504.0, // D65
        22 => 7504.0, // D75
        23 => 5003.0, // D50
        24 => 3200.0, // ISO studio tungsten
        _ => 6504.0,
    }
}

fn mat3_det(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

fn mat3_inv(m: [[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let det = mat3_det(m);
    if det.abs() <= 1e-12 || !det.is_finite() {
        return None;
    }
    let inv = 1.0 / det;
    Some([
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv,
            (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv,
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv,
        ],
        [
            (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv,
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv,
            (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv,
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv,
            (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv,
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv,
        ],
    ])
}

fn mat3_mul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

fn mat3_mul_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn mat3_lerp(a: [[f64; 3]; 3], b: [[f64; 3]; 3], g: f64) -> [[f64; 3]; 3] {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = g * a[r][c] + (1.0 - g) * b[r][c];
        }
    }
    out
}

fn to_f32_mat(m: [[f64; 3]; 3]) -> [[f32; 3]; 3] {
    [
        [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32],
        [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32],
        [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32],
    ]
}

#[inline]
fn mul_mat3_f32(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

impl HsvTable {
    pub fn blend(a: &HsvTable, b: &HsvTable, g: f64) -> Option<HsvTable> {
        if (a.hue_divisions, a.sat_divisions, a.val_divisions)
            != (b.hue_divisions, b.sat_divisions, b.val_divisions)
        {
            return None;
        }
        let g = g.clamp(0.0, 1.0) as f32;
        let data = a
            .data
            .iter()
            .zip(&b.data)
            .map(|(x, y)| [g * x[0] + (1.0 - g) * y[0], g * x[1] + (1.0 - g) * y[1], g * x[2] + (1.0 - g) * y[2]])
            .collect();
        Some(HsvTable {
            hue_divisions: a.hue_divisions,
            sat_divisions: a.sat_divisions,
            val_divisions: a.val_divisions,
            srgb_value: a.srgb_value,
            data,
        })
    }

    #[inline]
    fn entry(&self, v: usize, h: usize, s: usize) -> [f32; 3] {
        self.data
            .get((v * self.hue_divisions + h) * self.sat_divisions + s)
            .copied()
            .unwrap_or([0.0, 1.0, 1.0])
    }

    #[inline]
    fn lookup(&self, h_deg: f32, s: f32, v: f32) -> [f32; 3] {
        let mut hw = h_deg % 360.0;
        if hw < 0.0 {
            hw += 360.0;
        }
        let hf = (hw / 360.0 * self.hue_divisions as f32).clamp(0.0, self.hue_divisions as f32);
        let h0 = (hf as usize).min(self.hue_divisions - 1);
        let h1 = (h0 + 1) % self.hue_divisions;
        let th = (hf - h0 as f32).clamp(0.0, 1.0);

        let axis = |x: f32, n: usize| {
            if n <= 1 {
                return (0, 0, 0.0f32);
            }
            let f = x.clamp(0.0, 1.0) * (n - 1) as f32;
            let i0 = (f as usize).min(n - 2);
            let i1 = i0 + 1;
            (i0, i1, (f - i0 as f32).clamp(0.0, 1.0))
        };
        let (s0, s1, ts) = axis(s, self.sat_divisions);
        let (v0, v1, tv) = axis(v, self.val_divisions);

        let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ]
        };
        let plane = |vi: usize| {
            let lo = lerp3(self.entry(vi, h0, s0), self.entry(vi, h0, s1), ts);
            let hi = lerp3(self.entry(vi, h1, s0), self.entry(vi, h1, s1), ts);
            lerp3(lo, hi, th)
        };
        if v0 == v1 {
            plane(v0)
        } else {
            lerp3(plane(v0), plane(v1), tv)
        }
    }

    #[inline]
    pub fn apply(&self, rgb: [f32; 3]) -> [f32; 3] {
        let max_c = rgb[0].max(rgb[1]).max(rgb[2]);
        if !max_c.is_finite() || max_c <= 0.0 {
            return rgb;
        }
        let min_c = rgb[0].min(rgb[1]).min(rgb[2]);
        let d = max_c - min_c;
        let hue = if d <= 0.0 {
            0.0
        } else if max_c == rgb[0] {
            let mut r = (rgb[1] - rgb[2]) / d;
            if r < 0.0 {
                r += 6.0;
            }
            r * 60.0
        } else if max_c == rgb[1] {
            ((rgb[2] - rgb[0]) / d + 2.0) * 60.0
        } else {
            ((rgb[0] - rgb[1]) / d + 4.0) * 60.0
        };
        let sat = d / max_c;
        let v_idx = if self.srgb_value {
            linear_to_srgb(max_c.min(1.0))
        } else {
            max_c
        };
        let [shift, ss, vs] = self.lookup(hue, sat, v_idx);
        let limited = |x: f32, scale: f32| -> f32 {
            if x <= 1.0 {
                (x * scale).min(1.0)
            } else {
                x * scale.min(1.0)
            }
        };
        let s2 = limited(sat, ss).clamp(0.0, 1.0);
        let v2 = if self.srgb_value && max_c <= 1.0 {
            if (vs - 1.0).abs() < 1e-6 {
                max_c
            } else {
                srgb_to_linear((v_idx * vs).min(1.0))
            }
        } else if self.srgb_value {
            max_c * srgb_to_linear(vs.min(1.0)).min(1.0)
        } else {
            limited(max_c, vs)
        };
        hsv_to_rgb(hue + shift, s2, v2)
    }
}

#[inline]
fn hsv_to_rgb(hue_deg: f32, s: f32, v: f32) -> [f32; 3] {
    let mut h = hue_deg % 360.0;
    if h < 0.0 {
        h += 360.0;
    }
    let hp = h / 60.0;
    let sector = (hp.floor() as i32).clamp(0, 5);
    let f = hp - sector as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    match sector {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

/// Pre-baked 4096-entry monotone cubic spline LUT for DNG `ProfileToneCurve`.
struct ToneCurveLut {
    lut: Vec<f32>,
}

impl ToneCurveLut {
    const N: usize = 4096;

    fn from_points(pts: &[[f32; 2]]) -> Self {
        let n = pts.len();
        if n < 2 {
            return Self {
                lut: (0..Self::N).map(|i| i as f32 / (Self::N - 1) as f32).collect(),
            };
        }
        // Fritsch-Carlson monotone cubic Hermite tangents
        let mut h = vec![0.0f64; n - 1];
        let mut d = vec![0.0f64; n - 1];
        for i in 0..n - 1 {
            h[i] = (pts[i + 1][0] - pts[i][0]) as f64;
            d[i] = if h[i] > 1e-9 {
                (pts[i + 1][1] - pts[i][1]) as f64 / h[i]
            } else {
                0.0
            };
        }
        let mut m = vec![0.0f64; n];
        m[0] = d[0];
        m[n - 1] = d[n - 2];
        for i in 1..n - 1 {
            if d[i - 1] * d[i] <= 0.0 {
                m[i] = 0.0;
            } else {
                let w1 = 2.0 * h[i] + h[i - 1];
                let w2 = h[i] + 2.0 * h[i - 1];
                m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
            }
        }
        for i in 0..n - 1 {
            if d[i].abs() < 1e-12 {
                m[i] = 0.0;
                m[i + 1] = 0.0;
            } else {
                let a = m[i] / d[i];
                let b = m[i + 1] / d[i];
                let r = a * a + b * b;
                if r > 9.0 {
                    let t = 3.0 / r.sqrt();
                    m[i] = t * a * d[i];
                    m[i + 1] = t * b * d[i];
                }
            }
        }

        let eval = |x: f64| -> f32 {
            if x <= pts[0][0] as f64 {
                return pts[0][1];
            }
            if x >= pts[n - 1][0] as f64 {
                return pts[n - 1][1];
            }
            let mut lo = 0;
            let mut hi = n - 1;
            while lo + 1 < hi {
                let mid = (lo + hi) / 2;
                if (pts[mid][0] as f64) <= x {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let dx = h[lo];
            if dx <= 1e-9 {
                return pts[lo][1];
            }
            let t = (x - pts[lo][0] as f64) / dx;
            let t2 = t * t;
            let t3 = t2 * t;
            let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
            let h10 = t3 - 2.0 * t2 + t;
            let h01 = -2.0 * t3 + 3.0 * t2;
            let h11 = t3 - t2;
            let y = h00 * pts[lo][1] as f64
                + h10 * dx * m[lo]
                + h01 * pts[lo + 1][1] as f64
                + h11 * dx * m[lo + 1];
            (y as f32).clamp(0.0, 1.0)
        };

        let mut lut = Vec::with_capacity(Self::N);
        for i in 0..Self::N {
            lut.push(eval(i as f64 / (Self::N - 1) as f64));
        }
        Self { lut }
    }

    #[inline]
    fn sample(&self, x: f32) -> f32 {
        if x <= 0.0 {
            return self.lut[0];
        }
        if x >= 1.0 {
            // Preserve highlight headroom linearly above 1.0
            return self.lut[Self::N - 1] + (x - 1.0);
        }
        let f = x * (Self::N - 1) as f32;
        let i0 = (f as usize).min(Self::N - 2);
        let t = f - i0 as f32;
        self.lut[i0] + (self.lut[i0 + 1] - self.lut[i0]) * t
    }

    /// Adobe/DNG hue-preserving RGB tone curve (maps min & max through curve,
    /// interpolates middle channel linearly to avoid hue shift).
    #[inline]
    fn apply_hue_preserving(&self, rgb: [f32; 3]) -> [f32; 3] {
        let mut idx = [0usize, 1, 2];
        if rgb[idx[0]] > rgb[idx[1]] {
            idx.swap(0, 1);
        }
        if rgb[idx[1]] > rgb[idx[2]] {
            idx.swap(1, 2);
        }
        if rgb[idx[0]] > rgb[idx[1]] {
            idx.swap(0, 1);
        }
        let lo = rgb[idx[0]];
        let mid = rgb[idx[1]];
        let hi = rgb[idx[2]];
        let lo2 = self.sample(lo);
        let hi2 = self.sample(hi);
        let mid2 = if hi > lo + 1e-7 {
            lo2 + (hi2 - lo2) * ((mid - lo) / (hi - lo))
        } else {
            lo2
        };
        let mut out = [0.0f32; 3];
        out[idx[0]] = lo2;
        out[idx[1]] = mid2;
        out[idx[2]] = hi2;
        out
    }
}

impl DcpProfile {
    /// Compute illuminant interpolation weight `g` in `[0, 1]` (`g = 1` -> illuminant 1).
    pub fn illuminant_weight(&self, kelvin: f64) -> f64 {
        let has_two = self.color_matrix[1].is_some() || self.forward_matrix[1].is_some();
        if !has_two || self.illuminant[1] == 0 {
            return 1.0;
        }
        let t1 = illuminant_kelvin(self.illuminant[0]);
        let t2 = illuminant_kelvin(self.illuminant[1]);
        if (t1 - t2).abs() < 1.0 {
            return 1.0;
        }
        let inv_t = 1.0 / kelvin.clamp(1500.0, 25000.0);
        let inv_1 = 1.0 / t1;
        let inv_2 = 1.0 / t2;
        ((inv_t - inv_2) / (inv_1 - inv_2)).clamp(0.0, 1.0)
    }

    /// Build the 3×3 matrix from LibRaw's linear sRGB (D65) to DNG Linear ProPhoto RGB (D50).
    fn srgb_to_prophoto_matrix(&self, raw_meta: Option<&RawColorMeta>, g: f64) -> [[f32; 3]; 3] {
        let fallback_in = mat3_mul(
            XYZ_D50_TO_PROPHOTO,
            mat3_mul(BRADFORD_D65_TO_D50, SRGB_TO_XYZ_D65),
        );
        let Some(meta) = raw_meta else {
            return to_f32_mat(fallback_in);
        };
        // Row-normalize LibRaw's rgb_cam so daylight-neutral camera RGB [1,1,1] -> sRGB [1,1,1]
        let mut rgb_cam = [[0.0f64; 3]; 3];
        for r in 0..3 {
            let row_sum =
                meta.rgb_cam[r][0] as f64 + meta.rgb_cam[r][1] as f64 + meta.rgb_cam[r][2] as f64;
            if row_sum.abs() < 1e-6 {
                return to_f32_mat(fallback_in);
            }
            for c in 0..3 {
                rgb_cam[r][c] = meta.rgb_cam[r][c] as f64 / row_sum;
            }
        }
        let Some(cam_from_srgb) = mat3_inv(rgb_cam) else {
            return to_f32_mat(fallback_in);
        };

        // Camera WB-neutral RGB -> XYZ D50 via ForwardMatrix (preferred) or ColorMatrix
        let cam_to_xyz_d50 = if let Some(fm1) = self.forward_matrix[0] {
            let fm = match self.forward_matrix[1] {
                Some(fm2) => mat3_lerp(fm1, fm2, g),
                None => fm1,
            };
            // Ensure exact D50 white-point neutrality for [1, 1, 1]
            let w = mat3_mul_vec(fm, [1.0, 1.0, 1.0]);
            if w[0] > 1e-6 && w[1] > 1e-6 && w[2] > 1e-6 {
                let mut norm_fm = fm;
                for r in 0..3 {
                    let s = D50_XYZ[r] / w[r];
                    for c in 0..3 {
                        norm_fm[r][c] *= s;
                    }
                }
                norm_fm
            } else {
                fm
            }
        } else if let Some(cm1) = self.color_matrix[0] {
            let cm = match self.color_matrix[1] {
                Some(cm2) => mat3_lerp(cm1, cm2, g),
                None => cm1,
            };
            let Some(inv_cm) = mat3_inv(cm) else {
                return to_f32_mat(fallback_in);
            };
            // Scale columns by cam_neutral = CM * D50_XYZ so [1,1,1] maps to D50_XYZ
            let cam_neutral = mat3_mul_vec(cm, D50_XYZ);
            let mut m = inv_cm;
            for r in 0..3 {
                for c in 0..3 {
                    m[r][c] *= cam_neutral[c];
                }
            }
            m
        } else {
            return to_f32_mat(fallback_in);
        };

        let m_srgb_to_pp = mat3_mul(
            XYZ_D50_TO_PROPHOTO,
            mat3_mul(cam_to_xyz_d50, cam_from_srgb),
        );
        to_f32_mat(m_srgb_to_pp)
    }

    /// Apply this `.dcp` profile to `base` in parallel across CPU threads, returning a new
    /// `DecodedImage` ready for `ProductHalideEngine::load_source`.
    /// `amount` is `0..200` (`100` = 100% profile strength).
    pub fn apply_to_decoded(
        &self,
        base: &DecodedImage,
        raw_meta: Option<&RawColorMeta>,
        amount: f32,
    ) -> DecodedImage {
        let blend_k = (amount / 100.0).clamp(0.0, 2.0);
        if blend_k <= 1e-5 {
            return DecodedImage {
                width: base.width,
                height: base.height,
                pixels_f16: base.pixels_f16.clone(),
                encoding: base.encoding,
                as_shot_wb: base.as_shot_wb,
                format: base.format.clone(),
                exif: base.exif.clone(),
            };
        }

        let kelvin = base
            .as_shot_wb
            .map(|wb| wb.kelvin as f64)
            .unwrap_or(5500.0);
        let g = self.illuminant_weight(kelvin);
        let m_in = self.srgb_to_prophoto_matrix(
            if base.is_linear() { raw_meta } else { None },
            g,
        );
        let m_out = to_f32_mat(mat3_mul(
            XYZ_D65_TO_SRGB,
            mat3_mul(BRADFORD_D50_TO_D65, PROPHOTO_TO_XYZ_D50),
        ));

        let hue_sat = match (&self.hue_sat_map[0], &self.hue_sat_map[1]) {
            (Some(a), Some(b)) => HsvTable::blend(a, b, g).or_else(|| Some(a.clone())),
            (Some(a), None) => Some(a.clone()),
            (None, Some(b)) => Some(b.clone()),
            (None, None) => None,
        };
        let look = self.look_table.as_ref();
        let curve = self.tone_curve.as_deref().map(ToneCurveLut::from_points);
        let exp_scale = 2.0f32.powf(self.baseline_exposure_offset as f32);
        let is_linear_src = base.is_linear();

        let src = &base.pixels_f16;
        let mut dst = vec![0u8; src.len()];
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(16);
        let total_pixels = src.len() / 8;
        let chunk_pixels = total_pixels.div_ceil(threads).max(1);
        let chunk_bytes = chunk_pixels * 8;

        std::thread::scope(|scope| {
            for (src_chunk, dst_chunk) in src.chunks(chunk_bytes).zip(dst.chunks_mut(chunk_bytes)) {
                let hue_sat_ref = hue_sat.as_ref();
                let curve_ref = curve.as_ref();
                scope.spawn(move || {
                    for (sp, dp) in src_chunk.chunks_exact(8).zip(dst_chunk.chunks_exact_mut(8)) {
                        let r0 = half::f16::from_le_bytes([sp[0], sp[1]]).to_f32();
                        let g0 = half::f16::from_le_bytes([sp[2], sp[3]]).to_f32();
                        let b0 = half::f16::from_le_bytes([sp[4], sp[5]]).to_f32();

                        let orig_lin = if is_linear_src {
                            [r0, g0, b0]
                        } else {
                            [srgb_to_linear(r0), srgb_to_linear(g0), srgb_to_linear(b0)]
                        };

                        let mut pp = mul_mat3_f32(&m_in, orig_lin);
                        if let Some(hs) = hue_sat_ref {
                            pp = hs.apply(pp);
                        }
                        if (exp_scale - 1.0).abs() > 1e-6 {
                            pp = [pp[0] * exp_scale, pp[1] * exp_scale, pp[2] * exp_scale];
                        }
                        if let Some(lt) = look {
                            pp = lt.apply(pp);
                        }
                        if let Some(tc) = curve_ref {
                            pp = tc.apply_hue_preserving(pp);
                        }
                        let dcp_lin = mul_mat3_f32(&m_out, pp);

                        let blended_lin = [
                            (orig_lin[0] + (dcp_lin[0] - orig_lin[0]) * blend_k).max(0.0),
                            (orig_lin[1] + (dcp_lin[1] - orig_lin[1]) * blend_k).max(0.0),
                            (orig_lin[2] + (dcp_lin[2] - orig_lin[2]) * blend_k).max(0.0),
                        ];
                        let out = if is_linear_src {
                            blended_lin
                        } else {
                            [
                                linear_to_srgb(blended_lin[0]).clamp(0.0, 1.0),
                                linear_to_srgb(blended_lin[1]).clamp(0.0, 1.0),
                                linear_to_srgb(blended_lin[2]).clamp(0.0, 1.0),
                            ]
                        };

                        dp[0..2].copy_from_slice(&half::f16::from_f32(out[0]).to_le_bytes());
                        dp[2..4].copy_from_slice(&half::f16::from_f32(out[1]).to_le_bytes());
                        dp[4..6].copy_from_slice(&half::f16::from_f32(out[2]).to_le_bytes());
                        dp[6..8].copy_from_slice(&sp[6..8]);
                    }
                });
            }
        });

        DecodedImage {
            width: base.width,
            height: base.height,
            pixels_f16: dst,
            encoding: base.encoding,
            as_shot_wb: base.as_shot_wb,
            format: base.format.clone(),
            exif: base.exif.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::{ExifInfo, SourceEncoding};

    fn make_synthetic_dcp(little: bool) -> Vec<u8> {
        let u16b = |v: u16| if little { v.to_le_bytes().to_vec() } else { v.to_be_bytes().to_vec() };
        let u32b = |v: u32| if little { v.to_le_bytes().to_vec() } else { v.to_be_bytes().to_vec() };
        let srat = |v: f64| {
            let n = (v * 10000.0).round() as i32;
            let d = 10000i32;
            let mut b = if little { n.to_le_bytes().to_vec() } else { n.to_be_bytes().to_vec() };
            b.extend(if little { d.to_le_bytes() } else { d.to_be_bytes() });
            b
        };
        let f32b = |v: f32| if little { v.to_le_bytes().to_vec() } else { v.to_be_bytes().to_vec() };
        let ascii = |s: &str| {
            let mut b = s.as_bytes().to_vec();
            b.push(0);
            b
        };

        let mut entries: Vec<(u16, u16, u32, Vec<u8>)> = vec![
            (TAG_UNIQUE_CAMERA_MODEL, 2, 14, ascii("SONY ILCE-7M4")),
            (TAG_COLOR_MATRIX_1, 10, 9, [0.9, -0.3, -0.05, -0.4, 1.2, 0.2, -0.05, 0.15, 0.7].iter().flat_map(|v| srat(*v)).collect()),
            (TAG_CALIBRATION_ILLUMINANT_1, 3, 1, [u16b(21), vec![0, 0]].concat()),
            (TAG_PROFILE_NAME, 2, 16, ascii("Camera Standard")),
            (TAG_PROFILE_HUE_SAT_MAP_DIMS, 4, 3, [u32b(2), u32b(2), u32b(1)].concat()),
            (
                TAG_PROFILE_HUE_SAT_MAP_DATA_1,
                11,
                12,
                [0.0f32, 1.0, 1.0, 4.0, 1.12, 1.0, 0.0, 1.0, 1.0, -4.0, 0.92, 1.0]
                    .iter()
                    .flat_map(|v| f32b(*v))
                    .collect(),
            ),
            (
                TAG_PROFILE_TONE_CURVE,
                11,
                6,
                [0.0f32, 0.0, 0.5, 0.55, 1.0, 1.0].iter().flat_map(|v| f32b(*v)).collect(),
            ),
        ];
        entries.sort_by_key(|e| e.0);

        let mut out = if little { b"IIRC".to_vec() } else { b"MMCR".to_vec() };
        out.extend(u32b(8));
        let n = entries.len();
        let mut data_off = 8 + 2 + n * 12 + 4;
        let mut ifd = u16b(n as u16);
        let mut tail = Vec::new();
        for (tag, ty, count, payload) in &entries {
            ifd.extend(u16b(*tag));
            ifd.extend(u16b(*ty));
            ifd.extend(u32b(*count));
            if payload.len() <= 4 {
                let mut p = payload.clone();
                p.resize(4, 0);
                ifd.extend(p);
            } else {
                ifd.extend(u32b(data_off as u32));
                tail.extend(payload);
                data_off += payload.len();
                if data_off % 2 == 1 {
                    tail.push(0);
                    data_off += 1;
                }
            }
        }
        ifd.extend(u32b(0));
        out.extend(ifd);
        out.extend(tail);
        out
    }

    #[test]
    fn parses_little_and_big_endian_dcp_and_matches_camera_models() {
        for le in [true, false] {
            let bytes = make_synthetic_dcp(le);
            assert!(is_dcp(&bytes));
            let prof = parse_dcp(&bytes).unwrap();
            assert_eq!(prof.name, "Camera Standard");
            assert_eq!(prof.camera_model, "SONY ILCE-7M4");
            assert!(prof.color_matrix[0].is_some());
            assert!(prof.hue_sat_map[0].is_some());
            assert!(prof.tone_curve.is_some());
            assert!(camera_model_matches(&prof.camera_model, "SONY", "ILCE-7M4"));
            assert!(camera_model_matches(&prof.camera_model, "Sony", "ILCE-7M4"));
            assert!(camera_model_matches(&prof.camera_model, "", "ILCE-7M4"));
            assert!(!camera_model_matches(&prof.camera_model, "SONY", "ILCE-7"));
            assert!(!camera_model_matches(&prof.camera_model, "SONY", "ILCE-7CM2"));
        }
    }

    #[test]
    fn neutral_gray_remains_neutral_through_dcp_pipeline() {
        let prof = parse_dcp(&make_synthetic_dcp(true)).unwrap();
        let mut pixels = Vec::with_capacity(8);
        for v in [0.5f32, 0.5, 0.5, 1.0] {
            pixels.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
        }
        let img = DecodedImage {
            width: 1,
            height: 1,
            pixels_f16: pixels,
            encoding: SourceEncoding::LinearSrgb,
            as_shot_wb: Some(crate::raw::AsShotWb { kelvin: 6500.0, tint: 0.0 }),
            format: "RAW".into(),
            exif: ExifInfo::default(),
        };
        let meta = RawColorMeta {
            make: "SONY".into(),
            model: "ILCE-7M4".into(),
            rgb_cam: [
                [1.4, -0.3, -0.1],
                [-0.2, 1.3, -0.1],
                [0.0, -0.2, 1.2],
            ],
        };
        let out = prof.apply_to_decoded(&img, Some(&meta), 100.0);
        let r = half::f16::from_le_bytes([out.pixels_f16[0], out.pixels_f16[1]]).to_f32();
        let g = half::f16::from_le_bytes([out.pixels_f16[2], out.pixels_f16[3]]).to_f32();
        let b = half::f16::from_le_bytes([out.pixels_f16[4], out.pixels_f16[5]]).to_f32();
        assert!((r - g).abs() < 0.005 && (g - b).abs() < 0.005, "neutral gray drifted: {r} {g} {b}");
        assert!(r > 0.52 && r < 0.58, "expected tone curve lift at 0.5 -> ~0.55, got {r}");
    }

    #[test]
    fn parses_real_rawtherapee_sony_dcp_if_present() {
        let path = Path::new("/home/choco/Downloads/RawTherapee/rtdata/dcpprofiles/SONY ILCE-7M4.dcp");
        if !path.is_file() {
            return;
        }
        let prof = load_dcp(path).unwrap();
        assert!(camera_model_matches(&prof.camera_model, "SONY", "ILCE-7M4"));
        assert!(prof.color_matrix[0].is_some());
    }
}
