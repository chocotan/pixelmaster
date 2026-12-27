//! DNG Camera Profiles (`.dcp`, Adobe DNG Specification Chapter 6):
//! pure-Rust parser, camera-model matcher, and parallel linear-light evaluator.
//!
//! Supports:
//! - Little-endian (`IIRC`) and big-endian (`MMCR`) `.dcp` files up to 64 MiB
//! - `UniqueCameraModel`, `ProfileName`, `BaselineExposureOffset`
//! - Single-, dual-, and DNG 1.6 triple-illuminant `ColorMatrix1/2/3`, `ForwardMatrix1/2/3`, `IlluminantData1/2/3` interpolation
//! - 2.5D/3D `ProfileHueSatMapData1/2/3` (linear or sRGB value encoding)
//! - 3D `ProfileLookTableData` (linear or sRGB value encoding)
//! - `ProfileToneCurve` (monotone cubic spline with hue-preserving RGB application)
//! - Continuous profile amount blending (`0..200%`)

use crate::decode::{linear_to_srgb, srgb_to_linear, DecodedImage};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// Largest `.dcp` file accepted (64 MiB).
pub const MAX_DCP_BYTES: u64 = 64 << 20;

/// Largest external `camera_model_aliases.json` accepted (4 MiB).
const MAX_ALIAS_JSON_BYTES: u64 = 4 << 20;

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
// DNG 1.6 triple-illuminant calibration tags.
const TAG_CALIBRATION_ILLUMINANT_3: u16 = 0xCD31; // 52529
const TAG_COLOR_MATRIX_3: u16 = 0xCD33; // 52531
const TAG_FORWARD_MATRIX_3: u16 = 0xCD34; // 52532
const TAG_ILLUMINANT_DATA_1: u16 = 0xCD35; // 52533
const TAG_ILLUMINANT_DATA_2: u16 = 0xCD36; // 52534
const TAG_ILLUMINANT_DATA_3: u16 = 0xCD37; // 52535
const TAG_PROFILE_HUE_SAT_MAP_DATA_3: u16 = 0xCD39; // 52537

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

/// Parsed DNG Camera Profile (`.dcp`, supporting DNG 1.4 dual-illuminant & DNG 1.6 triple-illuminant).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct DcpProfile {
    pub name: String,
    pub camera_model: String,
    pub illuminant: [u16; 2],
    pub color_matrix: [Option<[[f64; 3]; 3]>; 2],
    pub forward_matrix: [Option<[[f64; 3]; 3]>; 2],
    pub hue_sat_map: [Option<HsvTable>; 2],
    /// DNG 1.6 third calibration illuminant code (`CalibrationIlluminant3`, tag `52529`).
    pub illuminant_3: u16,
    /// DNG 1.6 optional custom CIE `(x, y)` chromaticities from `IlluminantData1/2/3` (`52533..=52535`).
    pub illuminant_xy: [Option<[f64; 2]>; 3],
    /// DNG 1.6 third color matrix (`ColorMatrix3`, tag `52531`).
    pub color_matrix_3: Option<[[f64; 3]; 3]>,
    /// DNG 1.6 third forward matrix (`ForwardMatrix3`, tag `52532`).
    pub forward_matrix_3: Option<[[f64; 3]; 3]>,
    /// DNG 1.6 third hue/sat/val table (`ProfileHueSatMapData3`, tag `52537`).
    pub hue_sat_map_3: Option<HsvTable>,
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
    #[serde(default)]
    pub triple_illuminant: bool,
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

#[derive(Clone, Copy)]
struct IfdEntry {
    ty: u16,
    count: usize,
    val_off: usize,
}

struct DcpIfd<'a> {
    bytes: &'a [u8],
    le: bool,
    entries: HashMap<u16, IfdEntry>,
}

impl<'a> DcpIfd<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self> {
        if !is_dcp(bytes) {
            bail!("not a DNG camera profile (.dcp)");
        }
        if bytes.len() < 10 {
            bail!("truncated DCP header");
        }
        let le = bytes[0] == b'I';
        let mut ifd = Self {
            bytes,
            le,
            entries: HashMap::new(),
        };
        let ifd_off = ifd.read_u32(4)? as usize;
        let entry_count = ifd.read_u16(ifd_off)? as usize;
        ifd.entries.reserve(entry_count);

        for i in 0..entry_count {
            let base = ifd_off + 2 + i * 12;
            if base + 12 > bytes.len() {
                bail!("truncated DCP IFD entry {i}");
            }
            let tag = ifd.read_u16(base)?;
            let ty = ifd.read_u16(base + 2)?;
            let count = ifd.read_u32(base + 4)? as usize;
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
                ifd.read_u32(base + 8)? as usize
            };
            if val_off.checked_add(total).is_none_or(|end| end > bytes.len()) {
                continue;
            }
            ifd.entries.insert(tag, IfdEntry { ty, count, val_off });
        }
        Ok(ifd)
    }

    fn read_u16(&self, off: usize) -> Result<u16> {
        let s = self
            .bytes
            .get(off..off + 2)
            .ok_or_else(|| anyhow::anyhow!("unexpected EOF reading u16 at {off}"))?;
        Ok(if self.le {
            u16::from_le_bytes([s[0], s[1]])
        } else {
            u16::from_be_bytes([s[0], s[1]])
        })
    }

    fn read_u32(&self, off: usize) -> Result<u32> {
        let s = self
            .bytes
            .get(off..off + 4)
            .ok_or_else(|| anyhow::anyhow!("unexpected EOF reading u32 at {off}"))?;
        Ok(if self.le {
            u32::from_le_bytes([s[0], s[1], s[2], s[3]])
        } else {
            u32::from_be_bytes([s[0], s[1], s[2], s[3]])
        })
    }

    fn read_i32(&self, off: usize) -> Result<i32> {
        Ok(self.read_u32(off)? as i32)
    }

    fn read_f32(&self, off: usize) -> Result<f32> {
        Ok(f32::from_bits(self.read_u32(off)?))
    }

    fn read_f64(&self, off: usize) -> Result<f64> {
        let s = self
            .bytes
            .get(off..off + 8)
            .ok_or_else(|| anyhow::anyhow!("unexpected EOF reading f64 at {off}"))?;
        let arr = [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]];
        Ok(if self.le {
            f64::from_le_bytes(arr)
        } else {
            f64::from_be_bytes(arr)
        })
    }

    fn get_string(&self, tag: u16) -> String {
        let Some(e) = self.entries.get(&tag) else {
            return String::new();
        };
        let raw = &self.bytes[e.val_off..e.val_off + e.count];
        let trimmed = raw.split(|&b| b == 0).next().unwrap_or(raw);
        String::from_utf8_lossy(trimmed).trim().to_string()
    }

    fn get_u16(&self, tag: u16) -> Option<u16> {
        let e = self.entries.get(&tag)?;
        if e.count == 0 {
            return None;
        }
        match e.ty {
            3 | 8 => self.read_u16(e.val_off).ok(),
            4 | 9 => self.read_u32(e.val_off).ok().map(|v| v as u16),
            _ => None,
        }
    }

    fn get_u32s(&self, tag: u16) -> Option<Vec<u32>> {
        let e = self.entries.get(&tag)?;
        let mut out = Vec::with_capacity(e.count);
        for i in 0..e.count {
            let v = match e.ty {
                3 => self.read_u16(e.val_off + i * 2).ok()? as u32,
                4 => self.read_u32(e.val_off + i * 4).ok()?,
                _ => return None,
            };
            out.push(v);
        }
        Some(out)
    }

    fn read_numeric_elem(&self, e: IfdEntry, idx: usize) -> Option<f64> {
        match e.ty {
            3 => self.read_u16(e.val_off + idx * 2).ok().map(|v| v as f64),
            4 => self.read_u32(e.val_off + idx * 4).ok().map(|v| v as f64),
            5 => {
                let n = self.read_u32(e.val_off + idx * 8).ok()? as f64;
                let d = self.read_u32(e.val_off + idx * 8 + 4).ok()? as f64;
                Some(if d == 0.0 { 0.0 } else { n / d })
            }
            8 => self
                .read_u16(e.val_off + idx * 2)
                .ok()
                .map(|v| v as i16 as f64),
            9 => self.read_i32(e.val_off + idx * 4).ok().map(|v| v as f64),
            10 => {
                let n = self.read_i32(e.val_off + idx * 8).ok()? as f64;
                let d = self.read_i32(e.val_off + idx * 8 + 4).ok()? as f64;
                Some(if d == 0.0 { 0.0 } else { n / d })
            }
            11 => self.read_f32(e.val_off + idx * 4).ok().map(|v| v as f64),
            12 => self.read_f64(e.val_off + idx * 8).ok(),
            _ => None,
        }
    }

    fn get_f64s(&self, tag: u16) -> Option<Vec<f64>> {
        let e = *self.entries.get(&tag)?;
        let mut out = Vec::with_capacity(e.count);
        for i in 0..e.count {
            out.push(self.read_numeric_elem(e, i)?);
        }
        Some(out)
    }

    fn parse_mat3(&self, tag: u16) -> Option<[[f64; 3]; 3]> {
        let v = self.get_f64s(tag)?;
        if v.len() != 9 || v.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let m = [[v[0], v[1], v[2]], [v[3], v[4], v[5]], [v[6], v[7], v[8]]];
        (mat3_det(m).abs() > 1e-12).then_some(m)
    }

    fn has_hsv_header(&self, dims_tag: u16, data_tag: u16) -> bool {
        let Some(dims) = self.get_u32s(dims_tag) else {
            return false;
        };
        if dims.len() != 3 {
            return false;
        }
        let (h, s, v) = (dims[0] as usize, dims[1] as usize, dims[2] as usize);
        if h == 0 || s == 0 || v == 0 || h > 4096 || s > 4096 || v > 4096 {
            return false;
        }
        let Some(expected) = h
            .checked_mul(s)
            .and_then(|x| x.checked_mul(v))
            .and_then(|x| x.checked_mul(3))
        else {
            return false;
        };
        self.entries.get(&data_tag).is_some_and(|e| {
            e.count == expected && matches!(e.ty, 3 | 4 | 5 | 8 | 9 | 10 | 11 | 12)
        })
    }

    fn parse_hsv(&self, dims_tag: u16, data_tag: u16, enc_tag: u16) -> Option<HsvTable> {
        let dims = self.get_u32s(dims_tag)?;
        if dims.len() != 3 {
            return None;
        }
        let (h, s, v) = (dims[0] as usize, dims[1] as usize, dims[2] as usize);
        if h == 0 || s == 0 || v == 0 || h > 4096 || s > 4096 || v > 4096 {
            return None;
        }
        let n = h.checked_mul(s)?.checked_mul(v)?;
        let raw = self.get_f64s(data_tag)?;
        if raw.len() != n * 3 || raw.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let srgb_value = self
            .get_u32s(enc_tag)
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
    }

    /// Parse DNG 1.6 `IlluminantData1/2/3` (`UNDEFINED`, tag `52533..=52535`).
    /// Type `0` encodes CIE `(x, y)` chromaticity as `u16 type=0` + two `URATIONAL` pairs.
    fn parse_illuminant_data(&self, tag: u16) -> Option<[f64; 2]> {
        let e = *self.entries.get(&tag)?;
        if !matches!(e.ty, 1 | 7) || e.count < 18 {
            return None;
        }
        let data_type = self.read_u16(e.val_off).ok()?;
        if data_type != 0 {
            return None;
        }
        let x_num = self.read_u32(e.val_off + 2).ok()? as f64;
        let x_den = self.read_u32(e.val_off + 6).ok()? as f64;
        let y_num = self.read_u32(e.val_off + 10).ok()? as f64;
        let y_den = self.read_u32(e.val_off + 14).ok()? as f64;
        if x_den <= 0.0 || y_den <= 0.0 {
            return None;
        }
        let x = x_num / x_den;
        let y = y_num / y_den;
        if !x.is_finite() || !y.is_finite() || !(0.05..=0.85).contains(&x) || !(0.05..=0.85).contains(&y) {
            return None;
        }
        Some([x, y])
    }

    fn parse_tone_curve(&self, tag: u16) -> Option<Vec<[f32; 2]>> {
        let raw = self.get_f64s(tag)?;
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
    }
}

/// Parse a DNG Camera Profile (`.dcp`) from raw bytes.
pub fn parse_dcp(bytes: &[u8]) -> Result<DcpProfile> {
    let ifd = DcpIfd::parse(bytes)?;

    let color_matrix = [
        ifd.parse_mat3(TAG_COLOR_MATRIX_1),
        ifd.parse_mat3(TAG_COLOR_MATRIX_2),
    ];
    let forward_matrix = [
        ifd.parse_mat3(TAG_FORWARD_MATRIX_1),
        ifd.parse_mat3(TAG_FORWARD_MATRIX_2),
    ];
    let color_matrix_3 = ifd.parse_mat3(TAG_COLOR_MATRIX_3);
    let forward_matrix_3 = ifd.parse_mat3(TAG_FORWARD_MATRIX_3);
    if color_matrix[0].is_none() && forward_matrix[0].is_none() {
        bail!("DCP profile has neither ColorMatrix1 nor ForwardMatrix1");
    }

    let illuminant = [
        ifd.get_u16(TAG_CALIBRATION_ILLUMINANT_1).unwrap_or(21),
        ifd.get_u16(TAG_CALIBRATION_ILLUMINANT_2).unwrap_or(0),
    ];
    let illuminant_3 = ifd.get_u16(TAG_CALIBRATION_ILLUMINANT_3).unwrap_or(0);
    let illuminant_xy = [
        ifd.parse_illuminant_data(TAG_ILLUMINANT_DATA_1),
        ifd.parse_illuminant_data(TAG_ILLUMINANT_DATA_2),
        ifd.parse_illuminant_data(TAG_ILLUMINANT_DATA_3),
    ];
    let hue_sat_map = [
        ifd.parse_hsv(
            TAG_PROFILE_HUE_SAT_MAP_DIMS,
            TAG_PROFILE_HUE_SAT_MAP_DATA_1,
            TAG_PROFILE_HUE_SAT_MAP_ENCODING,
        ),
        ifd.parse_hsv(
            TAG_PROFILE_HUE_SAT_MAP_DIMS,
            TAG_PROFILE_HUE_SAT_MAP_DATA_2,
            TAG_PROFILE_HUE_SAT_MAP_ENCODING,
        ),
    ];
    let hue_sat_map_3 = ifd.parse_hsv(
        TAG_PROFILE_HUE_SAT_MAP_DIMS,
        TAG_PROFILE_HUE_SAT_MAP_DATA_3,
        TAG_PROFILE_HUE_SAT_MAP_ENCODING,
    );
    let look_table = ifd.parse_hsv(
        TAG_PROFILE_LOOK_TABLE_DIMS,
        TAG_PROFILE_LOOK_TABLE_DATA,
        TAG_PROFILE_LOOK_TABLE_ENCODING,
    );
    let tone_curve = ifd.parse_tone_curve(TAG_PROFILE_TONE_CURVE);
    let baseline_exposure_offset = ifd
        .get_f64s(TAG_BASELINE_EXPOSURE_OFFSET)
        .and_then(|v| v.first().copied())
        .filter(|v| v.is_finite())
        .unwrap_or(0.0)
        .clamp(-4.0, 4.0);

    Ok(DcpProfile {
        name: ifd.get_string(TAG_PROFILE_NAME),
        camera_model: ifd.get_string(TAG_UNIQUE_CAMERA_MODEL),
        illuminant,
        color_matrix,
        forward_matrix,
        hue_sat_map,
        illuminant_3,
        illuminant_xy,
        color_matrix_3,
        forward_matrix_3,
        hue_sat_map_3,
        look_table,
        tone_curve,
        baseline_exposure_offset,
    })
}

fn validate_dng_matrix3(m: [[f64; 3]; 3], label: &str) -> Result<[[f64; 3]; 3]> {
    for row in &m {
        for &v in row {
            if !v.is_finite() {
                bail!("DNG {label} contains non-finite value");
            }
        }
    }
    let det = mat3_det(m);
    if !det.is_finite() || det.abs() <= 1e-12 {
        bail!("DNG {label} is singular (det={det:.3e})");
    }
    Ok(m)
}

/// Construct an in-memory `DcpProfile` directly from embedded DNG single- or dual-illuminant
/// color/forward matrices after validating that every provided 3×3 matrix is finite and
/// non-singular.
pub fn from_dng_matrices(
    camera_model: String,
    name: String,
    illum1: u16,
    cm1: [[f64; 3]; 3],
    fm1: Option<[[f64; 3]; 3]>,
    illum2: Option<(u16, [[f64; 3]; 3], Option<[[f64; 3]; 3]>)>,
) -> Result<DcpProfile> {
    let cm1 = validate_dng_matrix3(cm1, "ColorMatrix1")?;
    let fm1 = fm1
        .map(|m| validate_dng_matrix3(m, "ForwardMatrix1"))
        .transpose()?;
    let (illum2_code, cm2, fm2) = match illum2 {
        Some((code, m2, f2)) => {
            let cm2 = validate_dng_matrix3(m2, "ColorMatrix2")?;
            let fm2 = f2
                .map(|m| validate_dng_matrix3(m, "ForwardMatrix2"))
                .transpose()?;
            (code, Some(cm2), fm2)
        }
        None => (0, None, None),
    };
    let trimmed_name = name.trim();
    let profile_name = if trimmed_name.is_empty() {
        "DNG Embedded".to_string()
    } else {
        trimmed_name.to_string()
    };
    Ok(DcpProfile {
        name: profile_name,
        camera_model: camera_model.trim().to_string(),
        illuminant: [if illum1 == 0 { 21 } else { illum1 }, illum2_code],
        color_matrix: [Some(cm1), cm2],
        forward_matrix: [fm1, fm2],
        hue_sat_map: [None, None],
        illuminant_3: 0,
        illuminant_xy: [None, None, None],
        color_matrix_3: None,
        forward_matrix_3: None,
        hue_sat_map_3: None,
        look_table: None,
        tone_curve: None,
        baseline_exposure_offset: 0.0,
    })
}

impl DcpProfile {
    /// Associated-function wrapper around [`from_dng_matrices`].
    pub fn from_dng_matrices(
        camera_model: String,
        name: String,
        illum1: u16,
        cm1: [[f64; 3]; 3],
        fm1: Option<[[f64; 3]; 3]>,
        illum2: Option<(u16, [[f64; 3]; 3], Option<[[f64; 3]; 3]>)>,
    ) -> Result<Self> {
        from_dng_matrices(camera_model, name, illum1, cm1, fm1, illum2)
    }
}

// =============================================================================
// RawTherapee Camera Model Aliases & Open-Source DCP Discovery
// =============================================================================

/// Embedded RawTherapee standard camera model alias groups (35 upstream RawTherapee
/// `camera_model_aliases.json` groups + modern Canon/Sony/Nikon/Panasonic naming aliases).
const BUILTIN_CAMERA_MODEL_ALIASES: &[(&str, &[&str])] = &[
    // Upstream RawTherapee camera_model_aliases.json (35 groups)
    ("Canon EOS 100D", &["Canon EOS Kiss X7", "Canon EOS REBEL SL1"]),
    ("Canon EOS 200D", &["Canon EOS Kiss X9", "Canon EOS Rebel SL2"]),
    ("Canon EOS 250D", &["Canon EOS Kiss X10", "Canon EOS Rebel SL3", "Canon EOS 200D II"]),
    ("Canon EOS 300D", &["Canon EOS Kiss Digital", "Canon EOS Digital Rebel"]),
    ("Canon EOS 350D", &["Canon EOS 350D DIGITAL", "Canon EOS Kiss Digital N", "Canon EOS DIGITAL REBEL XT"]),
    ("Canon EOS 400D", &["Canon EOS 400D DIGITAL", "Canon EOS Kiss Digital X", "Canon EOS DIGITAL REBEL XTi"]),
    ("Canon EOS 450D", &["Canon EOS Kiss Digital X2", "Canon EOS Kiss X2", "Canon EOS DIGITAL REBEL XSi"]),
    ("Canon EOS 500D", &["Canon EOS Kiss X3", "Canon EOS REBEL T1i"]),
    ("Canon EOS 550D", &["Canon EOS Kiss X4", "Canon EOS REBEL T2i"]),
    ("Canon EOS 600D", &["Canon EOS Kiss X5", "Canon EOS REBEL T3i"]),
    ("Canon EOS 650D", &["Canon EOS Kiss X6i", "Canon EOS REBEL T4i"]),
    ("Canon EOS 700D", &["Canon EOS Kiss X7i", "Canon EOS REBEL T5i"]),
    ("Canon EOS 750D", &["Canon EOS Kiss X8i", "Canon EOS Rebel T6i"]),
    ("Canon EOS 760D", &["Canon EOS 8000D", "Canon EOS Rebel T6s"]),
    ("Canon EOS 800D", &["Canon EOS Kiss X9i", "Canon EOS Rebel T7i"]),
    ("Canon EOS 1000D", &["Canon EOS Kiss Digital F", "Canon EOS DIGITAL REBEL XS"]),
    ("Canon EOS 1200D", &["Canon EOS Kiss X70", "Canon EOS REBEL T5"]),
    ("Canon EOS 1300D", &["Canon EOS Kiss X80", "Canon EOS Rebel T6"]),
    ("Canon EOS 2000D", &["Canon EOS 1500D", "Canon EOS Kiss X90", "Canon EOS Rebel T7"]),
    ("Canon EOS 4000D", &["Canon EOS 3000D", "Canon EOS Rebel T100"]),
    ("FUJIFILM GFX 100", &["FUJIFILM GFX 100S", "FUJIFILM GFX100S"]),
    ("MINOLTA DYNAX 5D", &["Minolta Maxxum 5D", "Minolta Alpha 5D", "Minolta Alpha Sweet"]),
    ("MINOLTA DYNAX 7D", &["Minolta Maxxum 7D", "Minolta Alpha 7D"]),
    ("NIKON D800E", &["NIKON D800"]),
    ("Panasonic DC-FZ82", &["Panasonic DMC-FZ80", "Panasonic DMC-FZ85"]),
    ("Panasonic DC-GF9", &["Panasonic DC-GX800", "Panasonic DC-GX850"]),
    ("Panasonic DC-TZ100", &["Panasonic DC-ZS100", "Panasonic DC-ZS110", "Panasonic DC-TZ101", "Panasonic DC-TZ110", "Panasonic DMC-TZ100", "Panasonic DMC-ZS100"]),
    ("Panasonic DC-TZ91", &["Panasonic DC-TZ90", "Panasonic DC-TZ92", "Panasonic DC-TZ93", "Panasonic DC-ZS70"]),
    ("Panasonic DMC-G7", &["Panasonic DMC-G70"]),
    ("Panasonic DMC-G8", &["Panasonic DMC-G80", "Panasonic DMC-G81", "Panasonic DMC-G85"]),
    ("Panasonic DMC-GX85", &["Panasonic DMC-GX80", "Panasonic DMC-GX7MK2"]),
    ("Panasonic DMC-LX15", &["Panasonic DMC-LX9", "Panasonic DMC-LX10"]),
    ("Panasonic DMC-TZ61", &["Panasonic DMC-TZ60", "Panasonic DMC-ZS40"]),
    ("Panasonic DMC-TZ71", &["Panasonic DMC-TZ70", "Panasonic DMC-ZS50"]),
    ("Panasonic DMC-TZ81", &["Panasonic DMC-TZ80", "Panasonic DMC-TZ85", "Panasonic DMC-ZS60"]),
    // Common modern regional / naming aliases (Canon, Sony, Nikon, Panasonic)
    ("Canon EOS R5 Mark II", &["Canon EOS R5m2"]),
    ("Canon EOS R6 Mark II", &["Canon EOS R6m2"]),
    ("Canon EOS M50", &["Canon EOS Kiss M"]),
    ("Canon EOS M50 Mark II", &["Canon EOS M50m2", "Canon EOS Kiss M2"]),
    ("Canon EOS 77D", &["Canon EOS 9000D"]),
    ("Canon EOS 850D", &["Canon EOS Kiss X10i", "Canon EOS Rebel T8i"]),
    ("Canon EOS 1100D", &["Canon EOS Kiss X50", "Canon EOS REBEL T3"]),
    ("SONY ILCE-7", &["SONY Alpha 7", "SONY A7"]),
    ("SONY ILCE-7M2", &["SONY Alpha 7 II", "SONY A7 II", "SONY A7M2"]),
    ("SONY ILCE-7M3", &["SONY Alpha 7 III", "SONY A7 III", "SONY A7M3"]),
    ("SONY ILCE-7M4", &["SONY Alpha 7 IV", "SONY A7 IV", "SONY A7M4"]),
    ("SONY ILCE-7M5", &["SONY Alpha 7 V", "SONY A7 V", "SONY A7M5", "SonyA7M5"]),
    ("SONY ILCE-7C", &["SONY Alpha 7C", "SONY A7C"]),
    ("SONY ILCE-7CM2", &["SONY Alpha 7C II", "SONY A7C II", "SONY A7C Mark II", "SONY A7CM2"]),
    ("SONY ILCE-7CR", &["SONY Alpha 7CR", "SONY A7CR"]),
    ("SONY ILCE-7RM2", &["SONY Alpha 7R II", "SONY A7R II", "SONY A7RM2"]),
    ("SONY ILCE-7RM3", &["SONY Alpha 7R III", "SONY A7R III", "SONY A7RM3"]),
    ("SONY ILCE-7RM4", &["SONY Alpha 7R IV", "SONY A7R IV", "SONY A7RM4"]),
    ("SONY ILCE-7RM5", &["SONY Alpha 7R V", "SONY A7R V", "SONY A7RM5"]),
    ("SONY ILCE-7RM6", &["SONY Alpha 7R VI", "SONY A7R VI", "SONY A7RM6", "SonyA7RM6"]),
    ("SONY ILCE-7SM2", &["SONY Alpha 7S II", "SONY A7S II", "SONY A7SM2"]),
    ("SONY ILCE-7SM3", &["SONY Alpha 7S III", "SONY A7S III", "SONY A7SM3"]),
    ("SONY ILME-FX2", &["SONY FX2", "SONY Cinema Line FX2"]),
    ("SONY ILME-FX3", &["SONY FX3", "SONY Cinema Line FX3"]),
    ("SONY ILME-FX30", &["SONY FX30", "SONY Cinema Line FX30"]),
    ("SONY DSC-RX1RM3", &["SONY RX1R III", "SONY RX1R3", "SONY RX1RM3"]),
    ("SONY ZV-E1", &["SONY ZVE1"]),
    ("SONY ZV-E10M2", &["SONY ZV-E10 II", "SONY ZV-E10 Mark II", "SONY ZVE10M2"]),
    ("SONY ILCE-9", &["SONY Alpha 9", "SONY A9"]),
    ("SONY ILCE-9M2", &["SONY Alpha 9 II", "SONY A9 II", "SONY A9M2"]),
    ("SONY ILCE-9M3", &["SONY Alpha 9 III", "SONY A9 III", "SONY A9M3"]),
    ("SONY ILCE-1", &["SONY Alpha 1", "SONY A1"]),
    ("SONY ILCE-1M2", &["SONY Alpha 1 II", "SONY A1 II", "SONY A1M2"]),
    ("SONY ILCE-6000", &["SONY Alpha 6000", "SONY A6000"]),
    ("SONY ILCE-6300", &["SONY Alpha 6300", "SONY A6300"]),
    ("SONY ILCE-6400", &["SONY Alpha 6400", "SONY A6400"]),
    ("SONY ILCE-6500", &["SONY Alpha 6500", "SONY A6500"]),
    ("SONY ILCE-6600", &["SONY Alpha 6600", "SONY A6600"]),
    ("SONY ILCE-6700", &["SONY Alpha 6700", "SONY A6700"]),
    ("NIKON Z 6_2", &["NIKON Z6_2", "NIKON Z 6 II", "NIKON Z6 II"]),
    ("NIKON Z 7_2", &["NIKON Z7_2", "NIKON Z 7 II", "NIKON Z7 II"]),
    ("NIKON Z 6_3", &["NIKON Z6_3", "NIKON Z 6 III", "NIKON Z6 III"]),
    ("NIKON Z 5_2", &["NIKON Z5_2", "NIKON Z 5 II", "NIKON Z5 II"]),
    ("NIKON Z 50_2", &["NIKON Z50_2", "NIKON Z 50 II", "NIKON Z50 II"]),
    ("NIKON Z F", &["NIKON Zf"]),
    ("Panasonic DC-S5M2", &["Panasonic DC-S5 II", "Panasonic Lumix S5 II"]),
    ("Panasonic DC-G9M2", &["Panasonic DC-G9 II", "Panasonic Lumix G9 II"]),
    ("Panasonic DC-GH5", &["Panasonic DMC-GH5"]),
    ("Panasonic DC-GH6", &["Panasonic DMC-GH6"]),
];

const KNOWN_BRAND_PREFIXES: &[&str] = &[
    "canon",
    "fujifilm",
    "hasselblad",
    "kodak",
    "leaf",
    "leica",
    "minolta",
    "nikon",
    "olympus",
    "om system",
    "panasonic",
    "pentax",
    "phase one",
    "ricoh",
    "samsung",
    "sigma",
    "sony",
];

fn env_non_empty_path(var: &str) -> Option<PathBuf> {
    std::env::var_os(var)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

fn user_raw_profiles_root() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        env_non_empty_path("APPDATA").map(|p| p.join("pixelmaster").join("raw-profiles"))
    }
    #[cfg(target_os = "macos")]
    {
        env_non_empty_path("XDG_DATA_HOME")
            .or_else(|| {
                env_non_empty_path("HOME").map(|h| h.join("Library").join("Application Support"))
            })
            .map(|p| p.join("pixelmaster").join("raw-profiles"))
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        env_non_empty_path("XDG_DATA_HOME")
            .or_else(|| env_non_empty_path("HOME").map(|h| h.join(".local").join("share")))
            .map(|p| p.join("pixelmaster").join("raw-profiles"))
    }
}

/// Priority-ordered candidate `raw-profiles` root directories (may or may not exist on disk).
/// Shared between open-source DCP discovery and factory white-balance presets.
pub(crate) fn raw_profiles_root_candidates() -> Vec<PathBuf> {
    let mut roots = Vec::with_capacity(5);
    if let Some(dir) = env_non_empty_path("PM_RAW_PROFILES_DIR") {
        roots.push(dir);
    }
    if let Some(dir) = user_raw_profiles_root() {
        roots.push(dir);
    }
    if let Some(exe_dir) = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
    {
        roots.push(exe_dir.join("raw-profiles"));
    }
    let manifest_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../raw-profiles");
    roots.push(manifest_root);
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.join("raw-profiles"));
    }
    roots
}

/// Canonical user drop-in DCP directory (`~/.config/pixelmaster/dcp/` on Linux,
/// `~/Library/Application Support/pixelmaster/dcp/` on macOS, `%APPDATA%\pixelmaster\dcp\` on Windows).
pub fn user_dcp_drop_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        env_non_empty_path("APPDATA").map(|p| p.join("pixelmaster").join("dcp"))
    }
    #[cfg(target_os = "macos")]
    {
        env_non_empty_path("XDG_CONFIG_HOME")
            .or_else(|| {
                env_non_empty_path("HOME").map(|h| h.join("Library").join("Application Support"))
            })
            .map(|p| p.join("pixelmaster").join("dcp"))
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        env_non_empty_path("XDG_CONFIG_HOME")
            .or_else(|| env_non_empty_path("HOME").map(|h| h.join(".config")))
            .map(|p| p.join("pixelmaster").join("dcp"))
    }
}

/// Origin category for an auto-discovered `.dcp` profile path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DcpSourceOrigin {
    /// User drop-in directory (`~/.config/pixelmaster/dcp/`).
    UserDropIn,
    /// Standard OS CameraRaw profile directory.
    SystemCameraRaw,
    /// Open-source / RawTherapee / `raw-profiles` directory.
    OpenSource,
}

fn system_camera_raw_dcp_dirs() -> Vec<PathBuf> {
    #[allow(unused_mut)]
    let mut dirs = Vec::new();
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = env_non_empty_path("HOME") {
            dirs.push(
                home.join("Library")
                    .join("Application Support")
                    .join("Adobe")
                    .join("CameraRaw")
                    .join("CameraProfiles"),
            );
        }
        dirs.push(PathBuf::from(
            "/Library/Application Support/Adobe/CameraRaw/CameraProfiles",
        ));
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(appdata) = env_non_empty_path("APPDATA") {
            dirs.push(
                appdata
                    .join("Adobe")
                    .join("CameraRaw")
                    .join("CameraProfiles"),
            );
        }
        if let Some(progdata) = env_non_empty_path("PROGRAMDATA") {
            dirs.push(
                progdata
                    .join("Adobe")
                    .join("CameraRaw")
                    .join("CameraProfiles"),
            );
        }
    }
    dirs
}

/// Classify whether a discovered `.dcp` file came from the user's drop-in directory,
/// a system CameraRaw folder, or an open-source `raw-profiles` / RawTherapee folder.
pub fn classify_dcp_origin(path: &Path) -> DcpSourceOrigin {
    let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    if let Some(drop_dir) = user_dcp_drop_dir() {
        let drop_canon = std::fs::canonicalize(&drop_dir).unwrap_or(drop_dir);
        if canon.starts_with(&drop_canon) {
            return DcpSourceOrigin::UserDropIn;
        }
    }
    #[cfg(target_os = "macos")]
    if let Some(home) = env_non_empty_path("HOME") {
        let alt = home.join(".config").join("pixelmaster").join("dcp");
        let alt_canon = std::fs::canonicalize(&alt).unwrap_or(alt);
        if canon.starts_with(&alt_canon) {
            return DcpSourceOrigin::UserDropIn;
        }
    }
    for sys_dir in system_camera_raw_dcp_dirs() {
        let sys_canon = std::fs::canonicalize(&sys_dir).unwrap_or(sys_dir);
        if canon.starts_with(&sys_canon) {
            return DcpSourceOrigin::SystemCameraRaw;
        }
    }
    DcpSourceOrigin::OpenSource
}

/// Discover existing user, system, and open-source DCP directories in priority order:
/// 1. `$PM_RAW_PROFILES_DIR/dcp`
/// 2. User drop-in dir (`~/.config/pixelmaster/dcp/`, macOS Application Support, Windows `%APPDATA%`)
/// 3. User data dir (`$XDG_DATA_HOME/pixelmaster/raw-profiles/dcp`, etc.)
/// 4. Executable-adjacent & repository `raw-profiles/dcp`
/// 5. Standard OS CameraRaw `CameraProfiles` & RawTherapee `dcpprofiles` directories
pub fn default_dcp_directories() -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    let roots = raw_profiles_root_candidates();
    let mut roots_iter = roots.into_iter();
    if env_non_empty_path("PM_RAW_PROFILES_DIR").is_some() {
        if let Some(env_root) = roots_iter.next() {
            candidates.push(env_root.join("dcp"));
        }
    }
    if let Some(drop_dir) = user_dcp_drop_dir() {
        candidates.push(drop_dir);
    }
    #[cfg(target_os = "macos")]
    if let Some(home) = env_non_empty_path("HOME") {
        candidates.push(home.join(".config").join("pixelmaster").join("dcp"));
    }
    candidates.extend(roots_iter.map(|root| root.join("dcp")));
    candidates.extend(system_camera_raw_dcp_dirs());

    #[cfg(target_os = "linux")]
    {
        if let Some(cfg_root) = env_non_empty_path("XDG_CONFIG_HOME")
            .or_else(|| env_non_empty_path("HOME").map(|h| h.join(".config")))
        {
            candidates.push(cfg_root.join("RawTherapee").join("dcpprofiles"));
            candidates.push(cfg_root.join("RawTherapee5").join("dcpprofiles"));
        }
        if let Some(data_root) = env_non_empty_path("XDG_DATA_HOME")
            .or_else(|| env_non_empty_path("HOME").map(|h| h.join(".local").join("share")))
        {
            candidates.push(data_root.join("RawTherapee").join("dcpprofiles"));
        }
        candidates.push(PathBuf::from("/usr/share/rawtherapee/dcpprofiles"));
        candidates.push(PathBuf::from("/usr/local/share/rawtherapee/dcpprofiles"));
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = env_non_empty_path("HOME") {
            candidates.push(
                home.join("Library")
                    .join("Application Support")
                    .join("RawTherapee")
                    .join("dcpprofiles"),
            );
        }
        candidates.push(PathBuf::from(
            "/Applications/RawTherapee.app/Contents/Resources/share/dcpprofiles",
        ));
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(local) = env_non_empty_path("LOCALAPPDATA") {
            candidates.push(local.join("RawTherapee").join("dcpprofiles"));
        }
        candidates.push(PathBuf::from(r"C:\Program Files\RawTherapee\dcpprofiles"));
    }

    let mut out = Vec::new();
    let mut seen = HashSet::<PathBuf>::new();
    for dir in candidates {
        if !dir.is_dir() {
            continue;
        }
        let canon = std::fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
        if seen.insert(canon.clone()) {
            out.push(canon);
        }
    }
    out
}

/// Normalize a camera make/model string for exact token matching.
pub(crate) fn normalize_model(s: &str) -> String {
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

/// Canonicalize common EXIF manufacturer strings to a concise brand identifier.
fn canonical_make(make: &str) -> String {
    let mk = normalize_model(make);
    if mk.is_empty() {
        return mk;
    }
    if mk.starts_with("nikon") {
        return "nikon".to_string();
    }
    if mk.starts_with("canon") {
        return "canon".to_string();
    }
    if mk.starts_with("sony") {
        return "sony".to_string();
    }
    if mk.starts_with("fujifilm") || mk.starts_with("fuji photo") {
        return "fujifilm".to_string();
    }
    if mk.starts_with("panasonic") || mk.starts_with("matsushita") {
        return "panasonic".to_string();
    }
    if mk.starts_with("olympus") {
        return "olympus".to_string();
    }
    if mk.starts_with("om digital") || mk.starts_with("om system") {
        return "om system".to_string();
    }
    if mk.starts_with("leica") {
        return "leica".to_string();
    }
    if mk.starts_with("pentax") {
        return "pentax".to_string();
    }
    if mk.starts_with("ricoh") {
        return "ricoh".to_string();
    }
    if mk.starts_with("konica minolta") || mk.starts_with("minolta") {
        return "minolta".to_string();
    }
    if mk.starts_with("eastman kodak") || mk.starts_with("kodak") {
        return "kodak".to_string();
    }
    if mk.starts_with("samsung") {
        return "samsung".to_string();
    }
    if mk.starts_with("phase one") {
        return "phase one".to_string();
    }
    if mk.starts_with("hasselblad") {
        return "hasselblad".to_string();
    }
    if mk.starts_with("sigma") {
        return "sigma".to_string();
    }
    if mk.starts_with("leaf") {
        return "leaf".to_string();
    }
    mk
}

fn push_unique(out: &mut Vec<String>, s: String) {
    if !s.is_empty() && !out.iter().any(|x| x == &s) {
        out.push(s);
    }
}

/// Expand compact generation tokens (`r5m2` -> `r5 mark ii`, `m1markii` -> `m1 mark ii`,
/// `gx7mk2` -> `gx7 mark ii`) while preserving standalone model names like `eos m2`.
fn expand_mark_tokens(norm: &str) -> String {
    let mut tokens: Vec<String> = Vec::new();
    for tok in norm.split_whitespace() {
        let mut expanded = false;
        for (suffix, roman) in [
            ("markvi", "vi"),
            ("markiv", "iv"),
            ("markiii", "iii"),
            ("markii", "ii"),
            ("markv", "v"),
            ("mkvi", "vi"),
            ("mkiv", "iv"),
            ("mkiii", "iii"),
            ("mkii", "ii"),
            ("mk6", "vi"),
            ("mk5", "v"),
            ("mk4", "iv"),
            ("mk3", "iii"),
            ("mk2", "ii"),
        ] {
            if let Some(prefix) = tok.strip_suffix(suffix) {
                if !prefix.is_empty() {
                    tokens.push(prefix.to_string());
                    tokens.push("mark".to_string());
                    tokens.push(roman.to_string());
                    expanded = true;
                    break;
                }
            }
        }
        if expanded {
            continue;
        }
        for (suffix, roman) in [("m2", "ii"), ("m3", "iii"), ("m4", "iv"), ("m5", "v"), ("m6", "vi")] {
            if let Some(prefix) = tok.strip_suffix(suffix) {
                let bytes = prefix.as_bytes();
                let valid_prefix = match bytes.last().copied() {
                    Some(b) if b.is_ascii_digit() => true,
                    Some(b'c' | b'r' | b's') if bytes.len() >= 2 => {
                        bytes[bytes.len() - 2].is_ascii_digit()
                    }
                    _ => false,
                };
                if valid_prefix {
                    tokens.push(prefix.to_string());
                    tokens.push("mark".to_string());
                    tokens.push(roman.to_string());
                    expanded = true;
                    break;
                }
            }
        }
        if !expanded {
            tokens.push(tok.to_string());
        }
    }
    tokens.join(" ")
}

fn expand_brand_variants(norm: &str) -> Vec<String> {
    let mut variants = Vec::with_capacity(6);
    push_unique(&mut variants, norm.to_string());

    let mark_expanded = expand_mark_tokens(norm);
    push_unique(&mut variants, mark_expanded);

    // Collect brand-specific rewrites from all current variants.
    let snapshot = variants.clone();
    for v in snapshot {
        // Canonicalize corporate brand prefix if present inside full model string.
        for (raw_prefix, canon_prefix) in [
            ("nikon corporation ", "nikon "),
            ("canon inc ", "canon "),
            ("sony corporation ", "sony "),
            ("olympus imaging corp ", "olympus "),
            ("olympus corporation ", "olympus "),
            ("om digital solutions ", "om system "),
            ("leica camera ag ", "leica "),
            ("konica minolta ", "minolta "),
            ("panasonic corporation ", "panasonic "),
            ("fujifilm corporation ", "fujifilm "),
            ("ricoh imaging company ltd ", "ricoh "),
            ("pentax corporation ", "pentax "),
        ] {
            if let Some(rest) = v.strip_prefix(raw_prefix) {
                push_unique(&mut variants, format!("{canon_prefix}{rest}"));
            }
        }

        // Panasonic Lumix / DC / DMC normalization.
        if let Some(rest) = v.strip_prefix("panasonic ") {
            let core = rest.strip_prefix("lumix ").unwrap_or(rest);
            push_unique(&mut variants, format!("panasonic {core}"));
            if let Some(tail) = core
                .strip_prefix("dc ")
                .or_else(|| core.strip_prefix("dmc "))
            {
                push_unique(&mut variants, format!("panasonic dc {tail}"));
                push_unique(&mut variants, format!("panasonic dmc {tail}"));
                push_unique(&mut variants, format!("panasonic {tail}"));
            } else if !core.is_empty() {
                push_unique(&mut variants, format!("panasonic dc {core}"));
                push_unique(&mut variants, format!("panasonic dmc {core}"));
            }
        }

        // Nikon Z series spacing and generation token normalization (`z 6 2` <-> `z6 2` <-> `z 6 ii` <-> `z6 ii`).
        if let Some(rest) = v.strip_prefix("nikon ") {
            let toks: Vec<&str> = rest.split_whitespace().collect();
            if toks.len() >= 2 && toks[0] == "z" {
                let mut joined = Vec::with_capacity(toks.len() - 1);
                joined.push(format!("z{}", toks[1]));
                joined.extend(toks[2..].iter().map(|s| (*s).to_string()));
                push_unique(&mut variants, format!("nikon {}", joined.join(" ")));
                if toks.len() == 3 {
                    if let Some(alt) = match toks[2] {
                        "2" => Some("ii"),
                        "3" => Some("iii"),
                        "ii" => Some("2"),
                        "iii" => Some("3"),
                        _ => None,
                    } {
                        push_unique(&mut variants, format!("nikon z {} {alt}", toks[1]));
                        push_unique(&mut variants, format!("nikon z{} {alt}", toks[1]));
                    }
                }
            } else if !toks.is_empty() && toks[0].starts_with('z') && toks[0].len() >= 2 {
                let after_z = &toks[0][1..];
                if after_z.bytes().all(|b| b.is_ascii_digit()) || after_z == "f" {
                    let mut split = Vec::with_capacity(toks.len() + 1);
                    split.push("z".to_string());
                    split.push(after_z.to_string());
                    split.extend(toks[1..].iter().map(|s| (*s).to_string()));
                    push_unique(&mut variants, format!("nikon {}", split.join(" ")));
                    if toks.len() == 2 {
                        if let Some(alt) = match toks[1] {
                            "2" => Some("ii"),
                            "3" => Some("iii"),
                            "ii" => Some("2"),
                            "iii" => Some("3"),
                            _ => None,
                        } {
                            push_unique(&mut variants, format!("nikon z {after_z} {alt}"));
                            push_unique(&mut variants, format!("nikon z{after_z} {alt}"));
                        }
                    }
                }
            }
        }

        // Fujifilm GFX spacing (`gfx 100s` <-> `gfx100s`, `gfx 50r` <-> `gfx50r`).
        if let Some(rest) = v.strip_prefix("fujifilm ") {
            if let Some(tail) = rest.strip_prefix("gfx ") {
                push_unique(&mut variants, format!("fujifilm gfx{tail}"));
            } else if let Some(tail) = rest.strip_prefix("gfx") {
                if tail.bytes().next().is_some_and(|b| b.is_ascii_digit()) {
                    push_unique(&mut variants, format!("fujifilm gfx {tail}"));
                }
            }
        }
    }

    variants
}

fn leading_brand(norm: &str) -> Option<&'static str> {
    for &brand in KNOWN_BRAND_PREFIXES {
        if norm.strip_prefix(brand).is_some_and(|r| r.starts_with(' ')) {
            return Some(brand);
        }
    }
    None
}

fn strip_leading_brand<'a>(norm: &'a str, brand: &str) -> Option<&'a str> {
    if brand.is_empty() {
        return None;
    }
    norm.strip_prefix(brand)
        .and_then(|r| r.strip_prefix(' '))
        .filter(|r| !r.is_empty())
}

/// Generate normalized candidate keys for a `(make, model)` pair (used by both DCP matching and
/// white-balance preset lookup).
pub(crate) fn camera_lookup_keys(make: &str, model: &str) -> Vec<String> {
    let mo = normalize_model(model);
    if mo.is_empty() {
        return Vec::new();
    }
    let mk_raw = normalize_model(make);
    let mk_canon = canonical_make(make);

    let mut seeds = Vec::with_capacity(6);
    if !mk_canon.is_empty() {
        if let Some(stripped) = strip_leading_brand(&mo, &mk_canon) {
            push_unique(&mut seeds, format!("{mk_canon} {stripped}"));
        } else if let Some(stripped) = strip_leading_brand(&mo, &mk_raw) {
            push_unique(&mut seeds, format!("{mk_canon} {stripped}"));
        } else if leading_brand(&mo).is_some() {
            // e.g. make = "RICOH IMAGING COMPANY, LTD.", model = "PENTAX K-1"
            push_unique(&mut seeds, mo.clone());
            push_unique(&mut seeds, format!("{mk_canon} {mo}"));
        } else {
            push_unique(&mut seeds, format!("{mk_canon} {mo}"));
        }
        if !mk_raw.is_empty() && mk_raw != mk_canon {
            if !mo.starts_with(&mk_raw) {
                push_unique(&mut seeds, format!("{mk_raw} {mo}"));
            }
            if let Some(first_mk) = mk_raw.split_whitespace().next() {
                if first_mk != mk_canon && !mo.starts_with(first_mk) {
                    push_unique(&mut seeds, format!("{first_mk} {mo}"));
                }
            }
        }
    }
    push_unique(&mut seeds, mo.clone());

    let mut out = Vec::new();
    for seed in seeds {
        for v in expand_brand_variants(&seed) {
            push_unique(&mut out, v);
        }
    }
    out
}

/// Union-Find equivalence table for camera model aliases.
struct AliasTable {
    class_of: HashMap<String, usize>,
}

struct AliasBuilder {
    parent: Vec<usize>,
    id_of: HashMap<String, usize>,
}

impl AliasBuilder {
    fn new() -> Self {
        Self {
            parent: Vec::new(),
            id_of: HashMap::new(),
        }
    }

    fn intern(&mut self, key: String) -> usize {
        if let Some(&id) = self.id_of.get(&key) {
            return id;
        }
        let id = self.parent.len();
        self.parent.push(id);
        self.id_of.insert(key, id);
        id
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            self.parent[rb] = ra;
        }
    }

    fn add_group<S: AsRef<str>>(&mut self, canonical: &str, aliases: &[S]) {
        let mut group_keys = Vec::new();
        let canon_norm = normalize_model(canonical);
        if !canon_norm.is_empty() {
            for v in expand_brand_variants(&canon_norm) {
                push_unique(&mut group_keys, v);
            }
        }
        for alias in aliases {
            let alias_norm = normalize_model(alias.as_ref());
            if !alias_norm.is_empty() {
                for v in expand_brand_variants(&alias_norm) {
                    push_unique(&mut group_keys, v);
                }
            }
        }
        let Some(first) = group_keys.first() else {
            return;
        };
        let root = self.intern(first.clone());
        for key in group_keys.into_iter().skip(1) {
            let id = self.intern(key);
            self.union(root, id);
        }
    }

    fn merge_json_file(&mut self, path: &Path) {
        let Ok(file) = std::fs::File::open(path) else {
            return;
        };
        let mut bytes = Vec::new();
        if file
            .take(MAX_ALIAS_JSON_BYTES.saturating_add(1))
            .read_to_end(&mut bytes)
            .is_err()
        {
            return;
        }
        if bytes.len() as u64 > MAX_ALIAS_JSON_BYTES {
            return;
        }
        let Ok(map) = serde_json::from_slice::<HashMap<String, Vec<String>>>(&bytes) else {
            return;
        };
        for (canonical, aliases) in map {
            self.add_group(&canonical, &aliases);
        }
    }

    fn build(mut self) -> AliasTable {
        let keys: Vec<(String, usize)> = self.id_of.iter().map(|(k, &v)| (k.clone(), v)).collect();
        let mut class_of = HashMap::with_capacity(keys.len());
        for (k, id) in keys {
            let root = self.find(id);
            class_of.insert(k, root);
        }
        AliasTable { class_of }
    }
}

impl AliasTable {
    fn from_alias_files(extra_files: &[PathBuf]) -> Self {
        let mut builder = AliasBuilder::new();
        for &(canonical, aliases) in BUILTIN_CAMERA_MODEL_ALIASES {
            builder.add_group(canonical, aliases);
        }
        let mut seen = HashSet::new();
        for path in extra_files {
            if !path.is_file() {
                continue;
            }
            let canon = std::fs::canonicalize(path).unwrap_or_else(|_| path.clone());
            if seen.insert(canon.clone()) {
                builder.merge_json_file(&canon);
            }
        }
        builder.build()
    }

    fn class_for(&self, key: &str) -> Option<usize> {
        self.class_of.get(key).copied()
    }
}

fn collect_alias_files_from_dirs(dirs: &[PathBuf]) -> Vec<PathBuf> {
    let mut files = Vec::new();
    for dir in dirs {
        let direct = dir.join("camera_model_aliases.json");
        if direct.is_file() {
            files.push(direct);
        }
        if let Some(parent) = dir.parent() {
            let sibling = parent.join("camera_model_aliases.json");
            if sibling.is_file() {
                files.push(sibling);
            }
        }
    }
    files
}

fn default_alias_table() -> &'static AliasTable {
    static ALIAS_TABLE: OnceLock<AliasTable> = OnceLock::new();
    ALIAS_TABLE.get_or_init(|| {
        let mut files = collect_alias_files_from_dirs(&default_dcp_directories());
        for root in raw_profiles_root_candidates() {
            let p = root.join("camera_model_aliases.json");
            if p.is_file() {
                files.push(p);
            }
        }
        AliasTable::from_alias_files(&files)
    })
}

/// Look up the alias equivalence-class ID for a precomputed set of normalized camera keys.
pub(crate) fn camera_alias_class_for_keys(keys: &[String]) -> Option<usize> {
    let table = default_alias_table();
    keys.iter().find_map(|k| table.class_for(k))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum MatchQuality {
    None = 0,
    Alias = 1,
    Exact = 2,
}

fn camera_model_match_quality(
    dcp_model: &str,
    make: &str,
    model: &str,
    aliases: &AliasTable,
) -> MatchQuality {
    let dm = normalize_model(dcp_model);
    let mo = normalize_model(model);
    if dm.is_empty() || mo.is_empty() {
        return MatchQuality::None;
    }

    let dcp_keys = expand_brand_variants(&dm);
    let mut photo_keys = camera_lookup_keys(make, model);

    // Direct exact / normalized comparison (including make-stripped profile model when EXIF make is absent).
    let dcp_stripped: Option<String> = dm.split_once(' ').map(|(_, rest)| rest.to_string());
    let dcp_brand = leading_brand(&dm)
        .or_else(|| dcp_keys.iter().find_map(|k| leading_brand(k)));
    if let Some(brand) = dcp_brand {
        // When photo EXIF omitted make (or gave a different phrasing), also test prefixing the
        // DCP's brand so regional aliases like ("", "EOS Kiss X7") or ("", "ZS100") resolve.
        if !photo_keys.iter().any(|k| leading_brand(k) == Some(brand)) {
            for v in expand_brand_variants(&format!("{brand} {mo}")) {
                push_unique(&mut photo_keys, v);
            }
        }
    }

    for dk in &dcp_keys {
        if photo_keys.iter().any(|pk| pk == dk) {
            return MatchQuality::Exact;
        }
    }
    if let Some(rest) = dcp_stripped.as_deref() {
        if rest == mo {
            return MatchQuality::Exact;
        }
    }

    // Alias equivalence-class lookup (handles Kiss/Rebel/EOS, Alpha/ILCE, Lumix/DMC/DC, etc.).
    let mut dcp_classes = HashSet::new();
    for dk in &dcp_keys {
        if let Some(cls) = aliases.class_for(dk) {
            dcp_classes.insert(cls);
        }
    }
    if !dcp_classes.is_empty() {
        for pk in &photo_keys {
            if let Some(cls) = aliases.class_for(pk) {
                if dcp_classes.contains(&cls) {
                    return MatchQuality::Alias;
                }
            }
        }
    }

    MatchQuality::None
}

/// Check if a `.dcp`'s `UniqueCameraModel` matches a photo's EXIF `make` and `model`.
/// First checks normalized exact forms, then falls back to RawTherapee / built-in alias
/// equivalence classes (e.g. Kiss/Rebel/EOS, Alpha/ILCE, Lumix/DMC/DC, R5m2/R5 Mark II).
/// Avoids false prefix collisions (e.g. `SONY ILCE-7` does NOT match `ILCE-7M4`).
pub fn camera_model_matches(dcp_model: &str, make: &str, model: &str) -> bool {
    camera_model_match_quality(dcp_model, make, model, default_alias_table()) != MatchQuality::None
}

fn load_dcp_info(path: &Path) -> Result<DcpProfileInfo> {
    let bytes = read_dcp_bytes(path)?;
    let ifd = DcpIfd::parse(&bytes)?;

    let has_cm1 = ifd.parse_mat3(TAG_COLOR_MATRIX_1).is_some();
    let has_fm1 = ifd.parse_mat3(TAG_FORWARD_MATRIX_1).is_some();
    if !has_cm1 && !has_fm1 {
        bail!("DCP profile has neither ColorMatrix1 nor ForwardMatrix1");
    }

    let mut name = ifd.get_string(TAG_PROFILE_NAME);
    if name.is_empty() {
        name = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("DCP Profile")
            .to_string();
    }
    let camera_model = ifd.get_string(TAG_UNIQUE_CAMERA_MODEL);
    let path_str = path.to_string_lossy().to_string();
    let has_tone_curve = ifd.entries.get(&TAG_PROFILE_TONE_CURVE).is_some_and(|e| {
        e.count >= 4 && e.count % 2 == 0 && matches!(e.ty, 3 | 4 | 5 | 8 | 9 | 10 | 11 | 12)
    });

    let dual_illuminant = ifd.parse_mat3(TAG_COLOR_MATRIX_2).is_some()
        || ifd.parse_mat3(TAG_FORWARD_MATRIX_2).is_some();
    let triple_illuminant = ifd.parse_mat3(TAG_COLOR_MATRIX_3).is_some()
        || ifd.parse_mat3(TAG_FORWARD_MATRIX_3).is_some()
        || ifd.has_hsv_header(
            TAG_PROFILE_HUE_SAT_MAP_DIMS,
            TAG_PROFILE_HUE_SAT_MAP_DATA_3,
        );
    let has_hue_sat = ifd.has_hsv_header(
        TAG_PROFILE_HUE_SAT_MAP_DIMS,
        TAG_PROFILE_HUE_SAT_MAP_DATA_1,
    ) || ifd.has_hsv_header(
        TAG_PROFILE_HUE_SAT_MAP_DIMS,
        TAG_PROFILE_HUE_SAT_MAP_DATA_2,
    ) || ifd.has_hsv_header(
        TAG_PROFILE_HUE_SAT_MAP_DIMS,
        TAG_PROFILE_HUE_SAT_MAP_DATA_3,
    );

    Ok(DcpProfileInfo {
        id: format!("dcp:{path_str}"),
        name,
        camera_model,
        path: path_str,
        matched: false,
        dual_illuminant,
        triple_illuminant,
        has_hue_sat,
        has_look_table: ifd.has_hsv_header(
            TAG_PROFILE_LOOK_TABLE_DIMS,
            TAG_PROFILE_LOOK_TABLE_DATA,
        ),
        has_tone_curve,
    })
}

struct ScannedEntry {
    info: DcpProfileInfo,
    dir_priority: usize,
    quality: MatchQuality,
}

fn scan_dcp_directories_detailed(
    dirs: &[PathBuf],
    camera_make: &str,
    camera_model: &str,
    dedup_by_profile_identity: bool,
    use_cached_default_aliases: bool,
) -> Vec<ScannedEntry> {
    let local_aliases = if use_cached_default_aliases {
        None
    } else {
        let custom_alias_files = collect_alias_files_from_dirs(dirs);
        (!custom_alias_files.is_empty()).then(|| {
            let mut all_files = collect_alias_files_from_dirs(&default_dcp_directories());
            all_files.extend(custom_alias_files);
            AliasTable::from_alias_files(&all_files)
        })
    };
    let aliases = local_aliases.as_ref().unwrap_or_else(|| default_alias_table());

    fn walk(
        dir: &Path,
        depth: usize,
        dir_priority: usize,
        out: &mut Vec<(usize, PathBuf)>,
        seen: &mut HashSet<PathBuf>,
    ) {
        if depth > 3 {
            return;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                walk(&p, depth + 1, dir_priority, out, seen);
            } else if p
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("dcp"))
            {
                let canon = std::fs::canonicalize(&p).unwrap_or(p);
                if seen.insert(canon.clone()) {
                    out.push((dir_priority, canon));
                }
            }
        }
    }

    let mut dcp_paths = Vec::new();
    let mut seen_paths = HashSet::<PathBuf>::new();
    for (priority, d) in dirs.iter().enumerate() {
        walk(d, 0, priority, &mut dcp_paths, &mut seen_paths);
    }

    let mut found = Vec::new();
    let mut seen_identities = HashSet::<(String, String)>::new();
    for (dir_priority, path) in dcp_paths {
        let Ok(mut info) = load_dcp_info(&path) else {
            continue;
        };
        if dedup_by_profile_identity {
            let identity = (
                normalize_model(&info.camera_model),
                info.name.to_lowercase(),
            );
            if !seen_identities.insert(identity) {
                continue;
            }
        }
        let quality =
            camera_model_match_quality(&info.camera_model, camera_make, camera_model, aliases);
        info.matched = quality != MatchQuality::None;
        found.push(ScannedEntry {
            info,
            dir_priority,
            quality,
        });
    }

    found.sort_by(|a, b| {
        b.info
            .matched
            .cmp(&a.info.matched)
            .then_with(|| b.quality.cmp(&a.quality))
            .then_with(|| a.dir_priority.cmp(&b.dir_priority))
            .then_with(|| {
                a.info
                    .camera_model
                    .to_lowercase()
                    .cmp(&b.info.camera_model.to_lowercase())
            })
            .then_with(|| a.info.name.to_lowercase().cmp(&b.info.name.to_lowercase()))
    });
    found
}

/// Scan directories (recursively up to depth 3) for `.dcp` files and classify camera match.
pub fn scan_dcp_directories(
    dirs: &[PathBuf],
    camera_make: &str,
    camera_model: &str,
) -> Vec<DcpProfileInfo> {
    scan_dcp_directories_detailed(dirs, camera_make, camera_model, false, false)
        .into_iter()
        .map(|entry| entry.info)
        .collect()
}

/// Scan [`default_dcp_directories`] and return deduplicated open-source `.dcp` profiles,
/// sorted with matched cameras first.
pub fn scan_default_dcp_profiles(make: &str, model: &str) -> Vec<DcpProfileInfo> {
    let dirs = default_dcp_directories();
    if dirs.is_empty() {
        return Vec::new();
    }
    scan_dcp_directories_detailed(&dirs, make, model, true, true)
        .into_iter()
        .map(|entry| entry.info)
        .collect()
}

/// Return the highest-ranked open-source `.dcp` profile matching `(make, model)` from
/// [`default_dcp_directories`] (exact model match preferred over alias match, then directory
/// priority, then dual-illuminant / HueSatMap / LookTable richness).
pub fn find_default_dcp_for_camera(make: &str, model: &str) -> Option<DcpProfileInfo> {
    let dirs = default_dcp_directories();
    if dirs.is_empty() {
        return None;
    }
    let mut matches: Vec<ScannedEntry> =
        scan_dcp_directories_detailed(&dirs, make, model, true, true)
            .into_iter()
            .filter(|e| e.info.matched)
            .collect();
    matches.sort_by(|a, b| {
        b.quality
            .cmp(&a.quality)
            .then_with(|| a.dir_priority.cmp(&b.dir_priority))
            .then_with(|| b.info.triple_illuminant.cmp(&a.info.triple_illuminant))
            .then_with(|| b.info.dual_illuminant.cmp(&a.info.dual_illuminant))
            .then_with(|| b.info.has_hue_sat.cmp(&a.info.has_hue_sat))
            .then_with(|| b.info.has_look_table.cmp(&a.info.has_look_table))
            .then_with(|| a.info.name.to_lowercase().cmp(&b.info.name.to_lowercase()))
            .then_with(|| a.info.path.cmp(&b.info.path))
    });
    matches.into_iter().next().map(|e| e.info)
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
