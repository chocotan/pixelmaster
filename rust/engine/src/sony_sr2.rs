//! Clean-room runtime parser for Sony `.ARW` `SR2SubIFD` Creative Look calibration
//! tables and user-imported donor `.ARW` look libraries.
//!
//! All calibration data is read dynamically at runtime from the opened `.ARW` file
//! (or from a user-imported donor `.ARW` cached in the user's local configuration
//! directory). No proprietary camera lookup tables are shipped in this crate.

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::UNIX_EPOCH;

// TIFF / Sony SR2 tag identifiers.
const TAG_MAKE: u16 = 0x010F;
const TAG_MODEL: u16 = 0x0110;
const TAG_SUB_IFDS: u16 = 0x014A;
const TAG_EXIF_IFD: u16 = 0x8769;
const TAG_MAKER_NOTE: u16 = 0x927C;
const TAG_DNG_PRIVATE_DATA: u16 = 0xC634;

// SR2Private IFD tags locating and keying the encrypted SR2SubIFD block.
const TAG_SR2_SUB_IFD_OFFSET: u16 = 0x7200;
const TAG_SR2_SUB_IFD_LENGTH: u16 = 0x7201;
const TAG_SR2_SUB_IFD_KEY: u16 = 0x7221;

// Raw SubIFD tag carrying M/S-size YCbCr white-balance ratio.
const TAG_YCC_WB_SCALE: u16 = 0x7039;

// Decrypted SR2SubIFD / SR2DataIFD calibration tags.
const TAG_BLACK_LEVEL: u16 = 0x7310;
const TAG_LOOK_INDEX: u16 = 0x74C0;
const TAG_SEPIA_TINT: u16 = 0x74C5;
const TAG_COLOR_SPACE: u16 = 0x74C6;
const TAG_LOOK_NAME: u16 = 0x7770;
const TAG_CURVE_X: u16 = 0x7805;
const TAG_CURVE_Y: u16 = 0x7806;
const TAG_LUMA_PIVOT: u16 = 0x780B;
const TAG_LUMA_LUT_C: u16 = 0x780C;
const TAG_LUMA_LUT_D: u16 = 0x780D;
const TAG_LUMA_CONTRAST: u16 = 0x780E;
const TAG_LINEAR_MATRIX_BLOCK: u16 = 0x780F;
const TAG_CHROMA_FINAL: u16 = 0x7841;
const TAG_CHROMA_BASE: u16 = 0x7842;
const TAG_CHROMA_DELTA_0: u16 = 0x7843;
const TAG_CHROMA_DELTA_1: u16 = 0x7844;
const TAG_CHROMA_DELTA_2: u16 = 0x7845;
const TAG_CHROMA_DELTA_3: u16 = 0x7846;
const TAG_CHROMA_WEIGHTS: u16 = 0x7848;
const TAG_CHROMA_SUPPRESS_HI_SLOPE: u16 = 0x787E;
const TAG_CHROMA_SUPPRESS_HI_Y: u16 = 0x787F;
const TAG_CHROMA_SUPPRESS_LO_SLOPE: u16 = 0x7880;
const TAG_CHROMA_SUPPRESS_LO_Y: u16 = 0x7881;
const TAG_SSCS_HI: u16 = 0x7882;
const TAG_SSCS_LO_R: u16 = 0x7883;
const TAG_SSCS_LO_G: u16 = 0x7884;
const TAG_SSCS_LO_B: u16 = 0x7885;
const TAG_SSCS_WEIGHTS: u16 = 0x78F7;

// Sony MakerNote optional metadata tags.
const TAG_SONY_MODEL_ID: u16 = 0xB001;
const TAG_SONY_FADE: u16 = 0x2034;

const PARAM_BLOCK_SIZE: usize = 276;
const MAX_SR2_BLOCK_BYTES: usize = 4 * 1024 * 1024;
const MAX_DONOR_JSON_BYTES: u64 = 16 * 1024 * 1024;
const LUMA_CONTRAST_UNIT: u16 = 16384;
const LUMA_LUT_KNEE: (u16, u16) = (4096, 14848);
const LUMA_LUT_FLAT: (u16, u16) = (1024, 16384);

/// Official Sony Creative Look codes represented in SR2 calibration blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum SonyLookCode {
    St = 1,
    Pt = 2,
    Nt = 3,
    Vv = 4,
    Vv2 = 5,
    Fl = 6,
    Fl2 = 7,
    Fl3 = 8,
    In = 9,
    Sh = 10,
    Bw = 11,
    Se = 12,
}

impl SonyLookCode {
    pub const ALL: [Self; 12] = [
        Self::St,
        Self::Pt,
        Self::Nt,
        Self::Vv,
        Self::Vv2,
        Self::Fl,
        Self::Fl2,
        Self::Fl3,
        Self::In,
        Self::Sh,
        Self::Bw,
        Self::Se,
    ];

    #[inline]
    pub const fn id(self) -> u8 {
        self as u8
    }

    #[inline]
    pub fn from_id(id: u8) -> Option<Self> {
        match id {
            1 => Some(Self::St),
            2 => Some(Self::Pt),
            3 => Some(Self::Nt),
            4 => Some(Self::Vv),
            5 => Some(Self::Vv2),
            6 => Some(Self::Fl),
            7 => Some(Self::Fl2),
            8 => Some(Self::Fl3),
            9 => Some(Self::In),
            10 => Some(Self::Sh),
            11 => Some(Self::Bw),
            12 => Some(Self::Se),
            _ => None,
        }
    }

    #[inline]
    pub fn from_f32(value: f32) -> Option<Self> {
        if !value.is_finite() {
            return None;
        }
        let rounded = value.round();
        if !(1.0..=12.0).contains(&rounded) {
            return None;
        }
        Self::from_id(rounded as u8)
    }

    pub fn from_sr2_name(raw: &str) -> Option<Self> {
        let trimmed = raw.trim();
        match trimmed.to_ascii_uppercase().as_str() {
            "ST" | "STANDARD" => Some(Self::St),
            "PT" | "PORTRAIT" => Some(Self::Pt),
            "NT" | "NEUTRAL" => Some(Self::Nt),
            "VV" | "VIVID" => Some(Self::Vv),
            "VV2" | "VIVID2" | "VIVID 2" => Some(Self::Vv2),
            "FL" | "FILM" => Some(Self::Fl),
            "FL2" | "FILM2" | "FILM 2" => Some(Self::Fl2),
            "FL3" | "FILM3" | "FILM 3" => Some(Self::Fl3),
            "IN" | "INSTANT" => Some(Self::In),
            "SH" | "SOFT HIGHKEY" | "SOFTHIGHKEY" => Some(Self::Sh),
            "BW" | "B&W" | "BLACK & WHITE" | "BLACK AND WHITE" | "MONOCHROME" => Some(Self::Bw),
            "SE" | "SEPIA" => Some(Self::Se),
            _ => None,
        }
    }

    #[inline]
    pub const fn code(self) -> &'static str {
        match self {
            Self::St => "ST",
            Self::Pt => "PT",
            Self::Nt => "NT",
            Self::Vv => "VV",
            Self::Vv2 => "VV2",
            Self::Fl => "FL",
            Self::Fl2 => "FL2",
            Self::Fl3 => "FL3",
            Self::In => "IN",
            Self::Sh => "SH",
            Self::Bw => "BW",
            Self::Se => "SE",
        }
    }

    #[inline]
    pub const fn label_zh(self) -> &'static str {
        match self {
            Self::St => "ST 标准",
            Self::Pt => "PT 肖像",
            Self::Nt => "NT 中性",
            Self::Vv => "VV 鲜明",
            Self::Vv2 => "VV2 鲜明 2",
            Self::Fl => "FL 胶片",
            Self::Fl2 => "FL2 胶片 2",
            Self::Fl3 => "FL3 胶片 3",
            Self::In => "IN 复古",
            Self::Sh => "SH 柔和亮调",
            Self::Bw => "BW 黑白",
            Self::Se => "SE 怀旧褐色",
        }
    }

    #[inline]
    pub const fn label_en(self) -> &'static str {
        match self {
            Self::St => "ST Standard",
            Self::Pt => "PT Portrait",
            Self::Nt => "NT Neutral",
            Self::Vv => "VV Vivid",
            Self::Vv2 => "VV2 Vivid 2",
            Self::Fl => "FL Film",
            Self::Fl2 => "FL2 Film 2",
            Self::Fl3 => "FL3 Film 3",
            Self::In => "IN Instant",
            Self::Sh => "SH Soft Highkey",
            Self::Bw => "BW Monochrome",
            Self::Se => "SE Sepia",
        }
    }

    /// Factory default Fade stop applied by Sony cameras when switching to this look.
    #[inline]
    pub const fn default_fade_stop(self) -> u8 {
        match self {
            Self::Fl2 | Self::Fl3 => 1,
            Self::In => 3,
            Self::Sh => 6,
            _ => 0,
        }
    }

    #[inline]
    pub const fn is_monochrome(self) -> bool {
        matches!(self, Self::Bw | Self::Se)
    }

    #[inline]
    pub const fn uses_luma_knee(self) -> bool {
        matches!(self, Self::St | Self::Nt)
    }
}

/// Illuminant chroma calibration selector for Sony SR2 RGB2YCC blending.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum CreativeLookIlluminant {
    #[default]
    Auto = 0,
    Daylight = 1,
    Warm = 2,
    Fluorescent = 3,
}

impl CreativeLookIlluminant {
    pub const ALL: [Self; 4] = [Self::Auto, Self::Daylight, Self::Warm, Self::Fluorescent];

    #[inline]
    pub fn from_f32(value: f32) -> Self {
        if !value.is_finite() {
            return Self::Auto;
        }
        match value.round().clamp(0.0, 3.0) as u8 {
            1 => Self::Daylight,
            2 => Self::Warm,
            3 => Self::Fluorescent,
            _ => Self::Auto,
        }
    }

    #[inline]
    pub const fn as_f32(self) -> f32 {
        self as u8 as f32
    }

    #[inline]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    #[inline]
    pub const fn label_zh(self) -> &'static str {
        match self {
            Self::Auto => "自动",
            Self::Daylight => "日光",
            Self::Warm => "暖光",
            Self::Fluorescent => "荧光灯",
        }
    }

    #[inline]
    pub const fn label_en(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Daylight => "Daylight",
            Self::Warm => "Warm",
            Self::Fluorescent => "Fluor",
        }
    }
}

/// Provenance of an active Creative Look calibration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CreativeLookSource {
    /// Parsed directly from the opened `.ARW`'s own `SR2SubIFD`.
    InCamera,
    /// Loaded from a user-imported donor `.ARW` and adapted via 3×3 sensor bridge.
    Bridged,
}

/// Dynamic YCC highlight/shadow chroma-suppression parameters parsed from SR2 `0x787e..0x7881`.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct SonyChromaSuppress {
    /// Shadow chroma-suppression Y threshold in `[0, 1]` (`0x7881 / 16383`).
    pub lo_y: f32,
    /// Highlight chroma-suppression Y threshold in `[0, 1]` (`0x787f[0] / 16383`).
    pub hi_y: f32,
    /// Shadow suppression slope (`0x7880`, default `512`).
    pub slope_lo: f32,
    /// Highlight suppression slope (`0x787e[0]`, default `512`).
    pub slope_hi: f32,
}

impl Default for SonyChromaSuppress {
    fn default() -> Self {
        Self {
            lo_y: 0.0,
            hi_y: 15360.0 / 16383.0,
            slope_lo: 512.0,
            slope_hi: 512.0,
        }
    }
}

/// Near-saturation highlight color suppression (`SSCS`) parameters parsed from SR2 `0x7882..0x7885`
/// and optional CFA luma weights `0x78f7` (normalized onto `1.0 = 8192`).
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct SonySscsParams {
    pub hi: f32,
    pub lo_r: f32,
    pub lo_g: f32,
    pub lo_b: f32,
    pub weights: [f32; 3],
}

impl Default for SonySscsParams {
    fn default() -> Self {
        Self {
            hi: 7934.0 / 8192.0,
            lo_r: 2380.0 / 8192.0,
            lo_g: 2380.0 / 8192.0,
            lo_b: 2380.0 / 8192.0,
            weights: [0.25, 0.50, 0.25],
        }
    }
}

/// One Creative Look's factory calibration extracted from an `SR2DataIFD`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SonyLookCalibration {
    pub code: SonyLookCode,
    pub name: String,
    pub curve_x: Vec<i32>,
    pub curve_y: Vec<i32>,
    pub chroma_base: [i16; 8],
    pub chroma_deltas: [[i16; 8]; 4],
    pub luma_lut_c: u16,
    pub luma_lut_d: u16,
    pub luma_contrast: [u16; 10],
    pub chroma_final: Option<[i16; 8]>,
    /// Per-look hue-segmented LinearMatrix16 off-diagonal knots from the look IFD's own `0x780f`.
    #[serde(default)]
    pub linear_matrix_coeff: Option<[[f32; 16]; 6]>,
}

fn default_white_point_scale() -> f32 {
    14848.0 * (1056.0 / 2048.0) / 8192.0
}

/// Complete Creative Look calibration bundle parsed from one Sony `.ARW`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct SonySr2Data {
    pub camera_make: String,
    pub camera_model: String,
    pub model_id: u32,
    pub color_space_adobe: bool,
    pub shot_look: Option<SonyLookCode>,
    pub shot_fade_stop: Option<u8>,
    /// Unpacked `6 × 16` hue-segmented LinearMatrix16 off-diagonal knot coefficients.
    pub linear_matrix_coeff: [[f32; 16]; 6],
    /// Top-level `0x7848` illuminant blend weights (`1024 = 1.0`).
    pub chroma_weights: [i16; 4],
    /// Top-level `0x780b` YGamma Fade pivots (0..16383 scale, indexed by Fade 0..9).
    pub luma_pivot: [u16; 10],
    /// Top-level `0x74c5` Sepia tint `[B, R]`.
    pub sepia_tint: [i16; 2],
    /// Optional raw SubIFD `0x7039` white-balance ratio for M/S-size YCbCr ARWs.
    pub ycc_wb_scale: Option<[f32; 3]>,
    /// Physical ratio `(white_level - black_level) * (1056/2048) / 8192` mapping LibRaw
    /// normalized full-scale `1.0` onto Sony's `MainGamma` white index (`8192`).
    #[serde(default = "default_white_point_scale")]
    pub white_point_scale: f32,
    /// Dynamic YCC highlight/shadow chroma suppression (`0x787e..0x7881`).
    #[serde(default)]
    pub chroma_suppress: SonyChromaSuppress,
    /// Pre-LinearMatrix16 highlight color suppression (`0x7882..0x7885`, `0x78f7`).
    #[serde(default)]
    pub sscs: SonySscsParams,
    pub looks: Vec<SonyLookCalibration>,
}

impl SonySr2Data {
    pub fn find_look(&self, code: SonyLookCode) -> Option<&SonyLookCalibration> {
        self.looks.iter().find(|l| l.code == code)
    }

    pub fn look_codes(&self) -> Vec<SonyLookCode> {
        self.looks.iter().map(|l| l.code).collect()
    }
}

/// Lightweight summary attached to `LoadedPhotoInfo` when opening a photo.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct SonySr2Summary {
    pub shot_look: Option<String>,
    pub native_looks: Vec<String>,
}

/// One user-imported donor `.ARW` camera calibration persisted locally.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DonorCameraLooks {
    pub id: String,
    pub camera_make: String,
    pub camera_model: String,
    pub source_filename: String,
    pub rgb_cam: [[f32; 3]; 3],
    pub sr2: SonySr2Data,
}

/// UI summary for one imported donor `.ARW` camera.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct DonorCameraSummary {
    pub id: String,
    pub camera_model: String,
    pub source_filename: String,
    pub looks: Vec<String>,
}

/// One donor look entry available for cross-camera bridging.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AvailableDonorLook {
    pub code: SonyLookCode,
    pub donor_model: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct DonorLibraryFile {
    version: u32,
    donors: Vec<DonorCameraLooks>,
}

static DONOR_LIBRARY_REV: AtomicU64 = AtomicU64::new(1);

pub fn donor_library_revision() -> u64 {
    DONOR_LIBRARY_REV.load(Ordering::Acquire)
}

/// Directory storing user-imported donor `.ARW` look calibrations (`donors.json`).
/// Honors `PIXELMASTER_CAMERA_LOOKS_DIR` (useful for isolated verification),
/// then XDG configuration, existing user calibrations, and the native user data root.
pub fn camera_looks_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("PIXELMASTER_CAMERA_LOOKS_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME") {
        let trimmed = xdg.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed)
                .join("pixelmaster")
                .join("camera_looks");
        }
    }
    let legacy = std::env::var_os("HOME")
        .filter(|home| !home.is_empty())
        .map(|home| PathBuf::from(home).join(".config/pixelmaster/camera_looks"));
    #[cfg(any(windows, target_os = "macos"))]
    {
        if let Some(dir) = legacy.as_ref().filter(|dir| dir.join("donors.json").is_file()) {
            return dir.clone();
        }
        #[cfg(windows)]
        let root = std::env::var_os("LOCALAPPDATA")
            .filter(|p| !p.is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::home_dir().map(|p| p.join("AppData/Local")));
        #[cfg(target_os = "macos")]
        let root = std::env::home_dir().map(|p| p.join("Library/Application Support"));
        if let Some(root) = root {
            return root.join("pixelmaster/camera_looks");
        }
    }
    legacy.unwrap_or_else(|| PathBuf::from("camera_looks"))
}

fn donors_json_path() -> PathBuf {
    camera_looks_dir().join("donors.json")
}

fn donor_cache() -> &'static Mutex<Option<(PathBuf, u64, Arc<Vec<DonorCameraLooks>>)>> {
    static CACHE: OnceLock<Mutex<Option<(PathBuf, u64, Arc<Vec<DonorCameraLooks>>)>>> =
        OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(None))
}

/// Load all persisted user-imported donor `.ARW` camera look bundles.
pub fn load_donor_library() -> Arc<Vec<DonorCameraLooks>> {
    let path = donors_json_path();
    let rev = donor_library_revision();
    let mut guard = donor_cache().lock().unwrap_or_else(|e| e.into_inner());
    if let Some((cached_path, cached_rev, list)) = guard.as_ref() {
        if *cached_path == path && *cached_rev == rev {
            return Arc::clone(list);
        }
    }
    let loaded = read_donor_library_file(&path).unwrap_or_default();
    let arc = Arc::new(loaded);
    *guard = Some((path, rev, Arc::clone(&arc)));
    arc
}

fn read_donor_library_file(path: &Path) -> Result<Vec<DonorCameraLooks>> {
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let meta = std::fs::metadata(path)?;
    ensure!(
        meta.len() <= MAX_DONOR_JSON_BYTES,
        "donor look library exceeds size limit: {}",
        path.display()
    );
    let bytes = std::fs::read(path)?;
    let parsed: DonorLibraryFile = serde_json::from_slice(&bytes)?;
    Ok(parsed.donors)
}

fn write_donor_library_file(path: &Path, donors: &[DonorCameraLooks]) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    let file = DonorLibraryFile {
        version: 1,
        donors: donors.to_vec(),
    };
    let json = serde_json::to_vec_pretty(&file)?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, &json)
        .with_context(|| format!("failed to write {}", tmp.display()))?;
    std::fs::rename(&tmp, path)
        .with_context(|| format!("failed to commit {}", path.display()))?;
    DONOR_LIBRARY_REV.fetch_add(1, Ordering::AcqRel);
    if let Ok(mut guard) = donor_cache().lock() {
        *guard = None;
    }
    Ok(())
}

/// Parse a user-supplied Sony `.ARW` donor file, extract its SR2 Creative Look
/// calibrations and sensor `rgb_cam` matrix, and save it to the local donor library.
pub fn import_donor_arw(path: &Path) -> Result<DonorCameraSummary> {
    let sr2 = parse_sony_sr2(path)?
        .with_context(|| format!("{} does not contain Sony SR2 Creative Look tables", path.display()))?;
    ensure!(
        !sr2.looks.is_empty(),
        "{} contains no Creative Look calibration entries",
        path.display()
    );
    let cal = crate::raw::read_header_calibration(path)
        .with_context(|| format!("failed to read RAW camera matrix from {}", path.display()))?;
    let camera_make = if !cal.make.trim().is_empty() {
        cal.make
    } else {
        sr2.camera_make.clone()
    };
    let camera_model = if !cal.model.trim().is_empty() {
        cal.model
    } else if !sr2.camera_model.trim().is_empty() {
        sr2.camera_model.clone()
    } else {
        "Sony Camera".to_string()
    };
    let source_filename = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("donor.ARW")
        .to_string();
    let id = sanitize_camera_id(&camera_model);

    let entry = DonorCameraLooks {
        id: id.clone(),
        camera_make,
        camera_model: camera_model.clone(),
        source_filename: source_filename.clone(),
        rgb_cam: cal.rgb_cam,
        sr2,
    };
    let summary = DonorCameraSummary {
        id: entry.id.clone(),
        camera_model: entry.camera_model.clone(),
        source_filename: entry.source_filename.clone(),
        looks: entry.sr2.looks.iter().map(|l| l.code.code().to_string()).collect(),
    };

    let lib_path = donors_json_path();
    let mut donors = read_donor_library_file(&lib_path).unwrap_or_default();
    if let Some(slot) = donors.iter_mut().find(|d| d.id == entry.id) {
        *slot = entry;
    } else {
        donors.push(entry);
    }
    write_donor_library_file(&lib_path, &donors)?;
    Ok(summary)
}

/// Remove an imported donor camera from the local library.
pub fn remove_donor_camera(id: &str) -> Result<bool> {
    let lib_path = donors_json_path();
    let mut donors = read_donor_library_file(&lib_path).unwrap_or_default();
    let before = donors.len();
    donors.retain(|d| d.id != id);
    if donors.len() == before {
        return Ok(false);
    }
    write_donor_library_file(&lib_path, &donors)?;
    Ok(true)
}

/// List summaries of all imported donor cameras.
pub fn list_donor_cameras() -> Vec<DonorCameraSummary> {
    load_donor_library()
        .iter()
        .map(|d| DonorCameraSummary {
            id: d.id.clone(),
            camera_model: d.camera_model.clone(),
            source_filename: d.source_filename.clone(),
            looks: d.sr2.looks.iter().map(|l| l.code.code().to_string()).collect(),
        })
        .collect()
}

/// Find the best donor camera providing `code` (prefers the donor with the richest look set,
/// breaking ties by latest import order).
pub fn find_donor_for_look(code: SonyLookCode) -> Option<DonorCameraLooks> {
    let donors = load_donor_library();
    donors
        .iter()
        .rev()
        .filter(|d| d.sr2.find_look(code).is_some())
        .max_by_key(|d| d.sr2.looks.len())
        .cloned()
}

/// List all look codes available across user-imported donor `.ARW`s.
pub fn available_donor_looks() -> Vec<AvailableDonorLook> {
    let mut out = Vec::new();
    for code in SonyLookCode::ALL {
        if let Some(donor) = find_donor_for_look(code) {
            out.push(AvailableDonorLook {
                code,
                donor_model: donor.camera_model,
            });
        }
    }
    out
}

fn sanitize_camera_id(model: &str) -> String {
    let mut out = String::with_capacity(model.len());
    for ch in model.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        "sony_donor".to_string()
    } else {
        trimmed
    }
}

// ---------------------------------------------------------------------------
// Fast cached SR2 file parsing (reads only TIFF headers + encrypted SR2 block)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FileCacheKey {
    path: PathBuf,
    len: u64,
    mtime_ns: u128,
}

fn file_cache_key(path: &Path) -> Option<FileCacheKey> {
    let meta = std::fs::metadata(path).ok()?;
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    Some(FileCacheKey {
        path: path.to_path_buf(),
        len: meta.len(),
        mtime_ns,
    })
}

fn sr2_parse_cache() -> &'static Mutex<HashMap<FileCacheKey, Option<Arc<SonySr2Data>>>> {
    static CACHE: OnceLock<Mutex<HashMap<FileCacheKey, Option<Arc<SonySr2Data>>>>> =
        OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Parse (and cache) Sony SR2 Creative Look calibrations from `path`.
/// Returns `Ok(None)` quickly for non-Sony or non-TIFF files.
pub fn parse_sony_sr2_cached(path: &Path) -> Result<Option<Arc<SonySr2Data>>> {
    let key = file_cache_key(path);
    if let Some(ref k) = key {
        let guard = sr2_parse_cache().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = guard.get(k) {
            return Ok(hit.clone());
        }
    }
    let parsed = parse_sony_sr2(path)?.map(Arc::new);
    if let Some(k) = key {
        let mut guard = sr2_parse_cache().lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() >= 16 {
            guard.clear();
        }
        guard.insert(k, parsed.clone());
    }
    Ok(parsed)
}

/// Fast summary probe for UI metadata (`LoadedPhotoInfo`).
pub fn probe_sony_sr2_summary(path: &Path) -> SonySr2Summary {
    let Ok(Some(sr2)) = parse_sony_sr2_cached(path) else {
        return SonySr2Summary::default();
    };
    SonySr2Summary {
        shot_look: sr2.shot_look.map(|c| c.code().to_string()),
        native_looks: sr2
            .looks
            .iter()
            .map(|l| l.code.code().to_string())
            .collect(),
    }
}

/// Decrypt a Sony `SR2SubIFD` byte block in place (big-endian `u32` XOR keystream).
pub fn decrypt_sr2_block(block: &mut [u8], key: u32) {
    let words = block.len() / 4;
    if words == 0 {
        return;
    }
    let mut pad = [0u32; 128];
    let mut k = key;
    for slot in pad.iter_mut().take(4) {
        k = k.wrapping_mul(48_828_125).wrapping_add(1);
        *slot = k;
    }
    pad[3] = (pad[3] << 1) | ((pad[0] ^ pad[2]) >> 31);
    for i in 4..0x7F {
        pad[i] = ((pad[i - 4] ^ pad[i - 2]) << 1) | ((pad[i - 3] ^ pad[i - 1]) >> 31);
    }

    let mut idx = 0x7Fusize;
    for chunk in block[..words * 4].chunks_exact_mut(4) {
        pad[idx & 0x7F] = pad[(idx + 1) & 0x7F] ^ pad[(idx + 65) & 0x7F];
        let v = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) ^ pad[idx & 0x7F];
        chunk.copy_from_slice(&v.to_be_bytes());
        idx += 1;
    }
}

/// Parse Sony SR2 Creative Look calibration tables directly from an `.ARW` file.
pub fn parse_sony_sr2(path: &Path) -> Result<Option<SonySr2Data>> {
    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(_) => return Ok(None),
    };
    let file_len = file.metadata()?.len();
    if file_len < 16 {
        return Ok(None);
    }

    let mut hdr = [0u8; 8];
    if file.read_exact(&mut hdr).is_err() {
        return Ok(None);
    }
    let le = match &hdr[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return Ok(None),
    };
    let magic = read_u16(&hdr[2..4], le);
    if magic != 42 {
        return Ok(None);
    }
    let ifd0_off = read_u32(&hdr[4..8], le) as u64;
    let ifd0 = match read_ifd_file(&mut file, file_len, ifd0_off, le) {
        Ok(entries) => entries,
        Err(_) => return Ok(None),
    };

    let Some(priv_entry) = find_entry(&ifd0, TAG_DNG_PRIVATE_DATA) else {
        return Ok(None);
    };
    let priv_off = match read_entry_u32_first(&mut file, file_len, &priv_entry, le) {
        Some(v) if v > 0 && (v as u64) < file_len => v as u64,
        _ => return Ok(None),
    };
    let sr2_priv = match read_ifd_file(&mut file, file_len, priv_off, le) {
        Ok(entries) => entries,
        Err(_) => return Ok(None),
    };

    let Some(sub_off) = find_entry(&sr2_priv, TAG_SR2_SUB_IFD_OFFSET)
        .and_then(|e| read_entry_u32_first(&mut file, file_len, &e, le))
    else {
        return Ok(None);
    };
    let Some(sub_len) = find_entry(&sr2_priv, TAG_SR2_SUB_IFD_LENGTH)
        .and_then(|e| read_entry_u32_first(&mut file, file_len, &e, le))
    else {
        return Ok(None);
    };
    let Some(sub_key) = find_entry(&sr2_priv, TAG_SR2_SUB_IFD_KEY)
        .and_then(|e| read_entry_u32_first(&mut file, file_len, &e, le))
    else {
        return Ok(None);
    };

    let sub_len_usize = sub_len as usize;
    if sub_len_usize < 16
        || sub_len_usize > MAX_SR2_BLOCK_BYTES
        || (sub_off as u64).saturating_add(sub_len as u64) > file_len
    {
        return Ok(None);
    }

    let camera_make = find_entry(&ifd0, TAG_MAKE)
        .and_then(|e| read_entry_ascii_file(&mut file, file_len, &e))
        .unwrap_or_default();
    let camera_model = find_entry(&ifd0, TAG_MODEL)
        .and_then(|e| read_entry_ascii_file(&mut file, file_len, &e))
        .unwrap_or_default();

    // Optional raw SubIFD 0x7039 YCbCr white-balance ratio (M/S-size ARWs).
    let ycc_wb_scale = read_ycc_wb_scale_from_ifd0(&mut file, file_len, &ifd0, le);

    // Optional Sony MakerNote metadata (SonyModelID 0xb001, shot Fade 0x2034).
    let (model_id, shot_fade_stop) =
        read_sony_makernote_meta(&mut file, file_len, &ifd0, le).unwrap_or((0, None));

    // Read and decrypt ONLY the SR2SubIFD block (~35 KB) rather than the full multi-MB RAW!
    let mut dec = vec![0u8; sub_len_usize];
    file.seek(SeekFrom::Start(sub_off as u64))?;
    file.read_exact(&mut dec)?;
    decrypt_sr2_block(&mut dec, sub_key);

    let base_off = sub_off as usize;
    let top_entries = read_ifd_slice(&dec, base_off, base_off, le)?;

    let Some(param_entry) = find_entry(&top_entries, TAG_LINEAR_MATRIX_BLOCK) else {
        return Ok(None);
    };
    let param_bytes = slice_entry_bytes(&dec, base_off, &param_entry)?;
    if param_bytes.len() < PARAM_BLOCK_SIZE {
        return Ok(None);
    }
    let linear_matrix_coeff = unpack_linear_matrix_block(param_bytes)?;

    let shot_look = find_entry(&top_entries, TAG_LOOK_NAME)
        .and_then(|e| slice_entry_ascii(&dec, base_off, &e).ok())
        .and_then(|s| SonyLookCode::from_sr2_name(&s));

    let color_space_adobe = find_entry(&top_entries, TAG_COLOR_SPACE)
        .and_then(|e| slice_entry_u16_vec(&dec, base_off, &e, le).ok())
        .and_then(|v| v.first().copied())
        .is_some_and(|v| v == 1);

    let chroma_weights = find_entry(&top_entries, TAG_CHROMA_WEIGHTS)
        .and_then(|e| slice_entry_i16_vec(&dec, base_off, &e, le).ok())
        .and_then(|v| <[i16; 4]>::try_from(v.get(0..4)?).ok())
        .unwrap_or([0, 1024, 0, 0]);

    let chroma_final_top = find_entry(&top_entries, TAG_CHROMA_FINAL)
        .and_then(|e| slice_entry_i16_vec(&dec, base_off, &e, le).ok())
        .and_then(|v| <[i16; 8]>::try_from(v.get(0..8)?).ok());

    let chroma_base_top = find_entry(&top_entries, TAG_CHROMA_BASE)
        .and_then(|e| slice_entry_i16_vec(&dec, base_off, &e, le).ok())
        .and_then(|v| <[i16; 8]>::try_from(v.get(0..8)?).ok());

    let luma_pivot = find_entry(&top_entries, TAG_LUMA_PIVOT)
        .and_then(|e| slice_entry_u16_vec(&dec, base_off, &e, le).ok())
        .and_then(|v| <[u16; 10]>::try_from(v.get(0..10)?).ok())
        .unwrap_or([0u16; 10]);

    let top_luma_contrast = find_entry(&top_entries, TAG_LUMA_CONTRAST)
        .and_then(|e| slice_entry_u16_vec(&dec, base_off, &e, le).ok())
        .and_then(|v| <[u16; 10]>::try_from(v.get(0..10)?).ok())
        .unwrap_or([LUMA_CONTRAST_UNIT; 10]);

    let sepia_tint = find_entry(&top_entries, TAG_SEPIA_TINT)
        .and_then(|e| slice_entry_i16_vec(&dec, base_off, &e, le).ok())
        .and_then(|v| <[i16; 2]>::try_from(v.get(0..2)?).ok())
        .unwrap_or([-15, 14]);

    let black_level = find_entry(&top_entries, TAG_BLACK_LEVEL)
        .and_then(|e| slice_entry_u16_vec(&dec, base_off, &e, le).ok())
        .and_then(|v| v.first().copied())
        .map(f32::from);
    let cs_hi_y_raw = find_entry(&top_entries, TAG_CHROMA_SUPPRESS_HI_Y)
        .and_then(|e| slice_entry_u16_vec(&dec, base_off, &e, le).ok())
        .and_then(|v| v.first().copied())
        .map(f32::from);
    let white_point_scale = match (cs_hi_y_raw, black_level) {
        (Some(w), Some(b)) if w > b + 1024.0 => {
            ((w - b) * (1056.0 / 2048.0) / 8192.0).clamp(0.5, 1.2)
        }
        _ => default_white_point_scale(),
    };

    let cs_default = SonyChromaSuppress::default();
    let cs_slope_hi = find_entry(&top_entries, TAG_CHROMA_SUPPRESS_HI_SLOPE)
        .and_then(|e| slice_entry_u16_vec(&dec, base_off, &e, le).ok())
        .and_then(|v| v.first().copied())
        .map(f32::from)
        .filter(|&v| v.is_finite() && (1.0..=8192.0).contains(&v))
        .unwrap_or(cs_default.slope_hi);
    let cs_hi_y = cs_hi_y_raw
        .map(|v| v / 16383.0)
        .filter(|&v| v.is_finite() && (0.50..=1.0).contains(&v))
        .unwrap_or(cs_default.hi_y);
    let cs_slope_lo = find_entry(&top_entries, TAG_CHROMA_SUPPRESS_LO_SLOPE)
        .and_then(|e| slice_entry_u16_vec(&dec, base_off, &e, le).ok())
        .and_then(|v| v.first().copied())
        .map(f32::from)
        .filter(|&v| v.is_finite() && (0.0..=8192.0).contains(&v))
        .unwrap_or(cs_default.slope_lo);
    let cs_lo_y = find_entry(&top_entries, TAG_CHROMA_SUPPRESS_LO_Y)
        .and_then(|e| slice_entry_u16_vec(&dec, base_off, &e, le).ok())
        .and_then(|v| v.first().copied())
        .map(|v| f32::from(v) / 16383.0)
        .filter(|&v| v.is_finite() && (0.0..=0.50).contains(&v))
        .unwrap_or(cs_default.lo_y);
    let chroma_suppress = SonyChromaSuppress {
        lo_y: cs_lo_y,
        hi_y: cs_hi_y,
        slope_lo: cs_slope_lo,
        slope_hi: cs_slope_hi,
    };

    let sscs_default = SonySscsParams::default();
    let read_sscs_val = |tag: u16| -> Option<f32> {
        find_entry(&top_entries, tag)
            .and_then(|e| slice_entry_i16_vec(&dec, base_off, &e, le).ok())
            .and_then(|v| v.first().copied())
            .filter(|&v| v > 0)
            .map(|v| f32::from(v) / 8192.0)
    };
    let sscs_hi = read_sscs_val(TAG_SSCS_HI)
        .filter(|&v| (0.40..=2.0).contains(&v))
        .unwrap_or(sscs_default.hi);
    let sscs_lo_r = read_sscs_val(TAG_SSCS_LO_R)
        .filter(|&v| v > 0.05 && v < sscs_hi - 0.05)
        .unwrap_or(sscs_default.lo_r);
    let sscs_lo_g = read_sscs_val(TAG_SSCS_LO_G)
        .filter(|&v| v > 0.05 && v < sscs_hi - 0.05)
        .unwrap_or(sscs_default.lo_g);
    let sscs_lo_b = read_sscs_val(TAG_SSCS_LO_B)
        .filter(|&v| v > 0.05 && v < sscs_hi - 0.05)
        .unwrap_or(sscs_default.lo_b);
    let sscs_weights = find_entry(&top_entries, TAG_SSCS_WEIGHTS)
        .and_then(|e| {
            let b = slice_entry_bytes(&dec, base_off, &e).ok()?;
            if b.len() < 4 {
                return None;
            }
            let wr = f32::from(b[0]);
            let wg = f32::from(b[1]) + f32::from(b[2]);
            let wb = f32::from(b[3]);
            let sum = wr + wg + wb;
            (sum > 0.0).then_some([wr / sum, wg / sum, wb / sum])
        })
        .unwrap_or(sscs_default.weights);
    let sscs = SonySscsParams {
        hi: sscs_hi,
        lo_r: sscs_lo_r,
        lo_g: sscs_lo_g,
        lo_b: sscs_lo_b,
        weights: sscs_weights,
    };

    let mut looks = Vec::new();
    if let Some(index_entry) = find_entry(&top_entries, TAG_LOOK_INDEX) {
        if let Ok(offsets) = slice_entry_u32_vec(&dec, base_off, &index_entry, le) {
            for look_off in offsets {
                if look_off == 0 {
                    continue;
                }
                let Ok(look_entries) = read_ifd_slice(&dec, base_off, look_off as usize, le) else {
                    continue;
                };
                if let Some(cal) = parse_single_look_ifd(
                    &dec,
                    base_off,
                    &look_entries,
                    le,
                    chroma_final_top,
                    chroma_base_top,
                    top_luma_contrast,
                    None,
                ) {
                    if !looks.iter().any(|existing: &SonyLookCalibration| existing.code == cal.code)
                    {
                        looks.push(cal);
                    }
                }
            }
        }
    }

    // Fallback for older Sony ARWs that embed only the top-level shot look without 0x74c0.
    if looks.is_empty() {
        let fallback_code = shot_look.unwrap_or(SonyLookCode::St);
        if let Some(cal) = parse_single_look_ifd(
            &dec,
            base_off,
            &top_entries,
            le,
            chroma_final_top,
            chroma_base_top,
            top_luma_contrast,
            Some(fallback_code),
        ) {
            looks.push(cal);
        }
    }

    if looks.is_empty() {
        return Ok(None);
    }

    Ok(Some(SonySr2Data {
        camera_make,
        camera_model,
        model_id,
        color_space_adobe,
        shot_look,
        shot_fade_stop,
        linear_matrix_coeff,
        chroma_weights,
        luma_pivot,
        sepia_tint,
        ycc_wb_scale,
        white_point_scale,
        chroma_suppress,
        sscs,
        looks,
    }))
}

#[allow(clippy::too_many_arguments)]
fn parse_single_look_ifd(
    dec: &[u8],
    base_off: usize,
    entries: &[IfdEntry],
    le: bool,
    chroma_final_top: Option<[i16; 8]>,
    chroma_base_top: Option<[i16; 8]>,
    top_luma_contrast: [u16; 10],
    fallback_code: Option<SonyLookCode>,
) -> Option<SonyLookCalibration> {
    let raw_name = find_entry(entries, TAG_LOOK_NAME)
        .and_then(|e| slice_entry_ascii(dec, base_off, &e).ok())
        .unwrap_or_default();
    let code = SonyLookCode::from_sr2_name(&raw_name).or(fallback_code)?;
    let name = if raw_name.trim().is_empty() {
        code.code().to_string()
    } else {
        raw_name.trim().to_string()
    };

    let curve_x = find_entry(entries, TAG_CURVE_X)
        .and_then(|e| slice_entry_i32_vec(dec, base_off, &e, le).ok())?;
    let curve_y = find_entry(entries, TAG_CURVE_Y)
        .and_then(|e| slice_entry_i32_vec(dec, base_off, &e, le).ok())?;
    if curve_x.len() < 2 || curve_x.len() != curve_y.len() {
        return None;
    }

    let chroma_base = find_entry(entries, TAG_CHROMA_BASE)
        .and_then(|e| slice_entry_i16_vec(dec, base_off, &e, le).ok())
        .and_then(|v| <[i16; 8]>::try_from(v.get(0..8)?).ok())?;

    let delta_tags = [
        TAG_CHROMA_DELTA_0,
        TAG_CHROMA_DELTA_1,
        TAG_CHROMA_DELTA_2,
        TAG_CHROMA_DELTA_3,
    ];
    let mut chroma_deltas = [[0i16; 8]; 4];
    for (slot, &tag) in delta_tags.iter().enumerate() {
        if let Some(arr) = find_entry(entries, tag)
            .and_then(|e| slice_entry_i16_vec(dec, base_off, &e, le).ok())
            .and_then(|v| <[i16; 8]>::try_from(v.get(0..8)?).ok())
        {
            chroma_deltas[slot] = arr;
        }
    }

    let default_pair = if code.uses_luma_knee() {
        LUMA_LUT_KNEE
    } else {
        LUMA_LUT_FLAT
    };
    let luma_c = find_entry(entries, TAG_LUMA_LUT_C)
        .and_then(|e| slice_entry_u16_vec(dec, base_off, &e, le).ok())
        .and_then(|v| v.first().copied());
    let luma_d = find_entry(entries, TAG_LUMA_LUT_D)
        .and_then(|e| slice_entry_u16_vec(dec, base_off, &e, le).ok())
        .and_then(|v| v.first().copied());
    let (luma_lut_c, luma_lut_d) = match (luma_c, luma_d) {
        (Some(c), Some(d)) => (c, d),
        _ => default_pair,
    };

    // Read per-look 0x780e first; non-knee looks must never inherit Standard's 17280 (1.055) contrast.
    let fallback_contrast = if code.uses_luma_knee() {
        top_luma_contrast
    } else {
        [LUMA_CONTRAST_UNIT; 10]
    };
    let luma_contrast = find_entry(entries, TAG_LUMA_CONTRAST)
        .and_then(|e| slice_entry_u16_vec(dec, base_off, &e, le).ok())
        .and_then(|v| <[u16; 10]>::try_from(v.get(0..10)?).ok())
        .unwrap_or(fallback_contrast);

    let linear_matrix_coeff = find_entry(entries, TAG_LINEAR_MATRIX_BLOCK).and_then(|e| {
        let b = slice_entry_bytes(dec, base_off, &e).ok()?;
        (b.len() >= PARAM_BLOCK_SIZE)
            .then(|| unpack_linear_matrix_block(b).ok())
            .flatten()
    });

    let chroma_final = match (chroma_final_top, chroma_base_top) {
        (Some(fin), Some(top_base)) if top_base == chroma_base => Some(fin),
        _ => None,
    };

    Some(SonyLookCalibration {
        code,
        name,
        curve_x,
        curve_y,
        chroma_base,
        chroma_deltas,
        luma_lut_c,
        luma_lut_d,
        luma_contrast,
        chroma_final,
        linear_matrix_coeff,
    })
}

/// Unpack the 276-byte `0x780f` bitstream into `6 × 16` LinearMatrix16 off-diagonal knots.
fn unpack_linear_matrix_block(block: &[u8]) -> Result<[[f32; 16]; 6]> {
    ensure!(
        block.len() >= PARAM_BLOCK_SIZE,
        "LinearMatrix16 block too short: {} < {}",
        block.len(),
        PARAM_BLOCK_SIZE
    );
    let mut raw = [0i32; 96];
    for i in 0..48 {
        let off = (6 + i) * 4;
        let word = u32::from_le_bytes([
            block[off],
            block[off + 1],
            block[off + 2],
            block[off + 3],
        ]);
        raw[i * 2] = decode_14bit_signed(word >> 18);
        raw[i * 2 + 1] = decode_14bit_signed(word >> 2);
    }
    let mut coeff = [[0.0_f32; 16]; 6];
    for row in 0..6 {
        for col in 0..16 {
            coeff[row][col] = raw[row * 16 + col] as f32 * (1.0 / 1024.0);
        }
    }
    Ok(coeff)
}

#[inline]
fn decode_14bit_signed(x: u32) -> i32 {
    if ((x >> 13) & 1) != 0 {
        -((((!x) | 1) & 0x3FFF) as i32)
    } else {
        (x & 0x3FFF) as i32
    }
}

fn read_ycc_wb_scale_from_ifd0(
    file: &mut File,
    file_len: u64,
    ifd0: &[IfdEntry],
    le: bool,
) -> Option<[f32; 3]> {
    let sub_entry = find_entry(ifd0, TAG_SUB_IFDS)?;
    let offsets = read_entry_u32_vec_file(file, file_len, &sub_entry, le)?;
    for off in offsets {
        if off == 0 || (off as u64) >= file_len {
            continue;
        }
        let Ok(sub_ifd) = read_ifd_file(file, file_len, off as u64, le) else {
            continue;
        };
        let Some(tag) = find_entry(&sub_ifd, TAG_YCC_WB_SCALE) else {
            continue;
        };
        if tag.ty != 5 || tag.count < 3 {
            continue;
        }
        let Some(bytes) = read_entry_bytes_file(file, file_len, &tag) else {
            continue;
        };
        if bytes.len() < 24 {
            continue;
        }
        let mut scale = [1.0_f32; 3];
        for c in 0..3 {
            let num = read_u32(&bytes[c * 8..c * 8 + 4], le);
            let den = read_u32(&bytes[c * 8 + 4..c * 8 + 8], le);
            if den == 0 {
                return None;
            }
            scale[c] = num as f32 / den as f32;
        }
        if scale.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Some(scale);
        }
    }
    None
}

fn read_sony_makernote_meta(
    file: &mut File,
    file_len: u64,
    ifd0: &[IfdEntry],
    le: bool,
) -> Option<(u32, Option<u8>)> {
    let exif_off = find_entry(ifd0, TAG_EXIF_IFD)
        .and_then(|e| read_entry_u32_first(file, file_len, &e, le))? as u64;
    let exif_ifd = read_ifd_file(file, file_len, exif_off, le).ok()?;
    let mn_entry = find_entry(&exif_ifd, TAG_MAKER_NOTE)?;
    let mn_off = if mn_entry.byte_len <= 4 {
        return None;
    } else {
        mn_entry.val_off as u64
    };
    if mn_off >= file_len {
        return None;
    }
    // Sony ARW MakerNotes are TIFF IFDs starting directly at mn_off (or after 12-byte "SONY DSC \0\0\0").
    let mut probe = [0u8; 12];
    file.seek(SeekFrom::Start(mn_off)).ok()?;
    file.read_exact(&mut probe).ok()?;
    let ifd_start = if probe.starts_with(b"SONY DSC") || probe.starts_with(b"SONY CAM") {
        mn_off + 12
    } else {
        mn_off
    };
    let mn_ifd = read_ifd_file(file, file_len, ifd_start, le).ok()?;
    let model_id = find_entry(&mn_ifd, TAG_SONY_MODEL_ID)
        .and_then(|e| read_entry_u32_first(file, file_len, &e, le))
        .unwrap_or(0);
    let fade_stop = find_entry(&mn_ifd, TAG_SONY_FADE)
        .and_then(|e| read_entry_i32_first(file, file_len, &e, le))
        .filter(|&v| (0..=9).contains(&v))
        .map(|v| v as u8);
    Some((model_id, fade_stop))
}

// ---------------------------------------------------------------------------
// Minimal safe TIFF IFD helpers (file-backed & decrypted-slice-backed)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct IfdEntry {
    tag: u16,
    ty: u16,
    count: usize,
    byte_len: usize,
    /// Inline 4 bytes (valid when `byte_len <= 4`).
    inline: [u8; 4],
    /// Absolute offset in the file (valid when `byte_len > 4`).
    val_off: usize,
}

fn tiff_type_size(ty: u16) -> usize {
    match ty {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 | 13 => 4,
        5 | 10 | 12 => 8,
        _ => 1,
    }
}

#[inline]
fn read_u16(b: &[u8], le: bool) -> u16 {
    if le {
        u16::from_le_bytes([b[0], b[1]])
    } else {
        u16::from_be_bytes([b[0], b[1]])
    }
}

#[inline]
fn read_i16(b: &[u8], le: bool) -> i16 {
    if le {
        i16::from_le_bytes([b[0], b[1]])
    } else {
        i16::from_be_bytes([b[0], b[1]])
    }
}

#[inline]
fn read_u32(b: &[u8], le: bool) -> u32 {
    if le {
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    } else {
        u32::from_be_bytes([b[0], b[1], b[2], b[3]])
    }
}

#[inline]
fn read_i32(b: &[u8], le: bool) -> i32 {
    if le {
        i32::from_le_bytes([b[0], b[1], b[2], b[3]])
    } else {
        i32::from_be_bytes([b[0], b[1], b[2], b[3]])
    }
}

fn find_entry(entries: &[IfdEntry], tag: u16) -> Option<IfdEntry> {
    entries.iter().copied().find(|e| e.tag == tag)
}

fn read_ifd_file(file: &mut File, file_len: u64, off: u64, le: bool) -> Result<Vec<IfdEntry>> {
    if off.saturating_add(2) > file_len {
        bail!("IFD offset out of bounds");
    }
    file.seek(SeekFrom::Start(off))?;
    let mut cnt_buf = [0u8; 2];
    file.read_exact(&mut cnt_buf)?;
    let n = read_u16(&cnt_buf, le) as usize;
    if n == 0 || n > 4096 {
        bail!("invalid IFD entry count: {n}");
    }
    let bytes_needed = n * 12;
    if off.saturating_add(2 + bytes_needed as u64) > file_len {
        bail!("IFD entries extend past EOF");
    }
    let mut raw = vec![0u8; bytes_needed];
    file.read_exact(&mut raw)?;
    Ok(parse_ifd_entries(&raw, n, le))
}

fn read_ifd_slice(
    dec: &[u8],
    base_off: usize,
    abs_off: usize,
    le: bool,
) -> Result<Vec<IfdEntry>> {
    let rel = abs_off
        .checked_sub(base_off)
        .context("SR2 IFD offset precedes decrypted block")?;
    ensure!(rel + 2 <= dec.len(), "SR2 IFD header out of bounds");
    let n = read_u16(&dec[rel..rel + 2], le) as usize;
    ensure!(n > 0 && n <= 2048, "invalid SR2 IFD entry count {n}");
    let bytes_needed = n * 12;
    ensure!(
        rel + 2 + bytes_needed <= dec.len(),
        "SR2 IFD entries out of bounds"
    );
    Ok(parse_ifd_entries(&dec[rel + 2..rel + 2 + bytes_needed], n, le))
}

fn parse_ifd_entries(raw: &[u8], n: usize, le: bool) -> Vec<IfdEntry> {
    let mut out = Vec::with_capacity(n);
    for chunk in raw.chunks_exact(12).take(n) {
        let tag = read_u16(&chunk[0..2], le);
        let ty = read_u16(&chunk[2..4], le);
        let count = read_u32(&chunk[4..8], le) as usize;
        let inline = [chunk[8], chunk[9], chunk[10], chunk[11]];
        let val_off = read_u32(&inline, le) as usize;
        let byte_len = count.saturating_mul(tiff_type_size(ty));
        out.push(IfdEntry {
            tag,
            ty,
            count,
            byte_len,
            inline,
            val_off,
        });
    }
    out
}

fn read_entry_bytes_file(file: &mut File, file_len: u64, entry: &IfdEntry) -> Option<Vec<u8>> {
    if entry.byte_len == 0 || entry.byte_len > MAX_SR2_BLOCK_BYTES {
        return None;
    }
    if entry.byte_len <= 4 {
        return Some(entry.inline[..entry.byte_len].to_vec());
    }
    let off = entry.val_off as u64;
    if off.saturating_add(entry.byte_len as u64) > file_len {
        return None;
    }
    let mut buf = vec![0u8; entry.byte_len];
    file.seek(SeekFrom::Start(off)).ok()?;
    file.read_exact(&mut buf).ok()?;
    Some(buf)
}

fn read_entry_ascii_file(file: &mut File, file_len: u64, entry: &IfdEntry) -> Option<String> {
    let bytes = read_entry_bytes_file(file, file_len, entry)?;
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    Some(String::from_utf8_lossy(&bytes[..end]).trim().to_string())
}

fn read_entry_u32_first(file: &mut File, file_len: u64, entry: &IfdEntry, le: bool) -> Option<u32> {
    let bytes = read_entry_bytes_file(file, file_len, entry)?;
    match entry.ty {
        1 | 7 if !bytes.is_empty() => {
            if bytes.len() >= 4 {
                Some(read_u32(&bytes[..4], le))
            } else {
                Some(bytes[0] as u32)
            }
        }
        3 if bytes.len() >= 2 => Some(read_u16(&bytes[..2], le) as u32),
        4 | 13 if bytes.len() >= 4 => Some(read_u32(&bytes[..4], le)),
        _ if bytes.len() >= 4 => Some(read_u32(&bytes[..4], le)),
        _ => None,
    }
}

fn read_entry_i32_first(file: &mut File, file_len: u64, entry: &IfdEntry, le: bool) -> Option<i32> {
    let bytes = read_entry_bytes_file(file, file_len, entry)?;
    match entry.ty {
        3 if bytes.len() >= 2 => Some(read_u16(&bytes[..2], le) as i32),
        8 if bytes.len() >= 2 => Some(read_i16(&bytes[..2], le) as i32),
        4 if bytes.len() >= 4 => Some(read_u32(&bytes[..4], le) as i32),
        9 if bytes.len() >= 4 => Some(read_i32(&bytes[..4], le)),
        _ => None,
    }
}

fn read_entry_u32_vec_file(
    file: &mut File,
    file_len: u64,
    entry: &IfdEntry,
    le: bool,
) -> Option<Vec<u32>> {
    let bytes = read_entry_bytes_file(file, file_len, entry)?;
    if bytes.len() < entry.count.saturating_mul(4) {
        return None;
    }
    Some(
        bytes
            .chunks_exact(4)
            .take(entry.count)
            .map(|c| read_u32(c, le))
            .collect(),
    )
}

fn slice_entry_bytes<'a>(dec: &'a [u8], base_off: usize, entry: &'a IfdEntry) -> Result<&'a [u8]> {
    if entry.byte_len <= 4 {
        return Ok(&entry.inline[..entry.byte_len]);
    }
    let rel = entry
        .val_off
        .checked_sub(base_off)
        .context("SR2 entry offset precedes block")?;
    let end = rel
        .checked_add(entry.byte_len)
        .context("SR2 entry length overflow")?;
    ensure!(end <= dec.len(), "SR2 entry extends past decrypted block");
    Ok(&dec[rel..end])
}

fn slice_entry_ascii(dec: &[u8], base_off: usize, entry: &IfdEntry) -> Result<String> {
    let bytes = slice_entry_bytes(dec, base_off, entry)?;
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    Ok(String::from_utf8_lossy(&bytes[..end]).trim().to_string())
}

fn slice_entry_u16_vec(dec: &[u8], base_off: usize, entry: &IfdEntry, le: bool) -> Result<Vec<u16>> {
    let bytes = slice_entry_bytes(dec, base_off, entry)?;
    Ok(bytes
        .chunks_exact(2)
        .take(entry.count)
        .map(|c| read_u16(c, le))
        .collect())
}

fn slice_entry_i16_vec(dec: &[u8], base_off: usize, entry: &IfdEntry, le: bool) -> Result<Vec<i16>> {
    let bytes = slice_entry_bytes(dec, base_off, entry)?;
    Ok(bytes
        .chunks_exact(2)
        .take(entry.count)
        .map(|c| read_i16(c, le))
        .collect())
}

fn slice_entry_u32_vec(dec: &[u8], base_off: usize, entry: &IfdEntry, le: bool) -> Result<Vec<u32>> {
    let bytes = slice_entry_bytes(dec, base_off, entry)?;
    Ok(bytes
        .chunks_exact(4)
        .take(entry.count)
        .map(|c| read_u32(c, le))
        .collect())
}

fn slice_entry_i32_vec(dec: &[u8], base_off: usize, entry: &IfdEntry, le: bool) -> Result<Vec<i32>> {
    let bytes = slice_entry_bytes(dec, base_off, entry)?;
    Ok(bytes
        .chunks_exact(4)
        .take(entry.count)
        .map(|c| read_i32(c, le))
        .collect())
}
