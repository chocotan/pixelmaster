//! Optical and lens metadata extracted during RAW/raster decode.

use serde::{Deserialize, Serialize};

/// Maps the full LibRaw-oriented sensor frame into the trimmed `DecodedImage` pixel domain.
///
/// LibRaw rotation can leave masked-sensor black bars that `decode::crop_bounds` trims
/// asymmetrically. Recording the original full oriented extent and crop origin lets the
/// optical LUT baker keep the optical center anchored on the true lens axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SensorCropTransform {
    /// Full oriented `[width, height]` emitted by LibRaw before `crop_bounds`.
    pub libraw_oriented_size: [u32; 2],
    /// Top-left crop offset `[x0, y0]` inside `libraw_oriented_size`.
    pub crop_origin: [u32; 2],
    /// Final trimmed `[width, height]` stored in `DecodedImage`.
    pub decoded_size: [u32; 2],
}

impl SensorCropTransform {
    /// Identity crop transform for images without sensor-border trimming (e.g. raster).
    pub fn identity(width: u32, height: u32) -> Self {
        Self {
            libraw_oriented_size: [width, height],
            crop_origin: [0, 0],
            decoded_size: [width, height],
        }
    }

    /// Full uncropped oriented size in pixels, falling back to `decoded_size` when unset.
    pub fn effective_full_size(&self, fallback_decoded: [u32; 2]) -> [f64; 2] {
        let [fw, fh] = self.libraw_oriented_size;
        if fw > 0 && fh > 0 {
            [fw as f64, fh as f64]
        } else {
            [fallback_decoded[0].max(1) as f64, fallback_decoded[1].max(1) as f64]
        }
    }

    /// Crop origin in pixels, zeroed when `libraw_oriented_size` is unset.
    pub fn effective_crop_origin(&self) -> [f64; 2] {
        if self.libraw_oriented_size[0] > 0 && self.libraw_oriented_size[1] > 0 {
            [self.crop_origin[0] as f64, self.crop_origin[1] as f64]
        } else {
            [0.0, 0.0]
        }
    }

    /// True sensor optical center expressed in decoded pixel-boundary coordinates.
    pub fn optical_center_px(&self, fallback_decoded: [u32; 2]) -> [f64; 2] {
        let [fw, fh] = self.effective_full_size(fallback_decoded);
        let [ox, oy] = self.effective_crop_origin();
        [fw * 0.5 - ox, fh * 0.5 - oy]
    }
}

/// Sony ARW manufacturer-embedded optical correction knot tables (count element stripped).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct SonyEmbeddedCorrection {
    pub dist_knots: Vec<i16>,
    pub vig_knots: Vec<i16>,
    pub ca_r_knots: Vec<i16>,
    pub ca_b_knots: Vec<i16>,
}

impl SonyEmbeddedCorrection {
    pub fn has_distortion(&self) -> bool {
        self.dist_knots.len() >= 2 && self.dist_knots.iter().any(|&v| v != 0)
    }

    pub fn has_vignette(&self) -> bool {
        self.vig_knots.len() >= 2 && self.vig_knots.iter().any(|&v| v != 0)
    }

    pub fn has_tca(&self) -> bool {
        (self.ca_r_knots.len() >= 2 && self.ca_r_knots.iter().any(|&v| v != 0))
            || (self.ca_b_knots.len() >= 2 && self.ca_b_knots.iter().any(|&v| v != 0))
    }

    pub fn has_any(&self) -> bool {
        self.has_distortion() || self.has_vignette() || self.has_tca()
    }
}

/// Adobe DNG `WarpRectilinear` opcode (`opcode_id == 1`).
///
/// Each plane stores `[kr0, kr1, kr2, kr3, kt0, kt1]`. Phase 1 uses the radial terms `kr0..3`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct DngWarpRectilinear {
    pub planes: Vec<[f64; 6]>,
    pub center: [f64; 2],
}

impl DngWarpRectilinear {
    pub fn has_distortion(&self) -> bool {
        let Some(green) = self.green_plane() else {
            return false;
        };
        (green[0] - 1.0).abs() > 1e-7
            || green[1].abs() > 1e-7
            || green[2].abs() > 1e-7
            || green[3].abs() > 1e-7
    }

    pub fn has_tca(&self) -> bool {
        if self.planes.len() != 3 {
            return false;
        }
        let [r, g, b] = [self.planes[0], self.planes[1], self.planes[2]];
        (0..4).any(|i| (r[i] - g[i]).abs() > 1e-7 || (b[i] - g[i]).abs() > 1e-7)
    }

    pub fn green_plane(&self) -> Option<[f64; 6]> {
        match self.planes.len() {
            1 => Some(self.planes[0]),
            3 => Some(self.planes[1]),
            _ => None,
        }
    }
}

/// Adobe DNG `FixVignetteRadial` opcode (`opcode_id == 3`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct DngVignetteRadial {
    pub k: [f64; 5],
    pub center: [f64; 2],
}

impl DngVignetteRadial {
    pub fn has_vignette(&self) -> bool {
        self.k.iter().any(|&v| v.is_finite() && v.abs() > 1e-7)
    }
}

/// Combined DNG embedded optical opcodes parsed from OpcodeList1/2/3.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct DngEmbeddedCorrection {
    pub warp: Option<DngWarpRectilinear>,
    pub vignette: Option<DngVignetteRadial>,
}

impl DngEmbeddedCorrection {
    pub fn has_distortion(&self) -> bool {
        self.warp.as_ref().is_some_and(DngWarpRectilinear::has_distortion)
    }

    pub fn has_tca(&self) -> bool {
        self.warp.as_ref().is_some_and(DngWarpRectilinear::has_tca)
    }

    pub fn has_vignette(&self) -> bool {
        self.vignette.as_ref().is_some_and(DngVignetteRadial::has_vignette)
    }

    pub fn has_any(&self) -> bool {
        self.has_distortion() || self.has_tca() || self.has_vignette()
    }
}

/// Unified camera/lens optical metadata persisted alongside decoded RAW/raster images.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct RawOpticalMeta {
    pub is_raw: bool,
    pub camera_make: String,
    pub camera_model: String,
    pub lens_make: String,
    pub lens_model: String,
    pub lens_id: u64,
    pub focal_mm: f32,
    pub focal_35mm: f32,
    pub aperture: f32,
    pub focus_distance_m: f32,
    pub iso: f32,
    pub min_focal_mm: f32,
    pub max_focal_mm: f32,
    pub max_aperture: f32,
    /// Original D65 `XYZ -> camera` matrix (`color.cam_xyz`) for WB preset conversion.
    pub cam_xyz: [[f32; 3]; 4],
    /// Exposure withheld by camera highlight-preservation modes (e.g. Fujifilm DR200=+1 EV, DR400=+2 EV).
    #[serde(default)]
    pub withheld_exposure_ev: f32,
    pub sensor_crop: SensorCropTransform,
    pub sony_embedded: Option<SonyEmbeddedCorrection>,
    pub dng_embedded: Option<DngEmbeddedCorrection>,
}
