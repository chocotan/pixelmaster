//! Per-eye ROI masks (catchlight, aperture feather, radial pupil disc, aperture gate) shared by
//! the SDK producer and the S6 makeup pass.
//!
//! Each entry is one eye: a source-normalized ROI rectangle plus a fixed `200x200` `RGBA8` plane
//! (`R` = Vincent morphological-reconstruction catchlight `gray - recon >= 8` + `StackBlur(r=3)`,
//! `G` = soft almond aperture feather, `B` = smooth radial pupil disc, `A` = aperture gate).
//! The bank is resolution independent, so preview and full-resolution export tiles sample the
//! exact same per-eye geometry.

/// Side length of every per-eye mask plane.
pub const EYE_HIGHLIGHT_ROI: usize = 200;
/// At most two eyes per logical person slot.
pub const EYE_HIGHLIGHT_MAX_EYES: usize = 2 * crate::semantics::PERSON_SLOTS;
/// Four packed `u8` channels per ROI pixel (`R`=catchlight, `G`=aperture, `B`=pupil, `A`=gate).
pub const EYE_HIGHLIGHT_CHANNELS: usize = 4;
/// Bytes of one per-eye `RGBA8` mask plane.
pub const EYE_HIGHLIGHT_MASK_BYTES: usize =
    EYE_HIGHLIGHT_ROI * EYE_HIGHLIGHT_ROI * EYE_HIGHLIGHT_CHANNELS;
/// `u32` words packed per eye for the analytical pretarsal `silkworm` lower-lid curve.
pub const SILKWORM_CURVE_WORDS: usize = 12;
/// Bytes packed per eye for the analytical pretarsal `silkworm` lower-lid curve.
pub const SILKWORM_CURVE_BYTES: usize = SILKWORM_CURVE_WORDS * 4;

/// S6 samples iris detail in output pixels. These bounds are independent of
/// the catchlight ROI and also bound taps when the local S1 scale varies.
pub const IRIS_SHARPEN_SCALE: f32 = 360.0;
pub const IRIS_SHARPEN_MIN_PX: f32 = 1.5;
pub const IRIS_SHARPEN_MAX_PX: f32 = 8.0;

pub fn iris_sharpen_radius(local_extent: f32) -> f32 {
    (local_extent / IRIS_SHARPEN_SCALE).clamp(IRIS_SHARPEN_MIN_PX, IRIS_SHARPEN_MAX_PX)
}

/// Analytical lower-eyelid quadratic curve for one eye in source-normalized UV space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SilkwormEyeCurve {
    /// Midpoint of `(outer, inner)` eye corners in normalized `[0, 1]` source UV.
    pub center_uv: [f32; 2],
    /// UV projection to normalized horizontal eye axis `u ∈ [-0.5, +0.5]`.
    pub ux_uv: [f32; 2],
    /// UV projection to normalized downward eye axis `v` (in units of clamped `eye_height`).
    pub uy_uv: [f32; 2],
    /// Quadratic lower-lash curve `v_lash(u) = quad[0] + quad[1] * u + quad[2] * u^2`.
    pub quad: [f32; 3],
    /// `clamped_eye_height / eye_width` (`∈ [0.22, 0.48]`) for true perpendicular distance.
    pub aspect: f32,
    /// Zero-based semantic person slot (`0..PERSON_SLOTS`).
    pub owner: u8,
}

impl SilkwormEyeCurve {
    pub fn is_valid(&self) -> bool {
        self.center_uv.iter().all(|v| v.is_finite())
            && self.ux_uv.iter().all(|v| v.is_finite())
            && self.uy_uv.iter().all(|v| v.is_finite())
            && self.quad.iter().all(|v| v.is_finite())
            && self.aspect.is_finite()
            && self.aspect > 0.0
            && (self.owner as usize) < crate::semantics::PERSON_SLOTS
    }

    pub fn to_words(&self) -> [u32; SILKWORM_CURVE_WORDS] {
        [
            self.center_uv[0].to_bits(),
            self.center_uv[1].to_bits(),
            self.ux_uv[0].to_bits(),
            self.ux_uv[1].to_bits(),
            self.uy_uv[0].to_bits(),
            self.uy_uv[1].to_bits(),
            self.quad[0].to_bits(),
            self.quad[1].to_bits(),
            self.quad[2].to_bits(),
            self.aspect.to_bits(),
            u32::from(self.owner),
            0,
        ]
    }
}

/// Immutable, content-addressed set of per-eye catchlight masks and pretarsal lower-lid curves.
#[derive(Clone, Debug, PartialEq)]
pub struct EyeHighlightBank {
    rects: Vec<[f32; 4]>,
    owners: Vec<u8>,
    masks: Vec<u8>,
    silkworm_curves: Vec<SilkwormEyeCurve>,
    revision: u64,
}

impl EyeHighlightBank {
    /// Legacy paired planes are ordered left/right by slot. Sparse producers must supply owners.
    pub fn new(rects: Vec<[f32; 4]>, masks: Vec<u8>) -> Result<Self, String> {
        let owners = (0..rects.len().min(EYE_HIGHLIGHT_MAX_EYES)).map(|i| (i / 2) as u8).collect();
        Self::with_owners(rects, owners, masks)
    }

    /// `rects[i]` is `[x0, y0, x1, y1]` in source-normalized coordinates and `masks` holds
    /// `rects.len()` consecutive `200x200` row-major `RGBA8` planes.
    /// `owners[i]` is the zero-based semantic slot, independent of missing eyes or faces.
    pub fn with_owners(rects: Vec<[f32; 4]>, owners: Vec<u8>, masks: Vec<u8>) -> Result<Self, String> {
        if rects.len() > EYE_HIGHLIGHT_MAX_EYES {
            return Err(format!("eye highlight bank holds at most {EYE_HIGHLIGHT_MAX_EYES} eyes"));
        }
        if owners.len() != rects.len() || owners.iter().any(|&s| s as usize >= crate::semantics::PERSON_SLOTS) {
            return Err("eye highlight requires one valid owner slot per eye".into());
        }
        if masks.len() != rects.len() * EYE_HIGHLIGHT_MASK_BYTES {
            return Err("eye highlight mask bytes do not match the eye count".into());
        }
        let valid = |r: &[f32; 4]| {
            r.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)) && r[2] > r[0] && r[3] > r[1]
        };
        if !rects.iter().all(valid) {
            return Err("eye highlight rectangle must be finite, normalized and non-empty".into());
        }
        let mut bank = Self {
            rects,
            owners,
            masks,
            silkworm_curves: Vec::new(),
            revision: 1,
        };
        bank.recompute_revision();
        Ok(bank)
    }

    /// Attach validated anatomical pretarsal lower-eyelid curves for `silkworm` shading.
    pub fn with_silkworm_curves(mut self, curves: Vec<SilkwormEyeCurve>) -> Result<Self, String> {
        if curves.len() > EYE_HIGHLIGHT_MAX_EYES {
            return Err(format!("silkworm bank holds at most {EYE_HIGHLIGHT_MAX_EYES} eyes"));
        }
        if !curves.iter().all(SilkwormEyeCurve::is_valid) {
            return Err("silkworm curve contains non-finite values or invalid owner slot".into());
        }
        self.silkworm_curves = curves;
        self.recompute_revision();
        Ok(self)
    }

    fn recompute_revision(&mut self) {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut feed = |byte: u8| {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        };
        self.rects.iter().flatten().flat_map(|v| v.to_bits().to_le_bytes()).for_each(&mut feed);
        self.owners.iter().copied().for_each(&mut feed);
        self.masks.iter().copied().for_each(&mut feed);
        for c in &self.silkworm_curves {
            for w in c.to_words() {
                w.to_le_bytes().into_iter().for_each(&mut feed);
            }
        }
        self.revision = hash.max(1);
    }

    pub fn len(&self) -> usize {
        self.rects.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rects.is_empty() && self.silkworm_curves.is_empty()
    }

    pub fn rects(&self) -> &[[f32; 4]] {
        &self.rects
    }

    pub fn owners(&self) -> &[u8] {
        &self.owners
    }

    pub fn masks(&self) -> &[u8] {
        &self.masks
    }

    pub fn silkworm_curves(&self) -> &[SilkwormEyeCurve] {
        &self.silkworm_curves
    }

    /// Stable content hash; participates in render graph and export epoch keys.
    pub fn revision(&self) -> u64 {
        self.revision
    }
}
