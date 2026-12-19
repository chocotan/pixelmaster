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

/// Immutable, content-addressed set of per-eye catchlight masks.
#[derive(Clone, Debug, PartialEq)]
pub struct EyeHighlightBank {
    rects: Vec<[f32; 4]>,
    owners: Vec<u8>,
    masks: Vec<u8>,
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
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut feed = |byte: u8| {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        };
        rects.iter().flatten().flat_map(|v| v.to_bits().to_le_bytes()).for_each(&mut feed);
        owners.iter().copied().for_each(&mut feed);
        masks.iter().copied().for_each(&mut feed);
        Ok(Self { rects, owners, masks, revision: hash.max(1) })
    }

    pub fn len(&self) -> usize {
        self.rects.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rects.is_empty()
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

    /// Stable content hash; participates in render graph and export epoch keys.
    pub fn revision(&self) -> u64 {
        self.revision
    }
}
