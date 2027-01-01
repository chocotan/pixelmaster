//! Full-strength endpoint output and slider blending after tensor decoding.
//! Apply the preserved-region transition only when constructing the endpoint.
use super::{RetouchPreset, SourceMask, SourceRgb};
use anyhow::{ensure, Result};
use rayon::prelude::*;

/// Minimum preserved mask strength treated as strict zero-leak core (e.g. iris core).
/// Pixels with `preserved >= PRESERVED_CORE_THRESHOLD` copy `source` identically
/// (`max_abs == 0.0`), while `(0.0, PRESERVED_CORE_THRESHOLD)` forms a smooth rim.
pub const PRESERVED_CORE_THRESHOLD: f32 = 0.85;

/// Returns the edit retention factor in `[0.0, 1.0]` for a normalized `preserved` value:
/// `0.0` at or above [`PRESERVED_CORE_THRESHOLD`] (exact core preservation) and
/// `1.0 - smoothstep(0, PRESERVED_CORE_THRESHOLD, preserved)` across the transition rim.
#[inline]
pub fn preserve_keep_edit(preserved: f32) -> f32 {
    let p = preserved.clamp(0.0, 1.0);
    if p <= 0.0 {
        return 1.0;
    }
    if p >= PRESERVED_CORE_THRESHOLD {
        return 0.0;
    }
    let t = p / PRESERVED_CORE_THRESHOLD;
    let smooth_preserve = t * t * (3.0 - 2.0 * t);
    (1.0 - smooth_preserve).clamp(0.0, 1.0)
}

/// Owns the source and clipped endpoint. Slider updates do no inference.
#[derive(Clone, Debug)]
pub struct PreparedEndpoint {
    preset: RetouchPreset,
    pub(super) source: SourceRgb,
    pub(super) endpoint: SourceRgb,
    pub(super) blend_mask: Option<SourceMask>,
}

impl PreparedEndpoint {
    pub(super) fn from_raw(
        source: &SourceRgb,
        raw: Vec<f32>,
        preset: RetouchPreset,
    ) -> Result<Self> {
        ensure!(
            raw.len() == source.pixels.len(),
            "retouch endpoint length mismatch"
        );
        ensure!(
            raw.iter().all(|p| p.is_finite()),
            "nonfinite retouch endpoint"
        );
        let pixels = raw.into_iter().map(|p| p.clamp(0.0, 1.0)).collect();
        let endpoint = SourceRgb::new(source.width, source.height, pixels)?;
        Ok(Self {
            preset,
            source: source.clone(),
            endpoint,
            blend_mask: None,
        })
    }

    pub fn preset(&self) -> RetouchPreset {
        self.preset
    }

    pub fn source(&self) -> &SourceRgb {
        &self.source
    }

    pub fn endpoint(&self) -> &SourceRgb {
        &self.endpoint
    }

    /// Present only for BodyNeutralGray's saturating cached degree control.
    pub fn blend_mask(&self) -> Option<&SourceMask> {
        self.blend_mask.as_ref()
    }

    pub fn at(&self, degree: f32) -> Result<SourceRgb> {
        validate_degree(degree)?;
        if degree == 0.0 {
            return Ok(self.source.clone());
        }
        if degree == 100.0 {
            return Ok(self.endpoint.clone());
        }
        let alpha = degree / 100.0;
        let pixels = self
            .source
            .pixels
            .iter()
            .zip(&self.endpoint.pixels)
            .enumerate()
            .map(|(i, (&s, &e))| {
                let amount = if let Some(mask) = &self.blend_mask {
                    let twice_m = 2.0 * mask.pixels[i / 3];
                    if twice_m == 0.0 {
                        return s;
                    }
                    (twice_m * alpha).min(1.0) / twice_m.min(1.0)
                } else {
                    alpha
                };
                s + (e - s) * amount
            })
            .collect();
        SourceRgb::new(self.source.width, self.source.height, pixels)
    }
}

pub(super) fn validate_degree(degree: f32) -> Result<()> {
    ensure!(
        degree.is_finite() && (0.0..=100.0).contains(&degree),
        "degree must be finite in [0,100]"
    );
    Ok(())
}

#[inline]
pub(super) fn apply_preserved_endpoint_transition(
    source: &SourceRgb,
    mask: &SourceMask,
    preserved_mask: Option<&SourceMask>,
    endpoint: &mut [f32],
) {
    let apply_chunk =
        |base_i: usize, ep_chunk: &mut [f32], mask_chunk: &[f32], pm_chunk: Option<&[f32]>| {
            let src_base = base_i * 3;
            for (local_i, &m) in mask_chunk.iter().enumerate() {
                let keep = if m == 0.0 {
                    0.0
                } else {
                    pm_chunk.map_or(1.0, |pm| preserve_keep_edit(pm[local_i]))
                };
                if keep >= 1.0 {
                    continue;
                }
                let p3 = local_i * 3;
                let sp3 = src_base + p3;
                if keep <= 0.0 {
                    ep_chunk[p3..p3 + 3].copy_from_slice(&source.pixels[sp3..sp3 + 3]);
                } else {
                    for c in 0..3 {
                        let s = source.pixels[sp3 + c];
                        ep_chunk[p3 + c] = s + (ep_chunk[p3 + c] - s) * keep;
                    }
                }
            }
        };
    const PARALLEL_MIN_PIXELS: usize = 65_536;
    if mask.pixels.len() >= PARALLEL_MIN_PIXELS {
        const CHUNK_PIXELS: usize = 8192;
        if let Some(pm) = preserved_mask {
            endpoint
                .par_chunks_mut(CHUNK_PIXELS * 3)
                .zip(mask.pixels.par_chunks(CHUNK_PIXELS))
                .zip(pm.pixels.par_chunks(CHUNK_PIXELS))
                .enumerate()
                .for_each(|(ci, ((ep_chunk, mask_chunk), pm_chunk))| {
                    apply_chunk(ci * CHUNK_PIXELS, ep_chunk, mask_chunk, Some(pm_chunk));
                });
        } else {
            endpoint
                .par_chunks_mut(CHUNK_PIXELS * 3)
                .zip(mask.pixels.par_chunks(CHUNK_PIXELS))
                .enumerate()
                .for_each(|(ci, (ep_chunk, mask_chunk))| {
                    apply_chunk(ci * CHUNK_PIXELS, ep_chunk, mask_chunk, None);
                });
        }
    } else {
        apply_chunk(
            0,
            endpoint,
            &mask.pixels,
            preserved_mask.map(|pm| pm.pixels.as_slice()),
        );
    }
}

/// 6-channel multi-head blemish prediction at ROI resolution (`W x H`).
pub struct PreparedMultiHead6Ch {
    /// Interleaved repaired RGB (`3 * W * H`) in `[0, 1]`.
    pub repair_rgb: Vec<f32>,
    /// Interleaved `[blemish_m, acne_m, spot_m]` masks (`3 * W * H`) in `[0, 1]`.
    pub tri_masks: Vec<f32>,
}
