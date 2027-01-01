//! Project a multi-head blemish ROI for both fresh and restored sparse patches.
//! The model planes stay unscaled. Only the projected RGB correction carries
//! the owner's strength, since sparse composition receives a single global degree.
use super::{CachedFeatureDelta512, PatchOverlapMeta, SparseDeltaPatch};
use anyhow::{Context, Result};
use pm_render_contract::math::bilinear_mix_f32;
use rayon::prelude::*;

pub(super) fn project(
    entry: &CachedFeatureDelta512,
    area: PatchOverlapMeta,
    gate: Option<&[u8]>,
    role_scale: f32,
) -> Result<SparseDeltaPatch> {
    let heads = entry
        .multihead_masks_512
        .as_deref()
        .context("missing blemish confidence planes")?;
    let detail = entry
        .high_freq_512
        .as_deref()
        .context("missing blemish detail plane")?;
    let [l, t, r, b] = area.rect;
    let width = (r - l) as usize;
    let height = (b - t) as usize;
    let edge = entry.edge;
    let mask = &entry.mask_512;
    let taps = |pixel: usize, extent: usize| {
        let at = ((pixel as f64 + 0.5) * edge as f64 / extent as f64 - 0.5)
            .clamp(0.0, (edge - 1) as f64);
        let lo = at.floor() as usize;
        (lo, (lo + 1).min(edge - 1), (at - lo as f64) as f32)
    };
    let xs: Vec<_> = (0..width)
        .map(|x| taps(area.off_x + x, area.full_rw))
        .collect();
    let mut delta = vec![0.; width * height * 3];
    let mut masks = vec![0.; delta.len()];
    let mut high_freq = vec![0.; delta.len()];
    let mut skin = vec![0.; width * height];
    delta
        .par_chunks_exact_mut(width * 3)
        .zip(masks.par_chunks_exact_mut(width * 3))
        .zip(high_freq.par_chunks_exact_mut(width * 3))
        .zip(skin.par_chunks_exact_mut(width))
        .enumerate()
        .for_each(|(y, (((delta_row, heads_row), detail_row), skin_row))| {
            let (y0, y1, ty) = taps(area.off_y + y, area.full_rh);
            for (x, &(x0, x1, tx)) in xs.iter().enumerate() {
                let i00 = y0 * edge + x0;
                let i10 = y0 * edge + x1;
                let i01 = y1 * edge + x0;
                let i11 = y1 * edge + x1;
                // Fresh material has the exact output gate. Cached tiles use
                // the original full-ROI footprint and skip empty stencils.
                let active = match gate {
                    Some(gate) => gate[y * width + x] != 0,
                    None => mask[i00] > 0. || mask[i10] > 0. || mask[i01] > 0. || mask[i11] > 0.,
                };
                if !active {
                    continue;
                }
                skin_row[x] = bilinear_mix_f32(mask[i00], mask[i10], mask[i01], mask[i11], tx, ty)
                    .clamp(0., 1.);
                for ch in 0..3 {
                    let sample = |src: &[f32]| {
                        bilinear_mix_f32(
                            src[3 * i00 + ch],
                            src[3 * i10 + ch],
                            src[3 * i01 + ch],
                            src[3 * i11 + ch],
                            tx,
                            ty,
                        )
                    };
                    let i = 3 * x + ch;
                    delta_row[i] = sample(&entry.delta_512) * role_scale;
                    heads_row[i] = sample(heads).clamp(0., 1.);
                    detail_row[i] = sample(detail);
                }
            }
        });
    Ok(SparseDeltaPatch {
        rect: area.rect,
        delta,
        body_mask: Some(skin),
        wocan_mask: None,
        multihead_masks: Some(masks),
        high_freq_rgb: Some(high_freq),
    })
}
