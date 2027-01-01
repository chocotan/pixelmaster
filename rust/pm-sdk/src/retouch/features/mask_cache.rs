mod gate;
mod hair_halo;
mod modes;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use anyhow::{Context as _, Result};
use pm_ai::body_parser::LocalToneSemantic;
use pm_ai::retouch_endpoint::SourceMask;

use crate::retouch::dsp::dilate_blur_2d;
use crate::retouch::features::{CachedRoiMask, Context, MaskMode, Roi, RoiMaskKey};
use crate::retouch::Cache;

#[allow(unused_imports)]
pub(super) use super::source_crop::*;

#[cfg(test)]
use crate::retouch::dsp::{bilinear, resize_roi_from_rgb};
#[cfg(test)]
use crate::retouch::registry::{StageId, COUNT};
#[cfg(test)]
use crate::retouch::SparseSubParams;
#[cfg(test)]
use crate::AdjustParams;
#[cfg(test)]
use hair_halo::hair_mask_channels;

// Opt-in phase evidence for the real Electron path; never reports inference as resampling.
fn cpu_phase_trace(phase: &str, roi: Roi, edge: usize, started: std::time::Instant) {
    if std::env::var_os("PM_RETOUCH_CPU_TIMINGS").is_some() {
        eprintln!(
            "[retouch_cpu] phase={phase} mode={:?} rect={:?} edge={edge} wall_ms={:.6}",
            roi.mode,
            roi.rect,
            started.elapsed().as_secs_f64() * 1000.0
        );
    }
}

/// Build and cache an `edge x edge` ROI semantic mask + exact pixel allow-gate for `roi`.
#[cfg(test)]
pub(super) fn roi_mask_cached(
    cache: &mut Cache,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
) -> Result<Arc<CachedRoiMask>> {
    roi_mask_cached_with_gate(cache, roi, rect, edge, true)
}

/// Build and cache an `edge x edge` ROI semantic mask, optionally skipping the full-ROI
/// `gate_roi` allocation/scan when compositing directly from 512x512 deltas on GPU.
pub(super) fn roi_mask_cached_with_gate(
    cache: &mut Cache,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
    need_gate: bool,
) -> Result<Arc<CachedRoiMask>> {
    if let Some(access) = cache
        .features
        .as_ref()
        .and_then(|context| context.prepare_access.as_ref())
    {
        access.checkpoint()?;
    }
    let key = RoiMaskKey {
        rect,
        edge,
        slot: roi.slot,
        semantic: roi.semantic,
        iris: roi.iris,
        mode: roi.mode,
    };
    let [l, t, r, b] = rect;
    let rw = (r - l) as usize;
    let rh = (b - t) as usize;
    if let Some(cached) = cache.roi_masks.get(&key) {
        if !need_gate || !cached.any_nonzero || cached.gate_roi.len() == rw * rh {
            cached.record_preprocess_consumption();
            return Ok(cached.clone());
        }
    }
    let context = cache
        .features
        .as_ref()
        .context("missing feature mask context")?;
    let prepared = if let Some(access) = &context.prepare_access {
        access.get_or_prepare(context, roi, rect, edge, need_gate)?
    } else {
        None
    };
    let arc = match prepared {
        Some(mask) => mask,
        None => build_roi_mask_with_gate(context, roi, rect, edge, need_gate, &|| {
            if let Some(access) = &context.prepare_access {
                access.checkpoint()?;
            }
            Ok(())
        })?,
    };
    cache.roi_masks.insert(key, arc.clone());
    Ok(arc)
}

enum SampledMask {
    HairHalo(hair_halo::HairHaloChannels),
    HairPersonHalo(hair_halo::HairPersonHaloChannels),
    EyelidCrease(Vec<f32>),
    TattooFill { skin: Vec<f32>, excl: Vec<f32> },
    MakeupRemoval(modes::MakeupRemovalChannels),
    ProtDilation { raw_skin: Vec<f32>, raw_prot: Vec<f32>, occlusion: Vec<f32> },
    Direct { mask: Vec<f32>, preserved: Vec<f32> },
}

/// Shared prepare executor: semantic/geometry only, with no L1 frame or inference session.
pub(super) fn build_roi_mask_with_gate(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
    need_gate: bool,
    checkpoint: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Arc<CachedRoiMask>> {
    checkpoint()?;
    anyhow::ensure!(edge > 0 && edge <= 2048, "invalid ROI mask edge");
    let [l, t, r, b] = rect;
    anyhow::ensure!(
        r > l
            && b > t
            && r as u64 + context.origin[0] as u64 <= context.canvas.0 as u64
            && b as u64 + context.origin[1] as u64 <= context.canvas.1 as u64,
        "ROI mask lies outside its canvas"
    );

    let need_prot_dilation = matches!(
        roi.mode,
        MaskMode::StrictMole | MaskMode::BlemishVisibleEyeSafe
            | MaskMode::FaceSkinNoMakeupProtect
    ) || (roi.mode == MaskMode::Standard
        && (roi.semantic == LocalToneSemantic::FaceSkin as usize
            || roi.semantic == LocalToneSemantic::AllSkin as usize));

    let sample_started = std::time::Instant::now();
    let sampled = if roi.mode == MaskMode::HairHalo {
        SampledMask::HairHalo(hair_halo::sample_hair_halo_channels(
            context, roi, rect, edge, checkpoint,
        )?)
    } else if roi.mode == MaskMode::HairPersonHalo {
        SampledMask::HairPersonHalo(hair_halo::sample_hair_person_halo_channels(
            context, roi, rect, edge, checkpoint,
        )?)
    } else if roi.mode == MaskMode::HairGloss {
        SampledMask::Direct { mask: context.hair_gloss_mask(roi, rect, edge)?, preserved: Vec::new() }
    } else if roi.mode == MaskMode::HairGray {
        SampledMask::Direct { mask: context.hair_gray_mask(roi, rect, edge)?, preserved: Vec::new() }
    } else if roi.mode == MaskMode::HairColorUnify {
        SampledMask::Direct { mask: context.hair_color_mask(roi, rect, edge)?, preserved: Vec::new() }
    } else if roi.mode == MaskMode::ClavicleChest {
        let (mask, preserved) = modes::sample_clavicle(context, roi, rect, edge, checkpoint)?;
        SampledMask::Direct { mask, preserved }
    } else if roi.mode == MaskMode::ArmpitFold {
        SampledMask::Direct {
            mask: modes::sample_armpit(context, roi, rect, edge, checkpoint)?,
            preserved: Vec::new(),
        }
    } else if roi.mode == MaskMode::EyelidCrease {
        SampledMask::EyelidCrease(modes::sample_eyelid_crease(
            context, roi, rect, edge, checkpoint,
        )?)
    } else if roi.mode == MaskMode::BodySkinFillInkHoles {
        let (skin, excl) = modes::sample_tattoo_body_skin(context, roi, rect, edge, checkpoint)?;
        SampledMask::TattooFill { skin, excl }
    } else if roi.mode == MaskMode::MakeupRemoval {
        SampledMask::MakeupRemoval(modes::sample_makeup_removal(
            context, roi, rect, edge, checkpoint,
        )?)
    } else if need_prot_dilation {
        let (raw_skin, raw_prot, occlusion) =
            modes::sample_prot_dilation(context, roi, rect, edge, checkpoint)?;
        SampledMask::ProtDilation { raw_skin, raw_prot, occlusion }
    } else {
        let (mask, preserved) =
            modes::sample_standard_or_sclera(context, roi, rect, edge, checkpoint)?;
        SampledMask::Direct { mask, preserved }
    };
    checkpoint()?;
    cpu_phase_trace("mask_sample", roi, edge, sample_started);

    let morphology_started = std::time::Instant::now();
    let (mask_grid, preserved) = match sampled {
        SampledMask::HairHalo(channels) => (
            hair_halo::build_hair_halo_mask(context, roi, rect, edge, &channels, false),
            Vec::new(),
        ),
        SampledMask::HairPersonHalo(channels) => (
            hair_halo::build_hair_person_halo_mask_v2(context, roi, rect, edge, &channels),
            Vec::new(),
        ),
        SampledMask::EyelidCrease(mask) => (mask, Vec::new()),
        SampledMask::TattooFill { skin, excl } => {
            (modes::tattoo_fill_ink_holes(&skin, &excl, edge), Vec::new())
        }
        SampledMask::MakeupRemoval(ch) => (modes::build_makeup_removal_mask(&ch, edge), Vec::new()),
        SampledMask::ProtDilation { raw_skin, raw_prot, occlusion } => (
            modes::apply_prot_dilation(context, roi, rect, edge, &raw_skin, &raw_prot, &occlusion),
            Vec::new(),
        ),
        SampledMask::Direct { mask, preserved } => {
            let grid = match roi.mode {
                MaskMode::TeethDilated(rad) => dilate_blur_2d(&mask, edge, rad, 4),
                MaskMode::HairDilated(rad) => {
                    context.hair_part_support(roi, rect, edge, dilate_blur_2d(&mask, edge, rad, 4))
                }
                _ => mask,
            };
            (grid, preserved)
        }
    };
    checkpoint()?;
    context.check_projection()?;
    let any_nonzero = mask_grid.iter().any(|&m| m > 0.0);
    let use_grid_gate = need_prot_dilation
        || matches!(
            roi.mode,
            MaskMode::TeethDilated(_)
                | MaskMode::HairDilated(_)
                | MaskMode::HairGloss
                | MaskMode::HairGray
                | MaskMode::HairColorUnify
                | MaskMode::HairHalo
                | MaskMode::HairPersonHalo
                | MaskMode::UpperEyelidOnly
                | MaskMode::EyeSclera
                | MaskMode::EyelidCrease
                | MaskMode::BodySkinFillInkHoles
                | MaskMode::MakeupRemoval
        );
    cpu_phase_trace("mask_morphology", roi, edge, morphology_started);

    let gate_started = std::time::Instant::now();
    let gate_roi = if need_gate && any_nonzero {
        gate::build_roi_gate(context, roi, rect, edge, &mask_grid, use_grid_gate, checkpoint)?
    } else {
        Vec::new()
    };
    cpu_phase_trace("mask_gate", roi, edge, gate_started);

    let mask_512 = SourceMask::new(edge, edge, mask_grid)?;
    let preserved_512 = if roi.iris || roi.mode == MaskMode::ClavicleChest {
        Some(SourceMask::new(edge, edge, preserved)?)
    } else {
        None
    };
    checkpoint()?;
    Ok(Arc::new(CachedRoiMask {
        mask_512,
        preserved_512,
        any_nonzero,
        gate_roi,
        preprocess_hits: None,
    }))
}
