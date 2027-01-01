//! Shared cache and lifecycle for prepared semantic ROI masks.
mod body;
mod eye;
mod gate;
mod grid;
mod hair_halo;
mod hands;
mod makeup;
mod modes;
mod skin;
mod tattoo;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use anyhow::{Context as _, Result};
use pm_ai::retouch_endpoint::SourceMask;

use crate::retouch::features::{CachedRoiMask, Context, MaskMode, Roi, RoiMaskKey};
use crate::retouch::Cache;

#[cfg(test)]
use super::source_crop::{resize_base_roi, resized_source_for_stage};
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

// Record mask preparation separately from inference when CPU tracing is enabled.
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
    if let Some(cached) = cache.roi_masks.get(&key) {
        let [l, t, r, b] = rect;
        let rw = (r - l) as usize;
        let rh = (b - t) as usize;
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

type Checkpoint<'a> = &'a (dyn Fn() -> Result<()> + Sync);

/// The cache rect is view-local even when roi.rect covers the global canvas.
#[derive(Clone, Copy)]
struct MaskRequest<'a> {
    context: &'a Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
    checkpoint: Checkpoint<'a>,
}

/// Shared prepare executor: semantic/geometry only, with no L1 frame or inference session.
pub(super) fn build_roi_mask_with_gate(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
    need_gate: bool,
    checkpoint: Checkpoint<'_>,
) -> Result<Arc<CachedRoiMask>> {
    checkpoint()?;
    anyhow::ensure!(
        roi.slot < context.slot_count(),
        "ROI mask owner {} is outside {} semantic slots", roi.slot, context.slot_count()
    );
    anyhow::ensure!(
        roi.semantic < pm_render_contract::semantics::SEMANTICS_PER_SLOT,
        "invalid ROI semantic channel {}", roi.semantic
    );
    anyhow::ensure!(edge > 0 && edge <= 2048, "invalid ROI mask edge");
    let [l, t, r, b] = rect;
    anyhow::ensure!(
        r > l
            && b > t
            && r as u64 + context.origin[0] as u64 <= context.canvas.0 as u64
            && b as u64 + context.origin[1] as u64 <= context.canvas.1 as u64,
        "ROI mask lies outside its canvas"
    );

    let request = MaskRequest {
        context,
        roi,
        rect,
        edge,
        checkpoint,
    };
    let sample_started = std::time::Instant::now();
    let (sampled, gate) = modes::SampledMask::sample(request)?;
    checkpoint()?;
    cpu_phase_trace("mask_sample", roi, edge, sample_started);

    let morphology_started = std::time::Instant::now();
    let (mask_grid, preserved) = sampled.finish(request);
    checkpoint()?;
    context.check_projection()?;
    let any_nonzero = mask_grid.iter().any(|&m| m > 0.0);
    cpu_phase_trace("mask_morphology", roi, edge, morphology_started);

    let gate_started = std::time::Instant::now();
    let gate_roi = if need_gate && any_nonzero {
        gate.build(request, &mask_grid)?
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
