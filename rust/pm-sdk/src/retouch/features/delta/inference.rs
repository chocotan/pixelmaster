use super::*;
use crate::execution::{ModelOutputRequest, ModelRgbInput, RequestCancellation};
use crate::retouch::features::mask_cache::{resized_source_for_stage, roi_mask_cached_with_gate};
use crate::retouch::refiners::refine_stage_delta;
use pm_ai::retouch_endpoint::RetouchPreset;

/// Separable Gaussian high-pass (`orig - blur(orig, sigma=1.6)`) for pore texture preservation.
fn compute_high_freq_rgb(rgb: &[f32], w: usize, h: usize) -> Vec<f32> {
    // Normalized 1D Gaussian kernel for sigma = 1.6 (radius = 5)
    const R: usize = 5;
    const K: [f32; 2 * R + 1] = [
        0.002975, 0.013306, 0.043937, 0.107206, 0.193361, 0.278430, 0.193361, 0.107206, 0.043937,
        0.013306, 0.002975,
    ];
    let mut tmp = vec![0.0f32; w * h * 3];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for (ki, &kw) in K.iter().enumerate() {
                let sx = (x as isize + ki as isize - R as isize).clamp(0, w as isize - 1) as usize;
                let s = (row + sx) * 3;
                acc[0] += rgb[s] * kw;
                acc[1] += rgb[s + 1] * kw;
                acc[2] += rgb[s + 2] * kw;
            }
            let d = (row + x) * 3;
            tmp[d] = acc[0];
            tmp[d + 1] = acc[1];
            tmp[d + 2] = acc[2];
        }
    }
    let mut hf = vec![0.0f32; w * h * 3];
    for y in 0..h {
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            for (ki, &kw) in K.iter().enumerate() {
                let sy = (y as isize + ki as isize - R as isize).clamp(0, h as isize - 1) as usize;
                let s = (sy * w + x) * 3;
                acc[0] += tmp[s] * kw;
                acc[1] += tmp[s + 1] * kw;
                acc[2] += tmp[s + 2] * kw;
            }
            let d = (y * w + x) * 3;
            hf[d] = rgb[d] - acc[0];
            hf[d + 1] = rgb[d + 1] - acc[1];
            hf[d + 2] = rgb[d + 2] - acc[2];
        }
    }
    hf
}

const MAX_ROI_INFER_BATCH: usize = 4;

struct PendingBatchRoi {
    roi_idx: usize,
    roi: Roi,
    rect: [u32; 4],
    input: Arc<SourceRgb>,
    mask_ref: Arc<CachedRoiMask>,
}

/// Keep the solid halo used during training. Only attenuate the HD correction
/// inside the main hair mass, before overlap normalization and caching.
fn protect_hd_hair_core(
    context: &Context,
    roi: Roi,
    [l, t, r, b]: [u32; 4],
    edge: usize,
    delta: &mut [f32],
) {
    let sx = (r - l) as f64 / edge as f64;
    let sy = (b - t) as f64 / edge as f64;
    delta.par_chunks_exact_mut(edge * 3).enumerate().for_each(|(y, row)| {
        let py = (t + context.origin[1]) as f64 + (y as f64 + 0.5) * sy - 0.5;
        for (x, rgb) in row.chunks_exact_mut(3).enumerate() {
            if rgb.iter().all(|&d| d == 0.0) {
                continue;
            }
            let px = (l + context.origin[0]) as f64 + (x as f64 + 0.5) * sx - 0.5;
            let hair = context.mask(px, py, roi.slot, roi.semantic);
            let keep = crate::retouch::dsp::smoothstep(0.80, 0.25, hair);
            for channel in rgb {
                *channel *= keep;
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn finalize_roi_entry_512(
    cache: &Cache,
    stage_id: StageId,
    roi_idx: usize,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
    input: &SourceRgb,
    cached_mask: Arc<CachedRoiMask>,
    mut delta_512: Vec<f32>,
    multihead_masks_512: Option<Vec<f32>>,
    high_freq_512: Option<Vec<f32>>,
    completed: &mut Vec<CachedFeatureDelta512>,
) -> Result<ComputedRoi512> {
    let started = Instant::now();
    let wocan_512 = if stage_id == StageId::BlemishMultiHead {
        None
    } else {
        let context = cache
            .features
            .as_ref()
            .context("missing feature mask context")?;
        let refined = refine_stage_delta(
            stage_id,
            context,
            roi,
            rect,
            edge,
            input.pixels(),
            cached_mask.mask_512.pixels(),
            &mut delta_512,
        );
        if stage_id == StageId::Qsf && cache.native_hd_roi_inputs.contains_key(&(rect, edge)) {
            protect_hd_hair_core(context, roi, rect, edge, &mut delta_512);
        }
        context
            .check_projection()
            .with_context(|| format!("局部特征 {} 不适用于当前几何", stage_id.component_id()))?;
        refined
    };
    let entry_idx = completed.len();
    completed.push(CachedFeatureDelta512 {
        roi_idx,
        edge,
        delta_512: delta_512.into(),
        mask_512: cached_mask.mask_512.pixels().into(),
        wocan_512: wocan_512.map(Into::into),
        multihead_masks_512: multihead_masks_512.map(Into::into),
        high_freq_512: high_freq_512.map(Into::into),
    });
    trace_cpu_phase(stage_id, "delta_refine_freeze", started, 0.0);
    Ok(ComputedRoi512 {
        entry_idx,
        roi,
        rect,
        mask_ref: cached_mask,
    })
}

#[allow(clippy::too_many_arguments)]
fn flush_roi_batch_512(
    model: Option<&mut RetouchEndpointModel>,
    outputs: Option<&ModelOutputServices>,
    cache: &Cache,
    stage_id: StageId,
    edge: usize,
    batch: &mut Vec<PendingBatchRoi>,
    completed: &mut Vec<CachedFeatureDelta512>,
    out: &mut Vec<ComputedRoi512>,
    raw_wrinkles: &mut Option<(&mut HashMap<u64, Vec<f32>>, u64)>,
    cancel: &CancellationToken,
) -> Result<()> {
    if batch.is_empty() {
        return Ok(());
    }
    cancel.check()?;
    let items = std::mem::take(batch);
    let m = model.context("retouch model missing for endpoint inference")?;
    let refs: Vec<(
        &SourceRgb,
        &pm_ai::retouch_endpoint::SourceMask,
        Option<&pm_ai::retouch_endpoint::SourceMask>,
    )> = items
        .iter()
        .map(|it| {
            (
                it.input.as_ref(),
                &it.mask_ref.mask_512,
                it.mask_ref.preserved_512.as_ref(),
            )
        })
        .collect();
    let prepare_started = Instant::now();
    let ort_before = m.inference_ms();
    let raw_batch = if let Some(services) = outputs.filter(|services| {
        matches!(stage_id, StageId::Qsf | StageId::HairStrand)
            && services.model.preset_key == RetouchPreset::Qsf.key()
            && services.model.actual_model_sha256 != [0; 32]
    }) {
        let actual_sha = m.actual_model_sha256()?;
        anyhow::ensure!(actual_sha == services.model.actual_model_sha256,
            "pinned retouch model changed before inference");
        if m.execution_provider()
                .is_none_or(|ep| ep.label().eq_ignore_ascii_case(services.model.ep))
        {
            let context = cache
                .features
                .as_ref()
                .context("missing feature mask context")?;
            let inputs: Vec<_> = items
                .iter()
                .map(|item| ModelRgbInput {
                    rgb: &item.input,
                    mask: &item.mask_ref.mask_512,
                    preserved: item.mask_ref.preserved_512.as_ref(),
                    rect: item.roi.rect,
                })
                .collect();
            let request =
                ModelOutputRequest::new(&services.model, context.prepare_geometry, &inputs)?;
            let cancellation = RequestCancellation::new(cancel.clone(), cancel.operation_stamp());
            let result = services.acquire(&request, &cancellation, |check| {
                check()?;
                let started = Instant::now();
                let ort_before = m.inference_ms();
                let deltas = ordinary_batch_deltas(m, &refs);
                if std::env::var_os("PM_RETOUCH_CPU_TIMINGS").is_some() {
                    eprintln!("[retouch_model_producer] stage={stage_id:?} key={:?} wall_ms={:.6} ort_ms={:.6} ui_cancelled={} success={}",
                        request.key(), started.elapsed().as_secs_f64() * 1000.0,
                        (m.inference_ms() - ort_before).max(0.0), cancel.check().is_err(), deltas.is_ok());
                }
                let deltas = deltas.map_err(|error| crate::execution::MaterialError::ProducerFailed(format!("{error:#}")))?;
                let actual_contract_matches = m.execution_provider().is_some_and(|ep| ep.label().eq_ignore_ascii_case(services.model.ep));
                Ok((deltas, actual_contract_matches))
            });
            cancel.check()?;
            let result = result?;
            if std::env::var_os("PM_RETOUCH_CPU_TIMINGS").is_some() {
                eprintln!(
                    "[retouch_model_output] stage={stage_id:?} access={:?}",
                    result.access
                );
            }
            Some(result)
        } else {
            None
        }
    } else {
        None
    };
    let uncached;
    let deltas = if let Some(batch) = &raw_batch {
        batch.material.deltas.as_ref()
    } else {
        uncached = ordinary_batch_deltas(m, &refs)?;
        uncached.as_slice()
    };
    trace_cpu_phase(
        stage_id,
        "endpoint_prepare",
        prepare_started,
        m.inference_ms() - ort_before,
    );
    for (item, raw) in items.into_iter().zip(deltas) {
        // Each quality phase owns and refines its own working delta; raw material stays immutable.
        let delta = raw.to_vec();
        if let Some((raw_map, prefix)) = raw_wrinkles.as_mut() {
            if raw_map.len() >= 32 {
                raw_map.clear();
            }
            raw_map.insert(wrinkle_roi_key(*prefix, item.roi_idx), delta.clone());
        }
        out.push(finalize_roi_entry_512(
            cache,
            stage_id,
            item.roi_idx,
            item.roi,
            item.rect,
            edge,
            &item.input,
            item.mask_ref,
            delta,
            None,
            None,
            completed,
        )?);
    }
    Ok(())
}

fn ordinary_batch_deltas(
    model: &mut RetouchEndpointModel,
    items: &[(
        &SourceRgb,
        &pm_ai::retouch_endpoint::SourceMask,
        Option<&pm_ai::retouch_endpoint::SourceMask>,
    )],
) -> Result<Vec<Arc<[f32]>>> {
    Ok(model
        .prepare_masked_batch(items)?
        .into_iter()
        .zip(items)
        .map(|(prepared, (source, _, _))| {
            prepared
                .endpoint()
                .pixels()
                .iter()
                .zip(source.pixels())
                .map(|(e, s)| e - s)
                .collect::<Vec<_>>()
                .into()
        })
        .collect())
}

/// Shared ROI mask prep + cache lookup + chunked batched ORT inference (`<= 4` ROIs per GPU call)
/// for both GPU-512 direct compositing and CPU-resampled sparse stages.
#[allow(clippy::too_many_arguments)]
pub(super) fn collect_or_compute_rois_512(
    mut model: Option<&mut RetouchEndpointModel>,
    outputs: Option<&ModelOutputServices>,
    cache: &mut Cache,
    stage: usize,
    stage_id: StageId,
    rois: &[Roi],
    origin: [u32; 2],
    w: u32,
    h: u32,
    edge: usize,
    strengths: &[f32; COUNT],
    sub: SparseSubParams,
    running_rgb: Option<&[f32]>,
    need_gate: bool,
    completed: &mut Vec<CachedFeatureDelta512>,
    mut raw_wrinkles: Option<(&mut HashMap<u64, Vec<f32>>, u64)>,
    cancel: &CancellationToken,
) -> Result<Vec<ComputedRoi512>> {
    let mut out = Vec::with_capacity(rois.len());
    // The GPU coordinator reserves one ROI's transfer and workspace at a time.
    // A larger batch cannot reuse that calibration or charge its bytes to one ROI.
    let limit = if model.as_deref().is_some_and(RetouchEndpointModel::prefers_cuda) {
        1
    } else {
        MAX_ROI_INFER_BATCH
    };
    let mut batch: Vec<PendingBatchRoi> = Vec::with_capacity(limit);

    for (roi_idx, roi) in rois.iter().copied().enumerate() {
        if completed.iter().any(|entry| entry.roi_idx == roi_idx) {
            continue;
        }
        cancel.check()?;
        let rect = [
            roi.rect[0].saturating_sub(origin[0]),
            roi.rect[1].saturating_sub(origin[1]),
            roi.rect[2].saturating_sub(origin[0]).min(w),
            roi.rect[3].saturating_sub(origin[1]).min(h),
        ];
        if rect[2] <= rect[0] || rect[3] <= rect[1] {
            continue;
        }
        let mask_started = Instant::now();
        let cached_mask = roi_mask_cached_with_gate(cache, roi, rect, edge, need_gate)?;
        trace_cpu_phase(stage_id, "roi_mask", mask_started, 0.0);
        if !cached_mask.any_nonzero {
            if let Some((raw_map, prefix)) = raw_wrinkles.as_mut() {
                if raw_map.len() < 32 {
                    raw_map.insert(wrinkle_roi_key(*prefix, roi_idx), Vec::new());
                }
            }
            continue;
        }
        let source_started = Instant::now();
        let input =
            resized_source_for_stage(cache, stage, strengths, sub, running_rgb, rect, edge)?;
        trace_cpu_phase(stage_id, "source_resize", source_started, 0.0);
        if stage_id == StageId::BlemishMultiHead {
            flush_roi_batch_512(
                model.as_deref_mut(),
                outputs,
                cache,
                stage_id,
                edge,
                &mut batch,
                completed,
                &mut out,
                &mut raw_wrinkles,
                cancel,
            )?;
            let m = model
                .as_deref_mut()
                .context("retouch model missing for multihead stage")?;
            let prepared = m.prepare_multihead_6ch(
                &input,
                &cached_mask.mask_512,
                cached_mask.preserved_512.as_ref(),
            )?;
            let delta: Vec<f32> = prepared
                .repair_rgb
                .iter()
                .zip(input.pixels())
                .map(|(e, s)| e - s)
                .collect();
            let hf = compute_high_freq_rgb(input.pixels(), edge, edge);
            out.push(finalize_roi_entry_512(
                cache,
                stage_id,
                roi_idx,
                roi,
                rect,
                edge,
                &input,
                cached_mask,
                delta,
                Some(prepared.tri_masks),
                Some(hf),
                completed,
            )?);
            continue;
        }
        if let Some(cached_raw) = raw_wrinkles
            .as_ref()
            .and_then(|(raw_map, prefix)| raw_map.get(&wrinkle_roi_key(*prefix, roi_idx)))
        {
            if cached_raw.is_empty() {
                continue;
            }
            let delta = cached_raw.clone();
            out.push(finalize_roi_entry_512(
                cache,
                stage_id,
                roi_idx,
                roi,
                rect,
                edge,
                &input,
                cached_mask,
                delta,
                None,
                None,
                completed,
            )?);
            continue;
        }
        batch.push(PendingBatchRoi {
            roi_idx,
            roi,
            rect,
            input,
            mask_ref: cached_mask,
        });
        if batch.len() >= limit {
            let mut flush = || flush_roi_batch_512(
                model.as_deref_mut(),
                outputs,
                cache,
                stage_id,
                edge,
                &mut batch,
                completed,
                &mut out,
                &mut raw_wrinkles,
                cancel,
            );
            // Keep inference on its owning thread. Only the canonical preview binds prepare_access.
            let next = &rois[roi_idx + 1..];
            let Some((context, access)) = cache.features.as_ref()
                .and_then(|ctx| ctx.prepare_access.as_ref().map(|access| (ctx, access)))
                .filter(|_| stage_id == StageId::HairStrand && !next.is_empty()
                    && outputs.is_some_and(|s| s.model.ep.eq_ignore_ascii_case("cuda")))
            else {
                flush()?;
                continue;
            };
            std::thread::scope(|scope| -> Result<()> {
                let masks = std::thread::Builder::new().spawn_scoped(scope, || -> Result<()> {
                    for &roi in next.iter().take(MAX_ROI_INFER_BATCH) {
                        if access.get_or_prepare(context, roi, roi.rect, edge, need_gate)?.is_none() {
                            break; // Budget denied. The normal foreground path still builds every mask.
                        }
                    }
                    Ok(())
                });
                let inferred = flush();
                if let Ok(worker) = masks {
                    worker.join().map_err(|_| anyhow::anyhow!("hair mask preparation panicked"))??;
                }
                inferred
            })?;
        }
    }

    flush_roi_batch_512(
        model,
        outputs,
        cache,
        stage_id,
        edge,
        &mut batch,
        completed,
        &mut out,
        &mut raw_wrinkles,
        cancel,
    )?;

    Ok(out)
}
