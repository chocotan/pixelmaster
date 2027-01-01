//! GPU delta sequence builder, single-submission compositor bridge, and CPU stage materialization.

#[cfg(feature = "wgpu-backend")]
use anyhow::Context;
use anyhow::Result;
#[cfg(feature = "wgpu-backend")]
use pm_engine::backend::{
    GpuRetouchOp, RetouchAtlasCacheMissError, RetouchAtlasHostSlices,
    RetouchBlendMode, RetouchColorSpace,
};
#[cfg(feature = "wgpu-backend")]
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;

#[cfg(feature = "wgpu-backend")]
use super::blend_policy::{
    base_host_slices, lerp_endpoint_op, resolve_roi_blend, splitmix_atlas_key, PlannedGpuOp,
};
#[cfg(feature = "wgpu-backend")]
use super::trace;
use crate::retouch::features;
use crate::retouch::params::SparseSubParams;
#[cfg(feature = "wgpu-backend")]
use crate::retouch::registry::{
    is_makeup_protected_stage, ExecKind,
};
use crate::retouch::registry::{StageId, COUNT, EXEC_ORDER};
use crate::retouch::stages::apply_single_stage_mem_at;
#[cfg(feature = "wgpu-backend")]
use crate::retouch::{
    ensure_base_rgb_f32, feature_upstream_for_view_mode_sub, next_gpu_tag, Gpu512Batch, Pixels,
    SparseDeltaPatch, StageQuality,
};
use crate::retouch::{Cache, Stage, StageData, View};
use crate::{CancellationToken, Frame};

/// CPU model inputs may project an endpoint, but must not change its GPU sampling path.
#[allow(clippy::too_many_arguments)]
pub(in crate::retouch) fn apply_stage_to_cpu_input(
    cache: &mut Cache, rgb: &mut [f32], stage_idx: usize, strengths: &[f32; COUNT],
    sub: SparseSubParams, view: View, strict_upstream: bool, cancel: &CancellationToken,
) -> Result<()> {
    let mut projected = match cache.stages[stage_idx].as_ref() {
        Some(stage) if matches!(&stage.data, StageData::Gpu512(_)) => {
            let StageData::Gpu512(batch) = &stage.data else { unreachable!() };
            let patches = features::sparse_deltas_from_cached(cache, stage_idx, &batch.deltas, cancel)?;
            Some(Stage {
                upstream: stage.upstream.clone(), quality: stage.quality,
                gpu_tag: stage.gpu_tag, shared_offered: std::sync::atomic::AtomicBool::new(false),
                flyaway_coverage: None, hd_batch: None,
                data: StageData::Sparse(patches),
            })
        }
        _ => None,
    };
    let width = cache.base.width as usize;
    let origin = cache.origin;
    let stage = if projected.is_some() { &mut projected } else { &mut cache.stages[stage_idx] };
    apply_single_stage_mem_at(
        rgb, width, origin, stage_idx, stage, cache.features.as_ref(), &mut cache.skin_masks, strengths, sub, view, strict_upstream, cancel,
    )
}

/// Convert active `StageData::Gpu512` stages to `StageData::Sparse` for CPU composition.
pub(in crate::retouch) fn materialize_gpu512_stages(
    cache: &mut Cache, strengths: &[f32; COUNT], limit_exec_pos: Option<usize>, cancel: &CancellationToken,
) -> Result<()> {
    let limit = limit_exec_pos.unwrap_or(COUNT);
    for (pos, &stage_idx) in EXEC_ORDER.iter().enumerate() {
        if pos >= limit { break; }
        if strengths[stage_idx] == 0.0 { continue; }
        let cached_opt = cache.stages[stage_idx].as_ref().and_then(|st| match &st.data {
            StageData::Gpu512(batch) => Some((
                st.upstream.clone(),
                st.quality,
                batch.full_roi_rects.clone(),
                batch.deltas.clone(),
            )),
            _ => None,
        });
        if let Some((upstream, quality, full_roi_rects, deltas)) = cached_opt {
            let patches = features::sparse_deltas_from_cached(cache, stage_idx, &deltas, cancel)?;
            let mut materialized = Stage::with_quality(upstream, StageData::Sparse(patches), quality);
            if StageId::from_index(stage_idx).is_some_and(StageId::supports_native_hd_roi) {
                materialized.hd_batch = Some(crate::retouch::Gpu512Batch {
                    full_roi_rects,
                    deltas,
                });
            }
            cache.stages[stage_idx] = Some(materialized);
        }
    }
    Ok(())
}

/// Prepare host-side cached makeup protection buffers in `cache` / `makeup_masks` when active.
#[cfg(feature = "wgpu-backend")]
pub(in crate::retouch) fn prepare_makeup_protect_assets(
    cache: &mut Cache,
    makeup_masks: &mut HashMap<String, (u64, Arc<Vec<f32>>)>,
    strengths: &[f32; COUNT],
) -> Option<(u64, Arc<Vec<f32>>)> {
    let face_skin_modified = EXEC_ORDER.iter().any(|&s| {
        strengths[s] != 0.0 && is_makeup_protected_stage(s)
    });
    if !face_skin_modified
        || !cache.features.as_ref().is_some_and(|ctx| ctx.is_makeup_protect_enabled())
        || !ensure_base_rgb_f32(cache)
    {
        return None;
    }
    if let Some((tag, mask)) = makeup_masks.get(&cache.key) {
        return Some((*tag, Arc::clone(mask)));
    }
    let ctx = cache.features.as_ref()?;
    let (w, h) = (cache.base.width as usize, cache.base.height as usize);
    let (ox, oy) = (ctx.origin[0] as f64, ctx.origin[1] as f64);
    let mut mask = vec![0.0f32; w * h];
    mask.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let py = oy + y as f64;
        for (x, dst) in row.iter_mut().enumerate() {
            let mp = ctx.makeup_protection(ox + x as f64, py);
            *dst = if mp > 1e-4 { mp.clamp(0.0, 1.0) } else { 0.0 };
        }
    });
    let tag = next_gpu_tag();
    let arc = Arc::new(mask);
    makeup_masks.insert(cache.key.clone(), (tag, Arc::clone(&arc)));
    Some((tag, arc))
}

#[cfg(not(feature = "wgpu-backend"))]
pub(in crate::retouch) fn prepare_makeup_protect_assets(
    _cache: &mut Cache, _makeup_masks: &mut HashMap<String, (u64, Arc<Vec<f32>>)>, _strengths: &[f32; COUNT],
) -> Option<(u64, Arc<Vec<f32>>)> {
    None
}

#[cfg(feature = "wgpu-backend")]
struct CompositeControls<'a> {
    strengths: &'a [f32; COUNT],
    sub: SparseSubParams,
    wocan_keep: f32,
    view: View,
    strict_upstream: bool,
    interactive: bool,
}

#[cfg(feature = "wgpu-backend")]
struct CompositeViewport<'a> {
    live_l3: Option<&'a Frame>,
    l2_offset: [u32; 2],
    crop_rect_when_no_l3: [u32; 4],
    display_extent: Option<[u32; 2]>,
}

#[cfg(feature = "wgpu-backend")]
struct BuiltGpuOps<'a> {
    planned: Vec<PlannedGpuOp<'a>>,
}

#[cfg(feature = "wgpu-backend")]
fn plan_gpu512_stage<'a>(
    cache: &'a Cache, stage_idx: usize, stage_id: StageId, stag: u64, degree: f32,
    batch: &'a Gpu512Batch, controls: &CompositeControls<'_>, planned: &mut Vec<PlannedGpuOp<'a>>,
) {
    let (base_w, base_h) = (cache.base.width, cache.base.height);
    let rois_len = cache.features.as_ref().map_or(batch.deltas.len(), |f| f.rois(stage_idx).len());
    for (idx, entry) in batch.deltas.iter().enumerate() {
        let full_rect = batch.full_roi_rects.get(idx).copied().or_else(|| {
            cache.features.as_ref().and_then(|f| f.rois(stage_idx).get(entry.roi_idx).map(|r| r.rect))
        });
        let Some([rl, rt, rr, rb]) = full_rect else { continue; };
        if rr <= rl || rb <= rt { continue; }
        let cl = rl.max(cache.origin[0]);
        let ct = rt.max(cache.origin[1]);
        let cr = rr.min(cache.origin[0].saturating_add(base_w));
        let cb = rb.min(cache.origin[1].saturating_add(base_h));
        if cr <= cl || cb <= ct { continue; }
        let role_scale = cache
            .features
            .as_ref()
            .and_then(|f| {
                f.rois(stage_idx)
                    .get(entry.roi_idx)
                    .map(|r| f.slot_stage_scale(r.slot, stage_id))
            })
            .unwrap_or(1.0);
        if role_scale <= 1e-4 {
            continue;
        }
        let eff_degree = (degree * role_scale).clamp(0.0, 100.0);
        let mut eff_sub = controls.sub;
        if role_scale < 0.9999 {
            eff_sub.sxb_master *= role_scale;
            eff_sub.flw_left *= role_scale;
            eff_sub.flw_right *= role_scale;
            eff_sub.sypt_left *= role_scale;
            eff_sub.sypt_right *= role_scale;
        }
        let edge_u32 = entry.edge as u32;
        let blend = resolve_roi_blend(
            stage_id, eff_degree, controls.wocan_keep, eff_sub, rois_len,
            false, entry.wocan_512.is_some(), entry.multihead_masks_512.is_some(), false,
        );
        let (mask_f32, body_mask_f32) =
            if matches!(blend.mode, RetouchBlendMode::Sxb) {
                (None, Some(entry.mask_512.as_ref()))
            } else {
                (Some(entry.mask_512.as_ref()), None)
            };
        let roi_rect = [
            rl as i32 - cache.origin[0] as i32, rt as i32 - cache.origin[1] as i32,
            rr as i32 - cache.origin[0] as i32, rb as i32 - cache.origin[1] as i32,
        ];
        planned.push((
            splitmix_atlas_key(stag, 2, edge_u32, edge_u32, entry.roi_idx as u64),
            blend.into_patch_desc(roi_rect, [edge_u32, edge_u32]),
            RetouchAtlasHostSlices {
                mask_f32,
                body_mask_f32,
                wocan_mask_f32: entry.wocan_512.as_deref(),
                multihead_f32: entry.multihead_masks_512.as_deref(),
                high_freq_f32: entry.high_freq_512.as_deref(),
                ..base_host_slices([edge_u32, edge_u32], entry.delta_512.as_ref())
            },
        ));
    }
}

#[cfg(feature = "wgpu-backend")]
fn plan_sparse_stage<'a>(
    stage_id: StageId, stag: u64, degree: f32, patches: &'a [SparseDeltaPatch],
    controls: &CompositeControls<'_>, planned: &mut Vec<PlannedGpuOp<'a>>,
) {
    for (patch_idx, patch) in patches.iter().enumerate() {
        let [l, t, r, b] = patch.rect;
        if r <= l || b <= t { continue; }
        let (pw, ph) = (r - l, b - t);
        let blend = resolve_roi_blend(
            stage_id, degree, controls.wocan_keep, controls.sub, patches.len(),
            patch.body_mask.is_some(), patch.wocan_mask.is_some(), patch.multihead_masks.is_some(), true,
        );
        let (mask_f32, body_mask_f32) =
            if stage_id == StageId::FaceBlemish && patch.multihead_masks.is_some() {
                (patch.body_mask.as_deref(), None)
            } else {
                (None, patch.body_mask.as_deref())
            };
        planned.push((
            splitmix_atlas_key(stag, 3, pw, ph, patch_idx as u64),
            blend.into_patch_desc([l as i32, t as i32, r as i32, b as i32], [pw, ph]),
            RetouchAtlasHostSlices {
                mask_f32,
                body_mask_f32,
                wocan_mask_f32: patch.wocan_mask.as_deref(),
                multihead_f32: patch.multihead_masks.as_deref(),
                high_freq_f32: patch.high_freq_rgb.as_deref(),
                ..base_host_slices([pw, ph], patch.delta.as_slice())
            },
        ));
    }
}

#[cfg(feature = "wgpu-backend")]
fn build_gpu_ops<'a>(
    cache: &'a Cache,
    makeup_assets: Option<&'a (u64, Arc<Vec<f32>>)>,
    controls: &CompositeControls<'_>,
) -> Result<BuiltGpuOps<'a>> {
    let extent = [cache.base.width, cache.base.height];
    let mut planned: Vec<PlannedGpuOp<'a>> = Vec::with_capacity(24);
    let mut makeup_start = None;

    for &stage_idx in &EXEC_ORDER {
        let degree = crate::retouch::registry::square_roi_degree(stage_idx, controls.strengths[stage_idx]);
        if degree != 0.0 {
            anyhow::ensure!(degree.is_finite() && (0.0..=100.0).contains(&degree), "invalid retouch degree");
            if makeup_assets.is_some() && is_makeup_protected_stage(stage_idx) {
                makeup_start.get_or_insert(planned.len());
            }
            let st = cache.stages[stage_idx].as_ref().context("missing retouch stage endpoint")?;
            if controls.strict_upstream {
                let expected = feature_upstream_for_view_mode_sub(
                    controls.strengths, controls.sub, stage_idx, controls.view, !controls.interactive,
                );
                anyhow::ensure!(st.quality == StageQuality::Exact && st.upstream == expected, "stale downstream retouch endpoint");
            }
            let stage_id = StageId::from_index(stage_idx).context("invalid retouch stage id")?;
            anyhow::ensure!(st.gpu_tag != 0, "untagged retouch stage in GPU compositor");
            match &st.data {
                StageData::Full(Pixels::Memory(ep)) => {
                    let mask_slice = match stage_id.spec().exec {
                        ExecKind::TiledFullFrame { mask_slot } => match cache.skin_masks[mask_slot.index()].as_ref() {
                            Some(Pixels::Memory(m)) => Some(m.as_slice()),
                            _ => None,
                        },
                        ExecKind::RoiPatch { .. } => None,
                    };
                    let deg_norm = (degree / 100.0).clamp(0.0, 1.0);
                    let key = splitmix_atlas_key(st.gpu_tag, 1, extent[0], extent[1], 0);
                    planned.push(lerp_endpoint_op(key, extent, deg_norm, ep.as_slice(), mask_slice));
                }
                StageData::Textured(_)
                | StageData::Hyq(_)
                | StageData::Qyd(_)
                | StageData::QygV21(_)
                | StageData::EyelidV2(_)
                | StageData::SkinDbFlat(_)
                | StageData::SkinDbStereo(_)
                | StageData::SxbV2Fold(_)
                | StageData::SxbV2Shadow(_)
                | StageData::JwV6(_)
                | StageData::Wrinkles323(_)
                | StageData::CwV6(_)
                | StageData::ClothesWrinkle(_)
                | StageData::HairSmooth(_)
                | StageData::Teeth(_)
                | StageData::Glasses(_)
                | StageData::Jawline(_) => anyhow::bail!("stage requires native CPU byte composition"),
                StageData::Full(Pixels::Disk { .. }) => anyhow::bail!("unexpected disk full stage in GPU compositor"),
                StageData::Gpu512(batch) => {
                    plan_gpu512_stage(cache, stage_idx, stage_id, st.gpu_tag, degree, batch, controls, &mut planned);
                }
                StageData::Sparse(patches) => {
                    plan_sparse_stage(stage_id, st.gpu_tag, degree, patches, controls, &mut planned);
                }
            }
        }
        if crate::retouch::makeup_protect::ends_group(stage_idx) {
            let Some(start) = makeup_start.take().filter(|&i| i < planned.len()) else { continue; };
            let (mp_tag, mp_mask) = makeup_assets.context("missing makeup protection mask")?;
            let base_rgb = cache.base_rgb_f32.as_deref().context("missing makeup entry")?;
            let key = splitmix_atlas_key(*mp_tag, 4, extent[0], extent[1], 0);
            let mut restore = lerp_endpoint_op(key, extent, 1.0, base_rgb, Some(mp_mask.as_slice()));
            if start > 0 {
                // The first group can use the base atlas. Subsequent groups
                // snapshot the current GPU texture in the same submission.
                let mut snapshot = restore;
                snapshot.1.mode = RetouchBlendMode::MakeupSnapshot;
                planned.insert(start, snapshot);
            }
            restore.1.mode = RetouchBlendMode::MakeupRestore;
            planned.push(restore);
        }
    }
    Ok(BuiltGpuOps { planned })
}

#[cfg(feature = "wgpu-backend")]
fn submit_gpu_sequence(
    engine: &dyn pm_engine::RenderBackend, cache: &Cache, built: BuiltGpuOps<'_>,
    controls: &CompositeControls<'_>, viewport: &CompositeViewport<'_>,
) -> Result<Frame> {
    let extent = [cache.base.width, cache.base.height];
    let l3_tuple = viewport
        .live_l3
        .map(|f| (f.rgba.as_slice(), [f.width, f.height], viewport.l2_offset, true));
    let [out_w, out_h] = viewport.display_extent.unwrap_or_else(|| {
        viewport
            .live_l3
            .map(|f| [f.width, f.height])
            .unwrap_or([viewport.crop_rect_when_no_l3[2], viewport.crop_rect_when_no_l3[3]])
    });
    let l3_gpu_ms = viewport.live_l3.map_or(0.0, |f| f.gpu_ms);

    let capture = trace::capture(cache, &built.planned, viewport.live_l3, [out_w, out_h], controls.interactive)?;
    let keys: Vec<u64> = built.planned.iter().map(|(k, _, _)| *k).collect();
    let hits = engine.has_retouch_atlases(&keys);
    let make_ops = |include_cached: bool| -> Vec<GpuRetouchOp<'_>> {
        // The snapshot and the two restores share one immutable mask atlas.
        let mut supplied_makeup = false;
        built.planned.iter().zip(hits.iter()).map(|((key, desc, slices), &hit)| {
            let makeup = matches!(desc.mode, RetouchBlendMode::MakeupSnapshot | RetouchBlendMode::MakeupRestore);
            let provide = (include_cached || !hit) && !(makeup && supplied_makeup);
            supplied_makeup |= makeup && provide;
            GpuRetouchOp {
                atlas_key: *key, desc: *desc,
                host_slices: provide.then_some(*slices),
            }
        }).collect()
    };
    let run_seq = |ops: &[GpuRetouchOp<'_>]| {
        engine.composite_retouch_sequence_rgba8_for_display(
            extent, &cache.base.rgba, ops, None, RetouchColorSpace::CanonicalSrgb,
            l3_tuple, viewport.crop_rect_when_no_l3, viewport.display_extent,
        )
    };
    let ops = make_ops(false);
    let rgba = match run_seq(&ops) {
        Ok(buf) => buf,
        Err(err) if err.downcast_ref::<RetouchAtlasCacheMissError>().is_some() => run_seq(&make_ops(true))?,
        Err(err) => return Err(err),
    };
    trace::output(capture.as_deref(), &rgba)?;
    Ok(Frame { width: out_w, height: out_h, rgba, gpu_ms: l3_gpu_ms, mip: 0 })
}

/// Composite all active retouch stages + optional makeup restore + optional L3 linear transfer
/// in a single GPU submission, returning tightly packed `Rgba8Unorm` pixels matching `view`.
#[cfg(feature = "wgpu-backend")]
#[allow(clippy::too_many_arguments)]
pub(in crate::retouch) fn execute_gpu_composite(
    engine: &dyn pm_engine::RenderBackend, cache: &Cache, makeup_assets: Option<&(u64, Arc<Vec<f32>>)>,
    strengths: &[f32; COUNT], sub: SparseSubParams, wocan_keep: f32, _keep_texture: f32, view: View,
    strict_upstream: bool, live_l3: Option<&Frame>, l2_offset: [u32; 2], interactive: bool,
    crop_rect_when_no_l3: [u32; 4], display_extent: Option<[u32; 2]>,
) -> Result<Frame> {
    let controls = CompositeControls { strengths, sub, wocan_keep, view, strict_upstream, interactive };
    let viewport = CompositeViewport { live_l3, l2_offset, crop_rect_when_no_l3, display_extent };
    let built = build_gpu_ops(cache, makeup_assets, &controls)?;
    submit_gpu_sequence(engine, cache, built, &controls, &viewport)
}

#[cfg(not(feature = "wgpu-backend"))]
#[allow(clippy::too_many_arguments)]
pub(in crate::retouch) fn execute_gpu_composite(
    _engine: &dyn pm_engine::RenderBackend, _cache: &Cache, _makeup_assets: Option<&(u64, Arc<Vec<f32>>)>,
    _strengths: &[f32; COUNT], _sub: SparseSubParams, _wocan_keep: f32, _keep_texture: f32, _view: View,
    _strict_upstream: bool, _live_l3: Option<&Frame>, _l2_offset: [u32; 2], _interactive: bool,
    _crop_rect_when_no_l3: [u32; 4], _display_extent: Option<[u32; 2]>,
) -> Result<Frame> {
    anyhow::bail!("GPU retouch compositor unavailable without wgpu-backend")
}
