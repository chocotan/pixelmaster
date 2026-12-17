use super::*;
use crate::retouch::dsp::{bilinear, dilate_blur_2d, resize_roi_from_rgb};
use crate::retouch::guards::{face_landmarks_in_roi, rasterize_strict_mole_landmark_protection};
use crate::retouch::registry::has_active_earlier_dep;

// Opt-in phase evidence for the real Electron path; never reports inference as resampling.
fn cpu_phase_trace(phase: &str, roi: Roi, edge: usize, started: std::time::Instant) {
    if std::env::var_os("PM_RETOUCH_CPU_TIMINGS").is_some() {
        eprintln!("[retouch_cpu] phase={phase} mode={:?} rect={:?} edge={edge} wall_ms={:.6}",
            roi.mode, roi.rect, started.elapsed().as_secs_f64() * 1000.0);
    }
}

/// Hair masks share one source projection and bilinear stencil per pixel; semantic arithmetic
/// stays identical to `Context::mask`, including byte-to-f32 conversion before interpolation.
fn hair_mask_channels(context: &Context, x: f64, y: f64, slot: usize) -> [f32; 4] {
    let a = &context.analysis;
    let xy = context.output_to_warped_source(x, y);
    let w = a.proxy_width as usize;
    let h = a.proxy_height as usize;
    let mx = (xy[0] * a.proxy_width as f64 / a.source_width as f64 - 0.5).clamp(0.0, (w - 1) as f64);
    let my = (xy[1] * a.proxy_height as f64 / a.source_height as f64 - 0.5).clamp(0.0, (h - 1) as f64);
    let ix = mx.floor() as usize;
    let iy = my.floor() as usize;
    let tx = (mx - ix as f64) as f32;
    let ty = (my - iy as f64) as f32;
    let offsets = [
        (iy * w + ix) * 68,
        (iy * w + (ix + 1).min(w - 1)) * 68,
        ((iy + 1).min(h - 1) * w + ix) * 68,
        ((iy + 1).min(h - 1) * w + (ix + 1).min(w - 1)) * 68,
    ];
    let bank = a.local_tone_bank.as_deref().unwrap();
    let sample = |channel: usize| {
        let top = (bank[offsets[0] + channel] as f32 / 255.0) * (1.0 - tx)
            + (bank[offsets[1] + channel] as f32 / 255.0) * tx;
        let bottom = (bank[offsets[2] + channel] as f32 / 255.0) * (1.0 - tx)
            + (bank[offsets[3] + channel] as f32 / 255.0) * tx;
        top * (1.0 - ty) + bottom * ty
    };
    let base = slot * 17;
    let face = sample(base + 3).max(sample(base + 12))
        .max(sample(base + 6)).max(sample(base + 7)).max(sample(base + 8))
        .max(sample(base + 9)).max(sample(base + 10)).max(sample(base + 14))
        .max(sample(base + 15)).max(sample(base + 16));
    let mut other = 0.0f32;
    for s in 0..4 {
        if s != slot { other = other.max(sample(s * 17)); }
    }
    [sample(base + 5), face, sample(base + 1), other]
}

/// Compute source/anatomical-scaled `(outer_halo_r, core_erode_r)` on the `edge x edge` grid for `HairHalo`.
fn hair_halo_radii(context: &Context, roi: Roi, rect: [u32; 4], edge: usize) -> (usize, usize) {
    let cw_f = context.canvas.0.max(1) as f64;
    let ch_f = context.canvas.1.max(1) as f64;
    let gl = (rect[0] + context.origin[0]) as f64;
    let gt = (rect[1] + context.origin[1]) as f64;
    let gr = (rect[2] + context.origin[0]) as f64;
    let gb = (rect[3] + context.origin[1]) as f64;
    let p0 = context.geometry.output_to_source_boundary([gl / cw_f, gt / ch_f]);
    let p1 = context.geometry.output_to_source_boundary([gr / cw_f, gb / ch_f]);
    let roi_src_edge = (p1[0] - p0[0]).abs().max((p1[1] - p0[1]).abs()).max(1.0);

    let face_id = context.analysis.slot_faces.get(roi.slot).copied().unwrap_or(-1);
    let face_size_src = usize::try_from(face_id)
        .ok()
        .and_then(|id| context.analysis.context.faces.get(id))
        .and_then(|f| {
            let fw = (f.bbox[2] - f.bbox[0]).abs() as f64;
            let fh = (f.bbox[3] - f.bbox[1]).abs() as f64;
            (fw > 1.0 && fh > 1.0 && fw.is_finite() && fh.is_finite()).then_some(fw.max(fh))
        })
        .unwrap_or(roi_src_edge / 1.45);

    let halo_src = (face_size_src * 0.28).clamp(roi_src_edge * 0.06, roi_src_edge * 0.22);
    let core_src = (face_size_src * 0.022).clamp(roi_src_edge * 0.010, roi_src_edge * 0.045);
    let edge_f = edge as f64;
    let outer_r = (halo_src * edge_f / roi_src_edge).round().clamp(20.0, 96.0) as usize;
    let erode_r = (core_src * edge_f / roi_src_edge).round().clamp(3.0, 12.0) as usize;
    (outer_r, erode_r)
}

/// Fast bilinear crop+resize of an ROI from the live cascaded `running_rgb` buffer,
/// shared zero-dependency ROI cache, or streaming ordered fallback for giant >20MP exports.
pub(super) fn resized_source_for_stage(
    cache: &mut Cache,
    stage: usize,
    strengths: &[f32; COUNT],
    sub: SparseSubParams,
    running_rgb: Option<&[f32]>,
    rect: [u32; 4],
    edge: usize,
) -> Result<Arc<SourceRgb>> {
    // Hyq and Qyd share the 512px head rect with Qyg. A crop left by a
    // previous render must not change which source these models sample.
    let hd = StageId::from_index(stage)
        .filter(|id| id.supports_native_hd_roi())
        .and_then(|_| cache.native_hd_roi_inputs.get(&(rect, edge)));
    if let Some(full_rgb) = running_rgb {
        let full_w = cache.base.width as usize;
        if let (Some(hd_base), Some(base_rgb)) = (hd, cache.base_rgb_f32.as_deref()) {
            return Ok(Arc::new(compose_hd_running_roi(
                cache, stage, strengths, full_rgb, base_rgb, full_w, hd_base, rect, edge,
            )?));
        }
        return Ok(Arc::new(resize_roi_from_rgb(full_rgb, full_w, rect, edge)?));
    }
    let has_dep = has_active_earlier_dep(stage, strengths);
    if !has_dep {
        if let Some(hd) = hd {
            return Ok(hd.clone());
        }
        if let Some(cached) = cache.roi_inputs.get(&(rect, edge)) {
            return Ok(cached.clone());
        }
        let input = if let Some(base_rgb) = &cache.base_rgb_f32 {
            resize_roi_from_rgb(base_rgb, cache.base.width as usize, rect, edge)?
        } else {
            let len = (cache.base.width as usize).saturating_mul(cache.base.height as usize)
                .saturating_mul(3);
            resize_base_roi(cache, rect, edge, len.saturating_mul(4) <= DELTA_MEMORY_BYTES)?
        };
        let arc = Arc::new(input);
        cache.roi_inputs.insert((rect, edge), arc.clone());
        return Ok(arc);
    }

    // Streaming ordered cascade fallback for giant >20MP exports where full-frame f32 RGB
    // exceeds DELTA_MEMORY_BYTES. Applies every earlier stage in `EXEC_ORDER` (both Tiled
    // and Sparse ROI stages) row-by-row.
    let [l, t, r, b] = rect;
    let rw = (r - l) as usize;
    let rh = (b - t) as usize;
    let mut pixels = vec![0.0f32; edge * edge * 3];
    let mut out_idx = 0usize;
    for y in 0..edge {
        let fy = ((y as f64 + 0.5) * rh as f64 / edge as f64 - 0.5).clamp(0.0, (rh - 1) as f64);
        let iy = fy.floor() as u32;
        let row_y0 = t + iy;
        let row_y1 = (row_y0 + 2).min(b);
        let rows_rgb = stage_input_ordered(
            &cache.base,
            &mut cache.stages,
            &mut cache.skin_masks,
            strengths,
            sub,
            stage,
            [l, row_y0, r, row_y1],
        )?
        .pixels()
        .to_vec();
        let row_height = (row_y1 - row_y0) as usize;
        for x in 0..edge {
            let fx = (x as f64 + 0.5) * rw as f64 / edge as f64 - 0.5;
            for c in 0..3 {
                pixels[out_idx] = bilinear(fx, fy - iy as f64, rw, row_height, |px, py| {
                    rows_rgb[(py * rw + px) * 3 + c]
                });
                out_idx += 1;
            }
        }
    }
    let arc = Arc::new(SourceRgb::new(edge, edge, pixels)?);
    if !has_dep {
        cache.roi_inputs.insert((rect, edge), arc.clone());
    }
    Ok(arc)
}

/// Transfer upstream canonical deltas (plus super-resolved `Blemish` high-frequency residual when
/// active) onto a native full-resolution L1 crop so downstream HD ROI stages (e.g. `Qyg` 512px)
/// keep crisp pinpoint highlights while respecting earlier face-skin edits.
#[allow(clippy::too_many_arguments)]
fn compose_hd_running_roi(
    cache: &Cache,
    stage: usize,
    strengths: &[f32; COUNT],
    running_rgb: &[f32],
    base_rgb: &[f32],
    full_w: usize,
    hd_base: &SourceRgb,
    rect: [u32; 4],
    edge: usize,
) -> Result<SourceRgb> {
    let [l, t, r, b] = rect;
    let rw = (r - l) as usize;
    let rh = (b - t) as usize;
    anyhow::ensure!(
        rw > 0 && rh > 0 && hd_base.width() == edge && hd_base.height() == edge,
        "invalid HD running ROI geometry"
    );
    let mut pixels = hd_base.pixels().to_vec();
    let xs: Vec<(usize, usize, f32)> = (0..edge)
        .map(|x| {
            let fx = ((x as f64 + 0.5) * rw as f64 / edge as f64 - 0.5)
                .clamp(0.0, (rw - 1) as f64);
            let ix = fx.floor() as usize;
            (
                l as usize + ix,
                l as usize + (ix + 1).min(rw - 1),
                (fx - ix as f64) as f32,
            )
        })
        .collect();
    pixels.par_chunks_exact_mut(edge * 3).enumerate().for_each(|(y, row)| {
        let fy = ((y as f64 + 0.5) * rh as f64 / edge as f64 - 0.5)
            .clamp(0.0, (rh - 1) as f64);
        let iy = fy.floor() as usize;
        let ty = (fy - iy as f64) as f32;
        let y0 = (t as usize + iy) * full_w;
        let y1 = (t as usize + (iy + 1).min(rh - 1)) * full_w;
        for (x, &(x0, x1, tx)) in xs.iter().enumerate() {
            for c in 0..3 {
                let d_at = |p: usize| running_rgb[p * 3 + c] - base_rgb[p * 3 + c];
                let top = d_at(y0 + x0) * (1.0 - tx) + d_at(y0 + x1) * tx;
                let bot = d_at(y1 + x0) * (1.0 - tx) + d_at(y1 + x1) * tx;
                row[x * 3 + c] += top * (1.0 - ty) + bot * ty;
            }
        }
    });
    for earlier_hd in [StageId::Blemish, StageId::Quzhi] {
        if stage == earlier_hd.index() {
            break;
        }
        if let Some(hd_detail) =
            crate::retouch::gpu_compose::high_res_stage_detail(cache, earlier_hd, strengths)
        {
            crate::retouch::gpu_compose::add_hd_roi_hf_into_patch(
                &mut pixels,
                edge,
                rect,
                cache.origin,
                hd_detail,
            );
        }
    }
    for v in &mut pixels {
        *v = v.clamp(0.0, 1.0);
    }
    SourceRgb::new(edge, edge, pixels)
}

// Preserve each former path's rounding: resident base uses multiplication; streaming uses division.
fn resize_base_roi(cache: &Cache, rect: [u32; 4], edge: usize, resident: bool) -> Result<SourceRgb> {
    let [l, t, r, b] = rect;
    anyhow::ensure!(edge > 0 && r > l && b > t
        && r <= cache.base.width && b <= cache.base.height, "invalid base ROI");
    let (rw, rh) = ((r - l) as usize, (b - t) as usize);
    let width = cache.base.width as usize;
    let inv = 1.0f32 / 255.0;
    let xs: Vec<_> = (0..edge).map(|x| {
        let fx = ((x as f64 + 0.5) * rw as f64 / edge as f64 - 0.5)
            .clamp(0.0, (rw - 1) as f64);
        let ix = fx.floor() as usize;
        (l as usize + ix, l as usize + (ix + 1).min(rw - 1), (fx - ix as f64) as f32)
    }).collect();
    let mut pixels = vec![0.0; edge * edge * 3];
    pixels.par_chunks_exact_mut(edge * 3).enumerate().for_each(|(y, row)| {
        let fy = ((y as f64 + 0.5) * rh as f64 / edge as f64 - 0.5)
            .clamp(0.0, (rh - 1) as f64);
        let iy = fy.floor() as usize;
        let ty = (fy - iy as f64) as f32;
        let y0 = (t as usize + iy) * width;
        let y1 = (t as usize + (iy + 1).min(rh - 1)) * width;
        for (x, &(x0, x1, tx)) in xs.iter().enumerate() {
            for c in 0..3 {
                let sample = |p: usize| {
                    let value = cache.base.rgba[p * 4 + c] as f32;
                    if resident { value * inv } else { value / 255.0 }
                };
                let top = sample(y0 + x0) * (1.0 - tx) + sample(y0 + x1) * tx;
                let bottom = sample(y1 + x0) * (1.0 - tx) + sample(y1 + x1) * tx;
                row[x * 3 + c] = top * (1.0 - ty) + bottom * ty;
            }
        }
    });
    SourceRgb::new(edge, edge, pixels)
}

/// Build and cache an `edge x edge` ROI semantic mask + exact pixel allow-gate for `roi`.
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
    if let Some(access) = cache.features.as_ref().and_then(|context| context.prepare_access.as_ref()) {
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
    } else { None };
    let arc = match prepared {
        Some(mask) => mask,
        None => build_roi_mask_with_gate(context, roi, rect, edge, need_gate, &|| {
            if let Some(access) = &context.prepare_access { access.checkpoint()?; }
            Ok(())
        })?,
    };
    cache.roi_masks.insert(key, arc.clone());
    Ok(arc)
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
    anyhow::ensure!(r > l && b > t
        && r as u64 + context.origin[0] as u64 <= context.canvas.0 as u64
        && b as u64 + context.origin[1] as u64 <= context.canvas.1 as u64,
        "ROI mask lies outside its canvas");
    let rw = (r - l) as usize;
    let rh = (b - t) as usize;
    let origin = context.origin;

    let need_prot_dilation = matches!(roi.mode, MaskMode::StrictMole)
        || (roi.mode == MaskMode::Standard && (roi.semantic == 3 || roi.semantic == 2));
    let mut mask = Vec::with_capacity(edge * edge);
    let mut raw_skin = if need_prot_dilation {
        Vec::with_capacity(edge * edge)
    } else {
        Vec::new()
    };
    let mut raw_prot = if need_prot_dilation {
        Vec::with_capacity(edge * edge)
    } else {
        Vec::new()
    };
    let mut preserved = if roi.iris {
        Vec::with_capacity(edge * edge)
    } else {
        Vec::new()
    };
    let is_hair_halo = matches!(roi.mode, MaskMode::HairHalo | MaskMode::HairPersonHalo);
    let is_eye_sclera = roi.mode == MaskMode::EyeSclera;
    let mut face_excl_roi = if is_hair_halo {
        Vec::with_capacity(edge * edge)
    } else {
        Vec::new()
    };
    let mut clothes_excl_roi = if is_hair_halo {
        Vec::with_capacity(edge * edge)
    } else {
        Vec::new()
    };
    let mut other_person_roi = if is_hair_halo {
        Vec::with_capacity(edge * edge)
    } else {
        Vec::new()
    };
    let sample_started = std::time::Instant::now();
    if is_hair_halo {
        mask.resize(edge * edge, 0.0);
        face_excl_roi.resize(edge * edge, 0.0);
        clothes_excl_roi.resize(edge * edge, 0.0);
        other_person_roi.resize(edge * edge, 0.0);
        mask.par_chunks_exact_mut(edge)
            .zip(face_excl_roi.par_chunks_exact_mut(edge))
            .zip(clothes_excl_roi.par_chunks_exact_mut(edge))
            .zip(other_person_roi.par_chunks_exact_mut(edge))
            .enumerate()
            .try_for_each(|(y, (((hair, face), clothes), other))| -> Result<()> {
                checkpoint()?;
                let py = (t + origin[1]) as f64 + (y as f64 + 0.5) * rh as f64 / edge as f64 - 0.5;
                for x in 0..edge {
                    let px = (l + origin[0]) as f64 + (x as f64 + 0.5) * rw as f64 / edge as f64 - 0.5;
                    let values = hair_mask_channels(context, px, py, roi.slot);
                    hair[x] = values[0];
                    face[x] = values[1];
                    clothes[x] = values[2];
                    other[x] = values[3];
                }
                Ok(())
            })?;
    } else if need_prot_dilation {
        raw_skin.resize(edge * edge, 0.0);
        raw_prot.resize(edge * edge, 0.0);
        raw_skin.par_chunks_exact_mut(edge).zip(raw_prot.par_chunks_exact_mut(edge))
            .enumerate().try_for_each(|(y, (skin, prot))| -> Result<()> {
                checkpoint()?;
                let py = (t + origin[1]) as f64 + (y as f64 + 0.5) * rh as f64 / edge as f64 - 0.5;
                for x in 0..edge {
                    let px = (l + origin[0]) as f64 + (x as f64 + 0.5) * rw as f64 / edge as f64 - 0.5;
                    let point = context.semantic_point(px, py);
                    skin[x] = (point.mask(roi.slot, roi.semantic) * (1.0 - point.makeup_protection())).clamp(0.0, 1.0);
                    prot[x] = point.protection(roi.slot);
                }
                Ok(())
            })?;
    } else {
        mask.resize(edge * edge, 0.0);
        let fill_row = |y: usize, row: &mut [f32], mut preserve: Option<&mut [f32]>| -> Result<()> {
            checkpoint()?;
            let py = (t + origin[1]) as f64 + (y as f64 + 0.5) * rh as f64 / edge as f64 - 0.5;
            for (x, value) in row.iter_mut().enumerate() {
                let px = (l + origin[0]) as f64 + (x as f64 + 0.5) * rw as f64 / edge as f64 - 0.5;
                if is_eye_sclera {
                    let point = context.semantic_point(px, py);
                    let eye_w = point.mask(roi.slot, 15);
                    let iris = point.mask(roi.slot, 16);
                    let excl = point.mask(roi.slot, 3).max(point.mask(roi.slot, 5))
                        .max(point.mask(roi.slot, 6)).max(point.mask(roi.slot, 11));
                    let (gate, core) = super::rois::eye_sclera_and_iris_core(eye_w, iris, excl);
                    *value = gate;
                    if let Some(preserve) = preserve.as_deref_mut() { preserve[x] = core; }
                } else {
                    *value = context.allowed(px, py, roi);
                    if let Some(preserve) = preserve.as_deref_mut() {
                        preserve[x] = context.mask(px, py, roi.slot, 16);
                    }
                }
            }
            Ok(())
        };
        if roi.iris {
            preserved.resize(edge * edge, 0.0);
            mask.par_chunks_exact_mut(edge).zip(preserved.par_chunks_exact_mut(edge))
                .enumerate().try_for_each(|(y, (row, preserve))| fill_row(y, row, Some(preserve)))?;
        } else {
            mask.par_chunks_exact_mut(edge).enumerate()
                .try_for_each(|(y, row)| fill_row(y, row, None))?;
        }
    }
    checkpoint()?;
    cpu_phase_trace("mask_sample", roi, edge, sample_started);
    let morphology_started = std::time::Instant::now();
    let mask_grid = match roi.mode {
        MaskMode::StrictMole => {
            let prot_dil = dilate_blur_2d(&raw_prot, edge, 4, 2);
            let lm_prot = face_landmarks_in_roi(context, roi, rect, edge)
                .map(|lm| rasterize_strict_mole_landmark_protection(&lm, edge));
            let mut out = Vec::with_capacity(edge * edge);
            for i in 0..edge * edge {
                let p_seg = (prot_dil[i] * 1.50).clamp(0.0, 1.0);
                let p_lm = lm_prot.as_ref().map_or(0.0, |v| v[i]);
                let p = p_seg.max(p_lm);
                let v = (raw_skin[i] * (1.0 - p)).clamp(0.0, 1.0);
                out.push(if v < (1.0 / 255.0) { 0.0 } else { v });
            }
            out
        }
        MaskMode::Standard if need_prot_dilation => {
            let prot_dil = dilate_blur_2d(&raw_prot, edge, 3, 2);
            let mut out = Vec::with_capacity(edge * edge);
            for i in 0..edge * edge {
                let p = (prot_dil[i] * 1.35).clamp(0.0, 1.0);
                let v = (raw_skin[i] * (1.0 - p)).clamp(0.0, 1.0);
                out.push(if v < (1.0 / 255.0) { 0.0 } else { v });
            }
            out
        }
        MaskMode::TeethDilated => dilate_blur_2d(&mask, edge, 5, 4),
        MaskMode::HairDilated(rad) => dilate_blur_2d(&mask, edge, rad, 4),
        MaskMode::HairHalo => {
            // Aligned with `qsf.onnx` training contract (`masks/*` = solid white over hair + wide halo,
            // zero over face skin/features, clothes, and other persons; zero core-hollowing so stray roots
            // and crown loops remain active).
            let (outer_r, _erode_r) = hair_halo_radii(context, roi, rect, edge);
            let outer_seed: Vec<f32> = mask
                .iter()
                .map(|&h| if h >= 0.10 { (h / 0.40).clamp(0.0, 1.0) } else { 0.0 })
                .collect();
            let ((outer_halo, face_prot), (clothes_prot, other_prot)) = rayon::join(
                || rayon::join(
                    || dilate_blur_2d(&outer_seed, edge, outer_r, 4),
                    || dilate_blur_2d(&face_excl_roi, edge, (outer_r / 8).clamp(2, 5), 2),
                ),
                || rayon::join(
                    || dilate_blur_2d(&clothes_excl_roi, edge, (outer_r / 10).clamp(1, 3), 2),
                    || dilate_blur_2d(&other_person_roi, edge, (outer_r / 10).clamp(1, 3), 2),
                ),
            );

            let mut halo = Vec::with_capacity(edge * edge);
            for i in 0..edge * edge {
                let keep_face = if face_excl_roi[i] >= 0.75 {
                    0.0
                } else {
                    1.0 - (face_prot[i] * 1.25).clamp(0.0, 1.0)
                };
                let keep_clothes = if clothes_excl_roi[i] >= 0.75 {
                    0.0
                } else {
                    1.0 - (clothes_prot[i] * 1.25).clamp(0.0, 1.0)
                };
                let keep_other = if other_person_roi[i] >= 0.75 {
                    0.0
                } else {
                    1.0 - (other_prot[i] * 1.25).clamp(0.0, 1.0)
                };
                let v = (outer_halo[i].max(mask[i]) * keep_face * keep_clothes * keep_other)
                    .clamp(0.0, 1.0);
                halo.push(if v < (1.0 / 255.0) { 0.0 } else { v });
            }
            halo
        }
        MaskMode::HairPersonHalo => {
            // Person-surface stray hair (`retouchHairStrand`): covers hair halo overlapping shoulders,
            // neck, and upper clothes while strictly protecting face skin/eyes/brows/lips and other people.
            let (outer_r, _) = hair_halo_radii(context, roi, rect, edge);
            let person_r = (outer_r * 2 / 3).clamp(12, 64);
            let outer_seed: Vec<f32> = mask
                .iter()
                .map(|&h| if h >= 0.10 { (h / 0.40).clamp(0.0, 1.0) } else { 0.0 })
                .collect();
            let ((outer_halo, clothes_zone), (face_prot, other_prot)) = rayon::join(
                || rayon::join(
                    || dilate_blur_2d(&outer_seed, edge, person_r, 4),
                    || dilate_blur_2d(&clothes_excl_roi, edge, (person_r / 2).clamp(6, 28), 3),
                ),
                || rayon::join(
                    || dilate_blur_2d(&face_excl_roi, edge, (person_r / 8).clamp(2, 5), 2),
                    || dilate_blur_2d(&other_person_roi, edge, (person_r / 8).clamp(1, 3), 2),
                ),
            );

            let mut halo = Vec::with_capacity(edge * edge);
            for i in 0..edge * edge {
                let keep_face = if face_excl_roi[i] >= 0.75 {
                    0.0
                } else {
                    1.0 - (face_prot[i] * 1.25).clamp(0.0, 1.0)
                };
                let keep_other = if other_person_roi[i] >= 0.75 {
                    0.0
                } else {
                    1.0 - (other_prot[i] * 1.25).clamp(0.0, 1.0)
                };
                let person_gate = clothes_zone[i].clamp(0.15, 1.0);
                let v = (outer_halo[i].max(mask[i]) * person_gate * keep_face * keep_other)
                    .clamp(0.0, 1.0);
                halo.push(if v < (1.0 / 255.0) { 0.0 } else { v });
            }
            halo
        }
        MaskMode::Standard
        | MaskMode::IncludeLips
        | MaskMode::UpperEyelidOnly
        | MaskMode::EyeSclera => mask,
    };
    checkpoint()?;
    context.check_projection()?;
    let any_nonzero = mask_grid.iter().any(|&m| m > 0.0);
    let use_grid_gate = need_prot_dilation
        || matches!(
            roi.mode,
            MaskMode::TeethDilated
                | MaskMode::HairDilated(_)
                | MaskMode::HairHalo
                | MaskMode::HairPersonHalo
                | MaskMode::UpperEyelidOnly
                | MaskMode::EyeSclera
        );
    cpu_phase_trace("mask_morphology", roi, edge, morphology_started);
    let gate_started = std::time::Instant::now();
    let gate_roi = if need_gate && any_nonzero {
        let mut gate_roi = vec![0u8; rw * rh];
        let edge_f = edge as f64;
        let rw_f = rw as f64;
        let rh_f = rh as f64;
        if use_grid_gate {
            let xs: Vec<(usize, usize, f32)> = (0..rw).map(|lx| {
                let fx = ((lx as f64 + 0.5) * edge_f / rw_f - 0.5).clamp(0.0, (edge - 1) as f64);
                let ix = fx.floor() as usize;
                (ix, (ix + 1).min(edge - 1), (fx - ix as f64) as f32)
            }).collect();
            gate_roi.par_chunks_exact_mut(rw).enumerate().try_for_each(|(ly, row)| -> Result<()> {
                checkpoint()?;
                let fy = ((ly as f64 + 0.5) * edge_f / rh_f - 0.5).clamp(0.0, (edge - 1) as f64);
                let iy = fy.floor() as usize;
                let ty = (fy - iy as f64) as f32;
                let row0 = &mask_grid[iy * edge..][..edge];
                let row1 = &mask_grid[(iy + 1).min(edge - 1) * edge..][..edge];
                for (gate, &(x0, x1, tx)) in row.iter_mut().zip(&xs) {
                    let top = row0[x0] * (1.0 - tx) + row0[x1] * tx;
                    let bottom = row1[x0] * (1.0 - tx) + row1[x1] * tx;
                    *gate = u8::from(top * (1.0 - ty) + bottom * ty > 0.0);
                }
                Ok(())
            })?;
        } else {
            gate_roi.par_chunks_exact_mut(rw).enumerate().try_for_each(|(ly, row)| -> Result<()> {
                checkpoint()?;
                let gy = (t + ly as u32 + origin[1]) as f64;
                for (lx, gate) in row.iter_mut().enumerate() {
                    let gx = (l + lx as u32 + origin[0]) as f64;
                    *gate = u8::from(context.allowed(gx, gy, roi) > 0.0);
                }
                Ok(())
            })?;
        }
        gate_roi
    } else {
        Vec::new()
    };
    cpu_phase_trace("mask_gate", roi, edge, gate_started);
    let mask_512 = SourceMask::new(edge, edge, mask_grid)?;
    let preserved_512 = if roi.iris {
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

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::tests::{analysis, synthetic_cache};

    #[test]
    fn parallel_standard_and_eye_masks_match_scalar_projection_bits() -> Result<()> {
        let mut a = (*analysis(37, 53)).clone();
        a.local_tone_bank = Some((0..37 * 53 * 68).map(|i| ((i * 47 + i / 68 * 11) % 256) as u8).collect());
        for lens in [0.0, 35.0] {
            let mut params = AdjustParams::default();
            params.distortion = lens;
            params.crop.flip_h = lens != 0.0;
            let context = Context::new(Arc::new(a.clone()), &params, (83, 97))?;
            for (mode, semantic, iris) in [(MaskMode::Standard, 4, false),
                (MaskMode::Standard, 13, false), (MaskMode::Standard, 15, true),
                (MaskMode::EyeSclera, 15, true)] {
                let rect = [3, 7, 79, 91];
                let roi = Roi { rect, slot: 0, semantic, iris, mode };
                let edge = 31;
                let actual = build_roi_mask_with_gate(&context, roi, rect, edge, false, &|| Ok(()))?;
                for y in 0..edge {
                    for x in 0..edge {
                        let px = 3.0 + (x as f64 + 0.5) * 76.0 / edge as f64 - 0.5;
                        let py = 7.0 + (y as f64 + 0.5) * 84.0 / edge as f64 - 0.5;
                        let m = |s| context.mask(px, py, 0, s);
                        let (expected, core) = if mode == MaskMode::EyeSclera {
                            super::super::rois::eye_sclera_and_iris_core(m(15), m(16),
                                m(3).max(m(5)).max(m(6)).max(m(11)))
                        } else {
                            let v = if iris && m(16) > 0.0 { 0.0 } else if semantic == 4 {
                                (m(4) * (1.0 - (m(12) * 1.25).clamp(0.0, 1.0))).clamp(0.0, 1.0)
                            } else { m(semantic) };
                            (v, m(16))
                        };
                        assert_eq!(actual.mask_512.pixels()[y * edge + x].to_bits(), expected.to_bits());
                        if iris {
                            assert_eq!(actual.preserved_512.as_ref().unwrap().pixels()[y * edge + x].to_bits(), core.to_bits());
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn direct_roi_preserves_resident_and_streaming_rounding_and_reuses_material() -> Result<()> {
        let context = Context::new(analysis(96, 128), &AdjustParams::default(), (96, 128))?;
        let mut cache = synthetic_cache(96, 128, context, [0, 0, 0, 255]);
        for (i, pixel) in cache.base.rgba.chunks_exact_mut(4).enumerate() {
            pixel.copy_from_slice(&[(i % 256) as u8, ((i * 47) % 256) as u8,
                ((i * 71 + 19) % 256) as u8, ((i * 13) % 256) as u8]);
        }
        let rects = [[0, 0, 96, 128], [3, 7, 81, 100], [95, 127, 96, 128], [7, 9, 8, 87]];
        for resident in [false, true] {
            let rgb: Vec<f32> = cache.base.rgba.chunks_exact(4).flat_map(|p| {
                p[..3].iter().map(|&v| if resident { v as f32 * (1.0f32 / 255.0) } else { v as f32 / 255.0 })
            }).collect();
            for rect in rects {
                for edge in [1, 17, 256, 512] {
                    let actual = resize_base_roi(&cache, rect, edge, resident)?;
                    let expected = resize_roi_from_rgb(&rgb, 96, rect, edge)?;
                    assert!(actual.pixels().iter().zip(expected.pixels()).all(|(a, b)| a.to_bits() == b.to_bits()),
                        "resident={resident} rect={rect:?} edge={edge}");
                }
            }
        }
        let strengths = [0.0; COUNT];
        let first = resized_source_for_stage(&mut cache, StageId::Flw.index(), &strengths,
            SparseSubParams::default(), None, rects[1], 256)?;
        let second = resized_source_for_stage(&mut cache, StageId::Flw.index(), &strengths,
            SparseSubParams::default(), None, rects[1], 256)?;
        assert!(Arc::ptr_eq(&first, &second));
        assert!(cache.base_rgb_f32.is_none());
        Ok(())
    }

    #[test]
    fn shared_hair_channels_match_scalar_semantics_with_crop_flip_warp_and_leg_stretch() -> Result<()> {
        let mut a = (*analysis(37, 53)).clone();
        a.source_width = 370;
        a.source_height = 530;
        a.local_tone_bank = Some((0..37 * 53 * 68).map(|i| ((i * 47 + i / 68 * 11) % 256) as u8).collect());
        for turn in 0..4 {
            for flip in [false, true] {
                let mut params = AdjustParams::default();
                params.crop.quarter_turns = turn;
                params.crop.flip_h = flip;
                for warp in [false, true] {
                    params.face_slim = if warp { 50.0 } else { 0.0 };
                    params.distortion = if warp { 25.0 } else { 0.0 };
                    params.keystone_v = if warp { -17.0 } else { 0.0 };
                    let context = Context::new(Arc::new(a.clone()), &params, (83, 97))?;
                    for slot in 0..4 {
                        for y in [-3.5, 0.0, 0.25, 18.7, 55.125, 97.5] {
                            for x in [-4.0, 0.0, 0.125, 29.333, 68.75, 84.0] {
                                let got = hair_mask_channels(&context, x, y, slot);
                                let face = [3, 12, 6, 7, 8, 9, 10, 14, 15, 16].into_iter()
                                    .map(|s| context.mask(x, y, slot, s)).reduce(f32::max).unwrap();
                                let other = (0..4).filter(|&s| s != slot)
                                    .map(|s| context.mask(x, y, s, 0)).fold(0.0f32, f32::max);
                                let expected = [context.mask(x, y, slot, 5), face,
                                    context.mask(x, y, slot, 1), other];
                                assert_eq!(got.map(f32::to_bits), expected.map(f32::to_bits),
                                    "turn={turn} flip={flip} warp={warp} slot={slot} x={x} y={y}");
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn parallel_grid_and_exact_pixel_gates_match_scalar_reference_in_regions() -> Result<()> {
        let mut a = (*analysis(48, 64)).clone();
        let bank = a.local_tone_bank.as_mut().unwrap();
        for y in 8..60 {
            for x in 4..46 {
                bank[(y * 48 + x) * 68 + 5] = 230;
                if (20..28).contains(&x) && (32..38).contains(&y) {
                    bank[(y * 48 + x) * 68 + 9] = 255;
                }
            }
        }
        let context = Context::new(Arc::new(a), &AdjustParams::default(), (96, 128))?;
        let mut cache = synthetic_cache(63, 79, context, [128, 128, 128, 255]);
        cache.features.as_mut().unwrap().origin = [11, 17];
        for (mode, semantic, iris) in [
            (MaskMode::HairHalo, 5, false), (MaskMode::HairPersonHalo, 5, false),
            (MaskMode::HairDilated(3), 5, false), (MaskMode::TeethDilated, 9, false),
            (MaskMode::StrictMole, 3, false), (MaskMode::EyeSclera, 15, true),
            (MaskMode::UpperEyelidOnly, 3, false), (MaskMode::Standard, 4, false),
        ] {
            let rect = [2, 3, 61, 76];
            let roi = Roi { rect: [13, 20, 72, 93], slot: 0, semantic, iris, mode };
            let cached = roi_mask_cached_with_gate(&mut cache, roi, rect, 32, true)?;
            let context = cache.features.as_ref().unwrap();
            let grid_gate = mode != MaskMode::Standard;
            if !cached.any_nonzero { assert!(cached.gate_roi.is_empty()); continue; }
            for y in 0..73usize {
                for x in 0..59usize {
                    let expected = if grid_gate {
                        let fx = (x as f64 + 0.5) * 32.0 / 59.0 - 0.5;
                        let fy = (y as f64 + 0.5) * 32.0 / 73.0 - 0.5;
                        bilinear(fx, fy, 32, 32, |px, py| cached.mask_512.pixels()[py * 32 + px]) > 0.0
                    } else {
                        context.allowed((13 + x) as f64, (20 + y) as f64, roi) > 0.0
                    };
                    assert_eq!(cached.gate_roi[y * 59 + x], u8::from(expected), "{mode:?}: {x},{y}");
                }
            }
        }
        Ok(())
    }
}
