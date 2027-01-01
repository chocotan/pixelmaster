use super::*;
use crate::execution::{ModelOutputRequest, ModelRgbInput, RequestCancellation};
use crate::retouch::features::mask_cache::{resized_source_for_stage, roi_mask_cached_with_gate};
use crate::retouch::refiners::refine_stage_delta;

/// Source-correlated erased micro-pore luminance recovery: restores only fine skin pores
/// actually present in `rgb` and smoothed away by the blemish model (`-hp(delta)` aligned with
/// `hp(rgb)`), while suppressing blemish/acne spikes and strictly capping anti-repair back-fill
/// so shallow acne/spot removals are preserved.
fn compute_high_freq_rgb(rgb: &[f32], delta: &[f32], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let mut d_lum = vec![0.0f32; n];
    let mut s_lum = vec![0.0f32; n];
    d_lum
        .par_chunks_exact_mut(w)
        .zip(s_lum.par_chunks_exact_mut(w))
        .enumerate()
        .for_each(|(y, (d_row, s_row))| {
            let base = y * w * 3;
            for x in 0..w {
                let s = base + x * 3;
                d_row[x] = 0.299 * delta[s] + 0.587 * delta[s + 1] + 0.114 * delta[s + 2];
                s_row[x] = 0.299 * rgb[s] + 0.587 * rgb[s + 1] + 0.114 * rgb[s + 2];
            }
        });
    // Separable Gaussian sigma = 1.6 (radius 4): separates low-freq blemish patch fill
    // from high-freq 1-3px skin pore texture erased by the network.
    const K_COARSE: [f32; 9] = [
        0.0120, 0.0401, 0.1039, 0.2078, 0.2724, 0.2078, 0.1039, 0.0401, 0.0120,
    ];
    let mut tmp_d = vec![0.0f32; n];
    let mut tmp_s = vec![0.0f32; n];
    tmp_d
        .par_chunks_exact_mut(w)
        .zip(tmp_s.par_chunks_exact_mut(w))
        .enumerate()
        .for_each(|(y, (td_row, ts_row))| {
            let d_src = &d_lum[y * w..(y + 1) * w];
            let s_src = &s_lum[y * w..(y + 1) * w];
            for x in 0..w {
                let mut ad = 0.0f32;
                let mut asrc = 0.0f32;
                for (ki, &kw) in K_COARSE.iter().enumerate() {
                    let sx = (x as isize + ki as isize - 4).clamp(0, w as isize - 1) as usize;
                    ad += d_src[sx] * kw;
                    asrc += s_src[sx] * kw;
                }
                td_row[x] = ad;
                ts_row[x] = asrc;
            }
        });
    let mut hf = vec![0.0f32; n * 3];
    hf.par_chunks_exact_mut(w * 3).enumerate().for_each(|(y, out_row)| {
        let dl_row = &d_lum[y * w..(y + 1) * w];
        let sl_row = &s_lum[y * w..(y + 1) * w];
        let mut sy_rows = [0usize; 9];
        for ki in 0..9 {
            sy_rows[ki] = ((y as isize + ki as isize - 4).clamp(0, h as isize - 1) as usize) * w;
        }
        for x in 0..w {
            let mut coarse_d = 0.0f32;
            let mut coarse_s = 0.0f32;
            for ki in 0..9 {
                let idx = sy_rows[ki] + x;
                coarse_d += tmp_d[idx] * K_COARSE[ki];
                coarse_s += tmp_s[idx] * K_COARSE[ki];
            }
            let dl = dl_row[x];
            let src_hp = sl_row[x] - coarse_s;
            // High-frequency detail lost during repair: hp(orig) - hp(orig + delta) = -hp(delta).
            let raw_pore = -(dl - coarse_d);
            // Require sign correlation with real source micro-texture; reject model ringing/artifacts
            // and never restore more amplitude than existed in source high-pass.
            if raw_pore * src_hp <= 0.0 {
                continue;
            }
            let mut pore = raw_pore.signum() * raw_pore.abs().min(src_hp.abs());
            // Keep genuine dark/bright blemish removals suppressed.
            if dl > 0.025 && pore < 0.0 {
                pore *= (-(dl - 0.025) * 28.0).exp();
            } else if dl < -0.025 && pore > 0.0 {
                pore *= ((dl + 0.025) * 20.0).exp();
            }
            // Compensate composite 0.45 weight with smooth soft clamp (~12/255 effective micro-pore).
            let scaled = pore * 2.42;
            let mut clamped = scaled / (1.0 + (scaled.abs() / 0.107));
            // Never cancel an isolated shallow acne/spot lift: when `clamped` opposes `dl`, cap
            // effective post-composite amplitude (`0.45 * |clamped|`) to <= 0.25..0.35 * |dl|.
            if dl * clamped < 0.0 {
                let dl_abs = dl.abs();
                let isolated = coarse_d.abs() < dl_abs * 0.45;
                let max_cancel_frac = if isolated { 0.25 } else { 0.35 };
                let max_clamped = (max_cancel_frac / 0.45) * dl_abs;
                if clamped.abs() > max_clamped {
                    clamped = clamped.signum() * max_clamped;
                }
            }
            let p = x * 3;
            out_row[p] = clamped;
            out_row[p + 1] = clamped;
            out_row[p + 2] = clamped;
        }
    });
    hf
}

fn flip_rgb_h(src: &SourceRgb) -> Result<SourceRgb> {
    let (w, h) = (src.width(), src.height());
    let px = src.pixels();
    let mut out = vec![0.0f32; px.len()];
    for y in 0..h {
        let row = y * w * 3;
        for x in 0..w {
            let s = row + (w - 1 - x) * 3;
            let d = row + x * 3;
            out[d] = px[s];
            out[d + 1] = px[s + 1];
            out[d + 2] = px[s + 2];
        }
    }
    SourceRgb::new(w, h, out)
}

fn flip_mask_h(src: &pm_ai::retouch_endpoint::SourceMask) -> Result<pm_ai::retouch_endpoint::SourceMask> {
    let (w, h) = (src.width(), src.height());
    let px = src.pixels();
    let mut out = vec![0.0f32; px.len()];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            out[row + x] = px[row + (w - 1 - x)];
        }
    }
    pm_ai::retouch_endpoint::SourceMask::new(w, h, out)
}

fn rotate_rgb_bilinear(src: &SourceRgb, cos_a: f32, sin_a: f32) -> Result<SourceRgb> {
    let (w, h) = (src.width(), src.height());
    let px = src.pixels();
    let cx = (w as f32 - 1.0) * 0.5;
    let cy = (h as f32 - 1.0) * 0.5;
    let max_x = (w - 1) as f32;
    let max_y = (h - 1) as f32;
    let mut out = vec![0.0f32; px.len()];
    for y in 0..h {
        let dy = y as f32 - cy;
        let row = y * w * 3;
        for x in 0..w {
            let dx = x as f32 - cx;
            // Inverse rotate output -> input: R(+angle) when forward is R(-angle)
            let sx = (cx + dx * cos_a - dy * sin_a).clamp(0.0, max_x);
            let sy = (cy + dx * sin_a + dy * cos_a).clamp(0.0, max_y);
            let x0 = sx.floor() as usize;
            let y0 = sy.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let tx = sx - x0 as f32;
            let ty = sy - y0 as f32;
            let i00 = (y0 * w + x0) * 3;
            let i10 = (y0 * w + x1) * 3;
            let i01 = (y1 * w + x0) * 3;
            let i11 = (y1 * w + x1) * 3;
            let d = row + x * 3;
            for c in 0..3 {
                let top = px[i00 + c] * (1.0 - tx) + px[i10 + c] * tx;
                let bot = px[i01 + c] * (1.0 - tx) + px[i11 + c] * tx;
                out[d + c] = top * (1.0 - ty) + bot * ty;
            }
        }
    }
    SourceRgb::new(w, h, out)
}

fn rotate_mask_bilinear(
    src: &pm_ai::retouch_endpoint::SourceMask,
    cos_a: f32,
    sin_a: f32,
) -> Result<pm_ai::retouch_endpoint::SourceMask> {
    let (w, h) = (src.width(), src.height());
    let px = src.pixels();
    let cx = (w as f32 - 1.0) * 0.5;
    let cy = (h as f32 - 1.0) * 0.5;
    let mut out = vec![0.0f32; px.len()];
    for y in 0..h {
        let dy = y as f32 - cy;
        let row = y * w;
        for x in 0..w {
            let dx = x as f32 - cx;
            let sx = cx + dx * cos_a - dy * sin_a;
            let sy = cy + dx * sin_a + dy * cos_a;
            if sx < 0.0 || sy < 0.0 || sx > (w - 1) as f32 || sy > (h - 1) as f32 {
                continue;
            }
            let x0 = sx.floor() as usize;
            let y0 = sy.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let tx = sx - x0 as f32;
            let ty = sy - y0 as f32;
            let top = px[y0 * w + x0] * (1.0 - tx) + px[y0 * w + x1] * tx;
            let bot = px[y1 * w + x0] * (1.0 - tx) + px[y1 * w + x1] * tx;
            out[row + x] = top * (1.0 - ty) + bot * ty;
        }
    }
    pm_ai::retouch_endpoint::SourceMask::new(w, h, out)
}

fn rotate_delta_bilinear(src: &[f32], edge: usize, cos_a: f32, sin_a: f32) -> Vec<f32> {
    let cx = (edge as f32 - 1.0) * 0.5;
    let cy = cx;
    let max_i = (edge - 1) as f32;
    let mut out = vec![0.0f32; src.len()];
    for y in 0..edge {
        let dy = y as f32 - cy;
        let row = y * edge * 3;
        for x in 0..edge {
            let dx = x as f32 - cx;
            let sx = cx + dx * cos_a - dy * sin_a;
            let sy = cy + dx * sin_a + dy * cos_a;
            if sx < 0.0 || sy < 0.0 || sx > max_i || sy > max_i {
                continue;
            }
            let x0 = sx.floor() as usize;
            let y0 = sy.floor() as usize;
            let x1 = (x0 + 1).min(edge - 1);
            let y1 = (y0 + 1).min(edge - 1);
            let tx = sx - x0 as f32;
            let ty = sy - y0 as f32;
            let i00 = (y0 * edge + x0) * 3;
            let i10 = (y0 * edge + x1) * 3;
            let i01 = (y1 * edge + x0) * 3;
            let i11 = (y1 * edge + x1) * 3;
            let d = row + x * 3;
            for c in 0..3 {
                let top = src[i00 + c] * (1.0 - tx) + src[i10 + c] * tx;
                let bot = src[i01 + c] * (1.0 - tx) + src[i11 + c] * tx;
                out[d + c] = top * (1.0 - ty) + bot * ty;
            }
        }
    }
    out
}

fn flip_delta_h_inplace(delta: &mut [f32], edge: usize) {
    for y in 0..edge {
        let row = y * edge * 3;
        for x in 0..edge / 2 {
            let a = row + x * 3;
            let b = row + (edge - 1 - x) * 3;
            for c in 0..3 {
                delta.swap(a + c, b + c);
            }
        }
    }
}

const MAX_ROI_INFER_BATCH: usize = 4;

struct PendingBatchRoi {
    roi_idx: usize,
    roi: Roi,
    rect: [u32; 4],
    input: Arc<SourceRgb>,
    jw_input_mask: Option<pm_ai::retouch_endpoint::SourceMask>,
    mask_ref: Arc<CachedRoiMask>,
}

// A duplicate pose can take the person probability while the face owns the neck.
// Recover only clipped neck interiors for inference. Blending retains the original mask.
fn jw_neck_input(
    context: &Context,
    slot: usize,
    [l, t, r, b]: [u32; 4],
    mask: &pm_ai::retouch_endpoint::SourceMask,
) -> Result<Option<pm_ai::retouch_endpoint::SourceMask>> {
    use pm_ai::body_parser::LocalToneSemantic as Sem;
    let subjects = &context.analysis.context;
    if subjects.faces.len() != 1 || subjects.poses.len() <= 1 || context.slot_faces[slot] < 0 {
        return Ok(None);
    }
    let (w, h) = (mask.width(), mask.height());
    let sx = (r - l) as f64 / w as f64;
    let sy = (b - t) as f64 / h as f64;
    let mut pixels = mask.pixels().to_vec();
    for (i, neck) in pixels.iter_mut().enumerate() {
        if *neck <= 0.5 || *neck >= 1.0 {
            continue;
        }
        let x = (l + context.origin[0]) as f64 + ((i % w) as f64 + 0.5) * sx - 0.5;
        let y = (t + context.origin[1]) as f64 + ((i / w) as f64 + 0.5) * sy - 0.5;
        let point = context.semantic_point(x, y);
        let at = |s, channel: Sem| point.mask(s, channel as usize);
        let owner = at(slot, Sem::WholePerson);
        if owner - *neck > 1.0 / 255.0 || at(slot, Sem::Clothes).max(at(slot, Sem::Hair)) >= 0.02 {
            continue;
        }
        let mut person = owner;
        for s in 0..context.slot_count() {
            if s == slot || context.slot_faces[s] >= 0 {
                continue;
            }
            if at(s, Sem::AllSkin).max(at(s, Sem::Clothes)).max(at(s, Sem::Hair)) >= 0.5 {
                person = owner;
                break;
            }
            person = person.max(at(s, Sem::WholePerson));
        }
        if person > owner {
            *neck = person;
        }
    }
    Ok(Some(pm_ai::retouch_endpoint::SourceMask::new(w, h, pixels)?))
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
    let wocan_512 = if stage_id == StageId::FaceBlemish {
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
        if stage_id == StageId::FaceMole {
            use crate::retouch::guards::anatomy::{face_landmarks_in_roi, preserve_mole_contours};
            if let Some(lm) = face_landmarks_in_roi(context, roi, rect, edge) {
                preserve_mole_contours(&lm, input.pixels(), &mut delta_512, edge, rect);
            }
            qyg_hd_glint::cap_quzhi_canonical_overshoot(input.pixels(), &mut delta_512, edge);
        }
        if stage_id == StageId::MakeupRemoval {
            context.protect_makeup_removal(roi.slot, rect, edge, &mut delta_512);
        }
        if stage_id == StageId::StretchMarks {
            super::super::stretch_marks::protect_cast_shadows(
                input.pixels(), cached_mask.mask_512.pixels(), &mut delta_512, edge,
            );
        }
        if stage_id == StageId::TattooRemove {
            context.protect_tattoo(roi.slot, rect, cached_mask.mask_512.pixels(), &mut delta_512, edge);
        }
        if stage_id == StageId::HairGloss {
            super::super::hair_gloss::restore_luma(&mut delta_512);
        }
        if stage_id == StageId::HairPart {
            context.protect_hair_part(roi, rect, edge, &mut delta_512);
        }
        if matches!(stage_id, StageId::HairColPos | StageId::HairColNeg) {
            context.protect_hair_color(roi, rect, edge, &mut delta_512);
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
    let refs: Vec<MaskedInput<'_>> = items
        .iter()
        .map(|it| {
            (
                it.input.as_ref(),
                it.jw_input_mask.as_ref().unwrap_or(&it.mask_ref.mask_512),
                it.mask_ref.preserved_512.as_ref().filter(|_| stage_id != StageId::ClavicleEnhance),
            )
        })
        .collect();
    let prepare_started = Instant::now();
    let ort_before = m.inference_ms();
    let raw_batch = if let Some(services) = outputs.filter(|services| {
        matches!(stage_id, StageId::HairFlyaway | StageId::HairStrand)
            && services.model.preset_key == stage_id.spec().preset.key()
            && services.model.actual_model_sha256 != [0; 32]
    }) {
        let current_stamp = pm_cache::FileStamp::from_path(m.model_path()).with_context(|| {
            format!(
                "pinned retouch model unavailable before inference: {}",
                m.model_path().display()
            )
        })?;
        let current_ext = crate::cache_hub::external_weights_candidate(m.model_path())
            .as_deref()
            .map(pm_cache::FileStamp::from_path)
            .transpose()
            .with_context(|| {
                format!(
                    "pinned retouch external weights unavailable before inference: {}",
                    m.model_path().display()
                )
            })?
            .map(|s| s.digest());
        anyhow::ensure!(
            current_stamp.digest() == services.model.actual_model_sha256
                && current_ext == services.model.external_weights_sha256,
            "pinned retouch model changed before inference"
        );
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
                let deltas = upright_batch_deltas(m, &refs, edge, context.crop_orientation);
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
        uncached = if matches!(
            stage_id,
            StageId::EyeRedness | StageId::EyeWhiten | StageId::FootVeins | StageId::FaceSkinUnify
                | StageId::HandVeins
                | StageId::BodyNeutralGray
                | StageId::HandNeutral
                | StageId::ArmpitFold
                | StageId::ClavicleEnhance
                | StageId::BeardStubble | StageId::BeardShadow
                | StageId::FaceMole
                | StageId::BodyBlemish
                | StageId::StretchMarks
                | StageId::TattooRemove
                | StageId::MakeupRemoval
                | StageId::Plump
                | StageId::HairPart
                | StageId::HairColPos | StageId::HairColNeg
                | StageId::HairGray
                | StageId::HairGloss
                | StageId::HairFlyaway | StageId::HairStrand
        ) {
            let ctx = cache.features.as_ref().context("missing upright ROI geometry")?;
            upright_batch_deltas(m, &refs, edge, ctx.crop_orientation)?
        } else {
            ordinary_batch_deltas(m, &refs)?
        };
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
        let mut delta = raw.to_vec();
        if stage_id == StageId::HandVeins {
            let ctx = cache.features.as_ref().context("missing hand geometry")?;
            ctx.protect_hand_veins(item.roi.slot, item.rect, edge, &mut delta, &|| cancel.check())?;
        }
        if stage_id == StageId::HandNeutral {
            let ctx = cache.features.as_ref().context("missing hand neutral geometry")?;
            ctx.protect_hand_neutral(item.roi.slot, item.rect, edge, &mut delta, &|| cancel.check())?;
        }
        if stage_id == StageId::BodyNeutralGray {
            let ctx = cache.features.as_ref().context("missing body neutral geometry")?;
            ctx.protect_body_neutral_cuffs(item.roi.slot, item.rect, edge, &mut delta, &|| cancel.check())?;
        }
        if stage_id == StageId::ArmpitFold {
            let ctx = cache.features.as_ref().context("missing armpit geometry")?;
            ctx.protect_armpit(item.roi, item.rect, edge, &mut delta, &|| cancel.check())?;
        }
        if stage_id == StageId::FaceSkinUnify {
            let ctx = cache.features.as_ref().context("missing face unification geometry")?;
            ctx.feather_unify_hands(item.roi.slot, item.rect, edge, &mut delta, &|| cancel.check())?;
        }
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

type MaskedInput<'a> = (&'a SourceRgb, &'a SourceMask, Option<&'a SourceMask>);

/// Pixel permutation from upright model coordinates to an already cropped
/// square ROI. Undo quarter turns and mirrors for inference only. Straightening,
/// lens geometry and the cached protection masks stay in canvas coordinates.
struct UprightRoi {
    edge: usize,
    canvas: Vec<usize>,
}

impl UprightRoi {
    fn new(edge: usize, (turns, flip_h, flip_v): (u8, bool, bool)) -> Result<Self> {
        anyhow::ensure!(edge > 0, "empty portrait ROI");
        let last = edge - 1;
        let canvas = (0..edge * edge)
            .map(|i| {
                let (x, y) = (i % edge, i / edge);
                let (x, y) = match turns {
                    1 => (last - y, x),
                    2 => (last - x, last - y),
                    3 => (y, last - x),
                    _ => (x, y),
                };
                let x = if flip_h { last - x } else { x };
                let y = if flip_v { last - y } else { y };
                y * edge + x
            })
            .collect();
        Ok(Self { edge, canvas })
    }

    fn input(&self, (rgb, skin, preserved): MaskedInput<'_>) -> Result<(SourceRgb, SourceMask, Option<SourceMask>)> {
        let edge = self.edge;
        let square = |m: &SourceMask| m.width() == edge && m.height() == edge;
        anyhow::ensure!(
            rgb.width() == edge && rgb.height() == edge && square(skin) && preserved.is_none_or(square),
            "portrait inference requires square, aligned RGB and masks"
        );
        let mask = |m: &SourceMask| {
            SourceMask::new(edge, edge, self.canvas.iter().map(|&i| m.pixels()[i]).collect())
        };
        let mut pixels = Vec::with_capacity(rgb.pixels().len());
        for &i in &self.canvas {
            pixels.extend_from_slice(&rgb.pixels()[3 * i..3 * i + 3]);
        }
        Ok((SourceRgb::new(edge, edge, pixels)?, mask(skin)?, preserved.map(mask).transpose()?))
    }

    fn to_canvas(&self, triples: &[f32]) -> Vec<f32> {
        let mut output = vec![0.0; triples.len()];
        for (&i, rgb) in self.canvas.iter().zip(triples.chunks_exact(3)) {
            output[3 * i..3 * i + 3].copy_from_slice(rgb);
        }
        output
    }
}

/// Keep portrait crops in source orientation during inference. Return each
/// delta to the same canvas as its protection mask.
fn upright_batch_deltas(
    model: &mut RetouchEndpointModel,
    items: &[MaskedInput<'_>],
    edge: usize,
    orientation: (u8, bool, bool),
) -> Result<Vec<Arc<[f32]>>> {
    if orientation == (0, false, false) {
        return ordinary_batch_deltas(model, items);
    }
    let upright = UprightRoi::new(edge, orientation)?;
    let inputs = items.iter().map(|&item| upright.input(item)).collect::<Result<Vec<_>>>()?;
    let refs: Vec<_> = inputs
        .iter()
        .map(|(rgb, m, p)| (rgb, m, p.as_ref()))
        .collect();
    let mut deltas = ordinary_batch_deltas(model, &refs)?;
    for raw in &mut deltas {
        *raw = upright.to_canvas(raw).into();
    }
    Ok(deltas)
}

fn blemish_prediction(
    model: &mut RetouchEndpointModel,
    (rgb, skin, preserved): MaskedInput<'_>,
    edge: usize,
    orientation: (u8, bool, bool),
) -> Result<pm_ai::retouch_endpoint::PreparedMultiHead6Ch> {
    if orientation == (0, false, false) {
        return model.prepare_multihead_6ch(rgb, skin, preserved);
    }
    let upright = UprightRoi::new(edge, orientation)?;
    let (rgb, skin, preserved) = upright.input((rgb, skin, preserved))?;
    let mut result = model.prepare_multihead_6ch(&rgb, &skin, preserved.as_ref())?;
    result.repair_rgb = upright.to_canvas(&result.repair_rgb);
    result.tri_masks = upright.to_canvas(&result.tri_masks);
    Ok(result)
}

fn ordinary_batch_deltas(
    model: &mut RetouchEndpointModel,
    items: &[MaskedInput<'_>],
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
        // Only the chest model sees the cutout. Its residual must be measured
        // against the same blacked-out input without mutating the shared crop.
        let input = if stage_id == StageId::ClavicleEnhance {
            let cutout = cached_mask.preserved_512.as_ref().context("missing clavicle cutout")?;
            let mut pixels = input.pixels().to_vec();
            for (rgb, &exclude) in pixels.chunks_exact_mut(3).zip(cutout.pixels()) {
                if exclude != 0.0 {
                    rgb.fill(0.0);
                }
            }
            Arc::new(SourceRgb::new(edge, edge, pixels)?)
        } else {
            input
        };
        trace_cpu_phase(stage_id, "source_resize", source_started, 0.0);
        if stage_id == StageId::HairGray {
            // Sample the live image directly. Going through the model grid
            // first changes the dark-tail decision on thin gray strands.
            let sample = resized_source_for_stage(
                cache, stage, strengths, sub, running_rgb, rect, super::super::hair_gray::HIST,
            )?;
            let ctx = cache.features.as_ref().context("missing gray hair geometry")?;
            if ctx.hair_gray_bypass(roi.slot, rect, sample.pixels())? {
                // Keep an explicit identity entry for warm previews and exports.
                out.push(finalize_roi_entry_512(
                    cache, stage_id, roi_idx, roi, rect, edge, &input, cached_mask,
                    vec![0.; edge * edge * 3], None, None, completed,
                )?);
                continue;
            }
        }
        if stage_id == StageId::BodySkinUnify {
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
            let ref_roi = cache
                .features
                .as_ref()
                .and_then(|ctx| ctx.body_skin_unify_ref_roi(roi.slot));
            let Some(ref_roi) = ref_roi else {
                continue;
            };
            let ref_rect = [
                ref_roi.rect[0].saturating_sub(origin[0]),
                ref_roi.rect[1].saturating_sub(origin[1]),
                ref_roi.rect[2].saturating_sub(origin[0]).min(w),
                ref_roi.rect[3].saturating_sub(origin[1]).min(h),
            ];
            if ref_rect[2] <= ref_rect[0] || ref_rect[3] <= ref_rect[1] {
                continue;
            }
            let ref_mask = roi_mask_cached_with_gate(cache, ref_roi, ref_rect, edge, false)?;
            if !ref_mask.any_nonzero {
                continue;
            }
            let ref_input =
                resized_source_for_stage(cache, stage, strengths, sub, running_rgb, ref_rect, edge)?;
            let m = model
                .as_deref_mut()
                .context("retouch model missing for body_skin_unify stage")?;
            let prepare_started = Instant::now();
            let ort_before = m.inference_ms();
            // The body and its reference face use independent crops but share
            // the canvas transform. Keep both RGB/mask pairs aligned in the
            // source orientation until the affine correction has been decoded.
            let ctx = cache.features.as_ref().context("missing body unification geometry")?;
            let upright = UprightRoi::new(edge, ctx.crop_orientation)?;
            let (body, skin, preserved) = upright.input((
                &input, &cached_mask.mask_512, cached_mask.preserved_512.as_ref(),
            ))?;
            let (face, face_mask, _) = upright.input((&ref_input, &ref_mask.mask_512, None))?;
            let prepared = m.prepare_masked_with_ref(
                &body,
                &skin,
                &face,
                &face_mask,
                preserved.as_ref(),
            )?;
            trace_cpu_phase(
                stage_id,
                "endpoint_prepare",
                prepare_started,
                m.inference_ms() - ort_before,
            );
            let mut delta = upright.to_canvas(prepared.endpoint().pixels());
            for (dst, src) in delta.iter_mut().zip(input.pixels()) {
                *dst -= src;
            }
            ctx.protect_body_unify(roi.slot, rect, edge, &mut delta, &|| cancel.check())?;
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
        if stage_id == StageId::FaceBlemish {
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
            let ctx = cache.features.as_ref().context("missing blemish geometry")?;
            let prepared = blemish_prediction(
                m,
                (&input, &cached_mask.mask_512, cached_mask.preserved_512.as_ref()),
                edge,
                ctx.crop_orientation,
            )?;
            let delta: Vec<f32> = prepared
                .repair_rgb
                .iter()
                .zip(input.pixels())
                .map(|(e, s)| e - s)
                .collect();
            let hf = compute_high_freq_rgb(input.pixels(), &delta, edge, edge);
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
        if stage_id == StageId::EyelidEnhance {
            let (flip, axis) = cache.features.as_ref().map_or((false, [1.0f32, 0.0]), |ctx| {
                (ctx.is_viewer_right_eye(roi), ctx.eye_axis_in_output(roi.slot))
            });
            let need_rot = axis[1].abs() > 0.087 || axis[0] < 0.0;
            if flip || need_rot {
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
                    .context("retouch model missing for eyelid_gen aligned eye")?;
                // Align rotated/upside-down eye crop into canonical upright horizontal eye-axis
                // space so both RGB and crease mask match the upright training orientation.
                let aligned_in = if need_rot {
                    rotate_rgb_bilinear(&input, axis[0], axis[1])?
                } else {
                    input.as_ref().clone()
                };
                let aligned_msk = if need_rot {
                    rotate_mask_bilinear(&cached_mask.mask_512, axis[0], axis[1])?
                } else {
                    cached_mask.mask_512.clone()
                };
                let (infer_in, infer_msk) = if flip {
                    (flip_rgb_h(&aligned_in)?, flip_mask_h(&aligned_msk)?)
                } else {
                    (aligned_in, aligned_msk)
                };
                let mut delta = ordinary_batch_deltas(m, &[(&infer_in, &infer_msk, None)])?
                    .into_iter()
                    .next()
                    .context("missing eyelid_gen delta")?
                    .to_vec();
                if flip {
                    flip_delta_h_inplace(&mut delta, edge);
                }
                if need_rot {
                    delta = rotate_delta_bilinear(&delta, edge, axis[0], -axis[1]);
                }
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
        }
        let jw_input_mask = if stage_id == StageId::NeckWrinkles {
            let context = cache.features.as_ref().context("missing feature mask context")?;
            jw_neck_input(context, roi.slot, rect, &cached_mask.mask_512)?
        } else {
            None
        };
        batch.push(PendingBatchRoi {
            roi_idx,
            roi,
            rect,
            input,
            jw_input_mask,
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
