//! GPU retouch delta sequence builder & single-submission compositor bridge.
use super::*;

#[cfg(feature = "wgpu-backend")]
mod trace;
#[cfg(feature = "wgpu-backend")]
pub(super) mod zoom;

/// Reference to a high-resolution `StageData::Gpu512` ROI batch (e.g. 1024px `StageId::Blemish`)
/// whose fine detail would otherwise be blurred when projected through a smaller canonical canvas.
#[derive(Clone, Copy)]
pub(super) struct HighResRoiDetail<'a> {
    pub batch: &'a Gpu512Batch,
    pub degree: f32,
    pub mask_div_080: bool,
}

#[derive(Clone, Copy)]
pub(super) struct FlyawayGuide<'a> {
    coverage: &'a [u8],
    scale: f32,
}

pub(super) fn flyaway_guide<'a>(cache: &'a Cache, strengths: &[f32; COUNT]) -> Option<FlyawayGuide<'a>> {
    let i = StageId::Qsf.index();
    let scale = (strengths[i] / 100.).clamp(0., 1.) / 255.;
    if scale == 0. { return None; }
    let coverage = cache.stages[i].as_ref()?.flyaway_coverage.as_deref()?;
    Some(FlyawayGuide { coverage, scale })
}

/// Extract a single active high-res `StageData::Gpu512` ROI batch if its model edge exceeds its canonical ROI size.
pub(super) fn high_res_stage_detail<'a>(
    cache: &'a Cache,
    stage_id: StageId,
    strengths: &[f32; COUNT],
) -> Option<HighResRoiDetail<'a>> {
    let idx = stage_id.index();
    let deg = (strengths[idx] / 100.0).clamp(0.0, 1.0);
    if deg <= 0.0 {
        return None;
    }
    let StageData::Gpu512(batch) = &cache.stages[idx].as_ref()?.data else {
        return None;
    };
    let has_super_res = batch.deltas.iter().zip(&batch.full_roi_rects).any(|(d, r)| {
        let rw = r[2].saturating_sub(r[0]);
        let rh = r[3].saturating_sub(r[1]);
        rw > 0 && rh > 0 && d.edge as u32 > rw.max(rh)
    });
    has_super_res.then_some(HighResRoiDetail {
        batch,
        degree: deg,
        mask_div_080: true,
    })
}

/// Extract all active super-resolved face ROI delta batches (`Blemish` 1024px, `Quzhi` 768px, `Qyg` 512px) in `EXEC_ORDER`.
pub(super) fn high_res_roi_details<'a>(
    cache: &'a Cache,
    strengths: &[f32; COUNT],
) -> Vec<HighResRoiDetail<'a>> {
    let mut details = Vec::new();
    for stage_id in [StageId::Blemish, StageId::Quzhi, StageId::Qyg] {
        if let Some(detail) = high_res_stage_detail(cache, stage_id, strengths) {
            details.push(detail);
        }
    }
    details
}

/// Add a super-resolved ROI stage's high-frequency residual `(D_hd - D_canon)` in `[0..1]` unit
/// space directly into an `edge x edge` f32 RGB patch covering cache-local `rect`.
pub(super) fn add_hd_roi_hf_into_patch(
    pixels: &mut [f32],
    edge: usize,
    rect: [u32; 4],
    origin: [u32; 2],
    detail: HighResRoiDetail<'_>,
) {
    let [l, t, r, b] = rect;
    let rw = (r - l) as f64;
    let rh = (b - t) as f64;
    if rw <= 0.0 || rh <= 0.0 || edge == 0 || pixels.len() != edge * edge * 3 {
        return;
    }
    let full_cx0 = (origin[0] + l) as f64 - 1.0;
    let full_cy0 = (origin[1] + t) as f64 - 1.0;
    let full_cx1 = (origin[0] + r) as f64 + 1.0;
    let full_cy1 = (origin[1] + b) as f64 + 1.0;
    let hd_rois = prepare_hd_rois(&[detail], full_cx0, full_cy0, full_cx1, full_cy1);
    if hd_rois.is_empty() {
        return;
    }
    let inv255 = 1.0f32 / 255.0;
    pixels.par_chunks_exact_mut(edge * 3).enumerate().for_each(|(y, row)| {
        let cy = (origin[1] + t) as f64 + (y as f64 + 0.5) * rh / edge as f64 - 0.5;
        for x in 0..edge {
            let cx = (origin[0] + l) as f64 + (x as f64 + 0.5) * rw / edge as f64 - 0.5;
            for roi in &hd_rois {
                let [rl, rt, rr, rb] = roi.rect;
                let u = (cx + 0.5 - rl as f64) / (rr - rl) as f64;
                let v = (cy + 0.5 - rt as f64) / (rb - rt) as f64;
                if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
                    let target = sample_hd_roi_masked(
                        roi.delta,
                        roi.mask,
                        roi.edge,
                        u,
                        v,
                        roi.degree,
                        roi.mask_div_080,
                    );
                    let lx = cx - rl as f64 + 1.0;
                    let ly = cy - rt as f64 + 1.0;
                    for c in 0..3 {
                        let canon_d = dsp::bilinear(
                            lx,
                            ly,
                            roi.canon_pad_w,
                            roi.canon_pad_h,
                            |sx, sy| roi.canon_padded[(sy * roi.canon_pad_w + sx) * 3 + c],
                        );
                        row[x * 3 + c] += (target[c] - canon_d) * inv255;
                    }
                }
            }
        }
    });
}

struct PreparedHdRoi<'a> {
    rect: [u32; 4],
    edge: usize,
    delta: &'a [f32],
    mask: &'a [f32],
    degree: f32,
    mask_div_080: bool,
    /// Canonical-resolution masked delta padded with a 1px zero border (`(rw + 2) x (rh + 2) x 3`).
    canon_pad_w: usize,
    canon_pad_h: usize,
    canon_padded: Vec<f32>,
}

#[inline]
fn sample_hd_roi_masked(
    delta: &[f32],
    mask: &[f32],
    edge: usize,
    u: f64,
    v: f64,
    degree: f32,
    mask_div_080: bool,
) -> [f32; 3] {
    let fx = (u * edge as f64 - 0.5).clamp(0.0, (edge - 1) as f64);
    let fy = (v * edge as f64 - 0.5).clamp(0.0, (edge - 1) as f64);
    let m = dsp::bilinear(fx, fy, edge, edge, |px, py| mask[py * edge + px]);
    if m <= 0.0 {
        return [0.0; 3];
    }
    let alpha = if mask_div_080 {
        (m / 0.80).clamp(0.0, 1.0)
    } else {
        m.clamp(0.0, 1.0)
    };
    let scale = alpha * degree * 255.0;
    [
        dsp::bilinear(fx, fy, edge, edge, |px, py| delta[(py * edge + px) * 3]) * scale,
        dsp::bilinear(fx, fy, edge, edge, |px, py| delta[(py * edge + px) * 3 + 1]) * scale,
        dsp::bilinear(fx, fy, edge, edge, |px, py| delta[(py * edge + px) * 3 + 2]) * scale,
    ]
}

fn prepare_hd_rois<'a>(
    details: &[HighResRoiDetail<'a>],
    vis_cx0: f64,
    vis_cy0: f64,
    vis_cx1: f64,
    vis_cy1: f64,
) -> Vec<PreparedHdRoi<'a>> {
    if details.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for hd in details {
        for (entry, &rect) in hd.batch.deltas.iter().zip(&hd.batch.full_roi_rects) {
            let [rl, rt, rr, rb] = rect;
            let rw = rr.saturating_sub(rl) as usize;
            let rh = rb.saturating_sub(rt) as usize;
            if rw == 0 || rh == 0 || entry.edge <= rw.max(rh) {
                continue;
            }
            if (rr as f64) < vis_cx0 || (rl as f64) > vis_cx1 || (rb as f64) < vis_cy0 || (rt as f64) > vis_cy1 {
                continue;
            }
            let pw = rw + 2;
            let ph = rh + 2;
            let mut canon_padded = vec![0.0f32; pw * ph * 3];
            let delta = entry.delta_512.as_ref();
            let mask = entry.mask_512.as_ref();
            let edge = entry.edge;
            let degree = hd.degree;
            let div080 = hd.mask_div_080;
            canon_padded
                .par_chunks_exact_mut(pw * 3)
                .enumerate()
                .skip(1)
                .take(rh)
                .for_each(|(py, row)| {
                    let v = ((py - 1) as f64 + 0.5) / rh as f64;
                    for px in 0..rw {
                        let u = (px as f64 + 0.5) / rw as f64;
                        let d = sample_hd_roi_masked(delta, mask, edge, u, v, degree, div080);
                        let dst = (px + 1) * 3;
                        row[dst] = d[0];
                        row[dst + 1] = d[1];
                        row[dst + 2] = d[2];
                    }
                });
            out.push(PreparedHdRoi {
                rect,
                edge,
                delta,
                mask,
                degree,
                mask_div_080: div080,
                canon_pad_w: pw,
                canon_pad_h: ph,
                canon_padded,
            });
        }
    }
    out
}

/// Project the canonical retouch correction, never the canonical image, onto a source-rendered base.
/// Both canvases cover the same transformed source bounds; pixel centers define the ROI mapping.
#[cfg(test)]
pub(super) fn project_display_residual(
    reference_rgba: &[u8],
    canonical: &Frame,
    source: Frame,
) -> Result<Frame> {
    project_display_residual_with_hd_rois(reference_rgba, None, canonical, source, &[], None)
}

pub(super) fn project_display_residual_with_hd_rois(
    reference_rgba: &[u8],
    l1_base_rgba: Option<&[u8]>,
    canonical: &Frame,
    source: Frame,
    hd_details: &[HighResRoiDetail<'_>],
    flyaway: Option<FlyawayGuide<'_>>,
) -> Result<Frame> {
    let full_extent = [source.width, source.height];
    project_region_residual_with_hd_rois(
        reference_rgba,
        l1_base_rgba,
        canonical,
        source,
        full_extent,
        [0, 0],
        hd_details,
        flyaway,
    )
}

#[cfg(test)]
pub(super) fn project_region_residual(
    reference_rgba: &[u8],
    canonical: &Frame,
    source: Frame,
    full_extent: [u32; 2],
    origin: [u32; 2],
) -> Result<Frame> {
    project_region_residual_with_hd_rois(
        reference_rgba,
        None,
        canonical,
        source,
        full_extent,
        origin,
        &[],
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn project_region_residual_with_hd_rois(
    reference_rgba: &[u8],
    l1_base_rgba: Option<&[u8]>,
    canonical: &Frame,
    mut source: Frame,
    full_extent: [u32; 2],
    origin: [u32; 2],
    hd_details: &[HighResRoiDetail<'_>],
    flyaway: Option<FlyawayGuide<'_>>,
) -> Result<Frame> {
    let (cw, ch) = (canonical.width as usize, canonical.height as usize);
    let (dw, dh) = (source.width as usize, source.height as usize);
    anyhow::ensure!(
        full_extent[0] > 0 && full_extent[1] > 0
            && origin[0].checked_add(source.width).is_some_and(|end| end <= full_extent[0])
            && origin[1].checked_add(source.height).is_some_and(|end| end <= full_extent[1]),
        "retouch display region exceeds full canvas"
    );
    anyhow::ensure!(cw > 0 && ch > 0 && dw > 0 && dh > 0, "empty retouch display canvas");
    anyhow::ensure!(
        cw.checked_mul(ch).and_then(|n| n.checked_mul(4)) == Some(reference_rgba.len())
            && canonical.rgba.len() == reference_rgba.len()
            && dw.checked_mul(dh).and_then(|n| n.checked_mul(4)) == Some(source.rgba.len()),
        "retouch display correction buffer size mismatch"
    );
    let l1_base = l1_base_rgba.filter(|b| b.len() == reference_rgba.len());
    // Shrinking display: the correction is area-averaged over each output pixel's footprint so a
    // sparse bilinear tap cannot alias it. Pixels whose footprint carries no correction keep the
    // source-rendered value byte-for-byte. Upscaling keeps the original bilinear projection plus
    // L3-gain-matched high-frequency restoration for super-resolved ROI deltas (Blemish, Qyg).
    let scale_x = cw as f64 / full_extent[0] as f64;
    let scale_y = ch as f64 / full_extent[1] as f64;
    let shrink = scale_x > 1.0 || scale_y > 1.0;
    let flyaway = flyaway.filter(|g| !shrink && (scale_x < 0.999 || scale_y < 0.999)
        && g.coverage.len() == cw * ch);
    let hd_rois = if !shrink && (scale_x < 0.999 || scale_y < 0.999) {
        let vis_cx0 = (origin[0] as f64 * scale_x) - 1.0;
        let vis_cy0 = (origin[1] as f64 * scale_y) - 1.0;
        let vis_cx1 = ((origin[0] + source.width) as f64 * scale_x) + 1.0;
        let vis_cy1 = ((origin[1] + source.height) as f64 * scale_y) + 1.0;
        prepare_hd_rois(hd_details, vis_cx0, vis_cy0, vis_cx1, vis_cy1)
    } else {
        Vec::new()
    };

    // Bound the canonical samples of each output tile. Area sampling uses the full
    // footprint; bilinear sampling can reach one texel beyond either edge.
    const TILE: usize = 32;
    let footprint = |start: usize, end: usize, offset: u32, scale: f64, limit: usize| {
        let lo = ((offset as f64 + start as f64) * scale).floor() as usize;
        let hi = ((offset as f64 + end as f64) * scale).ceil() as usize;
        let pad = usize::from(!shrink);
        lo.saturating_sub(pad)..(hi + pad).min(limit)
    };
    let active_spans: Vec<_> = (0..dh.div_ceil(TILE))
        .into_par_iter()
        .map(|band| {
            let y = band * TILE;
            let ys = footprint(y, (y + TILE).min(dh), origin[1], scale_y, ch);
            let mut spans: Vec<std::ops::Range<usize>> = Vec::new();
            for x in (0..dw).step_by(TILE) {
                let end = (x + TILE).min(dw);
                let xs = footprint(x, end, origin[0], scale_x, cw);
                // HD detail can survive even when the canonical bytes are identical.
                let has_hd = hd_rois.iter().any(|roi| {
                    let [l, t, r, b] = roi.rect;
                    (l as usize) < xs.end && (r as usize) > xs.start
                        && (t as usize) < ys.end && (b as usize) > ys.start
                });
                if !has_hd && ys.clone().all(|sy| {
                    let bytes = (sy * cw + xs.start) * 4..(sy * cw + xs.end) * 4;
                    canonical.rgba[bytes.clone()] == reference_rgba[bytes]
                        && !flyaway.is_some_and(|g| g.coverage[sy*cw+xs.start..sy*cw+xs.end].iter().any(|a| *a != 0))
                }) {
                    continue;
                }
                if let Some(span) = spans.last_mut().filter(|span| span.end == x) {
                    span.end = end;
                } else {
                    spans.push(x..end);
                }
            }
            spans
        })
        .collect();
    let delta_at = |sx: usize, sy: usize, c: usize| {
        let i = (sy * cw + sx) * 4 + c;
        canonical.rgba[i] as f32 - reference_rgba[i] as f32
    };
    source.rgba.par_chunks_exact_mut(dw * 4).enumerate().for_each(|(y, row)| {
        let cy = (origin[1] as f64 + y as f64 + 0.5) * scale_y - 0.5;
        let (y0, y1) = ((origin[1] as f64 + y as f64) * scale_y, (origin[1] as f64 + y as f64 + 1.0) * scale_y);
        for x in active_spans[y / TILE].iter().cloned().flatten() {
            let pixel = &mut row[x * 4..x * 4 + 4];
            let cx = (origin[0] as f64 + x as f64 + 0.5) * scale_x - 0.5;
            if shrink {
                let (x0, x1) = ((origin[0] as f64 + x as f64) * scale_x, (origin[0] as f64 + x as f64 + 1.0) * scale_x);
                let sy0 = y0.floor() as usize;
                let sy1 = (y1.ceil() as usize).min(ch);
                let sx0 = x0.floor() as usize;
                let sx1 = (x1.ceil() as usize).min(cw);
                let mut touched = false;
                'probe: for sy in sy0..sy1 {
                    let row_off = sy * cw;
                    for sx in sx0..sx1 {
                        let i = (row_off + sx) * 4;
                        if canonical.rgba[i] != reference_rgba[i]
                            || canonical.rgba[i + 1] != reference_rgba[i + 1]
                            || canonical.rgba[i + 2] != reference_rgba[i + 2]
                        {
                            touched = true;
                            break 'probe;
                        }
                    }
                }
                if !touched {
                    continue;
                }
                let mut sum = [0.0f64; 3];
                let mut weight = 0.0f64;
                for sy in sy0..sy1 {
                    let wy = (y1.min(sy as f64 + 1.0) - y0.max(sy as f64)).max(0.0);
                    for sx in sx0..sx1 {
                        let w = wy * (x1.min(sx as f64 + 1.0) - x0.max(sx as f64)).max(0.0);
                        for c in 0..3 {
                            sum[c] += w * delta_at(sx, sy, c) as f64;
                        }
                        weight += w;
                    }
                }
                if weight > 0.0 {
                    for c in 0..3 {
                        let delta = (sum[c] / weight) as f32;
                        if delta != 0.0 {
                            pixel[c] = (pixel[c] as f32 + delta).round().clamp(0.0, 255.0) as u8;
                        }
                    }
                }
                continue;
            }
            let mut hd_hf = [0.0f32; 3];
            for roi in &hd_rois {
                let [rl, rt, rr, rb] = roi.rect;
                let rw = (rr - rl) as f64;
                let rh = (rb - rt) as f64;
                let u = (cx + 0.5 - rl as f64) / rw;
                let v = (cy + 0.5 - rt as f64) / rh;
                if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
                    let target = sample_hd_roi_masked(
                        roi.delta,
                        roi.mask,
                        roi.edge,
                        u,
                        v,
                        roi.degree,
                        roi.mask_div_080,
                    );
                    let lx = cx - rl as f64 + 1.0;
                    let ly = cy - rt as f64 + 1.0;
                    for c in 0..3 {
                        let canon_d = dsp::bilinear(
                            lx,
                            ly,
                            roi.canon_pad_w,
                            roi.canon_pad_h,
                            |sx, sy| roi.canon_padded[(sy * roi.canon_pad_w + sx) * 3 + c],
                        );
                        hd_hf[c] += target[c] - canon_d;
                    }
                }
            }
            for c in 0..3 {
                let hf = if hd_hf[c] != 0.0 {
                    if let Some(base_rgba) = l1_base {
                        let ref_c = dsp::bilinear(cx, cy, cw, ch, |sx, sy| {
                            reference_rgba[(sy * cw + sx) * 4 + c] as f32
                        });
                        let base_c = dsp::bilinear(cx, cy, cw, ch, |sx, sy| {
                            base_rgba[(sy * cw + sx) * 4 + c] as f32
                        });
                        hd_hf[c] * ((ref_c + 12.0) / (base_c + 12.0)).clamp(0.5, 2.5)
                    } else {
                        hd_hf[c]
                    }
                } else {
                    0.0
                };
                // Suppress only the source detail of a repaired strand. Weight the
                // reference before interpolation so the flanks do not form halos.
                let delta = dsp::bilinear(cx, cy, cw, ch, |sx, sy| {
                    let i = sy * cw + sx;
                    let mut correction = delta_at(sx, sy, c);
                    if let Some(g) = flyaway {
                        correction += (reference_rgba[i*4+c] as f32 - pixel[c] as f32)
                            * (g.coverage[i] as f32 * g.scale);
                    }
                    correction
                }) + hf;
                pixel[c] = (pixel[c] as f32 + delta).round().clamp(0.0, 255.0) as u8;
            }
        }
    });
    Ok(source)
}

#[cfg(feature = "wgpu-backend")]
use pm_engine::backend::{
    GpuRetouchKeepTexture, GpuRetouchOp, RetouchAtlasCacheMissError, RetouchAtlasHostSlices,
    RetouchBlendMode, RetouchColorSpace, RetouchPatchDesc,
};

#[cfg(feature = "wgpu-backend")]
#[inline]
fn splitmix_atlas_key(tag: u64, kind: u64, width: u32, height: u32, sub_idx: u64) -> u64 {
    let extent = (u64::from(width) << 32) | u64::from(height);
    let mut x = tag
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(kind.wrapping_mul(0xBF58_476D_1CE4_E5B9))
        .wrapping_add(extent.wrapping_mul(0xD6E8_FEB8_6659_FD93))
        .wrapping_add(sub_idx.wrapping_mul(0x94D0_49BB_1331_11EB));
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (x ^ (x >> 31)).max(1)
}

#[cfg(feature = "wgpu-backend")]
#[allow(clippy::too_many_arguments)]
fn resolve_roi_blend(
    stage_id: StageId,
    degree: f32,
    wocan_keep: f32,
    sub: SparseSubParams,
    rois_len: usize,
    has_body_mask: bool,
    has_wocan: bool,
    has_multihead: bool,
    pre_upsampled_sparse: bool,
) -> (RetouchBlendMode, f32, f32, [f32; 4], bool, bool) {
    let deg = (degree / 100.0).clamp(0.0, 1.0);
    let normalize_multi_roi = matches!(
        stage_id.spec().exec,
        ExecKind::RoiPatch {
            normalize_multi_roi: true,
            ..
        }
    );
    let do_feather = if pre_upsampled_sparse {
        false
    } else {
        stage_id == StageId::Furu || (normalize_multi_roi && rois_len > 1)
    };
    let mask_div_080 = if pre_upsampled_sparse {
        false
    } else {
        stage_id != StageId::BlemishMultiHead
            && stage_id != StageId::BodyNeutralGray
            && !matches!(stage_id, StageId::Qsf | StageId::HairStrand)
    };

    if stage_id == StageId::BlemishMultiHead && has_multihead {
        (
            RetouchBlendMode::BlemishMultiHead,
            deg,
            0.0,
            [
                sub.blemish_acne,
                sub.blemish_spot,
                sub.blemish_texture,
                0.0,
            ],
            do_feather,
            false,
        )
    } else if stage_id == StageId::Sxb {
        (
            RetouchBlendMode::Sxb,
            deg,
            0.0,
            [sub.sxb_master, sub.sxb_cd, sub.sxb_yy, 0.0],
            false,
            false,
        )
    } else if stage_id == StageId::Flw
        && !has_body_mask
        && (sub.flw_left > 0.0 || sub.flw_right > 0.0)
    {
        (
            RetouchBlendMode::FlwLeftRight,
            deg,
            sub.flw_right,
            [sub.flw_left, 0.0, 0.0, 0.0],
            do_feather,
            mask_div_080,
        )
    } else if stage_id == StageId::Sypt
        && !has_body_mask
        && (sub.sypt_left > 0.0 || sub.sypt_right > 0.0)
    {
        (
            RetouchBlendMode::FlwLeftRight,
            deg,
            sub.sypt_right,
            [sub.sypt_left, 0.0, 0.0, 0.0],
            do_feather,
            mask_div_080,
        )
    } else if stage_id == StageId::Qhq || stage_id == StageId::Qhz {
        (
            RetouchBlendMode::QhqProtect,
            deg,
            0.0,
            [0.0, sub.huxu_protect, 0.0, 0.0],
            do_feather,
            false,
        )
    } else if matches!(stage_id, StageId::Hyq | StageId::Qyd) {
        (
            RetouchBlendMode::MaskSupportOnly,
            deg,
            if has_wocan { wocan_keep.clamp(0.0, 1.0) } else { 0.0 },
            [0.0; 4],
            do_feather,
            false,
        )
    } else if stage_id == StageId::TattooRemove {
        (RetouchBlendMode::MaskSupportOnly, deg, 0.0, [0.0; 4], do_feather, false)
    } else if stage_id == StageId::ClothesCoarse
        && (sub.clothes_coarse_top > 0.0 || sub.clothes_coarse_bottom > 0.0)
    {
        (
            RetouchBlendMode::ClothesTopBottom,
            deg,
            sub.clothes_coarse_bottom,
            [sub.clothes_coarse_top, 0.0, 0.0, 0.0],
            do_feather,
            false,
        )
    } else if stage_id == StageId::ClothesDetail
        && (sub.clothes_detail_top > 0.0 || sub.clothes_detail_bottom > 0.0)
    {
        (
            RetouchBlendMode::ClothesTopBottom,
            deg,
            sub.clothes_detail_bottom,
            [sub.clothes_detail_top, 0.0, 0.0, 0.0],
            do_feather,
            false,
        )
    } else if stage_id == StageId::BodyNeutralGray {
        (
            RetouchBlendMode::BodyNeutralGraySat,
            deg,
            0.0,
            [0.0; 4],
            do_feather,
            false,
        )
    } else if has_body_mask {
        (
            RetouchBlendMode::BodyMask080,
            deg,
            0.0,
            [0.0; 4],
            do_feather,
            false,
        )
    } else if has_wocan && wocan_keep > 0.0 {
        (
            RetouchBlendMode::WocanKeep,
            deg,
            wocan_keep.clamp(0.0, 1.0),
            [0.0; 4],
            do_feather,
            mask_div_080,
        )
    } else {
        (
            RetouchBlendMode::Standard,
            deg,
            0.0,
            [0.0; 4],
            do_feather,
            mask_div_080,
        )
    }
}

/// CPU model inputs may project an endpoint, but must not change its GPU sampling path.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_stage_to_cpu_input(
    cache: &mut Cache,
    rgb: &mut [f32],
    stage_idx: usize,
    strengths: &[f32; COUNT],
    sub: SparseSubParams,
    view: View,
    strict_upstream: bool,
    cancel: &CancellationToken,
) -> Result<()> {
    let mut projected = match cache.stages[stage_idx].as_ref() {
        Some(stage) if matches!(&stage.data, StageData::Gpu512(_)) => {
            let StageData::Gpu512(batch) = &stage.data else { unreachable!() };
            Some(Stage {
                upstream: stage.upstream.clone(),
                quality: stage.quality,
                gpu_tag: stage.gpu_tag,
                flyaway_coverage: None,
                data: StageData::Sparse(features::sparse_deltas_from_cached(
                    cache, stage_idx, &batch.deltas, cancel,
                )?),
            })
        }
        _ => None,
    };
    let width = cache.base.width as usize;
    let stage = if projected.is_some() { &mut projected } else { &mut cache.stages[stage_idx] };
    apply_single_stage_mem(
        rgb, width, stage_idx, stage, &mut cache.skin_masks,
        strengths, sub, view, strict_upstream,
    )
}

/// Convert active `StageData::Gpu512` stages to `StageData::Sparse` for CPU composition.
pub(super) fn materialize_gpu512_stages(
    cache: &mut Cache,
    strengths: &[f32; COUNT],
    limit_exec_pos: Option<usize>,
    cancel: &CancellationToken,
) -> Result<()> {
    let limit = limit_exec_pos.unwrap_or(COUNT);
    for (pos, &stage_idx) in EXEC_ORDER.iter().enumerate() {
        if pos >= limit {
            break;
        }
        if strengths[stage_idx] == 0.0 {
            continue;
        }
        let cached_opt = match cache.stages[stage_idx].as_ref().map(|s| &s.data) {
            Some(StageData::Gpu512(batch)) => Some((
                cache.stages[stage_idx].as_ref().unwrap().upstream.clone(),
                cache.stages[stage_idx].as_ref().unwrap().quality,
                batch.deltas.clone(),
            )),
            _ => None,
        };
        if let Some((upstream, quality, deltas)) = cached_opt {
            let patches = features::sparse_deltas_from_cached(cache, stage_idx, &deltas, cancel)?;
            cache.stages[stage_idx] = Some(Stage::with_quality(upstream, StageData::Sparse(patches), quality));
        }
    }
    Ok(())
}

/// True when GPU delta sequence compositing supports all active stages in `cache` natively.
#[cfg(feature = "wgpu-backend")]
pub(super) fn can_use_gpu_composite(
    engine: Option<&dyn pm_engine::RenderBackend>,
    cache: &Cache,
    strengths: &[f32; COUNT],
    _keep_texture: f32,
) -> bool {
    let Some(engine) = engine else {
        return false;
    };
    if !engine.supports_gpu_retouch_composite() {
        return false;
    }
    let n_rgba = cache
        .base
        .width
        .checked_mul(cache.base.height)
        .and_then(|px| px.checked_mul(4))
        .map(|n| n as usize);
    if n_rgba != Some(cache.base.rgba.len()) || cache.base.width == 0 || cache.base.height == 0 {
        return false;
    }
    for (i, &deg) in strengths.iter().enumerate() {
        if deg == 0.0 {
            continue;
        }
        if matches!(
            cache.stages[i].as_ref().map(|s| &s.data),
            Some(StageData::Full(Pixels::Disk { .. }))
        ) {
            return false;
        }
        if let Some(id) = StageId::from_index(i) {
            if let ExecKind::TiledFullFrame { mask_slot } = id.spec().exec {
                if matches!(
                    cache.skin_masks[mask_slot.index()],
                    Some(Pixels::Disk { .. })
                ) {
                    return false;
                }
            }
        }
    }
    true
}

#[cfg(not(feature = "wgpu-backend"))]
pub(super) fn can_use_gpu_composite(
    _engine: Option<&dyn pm_engine::RenderBackend>,
    _cache: &Cache,
    _strengths: &[f32; COUNT],
    _keep_texture: f32,
) -> bool {
    false
}

/// Prepare host-side cached makeup protection buffers in `cache` / `makeup_masks` when active.
#[cfg(feature = "wgpu-backend")]
pub(super) fn prepare_makeup_protect_assets(
    cache: &mut Cache,
    makeup_masks: &mut HashMap<String, (u64, Arc<Vec<f32>>)>,
    strengths: &[f32; COUNT],
) -> Option<(u64, Arc<Vec<f32>>)> {
    let cw_idx = StageId::Cw.index();
    let face_skin_modified = EXEC_ORDER.iter().any(|&s| {
        strengths[s] != 0.0
            && s != cw_idx
            && stage_domains(s).intersects(DomainMask::FACE_SKIN)
    });
    if !face_skin_modified {
        return None;
    }
    let enabled = cache
        .features
        .as_ref()
        .is_some_and(|ctx| ctx.is_makeup_protect_enabled());
    if !enabled {
        return None;
    }
    if !ensure_base_rgb_f32(cache) {
        return None;
    }
    if let Some((tag, mask)) = makeup_masks.get(&cache.key) {
        return Some((*tag, Arc::clone(mask)));
    }
    let ctx = cache.features.as_ref()?;
    let w = cache.base.width as usize;
    let h = cache.base.height as usize;
    let ox = ctx.origin[0] as f64;
    let oy = ctx.origin[1] as f64;
    let mut mask = vec![0.0f32; w * h];
    mask.par_chunks_exact_mut(w).enumerate().for_each(|(y, row)| {
        let py = oy + y as f64;
        for (x, dst) in row.iter_mut().enumerate() {
            let mp = ctx.makeup_protection(ox + x as f64, py);
            *dst = if mp > 1e-4 { mp.clamp(0.0, 0.95) } else { 0.0 };
        }
    });
    let tag = next_gpu_tag();
    let arc = Arc::new(mask);
    makeup_masks.insert(cache.key.clone(), (tag, Arc::clone(&arc)));
    Some((tag, arc))
}

#[cfg(not(feature = "wgpu-backend"))]
pub(super) fn prepare_makeup_protect_assets(
    _cache: &mut Cache,
    _makeup_masks: &mut HashMap<String, (u64, Arc<Vec<f32>>)>,
    _strengths: &[f32; COUNT],
) -> Option<(u64, Arc<Vec<f32>>)> {
    None
}

/// Composite all active retouch stages + optional makeup restore + optional L3 linear transfer
/// in a single GPU submission, returning tightly packed `Rgba8Unorm` pixels matching `view`.
#[cfg(feature = "wgpu-backend")]
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_gpu_composite(
    engine: &dyn pm_engine::RenderBackend,
    cache: &Cache,
    makeup_assets: Option<&(u64, Arc<Vec<f32>>)>,
    strengths: &[f32; COUNT],
    sub: SparseSubParams,
    wocan_keep: f32,
    keep_texture: f32,
    view: View,
    strict_upstream: bool,
    live_l3: Option<&Frame>,
    l2_offset: [u32; 2],
    interactive: bool,
    crop_rect_when_no_l3: [u32; 4],
    display_extent: Option<[u32; 2]>,
) -> Result<Frame> {
    let base_w = cache.base.width;
    let base_h = cache.base.height;
    let mut planned: Vec<(u64, RetouchPatchDesc, RetouchAtlasHostSlices<'_>)> =
        Vec::with_capacity(24);
    let ng_idx = StageId::NeutralGray.index();
    let lk_idx = StageId::Lk.index();
    let cw_idx = StageId::Cw.index();
    let mut ng_op_info: Option<(usize, f32)> = None;
    let mut face_skin_modified = false;
    let mut makeup_restored = false;

    for &stage_idx in &EXEC_ORDER {
        let degree = strengths[stage_idx];
        if degree != 0.0 {
            anyhow::ensure!(
                degree.is_finite() && (0.0..=100.0).contains(&degree),
                "invalid retouch degree"
            );
            let st = cache.stages[stage_idx]
                .as_ref()
                .context("missing retouch stage endpoint")?;
            if strict_upstream {
                let expected = feature_upstream_for_view_mode(
                    strengths,
                    wocan_keep,
                    stage_idx,
                    view,
                    !interactive,
                );
                anyhow::ensure!(st.quality == StageQuality::Exact && st.upstream == expected, "stale downstream retouch endpoint");
            }
            let stage_id = StageId::from_index(stage_idx).context("invalid retouch stage id")?;
            anyhow::ensure!(st.gpu_tag != 0, "untagged retouch stage in GPU compositor");
            let stag = st.gpu_tag;
            match &st.data {
                StageData::Full(Pixels::Memory(ep)) => {
                    let mask_slot = match stage_id.spec().exec {
                        ExecKind::TiledFullFrame { mask_slot } => Some(mask_slot.index()),
                        ExecKind::RoiPatch { .. } => None,
                    };
                    let mask_slice = mask_slot.and_then(|ms| match cache.skin_masks[ms].as_ref() {
                        Some(Pixels::Memory(m)) => Some(m.as_slice()),
                        _ => None,
                    });
                    let atlas_key = splitmix_atlas_key(stag, 1, base_w, base_h, 0);
                    let deg_norm = (degree / 100.0).clamp(0.0, 1.0);
                    let desc = RetouchPatchDesc {
                        roi_rect: [0, 0, base_w as i32, base_h as i32],
                        patch_extent: [base_w, base_h],
                        mode: RetouchBlendMode::LerpEndpoint,
                        degree: deg_norm,
                        wocan_keep: 0.0,
                        sub_params: [0.0; 4],
                        do_feather: false,
                        mask_alpha_div_080: false,
                    };
                    let slices = RetouchAtlasHostSlices {
                        extent: [base_w, base_h],
                        delta_f32: ep.as_slice(),
                        mask_f32: mask_slice,
                        mask_u8: None,
                        body_mask_f32: None,
                        wocan_mask_f32: None,
                        multihead_f32: None,
                        high_freq_f32: None,
                        use_f32_delta: false,
                    };
                    planned.push((atlas_key, desc, slices));
                    if stage_idx == ng_idx {
                        ng_op_info = Some((planned.len() - 1, deg_norm));
                    }
                }
                StageData::Full(Pixels::Disk { .. }) => {
                    anyhow::bail!("unexpected disk full stage in GPU compositor");
                }
                StageData::Gpu512(batch) => {
                    let rois_len = cache
                        .features
                        .as_ref()
                        .map_or(batch.deltas.len(), |f| f.rois(stage_idx).len());
                    for (idx, entry) in batch.deltas.iter().enumerate() {
                        let full_rect = batch
                            .full_roi_rects
                            .get(idx)
                            .copied()
                            .or_else(|| {
                                cache
                                    .features
                                    .as_ref()
                                    .and_then(|f| f.rois(stage_idx).get(entry.roi_idx).map(|r| r.rect))
                            });
                        let Some([rl, rt, rr, rb]) = full_rect else {
                            continue;
                        };
                        if rr <= rl || rb <= rt {
                            continue;
                        }
                        let cl = rl.max(cache.origin[0]);
                        let ct = rt.max(cache.origin[1]);
                        let cr = rr.min(cache.origin[0].saturating_add(base_w));
                        let cb = rb.min(cache.origin[1].saturating_add(base_h));
                        if cr <= cl || cb <= ct {
                            continue;
                        }
                        let edge_u32 = entry.edge as u32;
                        let (mode, deg, wk, sub_params, do_feather, mask_div_080) =
                            resolve_roi_blend(
                                stage_id,
                                degree,
                                wocan_keep,
                                sub,
                                rois_len,
                                false,
                                entry.wocan_512.is_some(),
                                entry.multihead_masks_512.is_some(),
                                false,
                            );
                        let (mask_f32, body_mask_f32) =
                            if mode == RetouchBlendMode::ClothesTopBottom || mode == RetouchBlendMode::Sxb {
                                (None, Some(entry.mask_512.as_ref()))
                            } else if matches!(stage_id, StageId::Qsf | StageId::HairStrand) {
                                (None, None)
                            } else {
                                (Some(entry.mask_512.as_ref()), None)
                            };
                        let roi_rect = [
                            rl as i32 - cache.origin[0] as i32,
                            rt as i32 - cache.origin[1] as i32,
                            rr as i32 - cache.origin[0] as i32,
                            rb as i32 - cache.origin[1] as i32,
                        ];
                        let atlas_key =
                            splitmix_atlas_key(stag, 2, edge_u32, edge_u32, entry.roi_idx as u64);
                        let desc = RetouchPatchDesc {
                            roi_rect,
                            patch_extent: [edge_u32, edge_u32],
                            mode,
                            degree: deg,
                            wocan_keep: wk,
                            sub_params,
                            do_feather,
                            mask_alpha_div_080: mask_div_080,
                        };
                        let slices = RetouchAtlasHostSlices {
                            extent: [edge_u32, edge_u32],
                            delta_f32: entry.delta_512.as_ref(),
                            mask_f32,
                            mask_u8: None,
                            body_mask_f32,
                            wocan_mask_f32: entry.wocan_512.as_deref(),
                            multihead_f32: entry.multihead_masks_512.as_deref(),
                            high_freq_f32: entry.high_freq_512.as_deref(),
                            use_f32_delta: false,
                        };
                        planned.push((atlas_key, desc, slices));
                    }
                }
                StageData::Sparse(patches) => {
                    for (patch_idx, patch) in patches.iter().enumerate() {
                        let [l, t, r, b] = patch.rect;
                        if r <= l || b <= t {
                            continue;
                        }
                        let pw = r - l;
                        let ph = b - t;
                        let (mode, deg, wk, sub_params, do_feather, mask_div_080) =
                            resolve_roi_blend(
                                stage_id,
                                degree,
                                wocan_keep,
                                sub,
                                patches.len(),
                                patch.body_mask.is_some(),
                                patch.wocan_mask.is_some(),
                                patch.multihead_masks.is_some(),
                                true,
                            );
                        let atlas_key =
                            splitmix_atlas_key(stag, 3, pw, ph, patch_idx as u64);
                        let desc = RetouchPatchDesc {
                            roi_rect: [l as i32, t as i32, r as i32, b as i32],
                            patch_extent: [pw, ph],
                            mode,
                            degree: deg,
                            wocan_keep: wk,
                            sub_params,
                            do_feather,
                            mask_alpha_div_080: mask_div_080,
                        };
                        let slices = RetouchAtlasHostSlices {
                            extent: [pw, ph],
                            delta_f32: patch.delta.as_slice(),
                            mask_f32: None,
                            mask_u8: None,
                            body_mask_f32: patch.body_mask.as_deref(),
                            wocan_mask_f32: patch.wocan_mask.as_deref(),
                            multihead_f32: patch.multihead_masks.as_deref(),
                            high_freq_f32: patch.high_freq_rgb.as_deref(),
                            use_f32_delta: false,
                        };
                        planned.push((atlas_key, desc, slices));
                    }
                }
            }
            if stage_domains(stage_idx).intersects(DomainMask::FACE_SKIN) && stage_idx != cw_idx {
                face_skin_modified = true;
            }
        }

        if stage_idx == lk_idx && face_skin_modified && !makeup_restored {
            if let (Some((mp_tag, mp_mask)), Some(base_rgb)) =
                (makeup_assets, cache.base_rgb_f32.as_deref())
            {
                let atlas_key = splitmix_atlas_key(*mp_tag, 4, base_w, base_h, 0);
                let desc = RetouchPatchDesc {
                    roi_rect: [0, 0, base_w as i32, base_h as i32],
                    patch_extent: [base_w, base_h],
                    mode: RetouchBlendMode::LerpEndpoint,
                    degree: 1.0,
                    wocan_keep: 0.0,
                    sub_params: [0.0; 4],
                    do_feather: false,
                    mask_alpha_div_080: false,
                };
                let slices = RetouchAtlasHostSlices {
                    extent: [base_w, base_h],
                    delta_f32: base_rgb,
                    mask_f32: Some(mp_mask.as_slice()),
                    mask_u8: None,
                    body_mask_f32: None,
                    wocan_mask_f32: None,
                    multihead_f32: None,
                    high_freq_f32: None,
                    use_f32_delta: false,
                };
                planned.push((atlas_key, desc, slices));
            }
            makeup_restored = true;
        }
    }

    let l3_tuple = live_l3.map(|f| (f.rgba.as_slice(), [f.width, f.height], l2_offset, !interactive));
    let [out_w, out_h] = display_extent.unwrap_or_else(|| live_l3
        .map(|f| [f.width, f.height])
        .unwrap_or([crop_rect_when_no_l3[2], crop_rect_when_no_l3[3]]));
    let l3_gpu_ms = live_l3.map_or(0.0, |f| f.gpu_ms);
    let keep_tex_arg = ng_op_info.and_then(|(after_op_index, ng_degree)| {
        let delta_kt = keep_texture.clamp(0.0, 1.0) - 0.5;
        (ng_degree > 1e-4 && delta_kt.abs() > 1e-3).then_some(GpuRetouchKeepTexture {
            after_op_index,
            ng_degree,
            keep_texture,
            face_mask_f32: None,
        })
    });

    let capture = trace::capture(cache, &planned, live_l3, [out_w, out_h], interactive)?;
    let keys: Vec<u64> = planned.iter().map(|(k, _, _)| *k).collect();
    let hits = engine.has_retouch_atlases(&keys);
    let make_ops = |include_cached: bool| -> Vec<GpuRetouchOp<'_>> {
        planned
            .iter()
            .zip(hits.iter())
            .map(|((key, desc, slices), &hit)| GpuRetouchOp {
                atlas_key: *key,
                desc: *desc,
                host_slices: if !include_cached && hit { None } else { Some(*slices) },
            })
            .collect()
    };

    let run_seq = |ops: &[GpuRetouchOp<'_>]| {
        engine.composite_retouch_sequence_rgba8_for_display(
            [base_w, base_h],
            &cache.base.rgba,
            ops,
            keep_tex_arg.as_ref(),
            RetouchColorSpace::CanonicalSrgb,
            l3_tuple,
            crop_rect_when_no_l3,
            display_extent,
        )
    };
    let ops = make_ops(false);
    let rgba = match run_seq(&ops) {
        Ok(buf) => buf,
        Err(err) if err.downcast_ref::<RetouchAtlasCacheMissError>().is_some() => {
            let full_ops = make_ops(true);
            run_seq(&full_ops)?
        }
        Err(err) => return Err(err),
    };

    trace::output(capture.as_deref(), &rgba)?;
    Ok(Frame {
        width: out_w,
        height: out_h,
        rgba,
        gpu_ms: l3_gpu_ms,
        mip: 0,
    })
}

#[cfg(not(feature = "wgpu-backend"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn execute_gpu_composite(
    _engine: &dyn pm_engine::RenderBackend,
    _cache: &Cache,
    _makeup_assets: Option<&(u64, Arc<Vec<f32>>)>,
    _strengths: &[f32; COUNT],
    _sub: SparseSubParams,
    _wocan_keep: f32,
    _keep_texture: f32,
    _view: View,
    _strict_upstream: bool,
    _live_l3: Option<&Frame>,
    _l2_offset: [u32; 2],
    _interactive: bool,
    _crop_rect_when_no_l3: [u32; 4],
    _display_extent: Option<[u32; 2]>,
) -> Result<Frame> {
    anyhow::bail!("GPU retouch compositor unavailable without wgpu-backend")
}

#[cfg(test)]
mod display_residual_tests {
    use super::*;

    #[test]
    fn cpu_model_input_preserves_gpu512_endpoint_and_matches_materialized_pixels() -> Result<()> {
        let (mut session, _, _) = crate::backend_tests::session(0, false);
        session.retouch.seed_test_preview_cache(96, 128);
        let params = AdjustParams::default();
        let mut bank = vec![0; 96 * 128 * 68];
        for pixel in bank.chunks_exact_mut(68) {
            pixel[3] = 255;
            pixel[12] = 255;
            pixel[15] = 255;
        }
        let analysis = Arc::new(crate::PhotoAnalysis {
            context: pm_ai::AIContext { faces: vec![pm_ai::Face {
                bbox: [24.0, 16.0, 72.0, 64.0], score: 1.0, kps: [[0.0; 2]; 5],
                landmarks: vec![], landmarks_194: None, pose_euler: None, skin_tone: [0.5; 3],
                person_id: None, instance_id: None,
                regions: Some(pm_ai::FaceRegions { eye_l: [36.0, 42.0, 4.0],
                    eye_r: [60.0, 42.0, 4.0], mouth: [0.0; 4] }),
            }], ..Default::default() },
            source_width: 96, source_height: 128, proxy_width: 96, proxy_height: 128,
            person_count: 1, face_mask_rgba: None, local_tone_bank: Some(bank),
            retouch_patches: vec![], slot_faces: [0, -1, -1, -1],
            person_previews: std::array::from_fn(|_| None), face_flows: vec![],
            face_smooth_flows: vec![], body_slim_flows: vec![], body_shaping_materials: vec![],
        });
        let cache = session.retouch.cache_mut(View::Preview).unwrap();
        cache.features = Some(features::Context::new(analysis, &params, (96, 128))?);
        let idx = StageId::Qyd.index();
        let rois = cache.features.as_ref().unwrap().rois(idx);
        assert!(!rois.is_empty(), "regression must exercise a real eye ROI");
        let full_roi_rects = rois.iter().map(|r| r.rect).collect();
        let delta: Arc<[f32]> = (0..27).map(|i| (i as f32 - 9.0) / 127.0).collect::<Vec<_>>().into();
        let entries = (0..rois.len()).map(|roi_idx| features::CachedFeatureDelta512 {
            roi_idx, edge: 3, delta_512: delta.clone(), mask_512: vec![1.0; 9].into(),
            wocan_512: Some(vec![0.25; 9].into()), multihead_masks_512: None, high_freq_512: None,
        }).collect();
        let mut strengths = [0.0; COUNT];
        strengths[idx] = 50.0;
        let sub = SparseSubParams::default();
        cache.stages[idx] = Some(Stage::new(feature_upstream_for_view_mode(
            &strengths, sub.wocan_keep, idx, View::Preview, true,
        ), StageData::Gpu512(Gpu512Batch { full_roi_rects, deltas: entries })));
        let tag = cache.stages[idx].as_ref().unwrap().gpu_tag;
        let original = vec![0.5; 96 * 128 * 3];
        let cancel = CancellationToken::default();
        let mut first = original.clone();
        apply_stage_to_cpu_input(cache, &mut first, idx, &strengths, sub, View::Preview, true, &cancel)?;
        assert_ne!(first, original, "regression must apply nonzero corrections");
        for _ in 0..2 {
            let stage = cache.stages[idx].as_ref().unwrap();
            assert_eq!(stage.gpu_tag, tag);
            let StageData::Gpu512(batch) = &stage.data else { panic!("CPU input changed GPU representation") };
            assert!(Arc::ptr_eq(&batch.deltas[0].delta_512, &delta));
            let mut repeated = original.clone();
            apply_stage_to_cpu_input(cache, &mut repeated, idx, &strengths, sub, View::Preview, true, &cancel)?;
            assert_eq!(first.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                repeated.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        }
        let mut stale = strengths;
        stale[StageId::Blemish.index()] = 50.0;
        assert!(apply_stage_to_cpu_input(cache, &mut original.clone(), idx, &stale, sub,
            View::Preview, true, &cancel).is_err());
        assert!(matches!(&cache.stages[idx].as_ref().unwrap().data, StageData::Gpu512(_)));
        assert_eq!(cache.stages[idx].as_ref().unwrap().gpu_tag, tag);
        materialize_gpu512_stages(cache, &strengths, None, &cancel)?;
        let mut reference = original;
        apply_single_stage_mem(&mut reference, 96, idx, &mut cache.stages[idx], &mut cache.skin_masks,
            &strengths, sub, View::Preview, true)?;
        assert_eq!(first.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            reference.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
        Ok(())
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn under_eye_gpu_blend_preserves_endpoint_support_and_explicit_wocan() {
        for sparse in [false, true] {
            for stage in [StageId::Hyq, StageId::Qyd] {
                for has_wocan in [false, true] {
                    for keep in [0.0, 0.5, 1.0] {
                        for strength in [0.0, 50.0, 100.0] {
                            let (mode, degree, wk, _, feather, div080) = resolve_roi_blend(
                                stage, strength, keep, SparseSubParams::default(), 1, false, has_wocan, false, sparse,
                            );
                            assert_eq!(mode, RetouchBlendMode::MaskSupportOnly);
                            assert_eq!(degree, strength / 100.0);
                            assert_eq!(wk, if has_wocan { keep } else { 0.0 });
                            assert!(!feather && !div080);
                        }
                    }
                }
            }
            for stage in [StageId::Qwc, StageId::HairSmooth, StageId::FaceSkinUnify, StageId::BodySkinUnify] {
                let (mode, _, _, _, _, div080) = resolve_roi_blend(
                    stage, 100.0, 1.0, SparseSubParams::default(), 1, false, stage == StageId::Qwc, false, sparse,
                );
                assert_eq!(mode, if stage == StageId::Qwc { RetouchBlendMode::WocanKeep } else { RetouchBlendMode::Standard });
                assert_eq!(div080, !sparse);
            }
            let (mode, _, _, _, _, div080) = resolve_roi_blend(StageId::BlemishMultiHead,
                100.0, 0.0, SparseSubParams::default(), 1, false, false, true, sparse);
            assert_eq!(mode, RetouchBlendMode::BlemishMultiHead);
            assert!(!div080);
        }
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn removal_gpu_blend_keeps_support_mask_and_beard_protection_for_direct_and_sparse() {
        for sparse in [false, true] {
            for stage in [StageId::TattooRemove, StageId::Qhq, StageId::Qhz] {
                let sub = SparseSubParams { huxu_protect: 1.0, ..Default::default() };
                let (mode, degree, _, params, feather, div080) = resolve_roi_blend(
                    stage, 100.0, 0.0, sub, 2, false, stage != StageId::TattooRemove, false, sparse,
                );
                assert_eq!(mode, if stage == StageId::TattooRemove {
                    RetouchBlendMode::MaskSupportOnly
                } else { RetouchBlendMode::QhqProtect });
                assert_eq!(degree, 1.0);
                assert!(!div080);
                assert_eq!(feather, stage == StageId::TattooRemove && !sparse);
                if stage != StageId::TattooRemove { assert_eq!(params[1], 1.0); }
            }
        }
    }

    #[cfg(feature = "wgpu-backend")]
    #[test]
    fn neutral_gray_body_gpu_selects_saturating_mode_for_direct_and_sparse_rois() {
        for sparse in [false, true] {
            let (mode, deg, _, _, _, div080) = resolve_roi_blend(
                StageId::BodyNeutralGray, 50.0, 0.0, SparseSubParams::default(), 1,
                sparse, false, false, sparse,
            );
            assert_eq!(mode, RetouchBlendMode::BodyNeutralGraySat);
            assert_eq!(deg, 0.5);
            assert!(!div080);
        }
    }

    #[test]
    fn four_windows_match_full_projection_at_odd_extents_and_signed_pixel_centers() -> Result<()> {
        let reference = [100, 100, 100, 91].repeat(6);
        let canonical = Frame {
            width: 3, height: 2,
            rgba: (0..6).flat_map(|i| {
                let delta = 10 + 2 * (i % 3) + 6 * (i / 3);
                [100 + delta, 100 - delta, 100, 233]
            }).collect(), gpu_ms: 0.0, mip: 0,
        };
        let source = Frame {
            width: 9, height: 7,
            rgba: (0..63).flat_map(|i| [40 + i, 160 - i, 90, i]).collect(),
            gpu_ms: 0.0, mip: 0,
        };
        let full = project_display_residual(&reference, &canonical, Frame {
            width: 9, height: 7, rgba: source.rgba.clone(), gpu_ms: 0.0, mip: 0,
        })?;
        let mut assembled = vec![0; source.rgba.len()];
        for [x, y, w, h] in [[0, 0, 4, 3], [4, 0, 5, 3], [0, 3, 4, 4], [4, 3, 5, 4]] {
            let tile = project_region_residual(&reference, &canonical, Frame {
                width: w, height: h, rgba: crop_rgba_slice(&source.rgba, 9, [x, y, w, h]),
                gpu_ms: 0.0, mip: 0,
            }, [9, 7], [x, y])?;
            for row in 0..h as usize {
                let to = ((y as usize + row) * 9 + x as usize) * 4;
                let from = row * w as usize * 4;
                assembled[to..to + w as usize * 4].copy_from_slice(&tile.rgba[from..from + w as usize * 4]);
            }
        }
        assert_eq!(assembled, full.rgba);
        for (i, pixel) in full.rgba.chunks_exact(4).enumerate() {
            let cx = ((i % 9) as f64 / 3.0 - 1.0 / 3.0).clamp(0.0, 2.0);
            let cy = ((i / 9) as f64 * 2.0 / 7.0 - 5.0 / 14.0).clamp(0.0, 1.0);
            let delta = (10.0 + 2.0 * cx + 6.0 * cy) as f32;
            assert_eq!(pixel, [
                (source.rgba[i * 4] as f32 + delta).round() as u8,
                (source.rgba[i * 4 + 1] as f32 - delta).round() as u8, 90, i as u8,
            ], "global pixel center {i}");
        }
        assert!(project_region_residual(&reference, &canonical, source, [9, 7], [1, 0]).is_err());
        Ok(())
    }

    #[test]
    fn signed_roi_correction_uses_pixel_centers_and_preserves_source_outside_support() -> Result<()> {
        let reference = [100, 100, 100, 255].repeat(3);
        let canonical = Frame {
            width: 3, height: 1,
            rgba: vec![100, 100, 100, 255, 120, 80, 100, 255, 100, 100, 100, 255],
            gpu_ms: 0.0, mip: 0,
        };
        let source = Frame {
            width: 6, height: 2,
            rgba: (0..12).flat_map(|i| [40 + i, 160 - i, 90, i]).collect(),
            gpu_ms: 0.0, mip: 0,
        };
        let original = source.rgba.clone();
        let got = project_display_residual(&reference, &canonical, source)?;
        // A canonical one-pixel ROI maps to a symmetric [0, 5, 15, 15, 5, 0] display field.
        for (i, pixel) in got.rgba.chunks_exact(4).enumerate() {
            let delta = [0, 5, 15, 15, 5, 0][i % 6];
            assert_eq!(pixel, [original[i * 4] + delta, original[i * 4 + 1] - delta, 90, i as u8]);
        }
        assert!(project_display_residual(&reference[..4], &canonical, got).is_err());
        Ok(())
    }
}

#[cfg(all(test, feature = "wgpu-backend"))]
mod output_resize_tests {
    use super::*;
    use pm_engine::{RenderBackend, WgpuBackend};

    #[test]
    fn unsupported_backend_rejects_display_resize() {
        let (session, _, _) = crate::backend_tests::session(0, false);
        let engine = session.engine.as_deref().unwrap();
        let error = engine.composite_retouch_sequence_rgba8_for_display(
            [2, 2], &[127; 16], &[], None, RetouchColorSpace::CanonicalSrgb,
            None, [0, 0, 2, 2], Some([1, 1]),
        ).unwrap_err();
        assert!(error.to_string().contains("final RGBA8 display resize"));
        for (display, live, expected) in [
            (None, None, "with keep_texture"),
            (Some([2, 2]), None, "with keep_texture"),
            (Some([1, 1]), Some((&[127u8; 4][..], [1, 1], [0, 0], true)), "with keep_texture"),
            (Some([2, 2]), Some((&[127u8; 4][..], [1, 1], [0, 0], true)), "final RGBA8 display resize"),
        ] {
            let error = engine.composite_retouch_sequence_rgba8_for_display(
                [2, 2], &[127; 16], &[], None, RetouchColorSpace::CanonicalSrgb,
                live, [0, 0, 2, 2], display,
            ).unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");
        }
    }

    fn pattern(w: u32, h: u32, kind: u32) -> Vec<u8> {
        (0..h).flat_map(|y| (0..w).flat_map(move |x| {
            match kind {
                0 => [17, 127, 251, 69],
                1 => {
                    let v = if (x + y) % 2 == 0 { 0 } else { 255 };
                    [v, 255 - v, v, 255 - v]
                }
                2 => [(x * 17) as u8, (y * 31) as u8, (x * 7 + y * 11) as u8, (x * 13 + y * 23) as u8],
                _ => std::array::from_fn(|c| {
                    let mut v = (y * w + x).wrapping_mul(0x9e3779b9).wrapping_add(c as u32 * 65537);
                    v ^= v >> 16;
                    v = v.wrapping_mul(0x85ebca6b);
                    (v >> 24) as u8
                }),
            }
        })).collect()
    }

    fn reference(rgba: Vec<u8>, source: [u32; 2], target: [u32; 2]) -> Vec<u8> {
        fit_frame_to(Frame { width: source[0], height: source[1], rgba, gpu_ms: 0.0, mip: 0 }, target[0], target[1]).rgba
    }

    fn compare(label: &str, got: &[u8], expected: &[u8]) {
        assert_eq!(got.len(), expected.len(), "{label} output byte count");
        let max = got.iter().zip(expected).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
        let different = got.iter().zip(expected).filter(|(a, b)| a != b).count();
        let abs_sum: u64 = got.iter().zip(expected).map(|(&a, &b)| u64::from(a.abs_diff(b))).sum();
        eprintln!("{label}: channels={} max_lsb={max} different={different} mean_abs={:.9}", got.len(), abs_sum as f64 / got.len() as f64);
        assert_eq!(max, 0, "{label} RGBA8 resize must match CPU bytes");
    }

    #[test]
    #[ignore = "requires an explicitly selected GPU; compares final byte-domain resize to the actual SDK CPU reference, no inference"]
    fn gpu_output_resize_matches_cpu_rgba8() -> Result<()> {
        let engine = WgpuBackend::new()?;
        eprintln!("gpu_output_resize device={:?} precision=RGBA8/f32 (no f16/TF32)", engine.backend_identity());
        let cases = [
            ([7, 5], [3, 2]), ([13, 17], [7, 11]), ([31, 19], [1, 7]),
            ([1, 17], [1, 5]), ([17, 1], [5, 1]), ([73, 41], [1, 1]),
            ([1, 1], [7, 9]), ([1, 7], [1, 19]), ([7, 1], [19, 1]),
            ([17, 13], [17, 7]), ([17, 13], [7, 13]),
            ([7, 5], [13, 11]), ([3, 11], [8, 4]),
            ([11, 3], [4, 8]), ([7, 5], [7, 5]), ([2, 2], [1, 1]),
            ([1365, 2048], [1027, 1540]),
        ];
        for (source, target) in cases {
            for kind in 0..4 {
                let bytes = pattern(source[0], source[1], kind);
                let got = engine.composite_retouch_sequence_rgba8_for_display(
                    source, &bytes, &[], None, RetouchColorSpace::CanonicalSrgb,
                    None, [0, 0, source[0], source[1]], Some(target),
                )?;
                compare(&format!("source={source:?} target={target:?} pattern={kind}"), &got,
                    &reference(bytes, source, target));
            }
        }
        for seed in 0..32 {
            let source = [1 + seed * 17 % 89, 1 + seed * 23 % 83];
            let target = [1 + seed * 29 % 97, 1 + seed * 31 % 91];
            for kind in 0..4 {
                let bytes = pattern(source[0], source[1], kind);
                let got = engine.composite_retouch_sequence_rgba8_for_display(
                    source, &bytes, &[], None, RetouchColorSpace::CanonicalSrgb,
                    None, [0, 0, source[0], source[1]], Some(target),
                )?;
                compare(&format!("sweep={seed} source={source:?} target={target:?} pattern={kind}"),
                    &got, &reference(bytes, source, target));
            }
        }
        // Crop and L3 output extents, not the full working canvas, define resize coordinates.
        let base = pattern(19, 13, 3);
        let cropped = crop_rgba_slice(&base, 19, [3, 2, 11, 7]);
        let got = engine.composite_retouch_sequence_rgba8_for_display(
            [19, 13], &base, &[], None, RetouchColorSpace::CanonicalSrgb,
            None, [3, 2, 11, 7], Some([5, 3]),
        )?;
        compare("crop", &got, &reference(cropped, [11, 7], [5, 3]));
        let l3 = pattern(11, 7, 2);
        let got = engine.composite_retouch_sequence_rgba8_for_display(
            [19, 13], &base, &[], None, RetouchColorSpace::CanonicalSrgb,
            Some((&l3, [11, 7], [3, 2], true)), [0, 0, 19, 13], Some([5, 3]),
        )?;
        compare("empty-op L3", &got, &reference(l3.clone(), [11, 7], [5, 3]));

        let delta: Vec<f32> = (0..19 * 13 * 3).map(|i| ((i % 23) as f32 - 11.0) / 510.0).collect();
        let desc = RetouchPatchDesc::standard([2, 1, 17, 12], [19, 13], 43.0);
        let mask_u8: Vec<u8> = (0..19 * 13).map(|i| (i * 17) as u8).collect();
        let mask_f32: Vec<f32> = mask_u8.iter().map(|&v| v as f32 / 255.0).collect();
        for color_space in [RetouchColorSpace::CanonicalSrgb, RetouchColorSpace::LinearSrgb] {
            for use_f32_delta in [false, true] {
                for mask in 0..3 {
                    let ops = [GpuRetouchOp { atlas_key: 0x5253495a45, desc, host_slices: Some(RetouchAtlasHostSlices {
                        extent: [19, 13], delta_f32: &delta,
                        mask_f32: (mask == 1).then_some(mask_f32.as_slice()),
                        mask_u8: (mask == 2).then_some(mask_u8.as_slice()),
                        body_mask_f32: None, wocan_mask_f32: None, multihead_f32: None,
                        high_freq_f32: None, use_f32_delta,
                    }) }];
                    for live in [None, Some((l3.as_slice(), [11, 7], [3, 2], true))] {
                        let native = engine.composite_retouch_sequence_rgba8_with_keep_texture(
                            [19, 13], &base, &ops, None, color_space, live, [3, 2, 11, 7],
                        )?;
                        let cached = [GpuRetouchOp { host_slices: None, ..ops[0] }];
                        for target in [[5, 3], [17, 11], [11, 7], [5, 11]] {
                            let got = engine.composite_retouch_sequence_rgba8_for_display(
                                [19, 13], &base, &cached, None, color_space,
                                live, [3, 2, 11, 7], Some(target),
                            )?;
                            compare(&format!("quantize-before-resize color={color_space:?} f32_atlas={use_f32_delta} mask={mask} L3={} target={target:?}", live.is_some()),
                                &got, &reference(native.clone(), [11, 7], target));
                        }
                    }
                }
            }
        }
        assert!(engine.composite_retouch_sequence_rgba8_for_display(
            [19, 13], &base, &[], None, RetouchColorSpace::CanonicalSrgb,
            None, [0, 0, 19, 13], Some([0, 1]),
        ).is_err());
        Ok(())
    }
}
