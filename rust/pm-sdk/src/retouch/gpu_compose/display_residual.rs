//! Canonical-to-display residual projection with HD ROI high-frequency restoration and flyaway suppression.

use anyhow::Result;
use rayon::prelude::*;

use super::hd_roi::{
    prepare_hd_rois, sample_hd_roi_masked, FlyawayGuide, HighResRoiDetail, PreparedHdRoi,
};
use crate::retouch::dsp;
use crate::retouch::features::{QYG_GLINT_ACT_HI, QYG_GLINT_ACT_LO, QYG_GLINT_ATTENUATION};
use crate::retouch::features::GarmentGuard;
use crate::Frame;

/// Project the canonical retouch correction, never the canonical image, onto a source-rendered base.
/// Both canvases cover the same transformed source bounds; pixel centers define the ROI mapping.
#[cfg(test)]
pub(in crate::retouch) fn project_display_residual(
    reference_rgba: &[u8],
    canonical: &Frame,
    source: Frame,
) -> Result<Frame> {
    project_display_residual_with_hd_rois(reference_rgba, None, canonical, source, &[], None, None)
}

pub(in crate::retouch) fn project_display_residual_with_hd_rois(
    reference_rgba: &[u8],
    l1_base_rgba: Option<&[u8]>,
    canonical: &Frame,
    source: Frame,
    hd_details: &[HighResRoiDetail<'_>],
    flyaway: Option<FlyawayGuide<'_>>,
    garment: Option<GarmentGuard<'_>>,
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
        garment,
    )
}

#[cfg(test)]
pub(in crate::retouch) fn project_region_residual(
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
        None,
    )
}

#[allow(clippy::too_many_arguments, dead_code)]
pub(in crate::retouch) fn project_region_residual_with_hd_rois(
    reference_rgba: &[u8],
    l1_base_rgba: Option<&[u8]>,
    canonical: &Frame,
    source: Frame,
    full_extent: [u32; 2],
    origin: [u32; 2],
    hd_details: &[HighResRoiDetail<'_>],
    flyaway: Option<FlyawayGuide<'_>>,
    garment: Option<GarmentGuard<'_>>,
) -> Result<Frame> {
    project_region_residual_with_prepared_hd_rois(
        reference_rgba,
        l1_base_rgba,
        canonical,
        source,
        full_extent,
        origin,
        hd_details,
        None,
        flyaway,
        garment,
    )
}

#[allow(clippy::too_many_arguments)]
pub(in crate::retouch) fn project_region_residual_with_prepared_hd_rois(
    reference_rgba: &[u8],
    l1_base_rgba: Option<&[u8]>,
    canonical: &Frame,
    mut source: Frame,
    full_extent: [u32; 2],
    origin: [u32; 2],
    hd_details: &[HighResRoiDetail<'_>],
    prepared_hd_rois: Option<&[PreparedHdRoi]>,
    flyaway: Option<FlyawayGuide<'_>>,
    garment: Option<GarmentGuard<'_>>,
) -> Result<Frame> {
    let (cw, ch) = (canonical.width as usize, canonical.height as usize);
    let (dw, dh) = (source.width as usize, source.height as usize);
    anyhow::ensure!(
        full_extent[0] > 0
            && full_extent[1] > 0
            && origin[0]
                .checked_add(source.width)
                .is_some_and(|end| end <= full_extent[0])
            && origin[1]
                .checked_add(source.height)
                .is_some_and(|end| end <= full_extent[1]),
        "retouch display region exceeds full canvas"
    );
    anyhow::ensure!(
        cw > 0 && ch > 0 && dw > 0 && dh > 0,
        "empty retouch display canvas"
    );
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
    let flyaway = flyaway.filter(|g| {
        !shrink && (scale_x < 0.999 || scale_y < 0.999) && g.coverage.len() == cw * ch
    });
    let owned_hd_rois: Vec<PreparedHdRoi>;
    let hd_rois: Vec<&PreparedHdRoi> = if !shrink && (scale_x < 0.999 || scale_y < 0.999) {
        let vis_cx0 = (origin[0] as f64 * scale_x) - 1.0;
        let vis_cy0 = (origin[1] as f64 * scale_y) - 1.0;
        let vis_cx1 = ((origin[0] + source.width) as f64 * scale_x) + 1.0;
        let vis_cy1 = ((origin[1] + source.height) as f64 * scale_y) + 1.0;
        if let Some(pre) = prepared_hd_rois {
            pre.iter()
                .filter(|roi| {
                    let [rl, rt, rr, rb] = roi.rect;
                    (rr as f64) >= vis_cx0
                        && (rl as f64) <= vis_cx1
                        && (rb as f64) >= vis_cy0
                        && (rt as f64) <= vis_cy1
                })
                .collect()
        } else {
            owned_hd_rois = prepare_hd_rois(hd_details, vis_cx0, vis_cy0, vis_cx1, vis_cy1);
            owned_hd_rois.iter().collect()
        }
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
                    (l as usize) < xs.end
                        && (r as usize) > xs.start
                        && (t as usize) < ys.end
                        && (b as usize) > ys.start
                });
                if !has_hd
                    && ys.clone().all(|sy| {
                        let bytes = (sy * cw + xs.start) * 4..(sy * cw + xs.end) * 4;
                        canonical.rgba[bytes.clone()] == reference_rgba[bytes]
                            && !flyaway.is_some_and(|g| {
                                g.coverage[sy * cw + xs.start..sy * cw + xs.end]
                                    .iter()
                                    .any(|a| *a != 0)
                            })
                    })
                {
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
    source
        .rgba
        .par_chunks_exact_mut(dw * 4)
        .enumerate()
        .for_each(|(y, row)| {
            let cy = (origin[1] as f64 + y as f64 + 0.5) * scale_y - 0.5;
            let (y0, y1) = (
                (origin[1] as f64 + y as f64) * scale_y,
                (origin[1] as f64 + y as f64 + 1.0) * scale_y,
            );
            for x in active_spans[y / TILE].iter().cloned().flatten() {
                let pixel = &mut row[x * 4..x * 4 + 4];
                let cx = (origin[0] as f64 + x as f64 + 0.5) * scale_x - 0.5;
                let veto = garment.as_ref().filter(|g| g.excluded(cx, cy));
                let delta_at = |sx: usize, sy: usize, c: usize| {
                    let i = sy * cw + sx;
                    let offset = i * 4 + c;
                    let delta = canonical.rgba[offset] as f32 - reference_rgba[offset] as f32;
                    delta - veto.map_or(0.0, |g| g.delta(i, c).clamp(delta.min(0.0), delta.max(0.0)))
                };
                if shrink {
                    let (x0, x1) = (
                        (origin[0] as f64 + x as f64) * scale_x,
                        (origin[0] as f64 + x as f64 + 1.0) * scale_x,
                    );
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
                                pixel[c] =
                                    (pixel[c] as f32 + delta).round().clamp(0.0, 255.0) as u8;
                            }
                        }
                    }
                    continue;
                }
                let mut hd_hf = [0.0f32; 3];
                let mut qyg_glint_gain = 0.0f32;
                let mut quzhi_core_gain = 0.0f32;
                for &roi in &hd_rois {
                    let [rl, rt, rr, rb] = roi.rect;
                    if let Some(nr) = &roi.native_rect {
                        let lx = cx - rl as f64 + 1.0;
                        let ly = cy - rt as f64 + 1.0;
                        if lx > 0.0
                            && lx < (roi.canon_pad_w - 1) as f64
                            && ly > 0.0
                            && ly < (roi.canon_pad_h - 1) as f64
                        {
                            let target = crate::retouch::features::CwV6::sample_rect_delta_f32(
                                &nr.delta_u8,
                                nr.rect,
                                nr.full,
                                full_extent,
                                origin[0] + x as u32,
                                origin[1] + y as u32,
                            );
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
                        continue;
                    }
                    let rw = (rr - rl) as f64;
                    let rh = (rb - rt) as f64;
                    let u = (cx + 0.5 - rl as f64) / rw;
                    let v = (cy + 0.5 - rt as f64) / rh;
                    if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
                        let disp_exceeds = (rw / scale_x).max(rh / scale_y) > roi.edge as f64;
                        let need_glint = roi.is_qyg_glint && disp_exceeds;
                        let need_quzhi = roi.is_quzhi_dark_core && disp_exceeds;
                        if !roi.has_super_res && !need_glint && !need_quzhi {
                            continue;
                        }
                        let target_unscaled = sample_hd_roi_masked(
                            &roi.delta,
                            &roi.mask,
                            roi.edge,
                            u,
                            v,
                            1.0,
                            roi.mask_div_080,
                        );
                        if roi.has_super_res {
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
                                hd_hf[c] += target_unscaled[c] * roi.degree - canon_d;
                            }
                        }
                        if need_glint {
                            let delta_y = dsp::luma(
                                target_unscaled[0],
                                target_unscaled[1],
                                target_unscaled[2],
                            );
                            let act_lo = QYG_GLINT_ACT_LO * 255.0;
                            let act_hi = QYG_GLINT_ACT_HI * 255.0;
                            if delta_y < -act_lo {
                                let act = dsp::smoothstep(act_lo, act_hi, -delta_y);
                                qyg_glint_gain =
                                    qyg_glint_gain.max(QYG_GLINT_ATTENUATION * act * roi.degree);
                            }
                        }
                        if need_quzhi {
                            let delta_y = dsp::luma(
                                target_unscaled[0],
                                target_unscaled[1],
                                target_unscaled[2],
                            );
                            if delta_y > 4.0 {
                                let act = dsp::smoothstep(4.0, 16.0, delta_y);
                                quzhi_core_gain = quzhi_core_gain.max(0.80 * act * roi.degree);
                            }
                        }
                    }
                }
                for c in 0..3 {
                    let need_ref = (hd_hf[c] != 0.0 && l1_base.is_some())
                        || qyg_glint_gain > 0.0
                        || quzhi_core_gain > 0.0;
                    let ref_c = if need_ref {
                        dsp::bilinear(cx, cy, cw, ch, |sx, sy| {
                            reference_rgba[(sy * cw + sx) * 4 + c] as f32
                        })
                    } else {
                        0.0
                    };
                    let hf = if hd_hf[c] != 0.0 {
                        if let Some(base_rgba) = l1_base {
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
                    let glint_suppress = if qyg_glint_gain > 0.0 {
                        let hf_disp = pixel[c] as f32 - ref_c;
                        if hf_disp > 0.0 {
                            -qyg_glint_gain * hf_disp
                        } else {
                            0.0
                        }
                    } else {
                        0.0
                    };
                    let canon_delta = dsp::bilinear(cx, cy, cw, ch, |sx, sy| delta_at(sx, sy, c));
                    let flyaway_delta = if let Some(g) = flyaway {
                        dsp::bilinear(cx, cy, cw, ch, |sx, sy| {
                            let i = sy * cw + sx;
                            (reference_rgba[i * 4 + c] as f32 - pixel[c] as f32)
                                * (g.coverage[i] as f32 * g.scale)
                        })
                    } else {
                        0.0
                    };
                    let quzhi_cancel = if quzhi_core_gain > 0.0 {
                        let clean_canon = ref_c + canon_delta;
                        let lifted = pixel[c] as f32 + canon_delta + hf;
                        let deficit = (clean_canon - lifted)
                            .max(0.0)
                            .min((ref_c - pixel[c] as f32).max(0.0));
                        quzhi_core_gain * deficit
                    } else {
                        0.0
                    };
                    let delta = canon_delta + flyaway_delta + hf + glint_suppress + quzhi_cancel;
                    pixel[c] = (pixel[c] as f32 + delta).round().clamp(0.0, 255.0) as u8;
                }
            }
        });
    Ok(source)
}
