//! High-resolution ROI delta preparation and high-frequency patch restoration.

use rayon::prelude::*;

use crate::retouch::dsp;
use crate::retouch::registry::{StageId, COUNT};
use crate::retouch::{Cache, Gpu512Batch, StageData};

/// Reference to a high-resolution `StageData::Gpu512` ROI batch (e.g. 1024px `StageId::Blemish`)
/// whose fine detail would otherwise be blurred when projected through a smaller canonical canvas.
#[derive(Clone, Copy)]
pub(in crate::retouch) struct HighResRoiDetail<'a> {
    pub batch: &'a Gpu512Batch,
    pub degree: f32,
    pub mask_div_080: bool,
}

#[derive(Clone, Copy)]
pub(in crate::retouch) struct FlyawayGuide<'a> {
    pub(super) coverage: &'a [u8],
    pub(super) scale: f32,
}

pub(in crate::retouch) fn flyaway_guide<'a>(
    cache: &'a Cache,
    strengths: &[f32; COUNT],
) -> Option<FlyawayGuide<'a>> {
    let i = StageId::Qsf.index();
    let scale = (strengths[i] / 100.).clamp(0., 1.) / 255.;
    if scale == 0. {
        return None;
    }
    let coverage = cache.stages[i].as_ref()?.flyaway_coverage.as_deref()?;
    Some(FlyawayGuide { coverage, scale })
}

/// Extract a single active high-res `StageData::Gpu512` ROI batch if its model edge exceeds its canonical ROI size.
pub(in crate::retouch) fn high_res_stage_detail<'a>(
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
pub(in crate::retouch) fn high_res_roi_details<'a>(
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
pub(in crate::retouch) fn add_hd_roi_hf_into_patch(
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
    pixels
        .par_chunks_exact_mut(edge * 3)
        .enumerate()
        .for_each(|(y, row)| {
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

pub(super) struct PreparedHdRoi<'a> {
    pub(super) rect: [u32; 4],
    pub(super) edge: usize,
    pub(super) delta: &'a [f32],
    pub(super) mask: &'a [f32],
    pub(super) degree: f32,
    pub(super) mask_div_080: bool,
    /// Canonical-resolution masked delta padded with a 1px zero border (`(rw + 2) x (rh + 2) x 3`).
    pub(super) canon_pad_w: usize,
    pub(super) canon_pad_h: usize,
    pub(super) canon_padded: Vec<f32>,
}

#[inline]
pub(super) fn sample_hd_roi_masked(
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

pub(super) fn prepare_hd_rois<'a>(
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
            if (rr as f64) < vis_cx0
                || (rl as f64) > vis_cx1
                || (rb as f64) < vis_cy0
                || (rt as f64) > vis_cy1
            {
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
