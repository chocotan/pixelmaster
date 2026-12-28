//! High-resolution ROI delta preparation and high-frequency patch restoration.

use std::borrow::Cow;

use rayon::prelude::*;

use crate::retouch::dsp;
use crate::retouch::params::SparseSubParams;
use crate::retouch::registry::{ExecKind, StageId, COUNT};
use crate::retouch::{Cache, Gpu512Batch, StageData};

/// Reference to a high-resolution ROI delta batch (from `StageData::Gpu512` or `Stage::hd_batch`)
/// whose fine detail would otherwise be blurred when projected through a smaller canonical canvas.
#[derive(Clone, Copy)]
pub(in crate::retouch) struct HighResRoiDetail<'a> {
    pub stage_id: StageId,
    pub batch: &'a Gpu512Batch,
    pub degree: f32,
    pub mask_div_080: bool,
    pub feather_overlap: bool,
    pub sub: SparseSubParams,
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
    let i = StageId::HairFlyaway.index();
    let scale = (strengths[i] / 100.).clamp(0., 1.) / 255.;
    if scale == 0. {
        return None;
    }
    let coverage = cache.stages[i].as_ref()?.flyaway_coverage.as_deref()?;
    Some(FlyawayGuide { coverage, scale })
}

/// Extract a single active high-res ROI batch if its model edge exceeds its canonical ROI size.
pub(in crate::retouch) fn high_res_stage_detail<'a>(
    cache: &'a Cache,
    stage_id: StageId,
    strengths: &[f32; COUNT],
    sub: SparseSubParams,
) -> Option<HighResRoiDetail<'a>> {
    let idx = stage_id.index();
    let degree = crate::retouch::registry::square_roi_degree(idx, strengths[idx]);
    let deg = (degree / 100.0).clamp(0.0, 1.0);
    if deg <= 0.0 {
        return None;
    }
    let stage = cache.stages[idx].as_ref()?;
    let batch = match &stage.data {
        StageData::Gpu512(batch) => batch,
        StageData::Sparse(_) => stage.hd_batch.as_ref()?,
        StageData::Full(_)
        | StageData::Textured(_)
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
        | StageData::HairSmooth(_)
        | StageData::Teeth(_)
        | StageData::Glasses(_)
        | StageData::Jawline(_) => return None,
    };
    let has_relevant = batch.deltas.iter().zip(&batch.full_roi_rects).any(|(d, r)| {
        let rw = r[2].saturating_sub(r[0]);
        let rh = r[3].saturating_sub(r[1]);
        rw > 0 && rh > 0 && (d.edge as u32 > rw.max(rh) || matches!(stage_id, StageId::FaceDeoil | StageId::FaceMole))
    });
    let normalize_multi_roi = matches!(
        stage_id.spec().exec,
        ExecKind::RoiPatch {
            normalize_multi_roi: true,
            ..
        }
    );
    let feather_overlap = (normalize_multi_roi || matches!(stage_id, StageId::HairFlyaway | StageId::HairStrand))
        && batch.deltas.len() > 1;
    has_relevant.then_some(HighResRoiDetail {
        stage_id,
        batch,
        degree: deg,
        mask_div_080: !matches!(
            stage_id,
            StageId::FaceBlemish
                | StageId::NasolabialFolds
                | StageId::EyeDarkCircles
                | StageId::EyeBag
                | StageId::LipWrinkles
                | StageId::EyelidEnhance
                | StageId::TeethRepair
                | StageId::HairFlyaway
                | StageId::HairStrand
                | StageId::FaceDeoil
                | StageId::FaceMole
                | StageId::BodyBlemish
        ),
        feather_overlap,
        sub,
    })
}

/// Extract all active super-resolved ROI delta batches in `EXEC_ORDER`.
pub(in crate::retouch) fn high_res_roi_details<'a>(
    cache: &'a Cache,
    strengths: &[f32; COUNT],
    sub: SparseSubParams,
) -> Vec<HighResRoiDetail<'a>> {
    let mut details = Vec::new();
    for stage_id in [
        StageId::FaceBlemish,
        StageId::FaceMole,
        StageId::EyeDarkCircles,
        StageId::EyeBag,
        StageId::FaceDeoil,
        StageId::LipWrinkles,
        StageId::BodyBlemish,
        StageId::HandVeins,
        StageId::HandNeutral,
        StageId::FootVeins,
        StageId::EyeRedness,
        StageId::EyeWhiten,
        StageId::EyelidEnhance,
        StageId::TeethRepair,
        StageId::TeethBlemish,
        StageId::TeethEdge,
        StageId::HairStrand,
    ] {
        if let Some(detail) = high_res_stage_detail(cache, stage_id, strengths, sub) {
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
                    if !roi.has_super_res {
                        continue;
                    }
                    let [rl, rt, rr, rb] = roi.rect;
                    let u = (cx + 0.5 - rl as f64) / (rr - rl) as f64;
                    let v = (cy + 0.5 - rt as f64) / (rb - rt) as f64;
                    if (0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v) {
                        let target = sample_hd_roi_masked(
                            &roi.delta,
                            &roi.mask,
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
    pub(super) delta: Cow<'a, [f32]>,
    pub(super) mask: Cow<'a, [f32]>,
    pub(super) degree: f32,
    pub(super) mask_div_080: bool,
    /// True when the model grid (`edge`) exceeds canonical ROI size and restores `(D_hd - D_canon)`.
    pub(super) has_super_res: bool,
    /// True for `StageId::FaceDeoil`: applies asymmetric HD `+HF` micro-glint attenuation on display/export
    /// pixels when display ROI extent exceeds `edge`.
    pub(super) is_qyg_glint: bool,
    /// True for `StageId::FaceMole`: cancels downsampled `-HF` dark-core residue on high-res moles
    /// when display ROI extent exceeds `edge`.
    pub(super) is_quzhi_dark_core: bool,
    /// Canonical-resolution masked delta padded with a 1px zero border (`(rw + 2) x (rh + 2) x 3`),
    /// empty when `!has_super_res`.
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

#[inline]
fn feather_uv(u: f32, v: f32) -> f32 {
    let du = u.min(1.0 - u);
    let dv = v.min(1.0 - v);
    let tx = (du / 0.12).clamp(0.0, 1.0);
    let ty = (dv / 0.12).clamp(0.0, 1.0);
    (tx * tx * (3.0 - 2.0 * tx)) * (ty * ty * (3.0 - 2.0 * ty))
}

#[inline]
fn rects_overlap(a: [u32; 4], b: [u32; 4]) -> bool {
    a[0].max(b[0]) < a[2].min(b[2]) && a[1].max(b[1]) < a[3].min(b[3])
}

/// Bake `BlemishMultiHead` tri-mask into an effective 512px delta matching
/// `stages.rs::apply_sparse_patch_row` 1:1.
fn bake_multihead_hd_delta(
    delta: &[f32],
    mm: &[f32],
    _hf: Option<&[f32]>,
    edge: usize,
    deg: f32,
    sub: SparseSubParams,
) -> Vec<f32> {
    let n = edge * edge;
    let a_val = sub.blemish_acne.clamp(0.0, 1.0);
    let f_val = sub.blemish_spot.clamp(0.0, 1.0);
    let mut baked = vec![0.0f32; n * 3];
    for p in 0..n {
        let s = p * 3;
        let bm = mm[s];
        let am = mm[s + 1];
        let fm = mm[s + 2];
        let base_u = am.max(fm);
        let rem = (bm - base_u).max(0.0);
        let raw_p = ((am * a_val).max(fm * f_val) + rem * (a_val * f_val)).clamp(0.0, 1.0);
        let db_t = ((raw_p - 0.12) / 0.14).clamp(0.0, 1.0);
        let eff_p = raw_p * (db_t * db_t * (3.0 - 2.0 * db_t));
        let alpha = (deg * eff_p).clamp(0.0, 1.0);
        if alpha > 1e-4 {
            baked[s] = delta[s] * alpha;
            baked[s + 1] = delta[s + 1] * alpha;
            baked[s + 2] = delta[s + 2] * alpha;
        }
    }
    baked
}

/// Build an effective 512px mask for a tiled `BodyBlemish` ROI with 12% edge feathering and
/// partition-of-unity overlap normalization matching `overlap.rs::normalize_overlapping_patches`.
fn build_feathered_overlap_mask(
    batch: &Gpu512Batch,
    roi_idx: usize,
    mask_div_080: bool,
    support_only: bool,
) -> Vec<f32> {
    let entry = &batch.deltas[roi_idx];
    let rect = batch.full_roi_rects[roi_idx];
    let [rl, rt, rr, rb] = rect;
    let rw = (rr - rl) as f64;
    let rh = (rb - rt) as f64;
    let edge = entry.edge;
    let raw_mask = entry.mask_512.as_ref();
    let neighbors: Vec<usize> = (0..batch.deltas.len())
        .filter(|&j| j != roi_idx && rects_overlap(rect, batch.full_roi_rects[j]))
        .collect();
    let mut out = vec![0.0f32; edge * edge];
    out.par_chunks_exact_mut(edge)
        .enumerate()
        .for_each(|(py, row)| {
            let v = (py as f64 + 0.5) / edge as f64;
            let cy = rt as f64 + v * rh;
            let base = py * edge;
            for px in 0..edge {
                let m = raw_mask[base + px];
                if m <= 0.0 {
                    continue;
                }
                let alpha = if support_only {
                    1.0
                } else if mask_div_080 {
                    (m / 0.80).clamp(0.0, 1.0)
                } else {
                    m.clamp(0.0, 1.0)
                };
                let u = (px as f64 + 0.5) / edge as f64;
                let w_self = feather_uv(u as f32, v as f32);
                if w_self <= 0.0 {
                    continue;
                }
                let mut w_sum = w_self;
                if !neighbors.is_empty() {
                    let cx = rl as f64 + u * rw;
                    for &j in &neighbors {
                        let [nl, nt, nr, nb] = batch.full_roi_rects[j];
                        if cx < nl as f64 || cx >= nr as f64 || cy < nt as f64 || cy >= nb as f64 {
                            continue;
                        }
                        let nu = (cx - nl as f64) / (nr - nl) as f64;
                        let nv = (cy - nt as f64) / (nb - nt) as f64;
                        let n_entry = &batch.deltas[j];
                        let n_edge = n_entry.edge;
                        let nx = ((nu * n_edge as f64).floor() as isize)
                            .clamp(0, n_edge as isize - 1) as usize;
                        let ny = ((nv * n_edge as f64).floor() as isize)
                            .clamp(0, n_edge as isize - 1) as usize;
                        if n_entry.mask_512[ny * n_edge + nx] > 0.0 {
                            w_sum += feather_uv(nu as f32, nv as f32);
                        }
                    }
                }
                row[px] = alpha * (w_self / w_sum.max(1.0));
            }
        });
    out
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
        for (roi_idx, (entry, &rect)) in hd
            .batch
            .deltas
            .iter()
            .zip(&hd.batch.full_roi_rects)
            .enumerate()
        {
            let [rl, rt, rr, rb] = rect;
            let rw = rr.saturating_sub(rl) as usize;
            let rh = rb.saturating_sub(rt) as usize;
            let is_qyg_glint = hd.stage_id == StageId::FaceDeoil;
            let is_quzhi_dark_core = hd.stage_id == StageId::FaceMole;
            let has_super_res = entry.edge > rw.max(rh);
            if rw == 0 || rh == 0 || (!has_super_res && !is_qyg_glint && !is_quzhi_dark_core) {
                continue;
            }
            if (rr as f64) < vis_cx0
                || (rl as f64) > vis_cx1
                || (rb as f64) < vis_cy0
                || (rt as f64) > vis_cy1
            {
                continue;
            }
            let edge = entry.edge;
            let (delta, mask, degree, div080): (Cow<'a, [f32]>, Cow<'a, [f32]>, f32, bool) =
                if hd.stage_id == StageId::FaceBlemish {
                    if let Some(mm) = entry.multihead_masks_512.as_deref() {
                        let baked = bake_multihead_hd_delta(
                            entry.delta_512.as_ref(),
                            mm,
                            entry.high_freq_512.as_deref(),
                            edge,
                            hd.degree,
                            hd.sub,
                        );
                        (
                            Cow::Owned(baked),
                            Cow::Owned(vec![1.0f32; edge * edge]),
                            1.0,
                            false,
                        )
                    } else {
                        (
                            Cow::Borrowed(entry.delta_512.as_ref()),
                            Cow::Borrowed(entry.mask_512.as_ref()),
                            hd.degree,
                            hd.mask_div_080,
                        )
                    }
                } else if matches!(hd.stage_id, StageId::EyeDarkCircles | StageId::EyeBag) {
                    let wk = hd.sub.wocan_keep.clamp(0.0, 1.0);
                    let w_src = (wk > 0.0).then_some(entry.wocan_512.as_deref()).flatten();
                    let eff_mask: Vec<f32> = entry
                        .mask_512
                        .iter()
                        .enumerate()
                        .map(|(i, &m)| {
                            if m <= 0.0 {
                                0.0
                            } else if let Some(w) = w_src {
                                (1.0 - wk * w[i].clamp(0.0, 1.0)).clamp(0.0, 1.0)
                            } else {
                                1.0
                            }
                        })
                        .collect();
                    (
                        Cow::Borrowed(entry.delta_512.as_ref()),
                        Cow::Owned(eff_mask),
                        hd.degree,
                        false,
                    )
                } else if matches!(
                    hd.stage_id,
                    StageId::EyelidEnhance
                        | StageId::TeethRepair
                        | StageId::FaceDeoil
                        | StageId::FaceMole
                        | StageId::LipWrinkles
                ) || (matches!(
                    hd.stage_id,
                    StageId::BodyBlemish | StageId::HairStrand | StageId::HairFlyaway
                ) && !hd.feather_overlap)
                {
                    let eff_mask: Vec<f32> = entry
                        .mask_512
                        .iter()
                        .map(|&m| if m > 0.0 { 1.0 } else { 0.0 })
                        .collect();
                    (
                        Cow::Borrowed(entry.delta_512.as_ref()),
                        Cow::Owned(eff_mask),
                        hd.degree,
                        false,
                    )
                } else if hd.feather_overlap {
                    let feathered = build_feathered_overlap_mask(
                        hd.batch,
                        roi_idx,
                        hd.mask_div_080,
                        matches!(
                            hd.stage_id,
                            StageId::BodyBlemish | StageId::HairStrand | StageId::HairFlyaway
                        ),
                    );
                    (
                        Cow::Borrowed(entry.delta_512.as_ref()),
                        Cow::Owned(feathered),
                        hd.degree,
                        false,
                    )
                } else {
                    (
                        Cow::Borrowed(entry.delta_512.as_ref()),
                        Cow::Borrowed(entry.mask_512.as_ref()),
                        hd.degree,
                        hd.mask_div_080,
                    )
                };

            let (pw, ph, canon_padded) = if has_super_res {
                let pw = rw + 2;
                let ph = rh + 2;
                let mut padded = vec![0.0f32; pw * ph * 3];
                let delta_ref = delta.as_ref();
                let mask_ref = mask.as_ref();
                padded
                    .par_chunks_exact_mut(pw * 3)
                    .enumerate()
                    .skip(1)
                    .take(rh)
                    .for_each(|(py, row)| {
                        let v = ((py - 1) as f64 + 0.5) / rh as f64;
                        for px in 0..rw {
                            let u = (px as f64 + 0.5) / rw as f64;
                            let d = sample_hd_roi_masked(
                                delta_ref, mask_ref, edge, u, v, degree, div080,
                            );
                            let dst = (px + 1) * 3;
                            row[dst] = d[0];
                            row[dst + 1] = d[1];
                            row[dst + 2] = d[2];
                        }
                    });
                (pw, ph, padded)
            } else {
                (0, 0, Vec::new())
            };
            out.push(PreparedHdRoi {
                rect,
                edge,
                delta,
                mask,
                degree,
                mask_div_080: div080,
                has_super_res,
                is_qyg_glint,
                is_quzhi_dark_core,
                canon_pad_w: pw,
                canon_pad_h: ph,
                canon_padded,
            });
        }
    }
    out
}
