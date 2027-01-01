//! High-resolution ROI delta preparation and high-frequency patch restoration.

use std::sync::Arc;

use pm_render_contract::gpu_abi::retouch_constants as blend;
use rayon::prelude::*;

use crate::retouch::dsp;
use crate::retouch::features::Context;
use crate::retouch::params::SparseSubParams;
use crate::retouch::registry::{ExecKind, StageId, COUNT};
use crate::retouch::{Cache, Gpu512Batch, StageData};

/// Source payload backing a [`HighResRoiDetail`].
#[derive(Clone, Copy)]
pub(in crate::retouch) enum HighResRoiSource<'a> {
    Gpu512(&'a Gpu512Batch, Option<&'a Context>),
    CwV6 {
        data: &'a crate::retouch::features::CwV6,
        canonical: [u32; 2],
    },
}

/// Reference to a high-resolution ROI delta batch (from `StageData::Gpu512`, `Stage::hd_batch`,
/// or native-HD `StageData::CwV6`) whose fine detail would otherwise be blurred when projected
/// through a smaller canonical canvas.
#[derive(Clone, Copy)]
pub(in crate::retouch) struct HighResRoiDetail<'a> {
    pub stage_id: StageId,
    pub source: HighResRoiSource<'a>,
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
        StageData::CwV6(cw) => {
            let full = cw.full_extent();
            let canonical = [cache.base.width, cache.base.height];
            let has_super_res = cw.has_active_faces()
                && canonical[0] > 0
                && canonical[1] > 0
                && (full[0] > canonical[0] || full[1] > canonical[1]);
            return has_super_res.then_some(HighResRoiDetail {
                stage_id,
                source: HighResRoiSource::CwV6 { data: cw, canonical },
                degree: deg,
                mask_div_080: false,
                feather_overlap: false,
                sub,
            });
        }
        // Only retained HD batches and the native lip residual add detail here.
        _ => return None,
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
        source: HighResRoiSource::Gpu512(batch, cache.features.as_ref()),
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
                    if !roi.has_super_res || roi.native_rect.is_some() {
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

/// Rectangular native-resolution ROI delta (`rw * rh * 3` in u8 units) located at `rect` inside `full`.
pub(in crate::retouch) struct PreparedNativeRect {
    pub(super) full: [u32; 2],
    pub(super) rect: [u32; 4],
    pub(super) delta_u8: Arc<[f32]>,
}

pub(in crate::retouch) struct PreparedHdRoi {
    pub(super) rect: [u32; 4],
    pub(super) edge: usize,
    pub(super) delta: Arc<[f32]>,
    pub(super) mask: Arc<[f32]>,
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
    /// Rectangular native-resolution ROI delta for native stages (`StageData::CwV6`).
    pub(super) native_rect: Option<PreparedNativeRect>,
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
        (m / blend::MASK_ALPHA_NORM).clamp(0.0, 1.0)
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
    let tx = (du / blend::ROI_FEATHER_FRACTION).clamp(0.0, 1.0);
    let ty = (dv / blend::ROI_FEATHER_FRACTION).clamp(0.0, 1.0);
    (tx * tx * (3.0 - 2.0 * tx)) * (ty * ty * (3.0 - 2.0 * ty))
}

#[inline]
fn rects_overlap(a: [u32; 4], b: [u32; 4]) -> bool {
    a[0].max(b[0]) < a[2].min(b[2]) && a[1].max(b[1]) < a[3].min(b[3])
}

/// Bake `BlemishMultiHead` tri-mask into an effective 512px delta matching
/// `stages.rs::apply_sparse_patch_row` and `retouch_composite.wgsl::MODE_BLEMISH_MULTIHEAD` 1:1.
fn bake_multihead_hd_delta(
    delta: &[f32],
    mm: &[f32],
    mask: &[f32],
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
        let mask_gate = dsp::smoothstep(blend::BLEMISH_MASK_START, blend::BLEMISH_MASK_END, mask[p]);
        if mask_gate <= 0.0 {
            continue;
        }
        let s = p * 3;
        let eff_p = crate::retouch::stages::blemish_coverage(&mm[s..s + 3], a_val, f_val) * mask_gate;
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
                    (m / blend::MASK_ALPHA_NORM).clamp(0.0, 1.0)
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

pub(in crate::retouch) fn prepare_hd_rois(
    details: &[HighResRoiDetail<'_>],
    vis_cx0: f64,
    vis_cy0: f64,
    vis_cx1: f64,
    vis_cy1: f64,
) -> Vec<PreparedHdRoi> {
    if details.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for hd in details {
        let (batch, context) = match hd.source {
            HighResRoiSource::Gpu512(batch, context) => (batch, context),
            HighResRoiSource::CwV6 { data, canonical } => {
                let full = data.full_extent();
                let sx = full[0] as f64 / canonical[0].max(1) as f64;
                let sy = full[1] as f64 / canonical[1].max(1) as f64;
                for (native_rect, delta_u8) in data.hd_face_deltas(hd.degree) {
                    let [nl, nt, nr, nb] = native_rect;
                    let cl = ((nl as f64 / sx).floor() as isize).clamp(0, canonical[0] as isize) as u32;
                    let ct = ((nt as f64 / sy).floor() as isize).clamp(0, canonical[1] as isize) as u32;
                    let cr = ((nr as f64 / sx).ceil() as isize).clamp(cl as isize, canonical[0] as isize) as u32;
                    let cb = ((nb as f64 / sy).ceil() as isize).clamp(ct as isize, canonical[1] as isize) as u32;
                    let rw = cr.saturating_sub(cl) as usize;
                    let rh = cb.saturating_sub(ct) as usize;
                    if rw == 0 || rh == 0 {
                        continue;
                    }
                    if (cr as f64) < vis_cx0
                        || (cl as f64) > vis_cx1
                        || (cb as f64) < vis_cy0
                        || (ct as f64) > vis_cy1
                    {
                        continue;
                    }
                    let pw = rw + 2;
                    let ph = rh + 2;
                    let mut canon_padded = vec![0.0f32; pw * ph * 3];
                    let delta_ref = delta_u8.as_ref();
                    canon_padded
                        .par_chunks_exact_mut(pw * 3)
                        .enumerate()
                        .skip(1)
                        .take(rh)
                        .for_each(|(py, row)| {
                            let gy = ct + (py - 1) as u32;
                            for px in 0..rw {
                                let d = crate::retouch::features::CwV6::sample_rect_delta_f32(
                                    delta_ref,
                                    native_rect,
                                    full,
                                    canonical,
                                    cl + px as u32,
                                    gy,
                                );
                                let dst = (px + 1) * 3;
                                row[dst] = d[0];
                                row[dst + 1] = d[1];
                                row[dst + 2] = d[2];
                            }
                        });
                    out.push(PreparedHdRoi {
                        rect: [cl, ct, cr, cb],
                        edge: 0,
                        delta: Arc::from([]),
                        mask: Arc::from([]),
                        degree: 1.0,
                        mask_div_080: false,
                        has_super_res: true,
                        is_qyg_glint: false,
                        is_quzhi_dark_core: false,
                        native_rect: Some(PreparedNativeRect {
                            full,
                            rect: native_rect,
                            delta_u8,
                        }),
                        canon_pad_w: pw,
                        canon_pad_h: ph,
                        canon_padded,
                    });
                }
                continue;
            }
        };
        let makeup = context.filter(|ctx| {
            ctx.is_makeup_protect_enabled()
                && crate::retouch::registry::is_makeup_protected_stage(hd.stage_id.index())
        });
        for (roi_idx, (entry, &rect)) in batch
            .deltas
            .iter()
            .zip(&batch.full_roi_rects)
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
            let (delta, mask, degree, div080): (Arc<[f32]>, Arc<[f32]>, f32, bool) =
                if hd.stage_id == StageId::FaceBlemish {
                    // Both sides of the HD residual use the same effective strength
                    // as the canonical GPU patch, regardless of makeup protection.
                    let degree = hd.degree * entry.role_scale(context, hd.stage_id);
                    if let Some(mm) = entry.multihead_masks_512.as_deref() {
                        let baked = bake_multihead_hd_delta(
                            entry.delta_512.as_ref(),
                            mm,
                            entry.mask_512.as_ref(),
                            entry.high_freq_512.as_deref(),
                            edge,
                            degree,
                            hd.sub,
                        );
                        (
                            Arc::from(baked),
                            Arc::from(vec![1.0f32; edge * edge]),
                            1.0,
                            false,
                        )
                    } else {
                        (
                            Arc::clone(&entry.delta_512),
                            Arc::clone(&entry.mask_512),
                            degree,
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
                        Arc::clone(&entry.delta_512),
                        Arc::from(eff_mask),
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
                        Arc::clone(&entry.delta_512),
                        Arc::from(eff_mask),
                        hd.degree,
                        false,
                    )
                } else if hd.feather_overlap {
                    let feathered = build_feathered_overlap_mask(
                        batch,
                        roi_idx,
                        hd.mask_div_080,
                        matches!(
                            hd.stage_id,
                            StageId::BodyBlemish | StageId::HairStrand | StageId::HairFlyaway
                        ),
                    );
                    (
                        Arc::clone(&entry.delta_512),
                        Arc::from(feathered),
                        hd.degree,
                        false,
                    )
                } else {
                    (
                        Arc::clone(&entry.delta_512),
                        Arc::clone(&entry.mask_512),
                        hd.degree,
                        hd.mask_div_080,
                    )
                };

            // Both terms of the HD residual must refer to the same protected
            // group. Otherwise the raw model detail reappears over restored makeup.
            let (mask, div080) = if let Some(ctx) = makeup {
                let mut retained = mask.to_vec();
                retained.par_chunks_exact_mut(edge).enumerate().for_each(|(y, row)| {
                    let cy = rt as f64 + (y as f64 + 0.5) * rh as f64 / edge as f64 - 0.5;
                    for (x, m) in row.iter_mut().enumerate() {
                        if *m <= 0. { continue; }
                        let cx = rl as f64 + (x as f64 + 0.5) * rw as f64 / edge as f64 - 0.5;
                        let protection = (ctx.makeup_protection(cx, cy) * 255.).round();
                        let alpha = if div080 { (*m / blend::MASK_ALPHA_NORM).clamp(0., 1.) } else { *m };
                        *m = if protection >= 255. { 0. } else { alpha * (1. - protection / 256.) };
                    }
                });
                (Arc::from(retained), false)
            } else {
                (mask, div080)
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
                native_rect: None,
                canon_pad_w: pw,
                canon_pad_h: ph,
                canon_padded,
            });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::retouch::stages::apply_sparse_patches;
    use crate::retouch::SparseDeltaPatch;

    #[test]
    fn multihead_blemish_feather_attenuates_smoothstep_004_to_045_in_hd_roi_and_cpu_sparse() {
        let mask_vals = [0.0_f32, 0.04, 0.14, 0.245, 0.28, 0.45, 0.90, 1.0, 0.02];
        let delta = vec![0.40_f32; mask_vals.len() * 3];
        let mm = vec![1.0_f32; mask_vals.len() * 3];
        let sub = SparseSubParams {
            blemish_acne: 1.0,
            blemish_spot: 1.0,
            ..SparseSubParams::default()
        };

        // 1) HD ROI baker (`bake_multihead_hd_delta`)
        let baked = bake_multihead_hd_delta(&delta, &mm, &mask_vals, None, 3, 1.0, sub);

        // 2) CPU sparse compositor (`stages.rs::apply_sparse_patches`)
        let patch = SparseDeltaPatch {
            rect: [0, 0, 3, 3],
            delta: delta.clone(),
            body_mask: Some(mask_vals.to_vec()),
            wocan_mask: None,
            multihead_masks: Some(mm),
            high_freq_rgb: None,
        };
        let mut rgb = vec![0.20_f32; mask_vals.len() * 3];
        apply_sparse_patches(&mut rgb, 3, StageId::FaceBlemish.index(), &[patch], 100.0, sub);

        for (i, &mv) in mask_vals.iter().enumerate() {
            let expected_gate = dsp::smoothstep(0.04, 0.45, mv);
            let expected_delta = if expected_gate > 1e-4 { 0.40 * expected_gate } else { 0.0 };
            assert!(
                (baked[i * 3] - expected_delta).abs() < 1e-6,
                "hd_roi mismatch at mask={mv}: got {}, expected {expected_delta}",
                baked[i * 3]
            );
            assert!(
                ((rgb[i * 3] - 0.20) - expected_delta).abs() < 1e-6,
                "stages.rs mismatch at mask={mv}: got {}, expected {expected_delta}",
                rgb[i * 3] - 0.20
            );
        }
        // Explicitly check feather boundaries: <=0.04 is zero, >=0.45 is full, midpoint ~0.5x.
        assert_eq!(baked[0], 0.0);
        assert_eq!(baked[3], 0.0);
        assert_eq!(baked[8 * 3], 0.0);
        assert!((baked[3 * 3] - 0.20).abs() < 1e-4, "midpoint mask=0.245 must be ~50%");
        assert!((baked[5 * 3] - 0.40).abs() < 1e-6, "mask=0.45 must be 100%");
    }

    #[test]
    fn cw_v6_native_hd_restoration_preserves_stripe_under_l3_with_zero_double_application() {
        use crate::retouch::features::CwV6;
        use crate::retouch::gpu_compose::project_region_residual_with_prepared_hd_rois;
        use crate::{CancellationToken, Frame};

        // Full native 32x16 image, canonical 8x4 (4x downscale). Mouth ROI [8, 4, 24, 12]
        // carries a crisp 1px vertical wrinkle fix (+40 u8) at native column x=10 (roi x=2).
        let full = [32u32, 16u32];
        let canonical_dim = [8u32, 4u32];
        let rect = [8u32, 4u32, 24u32, 12u32];
        let (rw, rh) = (16usize, 8usize);
        let roi_src = vec![100u8; rw * rh * 3];
        let mut delta_roi = vec![0.0_f32; rw * rh * 3];
        for y in 0..rh {
            for c in 0..3 {
                delta_roi[(y * rw + 2) * 3 + c] = 40.0;
            }
        }
        let cw = CwV6::synthetic_for_test(full, rect, roi_src, delta_roi);

        // Build L1 canonical base (100), L3 graded reference (150 -> gain = (150+12)/(100+12) ~= 1.446),
        // and canonical L2+L3 frame containing area-averaged CwV6 delta scaled by the same L3 gain.
        let l1_base = vec![100u8; (canonical_dim[0] * canonical_dim[1] * 4) as usize];
        let reference: Vec<u8> = (0..(canonical_dim[0] * canonical_dim[1]))
            .flat_map(|_| [150u8, 150, 150, 255])
            .collect();
        let mut l2_canon = Frame {
            width: canonical_dim[0],
            height: canonical_dim[1],
            rgba: l1_base.clone(),
            gpu_ms: 0.0,
            mip: 0,
        };
        cw.project(&mut l2_canon, canonical_dim, [0, 0], &CancellationToken::default())
            .unwrap();
        let gain = (150.0_f32 + 12.0) / (100.0_f32 + 12.0);
        let mut canon_rgba = reference.clone();
        for i in 0..(canonical_dim[0] * canonical_dim[1]) as usize {
            for c in 0..3 {
                let d_l2 = l2_canon.rgba[i * 4 + c] as f32 - 100.0;
                canon_rgba[i * 4 + c] = (150.0 + d_l2 * gain).round().clamp(0.0, 255.0) as u8;
            }
        }
        let canonical = Frame {
            width: canonical_dim[0],
            height: canonical_dim[1],
            rgba: canon_rgba,
            gpu_ms: 0.0,
            mip: 0,
        };

        let detail = HighResRoiDetail {
            stage_id: StageId::LipWrinkles,
            source: HighResRoiSource::CwV6 {
                data: &cw,
                canonical: canonical_dim,
            },
            degree: 1.0,
            mask_div_080: false,
            feather_overlap: false,
            sub: SparseSubParams::default(),
        };
        let prepared = prepare_hd_rois(
            &[detail],
            f64::NEG_INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::INFINITY,
        );
        assert_eq!(prepared.len(), 1);

        // Render full native 32x16 graded source (150) with CwV6 HD ROI restoration.
        let source = Frame {
            width: full[0],
            height: full[1],
            rgba: (0..(full[0] * full[1])).flat_map(|_| [150u8, 150, 150, 255]).collect(),
            gpu_ms: 0.0,
            mip: 0,
        };
        let out = project_region_residual_with_prepared_hd_rois(
            &reference,
            Some(&l1_base),
            &canonical,
            source,
            full,
            [0, 0],
            &[],
            Some(&prepared),
            None,
            None,
        )
        .unwrap();

        // Native stripe column x=10 inside y=4..12 must receive full L3-scaled +40 * gain ~= +58 u8
        // (150 + 58 = 208), NOT blurred +14 u8 and NOT double-applied +72 u8!
        let expected_stripe = (150.0 + 40.0 * gain).round() as u8;
        for y in 4..12usize {
            let px_stripe = out.rgba[(y * full[0] as usize + 10) * 4];
            let px_neighbor = out.rgba[(y * full[0] as usize + 11) * 4];
            let px_outside = out.rgba[(y * full[0] as usize + 2) * 4];
            assert!(
                px_stripe.abs_diff(expected_stripe) <= 1,
                "stripe at (10,{y}) expected ~{expected_stripe}, got {px_stripe}"
            );
            assert!(
                px_neighbor.abs_diff(150) <= 1,
                "adjacent non-stripe pixel (11,{y}) must stay ~150 (no blur/bleed), got {px_neighbor}"
            );
            assert_eq!(px_outside, 150, "outside ROI pixel must stay untouched");
        }
    }
}
