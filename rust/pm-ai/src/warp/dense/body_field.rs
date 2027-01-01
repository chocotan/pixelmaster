//! AI body-reshape stage lattice: post-processing of per-person flow fields on one canonical lattice.
//!
//! Raw `body_shaping_v1` flows are summed at the same point by `RawBodyScene`; this module smooths
//! each person's flow, applies head/hand protection and cross-person isolation, composes overlapping
//! people with a backward remap, feathers and bounds the frame border, and removes self-intersections.
//! The resulting per-stage field is handed to the scene as a [`SceneDisplacementLattice`].
//!
//! Units: every buffer is interleaved backward displacement in *source pixels* sampled on a lattice
//! of at most [`LATTICE_MAX_EDGE`] cells per side whose cell centers sit at
//! `(i + .5) * source / lattice - .5` — the same convention as the dense warp body grid.

use super::body_protect::{build_protection, BodyProtection, SILHOUETTE_RADIUS};
use super::jacobian::{enforce_corner_fold_and_convergence_guard, enforce_jacobian_safety_in_bbox};
use crate::analyzer::PhotoAnalysis;
use crate::body_shaping_scene::SceneDisplacementLattice;
use crate::body_shaping_v1::BodyShapingFlowField;
use anyhow::Result;
use rayon::prelude::*;

/// Same canonical body lattice as the dense body grid (`MAX_FIELD_EDGE`).
const LATTICE_MAX_EDGE: u32 = 768;
/// Crop-boundary smoothstep taper, in cells of the model's 256 grid.
const CROP_TAPER_CELLS: f32 = 4.0;
/// Outer frame feather band: `w = int(0.05 * min(W, H))`, base weight `sqrt(min(d, w) / w)`.
const FEATHER_BAND: f32 = 0.05;
/// Inner frame edge band (fraction of `min(W, H)`) subject to the strict edge-displacement bound.
const EDGE_BAND: f32 = 0.02;
/// Per-stage displacement bound at the inner boundary of the 2% frame band (fraction of `max(W, H)`).
/// Combined stage 1 + stage 2 stays safely below 2.0 px at 1536 long-edge.
const STAGE1_EDGE_LIMIT: f32 = 0.00070;
const STAGE2_EDGE_LIMIT: f32 = 0.00045;
/// Maximum spatial recovery slope (source px per source px from the 2% frame edge) so the border
/// bound never induces a Jacobian fold (`(1 - 0.35)^2 = 0.4225 > 0.30`) while returning to full
/// interior freedom within ~15% of the short edge.
const EDGE_RECOVER_SLOPE: f32 = 0.35;
/// Per-stage displacement cap (fraction of `min(W, H)`); stage 1 + stage 2 stay below 7.5 %.
const STAGE1_CAP: f32 = 0.045;
const STAGE2_CAP: f32 = 0.030;
/// Smoothing of each person's flow: Gaussian sigma in the 1024-px ROI space.
const SMOOTH_SIGMA_1024: f32 = 5.0;
/// Gaussian transition width (in 768-lattice cells) for attenuating cross-person flow leakage.
const NEIGHBOR_EXCLUSION_SIGMA_768: f32 = 3.0;

#[derive(Debug, Clone, Copy)]
pub(in crate::warp) enum BodyStage<'a> {
    First,
    /// Stage 2 composed over Stage 1 (`d(p) = d2(p) + d1(p + d2(p))`) and fold-guarded jointly.
    Second(Option<&'a SceneDisplacementLattice>),
}

impl BodyStage<'_> {
    fn cap_fraction(self) -> f32 {
        match self {
            Self::First => STAGE1_CAP,
            Self::Second(_) => STAGE2_CAP,
        }
    }

    fn edge_band_limit(self) -> f32 {
        match self {
            Self::First => STAGE1_EDGE_LIMIT,
            Self::Second(_) => STAGE2_EDGE_LIMIT,
        }
    }
}

/// Per-analysis lattice geometry, pose bounding boxes/identity, and shared head/hand protection mask.
pub(in crate::warp) struct BodyFieldContext {
    source: (u32, u32),
    lattice: (usize, usize),
    pose_bboxes: Vec<[f32; 4]>,
    pose_meta: Vec<(f32, Option<usize>)>,
    protect: Option<BodyProtection>,
    /// Extra flow smoothing strength `[0, 1]` driven by `body_fluency`.
    fluency_smooth: f32,
}

pub(in crate::warp) fn lattice_dims(sw: u32, sh: u32) -> (usize, usize) {
    let scale = (LATTICE_MAX_EDGE as f32 / sw.max(sh).max(1) as f32).min(1.0);
    (
        ((sw as f32 * scale).round() as usize).max(2),
        ((sh as f32 * scale).round() as usize).max(2),
    )
}

impl BodyFieldContext {
    #[allow(dead_code)]
    pub(in crate::warp) fn new(analysis: &PhotoAnalysis, bg_protect: bool) -> Self {
        Self::new_with_fluency(analysis, bg_protect, 0.0)
    }

    pub(in crate::warp) fn new_with_fluency(
        analysis: &PhotoAnalysis,
        bg_protect: bool,
        fluency_smooth: f32,
    ) -> Self {
        let source = (analysis.source_width.max(1), analysis.source_height.max(1));
        let lattice = lattice_dims(source.0, source.1);
        let pose_bboxes = analysis.context.poses.iter().map(|p| p.bbox).collect();
        let pose_meta = analysis
            .context
            .poses
            .iter()
            .map(|p| (p.score, p.face_index))
            .collect();
        Self {
            source,
            lattice,
            pose_bboxes,
            pose_meta,
            protect: build_protection(analysis, lattice.0, lattice.1, bg_protect),
            fluency_smooth: fluency_smooth.clamp(0.0, 1.0),
        }
    }

    /// Source pixel-center coordinate of a lattice cell center.
    #[inline]
    fn source_xy(&self, i: usize, j: usize) -> (f32, f32) {
        (
            (i as f32 + 0.5) * self.source.0 as f32 / self.lattice.0 as f32 - 0.5,
            (j as f32 + 0.5) * self.source.1 as f32 / self.lattice.1 as f32 - 0.5,
        )
    }
}

/// Post-processed displacement of one AI stage, or `None` when the stage has no active field.
/// When `stage` is `BodyStage::Second(Some(stage1))`, the returned lattice is the jointly
/// fold-guarded backward composition `d(p) = d2(p) + stage1(p + d2(p))`.
pub(in crate::warp) fn build_stage_lattice(
    fields: &[(usize, &BodyShapingFlowField, f32)],
    ctx: &BodyFieldContext,
    stage: BodyStage<'_>,
) -> Result<Option<SceneDisplacementLattice>> {
    if fields.is_empty() || fields.iter().all(|&(_, _, value)| value == 0.0) {
        return Ok(None);
    }
    let (lw, lh) = ctx.lattice;
    let (sw, sh) = ctx.source;
    let people = fields
        .par_iter()
        .map(|&(pose_index, field, value)| person_lattice(pose_index, field, value * 0.01_f32, ctx))
        .collect::<Result<Vec<_>>>()?;
    let mut merged = merge_people(people, ctx);
    let stage_cap = stage.cap_fraction() * sw.min(sh) as f32;
    cap_magnitude(&mut merged, stage_cap);
    feather_frame(&mut merged, ctx, stage, stage_cap);
    let (step_x, step_y) = (sw as f32 / lw as f32, sh as f32 / lh as f32);
    let guard = ctx.protect.as_ref();
    enforce_protected_fold_free(&mut merged, guard, lw, lh, step_x, step_y);
    if let BodyStage::Second(Some(stage1)) = stage {
        merged = compose_over_stage1(&stage1.xy, &merged, ctx);
        enforce_protected_fold_free(&mut merged, guard, lw, lh, step_x, step_y);
    }
    anyhow::ensure!(merged.iter().all(|v| v.is_finite()), "body stage lattice is not finite");
    Ok(Some(SceneDisplacementLattice {
        width: lw,
        height: lh,
        source_width: sw,
        source_height: sh,
        xy: merged,
    }))
}

/// Backward composition `d(p) = stage2(p) + stage1(p + stage2(p))` on the canonical lattice.
fn compose_over_stage1(stage1: &[f32], stage2: &[f32], ctx: &BodyFieldContext) -> Vec<f32> {
    let (lw, lh) = ctx.lattice;
    let (to_lx, to_ly) = (lw as f32 / ctx.source.0 as f32, lh as f32 / ctx.source.1 as f32);
    let mut out = vec![0.0f32; lw * lh * 2];
    out.par_chunks_mut(lw * 2).enumerate().for_each(|(j, row)| {
        for (i, cell) in row.chunks_exact_mut(2).enumerate() {
            let at = (j * lw + i) * 2;
            let (d2x, d2y) = (stage2[at], stage2[at + 1]);
            let (d1x, d1y) = bilinear(stage1, lw, lh, i as f32 + d2x * to_lx, j as f32 + d2y * to_ly);
            cell[0] = d2x + d1x;
            cell[1] = d2y + d1y;
        }
    });
    out
}

/// Jacobian relaxation + cell-corner guard on a source-pixel displacement lattice.
pub(super) fn enforce_fold_free(xy: &mut [f32], lw: usize, lh: usize, step_x: f32, step_y: f32) {
    enforce_jacobian_safety_in_bbox(xy, lw, lh, step_x, step_y, [0, 0, lw - 1, lh - 1]);
    enforce_corner_fold_and_convergence_guard(xy, lw, lh, step_x, step_y);
}

/// Fold-free guard that prevents symmetric harmonic relaxation from bleeding displacement back
/// into protected head/hand cores (`protect >= 0.90`). When bleeding occurs, protected cells are
/// re-pinned as a Dirichlet boundary and any resulting steep gradients on the unprotected side are
/// resolved via local 3x3 harmonic relaxation (which obeys the discrete maximum principle and
/// never propagates outward or increases displacement inside the protected core).
fn enforce_protected_fold_free(
    xy: &mut [f32],
    protection: Option<&BodyProtection>,
    lw: usize,
    lh: usize,
    step_x: f32,
    step_y: f32,
) {
    let Some(protection) = protection else {
        enforce_fold_free(xy, lw, lh, step_x, step_y);
        return;
    };
    let protect = protection.guard();
    const CORE_PROTECT: f32 = 0.90;
    let max_protected: Vec<f32> = xy
        .chunks_exact(2)
        .zip(protect)
        .map(|(c, &p)| if p >= CORE_PROTECT { c[0].hypot(c[1]) } else { f32::INFINITY })
        .collect();
    enforce_fold_free(xy, lw, lh, step_x, step_y);
    let mut bled = false;
    for (c, &lim) in xy.chunks_exact_mut(2).zip(&max_protected) {
        if lim.is_finite() {
            let mag = c[0].hypot(c[1]);
            if mag > lim + 1e-4 {
                let scale = if mag > 0.0 { lim / mag } else { 0.0 };
                c[0] *= scale;
                c[1] *= scale;
                bled = true;
            }
        }
    }
    if !bled || lw < 3 || lh < 3 {
        return;
    }
    let inv_sx = 1.0 / step_x.max(1e-3);
    let inv_sy = 1.0 / step_y.max(1e-3);
    let inv_2sx = 0.5 * inv_sx;
    let inv_2sy = 0.5 * inv_sy;
    let mut active = vec![false; lw * lh];
    let mut snap = vec![0.0f32; xy.len()];
    for pass in 0..48 {
        active.fill(false);
        let mut any_bad = false;
        for y in 0..lh - 1 {
            for x in 0..lw - 1 {
                let i00 = (y * lw + x) * 2;
                let i10 = i00 + 2;
                let i01 = ((y + 1) * lw + x) * 2;
                let i11 = i01 + 2;
                let ax0 = 1.0 + (xy[i10] - xy[i00]) * inv_sx;
                let bx0 = (xy[i10 + 1] - xy[i00 + 1]) * inv_sx;
                let ax1 = 1.0 + (xy[i11] - xy[i01]) * inv_sx;
                let bx1 = (xy[i11 + 1] - xy[i01 + 1]) * inv_sx;
                let ay0 = (xy[i01] - xy[i00]) * inv_sy;
                let by0 = 1.0 + (xy[i01 + 1] - xy[i00 + 1]) * inv_sy;
                let ay1 = (xy[i11] - xy[i10]) * inv_sy;
                let by1 = 1.0 + (xy[i11 + 1] - xy[i10 + 1]) * inv_sy;
                let corner_bad = (ax0 * by0 - ay0 * bx0) < 0.25
                    || (ax0 * by1 - ay1 * bx0) < 0.25
                    || (ax1 * by0 - ay0 * bx1) < 0.25
                    || (ax1 * by1 - ay1 * bx1) < 0.25;
                let central_bad = if x >= 1 && y >= 1 && x + 1 < lw && y + 1 < lh {
                    let il = (y * lw + x - 1) * 2;
                    let ir = (y * lw + x + 1) * 2;
                    let iu = ((y - 1) * lw + x) * 2;
                    let id = ((y + 1) * lw + x) * 2;
                    let ddx_dx = (xy[ir] - xy[il]) * inv_2sx;
                    let ddx_dy = (xy[id] - xy[iu]) * inv_2sy;
                    let ddy_dx = (xy[ir + 1] - xy[il + 1]) * inv_2sx;
                    let ddy_dy = (xy[id + 1] - xy[iu + 1]) * inv_2sy;
                    ((1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx) < 0.27
                } else {
                    false
                };
                if corner_bad || central_bad {
                    any_bad = true;
                    let y0 = y.saturating_sub(2);
                    let y1 = (y + 3).min(lh - 1);
                    let x0 = x.saturating_sub(2);
                    let x1 = (x + 3).min(lw - 1);
                    for yy in y0..=y1 {
                        for xx in x0..=x1 {
                            if protect[yy * lw + xx] < CORE_PROTECT {
                                active[yy * lw + xx] = true;
                            }
                        }
                    }
                }
            }
        }
        if !any_bad {
            return;
        }
        snap.copy_from_slice(xy);
        let damp = if pass >= 24 { 0.96_f32 } else { 1.0_f32 };
        for y in 0..lh {
            for x in 0..lw {
                let idx = y * lw + x;
                if !active[idx] {
                    continue;
                }
                let (mut sx, mut sy, mut cnt) = (0.0f32, 0.0f32, 0.0f32);
                for dy in -1isize..=1 {
                    let yy = (y as isize + dy).clamp(0, lh as isize - 1) as usize;
                    for dx in -1isize..=1 {
                        let xx = (x as isize + dx).clamp(0, lw as isize - 1) as usize;
                        let off = (yy * lw + xx) * 2;
                        sx += snap[off];
                        sy += snap[off + 1];
                        cnt += 1.0;
                    }
                }
                xy[idx * 2] = (sx / cnt) * damp;
                xy[idx * 2 + 1] = (sy / cnt) * damp;
            }
        }
    }
    // A tight background transition can fold again after re-pinning. If the
    // local pass budget is exhausted, run the shared convergence guard with
    // the protected cores fixed. Keep the pose-only and unprotected path intact.
    if protection.with_background.is_some() {
        let pins: Vec<u8> = max_protected.iter().map(|v| u8::from(v.is_finite())).collect();
        super::jacobian::enforce_corner_fold_and_convergence_guard_with_pin(
            xy, lw, lh, step_x, step_y, Some(&pins),
        );
    }
}

#[inline]
fn point_in_bbox(x: f32, y: f32, bbox: [f32; 4]) -> bool {
    x >= bbox[0] && x <= bbox[2] && y >= bbox[1] && y <= bbox[3]
}

#[inline]
fn bbox_overlap_ratio(own: [f32; 4], other: [f32; 4]) -> f32 {
    let ix = (own[2].min(other[2]) - own[0].max(other[0])).max(0.0);
    let iy = (own[3].min(other[3]) - own[1].max(other[1])).max(0.0);
    let other_area = (other[2] - other[0]).max(0.0) * (other[3] - other[1]).max(0.0);
    if other_area <= 1e-6 { 1.0 } else { (ix * iy) / other_area }
}

/// Smooth `[0, 1]` exclusion weight for cells inside another distinct person's bbox outside
/// `pose_index`'s own bbox, preventing a person's square model crop from leaking displacement
/// onto neighbors while ignoring low-confidence nested fragment detections of the same subject.
fn neighbor_exclusion_mask(pose_index: usize, ctx: &BodyFieldContext) -> Option<Vec<f32>> {
    if ctx.pose_bboxes.len() <= 1 || pose_index >= ctx.pose_bboxes.len() {
        return None;
    }
    let own = ctx.pose_bboxes[pose_index];
    let own_face = ctx.pose_meta.get(pose_index).and_then(|m| m.1);
    let neighbor_boxes: Vec<[f32; 4]> = ctx
        .pose_bboxes
        .iter()
        .enumerate()
        .filter(|&(other_idx, &bbox)| {
            if other_idx == pose_index {
                return false;
            }
            let (other_score, other_face) = ctx.pose_meta.get(other_idx).copied().unwrap_or((1.0, None));
            if let (Some(of), Some(nf)) = (own_face, other_face) {
                if of == nf {
                    return false;
                }
            }
            other_face.is_some() || (other_score >= 0.5 && bbox_overlap_ratio(own, bbox) < 0.60)
        })
        .map(|(_, &bbox)| bbox)
        .collect();
    if neighbor_boxes.is_empty() {
        return None;
    }
    let (lw, lh) = ctx.lattice;
    let mut excl = vec![0.0f32; lw * lh];
    let mut any = false;
    for j in 0..lh {
        for i in 0..lw {
            let (x, y) = ctx.source_xy(i, j);
            if point_in_bbox(x, y, own) {
                continue;
            }
            if neighbor_boxes.iter().any(|&bbox| point_in_bbox(x, y, bbox)) {
                excl[j * lw + i] = 1.0;
                any = true;
            }
        }
    }
    if !any {
        return None;
    }
    let sigma = NEIGHBOR_EXCLUSION_SIGMA_768 * (lw.max(lh) as f32 / LATTICE_MAX_EDGE as f32);
    gaussian_blur(&mut excl, lw, lh, 1, sigma);
    excl.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
    Some(excl)
}

/// One person: raw flow x gain, crop-edge taper, ROI smoothing, neighbor isolation, head/hand zeroing.
fn person_lattice(
    pose_index: usize,
    field: &BodyShapingFlowField,
    gain: f32,
    ctx: &BodyFieldContext,
) -> Result<Vec<f32>> {
    let (lw, lh) = ctx.lattice;
    let mut xy = vec![0.0f32; lw * lh * 2];
    xy.par_chunks_mut(lw * 2).enumerate().try_for_each(|(j, row)| -> Result<()> {
        for (i, cell) in row.chunks_exact_mut(2).enumerate() {
            let (x, y) = ctx.source_xy(i, j);
            let taper = field.crop_edge_weight(x, y, CROP_TAPER_CELLS);
            if taper <= 0.0 {
                continue;
            }
            let (dx, dy) = field.sample_source_displacement(x, y, 1.0)?;
            cell[0] = dx * gain * taper;
            cell[1] = dy * gain * taper;
        }
        Ok(())
    })?;
    // Crop side in lattice cells -> sigma of the 1024-space smoothing (boosted smoothly by body_fluency).
    let side_x = 256.0 * field.source_from_flow[0].abs() * lw as f32 / ctx.source.0 as f32;
    let side_y = 256.0 * field.source_from_flow[3].abs() * lh as f32 / ctx.source.1 as f32;
    let sigma_1024 = SMOOTH_SIGMA_1024 * (1.0 + 1.4 * ctx.fluency_smooth);
    gaussian_blur(&mut xy, lw, lh, 2, sigma_1024 / 1024.0 * side_x.max(side_y));
    if let Some(excl) = neighbor_exclusion_mask(pose_index, ctx) {
        for (cell, &e) in xy.chunks_exact_mut(2).zip(&excl) {
            let keep = 1.0 - e;
            cell[0] *= keep;
            cell[1] *= keep;
        }
    }
    if let Some(protect) = &ctx.protect {
        let (rx, ry) = (0.5 * lw as f32 / ctx.source.0 as f32, 0.5 * lh as f32 / ctx.source.1 as f32);
        let radius = SILHOUETTE_RADIUS as f32;
        for (i, cell) in xy.chunks_exact_mut(2).enumerate() {
            let mut p = protect.head_hand[i];
            if let Some(guard) = &protect.with_background {
                // The output silhouette can extend past the input silhouette.
                // Also sample the midpoint of the backward displacement, limited
                // to the boundary neighborhood. Do not relax head/hand locks.
                if guard[i] > p && (cell[0] != 0.0 || cell[1] != 0.0) {
                    let x = (i % lw) as f32 + (cell[0] * rx).clamp(-radius, radius);
                    let y = (i / lw) as f32 + (cell[1] * ry).clamp(-radius, radius);
                    let [mid] = sample_lattice(guard, lw, lh, x, y);
                    p = p.max(guard[i].min(mid));
                }
            }
            let keep = 1.0 - p;
            cell[0] *= keep;
            cell[1] *= keep;
        }
    }
    Ok(xy)
}

/// Multi-person composition: overlapping people are composed with a backward remap
/// (`d(p) = f(p) + acc(p + f(p))`) rather than summed at the same point.
fn merge_people(people: Vec<Vec<f32>>, ctx: &BodyFieldContext) -> Vec<f32> {
    let (lw, lh) = ctx.lattice;
    let mut people = people.into_iter();
    let mut acc = people.next().unwrap_or_else(|| vec![0.0; lw * lh * 2]);
    let (to_lx, to_ly) = (lw as f32 / ctx.source.0 as f32, lh as f32 / ctx.source.1 as f32);
    for next in people {
        let previous = acc.clone();
        acc.par_chunks_mut(lw * 2).enumerate().for_each(|(j, row)| {
            for (i, cell) in row.chunks_exact_mut(2).enumerate() {
                let at = (j * lw + i) * 2;
                let (fx, fy) = (next[at], next[at + 1]);
                let (ax, ay) = bilinear(&previous, lw, lh, i as f32 + fx * to_lx, j as f32 + fy * to_ly);
                cell[0] = fx + ax;
                cell[1] = fy + ay;
            }
        });
    }
    acc
}

fn bilinear(buf: &[f32], w: usize, h: usize, x: f32, y: f32) -> (f32, f32) {
    let [dx, dy] = sample_lattice(buf, w, h, x, y);
    (dx, dy)
}

/// Sample either an interleaved displacement or a scalar mask at clamped cell coordinates.
fn sample_lattice<const N: usize>(buf: &[f32], w: usize, h: usize, x: f32, y: f32) -> [f32; N] {
    let x = x.clamp(0.0, (w - 1) as f32);
    let y = y.clamp(0.0, (h - 1) as f32);
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (tx, ty) = (x - x0 as f32, y - y0 as f32);
    let at = |xx: usize, yy: usize, c: usize| buf[(yy * w + xx) * N + c];
    std::array::from_fn(|c| {
        let top = at(x0, y0, c) + (at(x1, y0, c) - at(x0, y0, c)) * tx;
        let bottom = at(x0, y1, c) + (at(x1, y1, c) - at(x0, y1, c)) * tx;
        top + (bottom - top) * ty
    })
}

/// Smooth saturation: identity up to `0.8 * cap`, then a tanh knee that never exceeds `cap`.
fn cap_magnitude(xy: &mut [f32], cap: f32) {
    let knee = 0.8 * cap;
    let span = cap - knee;
    xy.par_chunks_exact_mut(2).for_each(|cell| {
        let magnitude = cell[0].hypot(cell[1]);
        if magnitude > knee {
            let scale = (knee + span * ((magnitude - knee) / span).tanh()) / magnitude;
            cell[0] *= scale;
            cell[1] *= scale;
        }
    });
}

/// Frame-border feather (`w = 0.05 * min(W, H)`, `sqrt(min(d, w) / w)`) plus a slope-bounded
/// edge magnitude cap that guarantees the 2% frame band stays safely bounded without creating
/// Jacobian folds and leaves the interior completely untouched once the slope reaches `stage_cap`.
fn feather_frame(xy: &mut [f32], ctx: &BodyFieldContext, stage: BodyStage<'_>, stage_cap: f32) {
    let (lw, lh) = ctx.lattice;
    let (sw, sh) = (ctx.source.0 as f32, ctx.source.1 as f32);
    let band = ((FEATHER_BAND * lw.min(lh) as f32) as usize).max(1) as f32;
    let edge_d = (EDGE_BAND * lw.min(lh) as f32).max(1.0);
    let edge_limit = stage.edge_band_limit() * sw.max(sh);
    let cell = (sw / lw as f32).max(sh / lh as f32);
    xy.par_chunks_mut(lw * 2).enumerate().for_each(|(j, row)| {
        for (i, c) in row.chunks_exact_mut(2).enumerate() {
            let d = i.min(lw - 1 - i).min(j).min(lh - 1 - j) as f32;
            let limit = if d <= edge_d {
                edge_limit * (d / edge_d)
            } else {
                edge_limit + EDGE_RECOVER_SLOPE * (d - edge_d) * cell
            };
            if d >= band && limit >= stage_cap {
                continue;
            }
            let feather = if d < band { (d / band).sqrt() } else { 1.0 };
            let (mut dx, mut dy) = (c[0] * feather, c[1] * feather);
            if limit < stage_cap {
                let magnitude = dx.hypot(dy);
                if magnitude > limit {
                    let scale = if magnitude > 0.0 { limit / magnitude } else { 0.0 };
                    dx *= scale;
                    dy *= scale;
                }
            }
            c[0] = dx;
            c[1] = dy;
        }
    });
}

/// Separable Gaussian blur with clamped borders over `channels` interleaved planes.
pub(super) fn gaussian_blur(buf: &mut [f32], w: usize, h: usize, channels: usize, sigma: f32) {
    if sigma < 0.35 || w == 0 || h == 0 {
        return;
    }
    let radius = (3.0 * sigma).ceil() as usize;
    let mut kernel: Vec<f32> = (0..=2 * radius)
        .map(|k| {
            let d = k as f32 - radius as f32;
            (-0.5 * d * d / (sigma * sigma)).exp()
        })
        .collect();
    let total: f32 = kernel.iter().sum();
    kernel.iter_mut().for_each(|k| *k /= total);
    let row_len = w * channels;
    let mut tmp = vec![0.0f32; buf.len()];
    tmp.par_chunks_mut(row_len).zip(buf.par_chunks(row_len)).for_each(|(out, src)| {
        for x in 0..w {
            for c in 0..channels {
                let mut sum = 0.0;
                for (k, weight) in kernel.iter().enumerate() {
                    let xx = (x + k).saturating_sub(radius).min(w - 1);
                    sum += weight * src[xx * channels + c];
                }
                out[x * channels + c] = sum;
            }
        }
    });
    let source = tmp;
    buf.par_chunks_mut(row_len).enumerate().for_each(|(y, out)| {
        for (k, weight) in kernel.iter().enumerate() {
            let yy = (y + k).saturating_sub(radius).min(h - 1);
            let row = &source[yy * row_len..(yy + 1) * row_len];
            if k == 0 {
                out.iter_mut().zip(row).for_each(|(o, v)| *o = weight * v);
            } else {
                out.iter_mut().zip(row).for_each(|(o, v)| *o += weight * v);
            }
        }
    });
}
