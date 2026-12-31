use std::collections::VecDeque;

use anyhow::Result;
use pm_ai::body_parser::LocalToneSemantic as Sem;
use rayon::prelude::*;

use crate::retouch::dsp::{box_blur_gray_2d, dilate_blur_2d, smoothstep};
use crate::retouch::features::rois::{eye_sclera_and_iris_core, SemanticPoint};
use crate::retouch::features::{Context, MaskMode, Roi};
use crate::retouch::guards::{
    face_landmarks_in_roi, rasterize_eyelash_rim_protection,
    rasterize_strict_mole_landmark_protection,
};

type Checkpoint<'a> = &'a (dyn Fn() -> Result<()> + Sync);

#[derive(Clone, Copy)]
struct RoiGrid { x0: u32, y0: u32, rw: usize, rh: usize, edge: usize }

impl RoiGrid {
    fn new(rect: [u32; 4], origin: [u32; 2], edge: usize) -> Self {
        Self { x0: rect[0] + origin[0], y0: rect[1] + origin[1], rw: (rect[2] - rect[0]) as usize, rh: (rect[3] - rect[1]) as usize, edge }
    }
    #[inline]
    fn x(self, ix: usize) -> f64 { self.x0 as f64 + (ix as f64 + 0.5) * self.rw as f64 / self.edge as f64 - 0.5 }
    #[inline]
    fn y(self, iy: usize) -> f64 { self.y0 as f64 + (iy as f64 + 0.5) * self.rh as f64 / self.edge as f64 - 0.5 }

    fn proxy_half_extent(self, context: &Context, x: f64, y: f64) -> [f32; 2] {
        let dx = self.rw as f64 / (2.0 * self.edge as f64);
        let dy = self.rh as f64 / (2.0 * self.edge as f64);
        let left = context.output_to_warped_source(x - dx, y);
        let right = context.output_to_warped_source(x + dx, y);
        let top = context.output_to_warped_source(x, y - dy);
        let bottom = context.output_to_warped_source(x, y + dy);
        let a = &context.analysis;
        let span = |i: usize| (right[i] - left[i]).abs() + (bottom[i] - top[i]).abs();
        [
            (span(0) * 0.5 * a.proxy_width as f64 / a.source_width as f64) as f32,
            (span(1) * 0.5 * a.proxy_height as f64 / a.source_height as f64) as f32,
        ]
    }
}

fn sample_pair_grid(
    context: &Context, rect: [u32; 4], edge: usize, checkpoint: Checkpoint<'_>,
    sample_px: impl Fn(&SemanticPoint<'_>) -> (f32, f32) + Sync,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let grid = RoiGrid::new(rect, context.origin, edge);
    let (mut a, mut b) = (vec![0.0f32; edge * edge], vec![0.0f32; edge * edge]);
    a.par_chunks_exact_mut(edge).zip(b.par_chunks_exact_mut(edge))
        .enumerate().try_for_each(|(y, (ra, rb))| -> Result<()> {
            checkpoint()?;
            let py = grid.y(y);
            for x in 0..edge {
                let (va, vb) = sample_px(&context.semantic_point(grid.x(x), py));
                ra[x] = va;
                rb[x] = vb;
            }
            Ok(())
        })?;
    Ok((a, b))
}

#[inline]
fn sample_eyelid_semantics(point: &SemanticPoint<'_>, slot: usize) -> (f32, f32, f32, f32) {
    (
        point.mask(slot, Sem::FaceSkin as usize),
        point.mask(slot, Sem::EyeWhite as usize),
        point.mask(slot, Sem::Iris as usize),
        point.mask(slot, Sem::Brows as usize),
    )
}

#[inline]
pub(super) fn eyelid_crease_excluded(point: &SemanticPoint<'_>, slot: usize, max_sclera: f32, max_iris: f32) -> bool {
    let (face_skin, sclera, iris, brow) = sample_eyelid_semantics(point, slot);
    sclera > max_sclera || iris > max_iris || brow > 0.45 || face_skin < 0.15
}

#[inline]
fn eyelid_crease_keep(
    point: &SemanticPoint<'_>, slot: usize, base: f32, max_sclera: f32, max_iris: f32, eye_lo: f32,
) -> Option<f32> {
    let (face_skin, sclera, iris, brow) = sample_eyelid_semantics(point, slot);
    if sclera > max_sclera || iris > max_iris || brow > 0.45 || face_skin < 0.15 { return None; }
    let skin_pos = smoothstep(0.15, 0.50, face_skin);
    let eye_excl = smoothstep(eye_lo, max_sclera, sclera.max(iris));
    let brow_excl = smoothstep(0.18, 0.45, brow);
    Some(base * skin_pos * (1.0 - eye_excl) * (1.0 - brow_excl))
}

/// Training-aligned upper-eyelid crease soft elliptical arc band matching
/// `gen_eyelid_full_dataset.py` (`center=(128,135), axes=(56,25), 202..338 deg`,
/// dilated 21x13 + Gaussian sigma=4.5 in 256x256 space), aligned to the face eye axis
/// and gated away from sclera/iris/eyebrows.
pub(super) fn sample_eyelid_crease(
    context: &Context, roi: Roi, rect: [u32; 4], edge: usize, checkpoint: Checkpoint<'_>,
) -> Result<Vec<f32>> {
    let grid = RoiGrid::new(rect, context.origin, edge);
    let [cos_a, sin_a] = context.eye_axis_in_output(roi.slot);
    let scale = edge as f32 / 256.0;
    let (cx, cy, ax, ay) = (edge as f32 * 0.5, edge as f32 * (135.0 / 256.0), 56.0 * scale, 25.0 * scale);
    let arc_pts: [[f32; 2]; 49] = std::array::from_fn(|k| {
        let rad = (202.0 + (338.0 - 202.0) * (k as f32 / 48.0)).to_radians();
        [ax * rad.cos(), ay * rad.sin()]
    });
    let (inv_rx, inv_ry) = (1.0 / (10.5 * scale).max(1.0), 1.0 / (6.5 * scale).max(1.0));
    let blur_r = (4.5 * scale).round().clamp(1.0, 8.0) as usize;
    let mut raw_arc = vec![0.0f32; edge * edge];
    raw_arc.par_chunks_exact_mut(edge).enumerate().try_for_each(|(y, row)| -> Result<()> {
        checkpoint()?;
        let (dy0, py) = ((y as f32 + 0.5) - cy, grid.y(y));
        for (x, dst) in row.iter_mut().enumerate() {
            let dx0 = (x as f32 + 0.5) - cx;
            let (lx, ly) = (dx0 * cos_a + dy0 * sin_a, -dx0 * sin_a + dy0 * cos_a);
            if lx.abs() > ax + 24.0 * scale || ly > 16.0 * scale || ly < -(ay + 24.0 * scale) { continue; }
            let best_e2 = arc_pts.iter().fold(f32::INFINITY, |acc, pt| {
                let (ex, ey) = ((lx - pt[0]) * inv_rx, (ly - pt[1]) * inv_ry);
                acc.min(ex * ex + ey * ey)
            });
            if best_e2 >= 4.0 { continue; }
            let point = context.semantic_point(grid.x(x), py);
            let Some(skin_keep) = eyelid_crease_keep(&point, roi.slot, 1.0, 0.18, 0.12, 0.04) else { continue };
            if skin_keep <= 1e-4 { continue; }
            let band = if best_e2 <= 1.0 { 1.0 } else {
                let d = best_e2.sqrt() - 1.0;
                (-0.5 * d * d * 2.2).exp()
            };
            *dst = (band * skin_keep).clamp(0.0, 1.0);
        }
        Ok(())
    })?;
    let mut mask = box_blur_gray_2d(&raw_arc, edge, blur_r);
    // Re-apply positive face-skin and hard sclera/iris/brow exclusion after blur.
    mask.par_chunks_exact_mut(edge).enumerate().try_for_each(|(y, row)| -> Result<()> {
        checkpoint()?;
        let py = grid.y(y);
        for (x, v) in row.iter_mut().enumerate() {
            let c = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
            if c < (1.0 / 255.0) { *v = 0.0; continue; }
            let point = context.semantic_point(grid.x(x), py);
            *v = eyelid_crease_keep(&point, roi.slot, c, 0.12, 0.08, 0.02).map_or(0.0, |g| {
                let g = g.clamp(0.0, 1.0);
                if g < (1.0 / 255.0) { 0.0 } else { g }
            });
        }
        Ok(())
    })?;
    Ok(mask)
}

pub(super) fn sample_tattoo_body_skin(
    context: &Context, roi: Roi, rect: [u32; 4], edge: usize, checkpoint: Checkpoint<'_>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    sample_pair_grid(context, rect, edge, checkpoint, |point| {
        let person = point.mask(roi.slot, Sem::WholePerson as usize);
        let clothes = point.mask(roi.slot, Sem::Clothes as usize);
        let hair = point.mask(roi.slot, Sem::Hair as usize);
        let face = point.mask(roi.slot, Sem::AllFace as usize);
        let body = point.mask(roi.slot, Sem::BodySkin as usize);
        let skin = (body * (1.0 - (face * 1.25).clamp(0.0, 1.0))).clamp(0.0, 1.0);
        let excl = clothes.max(hair).max(face).max((1.0 - person.max(body)).clamp(0.0, 1.0));
        (skin, excl)
    })
}

/// Strictly fill interior enclosed black-ink holes inside naked body skin (`BodySkin \ AllFace`)
/// while never expanding into clothes, cuffs, hair, face, or background.
pub(super) fn tattoo_fill_ink_holes(mask: &[f32], tattoo_excl_roi: &[f32], edge: usize) -> Vec<f32> {
    let n = edge * edge;
    let (mut outside, mut queue) = (vec![false; n], VecDeque::with_capacity(edge * 4));
    let is_skin = |idx: usize| mask[idx] >= 0.22;
    let is_excl = |idx: usize| tattoo_excl_roi[idx] >= 0.32;
    for i in 0..n {
        let (x, y) = (i % edge, i / edge);
        if (x == 0 || y == 0 || x + 1 == edge || y + 1 == edge || is_excl(i)) && !is_skin(i) {
            outside[i] = true;
            queue.push_back(i);
        }
    }
    while let Some(idx) = queue.pop_front() {
        let (x, y) = (idx % edge, idx / edge);
        for (nx, ny) in [(x.wrapping_sub(1), y), (x + 1, y), (x, y.wrapping_sub(1)), (x, y + 1)] {
            if nx < edge && ny < edge {
                let ni = ny * edge + nx;
                if !outside[ni] && !is_skin(ni) {
                    outside[ni] = true;
                    queue.push_back(ni);
                }
            }
        }
    }
    let (mut is_hole, mut filled) = (vec![false; n], mask.to_vec());
    for i in 0..n {
        if !is_skin(i) && !outside[i] && !is_excl(i) { is_hole[i] = true; filled[i] = 1.0; }
    }
    let closed = dilate_blur_2d(&filled, edge, 2, 1);
    (0..n).map(|i| {
        let excl = tattoo_excl_roi[i];
        if excl >= 0.25 { return 0.0; }
        let cand = if is_hole[i] { 1.0 } else if !outside[i] && mask[i] == 0.0 { closed[i] } else { mask[i] };
        let v = (cand * (1.0 - (excl / 0.25).clamp(0.0, 1.0))).clamp(0.0, 1.0);
        if v < (1.0 / 255.0) { 0.0 } else { v }
    }).collect()
}

pub(super) struct MakeupRemovalChannels {
    all_face: Vec<f32>,
    strict_prot: Vec<f32>,
    eyes_slit: Vec<f32>,
    hair: Vec<f32>,
    open_eye_px: usize,
}

/// Sample full-face makeup-removal channels matching `gen_plump_makeup_hd10k.py::build_masks_from_probs`:
/// allows cheeks/brows/lids/lips/contour/blush while strictly protecting sclera, iris, teeth,
/// oral cavity, closed-eye slits, and hair, with zero `makeup_protection()` suppression.
pub(super) fn sample_makeup_removal(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
    checkpoint: Checkpoint<'_>,
) -> Result<MakeupRemovalChannels> {
    let grid = RoiGrid::new(rect, context.origin, edge);
    let n = edge * edge;
    let mut all_face = vec![0.0f32; n];
    let mut strict_prot = vec![0.0f32; n];
    let mut eyes_slit = vec![0.0f32; n];
    let mut hair = vec![0.0f32; n];
    let open_eye_px = std::sync::atomic::AtomicUsize::new(0);
    all_face
        .par_chunks_exact_mut(edge)
        .zip(strict_prot.par_chunks_exact_mut(edge))
        .zip(eyes_slit.par_chunks_exact_mut(edge))
        .zip(hair.par_chunks_exact_mut(edge))
        .enumerate()
        .try_for_each(|(y, (((af_r, sp_r), es_r), hr_r))| -> Result<()> {
            checkpoint()?;
            let py = grid.y(y);
            let mut row_open = 0usize;
            for x in 0..edge {
                let pt = context.semantic_point(grid.x(x), py);
                let ew = pt.mask(roi.slot, Sem::EyeWhite as usize);
                let ir = pt.mask(roi.slot, Sem::Iris as usize);
                if ew + ir >= 0.30 {
                    row_open += 1;
                }
                af_r[x] = pt.mask(roi.slot, Sem::AllFace as usize);
                sp_r[x] = ew
                    .max(ir)
                    .max(pt.mask(roi.slot, Sem::Teeth as usize))
                    .max(pt.mask(roi.slot, Sem::OralCavity as usize));
                es_r[x] = pt.mask(roi.slot, Sem::Eyes as usize);
                hr_r[x] = pt.mask(roi.slot, Sem::Hair as usize);
            }
            if row_open > 0 {
                open_eye_px.fetch_add(row_open, std::sync::atomic::Ordering::Relaxed);
            }
            Ok(())
        })?;
    Ok(MakeupRemovalChannels {
        all_face,
        strict_prot,
        eyes_slit,
        hair,
        open_eye_px: open_eye_px.into_inner(),
    })
}

pub(super) fn build_makeup_removal_mask(ch: &MakeupRemovalChannels, edge: usize) -> Vec<f32> {
    let n = edge * edge;
    let open_thr = ((160.0 * (edge as f64 / 512.0).powi(2)).round() as usize).max(16);
    let closed_eyes = ch.open_eye_px < open_thr;
    let ((strict_dil, hair_prot), eyes_dil) = rayon::join(
        || {
            rayon::join(
                || dilate_blur_2d(&ch.strict_prot, edge, 2, 1),
                || dilate_blur_2d(&ch.hair, edge, 1, 1),
            )
        },
        || {
            if closed_eyes {
                Some(dilate_blur_2d(&ch.eyes_slit, edge, 4, 2))
            } else {
                None
            }
        },
    );
    (0..n)
        .map(|i| {
            let mut excl = (strict_dil[i] * 1.25).clamp(0.0, 1.0);
            let eye_excl = match &eyes_dil {
                Some(ed) => (ed[i] * 1.20).clamp(0.0, 1.0),
                None => (ch.eyes_slit[i] * 0.90).clamp(0.0, 1.0),
            };
            excl = excl.max(eye_excl);
            let v = (ch.all_face[i] * (1.0 - excl) * (1.0 - hair_prot[i].clamp(0.0, 1.0)))
                .clamp(0.0, 1.0);
            if v < (1.0 / 255.0) { 0.0 } else { v }
        })
        .collect()
}

pub(super) fn sample_prot_dilation(
    context: &Context, roi: Roi, rect: [u32; 4], edge: usize, checkpoint: Checkpoint<'_>,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
    let sample = |point: &SemanticPoint<'_>| {
        let skin = point.mask(roi.slot, roi.semantic).clamp(0.0, 1.0);
        (skin, point.protection(roi.slot))
    };
    let standard = || -> Result<_> {
        let (skin, prot) = sample_pair_grid(context, rect, edge, checkpoint, sample)?;
        Ok((skin, prot, Vec::new()))
    };
    if roi.mode != MaskMode::BlemishVisibleEyeSafe { return standard(); }
    let [l, t, r, b] = context.raw_bounds[roi.slot][1];
    if r <= l || b <= t { return standard(); }
    let grid = RoiGrid::new(rect, context.origin, edge);
    // Reuse local scale along warped rows for both the proxy read bounds and each model cell.
    const STEP: usize = 16;
    let columns = edge.div_ceil(STEP);
    let mut extents = vec![[0.0; 2]; columns * edge];
    extents.par_chunks_exact_mut(columns).enumerate().try_for_each(|(y, row)| -> Result<()> {
        checkpoint()?;
        for (i, extent) in row.iter_mut().enumerate() {
            let x = (i * STEP + STEP / 2).min(edge - 1);
            *extent = grid.proxy_half_extent(context, grid.x(x), grid.y(y));
        }
        Ok(())
    })?;
    // Read one model and one standard-canvas interpolation footprint, plus the proxy neighbor.
    let support = 2.0 * (1.0 + edge as f32 / grid.rw.min(grid.rh) as f32);
    let pad = |axis: usize| {
        let half = extents.iter().map(|v| v[axis]).fold(0.0, f32::max);
        ((half * support).ceil() as usize).saturating_add(1)
    };
    let (dx, dy) = (pad(0), pad(1));
    let w = context.analysis.proxy_width as usize;
    let h = context.analysis.proxy_height as usize;
    let (l, t) = (l.saturating_sub(dx), t.saturating_sub(dy));
    let (r, b) = (r.saturating_add(dx).min(w), b.saturating_add(dy).min(h));
    let candidates = context.face_occluders([l, t, r, b]);
    if candidates.is_empty() { return standard(); }
    let mut proxy = vec![0.0; (r - l) * (b - t)];
    proxy.par_chunks_exact_mut(r - l).enumerate().try_for_each(|(y, row)| -> Result<()> {
        checkpoint()?;
        for (x, value) in row.iter_mut().enumerate() {
            *value = context.face_occlusion_pixel(roi.slot, &candidates, (t + y) * w + l + x);
        }
        Ok(())
    })?;
    if !proxy.iter().any(|&v| v > 0.0) { return standard(); }
    let coverage = |p: usize| {
        let (x, y) = (p % w, p / w);
        if x < l || x >= r || y < t || y >= b { return 0.0; }
        proxy[(y - t) * (r - l) + x - l]
    };
    let mut skin = vec![0.0; edge * edge];
    let mut prot = vec![0.0; edge * edge];
    let mut occlusion = vec![0.0; edge * edge];
    skin.par_chunks_exact_mut(edge).zip(prot.par_chunks_exact_mut(edge))
        .zip(occlusion.par_chunks_exact_mut(edge)).enumerate()
        .try_for_each(|(y, ((s, p), o))| -> Result<()> {
            checkpoint()?;
            let py = grid.y(y);
            for x in 0..edge {
                let half_extent = extents[y * columns + x / STEP];
                let point = context.semantic_point(grid.x(x), py);
                (s[x], p[x]) = sample(&point);
                // Zero skin can still border an allowed sample during bilinear compositing.
                o[x] = point.face_occlusion(&coverage, half_extent);
            }
            Ok(())
        })?;
    Ok((skin, prot, occlusion))
}

fn protect_occlusion(occlusion: &[f32], rect: [u32; 4], edge: usize) -> Vec<f32> {
    if !occlusion.iter().any(|&p| p > 0.0) { return Vec::new(); }
    let mut protected = dilate_blur_2d(occlusion, edge, 1, 0);
    let [l, t, r, b] = rect;
    let (rw, rh) = ((r - l) as usize, (b - t) as usize);
    if edge > rw.max(rh) {
        // HD subtracts a second bilinear sample via the standard canvas. Protect just its taps.
        let canvas_taps = |i: usize, size: usize| {
            let start = i as f64 * size as f64 / edge as f64 - 0.5;
            let end = (i + 1) as f64 * size as f64 / edge as f64 - 0.5;
            start.floor() as usize..=(end.ceil() as usize).min(size - 1)
        };
        let model_taps = |i: usize, size: usize| {
            let p = (i as f64 + 0.5) * edge as f64 / size as f64 - 0.5;
            [p.floor() as usize, p.ceil() as usize]
        };
        for (i, &p) in occlusion.iter().enumerate() {
            if p < 1.0 { continue; }
            for cy in canvas_taps(i / edge, rh) {
                for cx in canvas_taps(i % edge, rw) {
                    for y in model_taps(cy, rh) {
                        for x in model_taps(cx, rw) { protected[y * edge + x] = 1.0; }
                    }
                }
            }
        }
    }
    protected
}

pub(super) fn apply_prot_dilation(
    context: &Context, roi: Roi, rect: [u32; 4], edge: usize, raw_skin: &[f32], raw_prot: &[f32],
    occlusion: &[f32],
) -> Vec<f32> {
    let strict = roi.mode == MaskMode::StrictMole;
    let eye_safe = roi.mode == MaskMode::BlemishVisibleEyeSafe;
    let occlusion = protect_occlusion(occlusion, rect, edge);
    // Scale morphology radii proportionally with model edge so 1024px stages keep full physical protection width.
    let edge_scale = (edge as f32 / 512.0).max(1.0);
    let dil_r = (3.0 * edge_scale).round() as usize;
    let blur_r = (2.0 * edge_scale).round() as usize;
    let prot_dil = dilate_blur_2d(raw_prot, edge, dil_r, blur_r);
    let lm_prot = if strict || eye_safe {
        face_landmarks_in_roi(context, roi, rect, edge).map(|lm| {
            if strict {
                rasterize_strict_mole_landmark_protection(&lm, edge)
            } else {
                rasterize_eyelash_rim_protection(&lm, edge)
            }
        })
    } else {
        None
    };
    let scale = if strict { 1.38 } else { 1.35 };
    (0..edge * edge).map(|i| {
        let lash_rim = lm_prot.as_ref().map_or(0.0, |v| v[i]);
        // Hard-zero `mask_512` on lash rims and low-confidence eye/brow protection zones so
        // `FaceBlemishNet`'s discontinuous `(skin > 0.0)` step never fires on lash tips.
        if eye_safe && (lash_rim >= 0.35 || prot_dil[i] >= 0.30 || raw_prot[i] >= 0.30) {
            return 0.0;
        }
        let p_seg = (prot_dil[i] * scale).clamp(0.0, 1.0);
        let p = p_seg.max(lash_rim);
        let p = p.max(occlusion.get(i).copied().unwrap_or(0.0));
        let v = (raw_skin[i] * (1.0 - p)).clamp(0.0, 1.0);
        if v < (1.0 / 255.0) { 0.0 } else { v }
    }).collect()
}

pub(super) fn sample_standard_or_sclera(
    context: &Context, roi: Roi, rect: [u32; 4], edge: usize, checkpoint: Checkpoint<'_>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let grid = RoiGrid::new(rect, context.origin, edge);
    let is_eye_sclera = roi.mode == MaskMode::EyeSclera;
    let mut mask = vec![0.0f32; edge * edge];
    let fill_row = |y: usize, row: &mut [f32], mut preserve: Option<&mut [f32]>| -> Result<()> {
        checkpoint()?;
        let py = grid.y(y);
        for (x, value) in row.iter_mut().enumerate() {
            let px = grid.x(x);
            if is_eye_sclera {
                let pt = context.semantic_point(px, py);
                let excl = pt.mask(roi.slot, Sem::FaceSkin as usize)
                    .max(pt.mask(roi.slot, Sem::Hair as usize))
                    .max(pt.mask(roi.slot, Sem::Brows as usize))
                    .max(pt.mask(roi.slot, Sem::Background as usize));
                let (gate, core) = eye_sclera_and_iris_core(
                    pt.mask(roi.slot, Sem::EyeWhite as usize), pt.mask(roi.slot, Sem::Iris as usize), excl,
                );
                *value = gate;
                if let Some(p) = preserve.as_deref_mut() { p[x] = core; }
            } else {
                *value = context.allowed(px, py, roi);
                if let Some(p) = preserve.as_deref_mut() {
                    p[x] = context.mask(px, py, roi.slot, Sem::Iris as usize);
                }
            }
        }
        Ok(())
    };
    let preserved = if roi.iris {
        let mut preserved = vec![0.0f32; edge * edge];
        mask.par_chunks_exact_mut(edge).zip(preserved.par_chunks_exact_mut(edge))
            .enumerate().try_for_each(|(y, (row, preserve))| fill_row(y, row, Some(preserve)))?;
        preserved
    } else {
        mask.par_chunks_exact_mut(edge).enumerate().try_for_each(|(y, row)| fill_row(y, row, None))?;
        Vec::new()
    };
    Ok((mask, preserved))
}
