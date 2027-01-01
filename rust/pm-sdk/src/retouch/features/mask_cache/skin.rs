//! Face-skin conditioning and the protection applied after dilation.
use super::MaskRequest;
use crate::retouch::dsp::dilate_blur_2d;
use crate::retouch::features::{
    bounds::BoundsClass,
    occlusion::{glasses_guard, hand_guard_with_margin, GLASSES_CUTOFF, HAND_CUTOFF},
    rois::SemanticPoint,
    MaskMode,
};
use crate::retouch::guards::{
    face_landmarks_in_roi, rasterize_eyelash_rim_protection,
    rasterize_strict_mole_landmark_protection,
};
use anyhow::Result;
use pm_ai::body_parser::LocalToneSemantic as Sem;
use rayon::prelude::*;

pub(super) struct SkinChannels {
    skin: Vec<f32>,
    prot: Vec<f32>,
    occlusion: Vec<f32>,
}

pub(super) fn sample(request: MaskRequest<'_>) -> Result<SkinChannels> {
    let MaskRequest {
        context,
        roi,
        rect,
        edge,
        checkpoint,
    } = request;
    let guard_accessories = matches!(
        roi.mode,
        MaskMode::FaceSkinNoMakeupProtect | MaskMode::StrictMole
    );
    let restore_moles = roi.mode == MaskMode::StrictMole
        && face_landmarks_in_roi(context, roi, rect, edge).is_some();
    let sample = |point: &SemanticPoint<'_>| {
        // The background plane is global (slot zero on a dense page). A
        // face-like pattern on a poster can have weak FaceSkin support too.
        if guard_accessories && point.mask(0, Sem::Background.as_usize()) >= 0.5 {
            return (0.0, 1.0);
        }
        let mut skin = point.mask(roi.slot, roi.semantic).clamp(0.0, 1.0);
        if restore_moles {
            // The auxiliary lash classifier also responds to dark spots below
            // the eye. The full face plane retains those holes. Restore the
            // parser contribution before excluding organs, lashes and occluders.
            let face = point.mask(roi.slot, Sem::AllFace.as_usize());
            skin = skin.max((3.0 * (face - 100.0 / 255.0)).min(face));
        }
        (skin, point.protection(roi.slot))
    };
    let standard = || -> Result<_> {
        let (skin, prot) = request.sample_pair(sample)?;
        Ok(SkinChannels {
            skin,
            prot,
            occlusion: Vec::new(),
        })
    };
    if !guard_accessories && roi.mode != MaskMode::BlemishVisibleEyeSafe {
        return standard();
    }
    let [l, t, r, b] = context.owner_bounds[roi.slot].rect(BoundsClass::FaceSkin).edges();
    if r <= l || b <= t {
        return standard();
    }
    let grid = request.grid();
    // Reuse local scale along warped rows for both the proxy read bounds and each model cell.
    const STEP: usize = 16;
    let columns = edge.div_ceil(STEP);
    let mut extents = vec![[0.0; 2]; columns * edge];
    extents
        .par_chunks_exact_mut(columns)
        .enumerate()
        .try_for_each(|(y, row)| -> Result<()> {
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
    if candidates.is_empty() {
        return standard();
    }
    // Compensate for coarser fingertip contours on the body parser grid.
    // Keep thin spectacle frames at the same cutoff as the glasses stage.
    let (hands, glasses) = if guard_accessories {
        // Plumping and tone correction project skin onto the model grid and
        // then resample the delta. Reserve the adjacent hand-parser cell.
        let extra = usize::from(roi.mode == MaskMode::FaceSkinNoMakeupProtect);
        (
            hand_guard_with_margin(context, roi.slot, checkpoint, extra)?,
            glasses_guard(context, roi.slot, checkpoint)?,
        )
    } else {
        (None, None)
    };
    let mut proxy = vec![0.0; (r - l) * (b - t)];
    proxy
        .par_chunks_exact_mut(r - l)
        .enumerate()
        .try_for_each(|(y, row)| -> Result<()> {
            checkpoint()?;
            for (x, value) in row.iter_mut().enumerate() {
                let p = (t + y) * w + l + x;
                *value = if hands
                    .as_ref()
                    .is_some_and(|f| f(p) > f32::from(HAND_CUTOFF) / 255.)
                    || glasses
                        .as_ref()
                        .is_some_and(|f| f(p) > f32::from(GLASSES_CUTOFF) / 255.)
                {
                    1.0
                } else {
                    context.face_occlusion_pixel(roi.slot, &candidates, p)
                };
            }
            Ok(())
        })?;
    if !proxy.iter().any(|&v| v > 0.0) {
        return standard();
    }
    let coverage = |p: usize| {
        let (x, y) = (p % w, p / w);
        if x < l || x >= r || y < t || y >= b {
            return 0.0;
        }
        proxy[(y - t) * (r - l) + x - l]
    };
    let mut skin = vec![0.0; edge * edge];
    let mut prot = vec![0.0; edge * edge];
    let mut occlusion = vec![0.0; edge * edge];
    skin.par_chunks_exact_mut(edge)
        .zip(prot.par_chunks_exact_mut(edge))
        .zip(occlusion.par_chunks_exact_mut(edge))
        .enumerate()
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
    Ok(SkinChannels {
        skin,
        prot,
        occlusion,
    })
}

fn protect_occlusion(occlusion: &[f32], rect: [u32; 4], edge: usize) -> Vec<f32> {
    if !occlusion.iter().any(|&p| p > 0.0) {
        return Vec::new();
    }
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
            if p < 1.0 {
                continue;
            }
            for cy in canvas_taps(i / edge, rh) {
                for cx in canvas_taps(i % edge, rw) {
                    for y in model_taps(cy, rh) {
                        for x in model_taps(cx, rw) {
                            protected[y * edge + x] = 1.0;
                        }
                    }
                }
            }
        }
    }
    protected
}

pub(super) fn build(request: MaskRequest<'_>, channels: &SkinChannels) -> Vec<f32> {
    let MaskRequest {
        context,
        roi,
        rect,
        edge,
        ..
    } = request;
    let SkinChannels {
        skin: raw_skin,
        prot: raw_prot,
        occlusion,
    } = channels;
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
                let mut organs = rasterize_strict_mole_landmark_protection(&lm, edge);
                let lashes = rasterize_eyelash_rim_protection(&lm, edge);
                // A small face also goes through the standard-canvas downsample
                // on its way to HD. Cover the extra interpolation footprint only
                // on that path, keeping full-size under-eye spots editable.
                let [l, t, r, b] = rect;
                let lashes = if edge > (r - l).max(b - t) as usize {
                    dilate_blur_2d(&lashes, edge, dil_r, blur_r)
                } else {
                    lashes
                };
                for (organ, lash) in organs.iter_mut().zip(lashes) {
                    *organ = organ.max(lash);
                }
                organs
            } else {
                rasterize_eyelash_rim_protection(&lm, edge)
            }
        })
    } else {
        None
    };
    let scale = if strict { 1.38 } else { 1.35 };
    (0..edge * edge)
        .map(|i| {
            let lash_rim = lm_prot.as_ref().map_or(0.0, |v| v[i]);
            // Keep the central eye and lash exclusion exact. The mole endpoint
            // takes continuous organ confidence: near-lip spots can have weak lip
            // probability without belonging to the lip itself.
            if (eye_safe || strict) && lash_rim >= 0.35 {
                return 0.0;
            }
            if eye_safe && (prot_dil[i] >= 0.30 || raw_prot[i] >= 0.30) {
                return 0.0;
            }
            let p_seg = (prot_dil[i] * scale).clamp(0.0, 1.0);
            let p = p_seg.max(lash_rim);
            let p = if strict { p.max(2.0 * raw_prot[i]) } else { p };
            let p = p.max(occlusion.get(i).copied().unwrap_or(0.0));
            let v = (raw_skin[i] * (1.0 - p)).clamp(0.0, 1.0);
            if v < (1.0 / 255.0) {
                0.0
            } else {
                v
            }
        })
        .collect()
}
