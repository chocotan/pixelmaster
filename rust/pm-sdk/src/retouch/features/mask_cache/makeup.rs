//! Makeup-removal conditioning, closed-eye support and post-inference veto.
use super::{grid::RoiGrid, MaskRequest};
use crate::retouch::dsp::dilate_blur_2d;
use crate::retouch::features::{occlusion::GLASSES_SUPPORT, Context};
use anyhow::Result;
use pm_ai::body_parser::LocalToneSemantic as Sem;
use rayon::prelude::*;

pub(super) struct MakeupRemovalChannels {
    all_face: Vec<f32>,
    strict_prot: Vec<f32>,
    eyes_slit: Vec<f32>,
    hair: Vec<f32>,
    open_eye_px: usize,
}

/// Keep cheeks, brows and lips as targets. The portrait's makeup protection
/// switch does not apply to removal, but anatomy and occluders stay protected.
pub(super) fn sample_makeup_removal(request: MaskRequest<'_>) -> Result<MakeupRemovalChannels> {
    let MaskRequest {
        context,
        roi,
        edge,
        checkpoint,
        ..
    } = request;
    let grid = request.grid();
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

impl Context {
    /// The model was trained with separate input support and target protection.
    /// Keep the original soft input: changing it can weaken adjacent lipstick.
    /// Apply the target veto only to the inferred delta, back in canvas order.
    pub(in crate::retouch::features) fn protect_makeup_removal(
        &self,
        slot: usize,
        rect: [u32; 4],
        edge: usize,
        delta: &mut [f32],
    ) {
        use pm_ai::body_parser::FineSemantic::{EyeGlasses, LeftHand, RightHand};
        let grid = RoiGrid::new(rect, self.origin, edge);
        let mut veto = vec![0.0; edge * edge];
        let mut glasses = vec![0.0; edge * edge];
        veto.par_chunks_exact_mut(edge)
            .zip(glasses.par_chunks_exact_mut(edge))
            .enumerate()
            .for_each(|(y, (guard, lens))| {
                let py = grid.y(y);
                for x in 0..edge {
                    let point = self.semantic_point(grid.x(x), py);
                    // AllFace includes glasses and can overlap any subject's hands.
                    let protected = [
                        Sem::Eyes,
                        Sem::EyeWhite,
                        Sem::Iris,
                        Sem::Teeth,
                        Sem::OralCavity,
                        Sem::Hair,
                    ]
                    .into_iter()
                    .any(|s| point.mask(slot, s as usize) >= 0.25)
                        || (0..self.slot_count()).any(|owner| {
                            point.fine_mask(owner, LeftHand) >= 0.25
                                || point.fine_mask(owner, RightHand) >= 0.25
                        });
                    guard[x] = f32::from(protected);
                    lens[x] = f32::from(
                        (0..self.slot_count())
                            .any(|owner| point.fine_mask(owner, EyeGlasses) > GLASSES_SUPPORT),
                    );
                }
            });
        // Where a hand or hair crosses a wire frame the parser can lose the rim.
        // Match skin texture's 4% margin only on ambiguous skin. Keep the lip,
        // brow and confident cheek support outside the ordinary lens margin.
        if glasses.contains(&1.0) {
            let margin = dilate_blur_2d(&glasses, edge, (edge * 4).div_ceil(100), 0);
            veto.par_iter_mut().enumerate().for_each(|(i, blocked)| {
                if margin[i] == 0.0 || *blocked > 0.0 {
                    return;
                }
                let point = self.semantic_point(grid.x(i % edge), grid.y(i / edge));
                if point.mask(slot, Sem::FaceSkin as usize) < 253.0 / 255.0
                    && point.mask(slot, Sem::Brows as usize) < 0.25
                    && point.mask(slot, Sem::Lips as usize) < 0.25
                {
                    *blocked = 1.0;
                }
            });
        }
        // Protect one bilinear tap on anatomy. The parser groups lens and frame;
        // extend that plane separately, following the eye-bag rim at 384 scale.
        let rim = (4 * edge + 192) / 384;
        let (guard, frame) = rayon::join(
            || dilate_blur_2d(&veto, edge, 1, 0),
            || dilate_blur_2d(&glasses, edge, rim, 1),
        );
        for (i, rgb) in delta.chunks_exact_mut(3).enumerate() {
            if guard[i] > 0.0 || frame[i] >= 1.0 {
                rgb.fill(0.0);
            } else if frame[i] > 0.0 {
                for c in rgb {
                    *c *= 1.0 - frame[i];
                }
            }
        }
    }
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
            if v < (1.0 / 255.0) {
                0.0
            } else {
                v
            }
        })
        .collect()
}
