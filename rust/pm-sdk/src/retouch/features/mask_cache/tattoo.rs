//! Fill interior skin holes without crossing the subject silhouette.
use super::MaskRequest;
use crate::retouch::dsp::dilate_blur_2d;
use anyhow::Result;
use pm_ai::body_parser::LocalToneSemantic as Sem;
use std::collections::VecDeque;

pub(super) fn sample_tattoo_body_skin(request: MaskRequest<'_>) -> Result<(Vec<f32>, Vec<f32>)> {
    let roi = request.roi;
    request.sample_pair(|point| {
        let person = point.mask(roi.slot, Sem::WholePerson as usize);
        let clothes = point.mask(roi.slot, Sem::Clothes as usize);
        let hair = point.mask(roi.slot, Sem::Hair as usize);
        let face = point.mask(roi.slot, Sem::AllFace as usize);
        let body = point.mask(roi.slot, Sem::BodySkin as usize);
        let skin = (body * (1.0 - (face * 1.25).clamp(0.0, 1.0))).clamp(0.0, 1.0);
        let excl = clothes
            .max(hair)
            .max(face)
            .max((1.0 - person.max(body)).clamp(0.0, 1.0));
        (skin, excl)
    })
}

/// Strictly fill interior enclosed black-ink holes inside naked body skin (`BodySkin \ AllFace`)
/// while never expanding into clothes, cuffs, hair, face, or background.
pub(super) fn tattoo_fill_ink_holes(
    mask: &[f32],
    tattoo_excl_roi: &[f32],
    edge: usize,
) -> Vec<f32> {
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
        for (nx, ny) in [
            (x.wrapping_sub(1), y),
            (x + 1, y),
            (x, y.wrapping_sub(1)),
            (x, y + 1),
        ] {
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
        if !is_skin(i) && !outside[i] && !is_excl(i) {
            is_hole[i] = true;
            filled[i] = 1.0;
        }
    }
    let closed = dilate_blur_2d(&filled, edge, 2, 1);
    (0..n)
        .map(|i| {
            let excl = tattoo_excl_roi[i];
            if excl >= 0.25 {
                return 0.0;
            }
            let cand = if is_hole[i] {
                1.0
            } else if !outside[i] && mask[i] == 0.0 {
                closed[i]
            } else {
                mask[i]
            };
            let v = (cand * (1.0 - (excl / 0.25).clamp(0.0, 1.0))).clamp(0.0, 1.0);
            if v < (1.0 / 255.0) {
                0.0
            } else {
                v
            }
        })
        .collect()
}
