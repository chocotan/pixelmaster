use super::{DeltaRefiner, RefineCtx};
/// Preserve the RGBMask4 model's signed endpoint delta without a second soft-mask blend.
pub(super) struct BodyNeutralGrayRefiner;

impl DeltaRefiner for BodyNeutralGrayRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        crate::retouch::neutral_gray::protect_model_delta(delta_512, ctx.mask_px);
        None
    }
}

/// Pose-anchored upper/lower garment split mask for `#84a` (`ClothesCoarse` / `ClothesDetail`):
/// returns `0.0` for upper clothing (above waistline) and `1.0` for lower clothing (below waistline),
/// smoothly feathered across the hip/waist transition so top and bottom wrinkle sliders work
/// independently in 1ms with zero extra ONNX inference.
pub(super) struct ClothesSplitRefiner;

impl DeltaRefiner for ClothesSplitRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, _delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let edge = ctx.edge;
        let [_l, t, _r, b] = ctx.rect;
        let rh = (b.saturating_sub(t)).max(1) as f64;
        let oy = (t + ctx.context.origin[1]) as f64;
        let edge_f = edge as f64;
        let slot = ctx.roi.slot;
        let face_id = ctx.context.analysis.slot_faces.get(slot).copied().unwrap_or(-1);
        let pose = ctx
            .context
            .analysis
            .context
            .poses
            .iter()
            .find(|p| {
                (face_id >= 0 && p.face_index == Some(face_id as usize))
                    || p.person_id as usize == slot
            })
            .or_else(|| ctx.context.analysis.context.poses.first());

        let mut split_y = edge as f32 * 0.52;
        let mut half = (edge as f32 * 0.08).max(6.0);
        if let Some(p) = pose {
            let valid = |idx: usize| -> Option<[f64; 2]> {
                let k = p.keypoints[idx];
                (k[2] > 0.20 && k[0].is_finite() && k[1].is_finite())
                    .then_some([k[0] as f64, k[1] as f64])
            };
            let to_roi_y = |src_xy: [f64; 2]| -> Option<f32> {
                let uv = ctx.context.source_to_output(src_xy)?;
                let gy = uv[1] * ctx.context.canvas.1 as f64;
                Some(((gy - oy) * edge_f / rh) as f32)
            };
            let sh_y = match (valid(5).and_then(to_roi_y), valid(6).and_then(to_roi_y)) {
                (Some(a), Some(b)) => Some(0.5 * (a + b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                _ => None,
            };
            let hip_y = match (valid(11).and_then(to_roi_y), valid(12).and_then(to_roi_y)) {
                (Some(a), Some(b)) => Some(0.5 * (a + b)),
                (Some(a), None) | (None, Some(a)) => Some(a),
                _ => None,
            };
            if let (Some(sy), Some(hy)) = (sh_y, hip_y) {
                let torso_h = (hy - sy).abs().max(edge as f32 * 0.12);
                split_y = hy - 0.14 * torso_h;
                half = (0.10 * torso_h).max(6.0);
            }
        }
        let mut mask = vec![0.0f32; edge * edge];
        let lo = split_y - half;
        let hi = split_y + half;
        for y in 0..edge {
            let w = crate::retouch::dsp::smoothstep(lo, hi, y as f32 + 0.5);
            let row = y * edge;
            for x in 0..edge {
                mask[row + x] = w;
            }
        }
        Some(mask)
    }
}
