use super::{DeltaRefiner, RefineCtx};
/// Preserve the RGBMask4 model's signed endpoint delta without a second soft-mask blend.
pub(super) struct BodyNeutralGrayRefiner;

impl DeltaRefiner for BodyNeutralGrayRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        crate::retouch::neutral_gray::protect_model_delta(delta_512, ctx.mask_px);
        None
    }
}
