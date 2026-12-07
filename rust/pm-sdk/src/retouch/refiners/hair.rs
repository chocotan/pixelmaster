use super::{DeltaRefiner, RefineCtx};
use crate::retouch::dsp::{hsv_sat, luma, smoothstep};

/// Chromatic rim-light protection for gray-hair removal (`StageId::HairGray`):
/// gates darkening strictly to achromatic neutral strands so warm sunlit rim-lights stay golden.
pub(super) struct HairGrayRefiner;

impl DeltaRefiner for HairGrayRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let input_px = ctx.input_px;
        for i in 0..ctx.edge * ctx.edge {
            let p = i * 3;
            let dy = luma(delta_512[p], delta_512[p + 1], delta_512[p + 2]);
            if dy < 0.0 {
                let (r, g, b) = (input_px[p], input_px[p + 1], input_px[p + 2]);
                let sat = hsv_sat(r, g, b);
                let warm_bias = (r - b).max(0.0);
                let achromatic = (1.0 - smoothstep(0.14, 0.28, sat))
                    * (1.0 - smoothstep(0.05, 0.14, warm_bias));
                delta_512[p] *= achromatic;
                delta_512[p + 1] *= achromatic;
                delta_512[p + 2] *= achromatic;
            }
        }
        None
    }
}
