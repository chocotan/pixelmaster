use super::{DeltaRefiner, RefineCtx};
use crate::retouch::dsp::{hsv_sat, luma, smoothstep, srgb_to_lab};

/// Perceptual CIELAB chromatic-hair gate for gray-hair removal (`StageId::HairGray`).
///
/// Passes both cool silver/white strands and indoor warm-tungsten white/gray hair (moderate
/// perceptual chroma `C* <= 16.5`, low redness `a* <= 8.0`, low chroma-to-lightness ratio
/// `C* / (L* + 15) <= 0.27`), while suppressing darkening on genuine golden blonde, auburn/ginger,
/// warm chestnut/brown hair, dark saturated brown hair, and warm sunlit rim-lights.
///
/// Kept 1:1 aligned with Python `achromatic_gray_hair_gate_v2`.
#[inline]
fn gray_hair_achromatic_gate(r: f32, g: f32, b: f32) -> f32 {
    let (l_star, a_star, b_star) = srgb_to_lab(r, g, b);
    let chroma = a_star.hypot(b_star);
    let chroma_ratio = chroma / (l_star + 15.0);
    let warm_rb = (r - b).max(0.0);
    let sat = hsv_sat(r, g, b);

    let keep_chroma = 1.0 - smoothstep(16.5, 25.0, chroma);
    let keep_ratio = 1.0 - smoothstep(0.27, 0.37, chroma_ratio);
    let keep_red = 1.0 - smoothstep(8.0, 14.0, a_star);
    let keep_warm_rb = 1.0 - smoothstep(0.185, 0.29, warm_rb);
    let keep_dark_sat = 1.0 - (1.0 - smoothstep(16.0, 28.0, l_star)) * smoothstep(0.28, 0.44, sat);

    keep_chroma * keep_ratio * keep_red * keep_warm_rb * keep_dark_sat
}

/// Chromatic hair & rim-light protection for gray-hair removal (`StageId::HairGray`).
pub(super) struct HairGrayRefiner;

impl DeltaRefiner for HairGrayRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let input_px = ctx.input_px;
        for i in 0..ctx.edge * ctx.edge {
            let p = i * 3;
            let dy = luma(delta_512[p], delta_512[p + 1], delta_512[p + 2]);
            if dy < 0.0 {
                let achromatic = gray_hair_achromatic_gate(
                    input_px[p],
                    input_px[p + 1],
                    input_px[p + 2],
                );
                delta_512[p] *= achromatic;
                delta_512[p + 1] *= achromatic;
                delta_512[p + 2] *= achromatic;
            }
        }
        None
    }
}
