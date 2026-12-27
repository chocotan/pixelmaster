use pm_render_contract::semantics::LocalToneSemantic;

use super::{DeltaRefiner, RefineCtx};
use crate::retouch::dsp::{bilinear, hsv_sat, luma, smoothstep, srgb_to_lab};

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

/// ROI brightness bypass and per-pixel chromatic hair protection for `StageId::HairGray`.
pub(super) struct HairGrayRefiner;

impl DeltaRefiner for HairGrayRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let edge = ctx.edge;
        if edge == 0 {
            return None;
        }
        let input_px = ctx.input_px;
        let [l, t, r, b] = ctx.rect;
        let rw = r.saturating_sub(l) as f64;
        let rh = b.saturating_sub(t) as f64;
        let ox = l as f64 + ctx.context.origin[0] as f64;
        let oy = t as f64 + ctx.context.origin[1] as f64;
        let face_skin = LocalToneSemantic::FaceSkin.as_usize();

        // Union at ROI resolution before resizing; face skin only affects the histogram.
        let support = |x: usize, y: usize| {
            let hair = ctx.mask_px[y * edge + x];
            if rw <= 0.0 || rh <= 0.0 {
                return hair;
            }
            let px = ox + (x as f64 + 0.5) * rw / edge as f64 - 0.5;
            let py = oy + (y as f64 + 0.5) * rh / edge as f64 - 0.5;
            hair.max(ctx.context.mask(px, py, ctx.roi.slot, face_skin))
        };
        const GRID: usize = 128;
        let center = |g: usize| (g as f64 + 0.5) * edge as f64 / GRID as f64 - 0.5;
        let mut histogram = [0u32; 256];
        let mut n = 0usize;
        for gy in 0..GRID {
            let y = center(gy);
            for gx in 0..GRID {
                let x = center(gx);
                if bilinear(x, y, edge, edge, support) < 0.5 / 255.0 {
                    continue;
                }
                let [r, g, b] = [0, 1, 2].map(|c| {
                    let v = bilinear(x, y, edge, edge, |ix, iy| {
                        input_px[(iy * edge + ix) * 3 + c]
                    });
                    (v * 255.0).clamp(0.0, 255.0)
                });
                // The dark-tail statistic uses BGR weights on unpermuted RGB.
                let gray = (0.114 * r + 0.587 * g + 0.299 * b)
                    .round_ties_even()
                    .clamp(0.0, 255.0);
                histogram[gray as usize] += 1;
                n += 1;
            }
        }

        if n == 0 {
            delta_512.fill(0.0);
            return None;
        }
        let k = (0.03f32 * n as f32 + 0.5).floor() as usize;
        if k > 0 {
            let mut cumulative = 0usize;
            for (b, count) in histogram.into_iter().enumerate() {
                cumulative += count as usize;
                if cumulative >= k {
                    if b >= 93 {
                        delta_512.fill(0.0);
                        return None;
                    }
                    break;
                }
            }
        }

        for i in 0..edge * edge {
            let p = i * 3;
            let dy = luma(delta_512[p], delta_512[p + 1], delta_512[p + 2]);
            if dy < 0.0 {
                let achromatic =
                    gray_hair_achromatic_gate(input_px[p], input_px[p + 1], input_px[p + 2]);
                delta_512[p] *= achromatic;
                delta_512[p + 1] *= achromatic;
                delta_512[p + 2] *= achromatic;
            }
        }
        None
    }
}
