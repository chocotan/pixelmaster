use super::{DeltaRefiner, RefineCtx};
use crate::retouch::dsp::{hsv_sat, luma, smoothstep, srgb_to_lab};
use crate::retouch::guards::{face_landmarks_in_roi, HeadFrame};
use pm_ai::anatomy::lm194;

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

/// The training targets protect vivid wigs and bright saturated hair. Requiring
/// both signals keeps dark dyed hair with gray roots and warm white hair eligible.
fn colored_hair(input: &[f32], mask: &[f32]) -> bool {
    let (mut n, mut vivid, mut bright, mut saturated) = (0usize, 0usize, 0usize, 0usize);
    let (mut light, mut pastel, mut pink) = (0usize, 0usize, 0usize);
    let (mut a_sum, mut b_sum, mut chroma_sum) = (0f64, 0f64, 0f64);
    for (pixel, &m) in input.chunks_exact(3).zip(mask) {
        if m < 0.5 {
            continue;
        }
        let (r, g, b) = (pixel[0], pixel[1], pixel[2]);
        n += 1;
        bright += usize::from(luma(r, g, b) >= 0.48);
        let high = r.max(g).max(b);
        let range = high - r.min(g).min(b);
        let sat = range / high.max(1e-4);
        saturated += usize::from(sat >= 0.26);
        if luma(b, g, r) * 255. >= 93. {
            let (_, a, b) = srgb_to_lab(r, g, b);
            light += 1;
            pastel += usize::from(sat >= 0.16);
            pink += usize::from(a >= 8.);
            a_sum += f64::from(a);
            b_sum += f64::from(b);
            chroma_sum += f64::from(a.hypot(b));
        }
        if sat <= 0.34 || range <= 1e-4 {
            continue;
        }
        let hue = if r == high {
            (60. * (g - b) / range).rem_euclid(360.)
        } else if g == high {
            60. * (b - r) / range + 120.
        } else {
            60. * (r - g) / range + 240.
        };
        vivid += usize::from(hue > 38. && hue < 345.);
    }
    if n < 64 {
        return false;
    }
    if vivid * 100 >= n * 22 && bright * 2 > n && saturated * 2 > n {
        return true;
    }
    // Pastel dye can be low in HSV saturation. Look for consistent color
    // along the yellow-blue Lab axis (+/-22.5 degrees). A neutral or merely
    // warm white can still be treated.
    let yellow_blue = chroma_sum >= 8. * light as f64
        && a_sum.abs() <= std::f64::consts::FRAC_PI_8.tan() * b_sum.abs();
    light * 2 > n && ((pastel * 2 > light && pink * 2 > light) || yellow_blue)
}

/// A dyed head can have a dark parting but light, chromatic lengths. A
/// uniformly pale wig can instead borrow a dark tail from the face/eyebrows.
/// Compare the crown with the lateral hair in the person's own head frame.
/// Dark roots alone are not evidence of dye: gray temples often have them.
fn dyed_hair_profile(ctx: &RefineCtx<'_>) -> bool {
    let Some(points) = face_landmarks_in_roi(ctx.context, ctx.roi, ctx.rect, ctx.edge)
        .filter(|p| p.len() == lm194::TOTAL)
    else {
        return false;
    };
    let Some(frame) = HeadFrame::from_landmarks(&points, points[192], points[lm194::CHIN_TIP])
    else {
        return false;
    };
    let mut bins = [[0usize; 256]; 2];
    let mut counts = [0usize; 2];
    let mut crown = [(0usize, 0usize); 3];
    let (mut bright, mut tinted, mut violet) = (0usize, 0usize, 0usize);
    for (i, &m) in ctx.mask_px.iter().enumerate() {
        if m < 0.5 {
            continue;
        }
        let p = [(i % ctx.edge) as f32 + 0.5, (i / ctx.edge) as f32 + 0.5];
        let u = frame.proj_u(p) / frame.inter_eye;
        let above = frame.proj_v(p) < 0.;
        let side = u.abs() >= 0.5;
        if !side && !above {
            continue;
        }
        let [r, g, b] = [0, 1, 2].map(|k| ctx.input_px[3 * i + k]);
        let gray = (luma(b, g, r) * 255.).round_ties_even().clamp(0., 255.) as usize;
        // Narrow, equally wide strips directly above the eyes and the
        // midline distinguish a dark parting in pale dye from gray temples.
        if above {
            for (center, (n, dark)) in [-0.5, 0., 0.5].into_iter().zip(&mut crown) {
                if (u - center).abs() < 0.125 {
                    *n += 1;
                    *dark += usize::from(gray < 93);
                }
            }
        }
        let j = usize::from(side);
        bins[j][gray] += 1;
        counts[j] += 1;
        if side && gray >= 93 {
            bright += 1;
            tinted += usize::from(hsv_sat(r, g, b) >= 0.16);
            // Pale violet dye can have low saturation but consistent
            // green absorption along the lengths.
            violet += usize::from(r > g && b > g);
        }
    }
    if counts.iter().any(|&n| n < 64) {
        return false;
    }
    let rank = |j: usize, p: f32| {
        let target = (counts[j] as f32 * p).round() as usize;
        let mut sum = 0;
        bins[j]
            .iter()
            .position(|v| {
                sum += v;
                sum >= target
            })
            .unwrap_or(255)
    };
    let (roots, lengths) = (rank(0, 0.5), rank(1, 0.5));
    let pale = roots >= 93 && lengths >= 93 && (rank(0, 0.03) >= 93 || rank(1, 0.03) >= 93);
    let inverse = roots < 93
        && roots + 3 <= lengths
        && bright >= 64
        && (tinted * 2 > bright || violet * 2 > bright);
    let dark_part = lengths >= 93
        && crown.iter().all(|&(n, _)| n >= 64)
        && crown[1].1 * 2 > crown[1].0
        && [crown[0], crown[2]].iter().all(|&(n, dark)| dark * 2 < n);
    pale || inverse || dark_part
}

/// Color protection after the per-person brightness decision and inference.
pub(super) struct HairGrayRefiner;

impl DeltaRefiner for HairGrayRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let edge = ctx.edge;
        let input_px = ctx.input_px;
        if !delta_512.iter().any(|&d| d != 0.) {
            return None;
        }
        if colored_hair(input_px, ctx.mask_px) || dyed_hair_profile(ctx) {
            delta_512.fill(0.);
            return None;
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
