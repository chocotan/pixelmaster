use crate::retouch::dsp::dilate_blur_2d;
use crate::retouch::features::{Context, Roi};

/// Gaussian edge-stop for steep sunlit-to-shadow luminance cliffs:
/// returns 1.0 when `delta_y <= knee` and smoothly decays with width `sigma` above `knee`.
#[allow(dead_code)]
#[inline]
pub(crate) fn sunlit_cliff_keep(delta_y: f32, knee: f32, sigma: f32) -> f32 {
    let excess = (delta_y - knee).max(0.0);
    (-(excess * excess) / (sigma * sigma).max(1e-6)).exp()
}

/// Gate `delta_512` strictly to `include_semantic` (softly expanded) minus `exclude_semantics`.
pub(crate) fn apply_semantic_diff_gate(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
    include_semantic: usize,
    exclude_semantics: &[usize],
    include_dilate_blur: (usize, usize),
    exclude_dilate_blur: (usize, usize),
    delta_512: &mut [f32],
) {
    let [l, t, r, b] = rect;
    let rw = (r - l) as f64;
    let rh = (b - t) as f64;
    let edge_f = edge as f64;
    let origin = context.origin;
    let mut inc_raw = vec![0.0f32; edge * edge];
    let mut exc_raw = vec![0.0f32; edge * edge];
    let mut inc_max = 0.0f32;
    for y in 0..edge {
        let py = (t + origin[1]) as f64 + (y as f64 + 0.5) * rh / edge_f - 0.5;
        let row = y * edge;
        for x in 0..edge {
            let px = (l + origin[0]) as f64 + (x as f64 + 0.5) * rw / edge_f - 0.5;
            let inc = context.mask(px, py, roi.slot, include_semantic);
            inc_raw[row + x] = inc;
            inc_max = inc_max.max(inc);
            let mut exc = 0.0f32;
            for &sem in exclude_semantics {
                exc = exc.max(context.mask(px, py, roi.slot, sem));
            }
            exc_raw[row + x] = exc;
        }
    }
    if inc_max <= 0.02 {
        delta_512.fill(0.0);
        return;
    }
    let inc_soft = dilate_blur_2d(&inc_raw, edge, include_dilate_blur.0, include_dilate_blur.1);
    let exc_soft = dilate_blur_2d(&exc_raw, edge, exclude_dilate_blur.0, exclude_dilate_blur.1);
    for i in 0..edge * edge {
        let keep = (inc_soft[i] * (1.0 - exc_soft[i])).clamp(0.0, 1.0);
        if keep < 1.0 {
            let p = i * 3;
            delta_512[p] *= keep;
            delta_512[p + 1] *= keep;
            delta_512[p + 2] *= keep;
        }
    }
}
