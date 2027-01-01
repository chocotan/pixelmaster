//! Pure geometry shared by the warp solvers and binary mask consumers.

use image::GrayImage;

/// Interpolate two points in the same space. Negative t extrapolates landmarks.
#[inline]
pub(crate) fn lerp2(a: [f32; 2], b: [f32; 2], t: f32) -> [f32; 2] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

/// Signed double area. Mesh-specific degeneracy thresholds stay at the caller.
#[inline]
pub(crate) fn orient2d(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Warp falloff supports decreasing ranges. A near-zero span steps at edge0.
#[inline]
pub(crate) fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    const MIN_SPAN: f32 = 1e-6;
    let denom = edge1 - edge0;
    if denom.abs() < MIN_SPAN {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Exact 1D squared Euclidean distance transform (Felzenszwalb & Huttenlocher, O(n)).
fn edt_1d(costs: &[f32], out: &mut [f32], sites: &mut [usize], breaks: &mut [f32]) {
    // Each break marks where the next candidate becomes the nearest site.
    let n = costs.len();
    if n == 0 {
        return;
    }
    let mut k = 0usize;
    sites[0] = 0;
    breaks[0] = f32::NEG_INFINITY;
    breaks[1] = f32::INFINITY;
    for q in 1..n {
        let cost = costs[q];
        loop {
            let site = sites[k];
            let cut = ((cost + (q * q) as f32) - (costs[site] + (site * site) as f32))
                / (2.0 * (q as f32 - site as f32));
            if cut <= breaks[k] {
                if k == 0 {
                    sites[0] = q;
                    breaks[0] = f32::NEG_INFINITY;
                    breaks[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                sites[k] = q;
                breaks[k] = cut;
                breaks[k + 1] = f32::INFINITY;
                break;
            }
        }
    }
    let mut k = 0usize;
    for q in 0..n {
        let qf = q as f32;
        while breaks[k + 1] < qf {
            k += 1;
        }
        let d = qf - sites[k] as f32;
        out[q] = d * d + costs[sites[k]];
    }
}

/// Squared Euclidean distance to the nearest foreground pixel in O(width × height).
/// Output is row-major in mask-pixel². An empty foreground retains a finite cost.
pub(crate) fn edt_sq_2d(mask: &GrayImage) -> Vec<f32> {
    const FOREGROUND_THRESHOLD: u8 = 127;
    const EMPTY_COST_SQ: f32 = 1.0e18;
    let (width, height) = (mask.width() as usize, mask.height() as usize);
    let mut column_costs = vec![EMPTY_COST_SQ; width * height];
    let mut col_in = vec![EMPTY_COST_SQ; height];
    let mut col_out = vec![EMPTY_COST_SQ; height];
    let mut sites = vec![0usize; width.max(height) + 1];
    let mut breaks = vec![0.0f32; width.max(height) + 2];

    for x in 0..width {
        for y in 0..height {
            col_in[y] = if mask.get_pixel(x as u32, y as u32)[0] > FOREGROUND_THRESHOLD {
                0.0
            } else {
                EMPTY_COST_SQ
            };
        }
        edt_1d(&col_in, &mut col_out, &mut sites, &mut breaks);
        for y in 0..height {
            column_costs[y * width + x] = col_out[y];
        }
    }

    let mut dist_sq = vec![EMPTY_COST_SQ; width * height];
    let mut row_out = vec![EMPTY_COST_SQ; width];
    for y in 0..height {
        let row_in = &column_costs[y * width..(y + 1) * width];
        edt_1d(row_in, &mut row_out, &mut sites, &mut breaks);
        dist_sq[y * width..(y + 1) * width].copy_from_slice(&row_out);
    }
    dist_sq
}
