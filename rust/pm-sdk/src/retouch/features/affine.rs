//! Landmark fits and sampling grids for feature-specific crops.
mod continuous;
mod grid;
mod landmarks;
mod template;
pub(super) use continuous::{warp_affine_u8, warp_f32_rgb};
pub(super) use grid::{warp_u8, warp_u8_inverse, FixedGrid};
pub(super) use landmarks::{
    fit_horizontal, fit_non_collinear, fit_template, fit_variance, HorizontalFit, NativeAlignment,
    NativeSimilarity, Points194,
};
pub(super) use pm_render_contract::geometry::{Affine2x3, Similarity2D as Similarity};
pub(super) use template::{
    clip_template_corners, digest, load_template, map_native_points, projected_lm194, projected_roi, JAWLINE_TEMPLATE_SHA256,
};
use rayon::prelude::*;

pub(super) type Affine = [f64; 6];

/// Lip and neck transforms accept equality at the determinant cutoff.
pub(super) fn inverse_lip_or_neck(matrix: Affine2x3) -> Option<Affine2x3> {
    const MIN_ABS_DET: f64 = 1e-12;
    matrix.inverse_if(|magnitude| magnitude >= MIN_ABS_DET)
}

// OpenCV rounds row and column contributions separately at 1/1024 px.
// The lookup table then uses a 1/32 px grid on each axis. Its four integer
// weights sum to 32², so bytes need a second, independent rounding bias.
const AXIS_BITS: u32 = 10;
const AXIS_SCALE: f64 = (1 << AXIS_BITS) as f64;
pub(super) const SAMPLE_BITS: u32 = 5;
pub(super) const SAMPLE_SCALE: i64 = 1 << SAMPLE_BITS;
pub(super) const SAMPLE_SHIFT: u32 = AXIS_BITS - SAMPLE_BITS;
pub(super) const SAMPLE_ROUND: i64 = 1 << (SAMPLE_SHIFT - 1);
pub(super) const WEIGHT_BITS: u32 = SAMPLE_BITS * 2;
const WEIGHT_ROUND: u32 = 1 << (WEIGHT_BITS - 1);

#[inline]
pub(super) fn fixed(v: f64) -> i64 {
    (v * AXIS_SCALE).round_ties_even() as i64
}

/// Inputs are the rounded sums in 1/1024 px units, including SAMPLE_ROUND.
#[inline]
fn bilinear_taps(x: i64, y: i64) -> [(i64, i64, u32); 4] {
    let (fx, fy) = (x >> SAMPLE_SHIFT, y >> SAMPLE_SHIFT);
    let (i, j) = (fx >> SAMPLE_BITS, fy >> SAMPLE_BITS);
    let mask = SAMPLE_SCALE - 1;
    let (u, v) = ((fx & mask) as u32, (fy & mask) as u32);
    let (iu, iv) = (SAMPLE_SCALE as u32 - u, SAMPLE_SCALE as u32 - v);
    [
        (i, j, iu * iv),
        (i + 1, j, u * iv),
        (i, j + 1, iu * v),
        (i + 1, j + 1, u * v),
    ]
}

// The packed strip and jawline grids use a prevalidated determinant and
// reciprocal multiplication. Keep their signed translations in that order.
pub(super) fn inverse([a, b, tx, c, d, ty]: Affine) -> Affine {
    let k = (a * d - b * c).recip();
    let (a, b, c, d) = (d * k, -b * k, -c * k, a * k);
    [a, b, -a * tx - b * ty, c, d, -c * tx - d * ty]
}

pub(super) fn apply(m: Affine, x: f64, y: f64) -> (f64, f64) {
    let [u, v] = Affine2x3::from_coefficients(m).apply(x, y);
    (u, v)
}

// Round the column and row separately at 10 bits, then quantize to 1/32 or 1 pixel.
fn grid_position([a, b, tx, c, d, ty]: Affine, x: f64, y: f64, shift: u32) -> [i64; 2] {
    let coord = |col: f64, row: f64| {
        let dx = (col * AXIS_SCALE).round_ties_even();
        let dy = (row * AXIS_SCALE).round_ties_even();
        ((dx + dy + (1 << (shift - 1)) as f64) as i64) >> shift
    };
    [coord(a * x, b * y + tx), coord(c * x, d * y + ty)]
}

pub(super) fn bounds(m: Affine, [x0, y0, x1, y1]: [f64; 4], limit: [u32; 2]) -> Option<[u32; 4]> {
    let [mut l, mut t] = limit;
    let (mut r, mut b) = (0, 0);
    for x in [x0, x1] {
        for y in [y0, y1] {
            let (u, v) = apply(m, x, y);
            l = l.min(u.floor() as u32);
            t = t.min(v.floor() as u32);
            r = r.max((u.ceil() as u32).min(limit[0]));
            b = b.max((v.ceil() as u32).min(limit[1]));
        }
    }
    (l < r && t < b).then_some([l, t, r, b])
}

pub(super) fn with_halo([l, t, r, b]: [u32; 4], limit: [u32; 2]) -> [u32; 4] {
    [
        l.saturating_sub(1),
        t.saturating_sub(1),
        r.saturating_add(1).min(limit[0]),
        b.saturating_add(1).min(limit[1]),
    ]
}

pub(super) fn warp_rgb(
    src: &[u8],
    [l, t, r, b]: [u32; 4],
    to_source: Affine,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let (sw, sh) = ((r - l) as usize, (b - t) as usize);
    let (ox, oy) = (i64::from(l) << SAMPLE_BITS, i64::from(t) << SAMPLE_BITS);
    let mut out = vec![0; width * height * 3];
    out.par_chunks_exact_mut(width * 3)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, pixel) in row.chunks_exact_mut(3).enumerate() {
                let [u, v] = grid_position(to_source, x as f64, y as f64, SAMPLE_SHIFT);
                let rgb = sample(src, sw, sh, u.saturating_sub(ox), v.saturating_sub(oy));
                pixel.copy_from_slice(&rgb.map(|v| v.round() as u8));
            }
        });
    out
}

pub(super) fn nearest_valid(
    to_source: Affine,
    sw: u32,
    sh: u32,
    width: usize,
    height: usize,
) -> Vec<bool> {
    let mut valid = vec![false; width * height];
    valid
        .par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, value) in row.iter_mut().enumerate() {
                let [u, v] = grid_position(to_source, x as f64, y as f64, AXIS_BITS);
                *value = (0..i64::from(sw)).contains(&u) && (0..i64::from(sh)).contains(&v);
            }
        });
    valid
}

pub(super) fn sample_delta(
    delta: &[f32],
    width: usize,
    height: usize,
    to_strip: Affine,
    x: f64,
    y: f64,
) -> [f32; 3] {
    debug_assert_eq!(delta.len(), width * height * 3);
    if !x.is_finite() || !y.is_finite() {
        return [0.; 3];
    }
    let [u, v] = grid_position(to_strip, x, y, SAMPLE_SHIFT);
    sample(delta, width, height, u, v)
}

fn sample<T: Copy + Into<f32>>(src: &[T], w: usize, h: usize, x: i64, y: i64) -> [f32; 3] {
    if x <= -SAMPLE_SCALE
        || y <= -SAMPLE_SCALE
        || x >= w as i64 * SAMPLE_SCALE
        || y >= h as i64 * SAMPLE_SCALE
    {
        return [0.; 3];
    }
    let (i, j) = (x >> SAMPLE_BITS, y >> SAMPLE_BITS);
    let fraction = |p: i64| (p & (SAMPLE_SCALE - 1)) as f32 / SAMPLE_SCALE as f32;
    let (u, v) = (fraction(x), fraction(y));
    let mut rgb = [0.; 3];
    for (x, y, weight) in [
        (i, j, (1. - u) * (1. - v)),
        (i + 1, j, u * (1. - v)),
        (i, j + 1, (1. - u) * v),
        (i + 1, j + 1, u * v),
    ] {
        if (x as usize) < w && (y as usize) < h {
            let start = (y as usize * w + x as usize) * 3;
            for c in 0..3 {
                rgb[c] += src[start + c].into() * weight;
            }
        }
    }
    rgb
}
