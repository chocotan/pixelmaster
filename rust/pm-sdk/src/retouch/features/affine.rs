//! Pixel-space affine warps for packed RGB strips, with a constant zero border.
use rayon::prelude::*;

pub(super) type Affine = [f64; 6];

pub(super) fn inverse([a, b, tx, c, d, ty]: Affine) -> Affine {
    let k = (a * d - b * c).recip();
    let (a, b, c, d) = (d * k, -b * k, -c * k, a * k);
    [a, b, -a * tx - b * ty, c, d, -c * tx - d * ty]
}

pub(super) fn apply([a, b, tx, c, d, ty]: Affine, x: f64, y: f64) -> (f64, f64) {
    (a * x + b * y + tx, c * x + d * y + ty)
}

// Round the column and row separately at 10 bits, then quantize to 1/32 or 1 pixel.
fn grid([a, b, tx, c, d, ty]: Affine, x: f64, y: f64, shift: u32) -> [i64; 2] {
    let coord = |col: f64, row: f64| {
        let dx = (col * 1024.).round_ties_even();
        let dy = (row * 1024.).round_ties_even();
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
    let (ox, oy) = (i64::from(l) << 5, i64::from(t) << 5);
    let mut out = vec![0; width * height * 3];
    out.par_chunks_exact_mut(width * 3)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, pixel) in row.chunks_exact_mut(3).enumerate() {
                let [u, v] = grid(to_source, x as f64, y as f64, 5);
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
                let [u, v] = grid(to_source, x as f64, y as f64, 10);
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
    let [u, v] = grid(to_strip, x, y, 5);
    sample(delta, width, height, u, v)
}

fn sample<T: Copy + Into<f32>>(src: &[T], w: usize, h: usize, x: i64, y: i64) -> [f32; 3] {
    if x <= -32 || y <= -32 || x >= w as i64 * 32 || y >= h as i64 * 32 {
        return [0.; 3];
    }
    let (i, j) = (x >> 5, y >> 5);
    let (u, v) = ((x & 31) as f32 / 32., (y & 31) as f32 / 32.);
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
