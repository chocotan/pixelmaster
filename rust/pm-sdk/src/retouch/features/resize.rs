use rayon::prelude::*;

// Half-pixel INTER_LINEAR sampling, including replicated edges.
pub(super) fn axis(i: usize, src: usize, dst: usize) -> (usize, usize, f32) {
    let f = ((i as f64 + 0.5) * (src as f64 / dst as f64) - 0.5) as f32;
    let base = f.floor();
    (base as usize, ((base + 1.) as usize).min(src - 1), f - base)
}

pub(super) fn resize_u8<const C: usize>(
    src: &[u8],
    w: usize,
    h: usize,
    dw: usize,
    dh: usize,
) -> Vec<u8> {
    let coord = |i, n, m| {
        let (a, b, t) = axis(i, n, m);
        (a, b, (t * 2048.).round_ties_even() as u32)
    };
    let xs: Vec<_> = (0..dw).map(|x| coord(x, w, dw)).collect();
    let mut out = vec![0; dw * dh * C];
    out.par_chunks_exact_mut(dw * C)
        .enumerate()
        .for_each(|(y, row)| {
            let (y0, y1, ty) = coord(y, h, dh);
            for (pixel, &(x0, x1, tx)) in row.chunks_exact_mut(C).zip(&xs) {
                for (c, dst) in pixel.iter_mut().enumerate() {
                    // U8 resize truncates both vertical products before the final rounding.
                    let sample = |j: usize| {
                        let a = src[(j * w + x0) * C + c] as u32;
                        let b = src[(j * w + x1) * C + c] as u32;
                        (a * (2048 - tx) + b * tx) >> 4
                    };
                    *dst = ((((sample(y0) * (2048 - ty)) >> 16) + ((sample(y1) * ty) >> 16) + 2)
                        >> 2) as u8;
                }
            }
        });
    out
}
