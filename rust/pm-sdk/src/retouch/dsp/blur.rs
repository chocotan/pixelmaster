use pm_render_contract::raster::{box_mean_clipped, BoxWindow, Morphology};

pub(crate) fn box_blur_gray_2d(src: &[f32], edge: usize, r: usize) -> Vec<f32> {
    box_mean_clipped::<1>(src, [edge, edge], r)
}

/// Keep f32 accumulation distinct from the wide accumulator in wrinkle masks.
pub(crate) fn box_blur_reflected<T: Copy + Into<f32> + Sync>(
    src: &[T],
    w: usize,
    h: usize,
    size: usize,
) -> Vec<f32> {
    use pm_render_contract::raster::reflected_mean_line;
    use rayon::prelude::*;

    let mut rows = vec![0.0; w * h];
    rows.par_chunks_exact_mut(w)
        .zip(src.par_chunks_exact(w))
        .for_each(|(dst, row)| reflected_mean_line(row, dst, 1, size));
    let mut columns = vec![0.0; w * h];
    columns.par_chunks_exact_mut(h)
        .enumerate()
        .for_each(|(x, col)| reflected_mean_line(&rows[x..], col, w, size));
    rows.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            for x in 0..w {
                row[x] = columns[x * h + y];
            }
        });
    rows
}

/// Mask defaults are directional: 0 limits dilation, 1 limits erosion.
pub(crate) fn morph_extrema_2d(src: &[f32], edge: usize, radius: usize, is_max: bool) -> Vec<f32> {
    let op = if is_max { Morphology::Dilate } else { Morphology::Erode };
    BoxWindow::centered(radius).mask_extrema(op, src, [edge, edge])
}

/// Separable O(edge^2) morphological dilation followed by box feathering for single-channel ROI masks.
pub(crate) fn dilate_blur_2d(src: &[f32], edge: usize, dilate_r: usize, blur_r: usize) -> Vec<f32> {
    if edge == 0 {
        return src.to_vec();
    }
    if (dilate_r > 0 || blur_r > 0) && src.iter().all(|&v| v <= 0.0) {
        return vec![0.0f32; src.len()];
    }
    let mut dst = morph_extrema_2d(src, edge, dilate_r, true);
    if blur_r > 0 {
        let blurred = box_blur_gray_2d(&dst, edge, blur_r);
        for (o, &v) in dst.iter_mut().zip(blurred.iter()) {
            let v = v.clamp(0.0, 1.0);
            *o = if v < (1.0 / 255.0) { 0.0 } else { v };
        }
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_extrema_2d(src: &[f32], edge: usize, radius: usize, is_max: bool) -> Vec<f32> {
        if edge == 0 || radius == 0 {
            return src.to_vec();
        }
        let mut tmp = vec![0.0f32; edge * edge];
        let mut dst = vec![0.0f32; edge * edge];
        let init = if is_max { 0.0f32 } else { 1.0f32 };
        for y in 0..edge {
            let row = y * edge;
            for x in 0..edge {
                let x0 = x.saturating_sub(radius);
                let x1 = (x + radius).min(edge - 1);
                let mut acc = init;
                for nx in x0..=x1 {
                    acc = if is_max { acc.max(src[row + nx]) } else { acc.min(src[row + nx]) };
                }
                tmp[row + x] = acc;
            }
        }
        for y in 0..edge {
            let y0 = y.saturating_sub(radius);
            let y1 = (y + radius).min(edge - 1);
            for x in 0..edge {
                let mut acc = init;
                for ny in y0..=y1 {
                    acc = if is_max { acc.max(tmp[ny * edge + x]) } else { acc.min(tmp[ny * edge + x]) };
                }
                dst[y * edge + x] = acc;
            }
        }
        dst
    }

    #[test]
    fn morph_extrema_2d_matches_naive_across_radii() {
        for edge in [1usize, 7, 32, 65] {
            let src: Vec<f32> = (0..edge * edge)
                .map(|i| (((i * 37 + 13) % 101) as f32 - 5.0) / 90.0)
                .collect();
            for radius in [0usize, 1, 2, 5, 16, 40, 96] {
                for is_max in [true, false] {
                    let expected = naive_extrema_2d(&src, edge, radius, is_max);
                    let actual = morph_extrema_2d(&src, edge, radius, is_max);
                    assert_eq!(actual, expected, "mismatch edge={edge} radius={radius} is_max={is_max}");
                }
            }
        }
    }
}
