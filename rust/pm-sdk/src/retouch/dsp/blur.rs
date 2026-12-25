/// O(N) separable 2D box blur for planar interleaved RGB (`edge * edge * 3`).
pub(crate) fn box_blur_rgb_2d(rgb: &[f32], edge: usize, r: usize) -> Vec<f32> {
    if edge == 0 || r == 0 {
        return rgb.to_vec();
    }
    let mut tmp = vec![0.0f32; edge * edge * 3];
    let mut dst = vec![0.0f32; edge * edge * 3];
    for y in 0..edge {
        let row = y * edge;
        for c in 0..3 {
            let mut sum = 0.0f32;
            let init_end = r.min(edge - 1);
            for x in 0..=init_end {
                sum += rgb[(row + x) * 3 + c];
            }
            for x in 0..edge {
                let x0 = x.saturating_sub(r);
                let x1 = (x + r).min(edge - 1);
                if x > 0 {
                    if x + r < edge {
                        sum += rgb[(row + x + r) * 3 + c];
                    }
                    if x > r {
                        sum -= rgb[(row + x - r - 1) * 3 + c];
                    }
                }
                tmp[(row + x) * 3 + c] = sum / (x1 - x0 + 1) as f32;
            }
        }
    }
    for x in 0..edge {
        for c in 0..3 {
            let mut sum = 0.0f32;
            let init_end = r.min(edge - 1);
            for y in 0..=init_end {
                sum += tmp[(y * edge + x) * 3 + c];
            }
            for y in 0..edge {
                let y0 = y.saturating_sub(r);
                let y1 = (y + r).min(edge - 1);
                if y > 0 {
                    if y + r < edge {
                        sum += tmp[((y + r) * edge + x) * 3 + c];
                    }
                    if y > r {
                        sum -= tmp[((y - r - 1) * edge + x) * 3 + c];
                    }
                }
                dst[(y * edge + x) * 3 + c] = sum / (y1 - y0 + 1) as f32;
            }
        }
    }
    dst
}

/// O(N) separable 2D box blur for single-channel image (`edge * edge`).
pub(crate) fn box_blur_gray_2d(src: &[f32], edge: usize, r: usize) -> Vec<f32> {
    if edge == 0 || r == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0f32; edge * edge];
    let mut dst = vec![0.0f32; edge * edge];
    for y in 0..edge {
        let row = y * edge;
        let mut sum = 0.0f32;
        let init_end = r.min(edge - 1);
        for x in 0..=init_end {
            sum += src[row + x];
        }
        for x in 0..edge {
            let x0 = x.saturating_sub(r);
            let x1 = (x + r).min(edge - 1);
            if x > 0 {
                if x + r < edge {
                    sum += src[row + x + r];
                }
                if x > r {
                    sum -= src[row + x - r - 1];
                }
            }
            tmp[row + x] = sum / (x1 - x0 + 1) as f32;
        }
    }
    for x in 0..edge {
        let mut sum = 0.0f32;
        let init_end = r.min(edge - 1);
        for y in 0..=init_end {
            sum += tmp[y * edge + x];
        }
        for y in 0..edge {
            let y0 = y.saturating_sub(r);
            let y1 = (y + r).min(edge - 1);
            if y > 0 {
                if y + r < edge {
                    sum += tmp[(y + r) * edge + x];
                }
                if y > r {
                    sum -= tmp[(y - r - 1) * edge + x];
                }
            }
            dst[y * edge + x] = sum / (y1 - y0 + 1) as f32;
        }
    }
    dst
}

/// Normalized convolution RGB blur with per-pixel weights `weights` (zero-weight exterior pixels
/// never bleed into masked skin boundaries). Returns `(blurred_rgb, weight_coverage)`.
#[allow(dead_code)]
pub(crate) fn normalized_masked_blur_rgb(
    rgb: &[f32],
    weights: &[f32],
    edge: usize,
    r: usize,
) -> (Vec<f32>, Vec<f32>) {
    let n = edge * edge;
    let mut weighted = vec![0.0f32; n * 3];
    for i in 0..n {
        let w = weights[i];
        if w > 0.0 {
            let p = i * 3;
            weighted[p] = rgb[p] * w;
            weighted[p + 1] = rgb[p + 1] * w;
            weighted[p + 2] = rgb[p + 2] * w;
        }
    }
    let num = box_blur_rgb_2d(&weighted, edge, r);
    let den = box_blur_gray_2d(weights, edge, r);
    let mut out = vec![0.0f32; n * 3];
    for i in 0..n {
        let d = den[i];
        let p = i * 3;
        if d > 1e-4 {
            let inv = 1.0 / d;
            out[p] = (num[p] * inv).clamp(0.0, 1.0);
            out[p + 1] = (num[p + 1] * inv).clamp(0.0, 1.0);
            out[p + 2] = (num[p + 2] * inv).clamp(0.0, 1.0);
        } else {
            out[p] = rgb[p];
            out[p + 1] = rgb[p + 1];
            out[p + 2] = rgb[p + 2];
        }
    }
    (out, den)
}

#[inline]
fn push_monotone_extrema(
    deque: &mut Vec<(usize, f32)>,
    head: usize,
    idx: usize,
    val: f32,
    is_max: bool,
) {
    while deque.len() > head {
        let tail = deque[deque.len() - 1].1;
        let dominated = if is_max { val >= tail } else { val <= tail };
        if dominated {
            deque.pop();
        } else {
            break;
        }
    }
    deque.push((idx, val));
}

#[inline]
fn morph_pass_1d(
    edge: usize,
    radius: usize,
    is_max: bool,
    deque: &mut Vec<(usize, f32)>,
    get: impl Fn(usize, usize) -> f32,
    mut set: impl FnMut(usize, usize, f32),
) {
    let init_end = radius.min(edge - 1);
    for outer in 0..edge {
        deque.clear();
        let mut head = 0usize;
        for k in 0..=init_end {
            let raw = get(outer, k);
            let v = if is_max { 0.0f32.max(raw) } else { 1.0f32.min(raw) };
            push_monotone_extrema(deque, head, k, v, is_max);
        }
        for inner in 0..edge {
            let next_right = inner + radius;
            if inner > 0 && next_right < edge {
                let raw = get(outer, next_right);
                let v = if is_max { 0.0f32.max(raw) } else { 1.0f32.min(raw) };
                push_monotone_extrema(deque, head, next_right, v, is_max);
            }
            let min_idx = inner.saturating_sub(radius);
            while deque[head].0 < min_idx {
                head += 1;
            }
            set(outer, inner, deque[head].1);
        }
    }
}

/// Exact O(edge^2) separable 2D morphological dilation (`is_max = true`) or erosion (`is_max = false`).
pub(crate) fn morph_extrema_2d(src: &[f32], edge: usize, radius: usize, is_max: bool) -> Vec<f32> {
    if edge == 0 || radius == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0f32; edge * edge];
    let mut dst = vec![0.0f32; edge * edge];
    let mut deque: Vec<(usize, f32)> = Vec::with_capacity((radius * 2 + 2).min(edge + 2));
    morph_pass_1d(
        edge,
        radius,
        is_max,
        &mut deque,
        |y, x| src[y * edge + x],
        |y, x, v| tmp[y * edge + x] = v,
    );
    morph_pass_1d(
        edge,
        radius,
        is_max,
        &mut deque,
        |x, y| tmp[y * edge + x],
        |x, y, v| dst[y * edge + x] = v,
    );
    dst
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
