//! Separable filters whose border and rounding rules are part of the image contract.

/// Mirror without repeating either endpoint. The one-pixel case is constant.
#[inline]
pub fn reflect101(mut index: isize, length: isize) -> usize {
    if length <= 1 {
        return 0;
    }
    while index < 0 || index >= length {
        index = if index < 0 {
            -index
        } else {
            2 * length - 2 - index
        };
    }
    index as usize
}

/// Reflect-101 box pass with f32 sliding differences. The stride applies
/// to the input only, so a column can be written to a contiguous row.
#[inline]
pub fn reflected_mean_line<T: Copy + Into<f32>>(
    src: &[T],
    dst: &mut [f32],
    stride: usize,
    size: usize,
) {
    let anchor = (size / 2) as isize;
    let inv = 1.0 / size as f32;
    let len = dst.len() as isize;
    let at = |i: usize| -> f32 { src[reflect101(i as isize - anchor, len) * stride].into() };
    let mut sum: f32 = (0..size).map(at).sum();
    for (i, value) in dst.iter_mut().enumerate() {
        *value = sum * inv;
        sum += at(i + size) - at(i);
    }
}

/// Replicate edge samples and normalize by the full window. Adding the
/// initial taps one at a time preserves the f32 recurrence at both borders.
#[inline]
pub fn clamped_mean_line(
    length: usize,
    radius: usize,
    sample: impl Fn(usize) -> f32,
    mut store: impl FnMut(usize, f32),
) {
    if length == 0 {
        return;
    }
    let inv = 1.0 / (2 * radius + 1) as f32;
    let mut sum = 0.0;
    for tap in 0..=2 * radius {
        sum += sample(tap.saturating_sub(radius).min(length - 1));
    }
    store(0, sum * inv);
    for i in 1..length {
        let remove = (i - 1).saturating_sub(radius);
        let add = (i + radius).min(length - 1);
        sum += sample(add) - sample(remove);
        store(i, sum * inv);
    }
}

/// Edge-clamped triangular convolution. Each axis truncates to u8 before
/// the next pass, as required by the portrait skin and catchlight masks.
pub fn triangular_blur_u8(src: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut out = vec![0; w * h];
    let mut sums = vec![0; w.max(h) + radius];
    for (row, dst) in src.chunks_exact(w).zip(out.chunks_exact_mut(w)) {
        triangular_line(row, dst, radius, &mut sums);
    }
    let mut column = vec![0; h];
    let mut filtered = vec![0; h];
    for x in 0..w {
        for y in 0..h {
            column[y] = out[y * w + x];
        }
        triangular_line(&column, &mut filtered, radius, &mut sums);
        for y in 0..h {
            out[y * w + x] = filtered[y];
        }
    }
    out
}

fn triangular_line(src: &[u8], dst: &mut [u8], radius: usize, sums: &mut [u64]) {
    // Two exact box sums produce weights radius + 1 - |offset|.
    let n = src.len();
    let sample = |i: usize| u64::from(src[i.saturating_sub(radius).min(n - 1)]);
    let mut sum = (0..=radius).map(sample).sum::<u64>();
    sums[0] = sum;
    for i in 1..n + radius {
        sum = sum + sample(i + radius) - sample(i - 1);
        sums[i] = sum;
    }
    let divisor = (radius as u64 + 1).pow(2);
    let mut weighted = sums[..=radius].iter().sum::<u64>();
    dst[0] = (weighted / divisor) as u8;
    for i in 1..n {
        weighted = weighted + sums[i + radius] - sums[i - 1];
        dst[i] = (weighted / divisor) as u8;
    }
}

/// A clipped window divides by the number of in-bounds samples on each
/// axis. Keep the separate f32 addition and subtraction in that order.
pub fn box_mean_clipped<const CHANNELS: usize>(
    src: &[f32],
    [w, h]: [usize; 2],
    radius: usize,
) -> Vec<f32> {
    if w == 0 || h == 0 || radius == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0; w * h * CHANNELS];
    let mut out = vec![0.0; tmp.len()];
    for y in 0..h {
        for c in 0..CHANNELS {
            let start = y * w * CHANNELS + c;
            mean_line(&src[start..], &mut tmp[start..], w, CHANNELS, radius);
        }
    }
    let stride = w * CHANNELS;
    for i in 0..stride {
        mean_line(&tmp[i..], &mut out[i..], h, stride, radius);
    }
    out
}

fn mean_line(src: &[f32], dst: &mut [f32], len: usize, stride: usize, radius: usize) {
    let mut sum = 0.0;
    for i in 0..=radius.min(len - 1) {
        sum += src[i * stride];
    }
    for i in 0..len {
        let right = i.saturating_add(radius);
        if i > 0 && right < len {
            sum += src[right * stride];
        }
        if i > radius {
            sum -= src[(i - radius - 1) * stride];
        }
        let count = right.min(len - 1) - i.saturating_sub(radius) + 1;
        dst[i * stride] = sum / count as f32;
    }
}
