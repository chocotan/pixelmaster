//! Interleaved byte resampling. Keep the byte rounding between consecutive resizes.

pub(super) type Size = (usize, usize);
pub(super) type Rect = [usize; 4]; // left, top, right, bottom (exclusive)

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Filter {
    Area,
    Linear,
}

#[derive(Clone, Copy)]
pub(super) struct View<'a, const C: usize> {
    data: &'a [u8],
    stride: usize,
    size: Size,
}

impl<'a, const C: usize> View<'a, C> {
    pub(super) fn new(data: &'a [u8], size: Size) -> Self {
        debug_assert_eq!(data.len(), size.0 * size.1 * C);
        Self {
            data,
            stride: size.0 * C,
            size,
        }
    }

    pub(super) fn crop(self, [l, t, r, b]: Rect) -> Self {
        debug_assert!(l < r && r <= self.size.0 && t < b && b <= self.size.1);
        Self {
            data: &self.data[t * self.stride + l * C..],
            stride: self.stride,
            size: (r - l, b - t),
        }
    }

    fn row(&self, y: usize) -> &[u8] {
        &self.data[y * self.stride..][..self.size.0 * C]
    }

    pub(super) fn resize(&self, (w, h): Size, filter: Filter) -> Vec<u8> {
        let (sw, sh) = self.size;
        let mut dst = vec![0; w * h * C];
        if (sw, sh) == (w, h) {
            for (y, row) in dst.chunks_exact_mut(w * C).enumerate() {
                row.copy_from_slice(self.row(y));
            }
        } else if filter == Filter::Area && sw >= w && sh >= h {
            if sw % w == 0 && sh % h == 0 {
                self.box_average(&mut dst, w, (sw / w, sh / h));
            } else {
                self.area(&mut dst, (w, h));
            }
        } else {
            // AREA with an expanding axis also uses two taps, but not half-pixel coordinates.
            let xs = axis(sw, w, filter);
            let ys = axis(sh, h, filter);
            for (row, (y0, y1, wy0, wy1)) in dst.chunks_exact_mut(w * C).zip(ys) {
                let (top, bottom) = (self.row(y0), self.row(y1));
                for (pixel, &(x0, x1, wx0, wx1)) in row.chunks_exact_mut(C).zip(&xs) {
                    for c in 0..C {
                        let sample = |src: &[u8]| {
                            (u32::from(src[x0 * C + c]) * wx0 + u32::from(src[x1 * C + c]) * wx1)
                                >> 4
                        };
                        let a = (sample(top) * wy0) >> 16;
                        let b = (sample(bottom) * wy1) >> 16;
                        pixel[c] = ((a + b + 2) >> 2) as u8;
                    }
                }
            }
        }
        dst
    }

    fn box_average(&self, dst: &mut [u8], w: usize, (dx, dy): Size) {
        let scale = 1.0 / (dx * dy) as f32;
        for (y, row) in dst.chunks_exact_mut(w * C).enumerate() {
            for (x, pixel) in row.chunks_exact_mut(C).enumerate() {
                let mut sum = [0u64; C];
                for j in y * dy..(y + 1) * dy {
                    for src in self.row(j)[x * dx * C..][..dx * C].chunks_exact(C) {
                        for c in 0..C {
                            sum[c] += u64::from(src[c]);
                        }
                    }
                }
                for c in 0..C {
                    pixel[c] = if (dx, dy) == (2, 2) {
                        ((sum[c] + 2) >> 2) as u8
                    } else {
                        (sum[c] as f32 * scale).round_ties_even() as u8
                    };
                }
            }
        }
    }

    fn area(&self, dst: &mut [u8], (w, h): Size) {
        let xs = overlaps(self.size.0, w);
        let ys = overlaps(self.size.1, h);
        let mut row = vec![0.0f32; w * C];
        let mut sum = vec![0.0f32; w * C];
        for (i, &(sy, y, wy)) in ys.iter().enumerate() {
            let src = self.row(sy);
            row.fill(0.0);
            for &(sx, x, wx) in &xs {
                for c in 0..C {
                    row[x * C + c] += f32::from(src[sx * C + c]) * wx;
                }
            }
            for (v, &sample) in sum.iter_mut().zip(&row) {
                *v += sample * wy;
            }
            if i + 1 == ys.len() || ys[i + 1].1 != y {
                for (out, v) in dst[y * w * C..].iter_mut().zip(&mut sum) {
                    *out = v.round_ties_even() as u8;
                    *v = 0.0;
                }
            }
        }
    }
}

fn overlaps(src: usize, dst: usize) -> Vec<(usize, usize, f32)> {
    let scale = 1.0 / (dst as f64 / src as f64);
    let mut taps = Vec::with_capacity(src + dst);
    for i in 0..dst {
        let left = i as f64 * scale;
        let right = left + scale;
        let width = scale.min(src as f64 - left);
        let end = (right.floor() as usize).min(src - 1);
        let start = (left.ceil() as usize).min(end);
        if start as f64 - left > 1e-3 {
            taps.push((start - 1, i, ((start as f64 - left) / width) as f32));
        }
        for j in start..end {
            taps.push((j, i, (1.0 / width) as f32));
        }
        let last = right - end as f64;
        if last > 1e-3 {
            taps.push((end, i, (last.min(1.0).min(width) / width) as f32));
        }
    }
    taps
}

fn axis(src: usize, dst: usize, filter: Filter) -> Vec<(usize, usize, u32, u32)> {
    let inv = dst as f64 / src as f64;
    let scale = 1.0 / inv;
    let clip = |i: isize| i.clamp(0, src as isize - 1) as usize;
    (0..dst)
        .map(|i| {
            let (base, t) = match filter {
                Filter::Linear => {
                    let p = ((i as f64 + 0.5) * scale - 0.5) as f32;
                    (p.floor() as isize, p - p.floor())
                }
                Filter::Area => {
                    let base = (i as f64 * scale).floor() as isize;
                    let f = ((i + 1) as f64 - (base + 1) as f64 * inv) as f32;
                    (base, f.max(0.0).fract())
                }
            };
            let q11 = |v: f32| (v * 2048.0).round_ties_even() as u32;
            (clip(base), clip(base + 1), q11(1.0 - t), q11(t))
        })
        .collect()
}

pub(super) fn pyramid_low(rgb: &[u8], mut size: Size) -> Vec<u8> {
    let mut levels = [size; 3];
    let mut image = Vec::new();
    for level in &mut levels {
        *level = size;
        let src = if image.is_empty() { rgb } else { &image };
        image = down(src, size);
        size = (size.0.div_ceil(2), size.1.div_ceil(2));
    }
    for target in levels.into_iter().rev() {
        image = up(&image, size, target);
        size = target;
    }
    image
}

fn reflect_taps(center: usize, len: usize) -> [usize; 5] {
    if len == 1 {
        return [0; 5];
    }
    std::array::from_fn(|i| {
        let x = (center + i).abs_diff(2);
        if x < len {
            x
        } else {
            2 * (len - 1) - x
        }
    })
}

fn down(src: &[u8], (w, h): Size) -> Vec<u8> {
    let (dw, dh) = (w.div_ceil(2), h.div_ceil(2));
    let mut dst = vec![0; dw * dh * 3];
    let mut row = vec![0u16; w * 3];
    let xs: Vec<_> = (0..dw)
        .map(|x| reflect_taps(2 * x, w).map(|v| v * 3))
        .collect();
    for (y, out) in dst.chunks_exact_mut(dw * 3).enumerate() {
        let [a, b, c, d, e] = reflect_taps(2 * y, h).map(|v| &src[v * w * 3..][..w * 3]);
        for (i, v) in row.iter_mut().enumerate() {
            *v = u16::from(a[i])
                + u16::from(e[i])
                + 4 * (u16::from(b[i]) + u16::from(d[i]))
                + 6 * u16::from(c[i]);
        }
        for (pixel, &[a, b, c, d, e]) in out.chunks_exact_mut(3).zip(&xs) {
            for i in 0..3 {
                let v = row[a + i] + row[e + i] + 4 * (row[b + i] + row[d + i]) + 6 * row[c + i];
                pixel[i] = ((v + 128) >> 8) as u8;
            }
        }
    }
    dst
}

// Reflection is on the doubled grid: -2 maps to source 1, 2*n to source n-1.
fn neighbors(i: usize, n: usize) -> [usize; 3] {
    [i.abs_diff(1).min(n - 1), i, (i + 1).min(n - 1)]
}

fn up(src: &[u8], (w, h): Size, (dw, dh): Size) -> Vec<u8> {
    let mut dst = vec![0; dw * dh * 3];
    let mut row = vec![0u16; w * 3];
    for (y, out) in dst.chunks_exact_mut(dw * 3).enumerate() {
        let [a, b, c] = neighbors(y / 2, h).map(|v| &src[v * w * 3..][..w * 3]);
        for (i, v) in row.iter_mut().enumerate() {
            *v = if y % 2 == 0 {
                u16::from(a[i]) + 6 * u16::from(b[i]) + u16::from(c[i])
            } else {
                4 * (u16::from(b[i]) + u16::from(c[i]))
            };
        }
        for (x, pair) in out.chunks_mut(6).enumerate() {
            let [a, b, c] = neighbors(x, w).map(|v| v * 3);
            for i in 0..3 {
                pair[i] = ((row[a + i] + 6 * row[b + i] + row[c + i] + 32) >> 6) as u8;
                if pair.len() == 6 {
                    pair[3 + i] = ((4 * (row[b + i] + row[c + i]) + 32) >> 6) as u8;
                }
            }
        }
    }
    dst
}
