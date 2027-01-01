//! Byte-domain preparation for 8.10. Coordinates are relative to the supplied pre-dye frame.
use std::sync::LazyLock;

const EPS: f64 = f64::from_bits(0x401a028f5c28f5c3);
const TILE: usize = 256;
pub(super) const OVERLAP_THRESHOLD: u8 = 50;
static LOG: LazyLock<[u8; 256]> = LazyLock::new(|| {
    std::array::from_fn(|i| {
        if i == 0 {
            0
        } else {
            (((i as f32 / 255.).log2() + 8.) * 31.875) as u8
        }
    })
});

fn highlight(i: u8) -> u8 {
    if i <= 199 {
        i
    } else {
        (i as f32 * 255. / 254. + 2.) as u8
    }
}

#[derive(Clone, Copy)]
pub(super) struct Rect {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

impl Rect {
    pub fn pad(self, pad: usize, w: usize, h: usize) -> Self {
        let x = self.x.saturating_sub(pad);
        let y = self.y.saturating_sub(pad);
        Self {
            x,
            y,
            w: (self.x + self.w + pad).min(w) - x,
            h: (self.y + self.h + pad).min(h) - y,
        }
    }

    fn offset(self, parent: Self) -> Self {
        Self {
            x: self.x + parent.x,
            y: self.y + parent.y,
            ..self
        }
    }

    pub(super) fn indices(self, stride: usize) -> impl Iterator<Item = usize> {
        (self.y..self.y + self.h).flat_map(move |y| {
            let start = y * stride + self.x;
            start..start + self.w
        })
    }
}

pub(super) struct SoftMask {
    pub rect: Rect,
    pub bytes: Vec<u8>,
}

pub(super) fn select_no_face(
    hair: &[u8],
    candidates: impl IntoIterator<Item = (usize, Vec<u8>)>,
) -> Option<(usize, Vec<u8>)> {
    let mut best = None;
    let mut max_score = 0u64;
    for (slot, candidate) in candidates {
        if candidate.len() != hair.len() {
            continue;
        }
        let score = candidate
            .iter()
            .zip(hair)
            .map(|(&a, &b)| u64::from(a.min(b)))
            .sum::<u64>();
        if score > max_score {
            max_score = score;
            best = Some((slot, candidate));
        }
    }
    best
}

pub(super) fn skip_background(
    mask: &[u8],
    (w, h): (usize, usize),
    bg: (&[u8], usize, usize),
) -> bool {
    let (bytes, bw, bh) = bg;
    if (w, h) != (bw, bh) || bytes.len() != mask.len() {
        return false;
    }
    let (mut total, mut overlap) = (0usize, 0usize);
    for (&m, &b) in mask.iter().zip(bytes) {
        if m > OVERLAP_THRESHOLD {
            total += 1;
            overlap += usize::from(b > OVERLAP_THRESHOLD);
        }
    }
    total > 0 && (overlap as f32) / (total as f32) < 0.5
}

// Clipping the footprint is equivalent to neutral morphology borders (255/0).
fn morph(src: &[u8], w: usize, radii: &[usize], op: fn(u8, u8) -> u8) -> Vec<u8> {
    let h = src.len() / w;
    let r = radii.len() / 2;
    let mut out = src.to_vec();
    for y in 0..h {
        for x in 0..w {
            let p = &mut out[y * w + x];
            if *p == 0 && op(0, 255) == 0 {
                continue;
            }
            for j in y.saturating_sub(r)..=(y + r).min(h - 1) {
                let dx = radii[j + r - y];
                for &v in &src[j * w + x.saturating_sub(dx)..=j * w + (x + dx).min(w - 1)] {
                    *p = op(*p, v);
                }
            }
        }
    }
    out
}

fn bbox(mask: &[u8], w: usize) -> Option<Rect> {
    let (mut left, mut top, mut right, mut bottom) = (w, mask.len() / w, 0, 0);
    for (y, row) in mask.chunks_exact(w).enumerate() {
        if let Some(x) = row.iter().position(|&v| v != 0) {
            left = left.min(x);
            top = top.min(y);
            right = right.max(row.iter().rposition(|&v| v != 0).unwrap() + 1);
            bottom = y + 1;
        }
    }
    (left < right).then(|| Rect {
        x: left,
        y: top,
        w: right - left,
        h: bottom - top,
    })
}

fn protect_hair_seam(mask: &mut [u8], rgb: &[[u8; 3]], w: usize) {
    let Some(roi) = bbox(mask, w) else { return };
    if roi.w < 3 || roi.h < 3 {
        return;
    }
    let crop: Vec<_> = roi.indices(w).map(|i| mask[i]).collect();
    let eroded = morph(&crop, roi.w, &[0, 1, 0], u8::min);
    let opened = morph(&eroded, roi.w, &[0, 1, 0], u8::max);
    let mut hist = [0usize; 25];
    let mut z = Vec::with_capacity(opened.len());
    for (i, &m) in roi.indices(w).zip(&opened) {
        let [r, g, b] = rgb[i].map(u32::from);
        let y = ((77 * r + 150 * g + 29 * b + 128) >> 8) as u8;
        let value = LOG[(y & m) as usize];
        if m >= 51 {
            hist[(value as usize / 10).min(24)] += 1;
        }
        z.push(value as usize);
    }
    let k = (0..25).rev().max_by_key(|&j| hist[j]).unwrap();
    let lo = 10 * k;
    let mut hi = lo + 15;
    let mut tail = 0;
    for j in (k + 1..=24).rev() {
        tail += hist[j];
        if tail >= 100 {
            hi = 10 * j + 5;
            break;
        }
    }
    for ((i, m), value) in roi.indices(w).zip(opened).zip(z) {
        let q = 255 * hi.saturating_sub(lo.max(value)) / (hi - lo);
        mask[i] = if q > 75 {
            m
        } else {
            (m as f32 * ((q + 180) as f32 / 255.)) as u8
        };
    }
}

// Pixel-centred bilinear sampling; use the same phase for RGB and the byte signal.
fn resize<const C: usize>(src: &[[u8; C]], sw: usize, w: usize, h: usize) -> Vec<[u8; C]> {
    let sh = src.len() / sw;
    fn axis(i: usize, from: usize, to: usize) -> (usize, usize, f64) {
        let p = ((i as f64 + 0.5) * from as f64 / to as f64 - 0.5).clamp(0., (from - 1) as f64);
        let a = p as usize;
        (a, (a + 1).min(from - 1), p - a as f64)
    }
    let xs: Vec<_> = (0..w).map(|x| axis(x, sw, w)).collect();
    let mut out = Vec::with_capacity(w * h);
    for y in 0..h {
        let (y0, y1, ty) = axis(y, sh, h);
        for &(x0, x1, tx) in &xs {
            out.push(std::array::from_fn(|c| {
                let row = |j: usize| {
                    src[j * sw + x0][c] as f64 * (1. - tx) + src[j * sw + x1][c] as f64 * tx
                };
                (row(y0) * (1. - ty) + row(y1) * ty).round_ties_even() as u8
            }));
        }
    }
    out
}

pub(super) fn monochrome(rgb: &[[u8; 3]], w: usize) -> bool {
    let mut values = Vec::with_capacity(4096);
    for pixel in resize(rgb, w, 64, 64) {
        let [r, g, b] = pixel.map(|v| v as f32 / 255.);
        let v = r.max(g).max(b);
        if v >= 15. / 255. {
            let s = (v - r.min(g).min(b)) / v;
            if s >= 0.0001 {
                values.push(s);
            }
        }
    }
    let lo = values.len() * 2 / 100;
    let hi = values.len() * 99 / 100;
    if hi - lo <= 204 {
        return true;
    }
    values.sort_unstable_by(f32::total_cmp);
    let sample = &values[lo..hi];
    let mean = sample.iter().map(|&s| f64::from(s)).sum::<f64>() / sample.len() as f64;
    let ss = sample.iter().fold(0f32, |acc, &s| {
        let d = f64::from(s) - mean;
        (f64::from(acc) + d * d) as f32
    });
    values[hi] <= 0.15 && mean <= f64::from(0.085f32) && (ss / sample.len() as f32).sqrt() <= 0.045
}

fn gray([r, g, b]: [u8; 3]) -> u8 {
    ((3735 * u32::from(b) + 19235 * u32::from(g) + 9798 * u32::from(r) + 16384) >> 15) as u8
}

// The final low-chroma copy uses BGR2GRAY on the unchanged RGB byte layout.
// The seam histogram and PM's detail guide above/below use RGB luminance.
pub(super) fn monochrome_gray([r, g, b]: [u8; 3]) -> u8 {
    gray([b, g, r])
}

// Compute once on the complete pre-dye proxy, so adjacent tiles share detail.
pub(super) fn clarity_guide(rgb: &[[u8; 3]], w: usize) -> Vec<f32> {
    let mut mean: Vec<_> = rgb.iter().map(|&px| [f64::from(gray(px))]).collect();
    box_mean(&mut mean, w, 4);
    rgb.iter()
        .zip(mean)
        .map(|(&px, [blur])| (f32::from(gray(px)) - blur as f32) / 255.)
        .collect()
}

// Separable sliding box sums with reflected endpoints (BORDER_REFLECT).
fn box_mean<const N: usize>(data: &mut [[f64; N]], w: usize, r: usize) {
    let h = data.len() / w;
    let mut line = vec![[0.; N]; w.max(h)];
    let area = ((2 * r + 1) * (2 * r + 1)) as f64;
    for (lines, len, step, stride) in [(h, w, 1, w), (w, h, w, 1)] {
        let reflect = |p: usize| {
            let i = (p + 2 * len - r % (2 * len)) % (2 * len);
            i.min(2 * len - 1 - i)
        };
        for j in 0..lines {
            let start = j * stride;
            for i in 0..len {
                line[i] = data[start + i * step];
            }
            let mut sum = [0.; N];
            for i in 0..=2 * r {
                let p = line[reflect(i)];
                for c in 0..N {
                    sum[c] += p[c];
                }
            }
            for i in 0..len {
                data[start + i * step] = sum;
                let a = line[reflect(i)];
                let b = line[reflect(i + 2 * r + 1)];
                for c in 0..N {
                    sum[c] += b[c] - a[c];
                }
            }
        }
    }
    for p in data {
        for v in p {
            *v /= area;
        }
    }
}

fn coefficients([x, y, z, p, xx, xy, xz, yy, yz, zz, xp, yp, zp]: [f64; 13]) -> [f64; 4] {
    // Adjugate of the regularized symmetric 3x3 guide covariance.
    let (a, b, c) = (xx - x * x + EPS, xy - x * y, xz - x * z);
    let (d, e, f) = (yy - y * y + EPS, yz - y * z, zz - z * z + EPS);
    let (aa, ab, ac) = (d * f - e * e, c * e - b * f, b * e - c * d);
    let (dd, de, ff) = (a * f - c * c, b * c - a * e, a * d - b * b);
    let det = a * aa + b * ab + c * ac;
    let (u, v, t) = (xp - x * p, yp - y * p, zp - z * p);
    let ax = (aa * u + ab * v + ac * t) / det;
    let ay = (ab * u + dd * v + de * t) / det;
    let az = (ac * u + de * v + ff * t) / det;
    [ax, ay, az, p - ax * x - ay * y - az * z]
}

fn guided_tile(guide: &[[u8; 3]], signal: &[u8], out: &mut [u8], w: usize, tile: Rect, r: usize) {
    let roi = tile.pad(r, w, signal.len() / w);
    // Sharpen uses BORDER_REFLECT_101, excluding the edge itself.
    let neighbors = |i: usize, len: usize| {
        if len == 1 {
            (0, 0)
        } else {
            (i.abs_diff(1), if i + 1 == len { i - 1 } else { i + 1 })
        }
    };
    let mut moments = Vec::with_capacity(roi.w * roi.h);
    for j in 0..roi.h {
        let (up, down) = neighbors(j, roi.h);
        let row = (roi.y + j) * w + roi.x;
        for i in 0..roi.w {
            let (left, right) = neighbors(i, roi.w);
            let sharp = 5 * signal[row + i] as i32
                - signal[row + left] as i32
                - signal[row + right] as i32
                - signal[(roi.y + up) * w + roi.x + i] as i32
                - signal[(roi.y + down) * w + roi.x + i] as i32;
            let p = sharp.clamp(0, 255) as f64;
            let [x, y, z] = guide[row + i].map(f64::from);
            moments.push([
                x,
                y,
                z,
                p,
                x * x,
                x * y,
                x * z,
                y * y,
                y * z,
                z * z,
                x * p,
                y * p,
                z * p,
            ]);
        }
    }
    box_mean(&mut moments, roi.w, r);
    let mut coeffs: Vec<_> = moments.into_iter().map(coefficients).collect();
    box_mean(&mut coeffs, roi.w, r);
    for j in tile.y..tile.y + tile.h {
        for i in tile.x..tile.x + tile.w {
            let [a, b, c, d] = coeffs[(j - roi.y) * roi.w + i - roi.x];
            let [x, y, z] = guide[j * w + i].map(f64::from);
            out[j * w + i] = (a * x + b * y + c * z + d).round_ties_even() as u8;
        }
    }
}

fn refine(mut mask: Vec<u8>, rgb: &[[u8; 3]], frame: Rect) -> Option<SoftMask> {
    for m in &mut mask {
        *m = highlight(*m);
    }
    // The erosion locates the inner ROI only; never feed it into the filter.
    let bounds = bbox(&morph(&mask, frame.w, &[1, 1, 1], u8::min), frame.w)?;
    if bounds.w <= 2 || bounds.h <= 2 {
        return None;
    }
    let roi = bounds.pad(31, frame.w, frame.h);
    if roi.w < 5 || roi.h < 5 {
        return None;
    }
    let long = roi.w.max(roi.h);
    let (w, h) = if long > 1500 {
        ((roi.w * 1500 / long).max(1), (roi.h * 1500 / long).max(1))
    } else {
        (roi.w, roi.h)
    };
    let mut signal: Vec<_> = roi.indices(frame.w).map(|i| mask[i]).collect();
    let mut guide: Vec<_> = roi.indices(frame.w).map(|i| rgb[i]).collect();
    if long > 1500 {
        signal = resize(signal.as_chunks::<1>().0, roi.w, w, h).into_flattened();
        guide = resize(&guide, roi.w, w, h);
    }
    for byte in guide.as_flattened_mut() {
        *byte = LOG[*byte as usize];
    }
    let n = w.max(h) / 78;
    let r = (n + (n & 1)).saturating_sub(1).clamp(1, 21);
    let mut bytes = signal.clone();
    for y in (0..h).step_by(TILE) {
        for x in (0..w).step_by(TILE) {
            let tile = Rect {
                x,
                y,
                w: TILE.min(w - x),
                h: TILE.min(h - y),
            };
            let (min, max) = tile.indices(w).fold((255u8, 0u8), |(lo, hi), i| {
                (lo.min(signal[i]), hi.max(signal[i]))
            });
            if max - min > 25 {
                guided_tile(&guide, &signal, &mut bytes, w, tile, r);
            }
        }
    }
    for m in &mut bytes {
        *m = highlight(*m);
    }
    if long > 1500 {
        bytes = resize(bytes.as_chunks::<1>().0, w, roi.w, roi.h).into_flattened();
    }
    Some(SoftMask {
        rect: roi.offset(frame),
        bytes,
    })
}

pub(super) fn outer(hp: &[u8], w: usize) -> Option<Rect> {
    let eroded = morph(hp, w, &[0, 2, 2, 2, 0], u8::min);
    Some(bbox(&eroded, w)?.pad(31, w, hp.len() / w))
}

pub(super) fn prepare(
    rgb: &[[u8; 3]],
    crop: Rect,
    mut mask: Vec<u8>,
    faces: bool,
) -> Option<SoftMask> {
    if faces {
        protect_hair_seam(&mut mask, rgb, crop.w);
    }
    refine(mask, rgb, crop)
}
