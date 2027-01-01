//! Spatial kernels for masks and interleaved fields. Kernel construction
//! stays separate from convolution because the rounding of the taps matters.

use super::reflect101;

#[derive(Clone, Copy)]
pub enum Border {
    Clamp,
    Reflect101,
    Zero,
}

impl Border {
    #[inline]
    fn sample(self, i: isize, len: usize) -> Option<usize> {
        match self {
            Self::Clamp => Some(i.clamp(0, len as isize - 1) as usize),
            Self::Reflect101 => Some(reflect101(i, len as isize)),
            Self::Zero => ((i as usize) < len).then_some(i as usize),
        }
    }
}

/// Full, odd-length Gaussian taps normalized by division in f32.
/// Other profiles use half-kernels, f64 coefficients or reciprocal scaling.
pub fn gaussian_weights(sigma: f32, radius: usize) -> Vec<f32> {
    let mut weights: Vec<f32> = (0..=2 * radius)
        .map(|i| {
            let d = i as f32 - radius as f32;
            (-0.5 * d * d / (sigma * sigma)).exp()
        })
        .collect();
    let total: f32 = weights.iter().sum();
    for weight in &mut weights {
        *weight /= total;
    }
    weights
}

/// Coefficients are accumulated in source order, with no intermediate
/// clipping or quantization. Row methods also support caller-owned workers.
#[derive(Clone, Copy)]
pub struct SeparableKernel<'a> {
    taps: &'a [f32],
    border: Border,
}

impl<'a> SeparableKernel<'a> {
    pub fn new(taps: &'a [f32], border: Border) -> Self {
        assert!(taps.len() % 2 == 1, "expected an odd number of taps");
        Self { taps, border }
    }

    #[inline]
    pub fn horizontal<T: Copy + Into<f32>>(self, src: &[T], dst: &mut [f32], channels: usize) {
        debug_assert_eq!(src.len(), dst.len());
        debug_assert_eq!(src.len() % channels, 0);
        let width = src.len() / channels;
        let radius = (self.taps.len() / 2) as isize;
        for (x, pixel) in dst.chunks_exact_mut(channels).enumerate() {
            for (channel, value) in pixel.iter_mut().enumerate() {
                let mut sum = 0.0;
                for (k, &weight) in self.taps.iter().enumerate() {
                    if let Some(sx) = self.border.sample(x as isize + k as isize - radius, width) {
                        let sample: f32 = src[sx * channels + channel].into();
                        sum += sample * weight;
                    }
                }
                *value = sum;
            }
        }
    }

    #[inline]
    pub fn vertical(self, tmp: &[f32], y: usize, dst: &mut [f32]) {
        let stride = dst.len();
        let height = tmp.len() / stride;
        debug_assert!(y < height && tmp.len() % stride == 0);
        let radius = (self.taps.len() / 2) as isize;
        if matches!(self.border, Border::Zero) {
            dst.fill(0.0);
        }
        for (k, &weight) in self.taps.iter().enumerate() {
            if let Some(sy) = self.border.sample(y as isize + k as isize - radius, height) {
                let source = &tmp[sy * stride..(sy + 1) * stride];
                // Seed from the first product to preserve signed zero in vector fields.
                if k == 0 {
                    for (value, &sample) in dst.iter_mut().zip(source) {
                        *value = sample * weight;
                    }
                } else {
                    for (value, &sample) in dst.iter_mut().zip(source) {
                        *value += sample * weight;
                    }
                }
            }
        }
    }

    /// In-place, single-plane variant with one temporary plane.
    pub fn apply(self, plane: &mut [f32], width: usize) {
        if width == 0 || plane.is_empty() {
            return;
        }
        let mut tmp = vec![0.0; plane.len()];
        for (src, dst) in plane.chunks_exact(width).zip(tmp.chunks_exact_mut(width)) {
            self.horizontal(src, dst, 1);
        }
        for (y, dst) in plane.chunks_exact_mut(width).enumerate() {
            self.vertical(&tmp, y, dst);
        }
    }
}
