use std::collections::VecDeque;

/// Rectangular extrema ignore out-of-bounds samples. For min/max this is
/// equivalent to replicating the boundary pixel, including on single-pixel axes.
#[derive(Clone, Copy)]
pub enum Morphology {
    Dilate,
    Erode,
}

/// Keep the anchor explicit: a radius of 2 covers five taps, but a kernel
/// of width 4 covers offsets -2..=1, as in OpenCV.
#[derive(Clone, Copy)]
pub struct BoxWindow {
    before: usize,
    after: usize,
}

impl BoxWindow {
    pub const fn centered(radius: usize) -> Self {
        Self {
            before: radius,
            after: radius,
        }
    }

    pub const fn anchored(width: usize) -> Self {
        assert!(width > 0, "empty morphology kernel");
        let before = width / 2;
        Self {
            before,
            after: width - 1 - before,
        }
    }

    /// One O(n) pass over a row or column. Equal samples keep the latest
    /// position. Scratch is reused across rows and never shared by workers.
    pub fn extrema_line<T: Copy + PartialOrd>(
        self,
        op: Morphology,
        src: &[T],
        dst: &mut [T],
        queue: &mut VecDeque<usize>,
    ) {
        queue.clear();
        let mut right = 0;
        for (i, out) in dst[..src.len()].iter_mut().enumerate() {
            let end = i.saturating_add(self.after).min(src.len() - 1);
            while right <= end {
                let v = src[right];
                while let Some(&back) = queue.back() {
                    let dominated = match op {
                        Morphology::Dilate => src[back] <= v,
                        Morphology::Erode => src[back] >= v,
                    };
                    if !dominated {
                        break;
                    }
                    queue.pop_back();
                }
                queue.push_back(right);
                right += 1;
            }
            let start = i.saturating_sub(self.before);
            while queue[0] < start {
                queue.pop_front();
            }
            *out = src[queue[0]];
        }
    }

    /// Non-zero pixels mean foreground. Count only in-bounds samples and
    /// output exactly 0 or 1, even for source masks encoded with 255.
    pub fn binary_line(self, op: Morphology, src: &[u8], dst: &mut [u8]) {
        let mut count = 0;
        let mut left = 0;
        let mut right = 0;
        for (i, out) in dst[..src.len()].iter_mut().enumerate() {
            let end = i.saturating_add(self.after).min(src.len() - 1);
            while right <= end {
                count += usize::from(src[right] != 0);
                right += 1;
            }
            while left < i.saturating_sub(self.before) {
                count -= usize::from(src[left] != 0);
                left += 1;
            }
            *out = match op {
                Morphology::Dilate => u8::from(count > 0),
                Morphology::Erode => u8::from(count == right - left),
            };
        }
    }

    /// Separable floating-point mask extrema. Preserve the directional seeds
    /// used in the mask builders, including their handling of NaNs.
    pub fn mask_extrema(self, op: Morphology, src: &[f32], size: [usize; 2]) -> Vec<f32> {
        if size.contains(&0) || (self.before == 0 && self.after == 0) {
            return src.to_vec();
        }
        let samples: Vec<_> = src
            .iter()
            .map(|&v| match op {
                Morphology::Dilate => 0.0_f32.max(v),
                Morphology::Erode => 1.0_f32.min(v),
            })
            .collect();
        self.extrema(op, &samples, size)
    }

    /// Separable filter for a single continuous plane. No thresholding,
    /// normalization or conversion between 0/1 and 0/255 occurs here.
    pub fn extrema<T: Copy + Default + PartialOrd>(
        self,
        op: Morphology,
        src: &[T],
        [w, h]: [usize; 2],
    ) -> Vec<T> {
        if w == 0 || h == 0 || (self.before == 0 && self.after == 0) {
            return src.to_vec();
        }
        let mut queue = VecDeque::with_capacity(
            self.before
                .saturating_add(self.after)
                .saturating_add(2)
                .min(w.max(h)),
        );
        let mut out = vec![T::default(); w * h];
        for (source, target) in src.chunks_exact(w).zip(out.chunks_exact_mut(w)) {
            self.extrema_line(op, source, target, &mut queue);
        }
        let mut column = vec![T::default(); h];
        let mut filtered = vec![T::default(); h];
        for x in 0..w {
            for y in 0..h {
                column[y] = out[y * w + x];
            }
            self.extrema_line(op, &column, &mut filtered, &mut queue);
            for y in 0..h {
                out[y * w + x] = filtered[y];
            }
        }
        out
    }
}

/// Binary ellipse with rounded horizontal spans. The corners differ from
/// testing squared Euclidean distance against radius².
pub fn dilate_disk(src: &[bool], w: usize, h: usize, radius: usize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    let r = radius as i64;
    let half_widths: Vec<i64> = (-r..=r)
        .map(|dy| (((r * r - dy * dy) as f32).sqrt() + 0.5) as i64)
        .collect();
    for y in 0..h {
        for x in 0..w {
            if !src[y * w + x] {
                continue;
            }
            for (k, dy) in (-r..=r).enumerate() {
                let yy = y as i64 + dy;
                if yy < 0 || yy >= h as i64 {
                    continue;
                }
                let x0 = (x as i64 - half_widths[k]).max(0) as usize;
                let x1 = (x as i64 + half_widths[k]).min(w as i64 - 1) as usize;
                out[yy as usize * w + x0..=yy as usize * w + x1].fill(true);
            }
        }
    }
    out
}
