//! Fitting rules for native landmark sets. The scalar type, axis of
//! reflection and summation order are part of each endpoint's pixel grid.
use super::{Affine2x3, Similarity};
use pm_ai::anatomy::lm194::TOTAL as NATIVE_LANDMARKS;

pub(in crate::retouch::features) type Points194 = [[f32; 2]; NATIVE_LANDMARKS];

/// HYQ and Jawline first select the full face, then refit after local f32
/// translation. Subtracting the origin from a fitted transform changes rounding.
pub(in crate::retouch::features) struct NativeAlignment {
    pub(in crate::retouch::features) rect: [u32; 4],
    pub(in crate::retouch::features) fit: NativeSimilarity,
    pub(in crate::retouch::features) aligned: Points194,
}

impl NativeAlignment {
    pub(in crate::retouch::features) fn fit(
        points: &Points194,
        target: &Points194,
        full: (u32, u32),
        side: usize,
        y_sign: f32,
        feature: &'static str,
    ) -> anyhow::Result<Option<Self>> {
        const MIN_SIDE: u32 = 10;
        anyhow::ensure!(full.0 > 0 && full.1 > 0, "{feature} empty native image");
        let bounds = NativeSimilarity::fit(points, target, y_sign, feature)?
            .inverse()
            .bounds([0, 0, side, side], feature)?;
        let rect = std::array::from_fn(|i| {
            bounds[i].clamp(0, i64::from([full.0, full.1][i % 2] - 1)) as u32
        });
        let [l, t, r, b] = rect;
        if r - l < MIN_SIDE || b - t < MIN_SIDE {
            return Ok(None);
        }
        let local = points.map(|[x, y]| [x - l as f32, y - t as f32]);
        let fit = NativeSimilarity::fit(&local, target, y_sign, feature)?;
        let aligned = local.map(|p| fit.project(p));
        Ok(Some(Self { rect, fit, aligned }))
    }
}

/// Native f32 bounds use a reciprocal and group the y term with translation.
/// Preserve that order before computing the floor-rounded ROI edges.
#[derive(Clone, Copy)]
pub(in crate::retouch::features) struct NativeSimilarity {
    pub(in crate::retouch::features) a: f32,
    pub(in crate::retouch::features) b: f32,
    pub(in crate::retouch::features) y_sign: f32,
    pub(in crate::retouch::features) tx: f32,
    pub(in crate::retouch::features) ty: f32,
}

impl NativeSimilarity {
    fn fit(
        src: &Points194,
        dst: &Points194,
        y_sign: f32,
        feature: &'static str,
    ) -> anyhow::Result<Self> {
        // Fit a rotation and scale after restoring landmark handedness.
        // The same reflection must be present in both image warps.
        let mean = |p: &Points194, c: usize| {
            p.iter().map(|q| q[c]).sum::<f32>() * (1. / NATIVE_LANDMARKS as f32)
        };
        let (sx, sy, dx, dy) = (mean(src, 0), mean(src, 1), mean(dst, 0), mean(dst, 1));
        let (mut xx, mut yy, mut xy, mut dot, mut cross) = (0., 0., 0., 0., 0.);
        for (s, t) in src.iter().zip(dst) {
            let (x, y) = (s[0] - sx, y_sign * (s[1] - sy));
            let (u, v) = (t[0] - dx, t[1] - dy);
            xx += x * x;
            yy += y * y;
            xy += x * y;
            dot += x * u + y * v;
            cross += x * v - y * u;
        }
        anyhow::ensure!(xx * yy > xy * xy, "{feature} degenerate native landmarks");
        let (a, b) = (dot / (xx + yy), cross / (xx + yy));
        let tx = dx - (a * sx - b * y_sign * sy);
        let ty = dy - (b * sx + a * y_sign * sy);
        let det = a * a + b * b;
        anyhow::ensure!(
            det > 0.
                && det.recip().is_finite()
                && det.is_finite()
                && tx.is_finite()
                && ty.is_finite(),
            "{feature} invalid similarity fit"
        );
        Ok(Self {
            a,
            b,
            y_sign,
            tx,
            ty,
        })
    }

    #[inline]
    pub(in crate::retouch::features) fn project(self, [x, y]: [f32; 2]) -> [f32; 2] {
        let y = self.y_sign * y;
        [
            self.a * x + (-self.b * y + self.tx),
            self.b * x + (self.a * y + self.ty),
        ]
    }

    fn inverse(self) -> Self {
        let scale = (self.a * self.a + self.b * self.b).recip();
        let (a, b) = (self.a * scale, -self.y_sign * self.b * scale);
        Self {
            a,
            b,
            y_sign: self.y_sign,
            tx: -a * self.tx + b * self.y_sign * self.ty,
            ty: -b * self.tx - a * self.y_sign * self.ty,
        }
    }

    pub(in crate::retouch::features) fn matrix(self) -> [f32; 6] {
        let Self {
            a,
            b,
            y_sign,
            tx,
            ty,
        } = self;
        [a, -b * y_sign, tx, b, a * y_sign, ty]
    }

    /// Width/height window in input pixels. Include the floored last
    /// projected sample when returning the half-open output bounds.
    pub(in crate::retouch::features) fn bounds(
        self,
        [x, y, w, h]: [usize; 4],
        feature: &'static str,
    ) -> anyhow::Result<[i64; 4]> {
        let mut bounds = [i64::MAX, i64::MAX, i64::MIN, i64::MIN];
        for i in [x, x + w] {
            for j in [y, y + h] {
                let p = self.project([i as f32, j as f32]);
                for c in 0..2 {
                    anyhow::ensure!(
                        p[c].abs() < i32::MAX as f32,
                        "{feature} invalid projected bounds"
                    );
                    let v = p[c].floor() as i64;
                    bounds[c] = bounds[c].min(v);
                    bounds[c + 2] = bounds[c + 2].max(v + 1);
                }
            }
        }
        Ok(bounds)
    }
}

/// Qyd and eyelid accumulate each point's squared radius before adding
/// the next point. Separate x/y sums change the final subpixel translation.
pub(in crate::retouch::features) fn fit_variance(
    src: &[[f32; 2]],
    dst: &[[f32; 2]],
    y_sign: f64,
    min_variance: f64,
) -> Option<Similarity> {
    let n = src.len().min(dst.len());
    let mean =
        |p: &[[f32; 2]], c: usize| p[..n].iter().map(|q| f64::from(q[c])).sum::<f64>() / n as f64;
    let (sx, sy, dx, dy) = (mean(src, 0), mean(src, 1), mean(dst, 0), mean(dst, 1));
    let (mut var, mut dot, mut cross) = (0., 0., 0.);
    for (s, t) in src.iter().zip(dst) {
        let (x, y) = (f64::from(s[0]) - sx, y_sign * (f64::from(s[1]) - sy));
        let (u, v) = (f64::from(t[0]) - dx, f64::from(t[1]) - dy);
        var += x * x + y * y;
        dot += x * u + y * v;
        cross += x * v - y * u;
    }
    (var > min_variance && var.is_finite())
        .then(|| Similarity::from_centers([dot / var, cross / var], y_sign, [sx, sy], [dx, dy]))
}

/// Covariance-gated landmark fits only. The eye-bag fit accumulates the
/// variance in a different order and has an independent degeneracy rule.
pub(in crate::retouch::features) fn fit_non_collinear<const N: usize>(
    src: &[[f32; 2]; N],
    dst: &[[f32; 2]; N],
    y_sign: f64,
) -> Option<Similarity> {
    // This is the determinant of the unnormalized landmark scatter matrix
    // in the input coordinate space (pixel⁴), not an inverse-matrix cutoff.
    const MIN_SCATTER_DET: f64 = 1e-8;
    let mean =
        |p: &[[f32; 2]; N], c: usize| p.iter().map(|q| f64::from(q[c])).sum::<f64>() / N as f64;
    let (sx, sy, dx, dy) = (mean(src, 0), mean(src, 1), mean(dst, 0), mean(dst, 1));
    let (mut xx, mut yy, mut xy, mut dot, mut cross) = (0.0, 0.0, 0.0, 0.0, 0.0);
    for (s, t) in src.iter().zip(dst) {
        let (x, y) = (f64::from(s[0]) - sx, y_sign * (f64::from(s[1]) - sy));
        let (u, v) = (f64::from(t[0]) - dx, f64::from(t[1]) - dy);
        xx += x * x;
        yy += y * y;
        xy += x * y;
        dot += x * u + y * v;
        cross += x * v - y * u;
    }
    (xx * yy - xy * xy > MIN_SCATTER_DET).then(|| {
        let coefficients = [dot / (xx + yy), cross / (xx + yy)];
        Similarity::from_centers(coefficients, y_sign, [sx, sy], [dx, dy])
    })
}

/// Fits shared by the native de-oil, lighting and double-chin operations.
/// Reject a collapsed output independently of the input scatter check.
pub(in crate::retouch::features) fn fit_template<const N: usize>(
    src: &[[f32; 2]; N],
    dst: &[[f32; 2]; N],
    y_sign: f64,
    feature: &'static str,
) -> anyhow::Result<Similarity> {
    const MIN_SCALE_SQUARED: f64 = 1e-12;
    let fit = fit_non_collinear(src, dst, y_sign)
        .ok_or_else(|| anyhow::anyhow!("{feature} degenerate {N} landmarks"))?;
    let det = fit.scale_squared();
    anyhow::ensure!(
        det.is_finite() && det > MIN_SCALE_SQUARED,
        "{feature} singular similarity"
    );
    Ok(fit)
}

/// Reflected-X templates share the fitted rotation and centers. The caller
/// preserves the native order of the first-column and translation products.
pub(in crate::retouch::features) struct HorizontalFit {
    pub(in crate::retouch::features) a: f64,
    pub(in crate::retouch::features) b: f64,
    pub(in crate::retouch::features) x_sign: f64,
    pub(in crate::retouch::features) source: [f64; 2],
    pub(in crate::retouch::features) target: [f64; 2],
}

impl HorizontalFit {
    /// Lipline folds the reflected first column into the translation.
    pub(in crate::retouch::features) fn into_affine(self) -> Affine2x3 {
        let Self {
            a,
            b,
            x_sign,
            source: [sx, sy],
            target: [dx, dy],
        } = self;
        let tx = dx - x_sign * a * sx + b * sy;
        let ty = dy - x_sign * b * sx - a * sy;
        Affine2x3 {
            m: [[x_sign * a, -b, tx], [x_sign * b, a, ty]],
        }
    }
}

pub(in crate::retouch::features) fn fit_horizontal(
    src: &Points194,
    dst: &Points194,
    mirrored: bool,
    feature: &'static str,
) -> anyhow::Result<HorizontalFit> {
    // The scatter trace is in pixel². The fitted scale is a ratio.
    const MIN_SPREAD_PX_SQUARED: f64 = 1e-8;
    const MIN_SCALE_SQUARED: f64 = 1e-12;
    let x_sign = if mirrored { -1.0 } else { 1.0 };
    let mean = |p: &Points194, c: usize| {
        p.iter().map(|q| f64::from(q[c])).sum::<f64>() / NATIVE_LANDMARKS as f64
    };
    let (sx, sy, dx, dy) = (mean(src, 0), mean(src, 1), mean(dst, 0), mean(dst, 1));
    let (mut xx, mut yy, mut dot, mut cross) = (0.0, 0.0, 0.0, 0.0);
    for (s, t) in src.iter().zip(dst) {
        let (x, y) = (x_sign * (f64::from(s[0]) - sx), f64::from(s[1]) - sy);
        let (u, v) = (f64::from(t[0]) - dx, f64::from(t[1]) - dy);
        xx += x * x;
        yy += y * y;
        dot += x * u + y * v;
        cross += x * v - y * u;
    }
    let var = xx + yy;
    anyhow::ensure!(
        var > MIN_SPREAD_PX_SQUARED,
        "{feature} degenerate 194 landmarks"
    );
    let (a, b) = (dot / var, cross / var);
    let det = a * a + b * b;
    anyhow::ensure!(
        det.is_finite() && det > MIN_SCALE_SQUARED,
        "{feature} singular similarity"
    );
    Ok(HorizontalFit {
        a,
        b,
        x_sign,
        source: [sx, sy],
        target: [dx, dy],
    })
}
