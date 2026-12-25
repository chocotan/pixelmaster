//! Chord-length natural cubic splines and 2D vector helpers for UV-mesh expansion.

/// 1D natural cubic spline (`f''(0) = f''(n-1) = 0`) parameterized by cumulative chord length.
struct NaturalSpline2D {
    s: Vec<f64>,
    ax: Vec<f64>,
    bx: Vec<f64>,
    cx: Vec<f64>,
    dx: Vec<f64>,
    ay: Vec<f64>,
    by: Vec<f64>,
    cy: Vec<f64>,
    dy: Vec<f64>,
}

impl NaturalSpline2D {
    fn fit_1d(s: &[f64], y: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let n = s.len();
        let a = y.to_vec();
        if n <= 2 {
            let h = (s[n - 1] - s[0]).max(1e-8);
            let slope = if n == 2 { (y[1] - y[0]) / h } else { 0.0 };
            return (a, vec![slope; n], vec![0.0; n], vec![0.0; n]);
        }
        let m = n - 1;
        let mut h = vec![0.0f64; m];
        for i in 0..m {
            h[i] = (s[i + 1] - s[i]).max(1e-8);
        }
        let mut alpha = vec![0.0f64; n];
        for i in 1..m {
            alpha[i] = 3.0 * ((a[i + 1] - a[i]) / h[i] - (a[i] - a[i - 1]) / h[i - 1]);
        }
        let mut l = vec![1.0f64; n];
        let mut mu = vec![0.0f64; n];
        let mut z = vec![0.0f64; n];
        for i in 1..m {
            l[i] = 2.0 * (s[i + 1] - s[i - 1]) - h[i - 1] * mu[i - 1];
            if l[i].abs() < 1e-12 {
                l[i] = 1e-12;
            }
            mu[i] = h[i] / l[i];
            z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i];
        }
        let mut c = vec![0.0f64; n];
        let mut b = vec![0.0f64; m];
        let mut d = vec![0.0f64; m];
        for j in (0..m).rev() {
            c[j] = z[j] - mu[j] * c[j + 1];
            b[j] = (a[j + 1] - a[j]) / h[j] - h[j] * (c[j + 1] + 2.0 * c[j]) / 3.0;
            d[j] = (c[j + 1] - c[j]) / (3.0 * h[j]);
        }
        (a, b, c, d)
    }

    fn new(pts: &[[f32; 2]]) -> Self {
        let n = pts.len();
        let mut s = Vec::with_capacity(n);
        let mut xs = Vec::with_capacity(n);
        let mut ys = Vec::with_capacity(n);
        s.push(0.0f64);
        xs.push(pts[0][0] as f64);
        ys.push(pts[0][1] as f64);
        let mut acc = 0.0f64;
        for i in 1..n {
            let dx = (pts[i][0] - pts[i - 1][0]) as f64;
            let dy = (pts[i][1] - pts[i - 1][1]) as f64;
            acc += dx.hypot(dy).max(1e-6);
            s.push(acc);
            xs.push(pts[i][0] as f64);
            ys.push(pts[i][1] as f64);
        }
        let (ax, bx, cx, dx) = Self::fit_1d(&s, &xs);
        let (ay, by, cy, dy) = Self::fit_1d(&s, &ys);
        Self { s, ax, bx, cx, dx, ay, by, cy, dy }
    }

    #[inline]
    fn total_len(&self) -> f64 {
        *self.s.last().unwrap_or(&0.0)
    }

    #[inline]
    fn eval(&self, t: f64) -> [f32; 2] {
        let m = self.s.len().saturating_sub(1);
        if m == 0 {
            return [self.ax[0] as f32, self.ay[0] as f32];
        }
        let mut i = 0usize;
        while i + 1 < m && t > self.s[i + 1] {
            i += 1;
        }
        let dt = t - self.s[i];
        let x = self.ax[i] + dt * (self.bx[i] + dt * (self.cx[i] + dt * self.dx[i]));
        let y = self.ay[i] + dt * (self.by[i] + dt * (self.cy[i] + dt * self.dy[i]));
        [x as f32, y as f32]
    }
}

pub(super) fn spline_subdivide_uniform(pts: &[[f32; 2]], n_sub: usize, out: &mut Vec<[f32; 2]>) {
    let sp = NaturalSpline2D::new(pts);
    let n = pts.len();
    for i in 0..(n - 1) {
        out.push(pts[i]);
        let s0 = sp.s[i];
        let ds = sp.s[i + 1] - s0;
        for k in 1..=n_sub {
            let t = s0 + ds * (k as f64 / (n_sub + 1) as f64);
            out.push(sp.eval(t));
        }
    }
    out.push(pts[n - 1]);
}

pub(super) fn spline_sample_uniform_interior(
    pts: &[[f32; 2]],
    m_interior: usize,
    out: &mut Vec<[f32; 2]>,
) {
    let sp = NaturalSpline2D::new(pts);
    let total = sp.total_len();
    for k in 1..=m_interior {
        out.push(sp.eval(total * (k as f64 / (m_interior + 1) as f64)));
    }
}

pub(super) fn spline_sample_custom_t_interior(
    pts: &[[f32; 2]],
    t_list: &[f64],
    out: &mut Vec<[f32; 2]>,
) {
    let sp = NaturalSpline2D::new(pts);
    let total = sp.total_len();
    for &t in &t_list[1..(t_list.len() - 1)] {
        out.push(sp.eval(total * t));
    }
}

pub(super) fn spline_piecewise_seg_t_interior(
    pts3: &[[f32; 2]; 3],
    seg0_t: &[f64],
    seg1_t: &[f64],
    out: &mut Vec<[f32; 2]>,
) {
    let sp = NaturalSpline2D::new(pts3);
    for &t in &seg0_t[1..] {
        out.push(sp.eval(sp.s[0] + t * (sp.s[1] - sp.s[0])));
    }
    for &t in &seg1_t[..(seg1_t.len() - 1)] {
        out.push(sp.eval(sp.s[1] + t * (sp.s[2] - sp.s[1])));
    }
}

#[inline]
pub(super) fn lerp2(a: [f32; 2], b: [f32; 2], t: f32) -> [f32; 2] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

#[inline]
pub(super) fn add2(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline]
pub(super) fn sub2(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
pub(super) fn mul2(a: [f32; 2], s: f32) -> [f32; 2] {
    [a[0] * s, a[1] * s]
}

#[inline]
pub(super) fn dist2(a: [f32; 2], b: [f32; 2]) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Resample an open polyline to `count` chord-length uniform points including endpoints.
pub(super) fn resample_polyline(pts: &[[f32; 2]], count: usize) -> Vec<[f32; 2]> {
    if pts.len() < 2 || count < 2 {
        return vec![pts.first().copied().unwrap_or([0.0, 0.0]); count];
    }
    let sp = NaturalSpline2D::new(pts);
    let total = sp.total_len();
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let t = total * (k as f64 / (count - 1) as f64);
        out.push(sp.eval(t));
    }
    out
}

pub(super) fn point_to_line_dist(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let ab = sub2(b, a);
    let denom = ab[0].hypot(ab[1]);
    if denom < 1e-8 {
        return 0.0;
    }
    ((p[0] - a[0]) * ab[1] - (p[1] - a[1]) * ab[0]).abs() / denom
}
