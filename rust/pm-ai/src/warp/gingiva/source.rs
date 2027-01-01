//! Open-mouth source mesh for RemoveGingiva 1009.

type Point = [f32; 2];

/// Use the prepared P lips and reconstruct extended supports from Q.
/// The lip indices coincide with prepared P, but a truncated P[0..144] loses
/// Q141/142 needed to select the right cheek. Derive the used P slots here.
pub(super) fn build(
    p: &[[f32; 2]; 144],
    q: &[Point; 143],
    [ab, ba]: [f32; 2],
) -> Result<[[f32; 2]; 90], &'static str> {
    if !p[1..=142].iter().flatten().all(|v| v.is_finite()) {
        return Err("non-finite gingiva landmarks");
    }
    let mut s = [[0.0; 2]; 90];
    let correction = scale(sub(p[79], p[99]), 0.2);

    [s[0], s[1]] = corner(p[74], p[97]);
    subdivide(&p[97..=101], &mut s[2..11])?;
    [s[12], s[11]] = corner(p[84], p[101]);
    [s[13], s[14]] = corner(p[84], add(p[103], correction));
    subdivide(&p[103..=107], &mut s[15..24])?;
    [s[25], s[24]] = corner(p[74], add(p[107], correction));

    s[26] = add(p[74], correction);
    s[27] = p[75];
    subdivide(&p[76..=82], &mut s[28..41])?;
    s[41] = p[83];
    s[42] = add(p[84], correction);
    s[43..46].copy_from_slice(&p[85..=87]);
    subdivide(&p[88..=92], &mut s[46..55])?;
    s[55..58].copy_from_slice(&p[93..=95]);

    // Zero-angle cheek rings.
    let p = q;
    let left = shifted(p[19], p[110], p[111]);
    let right = shifted(p[37], p[142], p[141]);
    let p189 = thirds(p[119 + left], p[74])[0];
    let p209 = thirds(p[133 - right], p[84])[0];
    // Offset +24 has priority; P115..170 are copies of Q110..165.
    let [start, next] = if ba >= 2.6 {
        [p[119], p[117]] // P124, P122
    } else {
        let p185 = cheek_midpoint(p[115 + left], p[64])?;
        let p188 = thirds(p[117 + left], mean(p[64], p[74]))[1];
        [p189, mean(p188, p185)]
    };
    let [prev, end] = if ba < 2.6 && ab >= 2.6 {
        [p[135], p[133]] // P140, P138
    } else {
        let p205 = cheek_midpoint(p[137 - right], p[71])?;
        let p208 = thirds(p[135 - right], mean(p[84], p[71]))[1];
        [mean(p208, p205), p209]
    };
    perimeter([start, next, p[59], prev, end], &mut s[58..75]);

    // P137,134,131,128,125: blend with the original
    // cheek points even when the first arc used a different endpoint.
    let mut lower = [[0.0; 2]; 17];
    subdivide(&[p[132], p[129], p[126], p[123], p[120]], &mut lower)?;
    s[75] = mean(p209, lower[1]);
    s[76..89].copy_from_slice(&lower[2..15]);
    s[89] = mean(p189, lower[15]);
    if !s.iter().flatten().all(|v| v.is_finite()) {
        return Err("non-finite gingiva source mesh");
    }
    Ok(s)
}

/// Correct a thin upper-lip triangle once for the entire control range. The
/// lower lip, cheek supports, topology and per-vertex displacement stay fixed.
pub(super) fn stabilize(
    src: [Point; 90],
    indices: &[u16],
    v: Point,
    sides: [[f32; 90]; 2],
) -> [Point; 90] {
    let sides = sides.map(|side| side.map(f64::from));
    let peak = sides.iter().flatten().map(|x| x.abs()).fold(0.0, f64::max);
    let mut shift = [0.0; 90];
    for pass in 0..8 {
        let mut changed = false;
        for tri in indices.chunks_exact(3) {
            let ids = [0, 1, 2].map(|j| tri[j] as usize);
            let [a, b, c] = ids.map(|i| src[i]);
            let area = super::subdiv2d::area2(a, b, c);
            if area <= 0.0 {
                return src;
            }
            // All motion is parallel to v, so signed area is affine in both
            // sliders. Its minimum is the sum of the negative side increments.
            let gradient = [sub(b, c), sub(c, a), sub(a, b)]
                .map(|edge| super::subdiv2d::area2([0.0; 2], v, edge));
            let dot =
                |values: &[f64; 90]| (0..3).map(|j| gradient[j] * values[ids[j]]).sum::<f64>();
            let minimum = area + dot(&shift) + dot(&sides[0]).min(0.0) + dot(&sides[1]).min(0.0);
            if minimum > 0.0 {
                continue;
            }
            let movable = ids.map(|i| sides[0][i] != 0.0 || sides[1][i] != 0.0);
            let norm2 = (0..3)
                .filter(|&j| movable[j])
                .map(|j| gradient[j].powi(2))
                .sum::<f64>();
            if norm2 == 0.0 {
                return src;
            }
            // Project only the offending triangle, leaving 5% of its original
            // area as rounding headroom. Never move a point beyond peak travel.
            let correction = (0.05 * area - minimum) / norm2;
            for j in 0..3 {
                if movable[j] {
                    shift[ids[j]] += correction * gradient[j];
                    if shift[ids[j]].abs() > peak {
                        return src;
                    }
                }
            }
            changed = true;
        }
        if !changed {
            if pass == 0 {
                return src;
            }
            return std::array::from_fn(|i| add(src[i], scale(v, shift[i] as f32)));
        }
    }
    // Infeasible or non-convergent geometry still goes through the original winding check.
    src
}

fn add(a: Point, b: Point) -> Point {
    [a[0] + b[0], a[1] + b[1]]
}

fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

fn scale(a: Point, k: f32) -> Point {
    [a[0] * k, a[1] * k]
}

fn mean(a: Point, b: Point) -> Point {
    scale(add(a, b), 0.5)
}

fn distance(a: Point, b: Point) -> f32 {
    let [x, y] = sub(a, b);
    (x * x + y * y).sqrt()
}

// Lip corners use 0.33f; cheek controls use division by three.
fn corner(a: Point, b: Point) -> [Point; 2] {
    let d = scale(sub(b, a), 0.33);
    [add(a, d), add(a, add(d, d))]
}

fn thirds(a: Point, b: Point) -> [Point; 2] {
    let d = sub(b, a).map(|x| x / 3.0);
    [add(a, d), add(a, add(d, d))]
}

fn shifted(eye: Point, outer: Point, inner: Point) -> usize {
    let denominator = distance(inner, eye);
    usize::from(denominator != 0.0 && distance(outer, eye) / denominator >= 1.5)
}

// Reads F directly. These ratios select supports independently
// of how the parent attenuates the displacement.
pub(in crate::warp) fn side_ratios(q: &[Point; 143]) -> Result<[f32; 2], &'static str> {
    let line = |a: Point, b: Point| [a[1] - b[1], b[0] - a[0], a[0] * b[1] - b[0] * a[1]];
    let [a, b, c] = line(q[79], q[90]);
    let [d, e, f] = line(q[96], q[102]);
    let det = a * e - d * b;
    if !det.is_finite() {
        return Err("non-finite Q intersection determinant");
    }
    // A missing intersection disables only the left/right foreshortening.
    // The opening, visibility, pose and final mesh winding still apply.
    if det.abs() <= 1e-8 {
        return Ok([1.0; 2]);
    }
    let j = scale([b * f - e * c, d * c - a * f], 1.0 / det);
    let l = (distance(q[117], j) + distance(q[118], j)) * 0.5;
    let r = (distance(q[134], j) + distance(q[135], j)) * 0.5;
    if !l.is_finite() || !r.is_finite() {
        return Err("invalid gingiva support intersection");
    }
    Ok([
        if r == 0.0 { 1.0 } else { l / r },
        if l == 0.0 { 1.0 } else { r / l },
    ])
}

// Hermite basis at quarters, with repeated end controls.
pub(in crate::warp) fn perimeter(p: [Point; 5], out: &mut [Point]) {
    out[0] = p[0];
    for i in 0..4usize {
        let m0 = scale(sub(p[i + 1], p[i.saturating_sub(1)]), 0.5);
        let m1 = scale(sub(p[(i + 2).min(4)], p[i]), 0.5);
        for j in 1..=4 {
            let t = j as f32 * 0.25;
            let t2 = t * t;
            let t3 = t * t2;
            let h = 3.0 * t2 - (t3 + t3);
            let base = add(scale(p[i], 1.0 - h), scale(p[i + 1], h));
            let tangent = scale(m0, t3 - (t2 + t2) + t);
            out[4 * i + j] = add(add(base, tangent), scale(m1, t3 - t2));
        }
    }
}

// Middle of three interior samples over the *whole* chord.
fn cheek_midpoint(a: Point, b: Point) -> Result<Point, &'static str> {
    let controls = [a, mean(b, a), b];
    let curve = Curve::fit(&controls)?;
    Ok(curve.at(curve.t[2] * 0.5))
}

// Each segment contributes its start; copy the last knot once.
pub(in crate::warp) fn subdivide(p: &[Point], out: &mut [Point]) -> Result<(), &'static str> {
    let curve = Curve::fit(p)?;
    let count = (out.len() - 1) / (p.len() - 1);
    for i in 0..p.len() - 1 {
        let step = (curve.t[i + 1] - curve.t[i]) / count as f32;
        for j in 0..count {
            out[i * count + j] = curve.at(j as f32 * step + curve.t[i]);
        }
    }
    out[out.len() - 1] = p[p.len() - 1];
    Ok(())
}

struct Curve<'a> {
    p: &'a [Point],
    t: [f32; 7],
    linear: [Point; 7],
    quadratic: [Point; 7],
    cubic: [Point; 7],
}

impl<'a> Curve<'a> {
    // Natural cubic spline (mode 30, boundary types (2,2) with zero second derivatives).
    // Preserve the normalized band solve and the native f64 coefficient steps.
    fn fit(p: &'a [Point]) -> Result<Self, &'static str> {
        const THIRD: f64 = 1.0 / 3.0;
        let n = p.len();
        let mut t = [0.0; 7];
        for i in 1..n {
            t[i] = t[i - 1] + distance(p[i], p[i - 1]);
            if !t[i].is_finite() || t[i] <= t[i - 1] {
                return Err("degenerate gingiva spline chord");
            }
        }
        let mut diag = [1.0; 7];
        let mut upper = [0.0; 7];
        let mut quadratic = [[0.0; 2]; 7];
        for i in 1..n - 1 {
            let left = t[i] - t[i - 1];
            let right = t[i + 1] - t[i];
            let span = t[i + 1] - t[i - 1];
            let inv = 1.0 / (f64::from(span) * (2.0 * THIRD)) as f32;
            let lower = (f64::from(left) * THIRD) as f32 * inv;
            upper[i] = (f64::from(right) * THIRD) as f32 * inv;
            let factor = -lower / diag[i - 1];
            diag[i] = upper[i - 1] * factor + 1.0;
            for axis in 0..2 {
                let rhs =
                    (p[i + 1][axis] - p[i][axis]) / right - (p[i][axis] - p[i - 1][axis]) / left;
                quadratic[i][axis] = rhs * inv - (-factor) * quadratic[i - 1][axis];
            }
        }
        for i in (1..n - 1).rev() {
            for axis in 0..2 {
                quadratic[i][axis] =
                    (quadratic[i][axis] - upper[i] * quadratic[i + 1][axis]) / diag[i];
            }
        }
        let mut linear = [[0.0; 2]; 7];
        let mut cubic = [[0.0; 2]; 7];
        for i in 0..n - 1 {
            let h = t[i + 1] - t[i];
            for axis in 0..2 {
                let b = quadratic[i][axis];
                let next = quadratic[i + 1][axis];
                let slope = (p[i + 1][axis] - p[i][axis]) / h;
                cubic[i][axis] = (f64::from(next - b) * THIRD / f64::from(h)) as f32;
                let sum = f64::from(b) * 2.0 + f64::from(next);
                linear[i][axis] = (sum * -THIRD * f64::from(h) + f64::from(slope)) as f32;
            }
        }
        Ok(Self {
            p,
            t,
            linear,
            quadratic,
            cubic,
        })
    }

    fn at(&self, t: f32) -> Point {
        // Uses upper_bound, including when rounding hits the next knot.
        let i = self.t[..self.p.len()].partition_point(|&knot| knot <= t) - 1;
        let h = t - self.t[i];
        let q = add(scale(self.cubic[i], h), self.quadratic[i]);
        let l = add(scale(q, h), self.linear[i]);
        add(scale(l, h), self.p[i])
    }
}
