//! Signed 3D pose cells on PixelMaster's landmark-based head surface.
//! Depth and the full-strength shapes are local estimates, not fitted 3DMM data.

use super::super::{body_field::gaussian_blur, filters::dilate_max_f32};
use super::{FaceFrame, LiquifyParams, SemanticWarpGuard};
type Point = [f32; 2];
type Landmarks = [Point; 194];

fn distance(a: Point, b: Point) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

// The proximity check uses the first 165 points (including organs), expanded
// about the nasal root and quantized to integral image coordinates.
fn expanded(points: &Landmarks) -> [Point; 165] {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let origin = points[54][j];
            (origin + 1.1 * (points[i][j] - origin)).trunc()
        })
    })
}

// Same odd/even crossing rule as a point-in-contour test. A boundary point
// fails even when it lies between widely spaced vertices of the other face.
fn overlaps([x, y]: Point, other: &[Point; 165], min_dist_sq: f32) -> bool {
    let mut inside = false;
    let mut prev = other[164];
    for &[u, v] in other {
        let dx = x - u;
        let dy = y - v;
        if dx * dx + dy * dy <= min_dist_sq {
            return true;
        }
        let cross = dx * (prev[1] - v) - dy * (prev[0] - u);
        if cross == 0. && dx * (x - prev[0]) <= 0. && dy * (y - prev[1]) <= 0. {
            return true;
        }
        if (v > y) != (prev[1] > y) && (cross < 0.) == (prev[1] > v) {
            inside = !inside;
        }
        prev = [u, v];
    }
    inside
}

pub(super) fn eligible(
    pts: &Landmarks,
    yaw_deg: f32,
    [x, y, x2, y2]: [f32; 4],
    neighbors: &[Landmarks],
) -> bool {
    if !yaw_deg.is_finite() || yaw_deg.abs() >= 45. || x2 <= x || y2 <= y {
        return false;
    }
    let eye_mid = [
        (pts[21][0] + pts[39][0]) * 0.5,
        (pts[21][1] + pts[39][1]) * 0.5,
    ];
    let l = distance(eye_mid, pts[109]);
    let r = distance(eye_mid, pts[141]);
    if l.max(r) >= 4.58 * l.min(r) {
        return false;
    }
    for cheek in [&pts[113..=117], &pts[133..=137]] {
        let (mut lo, mut hi) = (f32::INFINITY, 0.0f32);
        for &point in cheek {
            let d = distance(point, pts[57]);
            lo = lo.min(d);
            hi = hi.max(d);
        }
        if lo <= 0.21 * hi {
            return false;
        }
    }
    if neighbors.is_empty() {
        return true;
    }
    let current = expanded(pts);
    let min_dist = 0.064 * (x2 - x).max(y2 - y);
    for neighbor in neighbors {
        let other = expanded(neighbor);
        let mut low = [f32::INFINITY; 2];
        let mut high = [f32::NEG_INFINITY; 2];
        for p in other {
            for k in 0..2 {
                low[k] = low[k].min(p[k]);
                high[k] = high[k].max(p[k]);
            }
        }
        for &p in &current {
            if (0..2).any(|k| p[k] < low[k] - min_dist || p[k] > high[k] + min_dist) {
                continue;
            }
            if overlaps(p, &other, min_dist * min_dist) {
                return false;
            }
        }
    }
    true
}

#[derive(Clone, Copy)]
enum Axis {
    Pitch,
    Tilt,
    Turn,
}

pub(super) struct Cell {
    axis: Axis,
    strength: f32,
    sin: f32,
    cos: f32,
    radius: f32,
}

// Each half-axis has its own endpoint and opacity. The angle defines the
// local target shape, while the slider blends its delta before projection.
pub(super) fn cells(params: &LiquifyParams, yaw_deg: f32) -> impl Iterator<Item = Cell> {
    use Axis::*;
    [
        (
            Pitch,
            params.face3d_pitch,
            -0.21_f32,
            0.55 * 0.79,
            0.80 * 0.85,
            [8., 11.],
        ),
        (
            Tilt,
            params.face3d_roll,
            0.12,
            0.80 * 0.58,
            0.50,
            [15., 15.],
        ),
        (
            Turn,
            params.face3d_yaw,
            0.25,
            0.75 * 0.90,
            0.88 * 0.72,
            [26., 18.],
        ),
    ]
    .into_iter()
    .filter_map(move |(axis, t, angle, neg, pos, radii)| {
        if !t.is_finite() {
            return None;
        }
        let raw = (t.abs() / 100.).min(1.) * if t < 0. { neg } else { pos };
        let strength = if matches!(axis, Pitch) && t < 0. && yaw_deg.abs() > 12. {
            raw * 0.63
        } else {
            raw
        };
        if strength <= 0.001 {
            return None;
        }
        let (sin, cos) = (angle * t.signum()).sin_cos();
        Some(Cell {
            axis,
            strength,
            radius: radii[usize::from(t > 0.)],
            sin,
            cos,
        })
    })
}

// Existing PM depth profile, expressed in units of the fitted face width.
fn depth(i: usize, local_x: f32, width: f32) -> f32 {
    let fraction = match i {
        0..=17 => 0.15,
        18..=35 => 0.16,
        36..=40 => [0.20, 0.27, 0.34, 0.39, 0.36][i - 36],
        41..=54 => 0.26,
        55..=76 => 0.22,
        _ => {
            let nx = (local_x / (0.56 * width)).clamp(-1., 1.);
            (1. - nx * nx) * if i < 94 { 0.14 } else { 0.13 }
        }
    };
    (fraction - 0.10) * width
}

// Use the measured 56-point contour. Expanding about Q54 (the prepared
// brow midpoint) requires separate per-direction factors. The P54 proximity
// check and the 24 small-face anchor factors serve different purposes.
pub(super) struct Mask {
    origin: [usize; 2],
    size: [usize; 2],
    values: Vec<f32>,
}

impl Mask {
    pub(super) fn at(&self, x: usize, y: usize) -> f32 {
        let u = x.wrapping_sub(self.origin[0]);
        let v = y.wrapping_sub(self.origin[1]);
        if u >= self.size[0] || v >= self.size[1] {
            return 0.;
        }
        self.values[v * self.size[0] + u]
    }

    fn sample(&self, x: f32, y: f32) -> f32 {
        let (u, v) = (x as usize, y as usize);
        let (a, b) = (x.max(0.).fract(), y.max(0.).fract());
        (self.at(u, v) * (1. - a) + self.at(u + 1, v) * a) * (1. - b)
            + (self.at(u, v + 1) * (1. - a) + self.at(u + 1, v + 1) * a) * b
    }
}

impl Cell {
    pub(super) fn mask(
        &self,
        pts: &Landmarks,
        scale: Point,
        grid: [usize; 2],
        area_ratio: f32,
        guard: Option<&SemanticWarpGuard>,
    ) -> Mask {
        let ref_edge = if area_ratio < 0.006 { 2048. } else { 1024. };
        let radius = self.radius * grid[0].max(grid[1]) as f32 / ref_edge;
        let pad = radius.ceil() + 1.;
        let mut origin = grid;
        let mut end = [0; 2];
        let outline: [[f32; 2]; 56] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let value = (pts[109 + i][j] + 0.5) * scale[j] - 0.5;
                origin[j] = origin[j].min((value - pad) as usize);
                end[j] = end[j].max(((value + pad).ceil() as usize).min(grid[j]));
                value
            })
        });
        let [w, h] = [end[0] - origin[0], end[1] - origin[1]];
        let mut values = vec![0.; w * h];
        let mut crossings = Vec::with_capacity(8);
        for y in 0..h {
            crossings.clear();
            let row = (y + origin[1]) as f32;
            let [mut x0, mut y0] = outline[55];
            for &[x1, y1] in &outline {
                if (row < y0) != (row < y1) {
                    let x = x0 + (row - y0) * (x1 - x0) / (y1 - y0);
                    crossings.push((x.ceil() as usize).saturating_sub(origin[0]).min(w));
                }
                (x0, y0) = (x1, y1);
            }
            crossings.sort_unstable();
            for pair in crossings.chunks_exact(2) {
                values[y * w + pair[0]..y * w + pair[1]].fill(1.);
            }
        }
        // Bangs and hair ornaments can sit *inside* the measured polygon.
        // Cut them out before feathering, without separating brows, eyes or
        // lips from the moving face. The shared small-face envelope alone
        // includes a hair/neck halo appropriate for scaling the whole head.
        if let Some(g) = guard {
            let mut occluded = vec![0.; w * h];
            for (i, value) in values.iter().enumerate() {
                if *value == 0. {
                    continue;
                }
                let x = (origin[0] + i % w) as f32;
                let y = (origin[1] + i / w) as f32;
                let face = g.face_skin_at(x, y).max(g.organ_lock_at(x, y));
                let hair = g.hair_at(x, y).max(g.headwear_at(x, y));
                if hair > face || face.max(g.glasses_lock_val_at(x, y)) < 0.15 {
                    occluded[i] = 1.;
                }
            }
            // Leave one bilinear footprint each for UV composition and for
            // final image sampling. Keep the interior mask continuous.
            let locked = dilate_max_f32(&occluded, w, h, 2);
            for (v, lock) in values.iter_mut().zip(locked) {
                *v *= 1. - lock;
            }
        }
        // The local Gaussian helper truncates at three standard deviations.
        gaussian_blur(&mut values, w, h, 1, radius / 3.);
        Mask {
            origin,
            size: [w, h],
            values,
        }
    }

    pub(super) fn project(
        &self,
        src: &[Point; 125],
        frame: &FaceFrame,
        pivot: Point,
        coverage: &Mask,
        guard: Option<&SemanticWarpGuard>,
        scale: Point,
    ) -> ([Point; 125], [f32; 125]) {
        let mut dst = *src;
        let mut inv_w = [1.; 125];
        let w = frame.bw.max(8.);
        let focal = 2.6 * w;
        let (ex, ey) = (frame.ex, frame.ey);
        let (s, c) = (self.sin, self.cos);
        for i in 0..101 {
            let [u, v] = src[i];
            let (dx, dy) = (u - pivot[0], v - pivot[1]);
            let (lx, ly) = (dx * ex[0] + dy * ex[1], dx * ey[0] + dy * ey[1]);
            let z = depth(i, lx, w);
            // The observed image coordinates are already projected. Lift them
            // back to the surface so the neutral endpoint reprojects exactly.
            let lift = 1. - z / focal;
            let (x, y) = (lx * lift, ly * lift);
            let [tx, ty, tz] = match self.axis {
                Axis::Pitch => [x, y * c - z * s, y * s + z * c],
                Axis::Tilt => [x * c - y * s, x * s + y * c, z],
                Axis::Turn => [x * c + z * s, y, -x * s + z * c],
            };
            let fx = (u + 0.5) * scale[0] - 0.5;
            let fy = (v + 0.5) * scale[1] - 0.5;
            let mask = coverage
                .sample(fx, fy)
                .min(guard.map_or(1., |g| g.small_face_at(fx, fy)));
            let strength = self.strength * mask * if i >= 77 { 0.78 } else { 1. };
            let dz = (tz - z) * strength;
            inv_w[i] = focal / (focal - z - dz).max(0.45 * focal);
            // Evaluate the *difference* of the two perspective projections.
            // This gives exactly zero for a masked vertex at any input depth.
            let du = ((tx - x) * strength + lx * dz / focal) * inv_w[i];
            let dv = ((ty - y) * strength + ly * dz / focal) * inv_w[i];
            dst[i] = [u + ex[0] * du + ey[0] * dv, v + ex[1] * du + ey[1] * dv];
        }
        (dst, inv_w)
    }
}
