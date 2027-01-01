//! Geometry shared by the warp stages. Each caller owns its choice of
//! coordinate system, degeneracy threshold and behavior outside its support.

type Point = [f32; 2];

#[inline]
pub(super) fn add2(a: Point, b: Point) -> Point {
    [a[0] + b[0], a[1] + b[1]]
}

#[inline]
pub(super) fn sub(a: Point, b: Point) -> Point {
    [a[0] - b[0], a[1] - b[1]]
}

#[inline]
pub(super) fn mul(a: Point, s: f32) -> Point {
    [a[0] * s, a[1] * s]
}

#[inline]
pub(super) fn dot(a: Point, b: Point) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

#[inline]
pub(super) fn len(v: Point) -> f32 {
    v[0].hypot(v[1])
}

#[inline]
pub(super) fn distance(a: Point, b: Point) -> f32 {
    len(sub(a, b))
}

#[inline]
pub(super) fn normal([x, y]: Point) -> Point {
    [-y, x]
}

/// Orthonormal axes in source pixels. Vector transforms omit translation.
#[derive(Clone, Copy)]
pub(super) struct LocalFrame {
    pub origin: Point,
    pub ex: Point,
    pub ey: Point,
}

impl LocalFrame {
    #[inline]
    pub(super) fn local(&self, p: Point) -> Point {
        self.project(sub(p, self.origin))
    }

    #[inline]
    pub(super) fn project(&self, d: Point) -> Point {
        [dot(d, self.ex), dot(d, self.ey)]
    }

    #[inline]
    pub(super) fn vector(&self, [x, y]: Point) -> Point {
        add2(mul(self.ex, x), mul(self.ey, y))
    }
}

/// Grid coordinates are already in cell units. Keep a + (b - a) * t
/// throughout: the weighted-sum form rounds differently near the boundary.
pub(super) struct Bilinear {
    x: (usize, usize, f32),
    y: (usize, usize, f32),
}

impl Bilinear {
    #[inline]
    pub(super) fn clamped([w, h]: [usize; 2], [x, y]: Point) -> Self {
        let axis = |n: usize, v: f32| {
            let v = v.clamp(0., (n - 1) as f32);
            let i = v.floor() as usize;
            (i, (i + 1).min(n - 1), v - i as f32)
        };
        Self {
            x: axis(w, x),
            y: axis(h, y),
        }
    }

    /// Endpoint-aligned grids have at least two cells per axis. At the final
    /// node use the last interval with t=1, not the repeated last node at t=0.
    #[inline]
    pub(super) fn last_interval([w, h]: [usize; 2], [x, y]: Point) -> Self {
        let axis = |n: usize, v: f32| {
            let i = (v.floor() as usize).min(n - 2);
            (i, i + 1, v - i as f32)
        };
        Self {
            x: axis(w, x),
            y: axis(h, y),
        }
    }

    #[inline]
    pub(super) fn gather<const N: usize>(self, at: impl Fn(usize, usize) -> [f32; N]) -> [f32; N] {
        let (x0, x1, tx) = self.x;
        let (y0, y1, ty) = self.y;
        let (a, b, c, d) = (at(x0, y0), at(x1, y0), at(x0, y1), at(x1, y1));
        std::array::from_fn(|i| {
            let top = a[i] + (b[i] - a[i]) * tx;
            let bottom = c[i] + (d[i] - c[i]) * tx;
            top + (bottom - top) * ty
        })
    }

    #[inline]
    pub(super) fn interleaved<const N: usize>(self, buf: &[f32], width: usize) -> [f32; N] {
        self.gather(|x, y| std::array::from_fn(|c| buf[(y * width + x) * N + c]))
    }
}

#[inline]
pub(super) fn sample_lattice<const N: usize>(
    buf: &[f32],
    w: usize,
    h: usize,
    x: f32,
    y: f32,
) -> [f32; N] {
    Bilinear::clamped([w, h], [x, y]).interleaved(buf, w)
}

/// Interleaved source-pixel offsets in a subrectangle of a full grid.
/// Clamp to the full grid first. Every tap outside the crop is identity.
pub(super) struct CroppedDisplacement<'a> {
    pub grid: [usize; 2],
    pub origin: [usize; 2],
    pub size: [usize; 2],
    pub xy: &'a [f32],
}

impl CroppedDisplacement<'_> {
    #[inline]
    pub(super) fn sample(&self, [sx, sy]: Point, [fx, fy]: Point) -> (f32, f32) {
        let cell = [(sx + 0.5) * fx - 0.5, (sy + 0.5) * fy - 0.5];
        let [ox, oy] = self.origin;
        let [w, h] = self.size;
        let [dx, dy] = Bilinear::clamped(self.grid, cell).gather(|x, y| {
            if x < ox || y < oy || x - ox >= w || y - oy >= h {
                return [0., 0.];
            }
            let i = ((y - oy) * w + (x - ox)) * 2;
            [self.xy[i], self.xy[i + 1]]
        });
        (dx, dy)
    }
}

/// Smooth interior contour knots without changing either endpoint. Keep the
/// previous left value so each pass reads the unmodified three-point window.
pub(super) fn binomial3(values: &mut [f32], passes: usize) {
    if values.len() < 3 {
        return;
    }
    for _ in 0..passes {
        let mut left = values[0];
        for i in 1..values.len() - 1 {
            let center = values[i];
            values[i] = 0.25 * left + 0.5 * center + 0.25 * values[i + 1];
            left = center;
        }
    }
}

/// Destination triangle in grid coordinates. Tolerances, clipping, depth
/// and overlap order stay local to each rasterizer.
pub(super) struct RasterTriangle {
    vertices: [Point; 3],
    inv_det: f32,
}

impl RasterTriangle {
    pub(super) fn new(vertices: [Point; 3], min_area2: f32) -> Option<Self> {
        let [a, b, c] = vertices;
        let det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
        if det.abs() < min_area2 {
            return None;
        }
        Some(Self {
            vertices,
            inv_det: 1.0 / det,
        })
    }

    #[inline]
    pub(super) fn weights(&self, x: f32, y: f32) -> [f32; 3] {
        let [a, b, c] = self.vertices;
        let u = ((b[0] - x) * (c[1] - y) - (c[0] - x) * (b[1] - y)) * self.inv_det;
        let v = ((c[0] - x) * (a[1] - y) - (a[0] - x) * (c[1] - y)) * self.inv_det;
        [u, v, 1.0 - u - v]
    }
}

/// Signed incircle determinant for counterclockwise Delaunay triangles.
/// The caller supplies pixel-space or normalized coordinates and its own cutoff.
#[inline]
pub(super) fn incircle_det(a: [f64; 2], b: [f64; 2], c: [f64; 2], p: [f64; 2]) -> f64 {
    let ax = a[0] - p[0];
    let ay = a[1] - p[1];
    let bx = b[0] - p[0];
    let by = b[1] - p[1];
    let cx = c[0] - p[0];
    let cy = c[1] - p[1];
    (ax * ax + ay * ay) * (bx * cy - by * cx) - (bx * bx + by * by) * (ax * cy - ay * cx)
        + (cx * cx + cy * cy) * (ax * by - ay * bx)
}

/// Connect unshared cavity edges to an inserted point in the supplied order.
/// Each mesh keeps its own removal order and area tolerance.
pub(super) fn fill_cavity(
    tris: &mut Vec<[usize; 3]>,
    edges: &[[usize; 2]],
    coords: &[[f64; 2]],
    point: usize,
    min_area2: f64,
) {
    for (i, &[a, b]) in edges.iter().enumerate() {
        if edges
            .iter()
            .enumerate()
            .any(|(j, &edge)| i != j && (edge == [a, b] || edge == [b, a]))
        {
            continue;
        }
        let area = crate::geometry::orient2d(coords[a], coords[b], coords[point]);
        if area > min_area2 {
            tris.push([a, b, point]);
        } else if area < -min_area2 {
            tris.push([b, a, point]);
        }
    }
}
