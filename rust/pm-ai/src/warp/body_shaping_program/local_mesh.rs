use super::Point;
use crate::warp::body_shaping_mesh::{
    self, solve_feasible_targets, FeasibleTargets, MeshPoint, PreparedBodyMesh, DEFAULT_MIN_AREA_RATIO,
};
use anyhow::{ensure, Result};

/// Retains source UV geometry; only target vertices move. No resolution-dependent
/// intermediate rasterization, so live and settled query the same body function.
pub(super) struct LocalMesh {
    pub(super) source: Vec<Point>,
    pub(super) target: Vec<Point>,
    pub(super) triangles: Vec<[usize; 3]>,
    pub(super) target_bins: TriangleBins,
}

pub(super) struct TriangleBins {
    lower: [f64; 2],
    upper: [f64; 2],
    side: usize,
    pub(super) cells: Vec<Vec<usize>>,
}
impl TriangleBins {
    pub(super) fn new(vertices: &[Point], triangles: &[[usize; 3]]) -> Self {
        let mut lower = [f64::INFINITY; 2];
        let mut upper = [f64::NEG_INFINITY; 2];
        for p in vertices {
            for axis in 0..2 {
                lower[axis] = lower[axis].min(f64::from(p[axis]));
                upper[axis] = upper[axis].max(f64::from(p[axis]));
            }
        }
        // Cover the existing barycentric -1e-7 edge tolerance, including off-hull hits.
        let padding: [f64; 2] = std::array::from_fn(|axis| {
            2e-7 * (upper[axis] - lower[axis])
                + 4.0 * f64::EPSILON * upper[axis].abs().max(lower[axis].abs())
        });
        for axis in 0..2 {
            lower[axis] -= padding[axis];
            upper[axis] += padding[axis];
        }
        let side = (triangles.len() as f64).sqrt().ceil().clamp(1.0, 64.0) as usize;
        let mut bins = Self {
            lower,
            upper,
            side,
            cells: vec![Vec::new(); side * side],
        };
        for (index, triangle) in triangles.iter().enumerate() {
            let mut lo = [f64::INFINITY; 2];
            let mut hi = [f64::NEG_INFINITY; 2];
            for &vertex in triangle {
                for axis in 0..2 {
                    lo[axis] = lo[axis].min(f64::from(vertices[vertex][axis]));
                    hi[axis] = hi[axis].max(f64::from(vertices[vertex][axis]));
                }
            }
            let first: [usize; 2] =
                std::array::from_fn(|axis| bins.cell_axis(lo[axis] - padding[axis], axis));
            let last: [usize; 2] =
                std::array::from_fn(|axis| bins.cell_axis(hi[axis] + padding[axis], axis));
            for y in first[1]..=last[1] {
                for x in first[0]..=last[0] {
                    bins.cells[y * side + x].push(index);
                }
            }
        }
        bins
    }
    fn cell_axis(&self, value: f64, axis: usize) -> usize {
        (((value - self.lower[axis]) / (self.upper[axis] - self.lower[axis]) * self.side as f64)
            .floor() as usize)
            .min(self.side - 1)
    }
    fn candidates(&self, point: Point) -> &[usize] {
        let point = point.map(f64::from);
        if (0..2).any(|axis| point[axis] < self.lower[axis] || point[axis] > self.upper[axis]) {
            return &[];
        }
        &self.cells[self.cell_axis(point[1], 1) * self.side + self.cell_axis(point[0], 0)]
    }
}
impl LocalMesh {
    #[cfg(test)]
    pub(super) fn new(points: &[MeshPoint], intensity: f32, canvas: Point) -> Result<Self> {
        let mesh = PreparedBodyMesh::new(points, canvas)?;
        // Our topology retains vertex identity; only exact duplicate positions share the last guide.
        let key = |p: Point| p.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
        let mut targets = std::collections::HashMap::new();
        for point in points {
            targets.insert(key(point.position), point.expected_position(intensity)?);
        }
        let target: Vec<_> = points.iter().map(|p| targets[&key(p.position)]).collect();
        // Validate every triangle; do not discard collapsed or flipped geometry.
        body_shaping_mesh::rasterize_inverse(
            mesh.source_vertices(),
            &target,
            mesh.source_triangles(),
            canvas,
            [1, 1],
        )?;
        let source = mesh
            .source_vertices()
            .iter()
            .map(|p| p.map(|v| v as f32))
            .collect();
        let triangles = mesh.source_triangles().to_vec();
        let target_bins = TriangleBins::new(&target, &triangles);
        Ok(Self {
            source,
            target,
            triangles,
            target_bins,
        })
    }

    /// Calibrate each signed endpoint before applying slider strength, avoiding an early plateau.
    pub(super) fn new_feasible(
        points: &[MeshPoint],
        intensity: f32,
        canvas: Point,
    ) -> Result<(Self, FeasibleTargets)> {
        ensure!(intensity.is_finite() && (-1.0..=1.0).contains(&intensity),
            "local body intensity must be finite within -1..1");
        let mesh = PreparedBodyMesh::new(points, canvas)?;
        let key = |p: Point| p.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
        let mut targets = std::collections::HashMap::new();
        let endpoint = if intensity == 0.0 { 0.0 } else { intensity.signum() };
        for point in points {
            targets.insert(key(point.position), point.expected_position(endpoint)?);
        }
        let requested: Vec<_> = points.iter().map(|p| targets[&key(p.position)]).collect();
        let mut feasible = solve_feasible_targets(
            mesh.source_vertices(),
            &requested,
            mesh.source_triangles(),
            DEFAULT_MIN_AREA_RATIO,
        )?;
        if intensity.abs() < 1.0 {
            if feasible.capped {
                // The solver checks the entire source-to-endpoint path, including interior extrema.
                for (target, source) in feasible.targets.iter_mut().zip(mesh.source_vertices()) {
                    *target = std::array::from_fn(|axis| (source[axis]
                        + f64::from(intensity.abs()) * (f64::from(target[axis]) - source[axis])) as f32);
                }
            } else {
                // Preserve the recovered f32 ExpectedPosition arithmetic on uncapped geometry.
                for point in points {
                    targets.insert(key(point.position), point.expected_position(intensity)?);
                }
                feasible.targets = points.iter().map(|p| targets[&key(p.position)]).collect();
            }
            feasible.min_area_ratio = body_shaping_mesh::check_triangle_area_ratios(
                mesh.source_vertices(), &feasible.targets, mesh.source_triangles(), DEFAULT_MIN_AREA_RATIO,
            )?;
        }
        // Keep exact BodyMeshBuilder/rasterize_inverse orientation and finite checks intact.
        body_shaping_mesh::rasterize_inverse(
            mesh.source_vertices(),
            &feasible.targets,
            mesh.source_triangles(),
            canvas,
            [1, 1],
        )?;
        let source = mesh
            .source_vertices()
            .iter()
            .map(|p| p.map(|v| v as f32))
            .collect();
        let triangles = mesh.source_triangles().to_vec();
        let target_bins = TriangleBins::new(&feasible.targets, &triangles);
        Ok((
            Self {
                source,
                target: feasible.targets.clone(),
                triangles,
                target_bins,
            },
            feasible,
        ))
    }
    pub(super) fn map(&self, point: Point, inverse: bool) -> Point {
        self.map_triangles(
            point,
            inverse,
            if inverse {
                Some(self.target_bins.candidates(point))
            } else {
                None
            },
        )
    }
    pub(super) fn map_triangles(&self, point: Point, inverse: bool, candidates: Option<&[usize]>) -> Point {
        let (from, to) = if inverse {
            (&self.target, &self.source)
        } else {
            (&self.source, &self.target)
        };
        let mut result = point;
        for index in 0..candidates.map_or(self.triangles.len(), <[usize]>::len) {
            let triangle = &self.triangles[candidates.map_or(index, |indices| indices[index])];
            let [a, b, c] = triangle.map(|i| from[i].map(f64::from));
            let [x, y] = point.map(f64::from);
            let det = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            let u = ((b[0] - x) * (c[1] - y) - (b[1] - y) * (c[0] - x)) / det;
            let v = ((c[0] - x) * (a[1] - y) - (c[1] - y) * (a[0] - x)) / det;
            let w = 1.0 - u - v;
            if u >= -1e-7 && v >= -1e-7 && w >= -1e-7 {
                result = std::array::from_fn(|axis| {
                    (u * f64::from(to[triangle[0]][axis])
                        + v * f64::from(to[triangle[1]][axis])
                        + w * f64::from(to[triangle[2]][axis])) as f32
                });
            }
        }
        result
    }
}
