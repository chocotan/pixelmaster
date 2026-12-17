//! Recovered point arithmetic and densification, followed by our own mesh topology.
//!
//! `delaunator` is not TriangleNet: cocircular/degenerate edge choices are not
//! claimed to match the original. Source vertices retain input order and integer
//! key collisions; no canvas corners, hand anchors, masks or point generators
//! are invented here. Hand/other-person protection and the unrecovered upstream
//! control-point builders remain the caller/material layer's responsibility.
//!
//! Coordinates are continuous image-boundary pixels, with no Y flip. A grid cell
//! samples `(i + .5) * canvas_dimension / grid_dimension`; its displacement is
//! `source_boundary - destination_boundary`, in source pixels, not normalized UV.

use std::collections::HashMap;
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeshError(pub &'static str);

impl fmt::Display for MeshError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.0)
    }
}

impl std::error::Error for MeshError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum PointKind {
    Variable = 0,
    Fixed = 1,
}

impl TryFrom<i32> for PointKind {
    type Error = MeshError;

    fn try_from(value: i32) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Variable),
            1 => Ok(Self::Fixed),
            _ => Err(MeshError("point kind must be Variable (0) or Fixed (1)")),
        }
    }
}

/// Semantic data, not an ABI overlay. Recovered unboxed offsets: position=0x00,
/// move_to=0x08, move_back=0x10, kind=0x18, radius=0x1c, inner strength=0x20.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshPoint {
    pub position: [f32; 2],
    pub move_to: [f32; 2],
    pub move_back: [f32; 2],
    pub point_kind: PointKind,
    pub influence_radius: f32,
    pub distort_strength_inner: f32,
    pub zone: usize,
    pub is_out: bool,
}

impl MeshPoint {
    pub fn validate(&self) -> Result<(), MeshError> {
        if !self
            .position
            .iter()
            .chain(self.move_to.iter())
            .chain(self.move_back.iter())
            .chain([&self.influence_radius, &self.distort_strength_inner])
            .all(|value| value.is_finite())
        {
            return Err(MeshError("mesh point floats must be finite"));
        }
        Ok(())
    }

    /// Recovered ExpectedPosition: f32 intensity and vector operations follow
    /// movss/mulss/addss, with separate multiply/add and no f64 product.
    /// Radius does not enter this formula. Intensities outside [-1, 1] extrapolate.
    pub fn expected_position(&self, intensity: f32) -> Result<[f32; 2], MeshError> {
        self.validate()?;
        if !intensity.is_finite() {
            return Err(MeshError("mesh intensity must be finite"));
        }
        if self.point_kind == PointKind::Fixed || intensity == 0.0 {
            return Ok(self.position);
        }
        let k = intensity * self.distort_strength_inner;
        if !k.is_finite() {
            return Err(MeshError("mesh intensity product overflow"));
        }
        let mut target = self.position;
        for axis in 0..2 {
            let diff = if intensity > 0.0 {
                self.move_to[axis] - self.position[axis]
            } else {
                self.position[axis] - self.move_back[axis]
            };
            let displacement = k * diff;
            target[axis] = self.position[axis] + displacement;
            if !diff.is_finite() || !displacement.is_finite() || !target[axis].is_finite() {
                return Err(MeshError("expected mesh position overflow"));
            }
        }
        Ok(target)
    }
}

/// Already-built native descriptor lists. Optional and guard lists are appended
/// verbatim; densification applies only to main, immediately after each original.
#[derive(Debug, Clone, Copy)]
pub struct MeshDescriptor<'a> {
    pub main: &'a [MeshPoint],
    pub optional: &'a [MeshPoint],
    pub guards: &'a [MeshPoint],
    pub include_optional: bool,
    pub skip_densify: bool,
    /// 1 adds .5; 2 adds .3 then .6; all other modes emit originals only.
    pub mode: u32,
}

/// Recovered final list assembly. Copies change only position, including for
/// Fixed points; move targets, radius, strength, kind, zone and is_out survive.
pub fn finalize_points(descriptor: MeshDescriptor<'_>) -> Result<Vec<MeshPoint>, MeshError> {
    for point in descriptor
        .main
        .iter()
        .chain(descriptor.optional)
        .chain(descriptor.guards)
    {
        point.validate()?;
    }
    let fractions: &[f32] = if descriptor.skip_densify {
        &[]
    } else {
        match descriptor.mode {
            1 => &[0.5],
            2 => &[0.3, 0.6],
            _ => &[],
        }
    };
    let optional_len = if descriptor.include_optional {
        descriptor.optional.len()
    } else {
        0
    };
    let count = descriptor
        .main
        .len()
        .checked_mul(1 + fractions.len())
        .and_then(|count| count.checked_add(optional_len))
        .and_then(|count| count.checked_add(descriptor.guards.len()))
        .ok_or(MeshError("densified point count overflow"))?;
    let mut points = Vec::new();
    points
        .try_reserve_exact(count)
        .map_err(|_| MeshError("cannot allocate densified points"))?;
    for point in descriptor.main {
        points.push(*point);
        for &fraction in fractions {
            let mut copy = *point;
            for axis in 0..2 {
                let diff = point.move_to[axis] - point.position[axis];
                let displacement = fraction * diff;
                copy.position[axis] = point.position[axis] + displacement;
                if !diff.is_finite() || !copy.position[axis].is_finite() {
                    return Err(MeshError("densified point position overflow"));
                }
            }
            points.push(copy);
        }
    }
    if descriptor.include_optional {
        points.extend_from_slice(descriptor.optional);
    }
    points.extend_from_slice(descriptor.guards);
    Ok(points)
}

fn validate_canvas(canvas_dims: [f32; 2]) -> Result<(), MeshError> {
    if !canvas_dims
        .iter()
        .all(|value| value.is_finite() && *value > 0.0)
    {
        return Err(MeshError("canvas dimensions must be finite and positive"));
    }
    Ok(())
}

fn source_position(source: [f64; 2]) -> Result<[f32; 2], MeshError> {
    let position = [source[0] as f32, source[1] as f32];
    if !source.iter().all(|value| value.is_finite())
        || !position.iter().all(|value| value.is_finite())
    {
        return Err(MeshError("source vertex must be finite in f64 and f32"));
    }
    Ok(position)
}

/// Equivalent to the original integer string key, including truncation toward
/// zero and -0 == 0. Reject out-of-range values rather than saturating the cast.
fn integer_key(position: [f32; 2]) -> Result<(i32, i32), MeshError> {
    for value in position {
        let truncated = f64::from(value).trunc();
        if !truncated.is_finite()
            || truncated < f64::from(i32::MIN)
            || truncated > f64::from(i32::MAX)
        {
            return Err(MeshError("mesh integer key is outside the i32 range"));
        }
    }
    Ok((position[0] as i32, position[1] as i32))
}

/// Reusable source topology; changing strengths never re-triangulates it.
/// Every original source vertex remains stored, even when integer keys collide
/// or delaunator omits a duplicate from its own triangles.
#[derive(Debug, Clone)]
pub struct PreparedBodyMesh {
    canvas_dims: [f32; 2],
    points: Vec<MeshPoint>,
    source_vertices: Vec<[f64; 2]>,
    source_uvs: Vec<[f32; 2]>,
    source_triangles: Vec<[usize; 3]>,
    point_by_key: HashMap<(i32, i32), usize>,
}

impl PreparedBodyMesh {
    /// Our unconstrained delaunator topology, using exact f32 -> f64 expansion.
    /// No polygon, constraints, quality pass, deduplication or implicit anchors.
    /// Empty, collinear and otherwise triangle-free input is explicitly rejected.
    pub fn new(points: &[MeshPoint], canvas_dims: [f32; 2]) -> Result<Self, MeshError> {
        validate_canvas(canvas_dims)?;
        let mut source_vertices = Vec::with_capacity(points.len());
        let mut source_uvs = Vec::with_capacity(points.len());
        let mut point_by_key = HashMap::with_capacity(points.len());
        for (index, point) in points.iter().enumerate() {
            point.validate()?;
            point_by_key.insert(integer_key(point.position)?, index);
            source_vertices.push(point.position.map(f64::from));
            let uv = [
                point.position[0] / canvas_dims[0],
                point.position[1] / canvas_dims[1],
            ];
            if !uv.iter().all(|value| value.is_finite()) {
                return Err(MeshError("source UV overflow"));
            }
            source_uvs.push(uv);
        }
        let vertices: Vec<_> = source_vertices
            .iter()
            .map(|&[x, y]| delaunator::Point { x, y })
            .collect();
        let topology = delaunator::triangulate(&vertices);
        if topology.triangles.is_empty() {
            return Err(MeshError("source mesh has no nondegenerate triangles"));
        }
        let source_triangles: Vec<_> = topology
            .triangles
            .chunks_exact(3)
            .map(|triangle| [triangle[0], triangle[1], triangle[2]])
            .collect();
        for triangle in &source_triangles {
            let area = signed_area(triangle.map(|index| source_vertices[index]));
            if !area.is_finite() || area == 0.0 {
                return Err(MeshError(
                    "source mesh has a nonfinite or zero-area triangle",
                ));
            }
        }
        Ok(Self {
            canvas_dims,
            points: points.to_vec(),
            source_vertices,
            source_uvs,
            source_triangles,
            point_by_key,
        })
    }

    pub fn source_vertices(&self) -> &[[f64; 2]] {
        &self.source_vertices
    }

    /// Source position divided by W/H, never target UV and never Y-flipped.
    pub fn source_uvs(&self) -> &[[f32; 2]] {
        &self.source_uvs
    }

    /// Triangles in delaunator emission order, indexing the retained source list.
    pub fn source_triangles(&self) -> &[[usize; 3]] {
        &self.source_triangles
    }

    /// Resolve a consumed source vertex using the original last-input-wins key.
    /// Missing keys preserve the narrowed source position. No interpolation of
    /// colliding point targets occurs.
    pub fn target_for_source(
        &self,
        source: [f64; 2],
        strength_by_zone: &[f32],
    ) -> Result<[f32; 2], MeshError> {
        validate_strengths(strength_by_zone)?;
        self.target_for_source_checked(source, strength_by_zone)
    }

    fn target_for_source_checked(
        &self,
        source: [f64; 2],
        strength_by_zone: &[f32],
    ) -> Result<[f32; 2], MeshError> {
        let position = source_position(source)?;
        match self.point_by_key.get(&integer_key(position)?) {
            Some(&index) => {
                let point = &self.points[index];
                let &intensity = strength_by_zone
                    .get(point.zone)
                    .ok_or(MeshError("missing strength for mesh point zone"))?;
                point.expected_position(intensity)
            }
            None => Ok(position),
        }
    }

    pub fn target_vertices(&self, strength_by_zone: &[f32]) -> Result<Vec<[f32; 2]>, MeshError> {
        validate_strengths(strength_by_zone)?;
        self.source_vertices
            .iter()
            .map(|&source| self.target_for_source_checked(source, strength_by_zone))
            .collect()
    }

    /// Solve for the maximal safe displacement scaling `alpha in [0, 1]` along
    /// `target_vertices(strength_by_zone) - source_vertices` that preserves every triangle's
    /// orientation and `signed_area(target) / signed_area(source) >= min_area_ratio`.
    pub fn solve_feasible_targets(
        &self,
        strength_by_zone: &[f32],
        min_area_ratio: f64,
    ) -> Result<FeasibleTargets, MeshError> {
        let requested = self.target_vertices(strength_by_zone)?;
        solve_feasible_targets(
            &self.source_vertices,
            &requested,
            &self.source_triangles,
            min_area_ratio,
        )
    }

    /// Rasterize inverse displacement using the continuous feasible binary line-search
    /// so extreme/asymmetric inputs cap smoothly rather than flipping triangles.
    pub fn rasterize_inverse_feasible(
        &self,
        strength_by_zone: &[f32],
        resolution: [u32; 2],
        min_area_ratio: f64,
    ) -> Result<(MeshInverseGrid, FeasibleTargets), MeshError> {
        let feasible = self.solve_feasible_targets(strength_by_zone, min_area_ratio)?;
        let grid = rasterize_inverse(
            &self.source_vertices,
            &feasible.targets,
            &self.source_triangles,
            self.canvas_dims,
            resolution,
        )?;
        Ok((grid, feasible))
    }

    /// Grid cells outside all target triangles remain exactly zero.
    pub fn rasterize_inverse(
        &self,
        strength_by_zone: &[f32],
        resolution: [u32; 2],
    ) -> Result<MeshInverseGrid, MeshError> {
        let target_vertices = self.target_vertices(strength_by_zone)?;
        rasterize_inverse(
            &self.source_vertices,
            &target_vertices,
            &self.source_triangles,
            self.canvas_dims,
            resolution,
        )
    }
}

fn validate_strengths(strength_by_zone: &[f32]) -> Result<(), MeshError> {
    if !strength_by_zone.iter().all(|value| value.is_finite()) {
        return Err(MeshError("zone strengths must be finite"));
    }
    Ok(())
}

/// Pure backward displacement plane ready for the dense composer.
#[derive(Debug, Clone, PartialEq)]
pub struct MeshInverseGrid {
    pub width: u32,
    pub height: u32,
    pub canvas_dims: [f32; 2],
    /// Interleaved dx,dy in full source pixels; length width * height * 2.
    pub xy: Vec<f32>,
}

fn edge(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

fn signed_area(triangle: [[f64; 2]; 3]) -> f64 {
    edge(triangle[0], triangle[1], triangle[2])
}

/// Minimum allowed signed area ratio `signed_area(target) / signed_area(source)`
/// for feasible continuous mesh scaling.
pub const DEFAULT_MIN_AREA_RATIO: f64 = 0.05;

/// Result of continuous feasible binary line-search along `requested_targets - source_vertices`.
#[derive(Debug, Clone, PartialEq)]
pub struct FeasibleTargets {
    pub targets: Vec<[f32; 2]>,
    /// Maximal safe displacement scaling `alpha in [0.0, 1.0]`.
    pub alpha: f32,
    /// True when full displacement (`alpha = 1.0`) was reduced to prevent fold/collapse.
    pub capped: bool,
    /// Worst per-triangle `signed_area(target) / signed_area(source)` across all triangles.
    pub min_area_ratio: f64,
}

/// Validate per-triangle orientation preservation and `signed_area(target) / signed_area(source) >= min_area_ratio`.
pub fn check_triangle_area_ratios(
    source_vertices: &[[f64; 2]],
    target_vertices: &[[f32; 2]],
    triangles: &[[usize; 3]],
    min_area_ratio: f64,
) -> Result<f64, MeshError> {
    if !min_area_ratio.is_finite() || min_area_ratio <= 0.0 || min_area_ratio > 1.0 {
        return Err(MeshError("minimum area ratio must be finite in (0, 1]"));
    }
    if source_vertices.len() != target_vertices.len() {
        return Err(MeshError("source and target vertex counts differ"));
    }
    if triangles.is_empty() {
        return Err(MeshError("source mesh has no nondegenerate triangles"));
    }
    let source: Vec<[f64; 2]> = source_vertices
        .iter()
        .map(|&vertex| source_position(vertex).map(|position| position.map(f64::from)))
        .collect::<Result<_, _>>()?;
    if !target_vertices
        .iter()
        .flatten()
        .all(|value| value.is_finite())
    {
        return Err(MeshError("target vertices must be finite"));
    }
    let target: Vec<[f64; 2]> = target_vertices
        .iter()
        .map(|position| position.map(f64::from))
        .collect();
    let mut worst_ratio = f64::INFINITY;
    for &triangle in triangles {
        if triangle.iter().any(|&index| index >= source.len()) {
            return Err(MeshError("triangle vertex index is out of range"));
        }
        let source_area = signed_area(triangle.map(|index| source[index]));
        let target_area = signed_area(triangle.map(|index| target[index]));
        if !source_area.is_finite() || !target_area.is_finite() || source_area == 0.0 {
            return Err(MeshError("mesh triangle is nonfinite or has zero area"));
        }
        if target_area == 0.0 || (source_area > 0.0) != (target_area > 0.0) {
            return Err(MeshError("deformed mesh triangle flips orientation"));
        }
        let ratio = target_area / source_area;
        if !ratio.is_finite() || ratio < min_area_ratio {
            return Err(MeshError(
                "deformed mesh triangle collapses below minimum area ratio",
            ));
        }
        worst_ratio = worst_ratio.min(ratio);
    }
    Ok(worst_ratio)
}

fn triangle_continuous_min_ratio(
    src: [[f64; 2]; 3],
    dst: [[f64; 2]; 3],
    alpha: f64,
) -> Option<f64> {
    let e1 = [src[1][0] - src[0][0], src[1][1] - src[0][1]];
    let e2 = [src[2][0] - src[0][0], src[2][1] - src[0][1]];
    let a0 = e1[0] * e2[1] - e1[1] * e2[0];
    if !a0.is_finite() || a0 == 0.0 {
        return None;
    }
    let d0 = [dst[0][0] - src[0][0], dst[0][1] - src[0][1]];
    let d1 = [dst[1][0] - src[1][0], dst[1][1] - src[1][1]];
    let d2 = [dst[2][0] - src[2][0], dst[2][1] - src[2][1]];
    let v1 = [d1[0] - d0[0], d1[1] - d0[1]];
    let v2 = [d2[0] - d0[0], d2[1] - d0[1]];
    let c1 = (e1[0] * v2[1] - e1[1] * v2[0]) + (v1[0] * e2[1] - v1[1] * e2[0]);
    let c2 = v1[0] * v2[1] - v1[1] * v2[0];
    let b1 = c1 / a0;
    let b2 = c2 / a0;
    if !b1.is_finite() || !b2.is_finite() {
        return None;
    }
    let r_end = 1.0 + b1 * alpha + b2 * alpha * alpha;
    let mut min_r = 1.0_f64.min(r_end);
    // For convex quadratics, check if the parabola vertex lies inside (0, alpha).
    if b2 > 1e-12 {
        let t_star = -b1 / (2.0 * b2);
        if t_star > 0.0 && t_star < alpha {
            let r_star = 1.0 + b1 * t_star + b2 * t_star * t_star;
            min_r = min_r.min(r_star);
        }
    }
    min_r.is_finite().then_some(min_r)
}

fn check_continuous_feasibility(
    source_f64: &[[f64; 2]],
    requested_f64: &[[f64; 2]],
    triangles: &[[usize; 3]],
    alpha: f64,
    min_area_ratio: f64,
) -> Option<(Vec<[f32; 2]>, f64)> {
    let mut targets = Vec::with_capacity(source_f64.len());
    for (s, r) in source_f64.iter().zip(requested_f64.iter()) {
        let tx = (s[0] + alpha * (r[0] - s[0])) as f32;
        let ty = (s[1] + alpha * (r[1] - s[1])) as f32;
        if !tx.is_finite() || !ty.is_finite() {
            return None;
        }
        targets.push([tx, ty]);
    }
    let ratio_f32 = check_triangle_area_ratios(source_f64, &targets, triangles, min_area_ratio).ok()?;
    let mut worst_cont = ratio_f32;
    for &triangle in triangles {
        let src = triangle.map(|i| source_f64[i]);
        let dst = triangle.map(|i| requested_f64[i]);
        let min_r = triangle_continuous_min_ratio(src, dst, alpha)?;
        if min_r < min_area_ratio {
            return None;
        }
        worst_cont = worst_cont.min(min_r);
    }
    Some((targets, worst_cont))
}

/// Find the maximal safe scaling `alpha in [0, 1]` along `requested_targets - source_vertices`
/// such that every triangle preserves orientation and maintains `signed_area(target) / signed_area(source) >= min_area_ratio`
/// everywhere along `[0, alpha]`.
pub fn solve_feasible_targets(
    source_vertices: &[[f64; 2]],
    requested_targets: &[[f32; 2]],
    triangles: &[[usize; 3]],
    min_area_ratio: f64,
) -> Result<FeasibleTargets, MeshError> {
    if !min_area_ratio.is_finite() || min_area_ratio <= 0.0 || min_area_ratio > 1.0 {
        return Err(MeshError("minimum area ratio must be finite in (0, 1]"));
    }
    if source_vertices.len() != requested_targets.len() {
        return Err(MeshError("source and target vertex counts differ"));
    }
    if triangles.is_empty() {
        return Err(MeshError("source mesh has no nondegenerate triangles"));
    }
    let source_f64: Vec<[f64; 2]> = source_vertices
        .iter()
        .map(|&vertex| source_position(vertex).map(|position| position.map(f64::from)))
        .collect::<Result<_, _>>()?;
    if !requested_targets
        .iter()
        .flatten()
        .all(|value| value.is_finite())
    {
        return Err(MeshError("target vertices must be finite"));
    }
    let requested_f64: Vec<[f64; 2]> = requested_targets
        .iter()
        .map(|position| position.map(f64::from))
        .collect();
    // Validate source triangles first so structural errors are never masked by alpha = 0.
    let _ = check_triangle_area_ratios(
        &source_f64,
        &source_f64
            .iter()
            .map(|p| [p[0] as f32, p[1] as f32])
            .collect::<Vec<_>>(),
        triangles,
        min_area_ratio,
    )?;

    if let Some((_, ratio)) = check_continuous_feasibility(
        &source_f64,
        &requested_f64,
        triangles,
        1.0,
        min_area_ratio,
    ) {
        return Ok(FeasibleTargets {
            targets: requested_targets.to_vec(),
            alpha: 1.0,
            capped: false,
            min_area_ratio: ratio,
        });
    }

    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..30 {
        let mid = 0.5 * (lo + hi);
        if check_continuous_feasibility(&source_f64, &requested_f64, triangles, mid, min_area_ratio)
            .is_some()
        {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    // Quantize down to f32 if needed so the returned f32 alpha matches the returned f32 targets.
    let mut alpha_f32 = lo as f32;
    if f64::from(alpha_f32) > lo {
        alpha_f32 = f32::from_bits(alpha_f32.to_bits().saturating_sub(1));
    }
    if alpha_f32 >= 1e-4 {
        if let Some((targets, ratio)) = check_continuous_feasibility(
            &source_f64,
            &requested_f64,
            triangles,
            f64::from(alpha_f32),
            min_area_ratio,
        ) {
            return Ok(FeasibleTargets {
                targets,
                alpha: alpha_f32,
                capped: true,
                min_area_ratio: ratio,
            });
        }
    }

    // Safe zero-displacement fallback when no nonzero step preserves min_area_ratio.
    let identity_targets = source_f64
        .iter()
        .map(|p| [p[0] as f32, p[1] as f32])
        .collect();
    Ok(FeasibleTargets {
        targets: identity_targets,
        alpha: 0.0,
        capped: true,
        min_area_ratio: 1.0,
    })
}

fn grid_interval(low: f64, high: f64, extent: f64, samples: u32) -> Option<(u32, u32)> {
    // Conservative bbox; the edge tests below decide coverage at physical centers.
    let first = (low * f64::from(samples) / extent - 0.5).floor();
    let last = (high * f64::from(samples) / extent - 0.5).ceil();
    let max_index = f64::from(samples - 1);
    if last < 0.0 || first > max_index {
        return None;
    }
    Some((first.max(0.0) as u32, last.min(max_index) as u32))
}

/// Rasterize supplied triangles in their existing order, without re-triangulating
/// targets. All triangles are validated before allocating/writing the grid.
/// A flipped or zero-area target is an error even when outside the canvas.
/// Shared edges are inclusive; later triangles overwrite earlier ones, not add.
pub fn rasterize_inverse(
    source_vertices: &[[f64; 2]],
    target_vertices: &[[f32; 2]],
    triangles: &[[usize; 3]],
    canvas_dims: [f32; 2],
    resolution: [u32; 2],
) -> Result<MeshInverseGrid, MeshError> {
    validate_canvas(canvas_dims)?;
    let [width, height] = resolution;
    if width == 0 || height == 0 {
        return Err(MeshError("grid dimensions must be positive"));
    }
    let length = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(2))
        .ok_or(MeshError("inverse grid dimensions overflow"))?;
    if source_vertices.len() != target_vertices.len() {
        return Err(MeshError("source and target vertex counts differ"));
    }
    let source: Vec<[f64; 2]> = source_vertices
        .iter()
        .map(|&vertex| source_position(vertex).map(|position| position.map(f64::from)))
        .collect::<Result<_, _>>()?;
    if !target_vertices
        .iter()
        .flatten()
        .all(|value| value.is_finite())
    {
        return Err(MeshError("target vertices must be finite"));
    }
    let target: Vec<_> = target_vertices
        .iter()
        .map(|position| position.map(f64::from))
        .collect();
    for &triangle in triangles {
        if triangle.iter().any(|&index| index >= source.len()) {
            return Err(MeshError("triangle vertex index is out of range"));
        }
        let source_area = signed_area(triangle.map(|index| source[index]));
        let target_area = signed_area(triangle.map(|index| target[index]));
        if !source_area.is_finite()
            || !target_area.is_finite()
            || source_area == 0.0
            || target_area == 0.0
        {
            return Err(MeshError("mesh triangle is nonfinite or has zero area"));
        }
        if (source_area > 0.0) != (target_area > 0.0) {
            return Err(MeshError("deformed mesh triangle flips orientation"));
        }
    }
    let mut xy = Vec::new();
    xy.try_reserve_exact(length)
        .map_err(|_| MeshError("cannot allocate inverse grid"))?;
    xy.resize(length, 0.0);
    let canvas = canvas_dims.map(f64::from);
    for &triangle in triangles {
        let src = triangle.map(|index| source[index]);
        let dst = triangle.map(|index| target[index]);
        let area = signed_area(dst);
        let min_x = dst[0][0].min(dst[1][0]).min(dst[2][0]);
        let max_x = dst[0][0].max(dst[1][0]).max(dst[2][0]);
        let min_y = dst[0][1].min(dst[1][1]).min(dst[2][1]);
        let max_y = dst[0][1].max(dst[1][1]).max(dst[2][1]);
        let Some((x0, x1)) = grid_interval(min_x, max_x, canvas[0], width) else {
            continue;
        };
        let Some((y0, y1)) = grid_interval(min_y, max_y, canvas[1], height) else {
            continue;
        };
        for y in y0..=y1 {
            let py = (f64::from(y) + 0.5) * canvas[1] / f64::from(height);
            for x in x0..=x1 {
                let p = [(f64::from(x) + 0.5) * canvas[0] / f64::from(width), py];
                let numerators = [
                    edge(dst[1], dst[2], p),
                    edge(dst[2], dst[0], p),
                    edge(dst[0], dst[1], p),
                ];
                let inside = if area > 0.0 {
                    numerators.iter().all(|&value| value >= 0.0)
                } else {
                    numerators.iter().all(|&value| value <= 0.0)
                };
                if !inside {
                    continue;
                }
                let weights = numerators.map(|value| value / area);
                let offset = (y as usize * width as usize + x as usize) * 2;
                for axis in 0..2 {
                    // Barycentric(source - target) is inverse(source) - p;
                    // evaluating deltas directly also keeps identity exactly zero.
                    let delta = weights[0] * (src[0][axis] - dst[0][axis])
                        + weights[1] * (src[1][axis] - dst[1][axis])
                        + weights[2] * (src[2][axis] - dst[2][axis]);
                    let delta = delta as f32;
                    if !delta.is_finite() {
                        return Err(MeshError("inverse grid displacement overflow"));
                    }
                    xy[offset + axis] = delta;
                }
            }
        }
    }
    Ok(MeshInverseGrid {
        width,
        height,
        canvas_dims,
        xy,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(position: [f32; 2]) -> MeshPoint {
        MeshPoint {
            position,
            move_to: [position[0] + 1.0, position[1]],
            move_back: [position[0] - 1.0, position[1]],
            point_kind: PointKind::Variable,
            influence_radius: 20.0,
            distort_strength_inner: 1.0,
            zone: 0,
            is_out: false,
        }
    }

    fn fixed(position: [f32; 2]) -> MeshPoint {
        MeshPoint {
            point_kind: PointKind::Fixed,
            ..point(position)
        }
    }

    fn close(actual: f32, expected: f32) {
        assert!((actual - expected).abs() <= 2e-6, "{actual} != {expected}");
    }

    fn sample(grid: &MeshInverseGrid, x: usize, y: usize) -> [f32; 2] {
        let offset = (y * grid.width as usize + x) * 2;
        [grid.xy[offset], grid.xy[offset + 1]]
    }

    #[test]
    fn recovered_given_point_fixture_and_signed_extrapolation() {
        // Given points for A=(80,80), Z=(80,120), V=(10,0), q=.5,
        // f=.2, h=20, S=.8. This is not a reconstruction of the upstream builder.
        let points: Vec<_> = [(80.0, 0.8), (100.0, 0.4), (120.0, 0.0)]
            .map(|(y, strength)| MeshPoint {
                position: [80.0, y],
                move_to: [70.0, y],
                move_back: [84.0, y],
                distort_strength_inner: strength,
                ..point([80.0, y])
            })
            .into();
        for (index, p) in points.iter().enumerate() {
            let y = p.position[1];
            assert_eq!(
                p.expected_position(1.0).unwrap(),
                [[72.0, y], [76.0, y], [80.0, y]][index]
            );
            assert_eq!(
                p.expected_position(0.5).unwrap(),
                [[76.0, y], [78.0, y], [80.0, y]][index]
            );
            assert_eq!(
                p.expected_position(-1.0).unwrap(),
                [[83.2, y], [81.6, y], [80.0, y]][index]
            );
        }
        assert_eq!(points[0].expected_position(2.0).unwrap(), [64.0, 80.0]);
        assert_eq!(points[0].expected_position(-2.0).unwrap(), [86.4, 80.0]);
        let mut p = points[0];
        for radius in [-100.0, 0.0, f32::MAX] {
            p.influence_radius = radius;
            assert_eq!(p.expected_position(1.0).unwrap(), [72.0, 80.0]);
        }
    }

    #[test]
    fn fixed_and_zero_return_original_bits_before_unused_overflow() {
        let mut p = point([-0.0, f32::MAX]);
        p.move_to = [f32::MAX, -f32::MAX];
        p.move_back = [-f32::MAX, -f32::MAX];
        p.distort_strength_inner = f32::MAX;
        for intensity in [0.0, -0.0] {
            assert_eq!(
                p.expected_position(intensity).unwrap().map(f32::to_bits),
                p.position.map(f32::to_bits)
            );
        }
        p.point_kind = PointKind::Fixed;
        for intensity in [f32::MAX, -f32::MAX] {
            assert_eq!(
                p.expected_position(intensity).unwrap().map(f32::to_bits),
                p.position.map(f32::to_bits)
            );
        }
    }

    #[test]
    fn float_rounding_is_separate_and_no_epsilon_discards_small_intensity() {
        let mut p = point([-1.0, 0.0]);
        p.move_to = [-2.0_f32.powi(-24), 0.0];
        p.distort_strength_inner = 1.0 + f32::EPSILON;
        let result = p.expected_position(1.0).unwrap();
        assert_eq!(result[0].to_bits(), 0.0_f32.to_bits());
        let diff = p.move_to[0] - p.position[0];
        assert_ne!(
            p.distort_strength_inner.mul_add(diff, p.position[0]),
            result[0]
        );
        let tiny = point([0.0, 0.0]).expected_position(1e-20).unwrap();
        assert_eq!(tiny[0], 1e-20_f32);
    }

    #[test]
    fn intensity_is_f32_before_mulss_and_cannot_preserve_double_only_values() {
        let expected_position: fn(&MeshPoint, f32) -> Result<[f32; 2], MeshError> =
            MeshPoint::expected_position;
        let p = MeshPoint {
            distort_strength_inner: 3.0,
            ..point([0.0, 0.0])
        };
        // This halfway double is not a representable native float intensity.
        let double_only = 1.0 + 2.0_f64.powi(-24);
        let intensity = double_only as f32;
        assert_ne!(f64::from(intensity), double_only);
        assert_eq!(intensity.to_bits(), 0x3f80_0000);
        let actual = expected_position(&p, intensity).unwrap()[0];
        assert_eq!(actual.to_bits(), 0x4040_0000);
        let incorrect_double_product = (double_only * f64::from(p.distort_strength_inner)) as f32;
        assert_eq!(incorrect_double_product.to_bits(), 0x4040_0001);
        assert_ne!(actual, incorrect_double_product);
        assert_eq!(
            expected_position(&p, f32::from_bits(0x3f80_0001)).unwrap()[0].to_bits(),
            0x4040_0002
        );
    }

    #[test]
    fn invalid_kinds_floats_and_computed_overflow_are_errors() {
        assert_eq!(PointKind::try_from(0).unwrap(), PointKind::Variable);
        assert_eq!(PointKind::try_from(1).unwrap(), PointKind::Fixed);
        for kind in [-1, 2, i32::MAX] {
            assert!(PointKind::try_from(kind).is_err());
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for field in 0..8 {
                let mut p = fixed([0.0, 0.0]);
                match field {
                    0..=1 => p.position[field] = bad,
                    2..=3 => p.move_to[field - 2] = bad,
                    4..=5 => p.move_back[field - 4] = bad,
                    6 => p.influence_radius = bad,
                    _ => p.distort_strength_inner = bad,
                }
                assert!(p.expected_position(0.0).is_err());
            }
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(fixed([0.0, 0.0]).expected_position(bad).is_err());
        }
        assert!(MeshPoint {
            distort_strength_inner: 2.0,
            ..point([0.0, 0.0])
        }
        .expected_position(f32::MAX)
        .is_err());
        let mut p = point([f32::MAX, 0.0]);
        p.move_to[0] = -f32::MAX;
        p.move_back[0] = -f32::MAX;
        assert!(p.expected_position(1.0).is_err());
        assert!(p.expected_position(-1.0).is_err());
        p.position[0] = f32::MAX * 0.75;
        p.move_to[0] = f32::MAX;
        assert!(p.expected_position(2.0).is_err());
    }

    #[test]
    fn densification_preserves_order_and_every_other_field() {
        let main = [
            MeshPoint {
                move_to: [20.0, 40.0],
                move_back: [-20.0, 4.0],
                distort_strength_inner: 0.8,
                influence_radius: 17.0,
                zone: 3,
                is_out: true,
                ..fixed([10.0, 20.0])
            },
            point([100.0, 200.0]),
        ];
        let optional = [point([300.0, 400.0])];
        let guards = [fixed([-10.0, -20.0])];
        let descriptor = MeshDescriptor {
            main: &main,
            optional: &optional,
            guards: &guards,
            include_optional: true,
            skip_densify: false,
            mode: 2,
        };
        for (mode, fractions) in [
            (1, &[0.5][..]),
            (2, &[0.3, 0.6][..]),
            (0, &[][..]),
            (77, &[][..]),
        ] {
            let out = finalize_points(MeshDescriptor { mode, ..descriptor }).unwrap();
            let stride = 1 + fractions.len();
            assert_eq!(out.len(), main.len() * stride + 2);
            for (index, original) in main.iter().enumerate() {
                assert_eq!(out[index * stride], *original);
                for (copy_index, fraction) in fractions.iter().enumerate() {
                    let copy = out[index * stride + copy_index + 1];
                    assert_eq!(
                        MeshPoint {
                            position: original.position,
                            ..copy
                        },
                        *original
                    );
                    for axis in 0..2 {
                        close(
                            copy.position[axis],
                            original.position[axis]
                                + fraction * (original.move_to[axis] - original.position[axis]),
                        );
                    }
                }
            }
            assert_eq!(&out[out.len() - 2..], &[optional[0], guards[0]]);
        }
        let out = finalize_points(descriptor).unwrap();
        assert_eq!(out[1].position, [13.0, 26.0]);
        assert_eq!(out[2].position, [16.0, 32.0]);
        assert_ne!(out[1].position, [10.0 + 10.0 / 3.0, 20.0 + 20.0 / 3.0]);
        let out = finalize_points(MeshDescriptor {
            skip_densify: true,
            include_optional: false,
            ..descriptor
        })
        .unwrap();
        assert_eq!(out, [main[0], main[1], guards[0]]);
        let bad = [MeshPoint {
            move_to: [-f32::MAX, 0.0],
            ..point([f32::MAX, 0.0])
        }];
        assert!(finalize_points(MeshDescriptor {
            main: &bad,
            ..descriptor
        })
        .is_err());
    }

    #[test]
    fn integer_collision_last_input_wins_without_deduplicating_source() {
        for (first_x, last_x) in [(10.1, 10.9), (-0.2, 0.2)] {
            let first = point([first_x, 1.0]);
            let last = MeshPoint {
                move_to: [last_x + 0.05, 1.0],
                ..point([last_x, 1.0])
            };
            let points = [first, fixed([20.0, 0.0]), fixed([20.0, 20.0]), last];
            let mesh = PreparedBodyMesh::new(&points, [32.0, 32.0]).unwrap();
            assert_eq!(mesh.source_vertices().len(), 4);
            assert_eq!(mesh.source_vertices()[0], first.position.map(f64::from));
            assert_eq!(mesh.source_vertices()[3], last.position.map(f64::from));
            let targets = mesh.target_vertices(&[1.0]).unwrap();
            assert_eq!(targets[0], last.move_to);
            assert_eq!(targets[3], last.move_to);
            let reversed = [last, points[1], points[2], first];
            let reversed = PreparedBodyMesh::new(&reversed, [32.0, 32.0]).unwrap();
            assert_eq!(reversed.target_vertices(&[1.0]).unwrap()[0], first.move_to);
        }
        assert_eq!(integer_key([-0.2, 0.2]).unwrap(), (0, 0));
        assert_eq!(integer_key([-1.9, 1.9]).unwrap(), (-1, 1));
        assert!(integer_key([2147483648.0, 0.0]).is_err());
    }

    #[test]
    fn source_uv_and_source_triangle_order_do_not_follow_targets() {
        let points = [
            point([10.1, 10.9]),
            point([80.0, 10.0]),
            point([10.0, 60.0]),
        ];
        let mesh = PreparedBodyMesh::new(&points, [100.0, 80.0]).unwrap();
        let triangles = mesh.source_triangles().to_vec();
        let uvs = mesh.source_uvs().to_vec();
        let target = mesh.target_vertices(&[2.0]).unwrap();
        for (index, p) in points.iter().enumerate() {
            assert_eq!(mesh.source_vertices()[index], p.position.map(f64::from));
            assert_eq!(uvs[index], [p.position[0] / 100.0, p.position[1] / 80.0]);
            assert_ne!(uvs[index][0], target[index][0] / 100.0);
        }
        mesh.rasterize_inverse(&[1.0], [10, 8]).unwrap();
        assert_eq!(mesh.source_uvs(), uvs);
        assert_eq!(mesh.source_triangles(), triangles);
        assert_eq!(
            mesh.target_for_source([50.25, 70.75], &[]).unwrap(),
            [50.25, 70.75]
        );
        assert!(mesh.target_vertices(&[]).is_err());
        assert!(mesh.target_vertices(&[f32::NAN]).is_err());
    }

    #[test]
    fn affine_single_triangle_inverse_uses_physical_grid_centers_and_sign() {
        let source = [[0.0, 0.0], [8.0, 0.0], [0.0, 8.0]];
        // Forward affine map: target = [2*source.x + 1, .5*source.y + 2].
        let target = [[1.0, 2.0], [17.0, 2.0], [1.0, 6.0]];
        let grid =
            rasterize_inverse(&source, &target, &[[0, 1, 2]], [20.0, 10.0], [10, 10]).unwrap();
        // Cell (2,3) is destination boundary (5,3.5), source=(2,3).
        assert_eq!(sample(&grid, 2, 3), [-3.0, -0.5]);
        assert_eq!(sample(&grid, 0, 2), [-1.0, -1.5]); // On the left edge.
        assert_eq!(sample(&grid, 9, 9), [0.0, 0.0]);
        let reversed =
            rasterize_inverse(&source, &target, &[[2, 1, 0]], [20.0, 10.0], [10, 10]).unwrap();
        assert_eq!(grid, reversed);
    }

    #[test]
    fn identity_is_exact_and_triangle_boundary_is_included() {
        let source = [[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]];
        let identity = rasterize_inverse(
            &source,
            &[[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]],
            &[[0, 1, 2]],
            [4.0, 4.0],
            [7, 5],
        )
        .unwrap();
        assert!(identity.xy.iter().all(|&value| value == 0.0));
        let target = [[1.0, 0.0], [5.0, 0.0], [1.0, 4.0]];
        let grid = rasterize_inverse(&source, &target, &[[0, 1, 2]], [6.0, 6.0], [6, 6]).unwrap();
        assert_eq!(sample(&grid, 2, 2), [-1.0, 0.0]); // x+y=5 target edge.
        assert_eq!(sample(&grid, 3, 2), [0.0, 0.0]); // Just outside.
        assert_eq!(sample(&grid, 0, 0), [0.0, 0.0]);
        assert_eq!(sample(&grid, 5, 5), [0.0, 0.0]);
    }

    #[test]
    fn shared_edges_overwrite_in_order_and_do_not_accumulate() {
        let source = [[0.0, 0.0], [4.0, 0.0], [0.0, 4.0], [4.0, 4.0]];
        let target = [[1.0, 0.0], [5.0, 0.0], [1.0, 4.0], [5.0, 4.0]];
        let grid = rasterize_inverse(
            &source,
            &target,
            &[[0, 1, 2], [1, 3, 2]],
            [6.0, 6.0],
            [6, 6],
        )
        .unwrap();
        assert_eq!(sample(&grid, 2, 2), [-1.0, 0.0]);
        assert_eq!(sample(&grid, 4, 3), [-1.0, 0.0]);
        assert_eq!(sample(&grid, 5, 5), [0.0, 0.0]);
        // Distinct supplied triangles with identical target coverage test ordering.
        let source = [
            [0.0, 0.0],
            [4.0, 0.0],
            [0.0, 4.0],
            [1.0, 0.0],
            [5.0, 0.0],
            [1.0, 4.0],
        ];
        let target = [
            [2.0, 0.0],
            [6.0, 0.0],
            [2.0, 4.0],
            [2.0, 0.0],
            [6.0, 0.0],
            [2.0, 4.0],
        ];
        let grid = rasterize_inverse(
            &source,
            &target,
            &[[0, 1, 2], [3, 4, 5]],
            [8.0, 8.0],
            [8, 8],
        )
        .unwrap();
        assert_eq!(sample(&grid, 2, 0), [-1.0, 0.0]);
    }

    #[test]
    fn zero_sum_zone_strengths_still_produce_a_piecewise_field() {
        let mut points = vec![
            fixed([0.0, 0.0]),
            fixed([8.0, 0.0]),
            fixed([0.0, 8.0]),
            fixed([8.0, 8.0]),
            point([2.0, 4.0]),
            point([6.0, 4.0]),
        ];
        points[5].zone = 1;
        let mesh = PreparedBodyMesh::new(&points, [8.0, 8.0]).unwrap();
        let identity = mesh.rasterize_inverse(&[0.0, 0.0], [8, 8]).unwrap();
        assert!(identity.xy.iter().all(|&value| value == 0.0));
        let moved = mesh.rasterize_inverse(&[1.0, -1.0], [8, 8]).unwrap();
        assert!(sample(&moved, 2, 3)[0] < 0.0);
        assert!(sample(&moved, 5, 3)[0] > 0.0);
        assert!(moved.xy.chunks_exact(2).all(|delta| delta[1] == 0.0));
    }

    #[test]
    fn prepared_mesh_extrapolates_then_rejects_collapse_and_flip() {
        let points = [
            MeshPoint {
                move_to: [0.0, 4.0],
                ..point([0.0, 0.0])
            },
            fixed([4.0, 0.0]),
            fixed([0.0, 4.0]),
        ];
        let mesh = PreparedBodyMesh::new(&points, [4.0, 4.0]).unwrap();
        mesh.rasterize_inverse(&[0.5], [4, 4]).unwrap();
        assert_eq!(mesh.target_vertices(&[2.0]).unwrap()[0], [0.0, 8.0]);
        assert_eq!(
            mesh.rasterize_inverse(&[1.0], [4, 4]).unwrap_err(),
            MeshError("mesh triangle is nonfinite or has zero area")
        );
        assert_eq!(
            mesh.rasterize_inverse(&[2.0], [4, 4]).unwrap_err(),
            MeshError("deformed mesh triangle flips orientation")
        );
        let invalid = [
            MeshPoint {
                influence_radius: f32::NAN,
                ..points[0]
            },
            points[1],
            points[2],
        ];
        assert!(PreparedBodyMesh::new(&invalid, [4.0, 4.0]).is_err());
        assert!(PreparedBodyMesh::new(&points, [f32::from_bits(1), 4.0]).is_err());
    }

    #[test]
    fn flips_zero_area_nonfinite_and_invalid_shapes_are_explicit_errors() {
        let source = [[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]];
        let identity = [[0.0, 0.0], [4.0, 0.0], [0.0, 4.0]];
        for target in [
            [[0.0, 0.0], [4.0, 0.0], [0.0, -4.0]],
            [[0.0, 0.0], [4.0, 0.0], [2.0, 0.0]],
            [[0.0, 0.0], [4.0, 0.0], [f32::NAN, 4.0]],
            [[20.0, 20.0], [24.0, 20.0], [20.0, 16.0]],
        ] {
            assert!(rasterize_inverse(&source, &target, &[[0, 1, 2]], [4.0, 4.0], [4, 4]).is_err());
        }
        let collinear = [[0.0, 0.0], [4.0, 0.0], [2.0, 0.0]];
        assert!(
            rasterize_inverse(&collinear, &identity, &[[0, 1, 2]], [4.0, 4.0], [4, 4]).is_err()
        );
        for bad in [f64::NAN, f64::INFINITY, f64::MAX] {
            assert!(rasterize_inverse(
                &[[bad, 0.0], source[1], source[2]],
                &identity,
                &[[0, 1, 2]],
                [4.0, 4.0],
                [4, 4]
            )
            .is_err());
        }
        assert!(
            rasterize_inverse(&source, &identity[..2], &[[0, 1, 2]], [4.0, 4.0], [4, 4]).is_err()
        );
        assert!(rasterize_inverse(&source, &identity, &[[0, 1, 3]], [4.0, 4.0], [4, 4]).is_err());
        for canvas in [[0.0, 4.0], [4.0, -1.0], [f32::NAN, 4.0]] {
            assert!(rasterize_inverse(&source, &identity, &[[0, 1, 2]], canvas, [4, 4]).is_err());
        }
        for resolution in [[0, 4], [4, 0], [u32::MAX, u32::MAX]] {
            assert!(
                rasterize_inverse(&source, &identity, &[[0, 1, 2]], [4.0, 4.0], resolution)
                    .is_err()
            );
        }
        assert!(PreparedBodyMesh::new(&[], [4.0, 4.0]).is_err());
        assert!(PreparedBodyMesh::new(
            &[point([0.0, 0.0]), point([1.0, 0.0]), point([2.0, 0.0])],
            [4.0, 4.0]
        )
        .is_err());
        // Tiny but nonzero area must not be rejected by an invented epsilon.
        rasterize_inverse(
            &[[0.0, 0.0], [1e-10, 0.0], [0.0, 1e-10]],
            &[[0.0, 0.0], [1e-10, 0.0], [0.0, 1e-10]],
            &[[0, 1, 2]],
            [4.0, 4.0],
            [4, 4],
        )
        .unwrap();
    }

    #[test]
    fn feasible_line_search_scales_down_only_when_triangle_flips_or_collapses() {
        let source = [
            [0.0f64, 0.0],
            [100.0, 0.0],
            [100.0, 100.0],
            [0.0, 100.0],
            [50.0, 10.0],
        ];
        let triangles = [[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]];

        // Valid moderate shift keeps full alpha = 1.0 cleanly.
        let valid_target = [
            [0.0f32, 0.0],
            [100.0, 0.0],
            [100.0, 100.0],
            [0.0, 100.0],
            [55.0, 14.0],
        ];
        let valid = solve_feasible_targets(
            &source,
            &valid_target,
            &triangles,
            DEFAULT_MIN_AREA_RATIO,
        )
        .expect("valid target feasible solve");
        assert!((valid.alpha - 1.0).abs() < 1e-6);
        assert!(!valid.capped);

        // Aggressive vertex crossing top fixed rail [0,0]-[100,0] would flip triangle [0,1,4].
        let flipping_target = [
            [0.0f32, 0.0],
            [100.0, 0.0],
            [100.0, 100.0],
            [0.0, 100.0],
            [50.0, -30.0],
        ];
        assert!(
            check_triangle_area_ratios(&source, &flipping_target, &triangles, DEFAULT_MIN_AREA_RATIO)
                .is_err()
        );
        let solved = solve_feasible_targets(
            &source,
            &flipping_target,
            &triangles,
            DEFAULT_MIN_AREA_RATIO,
        )
        .expect("feasible line search recovers orientation-preserving targets");
        assert!(solved.capped);
        assert!(solved.alpha > 0.20 && solved.alpha < 0.25);
        assert!(solved.min_area_ratio >= DEFAULT_MIN_AREA_RATIO);
        assert!(
            rasterize_inverse(&source, &solved.targets, &triangles, [100.0, 100.0], [16, 16])
                .is_ok()
        );
    }
}
