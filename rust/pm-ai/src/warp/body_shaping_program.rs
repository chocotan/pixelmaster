//! Shared body program: F1 -> real scoped F2 -> ordered local meshes -> legs -> height.
//!
//! Geometry uses top-left boundary pixels. AI fields alone use center indices.
//! Feedback is analysis-owned bilinear-rgb8-v1 RGB, not the original 13-fetch
//! filter. The engine reconstructs the final composed dense backmap once.

use super::{
    body_shaping_controls::build_local_controls,
    body_shaping_height_items::{
        prepare_height, HeightPrepareErrorKind, OrientedHeightStatus, PreparedOrientedHeight,
    },
    body_shaping_legs::{prepare_long_legs, LegDisposition, PreparedLegWarp},
    body_shaping_mesh::{
        solve_feasible_targets, FeasibleTargets, MeshPoint, PreparedBodyMesh,
        DEFAULT_MIN_AREA_RATIO,
    },
    LiquifyParams,
};
use crate::{
    analyzer::PhotoAnalysis,
    body_shaping_materials::validate_materials,
    body_shaping_scene::{RawBodyScene, SceneKey, RGB_RECONSTRUCTION_VERSION},
    body_shaping_v1::BodyShapingFlowField,
    pose::PoseInstance,
    Face,
};
use anyhow::{ensure, Context, Result};

type Point = [f32; 2];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BodySupportStatus {
    Inactive,
    Applied,
    NotApplicable,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BodyFeatureSupport {
    pub feature_key: &'static str,
    pub applied: bool,
    pub status: BodySupportStatus,
    pub reason: String,
    pub raw_value: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct BodySupportReport {
    pub features: Vec<BodyFeatureSupport>,
    pub global_note: &'static str,
}

impl Default for BodySupportReport {
    fn default() -> Self {
        Self { features: Vec::new(), global_note:
            "bilinear-rgb8-v1 scoped RGB feedback; project local controls/topology and signed legs; one final engine reconstruction, not original two-filter photographic bitexact" }
    }
}
impl BodySupportReport {
    fn add(
        &mut self,
        key: &'static str,
        raw: f32,
        applied: bool,
        available: bool,
        reason: impl Into<String>,
    ) {
        self.features.push(BodyFeatureSupport {
            feature_key: key,
            raw_value: raw,
            applied,
            status: if raw == 0.0 {
                BodySupportStatus::Inactive
            } else if applied {
                BodySupportStatus::Applied
            } else if available {
                BodySupportStatus::Inactive
            } else {
                BodySupportStatus::NotApplicable
            },
            reason: reason.into(),
        });
    }

    pub fn feature(&self, key: &str) -> Option<&BodyFeatureSupport> {
        self.features.iter().find(|f| f.feature_key == key)
    }

    pub fn is_bounded(&self, key: &str) -> bool {
        self.feature(key)
            .is_some_and(|f| f.reason.contains("bounded/capped"))
    }
}

/// Retains source UV geometry; only target vertices move. No resolution-dependent
/// intermediate rasterization, so live and settled query the same body function.
struct LocalMesh {
    source: Vec<Point>,
    target: Vec<Point>,
    triangles: Vec<[usize; 3]>,
    target_bins: TriangleBins,
}

struct TriangleBins {
    lower: [f64; 2],
    upper: [f64; 2],
    side: usize,
    cells: Vec<Vec<usize>>,
}
impl TriangleBins {
    fn new(vertices: &[Point], triangles: &[[usize; 3]]) -> Self {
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
    fn new(points: &[MeshPoint], intensity: f32, canvas: Point) -> Result<Self> {
        let mesh = PreparedBodyMesh::new(points, canvas)?;
        // Our topology retains vertex identity; only exact duplicate positions share the last guide.
        let key = |p: Point| p.map(|v| if v == 0.0 { 0 } else { v.to_bits() });
        let mut targets = std::collections::HashMap::new();
        for point in points {
            targets.insert(key(point.position), point.expected_position(intensity)?);
        }
        let target: Vec<_> = points.iter().map(|p| targets[&key(p.position)]).collect();
        // Validate every triangle; do not discard collapsed or flipped geometry.
        super::body_shaping_mesh::rasterize_inverse(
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
    fn new_feasible(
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
            feasible.min_area_ratio = super::body_shaping_mesh::check_triangle_area_ratios(
                mesh.source_vertices(), &feasible.targets, mesh.source_triangles(), DEFAULT_MIN_AREA_RATIO,
            )?;
        }
        // Keep exact BodyMeshBuilder/rasterize_inverse orientation and finite checks intact.
        super::body_shaping_mesh::rasterize_inverse(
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
    fn map(&self, point: Point, inverse: bool) -> Point {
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
    fn map_triangles(&self, point: Point, inverse: bool, candidates: Option<&[usize]>) -> Point {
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

pub struct PreparedBodyProgram<'a> {
    stage1: RawBodyScene<'a>,
    stage2: RawBodyScene<'a>,
    locals: Vec<LocalMesh>,
    legs: Option<PreparedLegWarp>,
    height: Option<PreparedOrientedHeight>,
    pub report: BodySupportReport,
}

fn validate_scene_bound(fields: &[(&BodyShapingFlowField, f32)]) -> Result<()> {
    let mut bound = [0.0_f64; 2];
    for &(field, raw) in fields {
        field.validate()?;
        let mut maximum = [0.0_f64; 2];
        for xy in field.interleaved_xy.chunks_exact(2) {
            for axis in 0..2 {
                maximum[axis] = maximum[axis].max(f64::from(xy[axis]).abs());
            }
        }
        for axis in 0..2 {
            bound[axis] += (f64::from(field.source_from_flow[axis * 2]).abs() * maximum[0]
                + f64::from(field.source_from_flow[axis * 2 + 1]).abs() * maximum[1])
                * f64::from(raw * 0.01_f32).abs();
        }
    }
    ensure!(
        bound
            .iter()
            .all(|v| v.is_finite() && *v < f64::from(f32::MAX) / 32.0),
        "body scene displacement bound overflows finite F32 composition"
    );
    Ok(())
}

fn scene_forward(scene: &RawBodyScene<'_>, source: Point) -> Result<Option<Point>> {
    // Newton with deterministic backtracking; accept only a checked residual.
    let evaluate = |p: Point| -> Result<Point> {
        let (dx, dy) = scene.sample_raw_sum(p[0], p[1])?;
        let residual = [p[0] + dx - source[0], p[1] + dy - source[1]];
        ensure!(
            residual.iter().all(|v| v.is_finite()),
            "body forward residual overflows F32"
        );
        Ok(residual)
    };
    let norm = |p: Point| p[0].abs().max(p[1].abs());
    let mut p = source;
    for _ in 0..40 {
        let r = evaluate(p)?;
        if norm(r) <= 0.002 {
            return Ok(Some(p));
        }
        let h = 0.125_f32;
        let rx = evaluate([p[0] + h, p[1]])?;
        let lx = evaluate([p[0] - h, p[1]])?;
        let ry = evaluate([p[0], p[1] + h])?;
        let ly = evaluate([p[0], p[1] - h])?;
        let [a, c] = [(rx[0] - lx[0]) / (2.0 * h), (rx[1] - lx[1]) / (2.0 * h)];
        let [b, d] = [(ry[0] - ly[0]) / (2.0 * h), (ry[1] - ly[1]) / (2.0 * h)];
        let det = a * d - b * c;
        ensure!(det.is_finite(), "body forward Jacobian overflows F32");
        if det <= 1e-6 {
            return Ok(None);
        }
        let step = [(d * r[0] - b * r[1]) / det, (a * r[1] - c * r[0]) / det];
        ensure!(
            step.iter().all(|v| v.is_finite()),
            "body forward step overflows F32"
        );
        let mut accepted = None;
        let mut gain = 1.0;
        for _ in 0..12 {
            let next = [p[0] - step[0] * gain, p[1] - step[1] * gain];
            if next.iter().all(|v| v.is_finite()) && norm(evaluate(next)?) < norm(r) {
                accepted = Some(next);
                break;
            }
            gain *= 0.5;
        }
        let Some(next) = accepted else {
            return Ok(None);
        };
        p = next;
    }
    Ok(None)
}

impl<'a> PreparedBodyProgram<'a> {
    pub fn prepare(
        a: &'a PhotoAnalysis,
        p: &LiquifyParams,
        active_face: Option<usize>,
    ) -> Result<Self> {
        ensure!(
            a.source_width > 0
                && a.source_height > 0
                && a.source_width <= 1 << 24
                && a.source_height <= 1 << 24,
            "invalid body program canvas"
        );
        ensure!(
            p.as_sig_vec().iter().all(|v| v.is_finite()),
            "non-finite reshape parameter"
        );
        validate_materials(
            &a.body_shaping_materials,
            &a.context.poses,
            a.source_width,
            a.source_height,
            a.proxy_width,
            a.proxy_height,
        )?;
        ensure!(
            a.context.poses.iter().all(|pose| pose
                .keypoints
                .iter()
                .all(|k| k.iter().all(|v| v.is_finite()) && (0.0..=1.0).contains(&k[2]))),
            "invalid body pose coordinates/scores"
        );
        let indices: Vec<_> = a
            .context
            .poses
            .iter()
            .enumerate()
            .filter_map(|(i, pose)| {
                active_face
                    .is_none_or(|face| pose.face_index == Some(face))
                    .then_some(i)
            })
            .collect();
        let selection_valid = active_face.is_none_or(|i| i < a.context.faces.len());
        let materials = &a.body_shaping_materials;
        let pregnant = p.pregnant_protect > 0.5;
        let mut first = Vec::new();
        let mut base_reason = "raw fields added at the same output point; gain = rawvalue*.01";
        let mut base_available = selection_valid && !indices.is_empty() && !materials.is_empty();
        if !base_available {
            base_reason = "no selected pose/new-model materials";
        }
        if base_available {
            for &i in &indices {
                let m = &materials[i];
                let code = if pregnant {
                    Some(2)
                } else {
                    m.normal_condition
                };
                match (code, &m.base_fields) {
                    (Some(code), Some(fields)) => first.push((&fields[code as usize], p.body_slim)),
                    _ => {
                        base_available = false;
                        base_reason = "selected pose has no ordinary route or new-model base field";
                        break;
                    }
                }
            }
        }
        if !base_available {
            first.clear();
        }
        let mut second = Vec::new();
        let mut second_available = false;
        let mut second_reason = "increment requires base approximately 100 and positive increment";
        if (p.body_slim - 100.0).abs() <= 0.01 && p.body_slim_inc > 1e-4 && base_available {
            // Source RGB hash belongs to the immutable analysis material set.
            // Never pick a per-person O1 or a differently selected scope.
            let hash = materials
                .iter()
                .flat_map(|m| &m.feedback_scopes)
                .next()
                .map(|fb| fb.key.source_rgb_sha256.clone());
            second_reason = "exact selected scope has no real RGB feedback fields";
            if let Some(hash) = hash {
                let key = SceneKey::for_materials(indices.clone(), materials, pregnant, hash)?
                    .context("body feedback ordinary route unavailable")?;
                let mut common_o1 = None;
                second_available = true;
                for &i in &indices {
                    let Some(fb) = materials[i].feedback_scopes.iter().find(|fb| fb.key == key)
                    else {
                        second_available = false;
                        break;
                    };
                    ensure!(
                        common_o1.is_none_or(|hash| hash == &fb.stage_rgb_sha256),
                        "body feedback selected people do not share one O1 RGB hash"
                    );
                    common_o1 = Some(&fb.stage_rgb_sha256);
                    second.push((&fb.field, p.body_slim_inc));
                }
                if second_available {
                    second_reason = RGB_RECONSTRUCTION_VERSION;
                }
            }
        }
        if !second_available {
            second.clear();
        }
        validate_scene_bound(&first)?;
        validate_scene_bound(&second)?;
        let mut program = Self {
            stage1: RawBodyScene::new(first)?,
            stage2: RawBodyScene::new(second)?,
            locals: Vec::new(),
            legs: None,
            height: None,
            report: BodySupportReport::default(),
        };
        program.report.add(
            "bodySlim",
            p.body_slim,
            base_available && p.body_slim != 0.0,
            base_available,
            base_reason,
        );
        program.report.add(
            "bodySlimInc",
            p.body_slim_inc,
            second_available,
            second_available,
            second_reason,
        );
        let controls = build_local_controls(a, p, active_face);
        for support in controls.support {
            let mut applied = 0;
            let mut unavailable = 0;
            let mut any_capped = false;
            let mut min_alpha = 1.0_f32;
            let mut min_area_ratio = 1.0_f64;
            let mut reason = support.reason.to_owned();
            for zone in controls
                .zones
                .iter()
                .filter(|z| z.feature_key == support.feature_key)
            {
                let mut points = Vec::new();
                let mut reliable = true;
                for (mut point, canvas_anchor) in zone.points.iter().map(|p| (*p, false)).chain(
                    zone.guards
                        .iter()
                        .map(|p| (*p, zone.canvas_anchors.contains(&p.position))),
                ) {
                    // Canvas-edge guards anchor the local mesh; material Fixed points (hands included) move with AI.
                    if !canvas_anchor {
                        for q in [
                            &mut point.position,
                            &mut point.move_to,
                            &mut point.move_back,
                        ] {
                            if let Some(mapped) = program.forward_before_legs(*q)? {
                                *q = mapped;
                            } else {
                                reliable = false;
                                break;
                            }
                        }
                    }
                    if !reliable {
                        break;
                    }
                    point.zone = 0;
                    points.push(point);
                }
                if !reliable {
                    unavailable += 1;
                    reason = "AI forward inverse did not converge reliably for all P/To/Back/Fixed guides".into();
                    continue;
                }
                let (mesh, feasible) = LocalMesh::new_feasible(
                    &points,
                    zone.intensity,
                    [a.source_width as f32, a.source_height as f32],
                )
                .with_context(|| format!("{} body mesh", support.feature_key.as_str()))?;
                if feasible.capped {
                    any_capped = true;
                    min_alpha = min_alpha.min(feasible.alpha);
                    min_area_ratio = min_area_ratio.min(feasible.min_area_ratio);
                }
                if feasible.alpha > 0.0 {
                    program.locals.push(mesh);
                    applied += 1;
                } else {
                    unavailable += 1;
                }
            }
            if any_capped {
                if applied > 0 {
                    reason = format!(
                        "bounded/capped signed endpoint at {:.1}% feasible scale; slider-scaled (min area ratio {:.3}); {reason}",
                        min_alpha * 100.0,
                        min_area_ratio
                    );
                } else {
                    reason = "bounded/capped at 0.0% feasible scale (no nonzero fold-free displacement)".into();
                }
            } else if applied > 0 && unavailable > 0 {
                reason = format!("applied to some owners; {reason}");
            }
            program.report.add(
                support.feature_key.as_str(),
                support.requested_value,
                applied > 0,
                support.applicable && (applied > 0 || unavailable == 0),
                reason,
            );
        }
        if p.long_legs != 0.0 || p.body_height != 0.0 {
            let mut poses = a.context.poses.clone();
            for pose in &mut poses {
                for k in &mut pose.keypoints {
                    match program.forward_before_legs([k[0] + 0.5, k[1] + 0.5])? {
                        Some(q) => {
                            k[0] = q[0];
                            k[1] = q[1];
                        }
                        None => {
                            k[0] += 0.5;
                            k[1] += 0.5;
                            k[2] = 0.0;
                        }
                    }
                }
            }
            let mut faces = a.context.faces.clone();
            let mut faces_reliable = true;
            for face in &mut faces {
                faces_reliable &= forward_face(face, |q| program.forward_before_legs(q))?;
            }
            if faces_reliable {
                let legs = prepare_long_legs(
                    &poses,
                    &faces,
                    p,
                    active_face,
                    [a.source_width as f32, a.source_height as f32],
                )?;
                let applied = matches!(legs.disposition, LegDisposition::Applicable(_));
                program.report.add(
                    "longLegs",
                    p.long_legs,
                    applied,
                    applied || matches!(legs.disposition, LegDisposition::Identity),
                    legs.reason(),
                );
                program.legs = Some(legs);
            } else {
                program.report.add(
                    "longLegs",
                    p.long_legs,
                    false,
                    false,
                    "face guard could not be forwarded reliably through AI/local stages",
                );
            }
            for pose in &mut poses {
                if let Some(legs) = &program.legs {
                    for k in &mut pose.keypoints {
                        if let Some(q) = legs.forward_top_left([k[0], k[1]]) {
                            k[0] = q[0];
                            k[1] = q[1];
                        }
                    }
                }
            }
            if p.body_height != 0.0 {
                let selected: Vec<PoseInstance> =
                    indices.iter().map(|&i| poses[i].clone()).collect();
                if selection_valid && !selected.is_empty() {
                    match prepare_height(
                        &selected,
                        p.body_height,
                        [a.source_width, a.source_height],
                    ) {
                        Ok(height) => {
                            let applied =
                                matches!(height.status, OrientedHeightStatus::Applicable(_));
                            program.report.add(
                                "bodyHeight",
                                p.body_height,
                                applied,
                                !matches!(height.status, OrientedHeightStatus::NotApplicable),
                                height.reason(),
                            );
                            program.height = Some(height);
                        }
                        Err(error) if error.kind == HeightPrepareErrorKind::Unavailable => program
                            .report
                            .add("bodyHeight", p.body_height, false, false, error.reason),
                        Err(error) => return Err(error).context("bodyHeight geometry"),
                    }
                } else {
                    program.report.add(
                        "bodyHeight",
                        p.body_height,
                        false,
                        false,
                        "no selected real height pose",
                    );
                }
            } else {
                program
                    .report
                    .add("bodyHeight", 0.0, false, true, "zero height parameter");
            }
        } else {
            program.report.add(
                "longLegs",
                0.0,
                false,
                true,
                "zero parent disables both leg children",
            );
            program
                .report
                .add("bodyHeight", 0.0, false, true, "zero height parameter");
        }
        let leg_support = program
            .report
            .features
            .iter()
            .find(|s| s.feature_key == "longLegs")
            .context("missing leg support")?
            .clone();
        for (key, raw) in [
            ("longLegsThigh", p.long_legs_thigh),
            ("longLegsCalf", p.long_legs_calf),
        ] {
            program.report.add(
                key,
                raw,
                leg_support.applied && p.long_legs != 0.0,
                leg_support.applied,
                if p.long_legs == 0.0 {
                    "zero parent disables child offsets"
                } else {
                    &leg_support.reason
                },
            );
        }
        Ok(program)
    }

    fn forward_before_legs(&self, boundary: Point) -> Result<Option<Point>> {
        let center = [boundary[0] - 0.5, boundary[1] - 0.5];
        let Some(p) = scene_forward(&self.stage1, center)? else {
            return Ok(None);
        };
        let Some(p) = scene_forward(&self.stage2, p)? else {
            return Ok(None);
        };
        let mut p = [p[0] + 0.5, p[1] + 0.5];
        for mesh in &self.locals {
            p = mesh.map(p, false);
        }
        ensure!(
            p.iter().all(|v| v.is_finite()),
            "body forward geometry is not finite"
        );
        Ok(Some(p))
    }

    /// Output center -> source center, reverse of the entire forward program.
    pub fn inverse_pixel_center(&self, point: Point) -> Result<Point> {
        ensure!(
            point.iter().all(|v| v.is_finite()),
            "body query must be finite"
        );
        let mut p = [point[0] + 0.5, point[1] + 0.5];
        if let Some(height) = &self.height {
            p = height.inverse_top_left(p).unwrap_or(p);
        }
        if let Some(legs) = &self.legs {
            p = legs.inverse_top_left(p).unwrap_or(p);
        }
        for mesh in self.locals.iter().rev() {
            p = mesh.map(p, true);
        }
        p = [p[0] - 0.5, p[1] - 0.5];
        for scene in [&self.stage2, &self.stage1] {
            let (dx, dy) = scene.sample_raw_sum(p[0], p[1])?;
            p = [p[0] + dx, p[1] + dy];
        }
        ensure!(
            p.iter().all(|v| v.is_finite()),
            "body backmap is not finite"
        );
        Ok(p)
    }
    pub fn is_identity(&self) -> bool {
        !self.report.features.iter().any(|s| s.applied)
    }
}

fn forward_face(
    face: &mut Face,
    mut forward: impl FnMut(Point) -> Result<Option<Point>>,
) -> Result<bool> {
    let [x0, y0, x1, y1] = face.bbox;
    ensure!(
        face.bbox.iter().all(|v| v.is_finite()) && x0 <= x1 && y0 <= y1,
        "invalid body face guard bbox"
    );
    let mut corners = Vec::new();
    for p in [[x0, y0], [x1, y0], [x0, y1], [x1, y1]] {
        let Some(p) = forward([p[0] + 0.5, p[1] + 0.5])? else {
            return Ok(false);
        };
        corners.push(p);
    }
    face.bbox = [
        corners.iter().map(|p| p[0]).fold(f32::INFINITY, f32::min),
        corners.iter().map(|p| p[1]).fold(f32::INFINITY, f32::min),
        corners
            .iter()
            .map(|p| p[0])
            .fold(f32::NEG_INFINITY, f32::max),
        corners
            .iter()
            .map(|p| p[1])
            .fold(f32::NEG_INFINITY, f32::max),
    ];
    for p in face
        .kps
        .iter_mut()
        .chain(&mut face.landmarks)
        .chain(face.landmarks_194.iter_mut().flatten())
    {
        let Some(q) = forward([p[0] + 0.5, p[1] + 0.5])? else {
            return Ok(false);
        };
        *p = q;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::super::{body_shaping_mesh::PointKind, build_dense_warp_with_report};
    use super::*;
    use crate::{
        body_shaping_materials::BodyShapingPersonMaterial,
        body_shaping_scene::{infer_feedback_scopes, rgb_sha256},
        body_shaping_v1_inputs::prepare_inputs,
        AIContext,
    };

    fn fixture(count: usize) -> (PhotoAnalysis, image::RgbImage) {
        let proxy = image::RgbImage::from_fn(256, 256, |x, y| image::Rgb([x as u8, y as u8, 11]));
        let xy = [
            [128.0, 30.0],
            [118.0, 25.0],
            [138.0, 25.0],
            [110.0, 30.0],
            [146.0, 30.0],
            [90.0, 60.0],
            [166.0, 60.0],
            [70.0, 85.0],
            [186.0, 85.0],
            [65.0, 110.0],
            [191.0, 110.0],
            [105.0, 120.0],
            [151.0, 120.0],
            [105.0, 170.0],
            [151.0, 170.0],
            [110.0, 220.0],
            [156.0, 220.0],
        ];
        let poses: Vec<_> = (0..count)
            .map(|i| PoseInstance {
                person_id: i as u8,
                instance_id: None,
                bbox: [0.0, 0.0, 256.0, 256.0],
                score: 1.0,
                reliability: 1.0,
                face_index: None,
                keypoints: xy.map(|[x, y]| [x, y, 1.0]),
            })
            .collect();
        let materials = poses
            .iter()
            .enumerate()
            .map(|(i, pose)| {
                let inputs =
                    prepare_inputs(proxy.as_raw(), 256, 256, pose.bbox, &pose.keypoints).unwrap();
                BodyShapingPersonMaterial {
                    pose_index: i,
                    source_bbox: pose.bbox,
                    proxy_bbox: pose.bbox,
                    normal_condition: Some(0),
                    base_fields: Some(std::array::from_fn(|code| {
                        BodyShapingFlowField::from_planar_output(
                            &inputs,
                            &[1, 2, 256, 256],
                            &vec![0.0; 2 * 256 * 256],
                            code as i64,
                        )
                        .unwrap()
                    })),
                    feedback_scopes: vec![],
                    local_mask: None,
                }
            })
            .collect();
        (
            PhotoAnalysis {
                context: AIContext {
                    poses,
                    ..Default::default()
                },
                source_width: 256,
                source_height: 256,
                proxy_width: 256,
                proxy_height: 256,
                person_count: 0,
                face_mask_rgba: None,
                local_tone_bank: None,
                retouch_patches: vec![],
                slot_faces: [-1; 4],
                person_previews: std::array::from_fn(|_| None),
                face_flows: vec![],
                face_smooth_flows: vec![],
                body_slim_flows: vec![],
                body_shaping_materials: materials,
            },
            proxy,
        )
    }
    #[test]
    fn capped_local_mesh_keeps_full_signed_slider_range() {
        let mut points: Vec<_> = [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0], [5.0, 5.0]]
            .into_iter().map(|position| MeshPoint {
                position, move_to: position, move_back: position,
                point_kind: PointKind::Fixed, influence_radius: 0.0,
                distort_strength_inner: 1.0, zone: 0, is_out: true,
            }).collect();
        points[4].point_kind = PointKind::Variable;
        points[4].move_to = [20.0, 5.0];
        points[4].move_back = [-10.0, 5.0];
        for sign in [-1.0, 1.0] {
            let (full, cap) = LocalMesh::new_feasible(&points, sign, [10.0, 10.0]).unwrap();
            assert!(cap.capped && cap.alpha > 0.0 && cap.alpha < 0.5);
            for step in 0..=100 {
                let strength = step as f32 / 100.0;
                let (partial, _) = LocalMesh::new_feasible(&points, sign * strength, [10.0, 10.0]).unwrap();
                for i in 0..points.len() {
                    for axis in 0..2 {
                        let delta = partial.target[i][axis] - partial.source[i][axis];
                        let expected = strength * (full.target[i][axis] - full.source[i][axis]);
                        assert!((delta - expected).abs() < 0.00001, "sign={sign}, strength={strength}, vertex={i}: {delta} != {expected}");
                    }
                }
                assert_eq!(partial.map([11.0, 5.0], true), [11.0, 5.0]);
                for i in 0..4 { assert_eq!(partial.target[i], points[i].position); }
                if step == 0 { assert_eq!(partial.target, partial.source); }
                assert!(super::super::body_shaping_mesh::check_triangle_area_ratios(
                    &partial.source.iter().map(|p| p.map(f64::from)).collect::<Vec<_>>(),
                    &partial.target, &partial.triangles, DEFAULT_MIN_AREA_RATIO,
                ).is_ok());
            }
        }
        points[4].move_to = [5.4, 5.1];
        points[4].move_back = [4.7, 4.8];
        for step in -100..=100 {
            let intensity = step as f32 / 100.0;
            let (actual, feasible) = LocalMesh::new_feasible(&points, intensity, [10.0, 10.0]).unwrap();
            let original = LocalMesh::new(&points, intensity, [10.0, 10.0]).unwrap();
            assert!(!feasible.capped);
            assert_eq!(actual.target, original.target, "uncapped ExpectedPosition changed at {step}");
        }
        for invalid in [f32::NAN, f32::INFINITY, -1.01, 1.01] {
            assert!(LocalMesh::new_feasible(&points, invalid, [10.0, 10.0]).is_err());
        }
    }

    fn set_field(field: &mut BodyShapingFlowField, dx: f32, ramp: f32) {
        let [scale, _, offset, _, _, _] = field.flow_from_source;
        let inverse = field.source_from_flow[0];
        for y in 0..256 {
            for x in 0..256 {
                let source_x = (x as f32 - offset) / scale;
                field.interleaved_xy[2 * (y * 256 + x)] = (dx + ramp * source_x) / inverse;
                field.interleaved_xy[2 * (y * 256 + x) + 1] = 0.0;
            }
        }
    }
    fn feedback(a: &mut PhotoAnalysis, proxy: &image::RgbImage, dx: f32, ramp: f32) {
        infer_feedback_scopes(
            proxy,
            &a.context.poses,
            &mut a.body_shaping_materials,
            |image, pose, condition| {
                let inputs = prepare_inputs(image.as_raw(), 256, 256, pose.bbox, &pose.keypoints)?;
                let mut field = BodyShapingFlowField::from_planar_output(
                    &inputs,
                    &[1, 2, 256, 256],
                    &vec![0.0; 2 * 256 * 256],
                    condition,
                )?;
                set_field(&mut field, dx, ramp);
                Ok(field)
            },
        )
        .unwrap();
    }
    fn support<'a>(p: &'a PreparedBodyProgram<'_>, key: &str) -> &'a BodyFeatureSupport {
        p.report
            .features
            .iter()
            .find(|s| s.feature_key == key)
            .unwrap()
    }
    fn close(a: Point, b: Point) {
        assert!(
            (a[0] - b[0]).abs() < 0.003 && (a[1] - b[1]).abs() < 0.003,
            "{a:?} != {b:?}"
        );
    }

    fn synthetic_mesh(phase: f32) -> LocalMesh {
        let side = 12;
        let source: Vec<Point> = (0..side)
            .flat_map(|y| {
                (0..side).map(move |x| {
                    [
                        1024.0 * x as f32 / (side - 1) as f32,
                        1536.0 * y as f32 / (side - 1) as f32,
                    ]
                })
            })
            .collect();
        let target: Vec<Point> = source
            .iter()
            .map(|&[x, y]| {
                let weight = (x / 1024.0 * std::f32::consts::PI).sin()
                    * (y / 1536.0 * std::f32::consts::PI).sin();
                [x + 8.0 * phase * weight, y - 5.0 * phase * weight]
            })
            .collect();
        let mut triangles = Vec::new();
        for y in 0..side - 1 {
            for x in 0..side - 1 {
                let a = y * side + x;
                triangles.extend([[a, a + 1, a + side], [a + 1, a + side + 1, a + side]]);
            }
        }
        let target_bins = TriangleBins::new(&target, &triangles);
        LocalMesh {
            source,
            target,
            triangles,
            target_bins,
        }
    }

    #[test]
    fn unsupported_body_controls_preserve_valid_height_and_reset_from_source() {
        let (mut a, _) = fixture(1);
        a.context.poses[0].keypoints[15][1] = 250.0;
        a.context.poses[0].keypoints[16][1] = 250.0;
        let height = LiquifyParams { body_height: 50.0, ..Default::default() };
        let combined = LiquifyParams {
            body_height: 50.0, long_legs: 50.0, long_legs_thigh: 50.0, long_legs_calf: 50.0,
            neck_len: 63.0, upper_body_len: 61.0, chest_lift: 83.0, slim_waist: 81.0,
            body_fluency: 50.0, ..Default::default()
        };
        let expected = build_dense_warp_with_report(&a, &height, None, 768).unwrap();
        assert!(!expected.field.is_identity());
        for _ in 0..2 {
            let build = build_dense_warp_with_report(&a, &combined, None, 768).unwrap();
            assert_eq!(build.field.xy, expected.field.xy, "unavailable controls must preserve the valid geometry");
            assert!(build.body_support.feature("bodyHeight").unwrap().applied);
            for key in ["longLegs", "neckLen", "upperBodyLen", "chestLift", "slimWaist", "bodyFluency"] {
                assert_eq!(build.body_support.feature(key).unwrap().status, BodySupportStatus::NotApplicable, "{key}");
            }
            assert!(build.body_support.feature("longLegs").unwrap().reason.contains("bottom margin"));
            let reset = build_dense_warp_with_report(&a, &LiquifyParams::default(), None, 768).unwrap();
            assert!(reset.field.is_identity());
            assert!(reset.body_support.features.iter().all(|f| f.raw_value == 0.0 && !f.applied));
        }
        assert_eq!(combined.neck_len, 63.0);
        assert_eq!(combined.slim_waist, 81.0);
    }

    #[test]
    #[ignore = "requires PM_GEOMETRY_QA_CACHE pointing to an existing analysis; CPU geometry only"]
    fn cached_photo_geometry_support_and_reset() {
        use std::io::Read;
        let cache = std::path::PathBuf::from(std::env::var_os("PM_GEOMETRY_QA_CACHE").unwrap());
        let mut file = std::fs::File::open(&cache).unwrap();
        let read = |file: &mut std::fs::File, n: usize| {
            let mut bytes = vec![0; n];
            file.read_exact(&mut bytes).unwrap();
            bytes
        };
        assert_eq!(read(&mut file, 8), b"PMAIC11\0");
        let n = u32::from_le_bytes(read(&mut file, 4).try_into().unwrap()) as usize;
        read(&mut file, n);
        let n = u64::from_le_bytes(read(&mut file, 8).try_into().unwrap()) as usize;
        let photo = String::from_utf8(read(&mut file, n)).unwrap();
        read(&mut file, 16);
        let photo_digest = read(&mut file, 32).try_into().unwrap();
        let models_digest = read(&mut file, 32).try_into().unwrap();
        let key = crate::analysis_cache::AnalysisCacheKey::from_digests(
            std::path::Path::new(&photo), photo_digest, models_digest,
        ).unwrap();
        let a = crate::analysis_cache::read_in(&key, cache.parent().unwrap()).unwrap();
        eprintln!("source={}x{}, proxy={}x{}, poses={}, smooth_flows={}, body_materials={}",
            a.source_width, a.source_height, a.proxy_width, a.proxy_height,
            a.context.poses.len(), a.face_smooth_flows.iter().flatten().count(), a.body_shaping_materials.len());
        for strength in [0.0, 50.0, 100.0, 0.0] {
            let p = LiquifyParams { face_fluency: strength, ..Default::default() };
            let build = build_dense_warp_with_report(&a, &p, None, 768).unwrap();
            let max = build.field.xy.chunks_exact(2).map(|p| p[0].hypot(p[1])).fold(0.0_f32, f32::max);
            eprintln!("faceFluency raw={strength} maxSourceDisplacement={max}");
            if strength == 0.0 { assert!(build.field.is_identity()); }
            else { assert!(max > 0.0, "loaded cached flow must contribute at nonzero strength"); }
        }
        let samples = [
            LiquifyParams::default(),
            LiquifyParams { body_fluency: 50.0, ..Default::default() },
            LiquifyParams { upper_body_len: 61.0, neck_len: 63.0, chest_lift: 83.0, slim_waist: 81.0, ..Default::default() },
            LiquifyParams { long_legs: 50.0, long_legs_thigh: 50.0, long_legs_calf: 50.0, body_height: 50.0,
                body_fluency: 50.0, neck_len: 50.0, slim_neck: 50.0, slim_waist: 50.0,
                upper_body_len: 50.0, chest_lift: 50.0, shoulder_width: 50.0, ..Default::default() },
            LiquifyParams::default(),
        ];
        for p in samples {
            let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
            for feature in program.report.features.iter().filter(|f| f.raw_value != 0.0) {
                eprintln!("{} raw={} {:?}: {}", feature.feature_key, feature.raw_value, feature.status, feature.reason);
            }
            for y in 0..32 {
                for x in 0..32 {
                    let point = [x as f32 * a.source_width as f32 / 32.0, y as f32 * a.source_height as f32 / 32.0];
                    let back = program.inverse_pixel_center(point).unwrap();
                    assert!(back.iter().all(|v| v.is_finite()));
                    if !p.body_active() { assert_eq!(back, point); }
                }
            }
        }
    }

    #[test]
    fn local_vertex_identity_keeps_subpixel_guards_and_exact_fixed_duplicates() {
        let fixed = |position| MeshPoint {
            position,
            move_to: position,
            move_back: position,
            point_kind: PointKind::Fixed,
            influence_radius: 0.0,
            distort_strength_inner: 1.0,
            zone: 0,
            is_out: true,
        };
        let mut points = vec![
            fixed([0.0, 0.0]),
            fixed([10.0, 0.0]),
            fixed([0.0, 10.0]),
            fixed([0.1, 0.2]),
            fixed([0.8, 0.9]),
        ];
        points[0].position[0] = -0.0;
        points[0].point_kind = PointKind::Variable;
        points[0].move_to = [-1.0, 0.0];
        points.push(fixed([0.0, 0.0]));
        let mesh = LocalMesh::new(&points, 0.7, [10.0, 10.0]).unwrap();
        assert_eq!(mesh.source, mesh.target);
        assert_eq!(mesh.source[3], [0.1, 0.2]);
        assert_eq!(mesh.source[4], [0.8, 0.9]);
        for query in [[0.1, 0.2], [0.8, 0.9], [1.0, 1.0], [3.0, 4.0]] {
            close(mesh.map(query, true), query);
        }
    }

    #[test]
    fn indexed_backmap_equals_linear_reference_on_random_edges_and_last_hits() {
        let mut mesh = synthetic_mesh(1.0);
        // Overlapping triangles deliberately require the last global hit to win.
        let overlapping = mesh.triangles[0];
        let first = mesh.source.len();
        for vertex in overlapping {
            mesh.target.push(mesh.target[vertex]);
            mesh.source
                .push([mesh.source[vertex][0] + 7.0, mesh.source[vertex][1] - 9.0]);
        }
        mesh.triangles.push([first, first + 1, first + 2]);
        mesh.target_bins = TriangleBins::new(&mesh.target, &mesh.triangles);
        let centroid = std::array::from_fn(|axis| {
            overlapping
                .iter()
                .map(|&i| mesh.target[i][axis])
                .sum::<f32>()
                / 3.0
        });
        let before_last: Vec<_> = (0..mesh.triangles.len() - 1).collect();
        let earlier = mesh.map_triangles(centroid, true, Some(&before_last));
        close(
            mesh.map(centroid, true),
            [earlier[0] + 7.0, earlier[1] - 9.0],
        );
        let mut points = Vec::new();
        for triangle in &mesh.triangles {
            let [a, b, c] = triangle.map(|i| mesh.target[i]);
            points.extend([
                a,
                b,
                c,
                [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5],
                [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0],
                [a[0] - 1e-7 * (b[0] - a[0]), a[1] - 1e-7 * (b[1] - a[1])],
            ]);
        }
        let mut state = 0x42u32;
        for _ in 0..4000 {
            let mut sample = || {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                state as f32 / u32::MAX as f32
            };
            points.push([sample() * 1100.0 - 30.0, sample() * 1600.0 - 30.0]);
        }
        points.extend([
            [0.0, -0.00001],
            [-0.00001, 0.0],
            [1024.0, 1536.0],
            [1024.0001, 1536.0],
        ]);
        for point in points {
            assert_eq!(
                mesh.map(point, true),
                mesh.map_triangles(point, true, None),
                "query {point:?}"
            );
        }
        for cell in &mesh.target_bins.cells {
            assert!(cell.windows(2).all(|p| p[0] < p[1]));
        }
    }

    #[test]
    #[ignore = "explicit CPU synthetic timing; no model or GPU"]
    fn benchmark_indexed_multizone_cpu() {
        use std::{hint::black_box, time::Instant};
        let (a, _) = fixture(0);
        let mut program =
            PreparedBodyProgram::prepare(&a, &LiquifyParams::default(), None).unwrap();
        let start = Instant::now();
        program.locals = (0..8)
            .map(|i| synthetic_mesh(0.25 + i as f32 * 0.05))
            .collect();
        eprintln!(
            "CPU synthetic prepare: zones=8 triangles_per_zone={} elapsed_ms={:.3}",
            program.locals[0].triangles.len(),
            start.elapsed().as_secs_f64() * 1000.0
        );
        for edge in [192, 768] {
            let height = edge;
            let width = edge * 2 / 3;
            let start = Instant::now();
            let mut checksum = 0.0_f64;
            for y in 0..height {
                for x in 0..width {
                    let point = [
                        (x as f32 + 0.5) * 1024.0 / width as f32 - 0.5,
                        (y as f32 + 0.5) * 1536.0 / height as f32 - 0.5,
                    ];
                    let source = black_box(program.inverse_pixel_center(black_box(point)).unwrap());
                    checksum += f64::from(source[0]) + f64::from(source[1]);
                }
            }
            assert!(checksum.is_finite());
            eprintln!("CPU synthetic full inverse: grid={width}x{height} zones=8 elapsed_ms={:.3} checksum={checksum:.4}",
                start.elapsed().as_secs_f64()*1000.0);
        }
    }

    #[test]
    fn constant_and_ramp_f1_f2_are_strict_composition_with_raw_gains() {
        for ramp in [0.0, 0.1] {
            let (mut a, proxy) = fixture(1);
            set_field(
                &mut a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0],
                2.0,
                ramp,
            );
            feedback(&mut a, &proxy, 4.0, 0.2);
            let p = LiquifyParams {
                body_slim: 100.0,
                body_slim_inc: 50.0,
                ..Default::default()
            };
            let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
            let point = [100.0, 100.0];
            let after2 = [112.0, 100.0];
            close(
                program.inverse_pixel_center(point).unwrap(),
                [after2[0] + 2.0 + ramp * after2[0], 100.0],
            );
            assert!(support(&program, "bodySlimInc").applied);
            assert_eq!(
                a.body_shaping_materials[0].feedback_scopes[0]
                    .key
                    .source_rgb_sha256,
                rgb_sha256(&proxy)
            );
            let dense = build_dense_warp_with_report(&a, &p, None, 64).unwrap();
            let (dx, dy) = dense.field.sample_at_source(point[0], point[1]);
            close(
                [point[0] + dx, point[1] + dy],
                program.inverse_pixel_center(point).unwrap(),
            );
        }
    }

    #[test]
    fn people_overlap_add_at_one_point_and_disjoint_people_do_not_dilute() {
        let (mut a, _) = fixture(2);
        set_field(
            &mut a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0],
            2.0,
            0.1,
        );
        set_field(
            &mut a.body_shaping_materials[1].base_fields.as_mut().unwrap()[0],
            5.0,
            0.2,
        );
        let p = LiquifyParams {
            body_slim: 50.0,
            ..Default::default()
        };
        let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
        close(
            program.inverse_pixel_center([100.0, 90.0]).unwrap(),
            [118.5, 90.0],
        );
        drop(program);
        // Keep true crop provenance while translating one person's real bbox out of this ROI.
        a.context.poses[1].bbox = [180.0, 20.0, 255.0, 100.0];
        let inputs = prepare_inputs(
            &vec![0; 256 * 256 * 3],
            256,
            256,
            a.context.poses[1].bbox,
            &a.context.poses[1].keypoints,
        )
        .unwrap();
        let m = &mut a.body_shaping_materials[1];
        m.source_bbox = a.context.poses[1].bbox;
        m.proxy_bbox = m.source_bbox;
        m.base_fields = Some(std::array::from_fn(|code| {
            BodyShapingFlowField::from_planar_output(
                &inputs,
                &[1, 2, 256, 256],
                &vec![5.0; 2 * 256 * 256],
                code as i64,
            )
            .unwrap()
        }));
        let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
        close(
            program.inverse_pixel_center([30.0, 180.0]).unwrap(),
            [32.5, 180.0],
        );
    }

    #[test]
    fn conditions_missing_routes_and_increment_gate_keep_parameters() {
        let (mut a, proxy) = fixture(1);
        for code in 0..3 {
            set_field(
                &mut a.body_shaping_materials[0].base_fields.as_mut().unwrap()[code],
                (code + 1) as f32,
                0.0,
            );
        }
        feedback(&mut a, &proxy, 7.0, 0.0);
        for (pregnant, expected) in [(0.5, 1.0), (0.5001, 3.0)] {
            let p = LiquifyParams {
                body_slim: 100.0,
                pregnant_protect: pregnant,
                ..Default::default()
            };
            close(
                PreparedBodyProgram::prepare(&a, &p, None)
                    .unwrap()
                    .inverse_pixel_center([100.0, 100.0])
                    .unwrap(),
                [100.0 + expected, 100.0],
            );
        }
        for base in [0.0, 80.0, 99.9] {
            let p = LiquifyParams {
                body_slim: base,
                body_slim_inc: 80.0,
                ..Default::default()
            };
            let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
            assert!(!support(&program, "bodySlimInc").applied);
            assert!(support(&program, "bodySlimInc")
                .reason
                .contains("base approximately 100"));
            assert_eq!(support(&program, "bodySlimInc").raw_value, 80.0);
        }
        a.body_shaping_materials[0].feedback_scopes.clear();
        let p = LiquifyParams {
            body_slim: 100.0,
            body_slim_inc: 80.0,
            ..Default::default()
        };
        let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
        close(
            program.inverse_pixel_center([100.0, 100.0]).unwrap(),
            [101.0, 100.0],
        );
        assert_eq!(
            support(&program, "bodySlimInc").status,
            BodySupportStatus::NotApplicable
        );
        drop(program);
        a.body_shaping_materials[0].normal_condition = None;
        let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
        assert!(program.is_identity());
        assert!(support(&program, "bodySlim").reason.contains("route"));
    }

    #[test]
    fn invalid_fields_and_mismatched_common_o1_are_errors() {
        let (mut a, proxy) = fixture(2);
        feedback(&mut a, &proxy, 1.0, 0.0);
        a.body_shaping_materials[1].feedback_scopes[0].stage_rgb_sha256 = "e".repeat(64);
        assert!(PreparedBodyProgram::prepare(&a, &LiquifyParams::default(), None).is_err());
        let (mut a, _) = fixture(1);
        a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0].interleaved_xy[7] = f32::NAN;
        assert!(build_dense_warp_with_report(
            &a,
            &LiquifyParams {
                body_slim: 100.0,
                ..Default::default()
            },
            None,
            64
        )
        .is_err());
        a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0].interleaved_xy[7] = f32::MAX;
        assert!(build_dense_warp_with_report(
            &a,
            &LiquifyParams {
                body_slim: 100.0,
                ..Default::default()
            },
            None,
            64
        )
        .is_err());
    }

    #[test]
    fn zero_ai_is_exact_identity_at_canvas_guards_and_material_forward_is_unclamped() {
        let (mut a, _) = fixture(1);
        let p = LiquifyParams {
            body_slim: 100.0,
            ..Default::default()
        };
        let zero = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
        for boundary in [
            [0.0, 0.0],
            [256.0, 0.0],
            [0.0, 256.0],
            [256.0, 256.0],
            [-8.0, 128.0],
            [264.0, 128.0],
        ] {
            assert_eq!(zero.forward_before_legs(boundary).unwrap(), Some(boundary));
            let center = [boundary[0] - 0.5, boundary[1] - 0.5];
            assert_eq!(zero.inverse_pixel_center(center).unwrap(), center);
        }
        drop(zero);
        set_field(
            &mut a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0],
            6.0,
            0.0,
        );
        let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
        for boundary in [[0.0, 128.0], [-8.0, 128.0], [264.0, 128.0]] {
            let forward = program.forward_before_legs(boundary).unwrap().unwrap();
            close(forward, [boundary[0] - 6.0, boundary[1]]);
            close(
                program
                    .inverse_pixel_center([forward[0] - 0.5, forward[1] - 0.5])
                    .unwrap(),
                [boundary[0] - 0.5, boundary[1] - 0.5],
            );
        }
        close(
            program.inverse_pixel_center([-6.5, 127.5]).unwrap(),
            [-0.5, 127.5],
        );
        assert_eq!(
            program
                .stage1
                .source_address(-6.5, 127.5, 256, 256)
                .unwrap(),
            (0.0, 127.5)
        );
    }

    #[test]
    fn absent_whole_feedback_scope_keeps_f1_but_partial_scope_is_an_error() {
        let (mut a, proxy) = fixture(2);
        for m in &mut a.body_shaping_materials {
            set_field(&mut m.base_fields.as_mut().unwrap()[0], 2.0, 0.0);
        }
        feedback(&mut a, &proxy, 4.0, 0.0);
        for m in &mut a.body_shaping_materials {
            m.feedback_scopes
                .retain(|fb| fb.key.condition_codes == [2, 2]);
        }
        let p = LiquifyParams {
            body_slim: 100.0,
            body_slim_inc: 73.0,
            ..Default::default()
        };
        let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
        close(
            program.inverse_pixel_center([100.0, 100.0]).unwrap(),
            [104.0, 100.0],
        );
        let inc = support(&program, "bodySlimInc");
        assert_eq!(inc.status, BodySupportStatus::NotApplicable);
        assert_eq!(inc.raw_value, 73.0);
        assert!(inc.reason.contains("exact selected scope"));
        drop(program);
        a.body_shaping_materials[1].feedback_scopes.clear();
        assert!(PreparedBodyProgram::prepare(&a, &p, None)
            .err()
            .unwrap()
            .to_string()
            .contains("missing selected person"));
    }

    #[test]
    fn finite_but_invalid_height_numbers_propagate_as_errors() {
        let (mut a, _) = fixture(1);
        a.source_width = 65_535;
        a.source_height = 65_535;
        a.body_shaping_materials.clear();
        a.context.poses[0].keypoints[5] = [1.0, 1.0, 1.0];
        a.context.poses[0].keypoints[6] = [50_000.0, 50_000.0, 1.0];
        let p = LiquifyParams {
            body_height: 73.0,
            ..Default::default()
        };
        let error = build_dense_warp_with_report(&a, &p, None, 64).unwrap_err();
        assert!(format!("{error:#}").contains("squared-sum overflow"));
        assert_eq!(p.body_height, 73.0);
    }

    #[test]
    fn signed_body_is_not_clipped_faded_or_smoothed_and_max_edges_agree() {
        let (mut a, _) = fixture(1);
        set_field(
            &mut a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0],
            80.0,
            0.0,
        );
        for value in [-100.0, 0.0, 100.0] {
            let p = LiquifyParams {
                body_slim: value,
                ..Default::default()
            };
            let live = build_dense_warp_with_report(&a, &p, None, 64).unwrap();
            let settled = build_dense_warp_with_report(&a, &p, None, 768).unwrap();
            assert_eq!(live.field.xy, settled.field.xy);
            for x in [1.0, 100.0, 230.0] {
                let (dx, dy) = live.field.sample_at_source(x, 100.0);
                close([dx, dy], [80.0 * value * 0.01, 0.0]);
            }
        }
    }

    #[test]
    fn legs_use_real_forwarded_pose_parent_zero_and_half_body_never_fake_bands() {
        let (mut a, _) = fixture(1);
        let point = [120.0, 190.0];
        for sign in [-1.0, 1.0] {
            let p = LiquifyParams {
                long_legs: sign * 60.0,
                ..Default::default()
            };
            let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
            assert!(support(&program, "longLegs").applied);
            close(
                program.inverse_pixel_center([100.0, 70.0]).unwrap(),
                [100.0, 70.0],
            );
            assert!((program.inverse_pixel_center(point).unwrap()[1] - point[1]) * sign < 0.0);
        }
        let p = LiquifyParams {
            long_legs_thigh: 100.0,
            long_legs_calf: 80.0,
            ..Default::default()
        };
        let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
        assert!(program.is_identity());
        assert!(support(&program, "longLegsThigh")
            .reason
            .contains("zero parent"));
        drop(program);
        for k in &mut a.context.poses[0].keypoints[13..] {
            k[2] = 0.0;
        }
        let p = LiquifyParams {
            long_legs: 100.0,
            ..Default::default()
        };
        let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
        assert_eq!(
            support(&program, "longLegs").status,
            BodySupportStatus::NotApplicable
        );
        close(program.inverse_pixel_center(point).unwrap(), point);
    }

    #[test]
    fn all_local_targets_and_fixed_guards_forward_before_mesh_then_legs() {
        let (mut a, _) = fixture(1);
        let mut bank = vec![0; 256 * 256 * 68];
        for y in 55..126 {
            for x in 80..177 {
                bank[(y * 256 + x) * 68] = 255;
            }
        }
        a.local_tone_bank = Some(bank);
        let mut labels = vec![0; 256 * 256];
        for y in 108..112 {
            for x in 62..66 {
                labels[y * 256 + x] = 50;
            }
        }
        for y in 100..104 {
            for x in 0..3 {
                labels[y * 256 + x] = 60;
            }
        }
        a.body_shaping_materials[0].local_mask =
            Some(crate::body_shaping_local_v1::LocalBodyShapingMask {
                width: 256,
                height: 256,
                source_width: 256,
                source_height: 256,
                roi_origin: [0.0, 0.0],
                source_from_mask: [1.0, 1.0],
                encoded_labels: labels,
            });
        let zero_params = LiquifyParams {
            body_slim: 100.0,
            slim_waist: 20.0,
            ..Default::default()
        };
        let zero_controls = build_local_controls(&a, &zero_params, None);
        let zero = PreparedBodyProgram::prepare(&a, &zero_params, None).unwrap();
        assert!(support(&zero, "slimWaist").applied);
        for (point, actual) in zero_controls.zones[0]
            .points
            .iter()
            .chain(&zero_controls.zones[0].guards)
            .zip(&zero.locals[0].source)
        {
            assert_eq!(&point.position, actual);
        }
        drop(zero);
        set_field(
            &mut a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0],
            6.0,
            0.0,
        );
        let p = LiquifyParams {
            body_slim: 100.0,
            slim_waist: 20.0,
            long_legs: 50.0,
            ..Default::default()
        };
        let controls = build_local_controls(&a, &p, None);
        assert!(
            !controls.zones.is_empty(),
            "measured whole-person contour must supply local guides"
        );
        let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
        let zone = &controls.zones[0];
        let mesh = &program.locals[0];
        assert!(
            zone.guards.iter().any(|p| p.position[0] == 0.0
                && (100.0..104.0).contains(&p.position[1])
                && !zone.canvas_anchors.contains(&p.position)),
            "edge hand points must remain material guides"
        );
        assert!(
            zone.guards
                .iter()
                .any(|p| (62.0..=66.0).contains(&p.position[0])
                    && (108.0..=112.0).contains(&p.position[1])),
            "real hand guards are present"
        );
        for (i, point) in zone.points.iter().chain(&zone.guards).enumerate() {
            let canvas_anchor =
                i >= zone.points.len() && zone.canvas_anchors.contains(&point.position);
            let shift = if canvas_anchor { 0.0 } else { 6.0 };
            close(
                mesh.source[i],
                [point.position[0] - shift, point.position[1]],
            );
            let expected = point.expected_position(zone.intensity).unwrap();
            close(mesh.target[i], [expected[0] - shift, expected[1]]);
            if point.point_kind == PointKind::Fixed {
                close(mesh.target[i], mesh.source[i]);
            }
        }
        let mut current = a.context.poses.clone();
        for k in &mut current[0].keypoints {
            let q = program
                .forward_before_legs([k[0] + 0.5, k[1] + 0.5])
                .unwrap()
                .unwrap();
            k[0] = q[0];
            k[1] = q[1];
        }
        let direct = prepare_long_legs(&current, &[], &p, None, [256.0, 256.0]).unwrap();
        assert_eq!(
            program.legs.as_ref().unwrap().control_lines(),
            direct.control_lines()
        );
        let q = program.inverse_pixel_center([120.0, 190.0]).unwrap();
        let mut back = direct.inverse_top_left([120.5, 190.5]).unwrap();
        for mesh in program.locals.iter().rev() {
            back = mesh.map(back, true);
        }
        close(q, [back[0] - 0.5 + 6.0, back[1] - 0.5]);
    }

    #[test]
    fn real_height_items_all_directions_match_prepared_adapter_and_missing_items_report() {
        use super::super::body_shaping_height_items::HeightOrientation as O;
        for direction in [O::Right, O::Bottom, O::Left, O::Top] {
            let (mut a, _) = fixture(1);
            a.body_shaping_materials.clear();
            a.source_width = 1000;
            a.source_height = 1000;
            let mut pg = [[0.0; 3]; 17];
            for (i, [y, x]) in [
                (0, [100.0, 500.0]),
                (5, [200.0, 400.0]),
                (6, [200.0, 600.0]),
                (7, [300.0, 350.0]),
                (8, [300.0, 650.0]),
                (9, [400.0, 300.0]),
                (10, [400.0, 700.0]),
                (11, [500.0, 450.0]),
                (12, [500.0, 550.0]),
                (13, [650.0, 450.0]),
                (14, [650.0, 550.0]),
                (15, [850.0, 460.0]),
                (16, [850.0, 560.0]),
            ] {
                pg[i] = [y, x, 1.0];
            }
            let current = pg.map(|[y, x, s]| {
                let [y, x] = match direction {
                    O::Right => [1000.0 - x, y],
                    O::Bottom => [y, x],
                    O::Left => [x, 1000.0 - y],
                    O::Top => [1000.0 - y, 1000.0 - x],
                };
                [x, 1000.0 - y, s]
            });
            a.context.poses[0].keypoints = current.map(|[x, y, s]| [x - 0.5, y - 0.5, s]);
            let p = LiquifyParams {
                body_height: 100.0,
                ..Default::default()
            };
            let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
            assert!(
                support(&program, "bodyHeight").applied,
                "{}",
                support(&program, "bodyHeight").reason
            );
            assert_eq!(program.height.as_ref().unwrap().orientation, direction);
            let mut poses = a.context.poses.clone();
            poses[0].keypoints = current;
            let direct = prepare_height(&poses, 100.0, [1000, 1000]).unwrap();
            for point in [[200.0, 300.0], [500.0, 500.0], [800.0, 800.0]] {
                let expected = direct
                    .inverse_top_left([point[0] + 0.5, point[1] + 0.5])
                    .unwrap();
                close(
                    program.inverse_pixel_center(point).unwrap(),
                    [expected[0] - 0.5, expected[1] - 0.5],
                );
            }
        }
        let (mut a, _) = fixture(1);
        a.context.poses[0].keypoints = [[0.0; 3]; 17];
        let p = LiquifyParams {
            body_height: 100.0,
            ..Default::default()
        };
        let program = PreparedBodyProgram::prepare(&a, &p, None).unwrap();
        assert_eq!(
            support(&program, "bodyHeight").status,
            BodySupportStatus::NotApplicable
        );
        assert_eq!(support(&program, "bodyHeight").raw_value, 100.0);
    }

    #[test]
    fn shoulder_width_full_range_and_extreme_combos_never_flip_or_crash() {
        fn verify_program<'a>(
            a: &'a PhotoAnalysis,
            p: &LiquifyParams,
            label: &str,
        ) -> PreparedBodyProgram<'a> {
            let program = PreparedBodyProgram::prepare(a, p, None)
                .unwrap_or_else(|e| panic!("{label} must succeed without flip error: {e:#}"));
            for (mi, mesh) in program.locals.iter().enumerate() {
                for &[ia, ib, ic] in &mesh.triangles {
                    let s_area = signed_area_f64(
                        [mesh.source[ia][0] as f64, mesh.source[ia][1] as f64],
                        [mesh.source[ib][0] as f64, mesh.source[ib][1] as f64],
                        [mesh.source[ic][0] as f64, mesh.source[ic][1] as f64],
                    );
                    let t_area = signed_area_f64(
                        [mesh.target[ia][0] as f64, mesh.target[ia][1] as f64],
                        [mesh.target[ib][0] as f64, mesh.target[ib][1] as f64],
                        [mesh.target[ic][0] as f64, mesh.target[ic][1] as f64],
                    );
                    assert!(
                        s_area != 0.0 && (t_area / s_area) > 0.04,
                        "{label} mesh {mi} triangle ({ia},{ib},{ic}) flipped or collapsed: s={s_area}, t={t_area}"
                    );
                }
            }
            if p.shoulder_width.abs() > 1e-3 {
                let sw = support(&program, "shoulderWidth");
                assert!(sw.applied, "{label} shoulderWidth must apply cleanly: {}", sw.reason);
                if program.report.is_bounded("shoulderWidth") {
                    assert!(sw.reason.contains("bounded/capped"), "{}", sw.reason);
                }
            }
            program
        }

        // 1. Standard figure across full [-100, +100] sweep including DSC08947 observed +84.
        let (mut base_a, _) = fixture(1);
        let mut base_bank = vec![0u8; 256 * 256 * 68];
        for y in 45..135 {
            for x in 80..177 {
                base_bank[(y * 256 + x) * 68] = 255;
            }
        }
        base_a.local_tone_bank = Some(base_bank);
        for sw in [-100.0, -50.0, 50.0, 84.0, 100.0] {
            let p = LiquifyParams {
                shoulder_width: sw,
                ..Default::default()
            };
            verify_program(&base_a, &p, &format!("base shoulderWidth={sw}"));
        }

        // 2. Narrow torso with tight upper shoulder spacing + asymmetry + bodySlim = 100 + rightShoulder.
        let (mut narrow_a, narrow_proxy) = fixture(1);
        let mut narrow_bank = vec![0u8; 256 * 256 * 68];
        for y in 46..142 {
            for x in 114..143 {
                narrow_bank[(y * 256 + x) * 68] = 255;
            }
        }
        narrow_a.local_tone_bank = Some(narrow_bank);
        narrow_a.context.poses[0].bbox = [110.0, 40.0, 146.0, 224.0];
        narrow_a.context.poses[0].keypoints[0] = [128.0, 50.0, 1.0]; // nose
        narrow_a.context.poses[0].keypoints[5] = [116.0, 62.0, 1.0]; // l_shoulder (raised)
        narrow_a.context.poses[0].keypoints[6] = [140.0, 74.0, 1.0]; // r_shoulder (lower asymmetric)
        narrow_a.context.poses[0].keypoints[7] = [94.0, 86.0, 1.0]; // l_elbow
        narrow_a.context.poses[0].keypoints[8] = [164.0, 96.0, 1.0]; // r_elbow
        narrow_a.context.poses[0].keypoints[9] = [84.0, 114.0, 1.0]; // l_wrist
        narrow_a.context.poses[0].keypoints[10] = [174.0, 122.0, 1.0]; // r_wrist
        narrow_a.context.poses[0].keypoints[11] = [118.0, 132.0, 1.0]; // l_hip
        narrow_a.context.poses[0].keypoints[12] = [138.0, 134.0, 1.0]; // r_hip
        let narrow_pose = &narrow_a.context.poses[0];
        let narrow_inputs = prepare_inputs(
            narrow_proxy.as_raw(),
            256,
            256,
            narrow_pose.bbox,
            &narrow_pose.keypoints,
        )
        .unwrap();
        narrow_a.body_shaping_materials = vec![BodyShapingPersonMaterial {
            pose_index: 0,
            source_bbox: narrow_pose.bbox,
            proxy_bbox: narrow_pose.bbox,
            normal_condition: Some(0),
            base_fields: Some(std::array::from_fn(|code| {
                BodyShapingFlowField::from_planar_output(
                    &narrow_inputs,
                    &[1, 2, 256, 256],
                    &vec![0.0; 2 * 256 * 256],
                    code as i64,
                )
                .unwrap()
            })),
            feedback_scopes: vec![],
            local_mask: None,
        }];
        set_field(
            &mut narrow_a.body_shaping_materials[0].base_fields.as_mut().unwrap()[0],
            -6.4,
            0.05,
        );

        for (sw, rs, slim) in [
            (84.0, 0.0, 100.0),
            (100.0, 100.0, 100.0),
            (100.0, -100.0, 100.0),
            (-100.0, 100.0, 100.0),
            (-100.0, -100.0, 100.0),
        ] {
            let p = LiquifyParams {
                shoulder_width: sw,
                right_shoulder: rs,
                body_slim: slim,
                ..Default::default()
            };
            let program = verify_program(
                &narrow_a,
                &p,
                &format!("narrow asym sw={sw} rs={rs} slim={slim}"),
            );
            let q = program.inverse_pixel_center([128.0, 80.0]).unwrap();
            assert!(q[0].is_finite() && q[1].is_finite());
        }
    }

    fn signed_area_f64(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    }
}
