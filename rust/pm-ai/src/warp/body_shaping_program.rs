//! Body geometry in execution order: selected AI fields, local meshes,
//! analytic controls, neck, leg length and height.
//!
//! A pixel center has index (0, 0) at the first pixel. Its position measured
//! from the top-left canvas boundary is (0.5, 0.5). Scenes and analytic kernels
//! use center indices. Meshes, sole measurements, legs and height use boundaries.

mod local;
mod local_mesh;
mod proportions;

use super::{
    body_local_kernels::{BodyProtectMasks, PreparedAnalyticBody},
    body_shaping_height_items::{prepare_height, PreparedOrientedHeight},
    body_shaping_legs::PreparedLegWarp,
    dense,
    neck_local_warp::PreparedNeckLocalWarp,
    LiquifyParams,
};
use crate::{
    analyzer::PhotoAnalysis,
    body_shaping_materials::validate_materials,
    body_shaping_scene::{
        RawBodyScene, SceneDisplacementLattice, SceneKey, RGB_RECONSTRUCTION_VERSION,
    },
    body_shaping_v1::BodyShapingFlowField,
    pose::PoseInstance,
};
use anyhow::{ensure, Context, Result};
use local_mesh::LocalMesh;
use pm_render_contract::geometry::SubjectSampling;
use std::sync::Arc;

type Point = [f32; 2];

#[inline]
fn center_to_boundary([x, y]: Point) -> Point {
    [x + 0.5, y + 0.5]
}

#[inline]
fn boundary_to_center([x, y]: Point) -> Point {
    [x - 0.5, y - 0.5]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BodySupportStatus {
    Inactive,
    Applied,
    NotApplicable,
}

impl BodySupportStatus {
    fn resolve(raw: f32, applied: bool, available: bool) -> Self {
        if raw == 0.0 {
            Self::Inactive
        } else if applied {
            Self::Applied
        } else if available {
            Self::Inactive
        } else {
            Self::NotApplicable
        }
    }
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
            status: BodySupportStatus::resolve(raw, applied, available),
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

pub struct PreparedBodyProgram<'a> {
    stage1: RawBodyScene<'a>,
    stage2: RawBodyScene<'a>,
    locals: Vec<LocalMesh>,
    boundary: Option<Arc<BodyProtectMasks>>,
    analytic: Option<PreparedAnalyticBody>,
    neck_warp: Option<PreparedNeckLocalWarp>,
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

fn with_stage_lattice<'a>(
    scene: RawBodyScene<'a>,
    lattice: Option<SceneDisplacementLattice>,
) -> Result<RawBodyScene<'a>> {
    match lattice {
        Some(lattice) => scene.with_lattice(lattice),
        None => Ok(scene),
    }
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
        let selected = if selection_valid {
            indices.as_slice()
        } else {
            &[]
        };
        let mut program = Self::prepare_scenes(a, p, selected)?;
        program.prepare_locals(a, p, active_face)?;
        program.prepare_proportions(a, p, active_face, selected)?;
        Ok(program)
    }

    fn prepare_scenes(a: &'a PhotoAnalysis, p: &LiquifyParams, indices: &[usize]) -> Result<Self> {
        let materials = &a.body_shaping_materials;
        let pregnant = p.pregnant_protect > 0.5;
        let mut first = Vec::new();
        let mut base_reason = "raw fields added at the same output point; gain = rawvalue*.01";
        let mut base_available = !indices.is_empty() && !materials.is_empty();
        if !base_available {
            base_reason = "no selected pose/new-model materials";
        }
        if base_available {
            for &i in indices {
                let m = &materials[i];
                let code = if pregnant {
                    Some(2)
                } else {
                    m.normal_condition
                };
                match (code, &m.base_fields) {
                    (Some(code), Some(fields)) => {
                        first.push((i, &fields[code as usize], p.body_slim))
                    }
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
                let key = SceneKey::for_materials(indices.to_vec(), materials, pregnant, hash)?
                    .context("body feedback ordinary route unavailable")?;
                let mut common_o1 = None;
                second_available = true;
                for &i in indices {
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
                    second.push((i, &fb.field, p.body_slim_inc));
                }
                if second_available {
                    second_reason = RGB_RECONSTRUCTION_VERSION;
                }
            }
        }
        if !second_available {
            second.clear();
        }
        let first_raw: Vec<_> = first.iter().map(|&(_, f, v)| (f, v)).collect();
        let second_raw: Vec<_> = second.iter().map(|&(_, f, v)| (f, v)).collect();
        validate_scene_bound(&first_raw)?;
        validate_scene_bound(&second_raw)?;
        // Per-stage AI body-reshape post-processing (head/hand protection, neighbor isolation,
        // overlap remap, frame feather, displacement cap, and Jacobian guard) on one canonical lattice.
        let has_active_ai =
            first.iter().any(|&(_, _, v)| v != 0.0) || second.iter().any(|&(_, _, v)| v != 0.0);
        let (stage1_lattice, stage2_lattice) = if has_active_ai {
            let bg_protect = p.body_bg_protect > 0.5;
            let fluency_smooth = if pregnant {
                0.0
            } else {
                (p.body_fluency / 100.0).clamp(0.0, 1.0)
            };
            let field_context =
                dense::BodyFieldContext::new_with_fluency(a, bg_protect, fluency_smooth);
            let s1 = dense::build_stage_lattice(&first, &field_context, dense::BodyStage::First)?;
            let s2 = dense::build_stage_lattice(
                &second,
                &field_context,
                dense::BodyStage::Second(s1.as_ref()),
            )?;
            // When Stage 2 is active, `s2` is already the jointly fold-guarded composition
            // `d(p) = d2(p) + s1(p + d2(p))`, so store it as the single canonical AI stage.
            match (s1, s2) {
                (Some(_), Some(composed)) => (Some(composed), None),
                (s1, s2) => (s1, s2),
            }
        } else {
            (None, None)
        };
        let mut program = Self {
            stage1: with_stage_lattice(RawBodyScene::new(first_raw)?, stage1_lattice)?,
            stage2: with_stage_lattice(
                RawBodyScene::new(if stage2_lattice.is_some() {
                    second_raw
                } else {
                    Vec::new()
                })?,
                stage2_lattice,
            )?,
            locals: Vec::new(),
            boundary: None,
            analytic: None,
            neck_warp: None,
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
        Ok(program)
    }

    /// Material guides follow the prepared upstream geometry. Background
    /// protection is a sampling constraint and must not move these guides.
    fn forward_before_legs(&self, boundary: Point) -> Result<Option<Point>> {
        let Some(center) = self.stage1.forward(boundary_to_center(boundary))? else {
            return Ok(None);
        };
        let Some(center) = self.stage2.forward(center)? else {
            return Ok(None);
        };
        let mut p = center_to_boundary(center);
        for mesh in &self.locals {
            p = mesh.map(p, false);
        }
        if let Some(analytic) = &self.analytic {
            p = center_to_boundary(analytic.forward_pixel_center(boundary_to_center(p)));
        }
        if let Some(neck) = &self.neck_warp {
            let Some(mapped) = neck.forward_pixel_center(boundary_to_center(p)) else {
                return Ok(None);
            };
            p = center_to_boundary(mapped);
        }
        ensure!(
            p.iter().all(|v| v.is_finite()),
            "body forward geometry is not finite"
        );
        Ok(Some(p))
    }

    fn forward_center(&self, point: Point) -> Result<Option<Point>> {
        Ok(self
            .forward_before_legs(center_to_boundary(point))?
            .map(boundary_to_center))
    }

    /// Backmap a destination center into the source. Preserve each half-pixel
    /// transition at stage boundaries, including between consecutive kernels.
    pub fn inverse_pixel_center(&self, point: Point) -> Result<Point> {
        Ok(self.inverse_with_sampling(point)?.0)
    }

    pub(super) fn needs_subject_regions(&self) -> bool {
        self.analytic.as_ref().is_some_and(PreparedAnalyticBody::needs_subject_regions)
    }

    pub(super) fn inverse_with_sampling(&self, point: Point) -> Result<(Point, SubjectSampling)> {
        ensure!(
            point.iter().all(|v| v.is_finite()),
            "body query must be finite"
        );
        let mut p = center_to_boundary(point);
        if let Some(height) = &self.height {
            p = height.inverse_top_left(p).unwrap_or(p);
        }
        if let Some(legs) = &self.legs {
            p = legs.inverse_top_left(p).unwrap_or(p);
        }
        let local_input = boundary_to_center(p);
        if let Some(neck) = &self.neck_warp {
            p = center_to_boundary(neck.inverse_pixel_center(local_input));
        }
        let mut sampling = SubjectSampling::Mapped;
        let mut moves_torso = false;
        if let Some(analytic) = &self.analytic {
            let (source, policy, torso) = analytic.inverse_with_sampling(boundary_to_center(p));
            p = center_to_boundary(source);
            sampling = policy;
            moves_torso = torso;
        }
        for mesh in self.locals.iter().rev() {
            p = mesh.map(p, true);
        }
        p = boundary_to_center(p);
        if let Some(boundary) = &self.boundary {
            p = boundary.constrain_local(local_input, p, moves_torso);
            if p == local_input || !boundary.bg_protect_enabled() {
                sampling = SubjectSampling::Mapped;
            }
        }
        for scene in [&self.stage2, &self.stage1] {
            let (dx, dy) = scene.sample_raw_sum(p[0], p[1])?;
            p = [p[0] + dx, p[1] + dy];
        }
        ensure!(
            p.iter().all(|v| v.is_finite()),
            "body backmap is not finite"
        );
        Ok((p, sampling))
    }

    pub(super) fn has_local_boundary(&self) -> bool {
        self.boundary.is_some()
    }

    pub fn is_identity(&self) -> bool {
        !self.report.features.iter().any(|s| s.applied)
    }
}

#[cfg(test)]
mod tests;
