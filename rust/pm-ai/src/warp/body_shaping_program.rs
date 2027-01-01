//! Shared body program: F1 -> real scoped F2 -> ordered local meshes -> legs -> height.
//!
//! Geometry uses top-left boundary pixels. AI fields alone use center indices.
//! Feedback is analysis-owned bilinear-rgb8-v1 RGB, not the original 13-fetch
//! filter. The engine reconstructs the final composed dense backmap once.

mod local_mesh;

use super::{
    body_local_kernels::{BodyProtectMasks, PreparedAnalyticBody},
    body_shaping_controls::{build_local_controls, FeatureKey},
    body_shaping_height_items::{
        prepare_height, HeightPrepareErrorKind, OrientedHeightStatus, PreparedOrientedHeight,
    },
    body_shaping_legs::{
        measure_sole, prepare_long_legs_with_soles, LegDisposition, PreparedLegWarp,
    },
    dense,
    neck_local_warp::PreparedNeckLocalWarp,
    LiquifyParams,
};
use crate::{
    analyzer::PhotoAnalysis,
    body_shaping_materials::validate_materials,
    body_shaping_scene::{RawBodyScene, SceneDisplacementLattice, SceneKey, RGB_RECONSTRUCTION_VERSION},
    body_shaping_v1::BodyShapingFlowField,
    pose::PoseInstance,
    Face,
};
use anyhow::{ensure, Context, Result};
use local_mesh::LocalMesh;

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

pub struct PreparedBodyProgram<'a> {
    stage1: RawBodyScene<'a>,
    stage2: RawBodyScene<'a>,
    locals: Vec<LocalMesh>,
    boundary: Option<std::sync::Arc<BodyProtectMasks>>,
    torso: bool,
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

fn scene_forward(scene: &RawBodyScene<'_>, source: Point) -> Result<Option<Point>> {
    scene.forward(source)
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
                    (Some(code), Some(fields)) => first.push((i, &fields[code as usize], p.body_slim)),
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
        let has_active_ai = first.iter().any(|&(_, _, v)| v != 0.0)
            || second.iter().any(|&(_, _, v)| v != 0.0);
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
                RawBodyScene::new(if stage2_lattice.is_some() { second_raw } else { Vec::new() })?,
                stage2_lattice,
            )?,
            locals: Vec::new(),
            boundary: None,
            torso: false,
            analytic: None,
            neck_warp: None,
            legs: None,
            height: None,
            report: BodySupportReport::default(),
        };
        let has_ai_stages = (base_available && p.body_slim != 0.0) || second_available;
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
        let mut slim_neck_report_idx: Option<(usize, f32)> = None;
        let mut analytic_slots: Vec<(FeatureKey, usize)> = Vec::new();
        for support in controls.support {
            if support.feature_key == FeatureKey::SlimNeck {
                let idx = program.report.features.len();
                program.report.add(
                    support.feature_key.as_str(),
                    support.requested_value,
                    false,
                    support.applicable,
                    support.reason,
                );
                slim_neck_report_idx = Some((idx, support.requested_value));
                continue;
            }
            if support.feature_key.uses_analytic_kernel() {
                let idx = program.report.features.len();
                program.report.add(
                    support.feature_key.as_str(),
                    support.requested_value,
                    false,
                    false,
                    support.reason,
                );
                analytic_slots.push((support.feature_key, idx));
                continue;
            }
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
        // Prepare all analytic & structured-mesh local body stages cleanly over AI + NeckLen.
        let (analytic_body, analytic_outcomes) =
            PreparedAnalyticBody::prepare(a, p, active_face, |pt| {
                Ok(program
                    .forward_before_legs([pt[0] + 0.5, pt[1] + 0.5])?
                    .map(|q| [q[0] - 0.5, q[1] - 0.5]))
            })?;
        for outcome in analytic_outcomes {
            if let Some(&(_, slot_idx)) = analytic_slots
                .iter()
                .find(|&&(k, _)| k == outcome.feature_key)
            {
                let entry = &mut program.report.features[slot_idx];
                entry.applied = outcome.applied;
                entry.status = if outcome.raw_value == 0.0 {
                    BodySupportStatus::Inactive
                } else if outcome.applied {
                    BodySupportStatus::Applied
                } else if outcome.available {
                    BodySupportStatus::Inactive
                } else {
                    BodySupportStatus::NotApplicable
                };
                entry.reason = outcome.reason.to_owned();
            }
        }
        if !analytic_body.is_empty() {
            program.analytic = Some(analytic_body);
        }
        if let Some((slot_idx, raw_slim_neck)) = slim_neck_report_idx {
            let has_upstream =
                has_ai_stages || !program.locals.is_empty() || program.analytic.is_some();
            let outcome = PreparedNeckLocalWarp::prepare(
                a,
                raw_slim_neck,
                active_face,
                has_upstream,
                |pt| {
                    Ok(program
                        .forward_before_legs([pt[0] + 0.5, pt[1] + 0.5])?
                        .map(|q| [q[0] - 0.5, q[1] - 0.5]))
                },
            )?;
            program.neck_warp = outcome.warp;
            let entry = &mut program.report.features[slot_idx];
            entry.applied = outcome.applied;
            entry.status = if raw_slim_neck == 0.0 {
                BodySupportStatus::Inactive
            } else if outcome.applied {
                BodySupportStatus::Applied
            } else if outcome.available {
                BodySupportStatus::Inactive
            } else {
                BodySupportStatus::NotApplicable
            };
            entry.reason = outcome.reason;
        }
        if program.analytic.is_some() || !program.locals.is_empty() || program.neck_warp.is_some() {
            program.boundary = Some(BodyProtectMasks::cached(a, p.body_bg_protect > 0.5));
            program.torso = ["waistLen","upperBodyLen"].iter()
                .any(|name| program.report.feature(name).is_some_and(|s|s.applied));
        }
        if p.long_legs != 0.0 || p.body_height != 0.0 {
            let mut poses = a.context.poses.clone();
            let mut sole_points: Vec<Option<[f32; 2]>> = Vec::with_capacity(poses.len());
            let bank = a.bank();
            for (pose_idx, pose) in poses.iter_mut().enumerate() {
                let raw_sole = bank.and_then(|bank| {
                    measure_sole(
                        pose,
                        bank,
                        Some(a.owner_for_pose(pose_idx)?),
                        [a.proxy_width, a.proxy_height],
                        [a.source_width, a.source_height],
                    )
                });
                let forwarded_sole = match raw_sole {
                    Some(sp) => program.forward_before_legs(sp)?,
                    None => None,
                };
                sole_points.push(forwarded_sole);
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
                let [bx0, by0, bx1, by1] = pose.bbox;
                let full_box = bx0 <= 0.5
                    && by0 <= 0.5
                    && bx1 >= a.source_width as f32 - 0.5
                    && by1 >= a.source_height as f32 - 0.5;
                if !full_box
                    && pose.bbox.iter().all(|v| v.is_finite())
                    && bx0 <= bx1
                    && by0 <= by1
                {
                    let mut corners = Vec::with_capacity(4);
                    for corner in [[bx0, by0], [bx1, by0], [bx0, by1], [bx1, by1]] {
                        if let Some(q) =
                            program.forward_before_legs([corner[0] + 0.5, corner[1] + 0.5])?
                        {
                            corners.push(q);
                        }
                    }
                    if corners.len() == 4 {
                        pose.bbox = [
                            corners.iter().map(|c| c[0]).fold(f32::INFINITY, f32::min),
                            corners.iter().map(|c| c[1]).fold(f32::INFINITY, f32::min),
                            corners.iter().map(|c| c[0]).fold(f32::NEG_INFINITY, f32::max),
                            corners.iter().map(|c| c[1]).fold(f32::NEG_INFINITY, f32::max),
                        ];
                    }
                }
            }
            let mut faces = a.context.faces.clone();
            let mut faces_reliable = true;
            for face in &mut faces {
                faces_reliable &= forward_face(face, |q| program.forward_before_legs(q))?;
            }
            if faces_reliable {
                let legs = prepare_long_legs_with_soles(
                    &poses,
                    &faces,
                    p,
                    active_face,
                    [a.source_width as f32, a.source_height as f32],
                    &sole_points,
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
        if let Some(analytic) = &self.analytic {
            let fwd = analytic.forward_pixel_center([p[0] - 0.5, p[1] - 0.5]);
            p = [fwd[0] + 0.5, fwd[1] + 0.5];
        }
        if let Some(neck) = &self.neck_warp {
            let Some(fwd) = neck.forward_pixel_center([p[0] - 0.5, p[1] - 0.5]) else {
                return Ok(None);
            };
            p = [fwd[0] + 0.5, fwd[1] + 0.5];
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
        let local_input=[p[0]-0.5,p[1]-0.5];
        if let Some(neck) = &self.neck_warp {
            let inv = neck.inverse_pixel_center([p[0] - 0.5, p[1] - 0.5]);
            p = [inv[0] + 0.5, inv[1] + 0.5];
        }
        if let Some(analytic) = &self.analytic {
            let inv = analytic.inverse_pixel_center([p[0] - 0.5, p[1] - 0.5]);
            p = [inv[0] + 0.5, inv[1] + 0.5];
        }
        for mesh in self.locals.iter().rev() {
            p = mesh.map(p, true);
        }
        p = [p[0] - 0.5, p[1] - 0.5];
        if let Some(boundary)=&self.boundary {
            p=boundary.constrain_local(local_input,p,self.torso);
        }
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
    pub(super) fn has_local_boundary(&self) -> bool {self.boundary.is_some()}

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
mod tests;
