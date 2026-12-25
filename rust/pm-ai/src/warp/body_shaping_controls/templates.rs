//! Intensity-independent per-feature control-point template builder.

use super::geom::{contains, in_canvas, MAX_OWNERS};
use super::guards::{hand_guards, protection};
use super::head_neck::head_neck_points;
use super::materials::Materials;
use super::torso_limbs::{limb_points, torso_points};
use super::{ControlOwner, FeatureKey};
use crate::analyzer::PhotoAnalysis;
use crate::warp::body_shaping_mesh::{MeshPoint, PointKind};

const MAX_SOURCE_SIDE: u32 = 16_777_216;

#[derive(Clone)]
pub(super) struct CachedOwnerZone {
    pub(super) owner: ControlOwner,
    pub(super) points: Vec<MeshPoint>,
    pub(super) guards: Vec<MeshPoint>,
    pub(super) canvas_anchors: Vec<[f32; 2]>,
}

#[derive(Clone)]
pub(super) struct CachedFeatureTemplate {
    pub(super) feature_key: FeatureKey,
    pub(super) applicable: bool,
    pub(super) reason: &'static str,
    pub(super) zones: Vec<CachedOwnerZone>,
}

pub(super) fn canvas_and_selection_valid(
    a: &PhotoAnalysis,
    active_face: Option<usize>,
) -> (bool, bool) {
    let valid_canvas = a.source_width > 1
        && a.source_height > 1
        && a.source_width <= MAX_SOURCE_SIDE
        && a.source_height <= MAX_SOURCE_SIDE;
    let selection_valid = active_face.is_none_or(|i| i < a.context.faces.len())
        && a.context.faces.len() <= MAX_OWNERS
        && a.context.poses.len() <= MAX_OWNERS;
    (valid_canvas, selection_valid)
}

pub(super) fn build_local_control_templates(
    a: &PhotoAnalysis,
    active_face: Option<usize>,
) -> Vec<CachedFeatureTemplate> {
    let m = Materials::new(a);
    let (valid_canvas, selection_valid) = canvas_and_selection_valid(a, active_face);
    let mut owners = Vec::new();
    if selection_valid {
        for (i, pose) in a.context.poses.iter().enumerate() {
            if active_face.is_none_or(|fi| pose.face_index == Some(fi)) {
                owners.push(ControlOwner {
                    pose_index: Some(i),
                    face_index: pose.face_index,
                });
            }
        }
        for fi in 0..a.context.faces.len() {
            if active_face.is_none_or(|i| i == fi)
                && !owners.iter().any(|o| o.face_index == Some(fi))
            {
                owners.push(ControlOwner {
                    pose_index: None,
                    face_index: Some(fi),
                });
            }
        }
    }
    let hands: Vec<_> = m
        .masks
        .iter()
        .flatten()
        .flat_map(|mask| hand_guards(mask))
        .collect();
    let allowed = valid_canvas && selection_valid;
    let mut templates = Vec::with_capacity(FeatureKey::ALL.len());
    for feature in FeatureKey::ALL {
        if feature == FeatureKey::SlimNeck || feature.uses_analytic_kernel() {
            let (applicable, reason) = if feature == FeatureKey::SlimNeck {
                let (_, ok, why) =
                    crate::warp::neck_anchors::estimate_all_selected_necks(a, active_face);
                (ok, why)
            } else {
                (true, "handled by analytic body kernel stage")
            };
            templates.push(CachedFeatureTemplate {
                feature_key: feature,
                applicable,
                reason,
                zones: Vec::new(),
            });
            continue;
        }
        let mut reason = if !valid_canvas {
            "invalid source dimensions"
        } else if !selection_valid {
            "invalid active face or excessive owner count"
        } else if owners.is_empty() {
            "no selected face or pose material"
        } else {
            "no applicable selected owner"
        };
        let mut successes = 0;
        let mut failures = 0;
        let mut zones = Vec::new();
        let is_neck_mesh = matches!(feature, FeatureKey::NeckLen | FeatureKey::SwanNeck);
        let check_back = feature.supports_negative();
        if allowed {
            for &owner in &owners {
                if is_neck_mesh
                    && owner.face_index.is_some()
                    && zones
                        .iter()
                        .any(|z: &CachedOwnerZone| z.owner.face_index == owner.face_index)
                {
                    continue;
                }
                let built = match feature {
                    FeatureKey::LittleHead
                    | FeatureKey::NeckLen
                    | FeatureKey::SlimNeck
                    | FeatureKey::SwanNeck => head_neck_points(&m, owner, feature),
                    FeatureKey::SlimArm | FeatureKey::Thigh | FeatureKey::Calf => {
                        limb_points(&m, owner, feature)
                    }
                    _ => torso_points(&m, owner, feature),
                };
                match built {
                    Err(why) => {
                        reason = why;
                        failures += 1;
                    }
                    Ok(mut points) => {
                        let head = matches!(feature, FeatureKey::LittleHead | FeatureKey::NeckLen);
                        let allow_hand_overlap = matches!(feature, FeatureKey::LittleHead | FeatureKey::NeckLen);
                        points.retain(|pt| {
                            in_canvas(pt.position, m.dims)
                                && (pt.point_kind == PointKind::Fixed || {
                                    let probe_ok = |q| {
                                        (allow_hand_overlap || !m.hand(q))
                                            && (head
                                                || if is_neck_mesh {
                                                    !m.protected_face_core(q)
                                                } else {
                                                    !m.protected_head(q)
                                                })
                                            && !a.context.faces.iter().enumerate().any(|(i, f)| {
                                                Some(i) != owner.face_index && contains(f.bbox, q)
                                            })
                                            && (is_neck_mesh
                                                || !m
                                                    .owner(q)
                                                    .is_some_and(|i| Some(i) != owner.pose_index))
                                    };
                                    probe_ok(pt.position)
                                        && probe_ok(pt.move_to)
                                        && (!check_back || probe_ok(pt.move_back))
                                })
                        });
                        if !points.iter().any(|pt| pt.point_kind == PointKind::Variable) {
                            reason = "all variable guides intersect protected material";
                            failures += 1;
                            continue;
                        }
                        if points.iter().any(|pt| pt.validate().is_err()) {
                            reason = "non-finite generated geometry";
                            failures += 1;
                            continue;
                        }
                        let (guards, canvas_anchors) =
                            protection(&m, owner, feature, &points, &hands, active_face);
                        // Fixed points have final precedence in the recovered integer-key map.
                        points.retain(|pt| {
                            pt.point_kind == PointKind::Fixed
                                || !guards.iter().any(|g| {
                                    g.position[0] as i32 == pt.position[0] as i32
                                        && g.position[1] as i32 == pt.position[1] as i32
                                })
                        });
                        if !points.iter().any(|pt| pt.point_kind == PointKind::Variable) {
                            failures += 1;
                            reason = "all guides collide with fixed protection";
                            continue;
                        }
                        successes += 1;
                        zones.push(CachedOwnerZone {
                            owner,
                            points,
                            guards,
                            canvas_anchors,
                        });
                    }
                }
            }
        }
        if successes > 0 {
            reason = if failures > 0 {
                "available on some selected owners; unsupported owners skipped"
            } else {
                "available from measured mask/landmark guides"
            };
        }
        templates.push(CachedFeatureTemplate {
            feature_key: feature,
            applicable: successes > 0,
            reason,
            zones,
        });
    }
    templates
}
