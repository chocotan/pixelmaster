//! Modular analytic + structured-mesh local body reshaping engine.
//!
//! Replaces brittle Delaunay hard-pin hacks with clean, fold-free reference kernels:
//! - 197-vertex 3-ring structured head scaling (`little_head`)
//! - Smooth meshless raised-cosine warps (`swan_neck`, `right_shoulder`, `shoulder_width`,
//!   `slim_arm`, `slim_waist`, unified `thigh` + `calf`, `body_fluency`)
//! - Two-round self-refresh cosine rounding (`hips`)
//! - Dual-center spherical radial scale (`chest_enlarge`)
//! - 30-stroke sequential upward bust lift (`chest_lift`)
//! - Coherent upward torso + head stretch (`waist_len`, `upper_body_len`)
//! - Shared soft face, hand, arm, and foreground-halo background protection (`body_bg_protect`)

mod builders;
mod head_mesh;
mod kernels;
mod masks;

use std::sync::Arc;

use anyhow::Result;

use builders::{
    build_body_fluency, build_chest_enlarge, build_chest_lift, build_hips, build_right_shoulder,
    build_shoulder_width, build_slim_arm, build_slim_legs, build_slim_waist, build_swan_neck,
    build_vertical_torso, SceneContext,
};
use head_mesh::StructuredHeadPass;
use kernels::AnalyticOp;
use masks::BodyProtectMasks;

use super::body_shaping_controls::FeatureKey;
use super::LiquifyParams;
use crate::analyzer::PhotoAnalysis;

#[derive(Debug, Clone)]
pub(crate) struct AnalyticFeatureOutcome {
    pub(crate) feature_key: FeatureKey,
    pub(crate) raw_value: f32,
    pub(crate) applied: bool,
    pub(crate) available: bool,
    pub(crate) reason: &'static str,
}

enum AnalyticStage {
    Head(StructuredHeadPass),
    Op(AnalyticOp),
}

pub(crate) struct PreparedAnalyticBody {
    sw: f32,
    sh: f32,
    masks: Arc<BodyProtectMasks>,
    stages: Vec<AnalyticStage>,
}

impl PreparedAnalyticBody {
    /// Prepare all analytic & structured-mesh local body stages in canonical anatomical order:
    /// `little_head -> swan_neck -> right_shoulder -> shoulder_width -> slim_arm -> slim_waist
    /// -> slim_legs (thigh + calf) -> chest_enlarge -> hips -> chest_lift -> body_fluency
    /// -> waist_len -> upper_body_len`.
    pub(crate) fn prepare(
        analysis: &PhotoAnalysis,
        p: &LiquifyParams,
        active_face: Option<usize>,
        mut upstream_forward: impl FnMut([f32; 2]) -> Result<Option<[f32; 2]>>,
    ) -> Result<(Self, Vec<AnalyticFeatureOutcome>)> {
        let sw = analysis.source_width.max(1) as f32;
        let sh = analysis.source_height.max(1) as f32;
        let bg_protect = p.body_bg_protect > 0.5;
        let pregnant = p.pregnant_protect > 0.5;
        let masks = BodyProtectMasks::cached(analysis, bg_protect);

        let mut stages: Vec<AnalyticStage> = Vec::new();
        let mut outcomes: Vec<AnalyticFeatureOutcome> = Vec::with_capacity(14);

        let selection_valid = active_face.is_none_or(|i| i < analysis.context.faces.len());
        if !selection_valid {
            for key in [
                FeatureKey::LittleHead,
                FeatureKey::SwanNeck,
                FeatureKey::RightShoulder,
                FeatureKey::ShoulderWidth,
                FeatureKey::SlimArm,
                FeatureKey::SlimWaist,
                FeatureKey::Thigh,
                FeatureKey::Calf,
                FeatureKey::ChestEnlarge,
                FeatureKey::Hips,
                FeatureKey::ChestLift,
                FeatureKey::BodyFluency,
                FeatureKey::WaistLen,
                FeatureKey::UpperBodyLen,
            ] {
                outcomes.push(AnalyticFeatureOutcome {
                    feature_key: key,
                    raw_value: raw_param(key, p),
                    applied: false,
                    available: false,
                    reason: "invalid active face selection",
                });
            }
            return Ok((
                Self {
                    sw,
                    sh,
                    masks,
                    stages,
                },
                outcomes,
            ));
        }

        // 1. `little_head`: 197-vertex 3-ring structured head mesh on 194-pt landmarks.
        let (head_pass, head_avail, head_reason) = StructuredHeadPass::build(
            analysis,
            p.little_head,
            active_face,
            &masks,
            &mut upstream_forward,
        )?;
        let head_applied = head_pass.is_some();
        if let Some(hp) = head_pass {
            stages.push(AnalyticStage::Head(hp));
        }
        outcomes.push(AnalyticFeatureOutcome {
            feature_key: FeatureKey::LittleHead,
            raw_value: p.little_head,
            applied: head_applied,
            available: head_avail,
            reason: head_reason,
        });

        // Build forwarded scene context once for body-pose / mask controls.
        let scene = SceneContext::build(analysis, active_face, |pt| {
            let Some(mut cur) = upstream_forward(pt)? else {
                return Ok(None);
            };
            for st in &stages {
                cur = stage_forward(st, cur, sw, sh, &masks);
            }
            Ok(Some(cur))
        })?;

        // 2. `swan_neck`
        let (swan_op, swan_avail, swan_reason) =
            build_swan_neck(&scene, p.swan_neck, active_face, |pt| {
                let Some(mut cur) = upstream_forward(pt)? else {
                    return Ok(None);
                };
                for st in &stages {
                    cur = stage_forward(st, cur, sw, sh, &masks);
                }
                Ok(Some(cur))
            })?;
        let swan_applied = swan_op.is_some();
        if let Some(mut op) = swan_op {
            op.prepare_substeps(sw, sh, &masks);
            stages.push(AnalyticStage::Op(op));
        }
        outcomes.push(AnalyticFeatureOutcome {
            feature_key: FeatureKey::SwanNeck,
            raw_value: p.swan_neck,
            applied: swan_applied,
            available: swan_avail,
            reason: swan_reason,
        });

        // 3. `right_shoulder`
        let (rs_op, rs_avail, rs_reason) = build_right_shoulder(&scene, p.right_shoulder);
        let rs_applied = rs_op.is_some();
        if let Some(mut op) = rs_op {
            op.prepare_substeps(sw, sh, &masks);
            stages.push(AnalyticStage::Op(op));
        }
        outcomes.push(AnalyticFeatureOutcome {
            feature_key: FeatureKey::RightShoulder,
            raw_value: p.right_shoulder,
            applied: rs_applied,
            available: rs_avail,
            reason: rs_reason,
        });

        // 4. `shoulder_width`
        let (sw_op, sw_avail, sw_reason) = build_shoulder_width(&scene, p.shoulder_width);
        let sw_applied = sw_op.is_some();
        if let Some(mut op) = sw_op {
            op.prepare_substeps(sw, sh, &masks);
            stages.push(AnalyticStage::Op(op));
        }
        outcomes.push(AnalyticFeatureOutcome {
            feature_key: FeatureKey::ShoulderWidth,
            raw_value: p.shoulder_width,
            applied: sw_applied,
            available: sw_avail,
            reason: sw_reason,
        });

        // 5. `slim_arm`
        let (arm_op, arm_avail, arm_reason) = build_slim_arm(&scene, p.slim_arm);
        let arm_applied = arm_op.is_some();
        if let Some(mut op) = arm_op {
            op.prepare_substeps(sw, sh, &masks);
            stages.push(AnalyticStage::Op(op));
        }
        outcomes.push(AnalyticFeatureOutcome {
            feature_key: FeatureKey::SlimArm,
            raw_value: p.slim_arm,
            applied: arm_applied,
            available: arm_avail,
            reason: arm_reason,
        });

        // 6. `slim_waist` (disabled under `pregnant_protect`)
        if pregnant {
            outcomes.push(AnalyticFeatureOutcome {
                feature_key: FeatureKey::SlimWaist,
                raw_value: p.slim_waist,
                applied: false,
                available: false,
                reason: "disabled by requested pregnant protection",
            });
        } else {
            let (waist_op, waist_avail, waist_reason) = build_slim_waist(&scene, p.slim_waist);
            let waist_applied = waist_op.is_some();
            if let Some(mut op) = waist_op {
                op.prepare_substeps(sw, sh, &masks);
                stages.push(AnalyticStage::Op(op));
            }
            outcomes.push(AnalyticFeatureOutcome {
                feature_key: FeatureKey::SlimWaist,
                raw_value: p.slim_waist,
                applied: waist_applied,
                available: waist_avail,
                reason: waist_reason,
            });
        }

        // 7. Unified `thigh` + `calf` (with shared knee transition `(T + C) / 2`)
        let (legs_op, thigh_avail, calf_avail, thigh_reason, calf_reason) =
            build_slim_legs(&scene, p.thigh, p.calf);
        let legs_has_op = legs_op.is_some();
        if let Some(mut op) = legs_op {
            op.prepare_substeps(sw, sh, &masks);
            stages.push(AnalyticStage::Op(op));
        }
        outcomes.push(AnalyticFeatureOutcome {
            feature_key: FeatureKey::Thigh,
            raw_value: p.thigh,
            applied: legs_has_op && p.thigh.abs() > 1e-4 && thigh_avail,
            available: thigh_avail,
            reason: thigh_reason,
        });
        outcomes.push(AnalyticFeatureOutcome {
            feature_key: FeatureKey::Calf,
            raw_value: p.calf,
            applied: legs_has_op && p.calf.abs() > 1e-4 && calf_avail,
            available: calf_avail,
            reason: calf_reason,
        });

        // 8. `chest_enlarge`
        let (ce_op, ce_avail, ce_reason) = build_chest_enlarge(&scene, p.chest_enlarge);
        let ce_applied = ce_op.is_some();
        if let Some(mut op) = ce_op {
            op.prepare_substeps(sw, sh, &masks);
            stages.push(AnalyticStage::Op(op));
        }
        outcomes.push(AnalyticFeatureOutcome {
            feature_key: FeatureKey::ChestEnlarge,
            raw_value: p.chest_enlarge,
            applied: ce_applied,
            available: ce_avail,
            reason: ce_reason,
        });

        // 9. `hips`
        let (hips_op, hips_avail, hips_reason) = build_hips(&scene, p.hips);
        let hips_applied = hips_op.is_some();
        if let Some(mut op) = hips_op {
            op.prepare_substeps(sw, sh, &masks);
            stages.push(AnalyticStage::Op(op));
        }
        outcomes.push(AnalyticFeatureOutcome {
            feature_key: FeatureKey::Hips,
            raw_value: p.hips,
            applied: hips_applied,
            available: hips_avail,
            reason: hips_reason,
        });

        // 10. `chest_lift`
        let (cl_op, cl_avail, cl_reason) = build_chest_lift(&scene, p.chest_lift);
        let cl_applied = cl_op.is_some();
        if let Some(mut op) = cl_op {
            op.prepare_substeps(sw, sh, &masks);
            stages.push(AnalyticStage::Op(op));
        }
        outcomes.push(AnalyticFeatureOutcome {
            feature_key: FeatureKey::ChestLift,
            raw_value: p.chest_lift,
            applied: cl_applied,
            available: cl_avail,
            reason: cl_reason,
        });

        // 11. `body_fluency` (disabled under `pregnant_protect`)
        if pregnant {
            outcomes.push(AnalyticFeatureOutcome {
                feature_key: FeatureKey::BodyFluency,
                raw_value: p.body_fluency,
                applied: false,
                available: false,
                reason: "disabled by requested pregnant protection",
            });
        } else {
            let (fl_op, fl_avail, fl_reason) = build_body_fluency(&scene, p.body_fluency);
            let fl_applied = fl_op.is_some();
            if let Some(mut op) = fl_op {
                op.prepare_substeps(sw, sh, &masks);
                stages.push(AnalyticStage::Op(op));
            }
            outcomes.push(AnalyticFeatureOutcome {
                feature_key: FeatureKey::BodyFluency,
                raw_value: p.body_fluency,
                applied: fl_applied,
                available: fl_avail,
                reason: fl_reason,
            });
        }

        // 12. `waist_len` (disabled under `pregnant_protect`)
        if pregnant {
            outcomes.push(AnalyticFeatureOutcome {
                feature_key: FeatureKey::WaistLen,
                raw_value: p.waist_len,
                applied: false,
                available: false,
                reason: "disabled by requested pregnant protection",
            });
        } else {
            let (wl_op, wl_avail, wl_reason) = build_vertical_torso(&scene, p.waist_len, true);
            let wl_applied = wl_op.is_some();
            if let Some(mut op) = wl_op {
                op.prepare_substeps(sw, sh, &masks);
                stages.push(AnalyticStage::Op(op));
            }
            outcomes.push(AnalyticFeatureOutcome {
                feature_key: FeatureKey::WaistLen,
                raw_value: p.waist_len,
                applied: wl_applied,
                available: wl_avail,
                reason: wl_reason,
            });
        }

        // 13. `upper_body_len` (disabled under `pregnant_protect`)
        if pregnant {
            outcomes.push(AnalyticFeatureOutcome {
                feature_key: FeatureKey::UpperBodyLen,
                raw_value: p.upper_body_len,
                applied: false,
                available: false,
                reason: "disabled by requested pregnant protection",
            });
        } else {
            let (ub_op, ub_avail, ub_reason) =
                build_vertical_torso(&scene, p.upper_body_len, false);
            let ub_applied = ub_op.is_some();
            if let Some(mut op) = ub_op {
                op.prepare_substeps(sw, sh, &masks);
                stages.push(AnalyticStage::Op(op));
            }
            outcomes.push(AnalyticFeatureOutcome {
                feature_key: FeatureKey::UpperBodyLen,
                raw_value: p.upper_body_len,
                applied: ub_applied,
                available: ub_avail,
                reason: ub_reason,
            });
        }

        Ok((
            Self {
                sw,
                sh,
                masks,
                stages,
            },
            outcomes,
        ))
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.stages.is_empty()
    }

    /// Evaluate all analytic stages in reverse order (`dst -> src`, 0-based pixel centers).
    #[inline]
    pub(crate) fn inverse_pixel_center(&self, mut p: [f32; 2]) -> [f32; 2] {
        for stage in self.stages.iter().rev() {
            p = match stage {
                AnalyticStage::Head(hp) => hp.inverse(p, &self.masks),
                AnalyticStage::Op(op) => op.inverse(p, self.sw, self.sh, &self.masks),
            };
        }
        p
    }

    /// Evaluate all analytic stages in forward order (`src -> dst`, 0-based pixel centers).
    #[inline]
    pub(crate) fn forward_pixel_center(&self, mut p: [f32; 2]) -> [f32; 2] {
        for stage in &self.stages {
            p = stage_forward(stage, p, self.sw, self.sh, &self.masks);
        }
        p
    }
}

#[inline]
fn stage_forward(
    stage: &AnalyticStage,
    p: [f32; 2],
    sw: f32,
    sh: f32,
    masks: &BodyProtectMasks,
) -> [f32; 2] {
    match stage {
        AnalyticStage::Head(hp) => hp.forward(p, masks),
        AnalyticStage::Op(op) => op.forward(p, sw, sh, masks),
    }
}

fn raw_param(key: FeatureKey, p: &LiquifyParams) -> f32 {
    match key {
        FeatureKey::LittleHead => p.little_head,
        FeatureKey::NeckLen => p.neck_len,
        FeatureKey::SlimNeck => p.slim_neck,
        FeatureKey::SwanNeck => p.swan_neck,
        FeatureKey::RightShoulder => p.right_shoulder,
        FeatureKey::SlimArm => p.slim_arm,
        FeatureKey::SlimWaist => p.slim_waist,
        FeatureKey::Hips => p.hips,
        FeatureKey::Thigh => p.thigh,
        FeatureKey::Calf => p.calf,
        FeatureKey::BodyFluency => p.body_fluency,
        FeatureKey::ChestEnlarge => p.chest_enlarge,
        FeatureKey::ChestLift => p.chest_lift,
        FeatureKey::ShoulderWidth => p.shoulder_width,
        FeatureKey::WaistLen => p.waist_len,
        FeatureKey::UpperBodyLen => p.upper_body_len,
    }
}
