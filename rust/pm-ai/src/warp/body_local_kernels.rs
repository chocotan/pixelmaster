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
use pm_render_contract::geometry::SubjectSampling;

use builders::{
    build_body_fluency, build_chest_enlarge, build_chest_lift, build_hips, build_right_shoulder,
    build_shoulder_width, build_slim_arm, build_slim_legs, build_slim_waist, build_swan_neck,
    build_vertical_torso, SceneContext,
};
use head_mesh::StructuredHeadPass;
use kernels::AnalyticOp;
pub(super) use masks::BodyProtectMasks;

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
    Subject(AnalyticOp, SubjectSampling),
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
            stages.push(AnalyticStage::Subject(op, SubjectSampling::Silhouette));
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
            stages.push(AnalyticStage::Subject(op, SubjectSampling::Silhouette));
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
            let (waist_op, waist_avail, waist_reason) =
                build_slim_waist(&scene, p.slim_waist, &masks);
            let waist_applied = waist_op.is_some();
            if let Some(mut op) = waist_op {
                op.prepare_substeps(sw, sh, &masks);
                stages.push(AnalyticStage::Subject(op, SubjectSampling::Receding));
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
            let (fl_op, fl_avail, fl_reason) = build_body_fluency(&scene, p.body_fluency, &masks);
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
                stages.push(AnalyticStage::Subject(op, SubjectSampling::Silhouette));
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
                stages.push(AnalyticStage::Subject(op, SubjectSampling::Silhouette));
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

    pub(super) fn needs_subject_regions(&self) -> bool {
        self.masks.bg_protect_enabled()
            && self.stages.iter().any(|s| matches!(s, AnalyticStage::Subject(..)))
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn inverse_pixel_center(&self, p: [f32; 2]) -> [f32; 2] {
        self.inverse_with_sampling(p).0
    }

    /// Carry reconstruction permission through the same inverse lookup as the
    /// geometry. Only a stage that moved this point can change its sampling.
    #[inline]
    pub(super) fn inverse_with_sampling(&self, mut p: [f32; 2]) -> ([f32; 2], SubjectSampling, bool) {
        let mut sampling = SubjectSampling::Mapped;
        let mut torso = false;
        for stage in self.stages.iter().rev() {
            p = match stage {
                AnalyticStage::Head(hp) => hp.inverse(p, &self.masks),
                AnalyticStage::Op(op) => op.inverse(p, self.sw, self.sh, &self.masks),
                AnalyticStage::Subject(op, policy) => {
                    let next = op.inverse(p, self.sw, self.sh, &self.masks);
                    if next != p {
                        torso |= matches!(op, AnalyticOp::VerticalTorso(_));
                        sampling = sampling.max(*policy);
                    }
                    next
                }
            };
        }
        (p, sampling, torso)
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
        AnalyticStage::Op(op) | AnalyticStage::Subject(op, _) => op.forward(p, sw, sh, masks),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body_parser::LocalToneSemantic;
    use crate::body_shaping_local_v1::LocalBodyShapingMask;
    use crate::body_shaping_materials::BodyShapingPersonMaterial;
    use crate::pose::PoseInstance;
    use crate::{AIContext, Face};

    fn make_pose(person_id: u8, cx: f32, sh_y: f32, hip_y: f32, half_sh: f32) -> PoseInstance {
        let mut keypoints = [[0.0_f32; 3]; 17];
        keypoints[0] = [cx, sh_y - 40.0, 1.0];
        keypoints[5] = [cx - half_sh, sh_y, 1.0];
        keypoints[6] = [cx + half_sh, sh_y, 1.0];
        keypoints[11] = [cx - half_sh * 0.75, hip_y, 1.0];
        keypoints[12] = [cx + half_sh * 0.75, hip_y, 1.0];
        keypoints[13] = [cx - half_sh * 0.75, hip_y + 60.0, 1.0];
        keypoints[14] = [cx + half_sh * 0.75, hip_y + 60.0, 1.0];
        keypoints[15] = [cx - half_sh * 0.75, hip_y + 120.0, 1.0];
        keypoints[16] = [cx + half_sh * 0.75, hip_y + 120.0, 1.0];
        PoseInstance {
            person_id,
            instance_id: None,
            bbox: [cx - half_sh * 1.4, sh_y - 65.0, cx + half_sh * 1.4, hip_y + 130.0],
            score: 1.0,
            reliability: 1.0,
            keypoints,
            face_index: Some(person_id as usize),
        }
    }

    fn make_face(cx: f32, top_y: f32, bot_y: f32, half_w: f32) -> Face {
        Face {
            bbox: [cx - half_w, top_y, cx + half_w, bot_y],
            score: 1.0,
            kps: [[0.0; 2]; 5],
            landmarks: Vec::new(),
            landmarks_194: None,
            visibility_142: None,
            pose_euler: None,
            skin_tone: [0.0; 3],
            regions: None,
            person_id: None,
            instance_id: None,
        }
    }

    #[test]
    fn body_fluency_skips_interior_arm_seam_and_non_contiguous_slices() {
        let w = 256usize;
        let h = 256usize;
        // Single person centered at x=128, shoulders y=60, hips y=180 (torso_len=120).
        // Slice ys for ts=[0.22, 0.36, 0.50, 0.64, 0.78, 0.92] are:
        // [86.4, 103.2, 120.0, 136.8, 153.6, 170.4].
        let pose = make_pose(0, 128.0, 60.0, 180.0, 32.0);
        let face = make_face(128.0, 12.0, 44.0, 16.0);
        let mut bank = vec![0u8; w * h * 68];
        let wp = LocalToneSemantic::WholePerson as usize;
        // Torso + left arm (x in 65..170, y in 55..195). Right side has a subtle bulge at y=103.2
        // (idx=1) and clean background to the right (`x > 170`).
        for y in 55..195 {
            let right_edge = if (95..=112).contains(&y) { 174 } else { 166 };
            for x in 65..right_edge {
                bank[(y * w + x) * 68 + wp] = 255;
            }
        }
        // Local limb mask:
        // - Left side has an arm flush against the torso (`x in 65..96`, class 2 = upper arm, encoded 20)
        //   so `march_edge` going left stops at an interior torso-arm seam at x=96!
        // - Right side has a hand occluding slice idx=3 (`y in 130..144`, `x in 155..175`, class 5 = hand, encoded 50)
        //   splitting right slices into contiguous [0,1,2] and [4,5] with idx=3 skipped.
        let mut labels = vec![0u8; w * h];
        for y in 55..195 {
            for x in 65..96 {
                labels[y * w + x] = 20; // class 2 (arm)
            }
        }
        for y in 130..144 {
            for x in 155..175 {
                labels[y * w + x] = 50; // class 5 (hand)
            }
        }
        let local_mask = LocalBodyShapingMask {
            width: w as u32,
            height: h as u32,
            source_width: w as u32,
            source_height: h as u32,
            roi_origin: [0.0, 0.0],
            source_from_mask: [1.0, 1.0],
            encoded_labels: labels,
        };
        let analysis = PhotoAnalysis {
            context: AIContext {
                faces: vec![face],
                poses: vec![pose],
                ..Default::default()
            },
            source_width: w as u32,
            source_height: h as u32,
            proxy_width: w as u32,
            proxy_height: h as u32,
            person_count: 1,
            face_mask_rgba: None,
            local_tone_bank: Some(bank),
            hat_mask: None,
            fine_masks: Default::default(),
            retouch_patches: vec![],
            slot_faces: [0, -1, -1, -1],
            person_previews: std::array::from_fn(|_| None),
            face_smooth_flows: vec![],
            body_shaping_materials: vec![BodyShapingPersonMaterial {
                pose_index: 0,
                source_bbox: [60.0, 10.0, 190.0, 250.0],
                proxy_bbox: [60.0, 10.0, 190.0, 250.0],
                normal_condition: Some(0),
                base_fields: None,
                feedback_scopes: vec![],
                local_mask: Some(local_mask),
            }],
        };

        let params = LiquifyParams {
            body_fluency: 100.0,
            ..Default::default()
        };
        let (body, outcomes) =
            PreparedAnalyticBody::prepare(&analysis, &params, None, |pt| Ok(Some(pt))).unwrap();
        let fl = outcomes
            .iter()
            .find(|o| o.feature_key == FeatureKey::BodyFluency)
            .unwrap();
        assert!(fl.applied, "contiguous unoccluded right slices should apply");

        // Left arm seam and interior must have ZERO displacement (no arm widening!).
        for y in [86.0_f32, 103.0, 120.0, 137.0, 154.0] {
            for x in [72.0_f32, 82.0, 92.0, 96.0] {
                let back = body.inverse_pixel_center([x, y]);
                let disp = (back[0] - x).hypot(back[1] - y);
                assert!(
                    disp < 0.05,
                    "arm/seam pixel ({x},{y}) shifted by {disp}px (back={back:?})"
                );
            }
        }

        // Right bulge at contiguous slice idx=1 (y=103.2, x=174) moves strictly INWARD
        // (backward sample x > 174 pulls background/outer contour inward toward x=128).
        let back_bulge = body.inverse_pixel_center([170.0, 103.2]);
        assert!(
            back_bulge[0] > 170.5,
            "right bulge should fair inward, got back={back_bulge:?}"
        );

        // Non-contiguous right slices near the skipped hand (idx=2 at y=120, idx=4 at y=153.6)
        // must NOT emit bridged controls across the hand gap.
        let back_gap = body.inverse_pixel_center([166.0, 153.6]);
        let disp_gap = (back_gap[0] - 166.0).hypot(back_gap[1] - 153.6);
        assert!(
            disp_gap < 0.05,
            "non-contiguous slice idx=4 should not interpolate across occluded idx=3, disp={disp_gap}"
        );
    }

    #[test]
    fn vertical_torso_unlocks_multi_person_and_active_face_isolation() {
        let w = 512usize;
        let h = 512usize;
        // Two standing subjects side by side: person 0 at cx=130, person 1 at cx=380.
        let p0 = make_pose(0, 130.0, 170.0, 310.0, 38.0);
        let p1 = make_pose(1, 380.0, 170.0, 310.0, 38.0);
        let f0 = make_face(130.0, 95.0, 145.0, 22.0);
        let f1 = make_face(380.0, 95.0, 145.0, 22.0);
        // Dense 4-slot semantic bank (`BANK_STRIDE = 68 = 4 * 17` bytes per pixel).
        let stride = 68;
        let mut bank = vec![0u8; w * h * stride];
        let wp = LocalToneSemantic::WholePerson as usize;
        for y in 80..450 {
            for x in 80..180 {
                bank[(y * w + x) * stride + wp] = 255;
            }
            for x in 330..430 {
                bank[(y * w + x) * stride + 17 + wp] = 255;
            }
        }
        let analysis = PhotoAnalysis {
            context: AIContext {
                faces: vec![f0, f1],
                poses: vec![p0, p1],
                ..Default::default()
            },
            source_width: w as u32,
            source_height: h as u32,
            proxy_width: w as u32,
            proxy_height: h as u32,
            person_count: 2,
            face_mask_rgba: None,
            local_tone_bank: Some(bank),
            hat_mask: None,
            fine_masks: Default::default(),
            retouch_patches: vec![],
            slot_faces: [0, 1, -1, -1],
            person_previews: std::array::from_fn(|_| None),
            face_smooth_flows: vec![],
            body_shaping_materials: vec![],
        };

        // 1. Global mode (`active_face = None`): both upper_body_len and waist_len elongate BOTH people.
        for (params, key) in [
            (
                LiquifyParams {
                    upper_body_len: 100.0,
                    ..Default::default()
                },
                FeatureKey::UpperBodyLen,
            ),
            (
                LiquifyParams {
                    waist_len: 100.0,
                    ..Default::default()
                },
                FeatureKey::WaistLen,
            ),
        ] {
            let (body, outcomes) =
                PreparedAnalyticBody::prepare(&analysis, &params, None, |pt| Ok(Some(pt))).unwrap();
            let out = outcomes.iter().find(|o| o.feature_key == key).unwrap();
            assert!(out.applied, "{key:?} must apply on 2-person scene");
            for cx in [130.0_f32, 380.0_f32] {
                let back_chest = body.inverse_pixel_center([cx, 180.0]);
                // Lifting upward means backward sample pulls from larger y (`back.y > 180`).
                assert!(
                    back_chest[1] > 185.0,
                    "{key:?} person at cx={cx} should lift upward, got back={back_chest:?}"
                );
                let back_below_hip = body.inverse_pixel_center([cx, 330.0]);
                assert!(
                    (back_below_hip[1] - 330.0).abs() < 0.05,
                    "{key:?} person at cx={cx} below hip must stay anchored, got {back_below_hip:?}"
                );
            }
        }

        // 2. Single-person selection (`active_face = Some(0)`): only person 0 moves; person 1 is untouched.
        let params = LiquifyParams {
            upper_body_len: 100.0,
            ..Default::default()
        };
        let (body, outcomes) =
            PreparedAnalyticBody::prepare(&analysis, &params, Some(0), |pt| Ok(Some(pt))).unwrap();
        let out = outcomes
            .iter()
            .find(|o| o.feature_key == FeatureKey::UpperBodyLen)
            .unwrap();
        assert!(out.applied);
        assert!(body.inverse_pixel_center([130.0, 180.0])[1] > 185.0);
        let p1_back = body.inverse_pixel_center([380.0, 180.0]);
        assert!(
            (p1_back[0] - 380.0).abs() < 1e-3 && (p1_back[1] - 180.0).abs() < 1e-3,
            "unselected neighbor must stay untouched, got {p1_back:?}"
        );
    }
}
