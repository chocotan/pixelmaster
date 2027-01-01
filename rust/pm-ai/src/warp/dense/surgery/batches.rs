//! HeadNarrow is the last face-surgery effect. Keep the earlier face program
//! intact and leave the independent 3D and body mapping after it.
use super::{execute, LiquifyParams, PhotoAnalysis, MAX_FIELD_EDGE};
use crate::Face;
use std::borrow::Cow;

pub(super) struct Batches {
    pub before: LiquifyParams,
    pub post: LiquifyParams,
}

impl Batches {
    /// Reuse the ordinary solver's upstream landmark projection. Contour
    /// edits such as FaceLift must not move the 222 reference.
    pub(super) fn mesh_faces<'a>(
        &self,
        analysis: &'a PhotoAnalysis,
        active: Option<usize>,
        scales: Option<&[(usize, f32)]>,
    ) -> Cow<'a, [Face]> {
        let mut faces = Cow::Borrowed(analysis.context.faces.as_slice());
        // A materialized smile/upper lip may still move landmarks even when
        // there are no remaining displacement controls in the head batch.
        let mut emit = |index: usize, updated: Face| faces.to_mut()[index] = updated;
        if let Some(scales) = scales {
            // Match build_selected_warp's per-person scaling and source mask.
            for &(index, scale) in scales {
                let params = self.before.scale_face_controls(scale);
                execute::forward_for_surgery(
                    analysis,
                    &params,
                    Some(index),
                    MAX_FIELD_EDGE,
                    &mut emit,
                );
            }
        } else {
            execute::forward_for_surgery(analysis, &self.before, active, MAX_FIELD_EDGE, emit);
        }
        faces
    }
}

pub(super) fn partition(p: &LiquifyParams) -> Batches {
    let mut before = *p;
    before.face_small = 0.;
    // Transfer ownership, including split controls, exactly once. Keep the
    // body program in the last pass, after the 3D mapping.
    macro_rules! take_batch {
        ($($key:ident),+) => { LiquifyParams {
            $($key: std::mem::take(&mut before.$key),)+
            ..Default::default()
        } };
    }
    let post = take_batch!(
        face3d_pitch,
        face3d_yaw,
        face3d_roll,
        body_slim,
        body_slim_inc,
        body_height,
        long_legs,
        little_head,
        neck_len,
        slim_neck,
        swan_neck,
        right_shoulder,
        right_shoulder_left,
        right_shoulder_right,
        slim_arm,
        slim_waist,
        hips,
        thigh,
        calf,
        pregnant_protect,
        body_bg_protect,
        body_fluency,
        chest_enlarge,
        chest_lift,
        shoulder_width,
        shoulder_width_left,
        shoulder_width_right,
        waist_len,
        upper_body_len,
        long_legs_thigh,
        long_legs_calf
    );
    Batches { before, post }
}
