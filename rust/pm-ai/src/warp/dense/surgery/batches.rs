//! The 222 mesh separates two ordered batches of existing edits.
use super::LiquifyParams;

pub(super) struct Batches {
    pub prefix: [LiquifyParams; 3],
    pub contour: LiquifyParams,
    pub post: LiquifyParams,
}

pub(super) fn partition(p: &LiquifyParams) -> Batches {
    let mut refine = *p;
    refine.face_small = 0.;
    // Transfer ownership, including split controls, exactly once. Keep the
    // body program in the last pass, after the 3D mapping.
    macro_rules! take_batch {
        ($($key:ident),+) => { LiquifyParams { $($key: std::mem::take(&mut refine.$key),)+ ..Default::default() } };
    }
    let earlier = take_batch!(
        gum_reduce,
        gum_reduce_left,
        gum_reduce_right,
        upper_lip,
        face_fluency
    );
    let eyes = take_batch!(
        eye_dist,
        eye_dist_left,
        eye_dist_right,
        eye_size,
        eye_size_left,
        eye_size_right,
        pupil_size,
        pupil_size_left,
        pupil_size_right,
        eye_height,
        eye_height_left,
        eye_height_right,
        eye_width,
        eye_width_left,
        eye_width_right,
        eye_pos,
        eye_pos_left,
        eye_pos_right,
        eye_corner_in,
        eye_corner_in_left,
        eye_corner_in_right,
        eye_corner_out,
        eye_corner_out_left,
        eye_corner_out_right,
        eye_lid_down,
        eye_lid_down_left,
        eye_lid_down_right,
        eye_tilt,
        eye_tilt_left,
        eye_tilt_right
    );
    let mut v2 = take_batch!(
        v_face,
        v_face_left,
        v_face_right,
        philtrum,
        mid_face,
        lower_face,
        chin_tuck,
        short_face,
        face_slim,
        face_slim_left,
        face_slim_right
    );
    if refine.mouth_m > 0. {
        v2.mouth_m = std::mem::take(&mut refine.mouth_m);
    }
    let later = take_batch!(
        face3d_pitch,
        face3d_yaw,
        face3d_roll,
        smile,
        smile_3d,
        body_slim,
        body_slim_inc,
        body_height,
        long_legs,
        little_head,
        neck_len,
        slim_neck,
        swan_neck,
        right_shoulder,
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
        waist_len,
        upper_body_len,
        long_legs_thigh,
        long_legs_calf
    );
    Batches {
        prefix: [earlier, refine, eyes],
        contour: v2,
        post: later,
    }
}
