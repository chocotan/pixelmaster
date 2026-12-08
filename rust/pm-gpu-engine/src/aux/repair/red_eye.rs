use super::uniforms::RepairParams;
use pm_render_contract::RemoveOperation;

pub(super) fn pack(op: &RemoveOperation, p: &mut RepairParams) {
    let eye = op
        .eye
        .as_ref()
        .expect("RemoveOperation::validate_source checked eye fields");
    p.offset_eye[2] = op.radius;
    p.offset_eye[3] = eye.radius_y;
    let light = eye.catchlight.unwrap_or([0.0; 2]);
    p.eye = [eye.pupil_size, eye.darken, light[0], light[1]];
    p.flags[0] = u32::from(op.mode == 4);
    p.flags[1] = u32::from(eye.catchlight.is_some());
}
