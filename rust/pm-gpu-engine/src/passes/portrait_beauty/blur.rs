//! Prepared HLF parameters; Body remains full-canvas while Face anchors to per-face ROIs.
use super::hlf_math::FaceHlfPlan;
use crate::uniforms::beauty::BeautyParams;
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, bytemuck::Zeroable, bytemuck::Pod)]
pub(super) struct FrequencyUniform {
    pub size: [u32; 4],
    pub region: [u32; 4],
    pub controls: [f32; 4],
    pub flags: [u32; 4],
}
/// Mean restoration and the decomposition resize make Body / legacy full-frame HLF
/// a full-frame dependency. Per-face ROI HLF tightens halo to the active face ROI.
pub fn hlf_halo(canvas_width: u32, canvas_height: u32, params: &BeautyParams) -> u32 {
    if params.face_hl[0] <= 0. && params.body_hl[0] <= 0. { 0 } else { canvas_width.max(canvas_height) }
}
pub fn hlf_halo_for_plan(
    canvas_width: u32,
    canvas_height: u32,
    params: &BeautyParams,
    face_plan: &FaceHlfPlan,
) -> u32 {
    if params.body_hl[0] > 0. {
        return canvas_width.max(canvas_height);
    }
    if params.face_hl[0] <= 0. {
        return 0;
    }
    match face_plan {
        FaceHlfPlan::LegacyFullFrame => canvas_width.max(canvas_height),
        FaceHlfPlan::PerFaceRoi { regions, .. } => regions
            .iter()
            .map(|r| r.rect[2].max(r.rect[3]))
            .max()
            .unwrap_or(0),
    }
}
