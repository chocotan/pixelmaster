//! Prepared HLF parameters; Face and Body anchor to per-person ROIs (legacy full-canvas only without ROI sidecars).
use super::hlf_math::FaceHlfPlan;
use pm_render_contract::semantics::HlfRegionKind;
use crate::uniforms::beauty::BeautyParams;
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, bytemuck::Zeroable, bytemuck::Pod)]
pub(super) struct FrequencyUniform {
    pub size: [u32; 4],
    pub region: [u32; 4],
    pub controls: [f32; 4],
    pub flags: [u32; 4],
}
/// Mean restoration and the decomposition resize make legacy full-frame HLF a full-frame
/// dependency. Per-person ROI HLF tightens halo to the active ROI.
pub fn hlf_halo(canvas_width: u32, canvas_height: u32, params: &BeautyParams) -> u32 {
    if params.face_hl[0] <= 0. && params.body_hl[0] <= 0. { 0 } else { canvas_width.max(canvas_height) }
}
pub fn hlf_halo_for_plan(
    canvas_width: u32,
    canvas_height: u32,
    params: &BeautyParams,
    face_plan: &FaceHlfPlan,
) -> u32 {
    let (face_on, body_on) = (params.face_hl[0] > 0., params.body_hl[0] > 0.);
    if !face_on && !body_on {
        return 0;
    }
    match face_plan {
        FaceHlfPlan::PerFaceRoi { regions, body_planned, .. } if *body_planned || !body_on => regions
            .iter()
            .filter(|r| match r.kind {
                HlfRegionKind::Face => face_on,
                HlfRegionKind::Body => body_on,
            })
            .map(|r| r.rect[2].max(r.rect[3]))
            .max()
            .unwrap_or(0),
        _ => canvas_width.max(canvas_height),
    }
}
