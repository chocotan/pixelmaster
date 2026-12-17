//! Prepared HLF parameters; dimensions are anchored to the full project canvas.
use crate::uniforms::beauty::BeautyParams;
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, bytemuck::Zeroable, bytemuck::Pod)]
pub(super) struct FrequencyUniform {
    pub size: [u32; 4],
    pub region: [u32; 4],
    pub controls: [f32; 4],
    pub flags: [u32; 4],
}
/// Mean restoration and the decomposition resize make HLF a full-frame dependency.
/// A finite local Gaussian halo is no longer a valid scheduling contract.
pub fn hlf_halo(canvas_width: u32, canvas_height: u32, params: &BeautyParams) -> u32 {
    if params.face_hl[0] <= 0. && params.body_hl[0] <= 0. { 0 } else { canvas_width.max(canvas_height) }
}
