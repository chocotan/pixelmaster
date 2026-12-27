//! Independent custom-mask plugin. No source/cache publication or image allocation.
//! Reserve `ResourcePlan::total_bytes` with the caller's TexturePool/sidecar
//! budget before creating outputs and uploading gathered source pixels. Keep the
//! request and original host source to rebuild after trim; publish only after
//! submission and the caller's GPU error check succeed.
mod overlay;
mod pipeline;
mod raster;
mod resources;
mod source;
mod transfer;
use crate::uniforms::custom_mask as uniforms;

pub use overlay::overlay_affine;
pub use raster::CustomMaskPass;
pub use resources::{pack_raster_planes, MaskKey, PreparedMask, ResourcePlan};
pub use source::{gather_source, upload_source, SourceView};

/// Standalone modules: whole-directory Naga validation requires no exclusions.
pub const SHADER_COMPONENTS: &[&str] = &["aux_custom_mask.wgsl", "aux_custom_mask_overlay.wgsl"];
pub fn shader_sources() -> [&'static str; 2] {
    [
        include_str!("../../shaders/aux_custom_mask.wgsl"),
        include_str!("../../shaders/aux_custom_mask_overlay.wgsl"),
    ]
}
