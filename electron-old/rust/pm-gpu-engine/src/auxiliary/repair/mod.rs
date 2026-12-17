//! Independent native Remove plugin. Caller owns allocation, epochs and publication.
//! Outputs are source-coordinate cumulative RGBA8 patches, never display edits.
mod composition;
mod diagnostics;
mod gather;
mod patch;
mod pipeline;
mod red_eye;
mod resources;
mod source;
#[path = "../../uniforms/repair.rs"]
pub mod uniforms;

pub use composition::{
    upload_composition, CompositionPlan, CompositionResources, PreparedComposition,
    RepairCompositionPass, SourceGeometry,
};
pub use gather::{gather, GatheredPixel};
pub use patch::{PreparedRepair, RepairTask};
pub use pipeline::{upload_inputs, RepairBuffers, RepairPass};
pub use resources::{RepairEpoch, ResourcePlan, MAX_TRACKED_BYTES};
pub use source::{AcceptedRepairs, LinearSource};

/// Each component is independently valid WGSL; the directory validator needs no exclusions.
pub const SHADER_COMPONENTS: &[&str] = &[
    "aux_repair_patch.wgsl",
    "aux_repair_eye.wgsl",
    "aux_repair_scores.wgsl",
    "aux_repair_diagnostics.wgsl",
    "aux_repair_composition.wgsl",
];
pub fn shader_sources() -> [&'static str; 5] {
    [
        include_str!("../../shaders/aux_repair_patch.wgsl"),
        include_str!("../../shaders/aux_repair_eye.wgsl"),
        include_str!("../../shaders/aux_repair_scores.wgsl"),
        include_str!("../../shaders/aux_repair_diagnostics.wgsl"),
        include_str!("../../shaders/aux_repair_composition.wgsl"),
    ]
}
