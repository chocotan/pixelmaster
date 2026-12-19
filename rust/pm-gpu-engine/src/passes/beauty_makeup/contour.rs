//! Anatomical contour consumes SDK-produced source-to-template affine poses.
use super::MakeupParams;
use anyhow::{ensure, Result};
#[derive(Clone, Copy, Debug, Default)]
pub struct FacePose {
    pub source_to_template: [[f32; 3]; 2],
    pub valid: bool,
}
pub(super) fn validate(params: &MakeupParams, poses: Option<[FacePose; pm_render_contract::semantics::PERSON_SLOTS]>) -> Result<()> {
    if params.stereo_highlight > 0.1 || params.stereo_shadow > 0.1 || params.eye_stereo > 0.1 {
        ensure!(
            poses.is_some_and(|p| p.iter().any(|p| p.valid)),
            "S6 anatomical contour/stereo requires at least one valid source-to-template pose"
        );
    }
    if let Some(poses) = poses {
        for p in poses {
            ensure!(
                p.source_to_template.iter().flatten().all(|v| v.is_finite()),
                "S6 non-finite face pose"
            );
        }
    }
    Ok(())
}
