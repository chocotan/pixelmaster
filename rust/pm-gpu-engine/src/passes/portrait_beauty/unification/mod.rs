//! Reduce highlights and unify face and body tone before signed texture adjustments.
//! No S3 FaceBright control: production `bright_deg` is literally zero.
mod inputs;
mod pass;
mod plan;
use crate::uniforms::beauty::BeautyParams;
use anyhow::{ensure, Result};
pub(crate) use pass::{with_face_guard_entries, UNIFORM_BYTES};
pub use inputs::{SemanticPackedMask, UnificationByteState, UnificationInputs};
pub use pass::{shader_source, shader_source_from_components, shader_source_with_arithmetic, shader_source_from_components_with_arithmetic, UnificationPass};
pub use plan::{UnificationPlan, UnificationResources};
#[derive(Clone, Copy, Debug, Default)]
pub struct UnificationParams {
    pub face: f32,
    pub body: f32,
    /// Deoil and unification share one native float expression before byte store.
    pub deoil: f32,
}
impl UnificationParams {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            [self.face, self.body, self.deoil]
                .iter()
                .all(|v| v.is_finite() && (-100. ..=100.).contains(v)),
            "S3 unification controls must be finite sliders in -100..100"
        );
        Ok(())
    }
    pub fn is_identity(&self) -> bool {
        self.face <= 0. && self.body <= 0. && self.deoil <= 0.
    }
    pub(super) fn controls(&self) -> [f32; 4] {
        [
            self.face.max(0.) * 0.01,
            self.body.max(0.) * 0.01,
            0.,
            self.deoil.max(0.) * 0.01,
        ]
    }
}
impl TryFrom<&BeautyParams> for UnificationParams {
    type Error = anyhow::Error;
    fn try_from(p: &BeautyParams) -> Result<Self> {
        p.validate()?;
        ensure!(
            [
                p.face_hl[0],
                p.body_hl[0],
                p.smooth[0],
                p.smooth[2],
                p.smooth[3],
                p.repair[0],
                p.repair[1],
                p.repair[3],
                p.unify[2],
                p.moisturize[0],
                p.moisturize[1]
            ]
            .iter()
            .all(|v| *v == 0.),
            "S3 unification diagnostic wrapper requires other operators to be composed in native byte order"
        );
        let out = Self {
            face: p.unify[0],
            body: p.unify[1],
            deoil: p.repair[2],
        };
        out.validate()?;
        Ok(out)
    }
}
