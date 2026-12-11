//! Complete ordered S3 byte factory. Core integration is deliberately separate.
mod late;
pub(super) mod hlf;
mod node;
mod pass;
mod plan;
mod resources;
mod shaders;
mod stages;
use super::{
    correction::{CorrectionKey, InpaintProtection},
    moisture::SourcePrecision,
    statistics::{PortraitStatistics, StatisticsKey},
    unification::SemanticPackedMask,
    BeautyInputs,
};
use crate::uniforms::beauty::BeautyParams;
use anyhow::{ensure, Result};
pub use node::{sidecar_hash, sidecar_hash_with_canvas, CompositionNode};
pub use pass::CompositionPass;
pub use plan::{CompositionPlan, ImageLifetime, InternalStage};
pub use resources::{CallerReservation, CompositionAllocation};
pub use shaders::{
    shader_sources, shader_sources_from_all_components, shader_sources_from_components,
    shader_sources_with_arithmetic, SHADER_COMPONENTS,
};
pub use stages::{Compute, Operation, TextureRef};

#[derive(Clone, Copy)]
pub struct CompositionInputs<'a> {
    pub beauty: BeautyInputs<'a>,
    pub source_precision: SourcePrecision,
    pub key: CorrectionKey,
    pub inpaint: Option<InpaintProtection<'a>>,
    pub statistics: Option<&'a PortraitStatistics>,
    pub statistics_key: StatisticsKey,
    pub semantics: Option<SemanticPackedMask<'a>>,
}
impl CompositionInputs<'_> {
    pub(super) fn validate(
        &self,
        device: &wgpu::Device,
        size: [u32; 2],
        p: &BeautyParams,
    ) -> Result<()> {
        self.beauty.validate(size[0], size[1])?;
        self.key.validate()?;
        ensure!(
            self.key.canvas == size
                && self.key.mask_revision == self.beauty.mask_revision
                && self.key.geometry_revision == self.beauty.geometry_revision,
            "S3 composition stale source/mask/geometry key"
        );
        let lookup=self.inpaint.ok_or_else(||anyhow::anyhow!("S3 composition requires real inpaint occupancy, including an explicit empty lookup"))?;
        lookup.key.require_key(self.key)?;
        resources::texture(device, lookup.occupancy)?;
        ensure!(
            lookup.occupancy.format() == wgpu::TextureFormat::Rgba8Uint
                && lookup
                    .occupancy
                    .usage()
                    .contains(wgpu::TextureUsages::TEXTURE_BINDING),
            "S3 composition invalid inpaint occupancy"
        );
        for t in [
            self.beauty.face_mask.unwrap(),
            self.beauty.source_fields.unwrap(),
        ] {
            resources::texture(device, t)?;
        }
        if [p.unify[0], p.unify[1], p.repair[2]]
            .iter()
            .any(|v| *v > 0.)
        {
            ensure!(
                self.statistics_key.source_id == self.key.source_id
                    && self.statistics_key.source_revision == self.key.source_revision,
                "S3 composition statistics source mismatch"
            );
            self.unification()
                .validate(device, size, &unification_params(p))?;
        }
        Ok(())
    }
    pub(super) fn unification(&self) -> super::unification::UnificationInputs<'_> {
        super::unification::UnificationInputs {
            beauty: self.beauty,
            statistics: self.statistics,
            expected_key: self.statistics_key,
            semantic_packed_mask: self.semantics,
            source_precision: self.source_precision,
        }
    }
}
pub(super) fn unification_params(p: &BeautyParams) -> super::unification::UnificationParams {
    super::unification::UnificationParams {
        face: p.unify[0],
        body: p.unify[1],
        deoil: p.repair[2],
    }
}
pub(super) fn correction_params(p: &BeautyParams) -> super::correction::CorrectionParams {
    super::correction::CorrectionParams {
        degrees: [p.repair[0], p.repair[1], 0., 0.],
    }
}
/// Exact tone_color.cpp outer gate. Passive high/low/keep-texture do not enable S3.
pub fn native_enabled(p: &BeautyParams) -> bool {
    [
        p.smooth[0],
        p.smooth[2],
        p.smooth[3],
        p.repair[0],
        p.repair[1],
        p.repair[2],
        p.repair[3],
        p.unify[0],
        p.unify[1],
        p.unify[2],
        p.face_hl[0],
        p.body_hl[0],
        p.moisturize[0],
        p.moisturize[1],
    ]
    .iter()
    .any(|v| v.abs() > 0.00001)
}
