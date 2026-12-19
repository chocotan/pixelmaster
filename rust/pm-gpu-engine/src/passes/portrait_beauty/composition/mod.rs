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
pub use node::{sidecar_hash, sidecar_hash_with_canvas, sidecar_hash_with_hlf, CompositionNode};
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
    pub hlf_mask: Option<&'a wgpu::Texture>,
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
        if let Some(hlf) = self.hlf_mask {
            resources::texture(device, hlf)?;
            ensure!(
                hlf.format() == wgpu::TextureFormat::Rgba8Unorm
                    && hlf.usage().contains(wgpu::TextureUsages::TEXTURE_BINDING),
                "S3 face HLF mask must be sampleable RGBA8Unorm"
            );
        }
        if p.smooth[0] > 0. || p.smooth[2] > 0. {
            if let Some(bank) = self.semantics {
                let [w, h] = bank.extent;
                let bytes = u64::from(w) * u64::from(h) * pm_render_contract::semantics::BANK_STRIDE as u64;
                ensure!(
                    w > 0
                        && h > 0
                        && w.max(h) <= pm_render_contract::MAX_SOURCE_DIMENSION
                        && bank.buffer.size() == bytes
                        && bytes <= u64::from(device.limits().max_storage_buffer_binding_size)
                        && bytes <= device.limits().max_buffer_size
                        && bank.buffer.usage().contains(wgpu::BufferUsages::STORAGE),
                    "S3 surface semantic bank extent/byte count/usage/device bounds mismatch"
                );
            }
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
/// True when `face_hl_smooth` and/or `body_hl_smooth` are the only active native S3 effects.
pub fn is_hlf_only_params(p: &BeautyParams) -> bool {
    (p.face_hl[0] > 0.00001 || p.body_hl[0] > 0.00001)
        && [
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
            p.moisturize[0],
            p.moisturize[1],
        ]
        .iter()
        .all(|v| v.abs() <= 0.00001)
}
/// Whether the per-person ROI plan contains any region the active HLF controls will process.
/// Legacy full-frame fallbacks (no ROI sidecar, or Body without a Face+Body atlas) always have work.
pub fn hlf_has_work(p: &BeautyParams, plan: &super::hlf_math::FaceHlfPlan) -> bool {
    use pm_render_contract::semantics::HlfRegionKind;
    let super::hlf_math::FaceHlfPlan::PerFaceRoi { regions, body_planned, .. } = plan else { return true };
    let face_work = p.face_hl[0] > 0. && regions.iter().any(|r| r.kind == HlfRegionKind::Face);
    let body_work = p.body_hl[0] > 0.
        && (!*body_planned || regions.iter().any(|r| r.kind == HlfRegionKind::Body));
    face_work || body_work
}
