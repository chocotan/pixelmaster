//! Source-owned sidecar host material, revisions, residency and transactional replacement.
mod snapshot;
pub(crate) mod private_file_cache;
mod buffers;
mod custom_document;
mod engine;
mod local_color;
mod masks;
pub(crate) mod optical_lut;
mod person_mask;
pub(crate) mod portrait;
mod portrait_pose;
pub(crate) mod relight;
pub(crate) mod repair;
mod warp_engine;
#[cfg(test)]
#[path = "../../tests/warp_build/product_lifecycle.rs"]
mod warp_product_tests;
mod warp_runtime;
use crate::{
    aux::local_controls::{MaskMetadata, PackedMask},
    texture_pool::TexturePool,
    GpuContext,
};
use anyhow::{ensure, Result};
use custom_document::CustomProducer;
use masks::{reclaim_committed, reclaim_plan, upload_candidates, MaskSlot};

pub(crate) struct LocalProGradingBindings {
    pub records: std::sync::Arc<[crate::passes::local_pro_grading::ProGradingRecordGpu]>,
    pub lut_data: std::sync::Arc<[[f32; 4]]>,
    pub ai_masks: wgpu::Buffer,
    pub custom_masks: wgpu::Buffer,
    pub ai_metadata: [u32; 4],
    pub custom_metadata: [u32; 4],
    pub version: u64,
}

pub(crate) struct SidecarStore {
    source: Option<(u64, u64)>,
    revision: u64,
    ai: MaskSlot,
    ai_revision: u64,
    person: person_mask::PersonMask,
    portrait: portrait::PortraitStore,
    eyelight: Option<std::sync::Arc<pm_render_contract::eye_material::EyelightBank>>,
    eye_highlight: Option<std::sync::Arc<pm_render_contract::eye_highlight::EyeHighlightBank>>,
    custom: Option<CustomProducer>,
    custom_pass: Option<crate::aux::custom_mask::CustomMaskPass>,
    custom_rasters: Option<std::sync::Arc<[u8]>>,
    custom_rasters_gpu: Option<wgpu::Buffer>,
    custom_rasters_revision: u64,
    color: local_color::ColorStore,
    pro_grading_records: std::sync::Arc<[crate::passes::local_pro_grading::ProGradingRecordGpu]>,
    pro_grading_luts: std::sync::Arc<[[f32; 4]]>,
    pro_grading_revision: u64,
    warp: warp_runtime::WarpRuntime,
    optical: optical_lut::OpticalLutSlot,
    relight: relight::RelightSidecarSlot,
    repair: repair::RepairStore,
}
impl Default for SidecarStore {
    fn default() -> Self {
        Self {
            source: None,
            revision: 0,
            ai: MaskSlot::fallback(),
            ai_revision: 0,
            person: person_mask::PersonMask::default(),
            portrait: portrait::PortraitStore::default(),
            eyelight: None,
            eye_highlight: None,
            custom: None,
            custom_pass: None,
            custom_rasters: None,
            custom_rasters_gpu: None,
            custom_rasters_revision: 0,
            color: local_color::ColorStore::default(),
            pro_grading_records: std::sync::Arc::from([]),
            pro_grading_luts: std::sync::Arc::from([]),
            pro_grading_revision: 0,
            warp: warp_runtime::WarpRuntime::default(),
            optical: optical_lut::OpticalLutSlot::default(),
            relight: relight::RelightSidecarSlot::default(),
            repair: repair::RepairStore::default(),
        }
    }
}
impl SidecarStore {
    pub fn revision(&self) -> ((u64, u64), u64) {
        (self.source.unwrap_or_default(), self.revision)
    }
    pub fn gpu_bytes(&self) -> u64 {
        self.ai.bytes()
            + self.portrait.bytes()
            + self.custom.as_ref().map_or(0, CustomProducer::bytes)
            + self.custom_rasters_gpu.as_ref().map_or(0, wgpu::Buffer::size)
            + self.color.bytes()
            + self.optical.bytes()
            + self.relight.bytes()
            + self.repair.bytes()
    }
    pub fn reset(&mut self, source: (u64, u64), pool: &mut TexturePool) -> Result<()> {
        self.trim(pool)?;
        self.warp.slot.reset(source.0, pool)?;
        self.optical.reset();
        self.relight.reset();
        self.source = Some(source);
        self.revision = 0;
        self.ai = MaskSlot::fallback();
        self.ai_revision = 0;
        self.person = person_mask::PersonMask::default();
        self.portrait = portrait::PortraitStore::default();
        self.eyelight = None;
        self.eye_highlight = None;
        self.custom = None;
        self.custom_rasters = None;
        self.custom_rasters_gpu = None;
        self.custom_rasters_revision = 0;
        self.color = local_color::ColorStore::default();
        self.pro_grading_records = std::sync::Arc::from([]);
        self.pro_grading_luts = std::sync::Arc::from([]);
        self.pro_grading_revision = 0;
        self.repair = repair::RepairStore::default();
        Ok(())
    }
    pub fn trim(&mut self, pool: &mut TexturePool) -> Result<()> {
        self.person.trim(pool);
        self.portrait.trim();
        self.warp.slot.trim(pool);
        self.optical.trim();
        self.relight.trim();
        self.color.trim();
        self.repair.gpu = None;
        self.ai.gpu = None;
        if let Some(custom) = &mut self.custom {
            custom.trim();
        }
        self.custom_rasters_gpu = None;
        pool.reserve_sidecars(0)
    }
    fn pending_mask_bytes(&self) -> u64 {
        self.ai.pending_bytes() + self.portrait.pending_mask_bytes()
            + match &self.custom {
                Some(CustomProducer::Bank(bank)) => bank.pending_bytes(),
                _ => 0,
            }
    }
    #[cfg(test)]
    pub fn replace(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        metadata: MaskMetadata,
        bytes: &[u8],
        custom: bool,
    ) -> Result<()> {
        self.replace_cached(ctx, pool, metadata, bytes, custom, None)
    }
    pub(super) fn replace_cached(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        metadata: MaskMetadata,
        bytes: &[u8],
        custom: bool,
        cache: Option<&mut crate::graph::cache::NodeHashCache>,
    ) -> Result<()> {
        ensure!(self.source.is_some(), "mask bank requires a loaded source");
        ensure!(
            custom || matches!(metadata.channels, 1 | 20 | 48 | 68 | 69),
            "local mask bank layout requires 1, 20, 48, 68 or ROI1 layout"
        );
        let required = (bytes.len() as u64).div_ceil(4)*4;
        ensure!(
            required <= u64::from(ctx.device.limits().max_storage_buffer_binding_size)
                && required <= ctx.device.limits().max_buffer_size,
            "mask exceeds adapter storage capacity"
        );
        let mut candidate = MaskSlot::candidate(metadata, bytes, custom)?;
        let revision = self
            .revision
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("sidecar revision exhausted"))?;
        let ai_revision = if custom {
            self.ai_revision
        } else {
            self.ai_revision
                .checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("AI mask revision exhausted"))?
        };
        let old = self.gpu_bytes();
        let replaced_pending = if custom {
            match &self.custom {
                Some(CustomProducer::Bank(bank)) => bank.pending_bytes(),
                _ => 0,
            }
        } else { self.ai.pending_bytes() };
        let person_bytes = if custom { 0 } else { self.person.replacement_bytes(ctx, metadata)? };
        let reclaim = reclaim_plan(pool, cache.as_deref(), old,
            required + self.pending_mask_bytes() - replaced_pending + person_bytes)?;
        if reclaim > 0 {
            ctx.check()?;
            // Host publication already supports lazy residency after trim; never evict on upload failure.
            if custom {
                self.custom = Some(CustomProducer::Bank(candidate));
            } else {
                self.ai = candidate;
                self.ai_revision = ai_revision;
                self.person.commit(Default::default(), pool);
            }
            self.revision = revision;
            pool.reserve_sidecars(self.gpu_bytes()).expect("host commit only releases residency");
            reclaim_committed(cache, pool, reclaim);
            return Ok(());
        }
        candidate.gpu = Some(upload_candidates(ctx, pool, old, &[&candidate])?.remove(0));
        let person = if custom {
            None
        } else {
            match self
                .person
                .candidate(ctx, pool, self.source.unwrap(), ai_revision, &candidate, &self.warp.slot)
            {
                Ok(person) => Some(person),
                Err(error) => {
                    pool.reserve_sidecars(old)?;
                    return Err(error);
                }
            }
        };
        if custom {
            self.custom = Some(CustomProducer::Bank(candidate));
        } else {
            self.ai = candidate;
            self.ai_revision = ai_revision;
            self.person.commit(person.unwrap(), pool);
        }
        self.revision = revision;
        pool.reserve_sidecars(self.gpu_bytes())?;
        Ok(())
    }
    pub fn ensure_resident(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        source: (u64, u64),
    ) -> Result<()> {
        ensure!(
            self.source == Some(source),
            "sidecars belong to another source revision"
        );
        self.ensure_ai(ctx, pool)?;
        if self.custom.as_ref().is_some_and(CustomProducer::requires_raster_planes) {
            self.ensure_custom_rasters(ctx, pool)?;
        }
        let old = self.gpu_bytes();
        if let Some(custom) = &mut self.custom {
            let pass = self.custom_pass.get_or_insert_with(|| {
                let p = crate::aux::custom_mask::CustomMaskPass::new_cached(
                    &ctx.device,
                    ctx.pipeline_cache(),
                );
                ctx.mark_pipeline_cache_dirty();
                p
            });
            custom.ensure(
                ctx,
                pool,
                old,
                &self.ai,
                self.ai_revision,
                self.custom_rasters_gpu.as_ref(),
                self.custom_rasters_revision,
                pass,
            )?;
        }
        pool.reserve_sidecars(self.gpu_bytes())?;
        Ok(())
    }
    pub(crate) fn release_mask_banks(&mut self, pool: &mut TexturePool) -> Result<()> {
        self.ai.gpu = None;
        if let Some(custom) = &mut self.custom {
            custom.trim();
        }
        self.custom_rasters_gpu = None;
        pool.reserve_sidecars(self.gpu_bytes())
    }
    pub(crate) fn resident_ai(&self) -> Option<PackedMask<'_>> {
        self.ai.gpu.as_ref().map(|gpu| gpu.as_mask())
    }
    pub fn replace_local_pro_grading(
        &mut self,
        records: Vec<crate::passes::local_pro_grading::ProGradingRecordGpu>,
        lut_data: Vec<[f32; 4]>,
    ) {
        self.pro_grading_records = std::sync::Arc::from(records);
        self.pro_grading_luts = std::sync::Arc::from(lut_data);
        self.pro_grading_revision = self.pro_grading_revision.wrapping_add(1).max(1);
    }

    pub(crate) fn local_pro_grading_bindings(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        source: (u64, u64),
        direct: bool,
    ) -> Result<Option<LocalProGradingBindings>> {
        if self.pro_grading_records.is_empty() {
            return Ok(None);
        }
        if direct {
            ensure!(
                self.resident_ai().is_some(),
                "display requires resident masks for local pro grading"
            );
        } else {
            self.ensure_resident(ctx, pool, source)?;
        }
        let (ai, custom) = self.masks();
        let fallback = custom.unwrap_or(ai);
        let ai_metadata = [
            ai.metadata.width,
            ai.metadata.height,
            ai.metadata.channels,
            u32::from(ai.metadata.is_semantic()),
        ];
        let custom_metadata = custom
            .map(|m| [m.metadata.width, m.metadata.height, m.metadata.channels, 1])
            .unwrap_or([1, 1, 1, 0]);
        let version = crate::graph::node::fingerprint(&(
            source,
            self.revision(),
            self.pro_grading_revision,
        ));
        Ok(Some(LocalProGradingBindings {
            records: self.pro_grading_records.clone(),
            lut_data: self.pro_grading_luts.clone(),
            ai_masks: ai.buffer.clone(),
            custom_masks: fallback.buffer.clone(),
            ai_metadata,
            custom_metadata,
            version,
        }))
    }

    pub fn masks(&self) -> (PackedMask<'_>, Option<PackedMask<'_>>) {
        (
            self.ai.packed(),
            self.custom.as_ref().map(CustomProducer::packed),
        )
    }
}

#[cfg(test)]
#[path = "../../tests/local_product/rollback.rs"]
mod tests;
