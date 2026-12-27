//! Source-owned custom producers. Documents retain host input, never a CPU bank.
mod gpu;
#[cfg(test)]
mod tests;
use super::{
    masks::{upload_candidates, MaskSlot},
    SidecarStore,
};
use crate::{
    aux::{
        custom_mask::{MaskKey, PreparedMask},
        local_controls::PackedMask,
    },
    passes::s0_source_pyramid::SourcePyramid,
    texture_pool::TexturePool,
    GpuContext,
};
use anyhow::{ensure, Result};
use pm_render_contract::{AiTransform, CustomMaskDocument, CustomMaskRequest, SourceEncoding};
use std::sync::Arc;

pub(super) enum CustomProducer {
    Bank(MaskSlot),
    Document(Document),
}
pub(super) struct Document {
    request: CustomMaskRequest,
    host: Arc<[u8]>,
    reader: Option<crate::passes::s0_source_pyramid::SharedSourceReader>,
    encoding: SourceEncoding,
    pub(super) resident: Option<Resident>,
}
pub(super) struct Resident {
    pub(super) key: MaskKey,
    buffer: wgpu::Buffer,
    metadata: crate::aux::local_controls::MaskMetadata,
}
impl Resident {
    pub(super) fn bytes(&self) -> u64 { self.buffer.size() }
}
impl CustomProducer {
    pub(super) fn take_document_cache(&mut self) -> Option<Resident> {
        match self { Self::Document(doc) => doc.resident.take(), Self::Bank(_) => None }
    }
    pub(super) fn restore_document_cache(&mut self, saved: Option<Resident>) {
        if let Self::Document(doc) = self { doc.resident = saved; }
    }
    pub(super) fn retained_host_bytes(&self,source:&Arc<[u8]>)->u64 {
        let host=match self {Self::Bank(bank)=>&bank.host,Self::Document(doc)=>&doc.host};
        if Arc::ptr_eq(source,host){0}else{host.len()as u64}
    }
    pub fn bytes(&self) -> u64 {
        match self {
            Self::Bank(bank) => bank.bytes(),
            Self::Document(doc) => doc.resident.as_ref().map_or(0, |r| r.buffer.size()),
        }
    }
    pub fn trim(&mut self) {
        match self {
            Self::Bank(bank) => bank.gpu = None,
            Self::Document(doc) => doc.resident = None,
        }
    }
    pub fn packed(&self) -> PackedMask<'_> {
        match self {
            Self::Bank(bank) => bank.packed(),
            Self::Document(doc) => {
                let resident = doc.resident.as_ref().expect("resident custom document");
                PackedMask {
                    buffer: &resident.buffer,
                    metadata: resident.metadata,
                    byte_len: resident
                        .metadata
                        .byte_len()
                        .expect("validated document extent"),
                }
            }
        }
    }
    pub(super) fn requires_raster_planes(&self) -> bool {
        match self {
            Self::Bank(_) => false,
            Self::Document(doc) => doc.request.document.requires_raster_planes(),
        }
    }
    pub fn ensure(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        old: u64,
        ai: &MaskSlot,
        ai_revision: u64,
        rasters: Option<&wgpu::Buffer>,
        raster_revision: u64,
        pass: &crate::aux::custom_mask::CustomMaskPass,
    ) -> Result<()> {
        match self {
            Self::Bank(bank) if bank.gpu.is_none() => {
                bank.gpu = Some(upload_candidates(ctx, pool, old, &[bank])?.remove(0));
            }
            Self::Document(doc) => {
                let prepared = doc.prepare(ai_revision, raster_revision)?;
                if doc
                    .resident
                    .as_ref()
                    .is_none_or(|r| r.key != prepared.key())
                {
                    let semantics = doc
                        .request
                        .document
                        .requires_semantics()
                        .then(|| ai.packed());
                    let (resident, _) = gpu::generate(
                        ctx,
                        pool,
                        old,
                        pass,
                        &prepared,
                        &doc.host,
                        doc.encoding,
                        doc.reader.as_ref(),
                        semantics,
                        rasters,
                    )?;
                    doc.resident = Some(resident);
                }
            }
            _ => {}
        }
        Ok(())
    }
}
impl Document {
    fn prepare(&self, ai_revision: u64, raster_revision: u64) -> Result<PreparedMask> {
        PreparedMask::new_with_raster(
            &self.request,
            if self.request.document.requires_semantics() {
                ai_revision
            } else {
                0
            },
            if self.request.document.requires_raster_planes() {
                raster_revision
            } else {
                0
            },
        )
    }
}
impl SidecarStore {
    pub(crate) fn rebind_raw_document(&mut self,source:&SourcePyramid,pool:&mut TexturePool) {
        if let Some(CustomProducer::Document(doc))=&mut self.custom {
            doc.host=source.host.clone();doc.reader=source.reader_backing();doc.encoding=source.encoding;
            doc.resident=None;
            pool.reserve_sidecars(self.gpu_bytes()).expect("dropping old custom residency only reduces its charge");
        }
    }
    pub fn replace_custom_rasters(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        packed_planes: &[u8],
    ) -> Result<()> {
        ensure!(self.source.is_some(), "custom raster planes require a loaded source");
        ensure!(
            packed_planes.len() >= 8 && packed_planes.len() % 4 == 0,
            "packed custom raster planes must be 4-byte aligned with at least an 8-byte header"
        );
        let revision = self
            .custom_rasters_revision
            .checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("custom raster revision exhausted"))?;
        let host: Arc<[u8]> = Arc::from(packed_planes);
        let buffer = super::buffers::upload(
            ctx,
            pool,
            self.gpu_bytes(),
            &host,
            "custom mask raster plane pool",
        )?;
        self.custom_rasters = Some(host);
        self.custom_rasters_gpu = Some(buffer);
        self.custom_rasters_revision = revision;
        // Invalidate cached custom mask GPU bank if it uses raster planes.
        if let Some(CustomProducer::Document(doc)) = &mut self.custom {
            if doc.request.document.requires_raster_planes() {
                doc.resident = None;
            }
        }
        pool.reserve_sidecars(self.gpu_bytes())?;
        Ok(())
    }
    pub(super) fn ensure_custom_rasters(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
    ) -> Result<()> {
        if self.custom_rasters_gpu.is_none() {
            if let Some(host) = &self.custom_rasters {
                let buffer = super::buffers::upload(
                    ctx,
                    pool,
                    self.gpu_bytes(),
                    host,
                    "custom mask raster plane pool residency",
                )?;
                self.custom_rasters_gpu = Some(buffer);
            }
        }
        Ok(())
    }
    pub fn replace_document(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        source: &SourcePyramid,
        document: CustomMaskDocument,
        diagnostic_slot: Option<u8>,
        diagnostic_transform: Option<AiTransform>,
    ) -> Result<Option<Vec<u8>>> {
        ensure!(
            self.source == Some(source.identity),
            "custom document belongs to another source revision"
        );
        let diagnostic = diagnostic_slot.is_some();
        let revision = if diagnostic {
            self.revision.max(1) // Requests require a nonzero revision, even before first publication.
        } else {
            self.revision.checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("sidecar revision exhausted"))?
        };
        let mut doc = Document {
            request: CustomMaskRequest {
                source_id: source.identity.0,
                source_revision: source.identity.1,
                mask_revision: revision,
                source_width: source.width,
                source_height: source.height,
                document,
                diagnostic_slot,
                diagnostic_transform,
            },
            host: source.host.clone(),
            reader: source.reader_backing(),
            encoding: source.encoding,
            resident: None,
        };
        let prepared = doc.prepare(self.ai_revision, self.custom_rasters_revision)?;
        let needs_ai = doc.request.document.requires_semantics();
        let needs_rasters = doc.request.document.requires_raster_planes();
        prepared.resource_plan_with_length(needs_ai.then_some(self.ai.metadata), Some(self.ai.host.len() as u64))?;
        let old = self.gpu_bytes();
        // Fast path: when a diagnostic overlay matches the already-resident GPU bank,
        // skip CPU source gather and custom rasterization and run only the overlay readback pass.
        if diagnostic {
            if let Some(CustomProducer::Document(existing)) = &self.custom {
                if let Some(resident) = &existing.resident {
                    let k = prepared.key();
                    if resident.key.source_id == k.source_id
                        && resident.key.source_revision == k.source_revision
                        && resident.key.semantic_revision == k.semantic_revision
                        && resident.key.raster_revision == k.raster_revision
                        && resident.key.controls_hash == k.controls_hash
                        && resident.metadata.width == prepared.metadata().width
                        && resident.metadata.height == prepared.metadata().height
                        && resident.metadata.channels >= prepared.metadata().channels
                    {
                        let pass = self.custom_pass.get_or_insert_with(|| {
                            let p = crate::aux::custom_mask::CustomMaskPass::new_cached(
                                &ctx.device,
                                ctx.pipeline_cache(),
                            );
                            ctx.mark_pipeline_cache_dirty();
                            p
                        });
                        let overlay = gpu::render_overlay(ctx, pool, old, pass, &prepared, resident);
                        pool.reserve_sidecars(old)?;
                        return overlay;
                    }
                }
            }
        }
        if needs_ai && !diagnostic {
            self.ensure_ai(ctx, pool)?;
        }
        if needs_rasters {
            self.ensure_custom_rasters(ctx, pool)?;
        }
        let old = self.gpu_bytes();
        // A diagnostic after trim must not repopulate the semantic cache either.
        let temporary_ai = if needs_ai && self.ai.gpu.is_none() {
            Some(upload_candidates(ctx, pool, old, &[&self.ai])?.remove(0))
        } else {
            None
        };
        let semantics = needs_ai.then(|| {
            temporary_ai.as_ref().map_or_else(|| self.ai.packed(), |ai| ai.as_mask())
        });
        let pass = self.custom_pass.get_or_insert_with(|| {
            let p = crate::aux::custom_mask::CustomMaskPass::new_cached(
                &ctx.device,
                ctx.pipeline_cache(),
            );
            ctx.mark_pipeline_cache_dirty();
            p
        });
        let result = gpu::generate(
            ctx,
            pool,
            old + temporary_ai.as_ref().map_or(0, |ai| ai.allocated_bytes()),
            pass,
            &prepared,
            &doc.host,
            doc.encoding,
            doc.reader.as_ref(),
            semantics,
            needs_rasters.then(|| self.custom_rasters_gpu.as_ref()).flatten(),
        );
        if diagnostic {
            let overlay = result.map(|(_, overlay)| overlay);
            drop(temporary_ai);
            pool.reserve_sidecars(old)?;
            return overlay;
        }
        let (resident, overlay) = result?;
        doc.resident = Some(resident);
        self.custom = Some(CustomProducer::Document(doc));
        self.revision = revision;
        pool.reserve_sidecars(self.gpu_bytes())?;
        Ok(overlay)
    }
    pub(super) fn ensure_ai(&mut self, ctx: &GpuContext, pool: &mut TexturePool) -> Result<()> {
        if self.ai.gpu.is_none() {
            self.ai.gpu =
                Some(upload_candidates(ctx, pool, self.gpu_bytes(), &[&self.ai])?.remove(0));
        }
        Ok(())
    }
}
