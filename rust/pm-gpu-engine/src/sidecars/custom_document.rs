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

/// Owns a candidate upload until the matching document has also been built.
struct RasterUpload {
    bytes: Arc<[u8]>,
    buffer: wgpu::Buffer,
    revision: u64,
}

enum DocumentAction<'a> {
    Existing {
        diagnostic: Option<u8>,
        transform: Option<AiTransform>,
    },
    Publish {
        packed: Option<&'a [u8]>,
        verify: &'a mut dyn FnMut() -> Result<()>,
    },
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
    fn stage_rasters(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        packed_planes: &[u8],
    ) -> Result<RasterUpload> {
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
        Ok(RasterUpload { bytes: host, buffer, revision })
    }

    fn install_rasters(&mut self, candidate: RasterUpload) {
        self.custom_rasters = Some(candidate.bytes);
        self.custom_rasters_gpu = Some(candidate.buffer);
        self.custom_rasters_revision = candidate.revision;
    }

    pub fn replace_custom_rasters(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        packed_planes: &[u8],
    ) -> Result<()> {
        let candidate = self.stage_rasters(ctx, pool, packed_planes)?;
        let replaced = self.custom_rasters_gpu.as_ref().map_or(0, wgpu::Buffer::size);
        let stale = self.custom.as_ref().filter(|c| c.requires_raster_planes())
            .map_or(0, CustomProducer::bytes);
        pool.reserve_sidecars(self.gpu_bytes() - replaced - stale + candidate.buffer.size())?;
        self.install_rasters(candidate);
        // Invalidate cached custom mask GPU bank if it uses raster planes.
        if let Some(CustomProducer::Document(doc)) = &mut self.custom {
            if doc.request.document.requires_raster_planes() {
                doc.resident = None;
            }
        }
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
        self.submit_document(ctx, pool, source, document, DocumentAction::Existing {
            diagnostic: diagnostic_slot,
            transform: diagnostic_transform,
        })
    }

    pub(super) fn publish_custom_masks(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        source: &SourcePyramid,
        document: CustomMaskDocument,
        packed: Option<&[u8]>,
        verify: &mut dyn FnMut() -> Result<()>,
    ) -> Result<()> {
        let had_ai = self.ai.gpu.is_some();
        let had_rasters = self.custom_rasters_gpu.is_some();
        let result = self.submit_document(ctx, pool, source, document, DocumentAction::Publish {
            packed, verify,
        });
        if result.is_err() {
            // The candidate buffers have dropped. Undo any residency acquired solely for this attempt.
            if !had_ai {
                self.ai.gpu = None;
            }
            if !had_rasters {
                self.custom_rasters_gpu = None;
            }
            pool.reserve_sidecars(self.gpu_bytes())?;
        }
        result.map(|_| ())
    }

    fn submit_document(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        source: &SourcePyramid,
        document: CustomMaskDocument,
        action: DocumentAction<'_>,
    ) -> Result<Option<Vec<u8>>> {
        let (diagnostic_slot, diagnostic_transform, packed) = match &action {
            DocumentAction::Existing { diagnostic, transform } => (*diagnostic, transform.clone(), None),
            DocumentAction::Publish { packed, .. } => (None, None, *packed),
        };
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
        let needs_ai = doc.request.document.requires_semantics();
        let needs_rasters = doc.request.document.requires_raster_planes();
        ensure!(packed.is_none() || needs_rasters, "document has no raster inputs");
        let raster_revision = if packed.is_some() {
            self.custom_rasters_revision.checked_add(1)
                .ok_or_else(|| anyhow::anyhow!("custom raster revision exhausted"))?
        } else {
            self.custom_rasters_revision
        };
        let prepared = doc.prepare(self.ai_revision, raster_revision)?;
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
        if needs_rasters && packed.is_none() {
            self.ensure_custom_rasters(ctx, pool)?;
            ensure!(self.custom_rasters_gpu.is_some(), "missing custom raster inputs");
        }
        let old = self.gpu_bytes();
        let candidate = packed.map(|bytes| self.stage_rasters(ctx, pool, bytes)).transpose()?;
        let staged = candidate.as_ref().map_or(0, |r| r.buffer.size());
        let raster_gpu = candidate.as_ref().map(|r| &r.buffer).or(self.custom_rasters_gpu.as_ref());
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
            old + staged + temporary_ai.as_ref().map_or(0, |ai| ai.allocated_bytes()),
            pass,
            &prepared,
            &doc.host,
            doc.encoding,
            doc.reader.as_ref(),
            semantics,
            if needs_rasters { raster_gpu } else { None },
        );
        if diagnostic {
            let overlay = result.map(|(_, overlay)| overlay);
            drop(temporary_ai);
            pool.reserve_sidecars(old)?;
            return overlay;
        }
        let (resident, overlay) = result?;
        let clear_rasters = !needs_rasters && matches!(&action, DocumentAction::Publish { .. });
        let previous = self.custom.as_ref().map_or(0, CustomProducer::bytes);
        let replaced = if candidate.is_some() || clear_rasters {
            self.custom_rasters_gpu.as_ref().map_or(0, wgpu::Buffer::size)
        } else {
            0
        };
        if let DocumentAction::Publish { verify, .. } = action {
            verify()?;
        }
        // All new buffers have already been charged alongside the current ones.
        // Shrink before swapping so that no fallible step follows publication.
        pool.reserve_sidecars(old - previous - replaced + staged + resident.bytes())?;
        if let Some(candidate) = candidate {
            self.install_rasters(candidate);
        } else if clear_rasters {
            self.custom_rasters_gpu = None;
            self.custom_rasters = None;
        }
        doc.resident = Some(resident);
        self.custom = Some(CustomProducer::Document(doc));
        self.revision = revision;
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
