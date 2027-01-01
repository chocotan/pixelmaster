//! Source-owned custom producers. Documents retain host input, never a CPU bank.
mod gpu;
#[cfg(test)]
mod tests;
use super::{
    masks::{upload_candidates, MaskSlot},
    publisher::{self, SidecarMaterial, VersionedPublisher},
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

/// A document can depend on new planes before either is accepted. Keep its
/// raster copy and GPU handle in one slot while the document is validated.
pub(super) struct RasterPlanes(Arc<[u8]>);
pub(super) type RasterSlot = VersionedPublisher<RasterPlanes>;

impl SidecarMaterial for RasterPlanes {
    type Resident = wgpu::Buffer;
    const NAME: &'static str = "custom raster";

    fn bytes(&self) -> u64 {
        self.0.len() as u64
    }

    fn upload(
        &self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        old_bytes: u64,
        _revision: u64,
    ) -> Result<Self::Resident> {
        super::buffers::upload(ctx, pool, old_bytes, &self.0, "custom mask raster plane pool")
    }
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
    /// Direct display may only borrow a bank with current dependencies.
    pub(super) fn is_current(&self, ai: u64, rasters: u64) -> bool {
        match self {
            Self::Bank(bank) => bank.gpu.is_some(),
            Self::Document(doc) => doc.resident.as_ref().is_some_and(|r| {
                (r.key.semantic_revision, r.key.raster_revision) == doc.dependencies(ai, rasters)
            }),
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
                    let replaced = doc.resident.as_ref().map_or(0, Resident::bytes);
                    publisher::settle(pool, old, replaced, resident.bytes())?;
                    doc.resident = Some(resident);
                }
            }
            _ => {}
        }
        Ok(())
    }
}
impl Document {
    fn dependencies(&self, ai: u64, rasters: u64) -> (u64, u64) {
        let document = &self.request.document;
        (
            if document.requires_semantics() { ai } else { 0 },
            if document.requires_raster_planes() { rasters } else { 0 },
        )
    }
    fn prepare(&self, ai_revision: u64, raster_revision: u64) -> Result<PreparedMask> {
        let (ai, rasters) = self.dependencies(ai_revision, raster_revision);
        PreparedMask::new_with_raster(&self.request, ai, rasters)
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
    ) -> Result<RasterSlot> {
        ensure!(self.source.is_some(), "custom raster planes require a loaded source");
        ensure!(
            packed_planes.len() >= 8 && packed_planes.len() % 4 == 0,
            "packed custom raster planes must be 4-byte aligned with at least an 8-byte header"
        );
        self.custom_rasters.stage(ctx, pool, self.gpu_bytes(), RasterPlanes(Arc::from(packed_planes)))
    }

    pub fn replace_custom_rasters(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        packed_planes: &[u8],
    ) -> Result<()> {
        // A direct update changes the visible bank only when the installed
        // document reads these planes. Cached local controls key on this serial.
        let stale = self.custom.as_ref().filter(|c| c.requires_raster_planes());
        let revision = if stale.is_some() {
            publisher::next_revision(self.revision, "sidecar")?
        } else {
            self.revision
        };
        let candidate = self.stage_rasters(ctx, pool, packed_planes)?;
        let replaced = self.custom_rasters.bytes() + stale.map_or(0, CustomProducer::bytes);
        publisher::settle(pool, self.gpu_bytes(), replaced, candidate.bytes())?;
        self.custom_rasters = candidate;
        if let Some(custom) = self.custom.as_mut().filter(|c| c.requires_raster_planes()) {
            custom.trim();
        }
        self.revision = revision;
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
        self.submit_document(ctx, pool, source, document, DocumentAction::Publish {
            packed, verify,
        }).map(|_| ())
    }

    fn submit_document(
        &mut self,
        ctx: &GpuContext,
        pool: &mut TexturePool,
        source: &SourcePyramid,
        document: CustomMaskDocument,
        action: DocumentAction<'_>,
    ) -> Result<Option<Vec<u8>>> {
        let diagnostic = matches!(&action, DocumentAction::Existing { diagnostic: Some(_), .. });
        let had_ai = self.ai.gpu.is_some();
        let had_rasters = self.custom_rasters.resident().is_some();
        let result = self.prepare_document(ctx, pool, source, document, action);
        if diagnostic || result.is_err() {
            // No diagnostic or failed edit may warm a previously trimmed bank.
            if !had_ai {
                self.ai.gpu = None;
            }
            if !had_rasters {
                self.custom_rasters.trim();
            }
            pool.reserve_sidecars(self.gpu_bytes())?;
        }
        result
    }

    fn prepare_document(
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
            publisher::next_revision(self.revision, "sidecar")?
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
            self.custom_rasters.next_revision()?
        } else {
            self.custom_rasters.revision()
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
                        return gpu::render_overlay(ctx, pool, old, pass, &prepared, resident);
                    }
                }
            }
        }
        if needs_ai {
            self.ensure_ai(ctx, pool)?;
        }
        if needs_rasters && packed.is_none() {
            self.custom_rasters.ensure_resident(ctx, pool, self.gpu_bytes())?;
            ensure!(self.custom_rasters.resident().is_some(), "missing custom raster inputs");
        }
        let old = self.gpu_bytes();
        let candidate = packed.map(|bytes| self.stage_rasters(ctx, pool, bytes)).transpose()?;
        let staged = candidate.as_ref().map_or(0, RasterSlot::bytes);
        let raster_gpu = candidate.as_ref().unwrap_or(&self.custom_rasters).resident();
        let semantics = needs_ai.then(|| self.ai.packed());
        let pass = self.custom_pass.get_or_insert_with(|| {
            let p = crate::aux::custom_mask::CustomMaskPass::new_cached(
                &ctx.device,
                ctx.pipeline_cache(),
            );
            ctx.mark_pipeline_cache_dirty();
            p
        });
        let (resident, overlay) = gpu::generate(
            ctx,
            pool,
            old + staged,
            pass,
            &prepared,
            &doc.host,
            doc.encoding,
            doc.reader.as_ref(),
            semantics,
            if needs_rasters { raster_gpu } else { None },
        )?;
        if diagnostic {
            return Ok(overlay);
        }
        let clear_rasters = !needs_rasters && matches!(&action, DocumentAction::Publish { .. });
        let previous = self.custom.as_ref().map_or(0, CustomProducer::bytes);
        let replaced = if candidate.is_some() || clear_rasters {
            self.custom_rasters.bytes()
        } else {
            0
        };
        ctx.check_cancellation()?;
        if let DocumentAction::Publish { verify, .. } = action {
            verify()?;
        }
        // All new buffers have already been charged alongside the current ones.
        // Shrink before swapping so that no fallible step follows publication.
        publisher::settle(pool, old, previous + replaced, staged + resident.bytes())?;
        if let Some(candidate) = candidate {
            self.custom_rasters = candidate;
        } else if clear_rasters {
            self.custom_rasters.discard_material();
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
