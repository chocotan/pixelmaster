//! Keep the SDK's accepted mask identity and the rendered document in the same transaction.
use crate::masks::ai_local::{LocalAiMaskState, RasterSelection};
use crate::Session;
use anyhow::{ensure, Context, Result};
use pm_engine::{crop::CropSettings, RenderBackend};
use pm_render_contract::CustomMaskDocument;
use std::sync::{atomic::Ordering, MutexGuard};

fn mask_digest(
    document: &CustomMaskDocument,
    crop: Option<&CropSettings>,
    raster_digest: Option<[u8; 32]>,
) -> Result<[u8; 32]> {
    if document.slots.iter().all(|slot| slot.is_empty()) {
        return Ok([0; 32]);
    }
    let bytes = if let Some(content) = raster_digest {
        serde_json::to_vec(&(document, crop, content))?
    } else {
        serde_json::to_vec(&(document, crop))?
    };
    Ok(pm_cache::sha256_bytes(&bytes))
}

struct MaskPublisher<'a> {
    session: &'a Session,
    backend: &'a dyn RenderBackend,
    source: (u64, u64),
    edit: u64,
    rasters: RasterSelection,
}

impl<'a> MaskPublisher<'a> {
    fn capture(session: &'a Session, document: &CustomMaskDocument) -> Result<Self> {
        session.cancel.check()?;
        let backend = session.engine.as_deref().context("no photo loaded")?;
        let source = backend
            .source_identity()
            .context("custom mask source unavailable")?;
        let edit = session.retouch_revision.load(Ordering::Acquire);
        let rasters = session
            .mask_state()?
            .select(session.doc.source_version(), document)?;
        Ok(Self {
            session,
            backend,
            source,
            edit,
            rasters,
        })
    }

    fn current(&self, state: &LocalAiMaskState) -> Result<()> {
        ensure!(
            self.rasters.matches(state)
                && self.session.retouch_revision.load(Ordering::Acquire) == self.edit,
            "custom mask request superseded"
        );
        Ok(())
    }

    fn publish(self, document: CustomMaskDocument, crop: Option<CropSettings>) -> Result<()> {
        let digest = mask_digest(&document, crop.as_ref(), self.rasters.digest)?;
        let needs_analysis = document.requires_semantics() || document.requires_recomputable_ai();
        let upload = self
            .session
            .mask_state()?
            .needs_upload(self.source, &self.rasters);
        let packed = upload.then(|| self.rasters.pack()).transpose()?;
        let stamp = self.session.cancel.operation_stamp();
        let mut verified = false;
        let result = self.backend.publish_custom_masks(
            self.source,
            document,
            crop,
            packed.as_deref(),
            // The backend already holds its source lock. The short commit
            // check may only inspect the raster state and edit generation.
            &mut || self.session.cancel.with_current_operation_commit(&stamp, || {
                let state = self.session.mask_state()?;
                self.current(&state)?;
                verified = true;
                Ok(())
            }),
        );
        // Never take the plane lock while querying the backend. Its verify hook acquires
        // these locks in the opposite direction.
        let same_source = self.backend.source_identity() == Some(self.source);
        let mut state = self.session.mask_state()?;
        self.current(&state)?;
        if result.is_err() || !verified || !same_source {
            // A retry cannot depend on a backend that may have lost its residency.
            state.require_reupload();
            result?;
            ensure!(same_source, "custom mask source changed during publication");
            anyhow::bail!("backend did not verify custom mask publication");
        }
        // Cancellation after a successful swap belongs to the next request.
        state.acknowledge(self.source, &self.rasters);
        self.session
            .doc
            .custom_masks_need_analysis
            .store(needs_analysis, Ordering::Release);
        *self
            .session
            .doc
            .custom_masks_digest
            .lock()
            .unwrap_or_else(|p| p.into_inner()) = digest;
        self.session.retouch_revision.fetch_add(1, Ordering::AcqRel);
        Ok(())
    }
}

impl Session {
    fn mask_state(&self) -> Result<MutexGuard<'_, LocalAiMaskState>> {
        self.doc
            .local_ai
            .lock()
            .map_err(|_| anyhow::anyhow!("raster state poisoned"))
    }

    /// Publish only the planes used by this document. A failed submission leaves the last
    /// accepted document intact. An empty document still goes through the backend to clear it.
    pub fn apply_custom_masks(&self, document_json: &str, crop_json: Option<&str>) -> Result<bool> {
        let _lease = self.cancel.enter(None)?;
        let document: CustomMaskDocument = serde_json::from_str(document_json)?;
        document.validate()?;
        let crop = crop_json
            .filter(|s| !s.trim().is_empty())
            .map(serde_json::from_str)
            .transpose()?;
        let gate = self.mask_state()?.publication.clone();
        let _publication = gate
            .lock()
            .map_err(|_| anyhow::anyhow!("mask publication interrupted"))?;
        MaskPublisher::capture(self, &document)?.publish(document, crop)?;
        Ok(true)
    }

    /// Serialize identity verification and diagnostic readback with document swaps.
    pub(crate) fn applied_mask_overlay(
        &self,
        document: CustomMaskDocument,
        slot: u8,
        crop: &CropSettings,
    ) -> Result<Option<Vec<u8>>> {
        let gate = self.mask_state()?.publication.clone();
        let _publication = gate
            .lock()
            .map_err(|_| anyhow::anyhow!("mask publication interrupted"))?;
        self.cancel.check()?;
        let backend = self.engine.as_deref().context("no photo loaded")?;
        let source = backend
            .source_identity()
            .context("custom mask source unavailable")?;
        // Read the committed identity, not a possibly newer CPU candidate.
        // The backend owns the installed pixels, so no second alpha copy is needed.
        let raster_digest = self.mask_state()?.installed_digest(source)?;
        let applied = *self
            .doc
            .custom_masks_digest
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        ensure!(
            applied == mask_digest(&document, Some(crop), raster_digest)?
                || applied == mask_digest(&document, None, raster_digest)?,
            "custom mask overlay no longer matches the applied document"
        );
        self.cancel.check()?;
        backend.set_custom_mask_document_for_crop(document, Some(slot), None)
    }
}
