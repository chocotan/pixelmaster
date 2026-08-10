use crate::HalideClient;
use anyhow::{bail, Result};
use pm_render_contract::{
    RendererState, RevisionSnapshot, SealedMemfd, SidecarKind, SourceEncoding, SourceMetadata,
    WireWorkerState,
};
use std::path::Path;
use std::sync::{Mutex, MutexGuard};

pub struct HalideEngine {
    client: Mutex<HalideClient>,
    latest_desired: Mutex<Option<RevisionSnapshot>>,
}

impl HalideEngine {
    pub fn spawn(worker_path: impl AsRef<Path>) -> Result<Self> {
        Ok(Self {
            client: Mutex::new(HalideClient::spawn(worker_path)?),
            latest_desired: Mutex::new(None),
        })
    }

    pub fn state(&self) -> Result<RendererState> {
        Ok(self.client()?.state())
    }

    pub fn active_snapshot(&self) -> Result<Option<RevisionSnapshot>> {
        Ok(self.client()?.active_snapshot())
    }

    pub fn worker_pid(&self) -> Result<u32> {
        Ok(self.client()?.worker_pid())
    }

    pub fn last_recovery_code(&self) -> Result<Option<pm_render_contract::ErrorCode>> {
        Ok(self.client()?.last_recovery_code())
    }

    pub fn load_source(&self, mapping: SealedMemfd, snapshot: RevisionSnapshot) -> Result<()> {
        self.load_source_with_contract(
            mapping,
            snapshot,
            SourceEncoding::GammaSrgb,
            SourceMetadata::default(),
        )
    }

    pub fn load_source_with_contract(
        &self,
        mapping: SealedMemfd,
        snapshot: RevisionSnapshot,
        encoding: SourceEncoding,
        metadata: SourceMetadata,
    ) -> Result<()> {
        self.client()?
            .load_source(mapping, snapshot, encoding, metadata)?;
        *self.desired_snapshot()? = Some(snapshot);
        Ok(())
    }

    /// Development-only U3 entry point. Product rendering remains on `Engine::render_rgba`
    /// until the U7 cutover.
    pub fn load_decoded_source(
        &self,
        decoded: &crate::DecodedImage,
        snapshot: RevisionSnapshot,
    ) -> Result<()> {
        if decoded.width == 0
            || decoded.height == 0
            || decoded.pixels_f16.len()
                != usize::try_from(u64::from(decoded.width) * u64::from(decoded.height) * 8)?
        {
            anyhow::bail!("decoded source does not match packed RGBA-f16 bounds");
        }
        let descriptor = pm_render_contract::MappingDescriptor::tight(
            pm_render_contract::MappingRole::Source,
            pm_render_contract::ElementType::F16,
            decoded.width,
            decoded.height,
            4,
            snapshot.source_id,
            snapshot.source_revision,
        )?;
        let mapping =
            SealedMemfd::create("pm-halide-decoded-source", descriptor, &decoded.pixels_f16)?;
        let metadata = decoded
            .as_shot_wb
            .map_or_else(SourceMetadata::default, |white_balance| SourceMetadata {
                as_shot_kelvin: Some(white_balance.kelvin),
                as_shot_tint: Some(white_balance.tint),
            });
        self.load_source_with_contract(mapping, snapshot, decoded.encoding, metadata)
    }

    /// Development-only source-only preview used by U3 integration tests.
    pub fn render_source_frame(
        &self,
        snapshot: RevisionSnapshot,
        extent: pm_render_contract::RenderExtent,
    ) -> Result<pm_render_contract::ReadOnlyMapping> {
        self.request_frame(snapshot, extent)
    }

    pub fn prepare_ai_input(
        &self,
        model: pm_render_contract::TensorModel,
        source_analysis_revision: u64,
        tensor_revision: u64,
        ai_revision: u64,
        auxiliary_revision: u64,
        transform: pm_render_contract::AiTransform,
    ) -> Result<crate::PreparedAiInput> {
        self.client()?.prepare_ai_input(
            model,
            source_analysis_revision,
            tensor_revision,
            ai_revision,
            auxiliary_revision,
            transform,
        )
    }

    pub fn postprocess_ai_output(
        &self,
        transaction: pm_render_contract::AiTransaction,
        output: pm_render_contract::SealedTensorBundle,
    ) -> Result<crate::HalideAiArtifact> {
        self.client()?.postprocess_ai_output(transaction, output)
    }

    pub fn cancel_ai_transaction(
        &self,
        transaction: pm_render_contract::AiTransaction,
        reason: pm_render_contract::AiDiscardReason,
    ) -> Result<()> {
        self.client()?.cancel_ai_transaction(transaction, reason)
    }

    pub fn load_sidecar(&self, kind: SidecarKind, mapping: SealedMemfd) -> Result<()> {
        self.client()?.load_sidecar(kind, mapping)
    }

    pub fn request_frame(
        &self,
        snapshot: RevisionSnapshot,
        extent: pm_render_contract::RenderExtent,
    ) -> Result<pm_render_contract::ReadOnlyMapping> {
        self.request_latest(snapshot, |client| client.request_frame(snapshot, extent))
    }

    pub fn request_export_tile(
        &self,
        snapshot: RevisionSnapshot,
        extent: pm_render_contract::RenderExtent,
    ) -> Result<pm_render_contract::ReadOnlyMapping> {
        self.request_latest(snapshot, |client| {
            client.request_export_tile(snapshot, extent)
        })
    }

    pub fn request_export_region(
        &self,
        snapshot: RevisionSnapshot,
        region: pm_render_contract::RenderRegion,
    ) -> Result<pm_render_contract::ReadOnlyMapping> {
        self.request_latest(snapshot, |client| {
            client.request_export_region(snapshot, region)
        })
    }

    pub fn health(&self) -> Result<(WireWorkerState, Option<u64>)> {
        self.client()?.health()
    }

    pub fn automatic_restart_and_replay(&self) -> Result<pm_render_contract::FailureAction> {
        self.client()?.record_failure_and_restart()
    }

    pub fn explicit_retry(&self) -> Result<()> {
        self.client()?.explicit_retry()
    }

    fn request_latest<F>(
        &self,
        snapshot: RevisionSnapshot,
        request: F,
    ) -> Result<pm_render_contract::ReadOnlyMapping>
    where
        F: FnOnce(&mut HalideClient) -> Result<pm_render_contract::ReadOnlyMapping>,
    {
        self.mark_desired(snapshot)?;
        let mapping = {
            let mut client = self.client()?;
            request(&mut client)?
        };
        if *self.desired_snapshot()? != Some(snapshot) {
            bail!("completed Halide frame was superseded by a newer desired snapshot");
        }
        Ok(mapping)
    }

    fn mark_desired(&self, snapshot: RevisionSnapshot) -> Result<()> {
        snapshot.validate()?;
        let mut desired = self.desired_snapshot()?;
        if let Some(current) = *desired {
            if snapshot != current {
                snapshot.validate_successor_of(current)?;
                *desired = Some(snapshot);
            }
        } else {
            *desired = Some(snapshot);
        }
        Ok(())
    }

    fn desired_snapshot(&self) -> Result<MutexGuard<'_, Option<RevisionSnapshot>>> {
        self.latest_desired
            .lock()
            .map_err(|_| anyhow::anyhow!("Halide desired-snapshot lock is poisoned"))
    }

    fn client(&self) -> Result<MutexGuard<'_, HalideClient>> {
        self.client
            .lock()
            .map_err(|_| anyhow::anyhow!("Halide worker client lock is poisoned"))
    }
}
