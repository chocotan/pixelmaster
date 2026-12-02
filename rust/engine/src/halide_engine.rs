use crate::{backend_selection::PinnedWorkerExecutable, HalideBackend, HalideClient, HalideParameterSnapshot};
use anyhow::{bail, Context, Result};
use pm_render_contract::{
    RendererState, RevisionSnapshot, SealedMemfd, SidecarKind, SourceEncoding, SourceMetadata,
    WireWorkerState,
};
use std::path::Path;
#[cfg(debug_assertions)]
use std::sync::{Arc, Barrier};
use std::sync::{Mutex, MutexGuard};

#[derive(Clone, Copy, Debug)]
struct RevisionedSourceMetadata {
    source_id: u64,
    source_revision: u64,
    encoding: SourceEncoding,
    metadata: SourceMetadata,
}

pub struct HalideEngine {
    client: Mutex<HalideClient>,
    latest_desired: Mutex<Option<RevisionSnapshot>>,
    source_metadata: Mutex<Option<RevisionedSourceMetadata>>,
    #[cfg(debug_assertions)]
    source_publication_barrier: Mutex<Option<Arc<Barrier>>>,
    #[cfg(debug_assertions)]
    parameter_resolution_barrier: Mutex<Option<Arc<Barrier>>>,
}

impl HalideEngine {
    pub fn spawn(worker_path: impl AsRef<Path>) -> Result<Self> {
        Self::from_client(HalideClient::spawn(worker_path)?)
    }

    #[doc(hidden)]
    pub fn spawn_pinned(executable: PinnedWorkerExecutable) -> Result<Self> {
        Self::from_client(HalideClient::spawn_pinned(executable, None)?)
    }

    pub(crate) fn spawn_pinned_for_backend(
        executable: PinnedWorkerExecutable,
        backend: HalideBackend,
    ) -> Result<Self> {
        Self::from_client(HalideClient::spawn_pinned(executable, Some(backend))?)
    }

    fn from_client(client: HalideClient) -> Result<Self> {
        Ok(Self {
            client: Mutex::new(client),
            latest_desired: Mutex::new(None),
            source_metadata: Mutex::new(None),
            #[cfg(debug_assertions)]
            source_publication_barrier: Mutex::new(None),
            #[cfg(debug_assertions)]
            parameter_resolution_barrier: Mutex::new(None),
        })
    }

    #[cfg(debug_assertions)]
    #[doc(hidden)]
    pub fn set_source_publication_barrier(&self, barrier: Arc<Barrier>) -> Result<()> {
        *self
            .source_publication_barrier
            .lock()
            .map_err(|_| anyhow::anyhow!("Halide source-publication barrier lock is poisoned"))? =
            Some(barrier);
        Ok(())
    }

    #[cfg(debug_assertions)]
    #[doc(hidden)]
    pub fn set_parameter_resolution_barrier(&self, barrier: Arc<Barrier>) -> Result<()> {
        *self.parameter_resolution_barrier.lock().map_err(|_| {
            anyhow::anyhow!("Halide parameter-resolution barrier lock is poisoned")
        })? = Some(barrier);
        Ok(())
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
        #[cfg(debug_assertions)]
        let publication_barrier = self.take_source_publication_barrier()?;
        let mut desired = self.desired_snapshot()?;
        let mut client = self.client()?;
        let mut source_metadata = self.source_metadata()?;
        client.load_source(mapping, snapshot, encoding, metadata)?;
        #[cfg(debug_assertions)]
        if let Some(barrier) = publication_barrier {
            barrier.wait();
            barrier.wait();
        }
        *source_metadata = Some(RevisionedSourceMetadata {
            source_id: snapshot.source_id,
            source_revision: snapshot.source_revision,
            encoding,
            metadata,
        });
        *desired = Some(snapshot);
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
        let metadata = decoded.as_shot_wb.map_or_else(
            || match decoded.encoding {
                SourceEncoding::LinearSrgb => SourceMetadata {
                    as_shot_kelvin: Some(6_500.0),
                    as_shot_tint: Some(0.0),
                    exposure_bias: Some(decoded.exif.exposure_bias),
                },
                SourceEncoding::GammaSrgb => SourceMetadata::default(),
            },
            |white_balance| SourceMetadata {
                as_shot_kelvin: Some(white_balance.kelvin),
                as_shot_tint: Some(white_balance.tint),
                exposure_bias: Some(decoded.exif.exposure_bias),
            },
        );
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

    pub fn load_bayer(&self,source_id:u64,source_revision:u64,raw:&crate::raw::BayerRaw,crop:[u32;4])->Result<pm_render_contract::BayerMetadata> {
        anyhow::ensure!(raw.filters>1000 && raw.colors==3 && raw.cdesc[..3]==*b"RGB" && (raw.cdesc[3]==0 || raw.cdesc[3]==b'G'), "unsupported non-Bayer RAW provenance");
        anyhow::ensure!(u64::from(raw.left_margin)+u64::from(raw.width)<=u64::from(raw.raw_width)
            && u64::from(raw.top_margin)+u64::from(raw.height)<=u64::from(raw.raw_height)
            && raw.raw_pitch%2==0 && u64::from(raw.raw_pitch)>=u64::from(raw.raw_width)*2, "invalid Bayer sensor window provenance");
        let metadata=pm_render_contract::BayerMetadata {cfa_channels:raw.cfa_channels,red_offset:raw.rggb_offsets[0],black:raw.black,channel_black:raw.channel_black,
            black_pattern_width:raw.black_pattern_width,black_pattern_height:raw.black_pattern_height,black_pattern:raw.black_pattern.clone(),white_level:raw.white_level,
            daylight_wb:raw.daylight_wb,rgb_cam:raw.rgb_cam,orientation:u8::try_from(raw.orientation)?,crop};
        let bytes=unsafe {std::slice::from_raw_parts(raw.samples.as_ptr().cast::<u8>(),std::mem::size_of_val(raw.samples.as_slice()))};
        self.client()?.load_bayer(source_id,source_revision,raw.width,raw.height,bytes,metadata.clone())?;
        Ok(metadata)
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

    pub fn load_sidecar(
        &self,
        kind: SidecarKind,
        mapping: SealedMemfd,
        source_revision: u64,
    ) -> Result<()> {
        self.client()?.load_sidecar(kind, mapping, source_revision)
    }

    pub fn remove_patch(&self, operation: &pm_render_contract::RemoveOperation) -> Result<pm_render_contract::ReadOnlyMapping> {
        self.client()?.remove_patch(operation)
    }
    pub fn set_custom_mask_document(&self,request:pm_render_contract::CustomMaskRequest)->Result<Option<pm_render_contract::ReadOnlyMapping>> {
        self.client()?.set_custom_mask_document(request)
    }

    pub fn remove_scores(&self, operation: &pm_render_contract::RemoveOperation) -> Result<[f32;48]> {
        self.client()?.remove_scores(operation)
    }

    pub fn remove_diagnostics(&self, operation: &pm_render_contract::RemoveDiagnostic, input: Option<&[u8]>) -> Result<pm_render_contract::ReadOnlyMapping> {
        self.client()?.remove_diagnostics(operation,input)
    }

    pub fn source_rgb_statistics(
        &self,
        snapshot: RevisionSnapshot,
        region: pm_render_contract::SourceRgbStatisticsRegion,
    ) -> Result<pm_render_contract::SourceRgbStatistics> {
        snapshot.validate()?;
        let mut client = self.client()?;
        let active = client
            .active_snapshot()
            .context("source RGB statistics require an active worker snapshot")?;
        if active.source_id != snapshot.source_id
            || active.source_revision != snapshot.source_revision
            || active.source_analysis_revision != snapshot.source_analysis_revision
        {
            bail!("source RGB statistics snapshot does not match the active source");
        }
        client.source_rgb_statistics(snapshot.source_analysis_revision, region)
    }

    pub fn request_frame(
        &self,
        snapshot: RevisionSnapshot,
        extent: pm_render_contract::RenderExtent,
    ) -> Result<pm_render_contract::ReadOnlyMapping> {
        self.request_latest(snapshot, |client| client.request_frame(snapshot, extent))
    }

    pub fn request_adjusted_frame(
        &self,
        snapshot: RevisionSnapshot,
        extent: pm_render_contract::RenderExtent,
        parameters: HalideParameterSnapshot,
    ) -> Result<pm_render_contract::ReadOnlyMapping> {
        validate_parameter_snapshot(snapshot, &parameters)?;
        self.request_latest(snapshot, |client| {
            let block = self.render_parameters_for_source(snapshot, parameters)?;
            #[cfg(debug_assertions)]
            self.await_parameter_resolution_barrier()?;
            client.request_adjusted_frame(snapshot, extent, block)
        })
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

    pub fn request_adjusted_export_region(
        &self,
        snapshot: RevisionSnapshot,
        region: pm_render_contract::RenderRegion,
        parameters: HalideParameterSnapshot,
    ) -> Result<pm_render_contract::ReadOnlyMapping> {
        validate_parameter_snapshot(snapshot, &parameters)?;
        self.request_latest(snapshot, |client| {
            let block = self.render_parameters_for_source(snapshot, parameters)?;
            #[cfg(debug_assertions)]
            self.await_parameter_resolution_barrier()?;
            client.request_adjusted_export_region(snapshot, region, block)
        })
    }

    pub fn health(&self) -> Result<(WireWorkerState, Option<u64>)> {
        self.client()?.health()
    }

    pub fn automatic_restart_and_replay(&self) -> Result<pm_render_contract::FailureAction> {
        self.client()?.record_failure_and_restart()
    }

    pub fn explicit_retry(&self) -> Result<()> {
        let mut desired = self.desired_snapshot()?;
        let mut client = self.client()?;
        let mut source_metadata = self.source_metadata()?;
        let (active, replay_encoding, replay_metadata) =
            client
                .active_source_metadata_contract()
                .context("explicit Halide retry requires an exact replayable source contract")?;
        let publish_initial_contract = match (*desired, *source_metadata) {
            (None, None) => true,
            (Some(desired), Some(source)) => {
                if desired.source_id != active.source_id
                    || desired.source_revision != active.source_revision
                    || desired.source_analysis_revision != active.source_analysis_revision
                    || source.source_id != active.source_id
                    || source.source_revision != active.source_revision
                    || source.encoding != replay_encoding
                    || source.metadata != replay_metadata
                {
                    bail!("explicit Halide retry source contracts do not exactly match");
                }
                false
            }
            _ => bail!("explicit Halide retry found a partially published source contract"),
        };

        client.explicit_retry()?;
        if publish_initial_contract {
            *source_metadata = Some(RevisionedSourceMetadata {
                source_id: active.source_id,
                source_revision: active.source_revision,
                encoding: replay_encoding,
                metadata: replay_metadata,
            });
            *desired = Some(active);
        }
        Ok(())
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

    fn render_parameters_for_source(
        &self,
        snapshot: RevisionSnapshot,
        mut parameters: HalideParameterSnapshot,
    ) -> Result<pm_render_contract::RenderParameterBlock> {
        let source = (*self.source_metadata()?)
            .context("Halide adjusted rendering requires an active source metadata contract")?;
        if source.source_id != snapshot.source_id
            || source.source_revision != snapshot.source_revision
        {
            bail!("Halide source metadata does not exactly match the render revision snapshot");
        }
        if parameters.params.kelvin == 0.0 {
            if let (Some(kelvin), Some(tint)) =
                (source.metadata.as_shot_kelvin, source.metadata.as_shot_tint)
            {
                parameters.params.kelvin = kelvin;
                parameters.params.tint = (tint + parameters.params.tint).clamp(-100.0, 100.0);
            }
        }
        let mut block = parameters.render_parameters();
        block.set(
            pm_render_contract::render_parameter_index::SOURCE_RAW_DEFAULTS,
            if source.encoding == SourceEncoding::LinearSrgb {
                1.0
            } else {
                0.0
            },
        );
        if source.encoding == SourceEncoding::LinearSrgb {
            // darktable exposure.c: +0.7 EV default, minus the EXIF
            // ExposureBiasValue when compensating (the default).
            let bias = source
                .metadata
                .exposure_bias
                .unwrap_or(0.0)
                .clamp(-5.0, 5.0);
            // darktable exposure.c: white = 2^(-exposure), scale =
            // 1/(white - black), out = (in - black) * scale; defaults are
            // exposure = +0.7 EV - ExposureBiasValue, black = -0.000244140625.
            let exposure = 0.7f32 - bias;
            block.set(
                pm_render_contract::render_parameter_index::RAW_DEFAULT_GAIN,
                (-exposure).exp2(),
            );
        }
        Ok(block)
    }

    #[cfg(debug_assertions)]
    fn take_source_publication_barrier(&self) -> Result<Option<Arc<Barrier>>> {
        Ok(self
            .source_publication_barrier
            .lock()
            .map_err(|_| anyhow::anyhow!("Halide source-publication barrier lock is poisoned"))?
            .take())
    }

    #[cfg(debug_assertions)]
    fn await_parameter_resolution_barrier(&self) -> Result<()> {
        let barrier = self
            .parameter_resolution_barrier
            .lock()
            .map_err(|_| anyhow::anyhow!("Halide parameter-resolution barrier lock is poisoned"))?
            .take();
        if let Some(barrier) = barrier {
            barrier.wait();
            barrier.wait();
        }
        Ok(())
    }

    fn source_metadata(&self) -> Result<MutexGuard<'_, Option<RevisionedSourceMetadata>>> {
        self.source_metadata
            .lock()
            .map_err(|_| anyhow::anyhow!("Halide source-metadata lock is poisoned"))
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

fn validate_parameter_snapshot(
    snapshot: RevisionSnapshot,
    parameters: &crate::HalideParameterSnapshot,
) -> Result<()> {
    if parameters.schema_revision != crate::HALIDE_PARAMETER_SCHEMA_REVISION
        || parameters.params_revision != snapshot.params_revision
        || !parameters
            .sidecar_revisions()
            .render_sidecars_match(snapshot.sidecars)
        || parameters
            .sidecars()
            .any(|sidecar| sidecar.mapping.source_id != snapshot.source_id)
    {
        bail!("Halide parameter snapshot does not exactly match the render revision snapshot");
    }
    parameters.render_parameters().validate()?;
    Ok(())
}
