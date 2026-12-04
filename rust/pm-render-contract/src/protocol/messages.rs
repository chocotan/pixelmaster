use super::*;

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum WireWorkerState {
    Starting,
    Ready,
    Rendering,
    Restarting,
    Unavailable,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RenderPurpose {
    Preview,
    ExportTile,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ErrorCode {
    BadDescriptor,
    BadMessage,
    Deadline,
    RendererUnavailable,
    StaleRevision,
    DuplicateRequest,
    Capacity,
    MappingCapacity,
    Unsupported,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum SourceRgbStatisticsRegion {
    WholeSourceAnalysis,
    SourceRoi {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
}

impl SourceRgbStatisticsRegion {
    pub fn validate(self) -> ProtocolResult<()> {
        if let Self::SourceRoi {
            x,
            y,
            width,
            height,
        } = self
        {
            if width == 0
                || height == 0
                || width > 32
                || height > 32
                || x.checked_add(width).is_none()
                || y.checked_add(height).is_none()
            {
                return Err(ProtocolError::InvalidPacket(
                    "source RGB statistics ROI exceeds its bounded contract".into(),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SourceRgbStatistics {
    pub rgb: [f32; 3],
    pub samples: u32,
}

impl SourceRgbStatistics {
    pub fn validate(self) -> ProtocolResult<()> {
        if self.samples == 0
            || self
                .rgb
                .iter()
                .any(|value| !value.is_finite() || *value < 0.0 || *value > 65504.0)
        {
            return Err(ProtocolError::InvalidPacket(
                "source RGB statistics are non-finite, empty, or outside f16 range".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Message {
    RasterizeCustomMask { request:crate::CustomMaskRequest },
    CustomMaskReady { request:crate::CustomMaskRequest,bank:MappingDescriptor,overlay:Option<MappingDescriptor> },
    HealthCheck,
    Health {
        state: WireWorkerState,
        source_id: Option<u64>,
    },
    GetCacheStats,
    RemovePatch { operation: RemoveOperation },
    RemovePatchReady { operation: RemoveOperation, descriptor: MappingDescriptor },
    RemoveScores { operation: RemoveOperation },
    RemoveScoresReady { operation: RemoveOperation, scores: Vec<f32> },
    RemoveDiagnostics { operation: RemoveDiagnostic, input: Option<MappingDescriptor> },
    RemoveDiagnosticsReady { operation: RemoveDiagnostic, descriptor: MappingDescriptor },
    CacheStats {
        source_builds: u64,
        source_analysis_builds: u64,
        geometry_builds: u64,
        mask_builds: u64,
        curve_builds: u64,
        renders: u64,
    },
    LoadSource {
        descriptor: MappingDescriptor,
        encoding: SourceEncoding,
        metadata: SourceMetadata,
        source_analysis_revision: u64,
    },
    LoadTensorBundle {
        descriptor: TensorBundleDescriptor,
    },
    LoadBayer {descriptor:MappingDescriptor,metadata:crate::BayerMetadata,expected_source_revision:u64},
    PrepareAiInput {
        transaction: AiTransaction,
    },
    AiInputPrepared {
        transaction: AiTransaction,
        descriptor: TensorBundleDescriptor,
    },
    PostprocessAiOutput {
        transaction: AiTransaction,
        descriptor: TensorBundleDescriptor,
    },
    AiArtifact {
        descriptor: AiArtifactDescriptor,
    },
    CancelAiTransaction {
        transaction: AiTransaction,
        reason: AiDiscardReason,
    },
    AiTransactionDiscarded {
        transaction: AiTransaction,
        reason: AiDiscardReason,
    },
    RebuildSourceAnalysis {
        source_id: u64,
        source_revision: u64,
        source_analysis_revision: u64,
    },
    GetSourceRgbStatistics {
        source_id: u64,
        source_revision: u64,
        source_analysis_revision: u64,
        region: SourceRgbStatisticsRegion,
    },
    SourceRgbStatistics {
        source_id: u64,
        source_revision: u64,
        source_analysis_revision: u64,
        statistics: SourceRgbStatistics,
    },
    LoadSidecar {
        kind: SidecarKind,
        source_revision: u64,
        descriptor: MappingDescriptor,
    },
    Render {
        snapshot: RevisionSnapshot,
        region: RenderRegion,
        purpose: RenderPurpose,
    },
    RenderAdjusted {
        snapshot: RevisionSnapshot,
        region: RenderRegion,
        purpose: RenderPurpose,
        parameters: Box<RenderParameterBlock>,
    },
    Frame {
        snapshot: RevisionSnapshot,
        descriptor: MappingDescriptor,
    },
    Ack {
        acked_request_id: u64,
    },
    Error {
        code: ErrorCode,
        retryable: bool,
        detail: String,
    },
    Shutdown,
}

impl Message {
    pub const fn expected_fds(&self) -> usize {
        match self {
            Self::CustomMaskReady {overlay,..}=>if overlay.is_some() {2} else {1},
            Self::LoadSource { .. }
            | Self::LoadBayer {..}
            | Self::LoadSidecar { .. }
            | Self::LoadTensorBundle { .. }
            | Self::AiInputPrepared { .. }
            | Self::PostprocessAiOutput { .. }
            | Self::AiArtifact { .. }
            | Self::Frame { .. } => 1,
            Self::RemovePatchReady { .. } => 1,
            Self::RemoveDiagnostics { input, .. } => if input.is_some() { 1 } else { 0 },
            Self::RemoveDiagnosticsReady { .. } => 1,
            _ => 0,
        }
    }

    pub fn validate(&self) -> ProtocolResult<()> {
        match self {
            Self::RasterizeCustomMask {request}=>request.validate()?,
            Self::CustomMaskReady {request,bank,overlay}=>request.validate_outputs(*bank,*overlay)?,
            Self::RemoveDiagnostics { operation, input } => {
                operation.validate()?;
                if operation.visualize != input.is_some() {
                    return Err(ProtocolError::InvalidPacket("Remove diagnostic input kind mismatch".into()));
                }
                if let Some(descriptor) = input { operation.validate_mapping(descriptor)?; }
            }
            Self::RemoveDiagnosticsReady { operation, descriptor } => operation.validate_mapping(descriptor)?,
            Self::RemovePatch { operation } | Self::RemoveScores { operation } => operation.validate()?,
            Self::RemovePatchReady { operation, descriptor } => {
                operation.validate()?;
                descriptor.validate()?;
                if descriptor.role != MappingRole::Frame || descriptor.source_id != operation.source_id
                    || descriptor.element_type!=crate::ElementType::U8
                    || descriptor.width != operation.rect[2] || descriptor.height != operation.rect[3] {
                    return Err(ProtocolError::InvalidPacket("Remove patch descriptor mismatch".into()));
                }
            }
            Self::RemoveScoresReady { operation, scores } => {
                operation.validate()?;
                if scores.len() != 48 || scores.iter().any(|v| !v.is_finite()) {
                    return Err(ProtocolError::InvalidPacket("invalid Remove scores".into()));
                }
            }
            Self::LoadSource {
                descriptor,
                metadata,
                source_analysis_revision,
                ..
            } => {
                descriptor.validate()?;
                metadata.validate()?;
                if *source_analysis_revision == 0 {
                    return Err(ProtocolError::InvalidPacket(
                        "source analysis revision must be non-zero".into(),
                    ));
                };
                if descriptor.role != MappingRole::Source {
                    return Err(ProtocolError::InvalidPacket(
                        "LoadSource requires a source descriptor".into(),
                    ));
                }
            }
            Self::LoadTensorBundle { descriptor } => {
                descriptor.validate()?;
            }
            Self::LoadBayer {descriptor,metadata,expected_source_revision}=>{
                metadata.validate(*descriptor)?;
                if *expected_source_revision==0 || descriptor.revision!=*expected_source_revision {
                    return Err(ProtocolError::InvalidPacket("Bayer mapping must match expected source revision".into()));
                }
            }
            Self::PrepareAiInput { transaction }
            | Self::CancelAiTransaction { transaction, .. }
            | Self::AiTransactionDiscarded { transaction, .. } => {
                transaction.validate()?;
            }
            Self::AiInputPrepared {
                transaction,
                descriptor,
            } => {
                transaction.validate()?;
                transaction.validate_bundle(descriptor, TensorDirection::Input)?;
            }
            Self::PostprocessAiOutput {
                transaction,
                descriptor,
            } => {
                transaction.validate()?;
                transaction.validate_bundle(descriptor, TensorDirection::Output)?;
            }
            Self::AiArtifact { descriptor } => {
                descriptor.validate()?;
            }
            Self::RebuildSourceAnalysis {
                source_id,
                source_revision,
                source_analysis_revision,
            } => {
                if *source_id == 0 || *source_revision == 0 || *source_analysis_revision == 0 {
                    return Err(ProtocolError::InvalidPacket(
                        "source-analysis rebuild identity must be non-zero".into(),
                    ));
                }
            }
            Self::GetSourceRgbStatistics {
                source_id,
                source_revision,
                source_analysis_revision,
                region,
            } => {
                if *source_id == 0 || *source_revision == 0 || *source_analysis_revision == 0 {
                    return Err(ProtocolError::InvalidPacket(
                        "source RGB statistics identity must be non-zero".into(),
                    ));
                }
                region.validate()?;
            }
            Self::SourceRgbStatistics {
                source_id,
                source_revision,
                source_analysis_revision,
                statistics,
            } => {
                if *source_id == 0 || *source_revision == 0 || *source_analysis_revision == 0 {
                    return Err(ProtocolError::InvalidPacket(
                        "source RGB statistics response identity must be non-zero".into(),
                    ));
                }
                statistics.validate()?;
            }
            Self::LoadSidecar {
                kind,
                source_revision,
                descriptor,
            } => {
                if *source_revision == 0 {
                    return Err(ProtocolError::InvalidPacket(
                        "sidecar source revision must be non-zero".into(),
                    ));
                }
                kind.validate_capacity(*descriptor)
                    .map_err(|error| ProtocolError::InvalidMapping(error.to_string()))?;
            }
            Self::Render {
                snapshot,
                region,
                purpose,
            } => {
                snapshot.validate()?;
                region
                    .validate()
                    .map_err(|error| ProtocolError::InvalidPacket(error.to_string()))?;
                if *purpose == RenderPurpose::Preview
                    && (*region != RenderRegion::preview(region.extent) || region.halo != 0)
                {
                    return Err(ProtocolError::InvalidPacket(
                        "preview renders must use one zero-origin, zero-halo canvas".into(),
                    ));
                }
            }
            Self::RenderAdjusted {
                snapshot,
                region,
                purpose,
                parameters,
            } => {
                snapshot.validate()?;
                parameters.validate()?;
                if parameters.get(render_parameter_index::EXPORT_HDR)==1.0 &&
                    (*purpose!=RenderPurpose::ExportTile || region.extent.width>1024 || region.extent.height>1024) {
                    return Err(ProtocolError::InvalidPacket("HDR requires bounded export tiles <=1024".into()));
                }
                region
                    .validate()
                    .map_err(|error| ProtocolError::InvalidPacket(error.to_string()))?;
                if *purpose == RenderPurpose::Preview
                    && (*region != RenderRegion::preview(region.extent) || region.halo != 0)
                {
                    return Err(ProtocolError::InvalidPacket(
                        "preview renders must use one zero-origin, zero-halo canvas".into(),
                    ));
                }
            }
            Self::Frame {
                snapshot,
                descriptor,
            } => {
                snapshot.validate()?;
                descriptor.validate()?;
                if descriptor.role != MappingRole::Frame
                    || descriptor.source_id != snapshot.source_id
                    || descriptor.revision != snapshot.generation
                {
                    return Err(ProtocolError::InvalidPacket(
                        "frame descriptor does not match its revision snapshot".into(),
                    ));
                }
            }
            Self::Ack { acked_request_id } if *acked_request_id == 0 => {
                return Err(ProtocolError::InvalidPacket(
                    "acknowledged request ID must be non-zero".into(),
                ));
            }
            Self::Error { detail, .. } if detail.len() > 4096 => {
                return Err(ProtocolError::InvalidPacket(
                    "structured error detail is oversized".into(),
                ));
            }
            _ => {}
        }
        Ok(())
    }
}

