mod error;
mod lifecycle;
mod mapping;
mod protocol;
mod source;
mod tensor;

pub use error::{ProtocolError, ProtocolResult};
pub use lifecycle::{FailureAction, Lifecycle, RendererState};
pub use mapping::{
    mapping_identity, validate_received_fd, ElementType, MappingDescriptor, MappingIdentity,
    MappingRole, ReadOnlyMapping, SealedMemfd, MAX_MAPPING_BYTES,
};
pub use protocol::{
    ErrorCode, Message, Packet, ProtocolSocket, RenderPurpose, RevisionDomain, RevisionSnapshot,
    SidecarKind, WireWorkerState, AOT_PIPELINE_REVISION, MAX_PROTOCOL_FDS, MAX_PROTOCOL_PAYLOAD,
    RENDER_SCHEMA_REVISION,
};

pub use source::{SourceEncoding, SourceMetadata};
pub use tensor::{
    AiArtifactDescriptor, AiArtifactKind, AiArtifactPayloadDescriptor, AiDiscardReason,
    AiTransaction, AiTransform, ReadOnlyTensorBundle, SealedTensorBundle, TensorBundleDescriptor,
    TensorDirection, TensorModel, TensorSlotDescriptor, MAX_TENSOR_SLOTS, TENSOR_ALIGNMENT,
};

use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

pub const CONTRACT_VERSION: u32 = 2;
pub const MAX_SOURCE_PIXELS: u64 = 100_000_000;
pub const MAX_SOURCE_DIMENSION: u32 = 16_384;
pub const MAX_PREVIEW_WIDTH: u32 = 4_096;
pub const MAX_PREVIEW_HEIGHT: u32 = 8_192;
pub const MAX_PREVIEW_PIXELS: u64 = 25_165_824;
pub const U1_EXTENTS: [RenderExtent; 4] = [
    RenderExtent::unchecked(512, 768),
    RenderExtent::unchecked(4_096, 2_731),
    RenderExtent::unchecked(4_096, 6_144),
    RenderExtent::unchecked(2_048, 8_192),
];

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RenderExtent {
    pub width: u32,
    pub height: u32,
}

impl RenderExtent {
    pub const fn unchecked(width: u32, height: u32) -> Self {
        Self { width, height }
    }

    pub fn preview(width: u32, height: u32) -> Result<Self, ContractError> {
        let extent = Self { width, height };
        extent.validate_nonzero()?;
        if width > MAX_PREVIEW_WIDTH
            || height > MAX_PREVIEW_HEIGHT
            || extent.pixels() > MAX_PREVIEW_PIXELS
        {
            return Err(ContractError::PreviewEnvelope { width, height });
        }
        Ok(extent)
    }

    pub fn source(width: u32, height: u32) -> Result<Self, ContractError> {
        let extent = Self { width, height };
        extent.validate_nonzero()?;
        if width > MAX_SOURCE_DIMENSION
            || height > MAX_SOURCE_DIMENSION
            || extent.pixels() > MAX_SOURCE_PIXELS
        {
            return Err(ContractError::SourceEnvelope { width, height });
        }
        Ok(extent)
    }

    pub const fn pixels(self) -> u64 {
        self.width as u64 * self.height as u64
    }

    pub fn rgba8_bytes(self) -> Result<usize, ContractError> {
        self.pixels()
            .checked_mul(4)
            .and_then(|bytes| usize::try_from(bytes).ok())
            .ok_or(ContractError::ByteSizeOverflow)
    }

    fn validate_nonzero(self) -> Result<(), ContractError> {
        if self.width == 0 || self.height == 0 {
            Err(ContractError::ZeroExtent)
        } else {
            Ok(())
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum CandidateCase {
    Neutral,
    Ramp,
    Extreme,
    NanInjection,
    EmptyMask,
    EdgeSampling,
}

impl CandidateCase {
    pub const fn as_u32(self) -> u32 {
        match self {
            Self::Neutral => 0,
            Self::Ramp => 1,
            Self::Extreme => 2,
            Self::NanInjection => 3,
            Self::EmptyMask => 4,
            Self::EdgeSampling => 5,
        }
    }
}

impl FromStr for CandidateCase {
    type Err = ContractError;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "neutral" => Ok(Self::Neutral),
            "ramp" => Ok(Self::Ramp),
            "extreme" => Ok(Self::Extreme),
            "nan-injection" => Ok(Self::NanInjection),
            "empty-mask" => Ok(Self::EmptyMask),
            "edge-sampling" => Ok(Self::EdgeSampling),
            _ => Err(ContractError::UnknownCase(value.to_owned())),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
pub struct GpuIdentity {
    pub backend: String,
    pub device_index: i32,
    pub name: String,
    pub uuid: String,
    pub compute_capability_major: i32,
    pub compute_capability_minor: i32,
    pub cuda_driver_api_version: i32,
    pub nvidia_kernel_driver: String,
    pub halide_target: String,
    pub ptx_target: String,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
pub struct RenderMetrics {
    pub extent: RenderExtent,
    pub case: CandidateCase,
    pub exposure: f32,
    pub samples: u32,
    pub command_wall_ms: f64,
    pub submit_p95_ms: f64,
    pub submit_p99_ms: f64,
    pub device_sync_p95_ms: f64,
    pub readback_p95_ms: f64,
    pub total_p95_ms: f64,
    pub total_p99_ms: f64,
    pub checksum: u64,
    pub mean_luma: f64,
    pub min_channel: u8,
    pub max_channel: u8,
    pub non_finite_inputs: u64,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum WorkerResponse {
    Probe {
        contract_version: u32,
        identity: GpuIdentity,
    },
    Render {
        contract_version: u32,
        metrics: RenderMetrics,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ContractError {
    ByteSizeOverflow,
    PreviewEnvelope { width: u32, height: u32 },
    SourceEnvelope { width: u32, height: u32 },
    UnknownCase(String),
    ZeroExtent,
}

impl fmt::Display for ContractError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ByteSizeOverflow => write!(formatter, "RGBA8 byte size overflow"),
            Self::PreviewEnvelope { width, height } => {
                write!(
                    formatter,
                    "preview extent {width}x{height} exceeds the contract"
                )
            }
            Self::SourceEnvelope { width, height } => {
                write!(
                    formatter,
                    "source extent {width}x{height} exceeds the contract"
                )
            }
            Self::UnknownCase(value) => write!(formatter, "unknown candidate case: {value}"),
            Self::ZeroExtent => write!(formatter, "image extent must be non-zero"),
        }
    }
}

impl std::error::Error for ContractError {}
