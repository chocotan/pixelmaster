mod error;
pub mod eye_highlight;
pub mod eye_material;
mod denoise;
pub use denoise::BayerMetadata;
mod custom_mask;
mod handle;
mod inpaint;
pub mod inpaint_geometry;
pub mod geometry;
pub mod orientation;
pub mod optical;
pub use optical::{
    optical_backmap, optical_inverse_backmap, solve_auto_crop_scale, OpticalCorrectionLut,
    OPTICAL_LUT_TAPS,
};
mod lifecycle;
mod mapping;
mod protocol;
mod source;
mod tensor;
pub mod raw_timing;
pub mod span_timing;
pub use span_timing::PhaseSpan;

pub use error::{ProtocolError, ProtocolResult};
pub use custom_mask::*;
pub use handle::{as_shared_handle, SharedHandle, SharedHandleRef};
#[cfg(not(target_os = "linux"))]
pub use handle::shm_dir;
pub use inpaint::{
    build_inpaint_bundle_with_flags,
    build_inpaint_bundle, validate_inpaint_bundle, BuiltInpaintBundle, InpaintBundleHeader,
    InpaintBundlePatch, InpaintPatchDescriptor, INPAINT_BUNDLE_HEADER_BYTES, INPAINT_BUNDLE_MAGIC,
    INPAINT_BUNDLE_VERSION, MAX_INPAINT_PATCHES, MAX_INPAINT_PATCH_EDGE,
};
pub use lifecycle::{FailureAction, Lifecycle, RendererState};
pub use mapping::{
    mapping_identity, validate_received_fd, ElementType, MappingDescriptor, MappingIdentity,
    MappingRole, ReadOnlyMapping, SealedMemfd, MAX_MAPPING_BYTES,
};
pub use protocol::{
    EyeRepair, RemoveOperation, RemoveDiagnostic,
    render_parameter_index, ErrorCode, Message, Packet, ProtocolSocket, RenderParameterBlock,
    RenderPurpose, RevisionDomain, RevisionSnapshot, SidecarDescriptorError, SidecarKind,
    SidecarRevisions, SourceRgbStatistics, SourceRgbStatisticsRegion, WireWorkerState,
    AOT_PIPELINE_REVISION, CUSTOM_MASK_SLOTS, LOCAL_ADJUSTMENT_MASKS, LOCAL_ADJUSTMENT_RECORDS,
    LOCAL_ADJUSTMENT_SEMANTICS, LOCAL_CURVE_FLOATS, LOCAL_CURVE_SAMPLES, LOCAL_HSL_FLOATS,
    MAX_PROTOCOL_FDS, MAX_PROTOCOL_PAYLOAD, RENDER_PARAMETER_FLOATS, RENDER_SCHEMA_REVISION,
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

pub const CONTRACT_VERSION: u32 = 8;
pub const MAX_SOURCE_PIXELS: u64 = 100_000_000;
pub const MAX_SOURCE_DIMENSION: u32 = 16_384;
pub const MAX_PREVIEW_WIDTH: u32 = 4_096;
pub const MAX_PREVIEW_HEIGHT: u32 = 8_192;
pub const MAX_PREVIEW_PIXELS: u64 = 25_165_824;
pub const MAX_RENDER_HALO: u32 = 192;
pub const MAX_WARP_ANCHORS: u32 = 512;
pub const MAX_CURVE_SAMPLES: u32 = 4_096;
pub const MAX_COLOR_EDITOR_SELECTIONS: u32 = 4;
pub const MAX_INPAINT_ATLAS: u32 = 2_048;
pub const MAX_RENDER_SIDECARS: usize = 11;

pub const LOCAL_ADJUSTMENT_VALUE_COUNT: usize = 14;
pub const LOCAL_ADJUSTMENT_AI_RECORDS: usize = LOCAL_ADJUSTMENT_MASKS * LOCAL_ADJUSTMENT_SEMANTICS;

/// Stable mapping shared by parameter packing and coverage evaluation.
pub const fn local_adjustment_address(record: usize) -> Option<(u8, u8)> {
    if record < LOCAL_ADJUSTMENT_AI_RECORDS {
        Some((
            (record / LOCAL_ADJUSTMENT_SEMANTICS + 1) as u8,
            (record % LOCAL_ADJUSTMENT_SEMANTICS) as u8,
        ))
    } else if record < LOCAL_ADJUSTMENT_RECORDS {
        Some(((record - LOCAL_ADJUSTMENT_AI_RECORDS + 7) as u8, 0))
    } else {
        None
    }
}

pub const fn local_adjustment_record(mask: u8, semantic: u8) -> Option<usize> {
    if ((mask == 1 || (mask >= 3 && mask <= 6)) && semantic < LOCAL_ADJUSTMENT_SEMANTICS as u8)
        || (mask == 2 && semantic == 0)
    {
        Some((mask as usize - 1) * LOCAL_ADJUSTMENT_SEMANTICS + semantic as usize)
    } else if mask >= 7 && (mask as usize) < 7 + CUSTOM_MASK_SLOTS && semantic == 0 {
        Some(LOCAL_ADJUSTMENT_AI_RECORDS + mask as usize - 7)
    } else {
        None
    }
}

pub const fn local_adjustment_key(mask: u8, semantic: u8) -> Option<u16> {
    if local_adjustment_record(mask, semantic).is_some() {
        Some(mask as u16 * 32 + semantic as u16)
    } else {
        None
    }
}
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

/// Output region in one immutable global canvas. Preview is one zero-origin region;
/// export uses bounded core tiles and a declared recomputation halo.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RenderRegion {
    pub extent: RenderExtent,
    pub origin_x: u32,
    pub origin_y: u32,
    pub canvas_width: u32,
    pub canvas_height: u32,
    pub halo: u32,
}

impl RenderRegion {
    pub const fn preview(extent: RenderExtent) -> Self {
        Self {
            extent,
            origin_x: 0,
            origin_y: 0,
            canvas_width: extent.width,
            canvas_height: extent.height,
            halo: 0,
        }
    }

    pub fn export_tile(
        extent: RenderExtent,
        origin_x: u32,
        origin_y: u32,
        canvas_width: u32,
        canvas_height: u32,
        halo: u32,
    ) -> Result<Self, ContractError> {
        let region = Self {
            extent,
            origin_x,
            origin_y,
            canvas_width,
            canvas_height,
            halo,
        };
        region.validate()?;
        Ok(region)
    }

    pub fn validate(self) -> Result<(), ContractError> {
        RenderExtent::preview(self.extent.width, self.extent.height)?;
        RenderExtent::source(self.canvas_width, self.canvas_height)?;
        let end_x = self
            .origin_x
            .checked_add(self.extent.width)
            .ok_or(ContractError::ByteSizeOverflow)?;
        let end_y = self
            .origin_y
            .checked_add(self.extent.height)
            .ok_or(ContractError::ByteSizeOverflow)?;
        if end_x > self.canvas_width || end_y > self.canvas_height || self.halo > MAX_RENDER_HALO {
            return Err(ContractError::RenderRegion {
                origin_x: self.origin_x,
                origin_y: self.origin_y,
                width: self.extent.width,
                height: self.extent.height,
                canvas_width: self.canvas_width,
                canvas_height: self.canvas_height,
                halo: self.halo,
            });
        }
        Ok(())
    }

    pub const fn global_x(self, local_x: u32) -> u32 {
        self.origin_x + local_x
    }

    pub const fn global_y(self, local_y: u32) -> u32 {
        self.origin_y + local_y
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
    #[serde(default)]
    pub platform_name: String,
    #[serde(default)]
    pub platform_vendor: String,
    #[serde(default)]
    pub device_vendor: String,
    #[serde(default)]
    pub device_type: String,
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
    PreviewEnvelope {
        width: u32,
        height: u32,
    },
    SourceEnvelope {
        width: u32,
        height: u32,
    },
    RenderRegion {
        origin_x: u32,
        origin_y: u32,
        width: u32,
        height: u32,
        canvas_width: u32,
        canvas_height: u32,
        halo: u32,
    },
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
            Self::RenderRegion {
                origin_x,
                origin_y,
                width,
                height,
                canvas_width,
                canvas_height,
                halo,
            } => write!(
                formatter,
                "render region {width}x{height}+{origin_x}+{origin_y} with halo {halo} exceeds {canvas_width}x{canvas_height}"
            ),
            Self::UnknownCase(value) => write!(formatter, "unknown candidate case: {value}"),
            Self::ZeroExtent => write!(formatter, "image extent must be non-zero"),
        }
    }
}

impl std::error::Error for ContractError {}
pub mod gpu_abi;
pub mod gpu_budget;
pub mod hdr;
pub mod makeup_presets;
pub mod math;
pub mod memory;
pub mod semantics;
pub mod skin_texture;
pub use skin_texture::*;
pub mod skin_texture_bank;
pub use skin_texture_bank::*;
pub mod viewport;

pub use viewport::*;
