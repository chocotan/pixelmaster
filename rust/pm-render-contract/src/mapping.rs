//! Data layouts and bounds shared by image, sidecar and tensor resources.
use crate::{ProtocolError, ProtocolResult, RenderExtent, MAX_SOURCE_DIMENSION, MAX_SOURCE_PIXELS};
use serde::{Deserialize, Serialize};

pub const MAX_MAPPING_BYTES: u64 = 4_800_000_000;

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum MappingRole {
    Source,
    Sidecar,
    AiTensor,
    Frame,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ElementType {
    U8,
    U16,
    F16,
    F32,
}

impl ElementType {
    pub const fn bytes(self) -> u64 {
        match self {
            Self::U8 => 1,
            Self::F16|Self::U16 => 2,
            Self::F32 => 4,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct MappingDescriptor {
    pub role: MappingRole,
    pub element_type: ElementType,
    pub width: u32,
    pub height: u32,
    pub channels: u16,
    pub row_stride_bytes: u64,
    pub byte_len: u64,
    pub source_id: u64,
    pub revision: u64,
}

impl MappingDescriptor {
    pub fn tight(
        role: MappingRole,
        element_type: ElementType,
        width: u32,
        height: u32,
        channels: u16,
        source_id: u64,
        revision: u64,
    ) -> ProtocolResult<Self> {
        let row_stride_bytes = u64::from(width)
            .checked_mul(u64::from(channels))
            .and_then(|value| value.checked_mul(element_type.bytes()))
            .ok_or_else(|| ProtocolError::InvalidMapping("row stride overflow".into()))?;
        let byte_len = row_stride_bytes
            .checked_mul(u64::from(height))
            .ok_or_else(|| ProtocolError::InvalidMapping("mapping byte length overflow".into()))?;
        let descriptor = Self {
            role,
            element_type,
            width,
            height,
            channels,
            row_stride_bytes,
            byte_len,
            source_id,
            revision,
        };
        descriptor.validate()?;
        Ok(descriptor)
    }

    pub fn validate(self) -> ProtocolResult<()> {
        if self.width == 0 || self.height == 0 || self.channels == 0 || self.channels > 256 {
            return Err(ProtocolError::InvalidMapping(
                "dimensions and channels must be bounded and non-zero".into(),
            ));
        }
        if self.source_id == 0 || self.revision == 0 {
            return Err(ProtocolError::InvalidMapping(
                "source and revision identifiers must be non-zero".into(),
            ));
        }
        let minimum_stride = u64::from(self.width)
            .checked_mul(u64::from(self.channels))
            .and_then(|value| value.checked_mul(self.element_type.bytes()))
            .ok_or_else(|| ProtocolError::InvalidMapping("row stride overflow".into()))?;
        if self.row_stride_bytes < minimum_stride
            || !self
                .row_stride_bytes
                .is_multiple_of(self.element_type.bytes())
        {
            return Err(ProtocolError::InvalidMapping(
                "row stride is too small or misaligned for the element type".into(),
            ));
        }
        let expected_len = self
            .row_stride_bytes
            .checked_mul(u64::from(self.height))
            .ok_or_else(|| ProtocolError::InvalidMapping("mapping byte length overflow".into()))?;
        if self.byte_len != expected_len || self.byte_len == 0 || self.byte_len > MAX_MAPPING_BYTES
        {
            return Err(ProtocolError::InvalidMapping(
                "declared mapping length is not exact or exceeds the envelope".into(),
            ));
        }

        match self.role {
            MappingRole::Source => {
                if self.element_type != ElementType::F16 || self.channels != 4 {
                    return Err(ProtocolError::InvalidMapping(
                        "source layout must be interleaved RGBA-f16".into(),
                    ));
                }
                if self.row_stride_bytes != minimum_stride {
                    return Err(ProtocolError::InvalidMapping(
                        "source layout must be contiguous interleaved RGBA-f16".into(),
                    ));
                }
                validate_source_extent(self.width, self.height)?;
            }
            MappingRole::Frame => {
                if !matches!(self.element_type,ElementType::U8|ElementType::F32) || self.channels != 4 {
                    return Err(ProtocolError::InvalidMapping(
                        "frame layout must be RGBA8 or linear RGBA-f32".into(),
                    ));
                }
                if self.row_stride_bytes != minimum_stride {
                    return Err(ProtocolError::InvalidMapping(
                        "frame layout must be contiguous packed RGBA8".into(),
                    ));
                }
                RenderExtent::preview(self.width, self.height)
                    .map_err(|error| ProtocolError::InvalidMapping(error.to_string()))?;
                if self.element_type==ElementType::F32 && (self.width>1024 || self.height>1024) {
                    return Err(ProtocolError::InvalidMapping("float frame exceeds 1024 tile edge".into()));
                }
            }
            MappingRole::Sidecar | MappingRole::AiTensor => {
                validate_source_extent(self.width, self.height)?;
            }
        }
        Ok(())
    }

    pub fn byte_len_usize(self) -> ProtocolResult<usize> {
        usize::try_from(self.byte_len)
            .map_err(|_| ProtocolError::InvalidMapping("mapping does not fit usize".into()))
    }
}

fn validate_source_extent(width: u32, height: u32) -> ProtocolResult<()> {
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| ProtocolError::InvalidMapping("source pixel count overflow".into()))?;
    if width > MAX_SOURCE_DIMENSION || height > MAX_SOURCE_DIMENSION || pixels > MAX_SOURCE_PIXELS {
        return Err(ProtocolError::InvalidMapping(
            "mapping exceeds the source envelope".into(),
        ));
    }
    Ok(())
}
