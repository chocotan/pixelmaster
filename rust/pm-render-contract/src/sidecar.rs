//! Revisions, layouts and capacity limits for in-process render resources.
use crate::{
    MappingDescriptor, MappingRole, ProtocolError, ProtocolResult, MAX_COLOR_EDITOR_SELECTIONS,
    MAX_CURVE_SAMPLES, MAX_INPAINT_ATLAS, MAX_PREVIEW_PIXELS, MAX_SOURCE_PIXELS, MAX_WARP_ANCHORS,
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SidecarRevisions {
    pub ai_mask: u64,
    pub geometry: u64,
    pub face_mask: u64,
    pub subject_mask: u64,
    pub body_mask: u64,
    pub local_tone: u64,
    pub local_curve: u64,
    pub local_hsl: u64,
    pub custom_mask: u64,
    pub curve: u64,
    pub color_editor: u64,
    pub inpaint: u64,
}

impl SidecarRevisions {
    pub const fn get(self, kind: SidecarKind) -> u64 {
        match kind {
            SidecarKind::AiMask => self.ai_mask,
            SidecarKind::Geometry => self.geometry,
            SidecarKind::FaceMask => self.face_mask,
            SidecarKind::SubjectMask => self.subject_mask,
            SidecarKind::BodyMask => self.body_mask,
            SidecarKind::LocalTone => self.local_tone,
            SidecarKind::LocalCurve => self.local_curve,
            SidecarKind::LocalHsl => self.local_hsl,
            SidecarKind::CustomMask => self.custom_mask,
            SidecarKind::Curve => self.curve,
            SidecarKind::ColorEditor => self.color_editor,
            SidecarKind::Inpaint => self.inpaint,
            SidecarKind::SourceAnalysis | SidecarKind::TensorInput | SidecarKind::TensorOutput => 0,
        }
    }

    pub fn render_sidecars_match(self, other: Self) -> bool {
        SidecarKind::RENDER_SIDECARS
            .into_iter()
            .all(|kind| self.get(kind) == other.get(kind))
    }

    pub const fn max_curve_revision(self) -> u64 {
        let mut max = self.curve;
        if self.local_curve > max {
            max = self.local_curve;
        }
        if self.local_hsl > max {
            max = self.local_hsl;
        }
        if self.color_editor > max {
            max = self.color_editor;
        }
        max
    }

    pub fn validate_domains(
        self,
        geometry_revision: u64,
        curve_revision: u64,
    ) -> ProtocolResult<()> {
        if geometry_revision != self.geometry || curve_revision != self.max_curve_revision() {
            return Err(ProtocolError::InvalidPacket(
                "geometry/curve domain revisions do not match their sidecar revisions".into(),
            ));
        }
        Ok(())
    }

    pub fn monotonic_from(self, current: Self) -> bool {
        self.ai_mask >= current.ai_mask
            && self.geometry >= current.geometry
            && self.face_mask >= current.face_mask
            && self.subject_mask >= current.subject_mask
            && self.body_mask >= current.body_mask
            && self.local_tone >= current.local_tone
            && self.local_curve >= current.local_curve
            && self.local_hsl >= current.local_hsl
            && self.custom_mask >= current.custom_mask
            && self.curve >= current.curve
            && self.color_editor >= current.color_editor
            && self.inpaint >= current.inpaint
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RevisionSnapshot {
    pub source_id: u64,
    pub source_revision: u64,
    pub source_analysis_revision: u64,
    pub ai_revision: u64,
    pub geometry_revision: u64,
    pub curve_revision: u64,
    pub sidecars: SidecarRevisions,
    pub schema_revision: u64,
    pub params_revision: u64,
    pub generation: u64,
}

impl RevisionSnapshot {
    pub fn validate(self) -> ProtocolResult<()> {
        if self.source_id == 0
            || self.source_revision == 0
            || self.source_analysis_revision == 0
            || self.schema_revision == 0
            || self.params_revision == 0
            || self.generation == 0
        {
            return Err(ProtocolError::InvalidPacket(
                "source, parameter, and generation revisions must be non-zero".into(),
            ));
        }
        self.sidecars
            .validate_domains(self.geometry_revision, self.curve_revision)
    }

    pub fn validate_successor_of(self, current: Self) -> ProtocolResult<()> {
        self.validate()?;
        if current.source_id != self.source_id
            || current.source_revision != self.source_revision
            || self.source_analysis_revision < current.source_analysis_revision
            || self.ai_revision < current.ai_revision
            || self.geometry_revision < current.geometry_revision
            || self.curve_revision < current.curve_revision
            || !self.sidecars.monotonic_from(current.sidecars)
            || self.schema_revision != current.schema_revision
            || self.params_revision < current.params_revision
            || self.generation <= current.generation
        {
            return Err(ProtocolError::Stale(format!(
                "current={current:?}, next={self:?}"
            )));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, Ord, PartialEq, PartialOrd, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum SidecarKind {
    SourceAnalysis,
    AiMask,
    Geometry,
    FaceMask,
    SubjectMask,
    BodyMask,
    LocalTone,
    LocalCurve,
    LocalHsl,
    CustomMask,
    Curve,
    ColorEditor,
    Inpaint,
    TensorInput,
    TensorOutput,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum RevisionDomain {
    None,
    SourceAnalysis,
    Ai,
    Geometry,
    Curve,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SidecarDescriptorError {
    BadDescriptor(String),
    Capacity(String),
}

impl std::fmt::Display for SidecarDescriptorError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BadDescriptor(detail) | Self::Capacity(detail) => formatter.write_str(detail),
        }
    }
}

impl std::error::Error for SidecarDescriptorError {}

impl SidecarKind {
    pub const RENDER_SIDECARS: [Self; crate::MAX_RENDER_SIDECARS] = [
        Self::Geometry,
        Self::FaceMask,
        Self::SubjectMask,
        Self::BodyMask,
        Self::LocalTone,
        Self::LocalCurve,
        Self::LocalHsl,
        Self::CustomMask,
        Self::Curve,
        Self::ColorEditor,
        Self::Inpaint,
    ];

    pub const fn revision_domain(self) -> RevisionDomain {
        match self {
            Self::SourceAnalysis => RevisionDomain::SourceAnalysis,
            Self::AiMask
            | Self::FaceMask
            | Self::SubjectMask
            | Self::BodyMask
            | Self::LocalTone
            | Self::CustomMask
            | Self::Inpaint
            | Self::TensorOutput => RevisionDomain::Ai,
            Self::Geometry => RevisionDomain::Geometry,
            Self::Curve | Self::LocalCurve | Self::LocalHsl | Self::ColorEditor => {
                RevisionDomain::Curve
            }
            Self::TensorInput => RevisionDomain::None,
        }
    }

    pub const fn is_render_sidecar(self) -> bool {
        matches!(
            self,
            Self::Geometry
                | Self::FaceMask
                | Self::SubjectMask
                | Self::BodyMask
                | Self::LocalTone
                | Self::LocalCurve
                | Self::LocalHsl
                | Self::CustomMask
                | Self::Curve
                | Self::ColorEditor
                | Self::Inpaint
        )
    }

    pub fn validate_descriptor(
        self,
        descriptor: MappingDescriptor,
    ) -> Result<(), SidecarDescriptorError> {
        descriptor
            .validate()
            .map_err(|error| SidecarDescriptorError::BadDescriptor(error.to_string()))?;
        if descriptor.role == MappingRole::Sidecar {
            let tight_row_stride = u64::from(descriptor.width)
                .checked_mul(u64::from(descriptor.channels))
                .and_then(|value| value.checked_mul(descriptor.element_type.bytes()))
                .ok_or_else(|| {
                    SidecarDescriptorError::BadDescriptor(
                        "sidecar row stride overflows its element layout".into(),
                    )
                })?;
            if descriptor.row_stride_bytes != tight_row_stride {
                return Err(SidecarDescriptorError::BadDescriptor(
                    "sidecar mappings must use a tight interleaved row layout".into(),
                ));
            }
        }
        let valid = match self {
            Self::SourceAnalysis => {
                descriptor.role == MappingRole::Sidecar
                    && descriptor.element_type == crate::ElementType::F32
                    && descriptor.channels == 1
            }
            Self::AiMask => {
                descriptor.role == MappingRole::Sidecar
                    && matches!(
                        descriptor.element_type,
                        crate::ElementType::U8 | crate::ElementType::F16
                    )
                    && descriptor.channels == 1
            }
            Self::Geometry => {
                descriptor.role == MappingRole::Sidecar
                    && descriptor.element_type == crate::ElementType::F32
                    && ((descriptor.channels == 4 && descriptor.height == 1)
                        || (descriptor.channels == 2
                            && descriptor.width >= 1
                            && descriptor.height >= 1))
            }
            Self::FaceMask | Self::BodyMask => {
                descriptor.role == MappingRole::Sidecar
                    && descriptor.element_type == crate::ElementType::U8
                    && descriptor.channels == 4
            }
            Self::SubjectMask => {
                descriptor.role == MappingRole::Sidecar
                    && descriptor.element_type == crate::ElementType::U8
                    && descriptor.channels == 1
            }
            Self::LocalTone => {
                descriptor.role == MappingRole::Sidecar
                    && descriptor.element_type == crate::ElementType::U8
                    && matches!(descriptor.channels, 1 | 20 | 48 | 60 | 68)
            }
            Self::LocalCurve => {
                descriptor.role == MappingRole::Sidecar
                    && descriptor.element_type == crate::ElementType::F32
                    && descriptor.width == crate::LOCAL_CURVE_SAMPLES as u32
                    && descriptor.height == crate::LOCAL_ADJUSTMENT_RECORDS as u32
                    && descriptor.channels == 4
            }
            Self::LocalHsl => {
                descriptor.role == MappingRole::Sidecar
                    && descriptor.element_type == crate::ElementType::F32
                    && descriptor.width == 24
                    && descriptor.height == crate::LOCAL_ADJUSTMENT_RECORDS as u32
                    && descriptor.channels == 1
            }
            Self::CustomMask => {
                descriptor.role == MappingRole::Sidecar
                    && descriptor.element_type == crate::ElementType::U8
                    && (1..=crate::CUSTOM_MASK_SLOTS as u16).contains(&descriptor.channels)
            }
            Self::Curve => {
                descriptor.role == MappingRole::Sidecar
                    && descriptor.element_type == crate::ElementType::F32
                    && descriptor.channels == 4
                    && descriptor.height == 1
            }
            Self::ColorEditor => {
                descriptor.role == MappingRole::Sidecar
                    && descriptor.element_type == crate::ElementType::F32
                    && descriptor.channels == 12
                    && descriptor.height == 1
            }
            Self::Inpaint => {
                descriptor.role == MappingRole::Sidecar
                    && descriptor.element_type == crate::ElementType::U8
                    && descriptor.channels == 4
                    && descriptor.row_stride_bytes == u64::from(descriptor.width) * 4
            }
            Self::TensorInput | Self::TensorOutput => {
                descriptor.role == MappingRole::AiTensor
                    && matches!(
                        descriptor.element_type,
                        crate::ElementType::F16 | crate::ElementType::F32
                    )
            }
        };
        if !valid {
            return Err(SidecarDescriptorError::BadDescriptor(format!(
                "descriptor layout is invalid for {self:?}"
            )));
        }
        Ok(())
    }

    pub fn validate_capacity(
        self,
        descriptor: MappingDescriptor,
    ) -> Result<(), SidecarDescriptorError> {
        self.validate_descriptor(descriptor)?;
        let pixels = u64::from(descriptor.width) * u64::from(descriptor.height);
        let within = match self {
            Self::Geometry => {
                if descriptor.channels == 4 {
                    descriptor.width <= MAX_WARP_ANCHORS
                } else {
                    descriptor.width <= 4096 && descriptor.height <= 4096 && pixels <= 16_777_216
                }
            }
            Self::LocalCurve | Self::LocalHsl => {
                u64::from(descriptor.width) * u64::from(descriptor.height)
                    <= u64::from(crate::LOCAL_ADJUSTMENT_RECORDS as u32)
                        * u64::from(crate::LOCAL_CURVE_SAMPLES as u32)
            }
            Self::CustomMask | Self::LocalTone => pixels <= MAX_SOURCE_PIXELS,
            Self::FaceMask | Self::SubjectMask | Self::BodyMask => pixels <= MAX_PREVIEW_PIXELS,
            Self::Curve => descriptor.width <= MAX_CURVE_SAMPLES,
            Self::ColorEditor => descriptor.width <= MAX_COLOR_EDITOR_SELECTIONS,
            Self::Inpaint => {
                descriptor.width <= MAX_INPAINT_ATLAS && descriptor.height <= MAX_INPAINT_ATLAS
            }
            _ => true,
        };
        if !within {
            return Err(SidecarDescriptorError::Capacity(format!(
                "descriptor capacity is exceeded for {self:?}"
            )));
        }
        Ok(())
    }
}
