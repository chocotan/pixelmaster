use crate::{
    AiArtifactDescriptor, AiDiscardReason, AiTransaction, MappingDescriptor, MappingRole,
    ProtocolError, ProtocolResult, RenderRegion, SharedHandle, SourceEncoding, SourceMetadata,
    TensorBundleDescriptor, TensorDirection, CONTRACT_VERSION, MAX_COLOR_EDITOR_SELECTIONS,
    MAX_CURVE_SAMPLES, MAX_INPAINT_ATLAS, MAX_PREVIEW_PIXELS, MAX_SOURCE_PIXELS, MAX_WARP_ANCHORS,
};
#[cfg(target_os = "linux")]
use rustix::fd::{AsFd, BorrowedFd, OwnedFd};
#[cfg(target_os = "linux")]
use rustix::net::sockopt::{set_socket_timeout, Timeout};
#[cfg(target_os = "linux")]
use rustix::net::{
    recvmsg, sendmsg, socketpair, AddressFamily, RecvAncillaryBuffer, RecvAncillaryMessage,
    RecvFlags, ReturnFlags, SendAncillaryBuffer, SendAncillaryMessage, SendFlags, SocketFlags,
    SocketType,
};
use serde::{Deserialize, Serialize};
#[cfg(target_os = "linux")]
use std::io::{IoSlice, IoSliceMut};
#[cfg(target_os = "linux")]
use std::mem::MaybeUninit;
use std::time::Duration;

const MAGIC: [u8; 4] = *b"PMR2";
const HEADER_LEN: usize = 24;
pub const MAX_PROTOCOL_PAYLOAD: usize = 64 * 1024;
pub const MAX_PROTOCOL_FDS: usize = 4;
#[cfg(target_os = "linux")]
const MAX_PACKET: usize = HEADER_LEN + MAX_PROTOCOL_PAYLOAD;

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EyeRepair {
    pub radius_y: f32,
    pub pupil_size: f32,
    pub darken: f32,
    pub catchlight: Option<[f32; 2]>,
}

/// Repair geometry is in full-source pixel-center coordinates. Automatic Remove
/// must resolve and persist its offset before requesting a patch.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RemoveOperation {
    pub source_id: u64,
    pub source_revision: u64,
    pub inpaint_revision: u64,
    pub rect: [u32; 4],
    pub points: Vec<[f32; 2]>,
    /// 0 = Remove (resolved auto-heal), 1 = Heal, 2 = Clone, 3 = Red Eye, 4 = Pet Eye.
    pub mode: u8,
    pub radius: f32,
    pub feather: f32,
    pub opacity: f32,
    pub offset: [f32; 2],
    #[serde(default)]
    pub eye: Option<EyeRepair>,
}

impl RemoveOperation {
    pub fn validate(&self) -> ProtocolResult<()> {
        let [x,y,w,h] = self.rect;
        if self.source_id == 0 || self.source_revision == 0 || self.mode > 4
            || w == 0 || h == 0 || w > 1024 || h > 1024
            || x.checked_add(w).is_none() || y.checked_add(h).is_none()
            || self.points.is_empty() || self.points.len() > 1024
            || self.points.iter().flatten().chain(self.offset.iter())
                .chain([&self.radius, &self.feather, &self.opacity]).any(|v| !v.is_finite())
            || !(1.0..=64.0).contains(&self.radius)
            || !(0.0..=1.0).contains(&self.feather) || !(0.0..=1.0).contains(&self.opacity)
        {
            return Err(ProtocolError::InvalidPacket("invalid bounded Remove operation".into()));
        }
        if (self.mode >= 3) != self.eye.is_some() {
            return Err(ProtocolError::InvalidPacket("eye parameters do not match Remove mode".into()));
        }
        if let Some(eye) = &self.eye {
            if self.points.len() != 1 || !eye.radius_y.is_finite()
                || !(1.0..=64.0).contains(&eye.radius_y)
                || !eye.pupil_size.is_finite() || !(0.0..=1.0).contains(&eye.pupil_size)
                || !eye.darken.is_finite() || !(0.0..=1.0).contains(&eye.darken)
                || eye.catchlight.is_some_and(|p| p.iter().any(|v| !v.is_finite() || v.abs() > 1.0))
            {
                return Err(ProtocolError::InvalidPacket("invalid bounded eye parameters".into()));
            }
        }
        Ok(())
    }

    pub fn validate_source(&self, width: u32, height: u32) -> ProtocolResult<()> {
        self.validate()?;
        let [x,y,w,h] = self.rect;
        if x > width || y > height || w > width-x || h > height-y
            || self.offset[0].abs() > width as f32 || self.offset[1].abs() > height as f32
            || self.points.iter().any(|p| p[0] < 0.5 || p[1] < 0.5 || p[0] > width as f32-0.5 || p[1] > height as f32-0.5)
        {
            return Err(ProtocolError::InvalidPacket("Remove coordinates exceed source".into()));
        }
        Ok(())
    }
}

pub const RENDER_SCHEMA_REVISION: u64 = 19;

/// Read-only Remove diagnostics. Dust returns candidate metadata; visualization
/// consumes a sealed, encoded preview after tone/color and returns display RGBA.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RemoveDiagnostic {
    pub source_id: u64,
    pub source_revision: u64,
    pub inpaint_revision: u64,
    pub width: u32,
    pub height: u32,
    pub sensitivity: u8,
    pub visualize: bool,
}
impl RemoveDiagnostic {
    pub fn validate(&self) -> ProtocolResult<()> {
        let max_edge = if self.visualize { 2048 } else { 1024 };
        if self.source_id == 0 || self.source_revision == 0 || self.sensitivity > 100
            || self.width == 0 || self.height == 0 || self.width > max_edge || self.height > max_edge {
            return Err(ProtocolError::InvalidPacket("invalid bounded Remove diagnostic".into()));
        }
        Ok(())
    }
    fn validate_mapping(&self, descriptor: &MappingDescriptor) -> ProtocolResult<()> {
        self.validate()?;
        descriptor.validate()?;
        if descriptor.role != MappingRole::Frame || descriptor.source_id != self.source_id
            || descriptor.element_type!=crate::ElementType::U8
            || descriptor.width != self.width || descriptor.height != self.height {
            return Err(ProtocolError::InvalidPacket("Remove diagnostic mapping mismatch".into()));
        }
        Ok(())
    }
}

#[cfg(test)]
mod remove_tests {
    use super::*;

    fn operation() -> RemoveOperation {
        RemoveOperation { source_id: 1, source_revision: 2, inpaint_revision: 0,
            rect: [0,0,16,16], points: vec![[8.5,8.5]], mode: 2,
            radius: 4.0, feather: 0.5, opacity: 1.0, offset: [4.0,0.0], eye: None }
    }

    #[test]
    fn remove_rejects_hostile_geometry_and_parameters() {
        let valid = operation();
        valid.validate_source(32,16).unwrap();
        for bad in [
            RemoveOperation { radius: f32::NAN, ..valid.clone() },
            RemoveOperation { opacity: 1.01, ..valid.clone() },
            RemoveOperation { mode: 3, ..valid.clone() },
            RemoveOperation { source_id: 0, ..valid.clone() },
            RemoveOperation { points: vec![[8.0,8.0];1025], ..valid.clone() },
            RemoveOperation { rect: [u32::MAX,0,16,16], ..valid.clone() },
            RemoveOperation { offset: [f32::INFINITY,0.0], ..valid.clone() },
        ] { assert!(bad.validate().is_err()); }
        assert!(valid.validate_source(8,16).is_err());
        assert!(RemoveOperation { points: vec![[32.0,8.5]], ..valid }.validate_source(32,16).is_err());
    }

    #[test]
    fn remove_wire_messages_round_trip_and_require_sealed_patch_fd() {
        let operation = operation();
        for message in [Message::RemovePatch { operation: operation.clone() },
            Message::RemoveScores { operation: operation.clone() },
            Message::RemoveScoresReady { operation: operation.clone(), scores: vec![1.0;48] }] {
            message.validate().unwrap();
            let bytes = serde_json::to_vec(&message).unwrap();
            assert_eq!(deserialize_message(&bytes).unwrap(),message);
        }
        let descriptor = MappingDescriptor::tight(MappingRole::Frame,crate::ElementType::U8,16,16,4,1,3).unwrap();
        let patch = Message::RemovePatchReady { operation: operation.clone(), descriptor };
        patch.validate().unwrap();
        assert_eq!(patch.expected_fds(),1);
        assert!(Message::RemoveScoresReady { operation, scores: vec![1.0;47] }.validate().is_err());
    }

    #[test]
    fn remove_diagnostics_validate_kind_dimensions_identity_and_sealed_input() {
        let operation=RemoveDiagnostic { source_id:1,source_revision:2,inpaint_revision:0,
            width:128,height:96,sensitivity:80,visualize:false };
        let descriptor=MappingDescriptor::tight(MappingRole::Frame,crate::ElementType::U8,128,96,4,1,3).unwrap();
        let dust=Message::RemoveDiagnostics { operation:operation.clone(),input:None };
        dust.validate().unwrap();
        assert_eq!(dust.expected_fds(),0);
        let vis=Message::RemoveDiagnostics { operation:RemoveDiagnostic { visualize:true,..operation.clone() },input:Some(descriptor) };
        vis.validate().unwrap();
        assert_eq!(vis.expected_fds(),1);
        assert_eq!(deserialize_message(&serde_json::to_vec(&vis).unwrap()).unwrap(),vis);
        assert!(Message::RemoveDiagnostics { operation:operation.clone(),input:Some(descriptor) }.validate().is_err());
        assert!(Message::RemoveDiagnostics { operation:RemoveDiagnostic { visualize:true,..operation.clone() },input:None }.validate().is_err());
        assert!(RemoveDiagnostic { width:1025,..operation.clone() }.validate().is_err());
        assert!(RemoveDiagnostic { sensitivity:101,..operation.clone() }.validate().is_err());
        assert!(RemoveDiagnostic { source_revision:0,..operation.clone() }.validate().is_err());
        assert!(Message::RemoveDiagnosticsReady { operation:RemoveDiagnostic { source_id:2,..operation },descriptor }.validate().is_err());
    }
}
pub const AOT_PIPELINE_REVISION: u64 = 34;
pub const RENDER_PARAMETER_FLOATS: usize = 1792;

pub const LOCAL_ADJUSTMENT_RECORDS: usize = 110;
pub const LOCAL_ADJUSTMENT_MASKS: usize = 6;
pub const LOCAL_ADJUSTMENT_SEMANTICS: usize = 17;
pub const CUSTOM_MASK_SLOTS: usize = 8;
pub const LOCAL_CURVE_SAMPLES: usize = 256;
pub const LOCAL_CURVE_FLOATS: usize = LOCAL_ADJUSTMENT_RECORDS * LOCAL_CURVE_SAMPLES * 4;
pub const LOCAL_HSL_FLOATS: usize = LOCAL_ADJUSTMENT_RECORDS * 24;

pub mod render_parameter_index {
    pub const HDR_ENABLED:usize=1733;
    pub const HDR_MAX_EV:usize=1734;
    pub const SDR_RENDITION_BASE:usize=1735;
    pub const EXPORT_HDR:usize=1741;
    pub const NEUTRAL_GRAY_STEREOSCOPIC:usize=1742;
    pub const TEETH_BRIGHTNESS: usize = 1743;
    pub const TEETH_DESATURATION: usize = 1744;
    pub const SKIN_TEMPERATURE: usize = 1745;
    pub const SKIN_TINT: usize = 1746;
    pub const SILKWORM: usize = 1747;
    pub const BODY_SLIM: usize = 1748;
    pub const LONG_LEGS: usize = 1749;
    pub const FADE: usize = 1750;
    pub const SOFT_GLOW: usize = 1751;
    pub const PORTRAIT_BLUR: usize = 1752;
    pub const COLOR_DISPERSION: usize = 1753;
    pub const RADIAL_BLUR: usize = 1754;
    pub const DISTORTION: usize = 1755;
    pub const CHROMATIC_ABERRATION: usize = 1756;
    pub const KEYSTONE_V: usize = 1757;
    pub const KEYSTONE_H: usize = 1758;
    pub const PIXCAKE_WB_MATRIX_BASE: usize = 1759;
    pub const PIXCAKE_WB_ENABLED: usize = 1768;
    pub const EXPOSURE: usize = 0;
    pub const CONTRAST: usize = 1;
    pub const HIGHLIGHTS: usize = 2;
    pub const SHADOWS: usize = 3;
    pub const WHITES: usize = 4;
    pub const BLACKS: usize = 5;
    pub const KELVIN: usize = 6;
    pub const TEMPERATURE: usize = 7;
    pub const TINT: usize = 8;
    pub const LEVELS_IN_BLACK: usize = 9;
    pub const LEVELS_IN_WHITE: usize = 10;
    pub const LEVELS_GAMMA: usize = 11;
    pub const LEVELS_OUT_BLACK: usize = 12;
    pub const LEVELS_OUT_WHITE: usize = 13;
    pub const BRIGHTNESS: usize = 14;
    pub const SATURATION: usize = 15;
    pub const VIBRANCE: usize = 16;
    pub const APPLY_CURVE: usize = 17;
    pub const LOCAL_MASK: usize = 18;
    pub const LOCAL_EXPOSURE: usize = 19;
    pub const LOCAL_CONTRAST: usize = 20;
    pub const LOCAL_HIGHLIGHTS: usize = 21;
    pub const LOCAL_SHADOWS: usize = 22;
    pub const LOCAL_WHITES: usize = 23;
    pub const LOCAL_BLACKS: usize = 24;
    pub const LOCAL_BRIGHTNESS: usize = 25;
    pub const LOCAL_VIBRANCE: usize = 26;
    pub const LOCAL_SATURATION: usize = 27;
    pub const GRADING_BASE: usize = 28;
    pub const CALIBRATION_BASE: usize = 39;
    pub const HSL_BASE: usize = 45;
    pub const COLOR_EDITOR_BASE: usize = 69;
    pub const COLOR_EDITOR_SHOW_MASK: usize = 117;
    pub const RGB_LEVELS_BASE: usize = 118;
    pub const CALIBRATION_MATRIX_BASE: usize = 133;
    pub const CALIBRATION_MATRIX_ENABLED: usize = 142;
    pub const TEXTURE: usize = 143;
    pub const CLARITY: usize = 144;
    pub const DEHAZE: usize = 145;
    pub const SHARPEN: usize = 146;
    pub const NOISE_REDUCTION: usize = 147;
    pub const SHARPEN_RADIUS: usize = 148;
    pub const SHARPEN_DETAIL: usize = 149;
    pub const COLOR_NOISE: usize = 150;
    pub const LOCAL_TEXTURE: usize = 151;
    pub const LOCAL_CLARITY: usize = 152;
    pub const LOCAL_DEHAZE: usize = 153;
    pub const SKIN_SMOOTH: usize = 154;
    pub const BLEMISH: usize = 155;
    pub const KEEP_TEXTURE: usize = 156;
    pub const DEOIL: usize = 157;
    pub const SKIN_TEXTURE: usize = 158;
    pub const SKIN_GLOW: usize = 159;
    pub const SKIN_WHITEN: usize = 160;
    pub const SKIN_RUDDY: usize = 161;
    pub const FACE_BRIGHT: usize = 162;
    pub const FACE_SKIN_UNIFORM: usize = 163;
    pub const GRAIN_AMOUNT: usize = 164;
    pub const GRAIN_SIZE: usize = 165;
    pub const VIGNETTE: usize = 166;
    pub const VIGNETTE_MID: usize = 167;
    pub const TONE_LOW_EV: usize = 168;
    pub const TONE_MEDIAN_EV: usize = 169;
    pub const TONE_HIGH_EV: usize = 170;
    pub const LOCAL_SEMANTIC: usize = 171;
    pub const SOURCE_RAW_DEFAULTS: usize = 172;
    pub const RAW_DEFAULT_GAIN: usize = 173;
    /// Sparse local adjustment records: count, then key + 12 controls.
    pub const LOCAL_ADJUSTMENT_COUNT: usize = 174;
    pub const LOCAL_ADJUSTMENT_BANK: usize = 175;
    pub const LOCAL_ADJUSTMENT_MAX_RECORDS: usize = crate::LOCAL_ADJUSTMENT_RECORDS;
    pub const LOCAL_ADJUSTMENT_RECORD_VALUES: usize = 13;
    pub const LOCAL_ADJUSTMENT_VALUE_COUNT: usize = 12;
    // Cosmetic controls follow the complete sparse local bank (175 + 110 * 13).
    pub const BODY_SKIN_UNIFORM: usize = 1605;
    pub const DARK_CIRCLE: usize = 1606;
    pub const TEETH_WHITE: usize = 1607;
    pub const EYE_BRIGHT: usize = 1608;
    pub const EYE_RED: usize = 1609;
    pub const EDIT_BW_ENABLED:usize=1610;
    pub const EDIT_BW_MIX:usize=1611;
    pub const EDIT_GRADING:usize=1619;
    pub const EDIT_GRADING_ENABLED:usize=1631;
    pub const EDIT_GRADING_BLENDING:usize=1632;
    pub const EDIT_GRADING_BALANCE:usize=1633;
    pub const EDIT_POINT_COUNT:usize=1634;
    pub const EDIT_POINT_COLORS:usize=1635;
    pub const EDIT_VIGNETTE_STYLE:usize=1715;
    pub const EDIT_VIGNETTE_FEATHER:usize=1716;
    pub const EDIT_VIGNETTE_ROUNDNESS:usize=1717;
    pub const EDIT_VIGNETTE_HIGHLIGHTS:usize=1718;
    pub const EDIT_GRAIN_ROUGHNESS:usize=1719;
    pub const PARAMETRIC_REGIONS:usize=1720;
    pub const PARAMETRIC_SPLITS:usize=1724;
    pub const NOISE_DETAIL_BASE:usize=1727;
    pub const CROP_ACTIVE:usize=1770;
    pub const CROP_AFFINE:usize=1771;
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct RenderParameterBlock {
    pub blocks: [[[f32; 4]; 32]; 14],
}

impl Default for RenderParameterBlock {
    fn default() -> Self {
        use render_parameter_index as index;
        let mut block = Self {
            blocks: [[[0.0; 4]; 32]; 14],
        };
        block.set(index::LEVELS_IN_WHITE, 1.0);
        block.set(index::LEVELS_GAMMA, 1.0);
        block.set(index::LEVELS_OUT_WHITE, 1.0);
        block.set(index::APPLY_CURVE, 1.0);
        block.set(index::SHARPEN_RADIUS, 1.0);
        block.set(index::SHARPEN_DETAIL, 25.0);
        block.set(index::KEEP_TEXTURE, 50.0);
        block.set(index::TEETH_BRIGHTNESS, 70.0);
        block.set(index::TEETH_DESATURATION, 70.0);
        block.set(index::GRAIN_SIZE, 1.0);
        block.set(index::VIGNETTE_MID, 50.0);
        block.set(index::EDIT_GRADING_BLENDING,0.5);
        block.set(index::EDIT_VIGNETTE_FEATHER,0.5);
        block.set(index::EDIT_GRAIN_ROUGHNESS,0.5);
        block.set(index::PARAMETRIC_SPLITS,0.25);
        block.set(index::PARAMETRIC_SPLITS+1,0.5);
        block.set(index::PARAMETRIC_SPLITS+2,0.75);
        block.set(index::NOISE_DETAIL_BASE,50.0);
        block.set(index::NOISE_DETAIL_BASE+2,50.0);
        block.set(index::NOISE_DETAIL_BASE+3,50.0);
        block.set(index::HDR_MAX_EV,3.0);
        for channel in 0..3 {
            let base = index::RGB_LEVELS_BASE + channel * 5;
            block.set(base + 1, 1.0);
            block.set(base + 2, 1.0);
            block.set(base + 4, 1.0);
            block.set(index::CALIBRATION_MATRIX_BASE + channel * 3 + channel, 1.0);
        }
        block
    }
}

impl RenderParameterBlock {
    pub fn get(&self, index: usize) -> f32 {
        assert!(index < RENDER_PARAMETER_FLOATS);
        self.blocks[index / 128][index % 128 / 4][index % 4]
    }

    pub fn set(&mut self, index: usize, value: f32) {
        assert!(index < RENDER_PARAMETER_FLOATS);
        self.blocks[index / 128][index % 128 / 4][index % 4] = value;
    }

    pub fn as_flat_vec(&self) -> Vec<f32> {
        self.blocks
            .iter()
            .flatten()
            .flat_map(|lane| lane.iter().copied())
            .collect()
    }

    pub fn as_canonical_bytes(&self) -> [u8; RENDER_PARAMETER_FLOATS * 4] {
        let mut bytes = [0u8; RENDER_PARAMETER_FLOATS * 4];
        for (index, value) in self.as_flat_vec().into_iter().enumerate() {
            bytes[index * 4..(index + 1) * 4].copy_from_slice(&value.to_bits().to_le_bytes());
        }
        bytes
    }

    pub fn bitwise_eq(&self, other: &Self) -> bool {
        self.as_canonical_bytes() == other.as_canonical_bytes()
    }

    pub fn validate(&self) -> ProtocolResult<()> {
        if self
            .blocks
            .iter()
            .flatten()
            .flatten()
            .any(|value| !value.is_finite())
        {
            return Err(ProtocolError::InvalidPacket(
                "render parameter block contains a non-finite value".into(),
            ));
        }
        use render_parameter_index as index;
        if [index::SKIN_TEMPERATURE, index::SKIN_TINT].into_iter()
            .any(|slot| !(-100.0..=100.0).contains(&self.get(slot)))
        {
            return Err(ProtocolError::InvalidPacket(
                "skin temperature and tint must be within -100..100".into(),
            ));
        }
        if ![0.0,1.0].contains(&self.get(index::HDR_ENABLED)) || ![0.0,1.0].contains(&self.get(index::EXPORT_HDR))
            || !(0.0..=5.0).contains(&self.get(index::HDR_MAX_EV))
            || (index::SDR_RENDITION_BASE..index::EXPORT_HDR).any(|i|!(-100.0..=100.0).contains(&self.get(i)))
            || (self.get(index::EXPORT_HDR)==1.0 && self.get(index::HDR_ENABLED)!=1.0) {
            return Err(ProtocolError::InvalidPacket("invalid HDR rendition parameters".into()));
        }
        Ok(())
    }
}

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
    pub aot_revision: u64,
    pub params_revision: u64,
    pub generation: u64,
}

impl RevisionSnapshot {
    pub fn validate(self) -> ProtocolResult<()> {
        if self.source_id == 0
            || self.source_revision == 0
            || self.source_analysis_revision == 0
            || self.schema_revision == 0
            || self.aot_revision == 0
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
            || self.aot_revision != current.aot_revision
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

impl SidecarDescriptorError {
    pub const fn code(&self) -> ErrorCode {
        match self {
            Self::BadDescriptor(_) => ErrorCode::BadDescriptor,
            Self::Capacity(_) => ErrorCode::Capacity,
        }
    }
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
                    && descriptor.channels == 4
                    && descriptor.height == 1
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
            Self::Geometry => descriptor.width <= MAX_WARP_ANCHORS,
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

#[derive(Debug)]
pub struct Packet {
    pub request_id: u64,
    pub message: Message,
    pub fds: Vec<SharedHandle>,
}

#[cfg(target_os = "linux")]
#[derive(Debug)]
pub struct ProtocolSocket {
    fd: OwnedFd,
}

#[cfg(target_os = "linux")]
impl ProtocolSocket {
    pub fn pair() -> ProtocolResult<(Self, Self)> {
        let (left, right) = socketpair(
            AddressFamily::UNIX,
            SocketType::SEQPACKET,
            SocketFlags::CLOEXEC,
            None,
        )?;
        Ok((Self { fd: left }, Self { fd: right }))
    }

    pub fn from_owned_fd(fd: OwnedFd) -> Self {
        Self { fd }
    }

    pub fn into_owned_fd(self) -> OwnedFd {
        self.fd
    }

    pub fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }

    pub fn set_timeout(&self, timeout: Duration) -> ProtocolResult<()> {
        set_socket_timeout(&self.fd, Timeout::Recv, Some(timeout))?;
        set_socket_timeout(&self.fd, Timeout::Send, Some(timeout))?;
        Ok(())
    }

    pub fn send(
        &self,
        request_id: u64,
        message: &Message,
        fds: &[BorrowedFd<'_>],
    ) -> ProtocolResult<()> {
        if request_id == 0 {
            return Err(ProtocolError::InvalidPacket(
                "request ID must be non-zero".into(),
            ));
        }
        message.validate()?;
        let expected_fds = message.expected_fds();
        if fds.len() != expected_fds {
            return Err(ProtocolError::DescriptorCount {
                expected: expected_fds,
                actual: fds.len(),
            });
        }
        let payload = serde_json::to_vec(message)?;
        if payload.len() > MAX_PROTOCOL_PAYLOAD {
            return Err(ProtocolError::InvalidPacket(
                "message payload exceeds the protocol envelope".into(),
            ));
        }
        let mut packet = Vec::with_capacity(HEADER_LEN + payload.len());
        packet.extend_from_slice(&MAGIC);
        packet.extend_from_slice(&(CONTRACT_VERSION as u16).to_le_bytes());
        packet.extend_from_slice(&(HEADER_LEN as u16).to_le_bytes());
        packet.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        packet.extend_from_slice(&(fds.len() as u16).to_le_bytes());
        packet.extend_from_slice(&0u16.to_le_bytes());
        packet.extend_from_slice(&request_id.to_le_bytes());
        packet.extend_from_slice(&payload);

        let mut ancillary_space =
            [MaybeUninit::<u8>::uninit(); rustix::cmsg_space!(ScmRights(MAX_PROTOCOL_FDS))];
        let mut control = SendAncillaryBuffer::new(&mut ancillary_space);
        if !fds.is_empty() && !control.push(SendAncillaryMessage::ScmRights(fds)) {
            return Err(ProtocolError::InvalidPacket(
                "failed to construct SCM_RIGHTS control message".into(),
            ));
        }
        let sent = sendmsg(
            &self.fd,
            &[IoSlice::new(&packet)],
            &mut control,
            SendFlags::NOSIGNAL,
        )?;
        if sent != packet.len() {
            return Err(ProtocolError::InvalidPacket(
                "SOCK_SEQPACKET send was truncated".into(),
            ));
        }
        Ok(())
    }

    pub fn recv(&self) -> ProtocolResult<Packet> {
        let mut packet = vec![0u8; MAX_PACKET];
        let mut ancillary_space =
            [MaybeUninit::<u8>::uninit(); rustix::cmsg_space!(ScmRights(MAX_PROTOCOL_FDS))];
        let mut control = RecvAncillaryBuffer::new(&mut ancillary_space);
        let received = recvmsg(
            &self.fd,
            &mut [IoSliceMut::new(&mut packet)],
            &mut control,
            RecvFlags::CMSG_CLOEXEC | RecvFlags::TRUNC,
        )?;
        if received.bytes == 0 {
            return Err(ProtocolError::ConnectionClosed);
        }
        if received
            .flags
            .intersects(ReturnFlags::TRUNC | ReturnFlags::CTRUNC)
            || received.bytes > packet.len()
        {
            return Err(ProtocolError::InvalidPacket(
                "packet or SCM_RIGHTS data was truncated".into(),
            ));
        }
        packet.truncate(received.bytes);

        let mut fds = Vec::new();
        for message in control.drain() {
            if let RecvAncillaryMessage::ScmRights(received_fds) = message {
                fds.extend(received_fds);
            }
        }
        let parsed = parse_packet(&packet, fds.len())?;
        let message = deserialize_message(parsed.payload)?;
        message.validate()?;
        let expected_fds = message.expected_fds();
        if parsed.fd_count != fds.len() || expected_fds != fds.len() {
            return Err(ProtocolError::DescriptorCount {
                expected: expected_fds,
                actual: fds.len(),
            });
        }
        Ok(Packet {
            request_id: parsed.request_id,
            message,
            fds,
        })
    }
}

#[cfg(not(target_os = "linux"))]
#[derive(Debug)]
pub struct ProtocolSocket {
    stream: std::net::TcpStream,
}

#[cfg(not(target_os = "linux"))]
impl ProtocolSocket {
    pub fn pair() -> ProtocolResult<(Self, Self)> {
        let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
        let addr = listener.local_addr()?;
        let client = std::net::TcpStream::connect(addr)?;
        let (server, _) = listener.accept()?;
        let _ = client.set_nodelay(true);
        let _ = server.set_nodelay(true);
        Ok((Self { stream: server }, Self { stream: client }))
    }

    pub fn from_tcp_stream(stream: std::net::TcpStream) -> Self {
        let _ = stream.set_nodelay(true);
        Self { stream }
    }

    pub fn set_timeout(&self, timeout: Duration) -> ProtocolResult<()> {
        self.stream.set_read_timeout(Some(timeout))?;
        self.stream.set_write_timeout(Some(timeout))?;
        Ok(())
    }

    pub fn wait_readable(&self, timeout: Duration) -> ProtocolResult<bool> {
        let mut probe = [0u8; 1];
        if timeout.is_zero() {
            self.stream.set_nonblocking(true)?;
            let result = match self.stream.peek(&mut probe) {
                Ok(_) => Ok(true),
                Err(error)
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    Ok(false)
                }
                Err(error) => Err(error.into()),
            };
            let _ = self.stream.set_nonblocking(false);
            return result;
        }
        let prev = self.stream.read_timeout()?;
        self.stream.set_read_timeout(Some(timeout))?;
        let result = match self.stream.peek(&mut probe) {
            Ok(_) => Ok(true),
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                Ok(false)
            }
            Err(error) => Err(error.into()),
        };
        let _ = self.stream.set_read_timeout(prev);
        result
    }

    pub fn send(
        &self,
        request_id: u64,
        message: &Message,
        fds: &[crate::SharedHandleRef<'_>],
    ) -> ProtocolResult<()> {
        use std::io::Write;

        if request_id == 0 {
            return Err(ProtocolError::InvalidPacket(
                "request ID must be non-zero".into(),
            ));
        }
        message.validate()?;
        let expected_fds = message.expected_fds();
        if fds.len() != expected_fds {
            return Err(ProtocolError::DescriptorCount {
                expected: expected_fds,
                actual: fds.len(),
            });
        }
        let payload = serde_json::to_vec(message)?;
        if payload.len() > MAX_PROTOCOL_PAYLOAD {
            return Err(ProtocolError::InvalidPacket(
                "message payload exceeds the protocol envelope".into(),
            ));
        }

        let mut frame = Vec::with_capacity(HEADER_LEN + payload.len() + fds.len() * 128);
        frame.extend_from_slice(&MAGIC);
        frame.extend_from_slice(&(CONTRACT_VERSION as u16).to_le_bytes());
        frame.extend_from_slice(&(HEADER_LEN as u16).to_le_bytes());
        frame.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        frame.extend_from_slice(&(fds.len() as u16).to_le_bytes());
        frame.extend_from_slice(&0u16.to_le_bytes());
        frame.extend_from_slice(&request_id.to_le_bytes());
        frame.extend_from_slice(&payload);
        for handle in fds {
            let path_str = handle.path().to_str().ok_or_else(|| {
                ProtocolError::InvalidMapping("shared mapping path is not valid UTF-8".into())
            })?;
            let path_bytes = path_str.as_bytes();
            let path_len = u32::try_from(path_bytes.len()).map_err(|_| {
                ProtocolError::InvalidPacket("shared mapping path exceeds u32 length".into())
            })?;
            frame.extend_from_slice(&path_len.to_le_bytes());
            frame.extend_from_slice(path_bytes);
        }

        let mut writer = &self.stream;
        writer.write_all(&frame)?;
        writer.flush()?;
        Ok(())
    }

    pub fn recv(&self) -> ProtocolResult<Packet> {
        use std::io::Read;

        let mut reader = &self.stream;
        let mut header = [0u8; HEADER_LEN];
        match reader.read_exact(&mut header) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
                return Err(ProtocolError::ConnectionClosed);
            }
            Err(error) => return Err(error.into()),
        }
        if header[..4] != MAGIC {
            return Err(ProtocolError::InvalidPacket(
                "packet header is missing or has the wrong magic".into(),
            ));
        }
        let schema = u16::from_le_bytes(header[4..6].try_into().unwrap());
        if schema != CONTRACT_VERSION as u16 {
            return Err(ProtocolError::SchemaMismatch {
                expected: CONTRACT_VERSION as u16,
                actual: schema,
            });
        }
        let header_len = u16::from_le_bytes(header[6..8].try_into().unwrap()) as usize;
        let payload_len = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
        let fd_count = u16::from_le_bytes(header[12..14].try_into().unwrap()) as usize;
        let flags = u16::from_le_bytes(header[14..16].try_into().unwrap());
        let request_id = u64::from_le_bytes(header[16..24].try_into().unwrap());
        if header_len != HEADER_LEN
            || payload_len > MAX_PROTOCOL_PAYLOAD
            || fd_count > MAX_PROTOCOL_FDS
            || flags != 0
            || request_id == 0
        {
            return Err(ProtocolError::InvalidPacket(
                "packet lengths, flags, IDs, or descriptor count are invalid".into(),
            ));
        }

        let mut payload = vec![0u8; payload_len];
        reader.read_exact(&mut payload)?;

        let mut fds = Vec::with_capacity(fd_count);
        for _ in 0..fd_count {
            let mut len_buf = [0u8; 4];
            reader.read_exact(&mut len_buf)?;
            let path_len = u32::from_le_bytes(len_buf) as usize;
            if path_len == 0 || path_len > 4096 {
                return Err(ProtocolError::InvalidPacket(
                    "invalid shared mapping path length".into(),
                ));
            }
            let mut path_bytes = vec![0u8; path_len];
            reader.read_exact(&mut path_bytes)?;
            let path_str = String::from_utf8(path_bytes).map_err(|_| {
                ProtocolError::InvalidPacket("shared mapping path is not UTF-8".into())
            })?;
            fds.push(SharedHandle::open_received(std::path::PathBuf::from(
                path_str,
            ))?);
        }

        let message = deserialize_message(&payload)?;
        message.validate()?;
        let expected_fds = message.expected_fds();
        if fd_count != fds.len() || expected_fds != fds.len() {
            return Err(ProtocolError::DescriptorCount {
                expected: expected_fds,
                actual: fds.len(),
            });
        }
        Ok(Packet {
            request_id,
            message,
            fds,
        })
    }
}

fn deserialize_message(payload: &[u8]) -> ProtocolResult<Message> {
    let message: Message = serde_json::from_slice(payload)?;
    if serde_json::to_vec(&message)? != payload {
        return Err(ProtocolError::InvalidPacket(
            "message is not in the canonical wire encoding".into(),
        ));
    }
    Ok(message)
}

#[cfg(target_os = "linux")]
struct ParsedPacket<'a> {
    request_id: u64,
    fd_count: usize,
    payload: &'a [u8],
}

#[cfg(target_os = "linux")]
fn parse_packet(packet: &[u8], actual_fds: usize) -> ProtocolResult<ParsedPacket<'_>> {
    if packet.len() < HEADER_LEN || packet[..4] != MAGIC {
        return Err(ProtocolError::InvalidPacket(
            "packet header is missing or has the wrong magic".into(),
        ));
    }
    let schema = u16::from_le_bytes(packet[4..6].try_into().unwrap());
    if schema != CONTRACT_VERSION as u16 {
        return Err(ProtocolError::SchemaMismatch {
            expected: CONTRACT_VERSION as u16,
            actual: schema,
        });
    }
    let header_len = u16::from_le_bytes(packet[6..8].try_into().unwrap()) as usize;
    let payload_len = u32::from_le_bytes(packet[8..12].try_into().unwrap()) as usize;
    let fd_count = u16::from_le_bytes(packet[12..14].try_into().unwrap()) as usize;
    let flags = u16::from_le_bytes(packet[14..16].try_into().unwrap());
    let request_id = u64::from_le_bytes(packet[16..24].try_into().unwrap());
    if header_len != HEADER_LEN
        || payload_len > MAX_PROTOCOL_PAYLOAD
        || fd_count > MAX_PROTOCOL_FDS
        || flags != 0
        || request_id == 0
        || header_len.checked_add(payload_len) != Some(packet.len())
    {
        return Err(ProtocolError::InvalidPacket(
            "packet lengths, flags, IDs, or descriptor count are invalid".into(),
        ));
    }
    if fd_count != actual_fds {
        return Err(ProtocolError::DescriptorCount {
            expected: fd_count,
            actual: actual_fds,
        });
    }
    Ok(ParsedPacket {
        request_id,
        fd_count,
        payload: &packet[HEADER_LEN..],
    })
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    fn packet(schema: u16, payload: &[u8], declared_fds: u16) -> Vec<u8> {
        let mut packet = Vec::new();
        packet.extend_from_slice(&MAGIC);
        packet.extend_from_slice(&schema.to_le_bytes());
        packet.extend_from_slice(&(HEADER_LEN as u16).to_le_bytes());
        packet.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        packet.extend_from_slice(&declared_fds.to_le_bytes());
        packet.extend_from_slice(&0u16.to_le_bytes());
        packet.extend_from_slice(&1u64.to_le_bytes());
        packet.extend_from_slice(payload);
        packet
    }

    fn raw_send(socket: &ProtocolSocket, packet: &[u8], fds: &[BorrowedFd<'_>]) {
        let mut ancillary_space =
            [MaybeUninit::<u8>::uninit(); rustix::cmsg_space!(ScmRights(MAX_PROTOCOL_FDS))];
        let mut control = SendAncillaryBuffer::new(&mut ancillary_space);
        if !fds.is_empty() {
            assert!(control.push(SendAncillaryMessage::ScmRights(fds)));
        }
        assert_eq!(
            sendmsg(
                socket.as_fd(),
                &[IoSlice::new(packet)],
                &mut control,
                SendFlags::NOSIGNAL,
            )
            .unwrap(),
            packet.len()
        );
    }

    fn raw_send_many_fds(socket: &ProtocolSocket, packet: &[u8], fds: &[BorrowedFd<'_>]) {
        let mut ancillary_space = [MaybeUninit::<u8>::uninit(); rustix::cmsg_space!(ScmRights(64))];
        let mut control = SendAncillaryBuffer::new(&mut ancillary_space);
        assert!(control.push(SendAncillaryMessage::ScmRights(fds)));
        assert_eq!(
            sendmsg(
                socket.as_fd(),
                &[IoSlice::new(packet)],
                &mut control,
                SendFlags::NOSIGNAL,
            )
            .unwrap(),
            packet.len()
        );
    }

    #[test]
    fn legacy_contract_version_three_is_rejected_with_schema_mismatch() {
        let payload = br#"{"type":"health-check"}"#;
        assert!(matches!(
            parse_packet(&packet(3, payload, 0), 0),
            Err(ProtocolError::SchemaMismatch {
                expected: 8,
                actual: 3
            })
        ));
    }

    #[test]
    fn fixed_header_rejects_schema_length_and_fd_corruption() {
        let payload = br#"{"type":"health-check"}"#;
        assert_eq!(payload.len(), 23);
        let mut golden = vec![
            80, 77, 82, 50, 8, 0, 24, 0, 23, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
        ];
        golden.extend_from_slice(payload);
        assert_eq!(packet(CONTRACT_VERSION as u16, payload, 0), golden);
        assert!(matches!(
            parse_packet(&packet(CONTRACT_VERSION as u16 + 1, payload, 0), 0),
            Err(ProtocolError::SchemaMismatch { .. })
        ));

        let mut wrong_length = packet(CONTRACT_VERSION as u16, payload, 0);
        wrong_length[8..12].copy_from_slice(&999u32.to_le_bytes());
        assert!(matches!(
            parse_packet(&wrong_length, 0),
            Err(ProtocolError::InvalidPacket(_))
        ));
        assert!(matches!(
            parse_packet(&packet(CONTRACT_VERSION as u16, payload, 1), 0),
            Err(ProtocolError::DescriptorCount { .. })
        ));
    }

    #[test]
    fn wire_json_rejects_unknown_or_noncanonical_fields() {
        let payload = br#"{"type":"health-check","future":true}"#;
        let packet = packet(CONTRACT_VERSION as u16, payload, 0);
        let parsed = parse_packet(&packet, 0).unwrap();
        assert!(deserialize_message(parsed.payload).is_err());

        let whitespace = br#"{ "type": "health-check" }"#;
        assert!(deserialize_message(whitespace).is_err());
        let reordered = br#"{"source_id":null,"state":"starting","type":"health"}"#;
        assert!(serde_json::from_slice::<Message>(reordered).is_ok());
        assert!(deserialize_message(reordered).is_err());
        let duplicated = br#"{"type":"health-check","type":"health-check"}"#;
        assert!(deserialize_message(duplicated).is_err());
    }

    #[test]
    fn recv_rejects_hostile_missing_extra_and_truncated_ancillary_contracts() {
        let descriptor =
            MappingDescriptor::tight(MappingRole::Source, crate::ElementType::F16, 1, 1, 4, 1, 1)
                .unwrap();
        let load_payload = serde_json::to_vec(&Message::LoadSource {
            descriptor,
            encoding: crate::SourceEncoding::LinearSrgb,
            metadata: crate::SourceMetadata::default(),
            source_analysis_revision: 1,
        })
        .unwrap();
        let (sender, receiver) = ProtocolSocket::pair().unwrap();
        raw_send(
            &sender,
            &packet(CONTRACT_VERSION as u16, &load_payload, 1),
            &[],
        );
        assert!(matches!(
            receiver.recv(),
            Err(ProtocolError::DescriptorCount { .. })
        ));

        let health_payload = serde_json::to_vec(&Message::HealthCheck).unwrap();
        let extra_fd =
            rustix::fs::memfd_create("pm-extra-ancillary", rustix::fs::MemfdFlags::CLOEXEC)
                .unwrap();
        let (sender, receiver) = ProtocolSocket::pair().unwrap();
        raw_send(
            &sender,
            &packet(CONTRACT_VERSION as u16, &health_payload, 1),
            &[extra_fd.as_fd()],
        );
        assert!(matches!(
            receiver.recv(),
            Err(ProtocolError::DescriptorCount { .. })
        ));

        let (sender, receiver) = ProtocolSocket::pair().unwrap();
        raw_send(&sender, &vec![0u8; MAX_PACKET + 1], &[]);
        assert!(matches!(
            receiver.recv(),
            Err(ProtocolError::InvalidPacket(_))
        ));

        let oversized_fds = (0..32)
            .map(|index| {
                rustix::fs::memfd_create(
                    format!("pm-ctrunc-{index}"),
                    rustix::fs::MemfdFlags::CLOEXEC,
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let borrowed = oversized_fds.iter().map(AsFd::as_fd).collect::<Vec<_>>();
        let (sender, receiver) = ProtocolSocket::pair().unwrap();
        raw_send_many_fds(
            &sender,
            &packet(
                CONTRACT_VERSION as u16,
                &health_payload,
                oversized_fds.len() as u16,
            ),
            &borrowed,
        );
        let fd_count_before_reject = std::fs::read_dir("/proc/self/fd").unwrap().count();
        assert!(matches!(
            receiver.recv(),
            Err(ProtocolError::InvalidPacket(detail)) if detail.contains("truncated")
        ));
        assert_eq!(
            std::fs::read_dir("/proc/self/fd").unwrap().count(),
            fd_count_before_reject,
            "truncated SCM_RIGHTS receive leaked a descriptor"
        );
        sender.send(2, &Message::HealthCheck, &[]).unwrap();
        let next = receiver.recv().unwrap();
        assert_eq!(next.request_id, 2);
        assert_eq!(next.message, Message::HealthCheck);
    }
}
