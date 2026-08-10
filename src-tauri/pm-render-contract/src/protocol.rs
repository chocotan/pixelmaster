use crate::{
    AiArtifactDescriptor, AiDiscardReason, AiTransaction, MappingDescriptor, MappingRole,
    ProtocolError, ProtocolResult, RenderRegion, SourceEncoding, SourceMetadata,
    TensorBundleDescriptor, TensorDirection, CONTRACT_VERSION, MAX_COLOR_EDITOR_SELECTIONS,
    MAX_CURVE_SAMPLES, MAX_INPAINT_ATLAS, MAX_PREVIEW_PIXELS, MAX_WARP_ANCHORS,
};
use rustix::fd::{AsFd, BorrowedFd, OwnedFd};
use rustix::net::sockopt::{set_socket_timeout, Timeout};
use rustix::net::{
    recvmsg, sendmsg, socketpair, AddressFamily, RecvAncillaryBuffer, RecvAncillaryMessage,
    RecvFlags, ReturnFlags, SendAncillaryBuffer, SendAncillaryMessage, SendFlags, SocketFlags,
    SocketType,
};
use serde::{Deserialize, Serialize};
use std::io::{IoSlice, IoSliceMut};
use std::mem::MaybeUninit;
use std::time::Duration;

const MAGIC: [u8; 4] = *b"PMR2";
const HEADER_LEN: usize = 24;
pub const MAX_PROTOCOL_PAYLOAD: usize = 64 * 1024;
pub const MAX_PROTOCOL_FDS: usize = 4;
const MAX_PACKET: usize = HEADER_LEN + MAX_PROTOCOL_PAYLOAD;

pub const RENDER_SCHEMA_REVISION: u64 = 2;
pub const AOT_PIPELINE_REVISION: u64 = 2;

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SidecarRevisions {
    pub ai_mask: u64,
    pub geometry: u64,
    pub face_mask: u64,
    pub subject_mask: u64,
    pub body_mask: u64,
    pub local_tone: u64,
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
            SidecarKind::Curve => self.curve,
            SidecarKind::ColorEditor => self.color_editor,
            SidecarKind::Inpaint => self.inpaint,
            SidecarKind::SourceAnalysis | SidecarKind::TensorInput | SidecarKind::TensorOutput => 0,
        }
    }

    pub const fn max_curve_revision(self) -> u64 {
        if self.curve > self.color_editor {
            self.curve
        } else {
            self.color_editor
        }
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
    pub const fn revision_domain(self) -> RevisionDomain {
        match self {
            Self::SourceAnalysis => RevisionDomain::SourceAnalysis,
            Self::AiMask
            | Self::FaceMask
            | Self::SubjectMask
            | Self::BodyMask
            | Self::LocalTone
            | Self::Inpaint
            | Self::TensorOutput => RevisionDomain::Ai,
            Self::Geometry => RevisionDomain::Geometry,
            Self::Curve | Self::ColorEditor => RevisionDomain::Curve,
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
            Self::SubjectMask | Self::LocalTone => {
                descriptor.role == MappingRole::Sidecar
                    && descriptor.element_type == crate::ElementType::U8
                    && descriptor.channels == 1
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
                    && descriptor.element_type == crate::ElementType::F16
                    && descriptor.channels == 4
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
            Self::FaceMask | Self::SubjectMask | Self::BodyMask | Self::LocalTone => {
                pixels <= MAX_PREVIEW_PIXELS
            }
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

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "kebab-case", deny_unknown_fields)]
pub enum Message {
    HealthCheck,
    Health {
        state: WireWorkerState,
        source_id: Option<u64>,
    },
    GetCacheStats,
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
    LoadSidecar {
        kind: SidecarKind,
        descriptor: MappingDescriptor,
    },
    Render {
        snapshot: RevisionSnapshot,
        region: RenderRegion,
        purpose: RenderPurpose,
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
            Self::LoadSource { .. }
            | Self::LoadSidecar { .. }
            | Self::LoadTensorBundle { .. }
            | Self::AiInputPrepared { .. }
            | Self::PostprocessAiOutput { .. }
            | Self::AiArtifact { .. }
            | Self::Frame { .. } => 1,
            _ => 0,
        }
    }

    pub fn validate(&self) -> ProtocolResult<()> {
        match self {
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
            Self::LoadSidecar { kind, descriptor } => {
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
    pub fds: Vec<OwnedFd>,
}

#[derive(Debug)]
pub struct ProtocolSocket {
    fd: OwnedFd,
}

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

fn deserialize_message(payload: &[u8]) -> ProtocolResult<Message> {
    let message: Message = serde_json::from_slice(payload)?;
    if serde_json::to_vec(&message)? != payload {
        return Err(ProtocolError::InvalidPacket(
            "message is not in the canonical wire encoding".into(),
        ));
    }
    Ok(message)
}

struct ParsedPacket<'a> {
    request_id: u64,
    fd_count: usize,
    payload: &'a [u8],
}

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

#[cfg(test)]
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
    fn fixed_header_rejects_schema_length_and_fd_corruption() {
        let payload = br#"{"type":"health-check"}"#;
        assert_eq!(payload.len(), 23);
        let mut golden = vec![
            80, 77, 82, 50, 2, 0, 24, 0, 23, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0,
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
