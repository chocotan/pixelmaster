use pm_render_contract::{
    mapping_identity, ErrorCode, MappingDescriptor, MappingIdentity, Message, Packet,
    ProtocolError, ProtocolResult, ProtocolSocket, ReadOnlyMapping, RevisionDomain,
    RevisionSnapshot, SidecarKind, WireWorkerState, AOT_PIPELINE_REVISION, RENDER_SCHEMA_REVISION,
};
use std::collections::{HashMap, HashSet};
use std::os::fd::{AsFd, OwnedFd};

#[derive(Default)]
struct ServiceState {
    source: Option<ReadOnlyMapping>,
    sidecars: HashMap<SidecarKind, ReadOnlyMapping>,
    latest_snapshot: Option<RevisionSnapshot>,
    used_mappings: HashSet<MappingIdentity>,
}

impl ServiceState {
    fn source_id(&self) -> Option<u64> {
        self.source
            .as_ref()
            .map(|mapping| mapping.descriptor().source_id)
    }

    fn wire_state(&self) -> WireWorkerState {
        if self.source.is_some() {
            WireWorkerState::Ready
        } else {
            WireWorkerState::Starting
        }
    }

    fn accepts_snapshot(&mut self, snapshot: RevisionSnapshot) -> bool {
        let source_matches = self.source.as_ref().is_some_and(|source| {
            let descriptor = source.descriptor();
            descriptor.source_id == snapshot.source_id
                && descriptor.revision == snapshot.source_revision
        });
        if !source_matches
            || snapshot.schema_revision != RENDER_SCHEMA_REVISION
            || snapshot.aot_revision != AOT_PIPELINE_REVISION
            || !self.domain_matches(
                RevisionDomain::SourceAnalysis,
                snapshot.source_analysis_revision,
            )
            || !self.domain_matches(RevisionDomain::Ai, snapshot.ai_revision)
            || !self.domain_matches(RevisionDomain::Geometry, snapshot.geometry_revision)
            || !self.domain_matches(RevisionDomain::Curve, snapshot.curve_revision)
        {
            return false;
        }
        if self.latest_snapshot.is_some_and(|latest| {
            snapshot.source_id != latest.source_id
                || snapshot.source_revision != latest.source_revision
                || snapshot.source_analysis_revision < latest.source_analysis_revision
                || snapshot.ai_revision < latest.ai_revision
                || snapshot.geometry_revision < latest.geometry_revision
                || snapshot.curve_revision < latest.curve_revision
                || snapshot.schema_revision != latest.schema_revision
                || snapshot.aot_revision != latest.aot_revision
                || snapshot.params_revision < latest.params_revision
                || snapshot.generation <= latest.generation
        }) {
            return false;
        }
        self.latest_snapshot = Some(snapshot);
        true
    }

    fn domain_matches(&self, domain: RevisionDomain, revision: u64) -> bool {
        let mut matching_domain_seen = false;
        for (kind, mapping) in &self.sidecars {
            if kind.revision_domain() != domain {
                continue;
            }
            matching_domain_seen = true;
            if mapping.descriptor().revision != revision {
                return false;
            }
        }
        revision == 0 || matching_domain_seen
    }
}

pub fn serve(socket: ProtocolSocket) -> ProtocolResult<()> {
    let mut state = ServiceState::default();
    loop {
        let Packet {
            request_id,
            message,
            mut fds,
        } = socket.recv()?;
        match message {
            Message::HealthCheck => {
                socket.send(
                    request_id,
                    &Message::Health {
                        state: state.wire_state(),
                        source_id: state.source_id(),
                    },
                    &[],
                )?;
            }
            Message::LoadSource { descriptor } => {
                let fd = take_one_fd(&mut fds)?;
                if state.source.as_ref().is_some_and(|current| {
                    let active = current.descriptor();
                    active.source_id == descriptor.source_id
                        && descriptor.revision <= active.revision
                }) {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "source revision is not newer than the active source",
                    )?;
                    continue;
                }
                let mapping = match receive_unique_mapping(&mut state, fd, descriptor) {
                    Ok(mapping) => mapping,
                    Err(error) => {
                        send_error(
                            &socket,
                            request_id,
                            ErrorCode::BadDescriptor,
                            &error.to_string(),
                        )?;
                        continue;
                    }
                };
                state.source = Some(mapping);
                state.sidecars.clear();
                state.latest_snapshot = None;
                send_ack(&socket, request_id)?;
            }
            Message::LoadSidecar { kind, descriptor } => {
                let fd = take_one_fd(&mut fds)?;
                if state.source_id() != Some(descriptor.source_id) {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "sidecar source does not match the active source",
                    )?;
                    continue;
                }
                if state
                    .sidecars
                    .get(&kind)
                    .is_some_and(|current| descriptor.revision <= current.descriptor().revision)
                {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "sidecar revision is not newer than the active sidecar",
                    )?;
                    continue;
                }
                let mapping = match receive_unique_mapping(&mut state, fd, descriptor) {
                    Ok(mapping) => mapping,
                    Err(error) => {
                        send_error(
                            &socket,
                            request_id,
                            ErrorCode::BadDescriptor,
                            &error.to_string(),
                        )?;
                        continue;
                    }
                };
                state.sidecars.insert(kind, mapping);
                send_ack(&socket, request_id)?;
            }
            Message::Render { snapshot, .. } => {
                if !state.accepts_snapshot(snapshot) {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "render snapshot does not match active source/cache revisions or generation",
                    )?;
                } else {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::Unsupported,
                        "U2 establishes transport only; Halide source rendering begins in U3",
                    )?;
                }
            }
            Message::Shutdown => {
                send_ack(&socket, request_id)?;
                return Ok(());
            }
            Message::Health { .. }
            | Message::Frame { .. }
            | Message::Ack { .. }
            | Message::Error { .. } => {
                send_error(
                    &socket,
                    request_id,
                    ErrorCode::BadMessage,
                    "message direction is invalid for the worker",
                )?;
            }
        }
    }
}

fn send_ack(socket: &ProtocolSocket, request_id: u64) -> ProtocolResult<()> {
    socket.send(
        request_id,
        &Message::Ack {
            acked_request_id: request_id,
        },
        &[],
    )
}

fn send_error(
    socket: &ProtocolSocket,
    request_id: u64,
    code: ErrorCode,
    detail: &str,
) -> ProtocolResult<()> {
    let detail = detail.chars().take(4096).collect();
    socket.send(
        request_id,
        &Message::Error {
            code,
            retryable: matches!(code, ErrorCode::Deadline | ErrorCode::RendererUnavailable),
            detail,
        },
        &[],
    )
}

fn receive_unique_mapping(
    state: &mut ServiceState,
    fd: OwnedFd,
    descriptor: MappingDescriptor,
) -> ProtocolResult<ReadOnlyMapping> {
    let identity = mapping_identity(fd.as_fd())?;
    if state.used_mappings.contains(&identity) {
        return Err(ProtocolError::InvalidMapping(
            "mapping descriptor was already consumed by this worker".into(),
        ));
    }
    let mapping = ReadOnlyMapping::from_received(fd, descriptor)?;
    state.used_mappings.insert(identity);
    Ok(mapping)
}

fn take_one_fd(fds: &mut Vec<std::os::fd::OwnedFd>) -> ProtocolResult<std::os::fd::OwnedFd> {
    fds.pop().ok_or(ProtocolError::DescriptorCount {
        expected: 1,
        actual: 0,
    })
}
