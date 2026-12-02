#[cfg(feature = "halide-aot")]
use crate::runtime;
use crate::worker::CacheManager;
#[cfg(feature = "halide-aot")]
use anyhow::{Context, Result as AnyResult};
#[cfg(feature = "halide-aot")]
use pm_render_contract::AiArtifactPayloadDescriptor;
use pm_render_contract::{
    as_shared_handle, mapping_identity, AiArtifactDescriptor, AiArtifactKind, AiTransaction,
    ElementType, ErrorCode, MappingDescriptor, MappingIdentity, MappingRole, Message, Packet,
    ProtocolError, ProtocolResult, ProtocolSocket, ReadOnlyMapping, ReadOnlyTensorBundle,
    RevisionDomain, RevisionSnapshot, SealedMemfd, SharedHandle, SharedHandleRef, SidecarKind,
    TensorBundleDescriptor, TensorModel, WireWorkerState, AOT_PIPELINE_REVISION,
    RENDER_SCHEMA_REVISION,
};
#[cfg(feature = "halide-aot")]
use pm_render_contract::{
    SealedTensorBundle, TensorDirection,
    TensorSlotDescriptor, TENSOR_ALIGNMENT,
};
use std::collections::{HashMap, HashSet, VecDeque};
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
use std::time::{Duration, Instant};

const MAX_IN_FLIGHT_AI: usize = 8;
const MAX_FINISHED_AI: usize = 64;
const MAX_USED_MAPPINGS: usize = 65_536;

// Ported from LightCraft b70ae174 crates/ui-egui/src/render.rs::trim_when_idle:
// no pending work for 3 seconds, then trim once until the next request.
const IDLE_TRIM: Duration = pm_render_contract::memory::IDLE_TRIM;

#[cfg(target_os = "linux")]
fn wait_for_request(socket: &ProtocolSocket, timeout: Duration) -> ProtocolResult<bool> {
    let started = Instant::now();
    loop {
        let remaining = timeout.saturating_sub(started.elapsed());
        let millis = remaining.as_millis() + u128::from(remaining.subsec_nanos() % 1_000_000 != 0);
        let mut descriptor = libc::pollfd {
            fd: socket.as_fd().as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: descriptor points to one valid pollfd for the live socket,
        // and poll writes only its revents field. It changes no socket options.
        let status =
            unsafe { libc::poll(&mut descriptor, 1, millis.min(i32::MAX as u128) as i32) };
        if status > 0 {
            if descriptor.revents & libc::POLLNVAL != 0 {
                return Err(std::io::Error::from_raw_os_error(libc::EBADF).into());
            }
            // recv reports hangup/errors using the existing protocol error path.
            return Ok(true);
        }
        if status == 0 {
            return Ok(false);
        }
        let error = std::io::Error::last_os_error();
        if error.kind() != std::io::ErrorKind::Interrupted {
            return Err(error.into());
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn wait_for_request(socket: &ProtocolSocket, timeout: Duration) -> ProtocolResult<bool> {
    socket.wait_readable(timeout)
}

fn recv_when_idle(
    socket: &ProtocolSocket,
    trim: impl FnOnce() -> ProtocolResult<()>,
) -> ProtocolResult<Packet> {
    if !wait_for_request(socket, IDLE_TRIM)? {
        trim()?;
    }
    // After trimming, block without a timer: one reclamation per idle interval.
    socket.recv()
}

#[derive(Debug)]
struct MappingReceiveError {
    code: ErrorCode,
    detail: String,
}

impl MappingReceiveError {
    fn bad_descriptor(detail: impl Into<String>) -> Self {
        Self {
            code: ErrorCode::BadDescriptor,
            detail: detail.into(),
        }
    }

    #[cfg(feature = "halide-aot")]
    fn stale_revision(detail: impl Into<String>) -> Self {
        Self {
            code: ErrorCode::StaleRevision,
            detail: detail.into(),
        }
    }

    fn mapping_capacity(detail: impl Into<String>) -> Self {
        Self {
            code: ErrorCode::MappingCapacity,
            detail: detail.into(),
        }
    }

    fn protocol(error: ProtocolError) -> Self {
        Self::bad_descriptor(error.to_string())
    }
}

#[derive(Default)]
struct MappingHistory {
    identities: HashSet<MappingIdentity>,
    capacity: usize,
}

impl MappingHistory {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            identities: HashSet::new(),
            capacity,
        }
    }

    fn remember(&mut self, identity: MappingIdentity) -> Result<(), MappingReceiveError> {
        if self.identities.contains(&identity) {
            return Err(MappingReceiveError::bad_descriptor(
                "mapping descriptor was already consumed by this worker",
            ));
        }
        if self.identities.len() >= self.capacity {
            return Err(MappingReceiveError::mapping_capacity(
                "worker consumed-mapping identity table is full",
            ));
        }
        self.identities.insert(identity);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
struct AcceptedParameters {
    revision: u64,
    block: pm_render_contract::RenderParameterBlock,
}

struct ServiceState {
    cache: CacheManager,
    sidecars: HashMap<SidecarKind, ReadOnlyMapping>,
    in_flight_ai: HashMap<u64, AiTransaction>,
    finished_ai: VecDeque<u64>,
    ai_artifacts: HashMap<AiArtifactKind, AiArtifactDescriptor>,
    newest_accepted_ai_revision: Option<u64>,
    latest_snapshot: Option<RevisionSnapshot>,
    accepted_parameters: Option<AcceptedParameters>,
    used_mappings: MappingHistory,
    test_render_failures_remaining: usize,
    test_request_delay: Duration,
}

impl Default for ServiceState {
    fn default() -> Self {
        Self::with_test_configuration(MAX_USED_MAPPINGS, 0, Duration::ZERO)
    }
}

impl ServiceState {
    fn with_test_configuration(
        mapping_capacity: usize,
        test_render_failures_remaining: usize,
        test_request_delay: Duration,
    ) -> Self {
        Self {
            cache: CacheManager::default(),
            sidecars: HashMap::new(),
            in_flight_ai: HashMap::new(),
            finished_ai: VecDeque::new(),
            ai_artifacts: HashMap::new(),
            newest_accepted_ai_revision: None,
            latest_snapshot: None,
            accepted_parameters: None,
            used_mappings: MappingHistory::with_capacity(mapping_capacity),
            test_render_failures_remaining,
            test_request_delay,
        }
    }

    fn take_test_render_failure(&mut self) -> bool {
        if self.test_render_failures_remaining == 0 {
            return false;
        }
        self.test_render_failures_remaining -= 1;
        true
    }

    fn source_id(&self) -> Option<u64> {
        self.cache.source_id()
    }

    fn wire_state(&self) -> WireWorkerState {
        if self.cache.source_id().is_some() {
            WireWorkerState::Ready
        } else {
            WireWorkerState::Starting
        }
    }

    fn accepts_snapshot(
        &self,
        snapshot: RevisionSnapshot,
        parameters: Option<&pm_render_contract::RenderParameterBlock>,
    ) -> bool {
        let source_matches = self.cache.descriptor().is_some_and(|descriptor| {
            descriptor.source_id == snapshot.source_id
                && descriptor.revision == snapshot.source_revision
        });
        if !source_matches
            || snapshot.schema_revision != RENDER_SCHEMA_REVISION
            || snapshot.aot_revision != AOT_PIPELINE_REVISION
            || self.cache.source_analysis_revision() != Some(snapshot.source_analysis_revision)
            || !self.domain_matches(RevisionDomain::Ai, snapshot.ai_revision)
            || !self.sidecars_match(snapshot.sidecars)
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
        if let Some(parameters) = parameters {
            if let Some(accepted) = self.accepted_parameters {
                if snapshot.params_revision < accepted.revision {
                    return false;
                }
                if snapshot.params_revision == accepted.revision
                    && !parameters.bitwise_eq(&accepted.block)
                {
                    return false;
                }
            }
        }
        true
    }

    fn finish_ai(&mut self, request_id: u64) {
        self.in_flight_ai.remove(&request_id);
        self.finished_ai.push_back(request_id);
        while self.finished_ai.len() > MAX_FINISHED_AI {
            self.finished_ai.pop_front();
        }
    }

    fn remember_mapping(&mut self, identity: MappingIdentity) -> Result<(), MappingReceiveError> {
        self.used_mappings.remember(identity)
    }

    #[cfg(feature = "halide-aot")]
    fn accept_ai_revision(&mut self, ai_revision: u64) {
        self.supersede_lower_ai_revisions(ai_revision);
        self.newest_accepted_ai_revision = Some(
            self.newest_accepted_ai_revision
                .map_or(ai_revision, |current| current.max(ai_revision)),
        );
    }

    #[cfg(feature = "halide-aot")]
    fn supersede_lower_ai_revisions(&mut self, ai_revision: u64) {
        let superseded = self
            .in_flight_ai
            .iter()
            .filter_map(|(request_id, transaction)| {
                (transaction.ai_revision < ai_revision).then_some(*request_id)
            })
            .collect::<Vec<_>>();
        for request_id in superseded {
            self.finish_ai(request_id);
        }
    }

    fn accepts_ai_transaction(&self, transaction: &AiTransaction) -> bool {
        let revision_is_current = self
            .newest_accepted_ai_revision
            .is_none_or(|revision| transaction.ai_revision >= revision);
        revision_is_current
            && self.cache.descriptor().is_some_and(|descriptor| {
                descriptor.source_id == transaction.source_id
                    && descriptor.revision == transaction.source_revision
                    && self.cache.source_analysis_revision()
                        == Some(transaction.source_analysis_revision)
            })
    }

    fn sidecars_match(&self, expected: pm_render_contract::SidecarRevisions) -> bool {
        SidecarKind::RENDER_SIDECARS.into_iter().all(|kind| {
            let expected_revision = expected.get(kind);
            let cached_revision = self
                .sidecars
                .get(&kind)
                .map_or(0, |mapping| mapping.descriptor().revision);
            cached_revision == expected_revision
        })
    }

    fn domain_matches(&self, domain: RevisionDomain, revision: u64) -> bool {
        if domain == RevisionDomain::Ai {
            return revision == 0
                || self
                    .ai_artifacts
                    .values()
                    .any(|artifact| artifact.transaction.ai_revision == revision)
                || SidecarKind::RENDER_SIDECARS.into_iter().any(|kind| {
                    kind.revision_domain() == RevisionDomain::Ai
                        && self
                            .sidecars
                            .get(&kind)
                            .is_some_and(|mapping| mapping.descriptor().revision == revision)
                });
        }
        revision == 0
    }
}

pub fn serve(socket: ProtocolSocket) -> ProtocolResult<()> {
    serve_with_test_configuration(socket, None, 0, Duration::ZERO)
}

#[doc(hidden)]
pub fn serve_with_mapping_capacity(
    socket: ProtocolSocket,
    mapping_capacity: usize,
) -> ProtocolResult<()> {
    serve_with_test_configuration(socket, Some(mapping_capacity), 0, Duration::ZERO)
}

#[doc(hidden)]
pub fn serve_with_test_configuration(
    socket: ProtocolSocket,
    mapping_capacity: Option<usize>,
    render_failures: usize,
    request_delay: Duration,
) -> ProtocolResult<()> {
    let mapping_capacity = mapping_capacity.unwrap_or(MAX_USED_MAPPINGS);
    if (render_failures != 0 || !request_delay.is_zero()) && !cfg!(debug_assertions) {
        return Err(ProtocolError::InvalidPacket(
            "test render failures and delays are unavailable in release workers".into(),
        ));
    }
    if mapping_capacity == 0 || mapping_capacity > MAX_USED_MAPPINGS {
        return Err(ProtocolError::InvalidPacket(
            "worker mapping-history capacity is outside its bounded contract".into(),
        ));
    }
    let mut state =
        ServiceState::with_test_configuration(mapping_capacity, render_failures, request_delay);
    loop {
        let Packet {
            request_id,
            message,
            mut fds,
        } = recv_when_idle(&socket, || {
            #[cfg(feature = "halide-aot")]
            state.cache.trim_device_cache().map_err(|error| {
                ProtocolError::State(format!("idle GPU-cache reclamation failed: {error:#}"))
            })?;
            eprintln!("[pm-halide-worker] idle GPU-cache reclaimed after 3 seconds");
            Ok(())
        })?;
        if !state.test_request_delay.is_zero() {
            std::thread::sleep(state.test_request_delay);
        }
        let scoring = matches!(&message, Message::RemoveScores { .. });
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
            Message::GetCacheStats => {
                let counters = state.cache.counters();
                socket.send(
                    request_id,
                    &Message::CacheStats {
                        source_builds: counters.source_builds,
                        source_analysis_builds: counters.source_analysis_builds,
                        geometry_builds: counters.geometry_builds,
                        mask_builds: counters.mask_builds,
                        curve_builds: counters.curve_builds,
                        renders: counters.renders,
                    },
                    &[],
                )?;
            }
            Message::LoadSource {
                descriptor,
                encoding,
                metadata,
                source_analysis_revision,
            } => {
                let fd = take_one_fd(&mut fds)?;
                if state.cache.descriptor().is_some_and(|active| {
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
                        send_error(&socket, request_id, error.code, &error.detail)?;
                        continue;
                    }
                };
                if let Err(error) = state.cache.replace_source(
                    mapping,
                    encoding,
                    metadata,
                    source_analysis_revision,
                ) {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::RendererUnavailable,
                        &error.to_string(),
                    )?;
                    continue;
                }
                state.sidecars.clear();
                state.in_flight_ai.clear();
                state.finished_ai.clear();
                state.ai_artifacts.clear();
                state.newest_accepted_ai_revision = None;
                state.latest_snapshot = None;
                state.accepted_parameters = None;
                send_ack(&socket, request_id)?;
            }
            Message::LoadBayer {descriptor,metadata,expected_source_revision}=>{
                let fd=take_one_fd(&mut fds)?;
                if !state.cache.descriptor().is_some_and(|d|d.source_id==descriptor.source_id && d.revision==expected_source_revision) {
                    send_error(&socket,request_id,ErrorCode::StaleRevision,"Bayer load belongs to another source revision")?;continue;
                }
                let mapping=match receive_unique_mapping(&mut state,fd,descriptor) {
                    Ok(mapping)=>mapping,Err(e)=>{send_error(&socket,request_id,e.code,&e.detail)?;continue;}
                };
                if let Err(error)=state.cache.load_bayer(mapping,metadata,expected_source_revision) {
                    send_error(&socket,request_id,ErrorCode::Unsupported,&error.to_string())?;continue;
                }
                state.in_flight_ai.retain(|_,t|t.model!=TensorModel::RawNindBayer);
                send_ack(&socket,request_id)?;
            }
            Message::RebuildSourceAnalysis {
                source_id,
                source_revision,
                source_analysis_revision,
            } => {
                match state.cache.rebuild_source_analysis(
                    source_id,
                    source_revision,
                    source_analysis_revision,
                ) {
                    Ok(()) => {
                        state.in_flight_ai.clear();
                        state.ai_artifacts.clear();
                        state.newest_accepted_ai_revision = None;
                        send_ack(&socket, request_id)?
                    }
                    Err(error) => send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        &error.to_string(),
                    )?,
                }
            }
            Message::RasterizeCustomMask {request}=>{
                let valid_source=state.cache.descriptor().is_some_and(|d|(d.source_id,d.revision,d.width,d.height)==
                    (request.source_id,request.source_revision,request.source_width,request.source_height));
                let current=state.sidecars.get(&SidecarKind::CustomMask).map_or(0,|m|m.descriptor().revision);
                if !valid_source || request.mask_revision<=current {
                    send_error(&socket,request_id,ErrorCode::StaleRevision,"custom mask source/bank revision is stale")?;continue;
                }
                match state.cache.custom_mask(&request) {
                    Ok((bank,overlay))=>{
                        let response=Message::CustomMaskReady {request,bank:bank.descriptor(),overlay:overlay.as_ref().map(|o|o.descriptor())};
                        let mut fds=vec![bank.as_fd()];if let Some(ref overlay)=overlay {fds.push(overlay.as_fd());}
                        socket.send(request_id,&response,&fds)?;
                    }
                    Err(e)=>send_error(&socket,request_id,ErrorCode::RendererUnavailable,&e.to_string())?,
                }
            }
            Message::RemoveDiagnostics { operation, input } => {
                let current=state.sidecars.get(&SidecarKind::Inpaint).map_or(0,|m| m.descriptor().revision);
                if current!=operation.inpaint_revision || !state.cache.descriptor().is_some_and(|d|
                    (d.source_id,d.revision)==(operation.source_id,operation.source_revision)) {
                    send_error(&socket,request_id,ErrorCode::StaleRevision,"Remove diagnostic source/cache is stale")?;
                    continue;
                }
                let mapping=match input {
                    Some(descriptor) => {
                        let Some(fd)=fds.pop() else { send_error(&socket,request_id,ErrorCode::BadDescriptor,"Remove diagnostic input missing")?; continue; };
                        match ReadOnlyMapping::from_received(fd,descriptor) {
                            Ok(mapping) => Some(mapping),
                            Err(e) => { send_error(&socket,request_id,ErrorCode::BadDescriptor,&e.to_string())?; continue; }
                        }
                    }
                    None => None,
                };
                match state.cache.remove_diagnostics(&operation,mapping.as_ref().map(|m| m.as_slice())) {
                    Ok(bytes) => {
                        let descriptor=MappingDescriptor::tight(MappingRole::Frame,ElementType::U8,operation.width,operation.height,4,operation.source_id,request_id)?;
                        let frame=SealedMemfd::create("pm-remove-diagnostic",descriptor,&bytes)?;
                        socket.send(request_id,&Message::RemoveDiagnosticsReady { operation,descriptor },&[frame.as_fd()])?;
                    }
                    Err(e) => send_error(&socket,request_id,ErrorCode::RendererUnavailable,&e.to_string())?,
                }
            }
            Message::RemovePatch { operation } | Message::RemoveScores { operation } => {
                let current = state.sidecars.get(&SidecarKind::Inpaint).map_or(0, |m| m.descriptor().revision);
                if current != operation.inpaint_revision || !state.cache.descriptor().is_some_and(|d| d.source_id == operation.source_id && d.revision == operation.source_revision) {
                    send_error(&socket, request_id, ErrorCode::StaleRevision, "Remove source/cache revision is stale")?;
                    continue;
                }
                #[cfg(feature = "halide-aot")]
                match state.cache.remove(&operation,scoring) {
                    Ok(bytes) if scoring => {
                        let scores = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0],b[1],b[2],b[3]])).collect();
                        socket.send(request_id,&Message::RemoveScoresReady { operation, scores },&[])?;
                    }
                    Ok(bytes) => {
                        let descriptor = MappingDescriptor::tight(MappingRole::Frame,ElementType::U8,operation.rect[2],operation.rect[3],4,operation.source_id,request_id)?;
                        let frame = SealedMemfd::create("pm-remove-patch",descriptor,&bytes)?;
                        socket.send(request_id,&Message::RemovePatchReady { operation,descriptor },&[frame.as_fd()])?;
                    }
                    Err(e) => send_error(&socket,request_id,ErrorCode::RendererUnavailable,&e.to_string())?,
                }
                #[cfg(not(feature = "halide-aot"))]
                { let _ = scoring; send_error(&socket,request_id,ErrorCode::Unsupported,"Remove requires halide-aot")?; }
            }
            Message::GetSourceRgbStatistics {
                source_id,
                source_revision,
                source_analysis_revision,
                region,
            } => {
                let identity_matches = state
                    .cache
                    .descriptor()
                    .map(|descriptor| {
                        descriptor.source_id == source_id && descriptor.revision == source_revision
                    })
                    .unwrap_or(false)
                    && state.cache.source_analysis_revision() == Some(source_analysis_revision);
                if !identity_matches {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "source RGB statistics request belongs to another source revision",
                    )?;
                    continue;
                }
                match state.cache.source_rgb_statistics(
                    source_id,
                    source_revision,
                    source_analysis_revision,
                    region,
                ) {
                    Ok(statistics) => socket.send(
                        request_id,
                        &Message::SourceRgbStatistics {
                            source_id,
                            source_revision,
                            source_analysis_revision,
                            statistics,
                        },
                        &[],
                    )?,
                    Err(error) => send_error(
                        &socket,
                        request_id,
                        ErrorCode::BadMessage,
                        &error.to_string(),
                    )?,
                }
            }
            Message::PrepareAiInput { transaction } => {
                if request_id != transaction.request_id {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::BadMessage,
                        "AI transaction request ID does not match its protocol correlation ID",
                    )?;
                    continue;
                }
                if !state.accepts_ai_transaction(&transaction) {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "AI transaction does not match the active source and analysis revisions",
                    )?;
                    continue;
                }
                if state.in_flight_ai.contains_key(&request_id)
                    || state.finished_ai.contains(&request_id)
                {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::DuplicateRequest,
                        "AI transaction request ID was already used",
                    )?;
                    continue;
                }
                if state.in_flight_ai.len() >= MAX_IN_FLIGHT_AI {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::Capacity,
                        "AI transaction in-flight table is full",
                    )?;
                    continue;
                }
                #[cfg(feature = "halide-aot")]
                {
                    if transaction.model==TensorModel::RawNindBayer {
                        if state.in_flight_ai.values().any(|t|t.model==TensorModel::RawNindBayer) {
                            send_error(&socket,request_id,ErrorCode::Capacity,"one Bayer tile may be in flight per job")?;continue;
                        }
                        let values=match state.cache.prepare_bayer(&transaction) {
                            Ok(values)=>values,Err(error)=>{state.cache.discard_bayer();send_error(&socket,request_id,ErrorCode::Unsupported,&error.to_string())?;continue;}
                        };
                        let bundle=seal_prepared_input(&transaction,&values)?;
                        let descriptor=bundle.descriptor().clone();
                        state.accept_ai_revision(transaction.ai_revision);
                        state.in_flight_ai.insert(request_id,transaction.clone());
                        socket.send(request_id,&Message::AiInputPrepared {transaction,descriptor},&[bundle.as_fd()])?;
                        continue;
                    }
                    let mask = match auxiliary_mask(&state, &transaction) {
                        Ok(mask) => mask,
                        Err(error) => {
                            send_error(&socket, request_id, error.code, &error.detail)?;
                            continue;
                        }
                    };
                    let maximum_edge = transaction
                        .model
                        .input_extent()
                        .0
                        .max(transaction.model.input_extent().1);
                    let source_result = match transaction.model {
                        TensorModel::Landmark | TensorModel::FaceParser => {
                            let (width, height) = transaction.model.input_extent();
                            state
                                .cache
                                .render_ai_region(width, height, &transaction.transform)
                                .map(|rgba| (rgba, width, height))
                        }
                        TensorModel::Lama => {
                            let width = transaction.transform.output_width;
                            let height = transaction.transform.output_height;
                            state
                                .cache
                                .render_repaired_ai_region(width, height, &transaction.transform)
                                .map(|rgba| (rgba, width, height))
                        }
                        _ => state.cache.ai_source_proxy(maximum_edge),
                    };
                    let (rgba, width, height) = match source_result {
                        Ok(source) => source,
                        Err(error) => {
                            send_error(
                                &socket,
                                request_id,
                                ErrorCode::RendererUnavailable,
                                &error.to_string(),
                            )?;
                            continue;
                        }
                    };
                    let values = match runtime::prepare_ai_input(
                        &rgba,
                        width,
                        height,
                        transaction.model,
                        &transaction.transform,
                        mask.as_deref(),
                    ) {
                        Ok(values) => values,
                        Err(error) => {
                            send_error(
                                &socket,
                                request_id,
                                ErrorCode::RendererUnavailable,
                                &error.to_string(),
                            )?;
                            continue;
                        }
                    };
                    let bundle = match seal_prepared_input(&transaction, &values) {
                        Ok(bundle) => bundle,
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
                    let descriptor = bundle.descriptor().clone();
                    state.accept_ai_revision(transaction.ai_revision);
                    state.in_flight_ai.insert(request_id, transaction.clone());
                    socket.send(
                        request_id,
                        &Message::AiInputPrepared {
                            transaction,
                            descriptor,
                        },
                        &[bundle.as_fd()],
                    )?;
                }
                #[cfg(not(feature = "halide-aot"))]
                {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::Unsupported,
                        "AI preparation requires the development-only halide-aot feature",
                    )?;
                }
            }
            Message::PostprocessAiOutput {
                transaction,
                descriptor,
            } => {
                let fd = take_one_fd(&mut fds)?;
                if request_id != transaction.request_id {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::BadMessage,
                        "AI output correlation ID does not match its transaction",
                    )?;
                    continue;
                }
                let Some(active) = state.in_flight_ai.get(&request_id) else {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "AI output has no live worker transaction (it may have been restarted, superseded, or discarded)",
                    )?;
                    continue;
                };
                if active != &transaction {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "AI output identity does not exactly match the live transaction",
                    )?;
                    continue;
                }
                if !state.accepts_ai_transaction(&transaction) {
                    state.finish_ai(request_id);
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "AI output transaction was superseded by newer state",
                    )?;
                    continue;
                }
                let output = match receive_unique_tensor(&mut state, fd, descriptor) {
                    Ok(output) => output,
                    Err(error) => {
                        state.finish_ai(request_id);
                        send_error(&socket, request_id, error.code, &error.detail)?;
                        continue;
                    }
                };
                #[cfg(feature = "halide-aot")]
                {
                    let auxiliary = match auxiliary_mask(&state, &transaction) {
                        Ok(mask) => mask,
                        Err(error) => {
                            state.finish_ai(request_id);
                            if transaction.model==TensorModel::RawNindBayer {state.cache.discard_bayer();}
                            send_error(&socket, request_id, error.code, &error.detail)?;
                            continue;
                        }
                    };
                    let artifact = match postprocess_ai_artifact(
                        &mut state,
                        &transaction,
                        &output,
                        auxiliary.as_deref(),
                    ) {
                        Ok(result) => result,
                        Err(error) => {
                            state.finish_ai(request_id);
                            send_error(
                                &socket,
                                request_id,
                                ErrorCode::BadDescriptor,
                                &error.to_string(),
                            )?;
                            continue;
                        }
                    };
                    let artifact_descriptor = artifact.descriptor().clone();
                    if transaction.model==TensorModel::RawNindBayer {
                        if let Err(error)=state.cache.publish_bayer() {
                            state.cache.discard_bayer();state.finish_ai(request_id);
                            send_error(&socket,request_id,ErrorCode::RendererUnavailable,&error.to_string())?;continue;
                        }
                    }
                    socket.send(
                        request_id,
                        &Message::AiArtifact {
                            descriptor: artifact_descriptor.clone(),
                        },
                        &[artifact.as_fd()],
                    )?;
                    state
                        .ai_artifacts
                        .insert(artifact_descriptor.kind, artifact_descriptor);
                    state.finish_ai(request_id);
                }
                #[cfg(not(feature = "halide-aot"))]
                {
                    let _ = output;
                    state.finish_ai(request_id);
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::Unsupported,
                        "AI postprocessing requires the development-only halide-aot feature",
                    )?;
                }
            }
            Message::CancelAiTransaction {
                transaction,
                reason,
            } => {
                if request_id != transaction.request_id {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::BadMessage,
                        "AI cancellation correlation ID does not match its transaction",
                    )?;
                    continue;
                }
                if state.in_flight_ai.get(&request_id) != Some(&transaction) {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "AI cancellation does not match a live transaction",
                    )?;
                    continue;
                }
                if transaction.model==TensorModel::RawNindBayer {state.cache.discard_bayer();}
                state.finish_ai(request_id);
                socket.send(
                    request_id,
                    &Message::AiTransactionDiscarded {
                        transaction,
                        reason,
                    },
                    &[],
                )?;
            }
            Message::LoadTensorBundle { .. } => {
                let _fd = take_one_fd(&mut fds)?;
                send_error(
                    &socket,
                    request_id,
                    ErrorCode::Unsupported,
                    "generic tensor retention is disabled; use an ephemeral AI transaction",
                )?;
            }
            Message::LoadSidecar {
                kind,
                source_revision,
                descriptor,
            } => {
                let fd = take_one_fd(&mut fds)?;
                if let Err(error) = kind.validate_capacity(descriptor) {
                    send_error(&socket, request_id, error.code(), &error.to_string())?;
                    continue;
                }
                if !state.cache.descriptor().is_some_and(|source| {
                    source.source_id == descriptor.source_id && source.revision == source_revision
                }) {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "sidecar source identity does not match the active source revision",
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
                        send_error(&socket, request_id, error.code, &error.detail)?;
                        continue;
                    }
                };
                if let Err(error) = state.cache.load_sidecar(kind, &mapping) {
                    let code = if kind.is_render_sidecar() && !cfg!(feature = "halide-aot") {
                        ErrorCode::Unsupported
                    } else {
                        ErrorCode::RendererUnavailable
                    };
                    send_error(&socket, request_id, code, &error.to_string())?;
                    continue;
                }
                state.sidecars.insert(kind, mapping);
                send_ack(&socket, request_id)?;
            }
            Message::Render {
                snapshot,
                region,
                purpose,
            } => {
                if !state.accepts_snapshot(snapshot, None) {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "render snapshot does not match active source/cache revisions or generation",
                    )?;
                    continue;
                }
                if state.take_test_render_failure() {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::RendererUnavailable,
                        "intentional test render failure",
                    )?;
                    continue;
                }
                #[cfg(feature = "halide-aot")]
                {
                    match state.cache.render(snapshot, region, purpose) {
                        Ok(frame) => {
                            let descriptor = frame.descriptor();
                            socket.send(
                                request_id,
                                &Message::Frame {
                                    snapshot,
                                    descriptor,
                                },
                                &[frame.as_fd()],
                            )?;
                            state.latest_snapshot = Some(snapshot);
                        }
                        Err(error) => {
                            send_error(
                                &socket,
                                request_id,
                                ErrorCode::RendererUnavailable,
                                &error.to_string(),
                            )?;
                        }
                    }
                }
                #[cfg(not(feature = "halide-aot"))]
                {
                    let _ = (region, purpose);
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::Unsupported,
                        "U3 source rendering requires the development-only halide-aot feature",
                    )?;
                }
            }
            Message::RenderAdjusted {
                snapshot,
                region,
                purpose,
                parameters,
            } => {
                if !state.accepts_snapshot(snapshot, Some(parameters.as_ref())) {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::StaleRevision,
                        "render snapshot does not match active source/cache revisions, generation, or parameter identity",
                    )?;
                    continue;
                }
                if state.take_test_render_failure() {
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::RendererUnavailable,
                        "intentional test render failure",
                    )?;
                    continue;
                }
                #[cfg(feature = "halide-aot")]
                {
                    match state
                        .cache
                        .render_adjusted(snapshot, region, purpose, &parameters)
                    {
                        Ok(frame) => {
                            let descriptor = frame.descriptor();
                            socket.send(
                                request_id,
                                &Message::Frame {
                                    snapshot,
                                    descriptor,
                                },
                                &[frame.as_fd()],
                            )?;
                            state.latest_snapshot = Some(snapshot);
                            state.accepted_parameters = Some(AcceptedParameters {
                                revision: snapshot.params_revision,
                                block: *parameters,
                            });
                        }
                        Err(error) => {
                            send_error(
                                &socket,
                                request_id,
                                ErrorCode::RendererUnavailable,
                                &error.to_string(),
                            )?;
                        }
                    }
                }
                #[cfg(not(feature = "halide-aot"))]
                {
                    let _ = (region, purpose, parameters);
                    send_error(
                        &socket,
                        request_id,
                        ErrorCode::Unsupported,
                        "U5 tone/color rendering requires the development-only halide-aot feature",
                    )?;
                }
            }
            Message::Shutdown => {
                send_ack(&socket, request_id)?;
                return Ok(());
            }
            Message::Health { .. }
            | Message::RemovePatchReady { .. }
            | Message::RemoveScoresReady { .. }
            | Message::RemoveDiagnosticsReady { .. }
            | Message::CustomMaskReady { .. }
            | Message::CacheStats { .. }
            | Message::SourceRgbStatistics { .. }
            | Message::Frame { .. }
            | Message::AiInputPrepared { .. }
            | Message::AiArtifact { .. }
            | Message::AiTransactionDiscarded { .. }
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

#[cfg(feature = "halide-aot")]
fn auxiliary_mask(
    state: &ServiceState,
    transaction: &AiTransaction,
) -> Result<Option<Vec<u8>>, MappingReceiveError> {
    if transaction.model != TensorModel::Lama {
        return Ok(None);
    }
    let mapping = state.sidecars.get(&SidecarKind::AiMask).ok_or_else(|| {
        MappingReceiveError::stale_revision("LaMa transaction requires a loaded AI mask auxiliary")
    })?;
    let descriptor = mapping.descriptor();
    if descriptor.source_id != transaction.source_id
        || descriptor.revision != transaction.auxiliary_revision
    {
        return Err(MappingReceiveError::stale_revision(
            "LaMa auxiliary mask source or revision does not match its transaction",
        ));
    }
    if descriptor.element_type != ElementType::U8
        || descriptor.channels != 1
        || descriptor.width != transaction.transform.output_width
        || descriptor.height != transaction.transform.output_height
    {
        return Err(MappingReceiveError::bad_descriptor(
            "LaMa auxiliary mask type or extent does not match its transaction",
        ));
    }
    Ok(Some(mapping.as_slice().to_vec()))
}

#[cfg(feature = "halide-aot")]
fn seal_prepared_input(
    transaction: &AiTransaction,
    values: &[f32],
) -> ProtocolResult<SealedTensorBundle> {
    let (width, height) = transaction.model.input_extent();
    let channels=if transaction.model==TensorModel::RawNindBayer {4} else {3};
    let image_values = usize::try_from(u64::from(width) * u64::from(height) * channels)
        .map_err(|_| ProtocolError::InvalidMapping("AI input extent does not fit usize".into()))?;
    let expected = image_values
        + if transaction.model == TensorModel::Lama {
            usize::try_from(u64::from(width) * u64::from(height)).map_err(|_| {
                ProtocolError::InvalidMapping("LaMa mask extent does not fit usize".into())
            })?
        } else {
            0
        };
    if values.len() != expected {
        return Err(ProtocolError::InvalidMapping(
            "prepared AI input does not match the model shape".into(),
        ));
    }
    let mut slots = vec![TensorSlotDescriptor {
        model: transaction.model,
        direction: TensorDirection::Input,
        request_id: transaction.request_id,
        slot: 0,
        element_type: ElementType::F32,
        rank: 4,
        shape: vec![1, channels as u32, height, width],
        offset: 0,
        length: u64::try_from(image_values * 4)
            .map_err(|_| ProtocolError::InvalidMapping("AI input byte length overflow".into()))?,
        source_id: transaction.source_id,
        source_revision: transaction.source_revision,
        revision: transaction.tensor_revision,
    }];
    if transaction.model == TensorModel::Lama {
        let offset = align_up(slots[0].length, TENSOR_ALIGNMENT)?;
        slots.push(TensorSlotDescriptor {
            model: transaction.model,
            direction: TensorDirection::Input,
            request_id: transaction.request_id,
            slot: 1,
            element_type: ElementType::F32,
            rank: 4,
            shape: vec![1, 1, height, width],
            offset,
            length: u64::try_from((values.len() - image_values) * 4).map_err(|_| {
                ProtocolError::InvalidMapping("LaMa mask byte length overflow".into())
            })?,
            source_id: transaction.source_id,
            source_revision: transaction.source_revision,
            revision: transaction.tensor_revision,
        });
    }
    let payload = f32_bytes(values).to_vec();
    let descriptor = TensorBundleDescriptor {
        byte_len: u64::try_from(payload.len())
            .map_err(|_| ProtocolError::InvalidMapping("AI bundle length overflow".into()))?,
        source_id: transaction.source_id,
        source_revision: transaction.source_revision,
        revision: transaction.tensor_revision,
        slots,
    };
    transaction.validate_bundle(&descriptor, TensorDirection::Input)?;
    SealedTensorBundle::create("pm-u3-ai-input", descriptor, &payload)
}

fn receive_unique_tensor(
    state: &mut ServiceState,
    fd: SharedHandle,
    descriptor: TensorBundleDescriptor,
) -> Result<ReadOnlyTensorBundle, MappingReceiveError> {
    let identity =
        mapping_identity(as_shared_handle(&fd)).map_err(MappingReceiveError::protocol)?;
    let mapping = ReadOnlyTensorBundle::from_received(fd, descriptor)
        .map_err(MappingReceiveError::protocol)?;
    state.remember_mapping(identity)?;
    Ok(mapping)
}

#[cfg(feature = "halide-aot")]
enum BuiltAiArtifact {
    Mapping {
        sealed: SealedMemfd,
        descriptor: AiArtifactDescriptor,
    },
    Tensor {
        sealed: SealedTensorBundle,
        descriptor: AiArtifactDescriptor,
    },
}

#[cfg(feature = "halide-aot")]
impl BuiltAiArtifact {
    fn descriptor(&self) -> &AiArtifactDescriptor {
        match self {
            Self::Mapping { descriptor, .. } | Self::Tensor { descriptor, .. } => descriptor,
        }
    }

    fn as_fd(&self) -> SharedHandleRef<'_> {
        match self {
            Self::Mapping { sealed, .. } => sealed.as_fd(),
            Self::Tensor { sealed, .. } => sealed.as_fd(),
        }
    }
}

#[cfg(feature = "halide-aot")]
fn postprocess_ai_artifact(
    state: &mut ServiceState,
    transaction: &AiTransaction,
    output: &ReadOnlyTensorBundle,
    auxiliary: Option<&[u8]>,
) -> AnyResult<BuiltAiArtifact> {
    transaction.validate_bundle(output.descriptor(), TensorDirection::Output)?;
    let slots = &output.descriptor().slots;
    match transaction.model {
        TensorModel::FaceParser | TensorModel::BodyParser => {
            anyhow::ensure!(
                slots.len() == 1,
                "parser output must contain exactly one logits tensor"
            );
            let slot = &slots[0];
            anyhow::ensure!(
                slot.rank == 4 && slot.shape.len() == 4 && slot.shape[0] == 1,
                "parser output must be rank-4 NCHW"
            );
            let classes = slot.shape[1];
            let height = slot.shape[2];
            let width = slot.shape[3];
            anyhow::ensure!(
                (2..=256).contains(&classes),
                "parser class count is outside bounds"
            );
            let logits = tensor_slot_f32(output, slot)?;
            let rgba = state.cache.render_ai_source(width, height)?;
            let output_width = if transaction.model == TensorModel::BodyParser {
                transaction.transform.output_width
            } else {
                width
            };
            let output_height = if transaction.model == TensorModel::BodyParser {
                transaction.transform.output_height
            } else {
                height
            };
            let payload = runtime::postprocess_parser(
                logits,
                width,
                height,
                classes,
                transaction.model,
                &rgba,
                output_width,
                output_height,
            )?;
            let channels = if transaction.model == TensorModel::FaceParser {
                4
            } else {
                1
            };
            let mapping = MappingDescriptor::tight(
                MappingRole::Sidecar,
                ElementType::U8,
                output_width,
                output_height,
                channels,
                transaction.source_id,
                transaction.ai_revision,
            )?;
            let descriptor = AiArtifactDescriptor {
                kind: AiArtifactKind::for_model(transaction.model),
                transaction: transaction.clone(),
                payload: AiArtifactPayloadDescriptor::Mapping { mapping },
            };
            descriptor.validate()?;
            let sealed = SealedMemfd::create("pm-u3-ai-artifact", mapping, &payload)?;
            Ok(BuiltAiArtifact::Mapping { sealed, descriptor })
        }
        TensorModel::Lama => {
            anyhow::ensure!(
                slots.len() == 1,
                "LaMa output must contain one prediction tensor"
            );
            let slot = &slots[0];
            anyhow::ensure!(
                slot.rank == 4 && slot.shape == vec![1, 3, 512, 512],
                "LaMa output must be [1,3,512,512]"
            );
            let prediction = tensor_slot_f32(output, slot)?;
            let width = transaction.transform.output_width;
            let height = transaction.transform.output_height;
            let original = state
                .cache
                .render_repaired_ai_region(width, height, &transaction.transform)?;
            let mask = auxiliary.context("validated LaMa mask is missing")?;
            let payload =
                runtime::postprocess_lama(prediction, 512, 512, &original, width, height, mask)?;
            let mapping = MappingDescriptor::tight(
                MappingRole::Sidecar,
                ElementType::U8,
                width,
                height,
                4,
                transaction.source_id,
                transaction.ai_revision,
            )?;
            let descriptor = AiArtifactDescriptor {
                kind: AiArtifactKind::for_model(transaction.model),
                transaction: transaction.clone(),
                payload: AiArtifactPayloadDescriptor::Mapping { mapping },
            };
            descriptor.validate()?;
            let sealed = SealedMemfd::create("pm-u3-ai-artifact", mapping, &payload)?;
            Ok(BuiltAiArtifact::Mapping { sealed, descriptor })
        }
        TensorModel::RawNindBayer => {
            anyhow::ensure!(slots.len()==1 && slots[0].shape==[1,3,1024,1024],"RawNIND output must be camera RGB [1,3,1024,1024]");
            let prediction=tensor_slot_f32(output,&slots[0])?;
            let values=state.cache.finish_bayer(transaction,prediction)?;
            let bundle=output.descriptor().clone();
            let descriptor=AiArtifactDescriptor {kind:AiArtifactKind::DenoiseCameraRgb,transaction:transaction.clone(),payload:AiArtifactPayloadDescriptor::Tensor {bundle:bundle.clone()}};
            descriptor.validate()?;
            let sealed=SealedTensorBundle::create("pm-denoise-camera-rgb",bundle,f32_bytes(&values))?;
            Ok(BuiltAiArtifact::Tensor {sealed,descriptor})
        }
        TensorModel::Scrfd | TensorModel::Landmark | TensorModel::Pose => {
            let byte_len = output.descriptor().byte_len_usize()?;
            anyhow::ensure!(
                byte_len <= 100_000_000,
                "raw AI artifact exceeds its mapping envelope"
            );
            let mut payload = vec![0u8; byte_len];
            for slot in slots {
                let input = tensor_slot_f32(output, slot)?;
                let finite = runtime::finite_ai_output(input)?;
                let start = usize::try_from(slot.offset)?;
                let end = start + usize::try_from(slot.length)?;
                payload[start..end].copy_from_slice(f32_bytes(&finite));
            }
            let bundle = output.descriptor().clone();
            let descriptor = AiArtifactDescriptor {
                kind: AiArtifactKind::for_model(transaction.model),
                transaction: transaction.clone(),
                payload: AiArtifactPayloadDescriptor::Tensor {
                    bundle: bundle.clone(),
                },
            };
            descriptor.validate()?;
            let sealed = SealedTensorBundle::create("pm-u3-ai-tensor-artifact", bundle, &payload)?;
            Ok(BuiltAiArtifact::Tensor { sealed, descriptor })
        }
    }
}

#[cfg(feature = "halide-aot")]
fn tensor_slot_f32<'a>(
    bundle: &'a ReadOnlyTensorBundle,
    slot: &TensorSlotDescriptor,
) -> AnyResult<&'a [f32]> {
    anyhow::ensure!(
        slot.element_type == ElementType::F32,
        "AI output slot is not f32"
    );
    let start = usize::try_from(slot.offset)?;
    let end = start
        .checked_add(usize::try_from(slot.length)?)
        .context("tensor slot overflow")?;
    let bytes = bundle
        .as_slice()
        .get(start..end)
        .context("tensor slot exceeds bundle")?;
    anyhow::ensure!(
        (bytes.as_ptr() as usize).is_multiple_of(std::mem::align_of::<f32>()),
        "AI output slot is not naturally aligned"
    );
    Ok(unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), bytes.len() / 4) })
}

#[cfg(feature = "halide-aot")]
fn f32_bytes(values: &[f32]) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}

#[cfg(feature = "halide-aot")]
fn align_up(value: u64, alignment: u64) -> ProtocolResult<u64> {
    value
        .checked_add(alignment - 1)
        .map(|rounded| rounded / alignment * alignment)
        .ok_or_else(|| ProtocolError::InvalidMapping("tensor alignment overflow".into()))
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
            retryable: matches!(
                code,
                ErrorCode::Deadline | ErrorCode::RendererUnavailable | ErrorCode::MappingCapacity
            ),
            detail,
        },
        &[],
    )
}

fn receive_unique_mapping(
    state: &mut ServiceState,
    fd: SharedHandle,
    descriptor: MappingDescriptor,
) -> Result<ReadOnlyMapping, MappingReceiveError> {
    let identity =
        mapping_identity(as_shared_handle(&fd)).map_err(MappingReceiveError::protocol)?;
    let mapping =
        ReadOnlyMapping::from_received(fd, descriptor).map_err(MappingReceiveError::protocol)?;
    state.remember_mapping(identity)?;
    Ok(mapping)
}

fn take_one_fd(fds: &mut Vec<SharedHandle>) -> ProtocolResult<SharedHandle> {
    fds.pop().ok_or(ProtocolError::DescriptorCount {
        expected: 1,
        actual: 0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queued_requests_and_disconnects_do_not_trigger_idle_trim() {
        let (client, worker) = ProtocolSocket::pair().unwrap();
        assert!(!wait_for_request(&worker, Duration::ZERO).unwrap());
        client.send(1, &Message::HealthCheck, &[]).unwrap();
        assert_eq!(
            recv_when_idle(&worker, || panic!("queued request must prevent trimming"))
                .unwrap()
                .request_id,
            1
        );
        drop(client);
        assert!(matches!(
            recv_when_idle(&worker, || panic!("disconnect must prevent trimming")),
            Err(ProtocolError::ConnectionClosed)
        ));
    }

    #[test]
    fn idle_trim_runs_once_then_rearms_after_a_request() {
        let (client, worker) = ProtocolSocket::pair().unwrap();
        client.set_timeout(Duration::from_secs(2)).unwrap();
        let (trimmed, trims) = std::sync::mpsc::channel();
        let started = Instant::now();
        let thread = std::thread::spawn(move || {
            for _ in 0..2 {
                let packet = recv_when_idle(&worker, || {
                    trimmed.send(Instant::now()).unwrap();
                    Ok(())
                })?;
                worker.send(
                    packet.request_id,
                    &Message::Ack {
                        acked_request_id: packet.request_id,
                    },
                    &[],
                )?;
            }
            ProtocolResult::Ok(())
        });
        let first_trim = trims.recv_timeout(IDLE_TRIM * 2).unwrap();
        assert!(first_trim.duration_since(started) >= IDLE_TRIM);
        assert!(matches!(
            trims.recv_timeout(IDLE_TRIM + Duration::from_millis(100)),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout)
        ));
        client.send(1, &Message::HealthCheck, &[]).unwrap();
        assert_eq!(client.recv().unwrap().request_id, 1);
        let resumed = Instant::now();
        let second_trim = trims.recv_timeout(IDLE_TRIM * 2).unwrap();
        // Ack receipt can lag the start of the service's next idle interval.
        assert!(second_trim.duration_since(resumed) >= IDLE_TRIM - Duration::from_millis(100));
        client.send(2, &Message::HealthCheck, &[]).unwrap();
        assert_eq!(client.recv().unwrap().request_id, 2);
        thread.join().unwrap().unwrap();
    }

    #[test]
    fn idle_trim_errors_propagate_without_receiving_another_request() {
        let (_client, worker) = ProtocolSocket::pair().unwrap();
        let error = recv_when_idle(&worker, || {
            Err(ProtocolError::State("native readback failed".into()))
        })
        .unwrap_err();
        assert!(matches!(error, ProtocolError::State(detail) if detail == "native readback failed"));
    }

    #[test]
    fn mapping_history_rejects_duplicates_and_fails_closed_without_eviction() {
        let first = MappingIdentity {
            device: 1,
            inode: 10,
        };
        let second = MappingIdentity {
            device: 1,
            inode: 11,
        };
        let overflow = MappingIdentity {
            device: 1,
            inode: 12,
        };
        let mut history = MappingHistory::with_capacity(2);
        history.remember(first).unwrap();
        assert_eq!(
            history.remember(first).unwrap_err().code,
            ErrorCode::BadDescriptor
        );
        history.remember(second).unwrap();
        assert_eq!(
            history.remember(overflow).unwrap_err().code,
            ErrorCode::MappingCapacity
        );
        assert_eq!(
            history.remember(first).unwrap_err().code,
            ErrorCode::BadDescriptor
        );
    }
}
