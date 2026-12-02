use crate::backend_selection::{HalideBackend, PinnedWorkerExecutable};
use anyhow::{anyhow, bail, Context, Result};
use pm_render_contract::{
    as_shared_handle, AiArtifactDescriptor, AiArtifactPayloadDescriptor, AiTransaction,
    AiTransform, ElementType, ErrorCode, FailureAction, Lifecycle, MappingDescriptor, MappingRole,
    Message, Packet, ProtocolError, ProtocolSocket, ReadOnlyMapping, ReadOnlyTensorBundle,
    RenderExtent, RenderParameterBlock, RenderPurpose, RenderRegion, RendererState,
    RevisionSnapshot, SealedMemfd, SealedTensorBundle, SharedHandle, SharedHandleRef, SidecarKind,
    SourceEncoding, SourceMetadata, TensorModel, WireWorkerState,
};
use std::collections::BTreeMap;
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
#[cfg(target_os = "linux")]
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

#[cfg(target_os = "linux")]
const CHILD_PROTOCOL_FD: i32 = 3;
const STARTUP_DEADLINE: Duration = Duration::from_secs(2);
const CACHE_DEADLINE: Duration = Duration::from_secs(2);
const LARGE_SIDECAR_DEADLINE: Duration = Duration::from_secs(30);
const PREVIEW_DEADLINE: Duration = Duration::from_millis(250);
const ADJUSTED_PREVIEW_DEADLINE: Duration = Duration::from_secs(30);
const EXPORT_TILE_DEADLINE: Duration = Duration::from_secs(5);
const OPENCL_PORTRAITURE_DEADLINE: Duration = Duration::from_secs(120);
const SHUTDOWN_DEADLINE: Duration = Duration::from_secs(2);
const FORCE_REAP_GRACE: Duration = Duration::from_millis(500);

fn adjusted_export_deadline(region: RenderRegion, parameters: &RenderParameterBlock) -> Duration {
    use pm_render_contract::render_parameter_index as index;
    let prepares_portraiture = region.canvas_width > 49 && region.canvas_height > 49
        && (region.extent.width != region.canvas_width || region.extent.height != region.canvas_height)
        && (parameters.get(index::SKIN_SMOOTH).abs() > 0.00001
            || parameters.get(index::NEUTRAL_GRAY_STEREOSCOPIC).abs() > 0.00001);
    // Any tile may rebuild after trim/replay; preparation processes the entire canvas.
    if prepares_portraiture { ADJUSTED_PREVIEW_DEADLINE } else { EXPORT_TILE_DEADLINE }
}

fn adjusted_render_deadline(
    backend: Option<HalideBackend>,
    region: RenderRegion,
    parameters: &RenderParameterBlock,
    timeout: Duration,
) -> Duration {
    use pm_render_contract::render_parameter_index as index;
    if backend == Some(HalideBackend::Opencl)
        && region.canvas_width > 49 && region.canvas_height > 49
        && (parameters.get(index::SKIN_SMOOTH).abs() > 0.00001
            || parameters.get(index::NEUTRAL_GRAY_STEREOSCOPIC).abs() > 0.00001)
    {
        // shortcut: warm Portraiture also gets 120s; track compile state only if this wait becomes a problem.
        OPENCL_PORTRAITURE_DEADLINE
    } else {
        timeout
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum ReplayKey {
    Source,
    Sidecar(SidecarKind),
}

struct WorkerAttemptError {
    code: ErrorCode,
    retryable: bool,
    detail: String,
}

#[derive(Debug)]
struct ReplaySidecar {
    mapping: SealedMemfd,
    source_revision: u64,
}

#[derive(Clone, Copy, Debug)]
struct AcceptedParameters {
    revision: u64,
    block: RenderParameterBlock,
}

impl WorkerAttemptError {
    fn requires_fault_restart(&self) -> bool {
        self.retryable
            && matches!(
                self.code,
                ErrorCode::Deadline | ErrorCode::RendererUnavailable
            )
    }

    fn into_error(self) -> anyhow::Error {
        anyhow!("worker error {:?}: {}", self.code, self.detail)
    }
}

enum AttemptError {
    Worker(WorkerAttemptError),
    Transport(anyhow::Error),
}

impl AttemptError {
    fn worker(code: ErrorCode, retryable: bool, detail: String) -> Self {
        Self::Worker(WorkerAttemptError {
            code,
            retryable,
            detail,
        })
    }

    fn into_error(self) -> anyhow::Error {
        match self {
            Self::Worker(error) => error.into_error(),
            Self::Transport(error) => error,
        }
    }
}

type AttemptResult<T> = std::result::Result<T, AttemptError>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ShutdownOutcome {
    Graceful,
    Forced,
}

pub struct PreparedAiInput {
    pub transaction: AiTransaction,
    pub bundle: ReadOnlyTensorBundle,
}

pub enum HalideAiArtifactPayload {
    Mapping(ReadOnlyMapping),
    Tensor(ReadOnlyTensorBundle),
}

pub struct HalideAiArtifact {
    pub descriptor: AiArtifactDescriptor,
    pub payload: HalideAiArtifactPayload,
}

#[derive(Debug)]
pub struct HalideAiRetryRequired {
    pub code: ErrorCode,
    pub detail: String,
}

impl std::fmt::Display for HalideAiRetryRequired {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            formatter,
            "worker error {:?} requires retrying the entire AI transaction: {}",
            self.code, self.detail
        )
    }
}

impl std::error::Error for HalideAiRetryRequired {}

pub struct HalideClient {
    worker_path: PathBuf,
    pinned_worker: Option<PinnedWorkerExecutable>,
    backend: Option<HalideBackend>,
    socket: ProtocolSocket,
    child: Child,
    next_request_id: u64,
    replay: BTreeMap<ReplayKey, ReplaySidecar>,
    source_contract: Option<(SourceEncoding, SourceMetadata, u64)>,
    accepted_parameters: Option<AcceptedParameters>,
    lifecycle: Lifecycle,
    last_recovery_code: Option<ErrorCode>,
    closed: bool,
}

impl HalideClient {
    pub fn spawn(worker_path: impl AsRef<Path>) -> Result<Self> {
        let worker_path = worker_path.as_ref().canonicalize().with_context(|| {
            format!(
                "canonicalize Halide worker {}",
                worker_path.as_ref().display()
            )
        })?;
        Self::spawn_with_source(worker_path, None, None)
    }

    pub(crate) fn spawn_pinned(
        executable: PinnedWorkerExecutable,
        backend: Option<HalideBackend>,
    ) -> Result<Self> {
        let execution_path = executable.execution_path();
        Self::spawn_with_source(execution_path, Some(executable), backend)
    }

    fn spawn_with_source(
        worker_path: PathBuf,
        pinned_worker: Option<PinnedWorkerExecutable>,
        backend: Option<HalideBackend>,
    ) -> Result<Self> {
        let (socket, child) = spawn_transport(&worker_path)?;
        let mut client = Self {
            worker_path,
            pinned_worker,
            backend,
            socket,
            child,
            next_request_id: 1,
            replay: BTreeMap::new(),
            source_contract: None,
            accepted_parameters: None,
            lifecycle: Lifecycle::default(),
            last_recovery_code: None,
            closed: false,
        };
        let (state, source_id) = client.health()?;
        if state != WireWorkerState::Starting || source_id.is_some() {
            bail!("new Halide worker returned an invalid initial health state");
        }
        Ok(client)
    }

    fn verify_pinned_worker(&self) -> Result<()> {
        if let Some(pinned) = self.pinned_worker.as_ref() {
            let path = pinned.execution_path();
            if path != self.worker_path || !path.is_file() {
                bail!("sealed product Halide worker is no longer executable");
            }
            pinned.verify()?;
        }
        Ok(())
    }

    pub fn state(&self) -> RendererState {
        self.lifecycle.state()
    }

    pub fn active_snapshot(&self) -> Option<RevisionSnapshot> {
        self.lifecycle.active_snapshot()
    }

    pub(crate) fn active_source_metadata_contract(
        &self,
    ) -> Option<(RevisionSnapshot, SourceEncoding, SourceMetadata)> {
        let active = self.lifecycle.active_snapshot()?;
        let descriptor = self.replay.get(&ReplayKey::Source)?.mapping.descriptor();
        let (encoding, metadata, source_analysis_revision) = self.source_contract?;
        (descriptor.source_id == active.source_id
            && descriptor.revision == active.source_revision
            && source_analysis_revision == active.source_analysis_revision)
            .then_some((active, encoding, metadata))
    }

    pub fn worker_pid(&self) -> u32 {
        self.child.id()
    }

    pub fn last_recovery_code(&self) -> Option<ErrorCode> {
        self.last_recovery_code
    }

    pub fn shutdown(mut self) -> ShutdownOutcome {
        let outcome = self.shutdown_gracefully();
        self.closed = true;
        outcome
    }

    pub fn health(&mut self) -> Result<(WireWorkerState, Option<u64>)> {
        self.last_recovery_code = None;
        let deadline = Instant::now() + STARTUP_DEADLINE;
        let message =
            match self.round_trip_once(&Message::HealthCheck, &[], deadline, "worker health") {
                Ok(message) => message,
                Err(AttemptError::Worker(error)) => return Err(error.into_error()),
                Err(AttemptError::Transport(error)) => {
                    self.last_recovery_code = Some(transport_error_code(&error));
                    if self.lifecycle.active_snapshot().is_none() {
                        return Err(error);
                    }
                    let action = match self.record_failure_and_restart_before(deadline) {
                        Ok(action) => action,
                        Err(recovery_error) => {
                            return Err(error).context(format!(
                                "Halide worker health failed and recovery failed: {recovery_error:#}"
                            ));
                        }
                    };
                    if action != FailureAction::RestartAndReplay {
                        return Err(error).context("Halide worker health failed terminally");
                    }
                    match self.round_trip_once(
                        &Message::HealthCheck,
                        &[],
                        deadline,
                        "worker health after restart",
                    ) {
                        Ok(message) => message,
                        Err(AttemptError::Worker(error)) => return Err(error.into_error()),
                        Err(AttemptError::Transport(second)) => {
                            let _ = self.record_failure_and_restart_before(deadline);
                            return Err(second)
                                .context("Halide worker failed again after automatic restart");
                        }
                    }
                }
            };
        match message {
            Message::Health { state, source_id } => Ok((state, source_id)),
            other => bail!("worker returned the wrong health response: {other:?}"),
        }
    }

    pub fn load_source(
        &mut self,
        mapping: SealedMemfd,
        snapshot: RevisionSnapshot,
        encoding: SourceEncoding,
        metadata: SourceMetadata,
    ) -> Result<()> {
        self.last_recovery_code = None;
        metadata.validate()?;
        let descriptor = mapping.descriptor();
        if descriptor.source_id != snapshot.source_id
            || descriptor.revision != snapshot.source_revision
        {
            bail!("source descriptor and revision snapshot do not match");
        }
        snapshot.validate()?;
        if self.lifecycle.active_snapshot().is_some_and(|active| {
            active.source_id == snapshot.source_id
                && snapshot.source_revision <= active.source_revision
        }) {
            bail!("source revision is not newer than the active source");
        }
        let source_message = Message::LoadSource {
            descriptor,
            encoding,
            metadata,
            source_analysis_revision: snapshot.source_analysis_revision,
        };
        let deadline = Instant::now() + CACHE_DEADLINE;
        let initial_restart_used = match self.expect_ack_once(
            &source_message,
            &[mapping.as_fd()],
            deadline,
            "source load",
        ) {
            Ok(()) => false,
            Err(AttemptError::Worker(error)) if error.code == ErrorCode::MappingCapacity => {
                if self.lifecycle.active_snapshot().is_none() {
                    return Err(error.into_error());
                }
                self.maintenance_restart_and_replay_before(deadline)?;
                self.expect_ack_once(
                    &source_message,
                    &[mapping.as_fd()],
                    deadline,
                    "source load after mapping-history restart",
                )
                .map_err(AttemptError::into_error)?;
                false
            }
            Err(AttemptError::Worker(error)) => return Err(error.into_error()),
            Err(AttemptError::Transport(error)) => {
                self.last_recovery_code = Some(transport_error_code(&error));
                if self.lifecycle.active_snapshot().is_some() {
                    return Err(self.recover_after_ambiguous_update_before(
                        "source load",
                        deadline,
                        error,
                    ));
                }
                match self.retry_initial_source(
                    &mapping,
                    descriptor,
                    encoding,
                    metadata,
                    snapshot.source_analysis_revision,
                    deadline,
                ) {
                    Ok(()) => true,
                    Err(second_error) => {
                        force_terminate_child_before(&mut self.child, deadline);
                        self.lifecycle.open_source(snapshot)?;
                        self.lifecycle.mark_automatic_restart_used()?;
                        let terminal = self.lifecycle.record_failure();
                        debug_assert_eq!(terminal, FailureAction::BecomeUnavailable);
                        self.replay.clear();
                        self.replay.insert(
                            ReplayKey::Source,
                            ReplaySidecar {
                                mapping,
                                source_revision: snapshot.source_revision,
                            },
                        );
                        self.source_contract =
                            Some((encoding, metadata, snapshot.source_analysis_revision));
                        self.accepted_parameters = None;
                        return Err(second_error.into_error())
                            .context("initial source load failed after one automatic restart");
                    }
                }
            }
        };
        self.lifecycle.open_source(snapshot)?;
        if initial_restart_used {
            self.lifecycle.mark_automatic_restart_used()?;
        }
        self.replay.clear();
        self.replay.insert(
            ReplayKey::Source,
            ReplaySidecar {
                mapping,
                source_revision: snapshot.source_revision,
            },
        );
        self.source_contract = Some((encoding, metadata, snapshot.source_analysis_revision));
        self.accepted_parameters = None;
        self.lifecycle.worker_ready()?;
        Ok(())
    }

    pub fn load_sidecar(
        &mut self,
        kind: SidecarKind,
        mapping: SealedMemfd,
        source_revision: u64,
    ) -> Result<()> {
        self.last_recovery_code = None;
        if source_revision == 0 {
            bail!("sidecar source revision must be non-zero");
        }
        let descriptor = mapping.descriptor();
        kind.validate_capacity(descriptor)?;
        let active = self
            .lifecycle
            .active_snapshot()
            .context("cannot load a sidecar without an active source")?;
        if descriptor.source_id != active.source_id {
            bail!("sidecar descriptor belongs to another source");
        }
        if source_revision != active.source_revision {
            bail!("sidecar producer source revision does not match the active source revision");
        }
        let key = ReplayKey::Sidecar(kind);
        if self.replay.get(&key).is_some_and(|current| {
            let current_descriptor = current.mapping.descriptor();
            current_descriptor.source_id == descriptor.source_id
                && descriptor.revision <= current_descriptor.revision
        }) {
            bail!("sidecar revision is not newer than the active sidecar");
        }
        let sidecar_message = Message::LoadSidecar {
            kind,
            source_revision,
            descriptor,
        };
        let timeout = if kind == SidecarKind::LocalTone && descriptor.byte_len > 250_000_000 {
            LARGE_SIDECAR_DEADLINE
        } else {
            CACHE_DEADLINE
        };
        let deadline = Instant::now() + timeout;
        match self.expect_ack_once(
            &sidecar_message,
            &[mapping.as_fd()],
            deadline,
            "sidecar load",
        ) {
            Ok(()) => {}
            Err(AttemptError::Worker(error)) if error.code == ErrorCode::MappingCapacity => {
                self.maintenance_restart_and_replay_before(deadline)?;
                self.expect_ack_once(
                    &sidecar_message,
                    &[mapping.as_fd()],
                    deadline,
                    "sidecar load after mapping-history restart",
                )
                .map_err(AttemptError::into_error)?;
            }
            Err(AttemptError::Worker(error)) => return Err(error.into_error()),
            Err(AttemptError::Transport(error)) => {
                self.last_recovery_code = Some(transport_error_code(&error));
                return Err(self.recover_after_ambiguous_update_before(
                    "sidecar load",
                    deadline,
                    error,
                ));
            }
        }
        self.replay.insert(
            key,
            ReplaySidecar {
                mapping,
                source_revision,
            },
        );
        Ok(())
    }

    pub fn set_custom_mask_document(&mut self,request:pm_render_contract::CustomMaskRequest)->Result<Option<ReadOnlyMapping>> {
        request.validate()?;
        let active=self.lifecycle.active_snapshot().context("custom mask requires an active source")?;
        anyhow::ensure!((active.source_id,active.source_revision)==(request.source_id,request.source_revision),"custom mask source identity is stale");
        let source=self.replay.get(&ReplayKey::Source).context("custom mask has no replay source")?.mapping.descriptor();
        anyhow::ensure!((source.width,source.height)==(request.source_width,request.source_height),"custom mask source extent mismatch");
        let deadline=Instant::now()+LARGE_SIDECAR_DEADLINE;
        let request_id=next_request_id(&mut self.next_request_id)?;
        self.send_before(request_id,&Message::RasterizeCustomMask {request:request.clone()},&[],deadline,"custom mask raster").map_err(AttemptError::into_error)?;
        let mut packet=self.recv_before(deadline,"custom mask raster").map_err(AttemptError::into_error)?;
        anyhow::ensure!(packet.request_id==request_id,"custom mask response correlation mismatch");
        match packet.message {
            Message::CustomMaskReady {request:returned,bank,overlay} if returned==request=>{
                request.validate_outputs(bank,overlay)?;
                let overlay=if let Some(d)=overlay {Some(ReadOnlyMapping::from_received(packet.fds.pop().context("missing custom mask overlay FD")?,d)?)} else {None};
                let bank=SealedMemfd::from_received(packet.fds.pop().context("missing custom mask bank FD")?,bank)?;
                self.load_sidecar(SidecarKind::CustomMask,bank,request.source_revision)?;
                Ok(overlay)
            }
            Message::Error {code,retryable,detail}=>Err(AttemptError::worker(code,retryable,detail).into_error()),
            other=>bail!("unexpected custom mask response: {other:?}"),
        }
    }

    /// Read-only evaluation against the exact accepted source and repair cache.
    pub fn remove_patch(&mut self, operation: &pm_render_contract::RemoveOperation) -> Result<ReadOnlyMapping> {
        let mut packet = self.remove_request(operation, false)?;
        match packet.message {
            Message::RemovePatchReady { operation: returned, descriptor } if &returned == operation => {
                if descriptor.revision != packet.request_id { bail!("Remove patch mapping correlation mismatch"); }
                let fd = packet.fds.pop().context("Remove patch response has no sealed mapping")?;
                Ok(ReadOnlyMapping::from_received(fd, descriptor)?)
            }
            other => bail!("unexpected Remove patch response: {other:?}"),
        }
    }

    pub fn remove_scores(&mut self, operation: &pm_render_contract::RemoveOperation) -> Result<[f32;48]> {
        let packet = self.remove_request(operation, true)?;
        match packet.message {
            Message::RemoveScoresReady { operation: returned, scores } if &returned == operation =>
                scores.try_into().map_err(|_| anyhow!("Remove must return exactly 48 scores")),
            other => bail!("unexpected Remove scores response: {other:?}"),
        }
    }

    pub fn remove_diagnostics(&mut self, operation: &pm_render_contract::RemoveDiagnostic, input: Option<&[u8]>) -> Result<ReadOnlyMapping> {
        operation.validate()?;
        let active=self.lifecycle.active_snapshot().context("Remove diagnostics require an active source")?;
        anyhow::ensure!((operation.source_id,operation.source_revision)==(active.source_id,active.source_revision),"Remove diagnostic source is stale");
        anyhow::ensure!(operation.visualize==input.is_some(),"Remove diagnostic input kind mismatch");
        let request_id=next_request_id(&mut self.next_request_id)?;
        let mapping=if let Some(bytes)=input {
            let descriptor=MappingDescriptor::tight(MappingRole::Frame,ElementType::U8,operation.width,operation.height,4,operation.source_id,request_id)?;
            Some(SealedMemfd::create("pm-remove-display-input",descriptor,bytes)?)
        } else { None };
        let request=Message::RemoveDiagnostics { operation: operation.clone(),input: mapping.as_ref().map(|m| m.descriptor()) };
        let fds=mapping.as_ref().map(|m| m.as_fd()).into_iter().collect::<Vec<_>>();
        let deadline=Instant::now()+LARGE_SIDECAR_DEADLINE;
        self.send_before(request_id,&request,&fds,deadline,"Remove diagnostics").map_err(AttemptError::into_error)?;
        let mut packet=self.recv_before(deadline,"Remove diagnostics").map_err(AttemptError::into_error)?;
        anyhow::ensure!(packet.request_id==request_id,"Remove diagnostic response correlation mismatch");
        match packet.message {
            Message::RemoveDiagnosticsReady { operation: returned,descriptor } if &returned==operation => {
                anyhow::ensure!(descriptor.revision==request_id,"Remove diagnostic mapping correlation mismatch");
                let fd=packet.fds.pop().context("Remove diagnostic response has no sealed mapping")?;
                Ok(ReadOnlyMapping::from_received(fd,descriptor)?)
            }
            Message::Error { code,retryable,detail } => Err(AttemptError::worker(code,retryable,detail).into_error()),
            other => bail!("unexpected Remove diagnostic response: {other:?}"),
        }
    }

    fn remove_request(&mut self, operation: &pm_render_contract::RemoveOperation, scoring: bool) -> Result<Packet> {
        operation.validate()?;
        let active = self.lifecycle.active_snapshot().context("Remove requires an active source")?;
        if (operation.source_id,operation.source_revision) != (active.source_id,active.source_revision) {
            bail!("Remove source identity is stale");
        }
        let request = if scoring { Message::RemoveScores { operation: operation.clone() } }
            else { Message::RemovePatch { operation: operation.clone() } };
        let deadline = Instant::now() + LARGE_SIDECAR_DEADLINE;
        let request_id = next_request_id(&mut self.next_request_id)?;
        self.send_before(request_id,&request,&[],deadline,"Remove evaluation").map_err(AttemptError::into_error)?;
        let packet = self.recv_before(deadline,"Remove evaluation").map_err(AttemptError::into_error)?;
        if packet.request_id != request_id { bail!("Remove response correlation mismatch"); }
        if let Message::Error { code, retryable, ref detail } = packet.message {
            return Err(AttemptError::worker(code,retryable,detail.clone()).into_error());
        }
        Ok(packet)
    }

    pub fn source_rgb_statistics(
        &mut self,
        source_analysis_revision: u64,
        region: pm_render_contract::SourceRgbStatisticsRegion,
    ) -> Result<pm_render_contract::SourceRgbStatistics> {
        self.last_recovery_code = None;
        region.validate()?;
        let active = self
            .lifecycle
            .active_snapshot()
            .context("cannot analyze source RGB without an active source")?;
        if active.source_analysis_revision != source_analysis_revision {
            bail!("source RGB statistics analysis revision is stale");
        }
        let request = Message::GetSourceRgbStatistics {
            source_id: active.source_id,
            source_revision: active.source_revision,
            source_analysis_revision,
            region,
        };
        let deadline = Instant::now() + CACHE_DEADLINE;
        let response = match self.round_trip_once(&request, &[], deadline, "source RGB statistics")
        {
            Ok(message) => message,
            Err(AttemptError::Worker(error)) => return Err(error.into_error()),
            Err(AttemptError::Transport(error)) => {
                self.last_recovery_code = Some(transport_error_code(&error));
                self.record_failure_and_restart_before(deadline)?;
                self.round_trip_once(
                    &request,
                    &[],
                    deadline,
                    "source RGB statistics after automatic restart",
                )
                .map_err(AttemptError::into_error)?
            }
        };
        match response {
            Message::SourceRgbStatistics {
                source_id,
                source_revision,
                source_analysis_revision: returned_analysis,
                statistics,
            } if source_id == active.source_id
                && source_revision == active.source_revision
                && returned_analysis == source_analysis_revision =>
            {
                statistics.validate()?;
                Ok(statistics)
            }
            other => bail!("worker returned the wrong source RGB statistics response: {other:?}"),
        }
    }

    /// Starts one development-only, non-replayable AI tensor transaction.
    pub fn load_bayer(&mut self, source_id:u64,source_revision:u64,width:u32,height:u32,bytes:&[u8],metadata:pm_render_contract::BayerMetadata)->Result<()> {
        let active=self.lifecycle.active_snapshot().context("Bayer requires an active developed original")?;
        anyhow::ensure!(active.source_id==source_id && active.source_revision==source_revision,"Bayer acquisition belongs to a stale source");
        let descriptor=MappingDescriptor::tight(pm_render_contract::MappingRole::Sidecar,pm_render_contract::ElementType::U16,width,height,1,source_id,source_revision)?;
        metadata.validate(descriptor)?;
        let sealed=SealedMemfd::create("pm-bayer-u16",descriptor,bytes)?;
        self.expect_ack_once(&Message::LoadBayer {descriptor,metadata,expected_source_revision:source_revision},&[sealed.as_fd()],Instant::now()+CACHE_DEADLINE,"Bayer load").map_err(AttemptError::into_error)
    }

    pub fn prepare_ai_input(
        &mut self,
        model: TensorModel,
        source_analysis_revision: u64,
        tensor_revision: u64,
        ai_revision: u64,
        auxiliary_revision: u64,
        transform: AiTransform,
    ) -> Result<PreparedAiInput> {
        self.last_recovery_code = None;
        let active = self
            .lifecycle
            .active_snapshot()
            .context("cannot prepare AI input without an active source")?;
        let request_id = next_request_id(&mut self.next_request_id)?;
        let transaction = AiTransaction {
            model,
            request_id,
            source_id: active.source_id,
            source_revision: active.source_revision,
            source_analysis_revision,
            tensor_revision,
            ai_revision,
            auxiliary_revision,
            transform,
        };
        transaction.validate()?;
        let deadline = Instant::now() + CACHE_DEADLINE;
        self.send_before(
            request_id,
            &Message::PrepareAiInput {
                transaction: transaction.clone(),
            },
            &[],
            deadline,
            "AI input prepare",
        )
        .map_err(|error| self.ai_attempt_error("AI input prepare", deadline, error))?;
        let mut packet = self
            .recv_before(deadline, "AI input prepare")
            .map_err(|error| self.ai_attempt_error("AI input prepare", deadline, error))?;
        if packet.request_id != request_id {
            bail!("worker AI prepare response correlation mismatch");
        }
        match packet.message {
            Message::AiInputPrepared {
                transaction: returned,
                descriptor,
            } if returned == transaction => {
                let fd = packet
                    .fds
                    .pop()
                    .context("worker AI prepare omitted its tensor memfd")?;
                anyhow::ensure!(
                    packet.fds.is_empty(),
                    "worker AI prepare included extra memfds"
                );
                let bundle = ReadOnlyTensorBundle::from_received(fd, descriptor)?;
                Ok(PreparedAiInput {
                    transaction,
                    bundle,
                })
            }
            Message::Error { code, detail, .. } => bail!("worker error {code:?}: {detail}"),
            other => bail!("worker returned the wrong AI prepare response: {other:?}"),
        }
    }

    /// Completes one development-only AI transaction. The output bundle is ephemeral and is
    /// deliberately absent from restart replay state.
    pub fn postprocess_ai_output(
        &mut self,
        transaction: AiTransaction,
        output: SealedTensorBundle,
    ) -> Result<HalideAiArtifact> {
        self.last_recovery_code = None;
        transaction.validate_bundle(
            output.descriptor(),
            pm_render_contract::TensorDirection::Output,
        )?;
        let request_id = transaction.request_id;
        let descriptor = output.descriptor().clone();
        let deadline = Instant::now() + CACHE_DEADLINE;
        self.send_before(
            request_id,
            &Message::PostprocessAiOutput {
                transaction: transaction.clone(),
                descriptor,
            },
            &[output.as_fd()],
            deadline,
            "AI output postprocess",
        )
        .map_err(|error| self.ai_attempt_error("AI output postprocess", deadline, error))?;
        let mut packet = self
            .recv_before(deadline, "AI output postprocess")
            .map_err(|error| self.ai_attempt_error("AI output postprocess", deadline, error))?;
        if packet.request_id != request_id {
            bail!("worker AI artifact response correlation mismatch");
        }
        match packet.message {
            Message::AiArtifact { descriptor } if descriptor.transaction == transaction => {
                let fd = packet
                    .fds
                    .pop()
                    .context("worker AI artifact omitted its memfd")?;
                anyhow::ensure!(
                    packet.fds.is_empty(),
                    "worker AI artifact included extra memfds"
                );
                let payload = match &descriptor.payload {
                    AiArtifactPayloadDescriptor::Mapping { mapping } => {
                        HalideAiArtifactPayload::Mapping(ReadOnlyMapping::from_received(
                            fd, *mapping,
                        )?)
                    }
                    AiArtifactPayloadDescriptor::Tensor { bundle } => {
                        HalideAiArtifactPayload::Tensor(ReadOnlyTensorBundle::from_received(
                            fd,
                            bundle.clone(),
                        )?)
                    }
                };
                Ok(HalideAiArtifact {
                    descriptor,
                    payload,
                })
            }
            Message::Error {
                code: ErrorCode::MappingCapacity,
                detail,
                ..
            } => {
                self.maintenance_restart_and_replay_before(deadline)?;
                Err(HalideAiRetryRequired {
                    code: ErrorCode::MappingCapacity,
                    detail: format!(
                        "worker mapping history was exhausted ({detail}); durable state was replayed"
                    ),
                }
                .into())
            }
            Message::Error { code, detail, .. } => bail!("worker error {code:?}: {detail}"),
            other => bail!("worker returned the wrong AI artifact response: {other:?}"),
        }
    }

    pub fn cancel_ai_transaction(
        &mut self,
        transaction: AiTransaction,
        reason: pm_render_contract::AiDiscardReason,
    ) -> Result<()> {
        let request_id = transaction.request_id;
        let deadline = Instant::now() + CACHE_DEADLINE;
        self.send_before(
            request_id,
            &Message::CancelAiTransaction {
                transaction: transaction.clone(),
                reason,
            },
            &[],
            deadline,
            "AI transaction cancel",
        )
        .map_err(|error| self.ai_attempt_error("AI transaction cancel", deadline, error))?;
        let packet = self
            .recv_before(deadline, "AI transaction cancel")
            .map_err(|error| self.ai_attempt_error("AI transaction cancel", deadline, error))?;
        if packet.request_id != request_id {
            bail!("worker AI cancellation response correlation mismatch");
        }
        match packet.message {
            Message::AiTransactionDiscarded {
                transaction: returned,
                reason: returned_reason,
            } if returned == transaction && returned_reason == reason => Ok(()),
            Message::Error { code, detail, .. } => bail!("worker error {code:?}: {detail}"),
            other => bail!("worker returned the wrong AI cancellation response: {other:?}"),
        }
    }

    fn ai_attempt_error(
        &mut self,
        operation: &str,
        deadline: Instant,
        error: AttemptError,
    ) -> anyhow::Error {
        match error {
            AttemptError::Worker(error) => error.into_error(),
            AttemptError::Transport(error) => {
                self.last_recovery_code = Some(transport_error_code(&error));
                self.recover_after_ambiguous_update_before(operation, deadline, error)
            }
        }
    }

    pub fn request_frame(
        &mut self,
        snapshot: RevisionSnapshot,
        extent: RenderExtent,
    ) -> Result<ReadOnlyMapping> {
        self.request_frame_with_policy(
            snapshot,
            RenderRegion::preview(extent),
            RenderPurpose::Preview,
            PREVIEW_DEADLINE,
            "warmed preview",
            None,
        )
    }

    pub fn request_adjusted_frame(
        &mut self,
        snapshot: RevisionSnapshot,
        extent: RenderExtent,
        parameters: RenderParameterBlock,
    ) -> Result<ReadOnlyMapping> {
        self.request_frame_with_policy(
            snapshot,
            RenderRegion::preview(extent),
            RenderPurpose::Preview,
            ADJUSTED_PREVIEW_DEADLINE,
            "warmed adjusted preview",
            Some(parameters),
        )
    }

    pub fn request_export_tile(
        &mut self,
        snapshot: RevisionSnapshot,
        extent: RenderExtent,
    ) -> Result<ReadOnlyMapping> {
        let region = RenderRegion::export_tile(extent, 0, 0, extent.width, extent.height, 0)?;
        self.request_export_region(snapshot, region)
    }

    pub fn request_export_region(
        &mut self,
        snapshot: RevisionSnapshot,
        region: RenderRegion,
    ) -> Result<ReadOnlyMapping> {
        self.request_frame_with_policy(
            snapshot,
            region,
            RenderPurpose::ExportTile,
            EXPORT_TILE_DEADLINE,
            "export tile",
            None,
        )
    }

    pub fn request_adjusted_export_region(
        &mut self,
        snapshot: RevisionSnapshot,
        region: RenderRegion,
        parameters: RenderParameterBlock,
    ) -> Result<ReadOnlyMapping> {
        self.request_frame_with_policy(
            snapshot,
            region,
            RenderPurpose::ExportTile,
            adjusted_export_deadline(region, &parameters),
            "adjusted export tile",
            Some(parameters),
        )
    }

    fn request_frame_with_policy(
        &mut self,
        snapshot: RevisionSnapshot,
        region: RenderRegion,
        purpose: RenderPurpose,
        timeout: Duration,
        operation: &str,
        parameters: Option<RenderParameterBlock>,
    ) -> Result<ReadOnlyMapping> {
        self.last_recovery_code = None;
        snapshot.validate()?;
        region.validate()?;
        if purpose == RenderPurpose::Preview
            && (region != RenderRegion::preview(region.extent) || region.halo != 0)
        {
            bail!("preview renders must use one zero-origin, zero-halo canvas");
        }
        if let Some(parameters) = parameters.as_ref() {
            parameters.validate()?;
            self.validate_parameter_identity(snapshot, parameters)?;
        }
        let timeout = parameters.as_ref().map_or(timeout, |parameters| {
            adjusted_render_deadline(self.backend, region, parameters, timeout)
        });
        self.lifecycle.begin_render(snapshot)?;
        let deadline = Instant::now() + timeout;
        let first_attempt =
            self.request_frame_once(snapshot, region, purpose, deadline, operation, parameters);
        match first_attempt {
            Ok(mapping) => {
                self.record_accepted_parameters(snapshot, parameters.as_ref());
                Ok(mapping)
            }
            Err(AttemptError::Worker(error)) if !error.requires_fault_restart() => {
                self.lifecycle.render_rejected(snapshot)?;
                Err(error.into_error())
            }
            Err(first_failure) => {
                let first_error = match first_failure {
                    AttemptError::Worker(error) => {
                        self.last_recovery_code = Some(error.code);
                        error.into_error()
                    }
                    AttemptError::Transport(error) => {
                        self.last_recovery_code = Some(transport_error_code(&error));
                        error
                    }
                };
                let action = match self.record_failure_and_restart_before(deadline) {
                    Ok(action) => action,
                    Err(recovery_error) => {
                        return Err(first_error).context(format!(
                            "{operation} failed and recovery failed: {recovery_error:#}"
                        ));
                    }
                };
                if action != FailureAction::RestartAndReplay {
                    return Err(first_error).context(format!("{operation} failed terminally"));
                }
                self.lifecycle.resume_render(snapshot)?;
                let retry_operation = format!("{operation} after restart");
                match self.request_frame_once(
                    snapshot,
                    region,
                    purpose,
                    deadline,
                    &retry_operation,
                    parameters,
                ) {
                    Ok(mapping) => {
                        self.record_accepted_parameters(snapshot, parameters.as_ref());
                        Ok(mapping)
                    }
                    Err(AttemptError::Worker(error)) if !error.requires_fault_restart() => {
                        self.lifecycle.render_rejected(snapshot)?;
                        Err(error.into_error())
                    }
                    Err(second_failure) => {
                        let second_error = match second_failure {
                            AttemptError::Worker(error) => {
                                self.last_recovery_code = Some(error.code);
                                error.into_error()
                            }
                            AttemptError::Transport(error) => {
                                self.last_recovery_code = Some(transport_error_code(&error));
                                error
                            }
                        };
                        match self.record_failure_and_restart_before(deadline) {
                            Ok(action) => {
                                debug_assert_eq!(action, FailureAction::BecomeUnavailable);
                                Err(second_error).context(format!(
                                    "{operation} failed again after automatic restart"
                                ))
                            }
                            Err(recovery_error) => Err(second_error).context(format!(
                                "{operation} failed again and terminal recovery failed: {recovery_error:#}"
                            )),
                        }
                    }
                }
            }
        }
    }

    fn validate_parameter_identity(
        &self,
        snapshot: RevisionSnapshot,
        parameters: &RenderParameterBlock,
    ) -> Result<()> {
        if let Some(accepted) = self.accepted_parameters {
            if snapshot.params_revision < accepted.revision {
                bail!("parameter revision is older than the accepted parameter identity");
            }
            if snapshot.params_revision == accepted.revision
                && !parameters.bitwise_eq(&accepted.block)
            {
                bail!("parameter revision is not bound to the previously accepted parameter block");
            }
        }
        Ok(())
    }

    fn record_accepted_parameters(
        &mut self,
        snapshot: RevisionSnapshot,
        parameters: Option<&RenderParameterBlock>,
    ) {
        if let Some(parameters) = parameters {
            self.accepted_parameters = Some(AcceptedParameters {
                revision: snapshot.params_revision,
                block: *parameters,
            });
        }
    }

    pub fn record_failure_and_restart(&mut self) -> Result<FailureAction> {
        self.record_failure_and_restart_before(Instant::now() + CACHE_DEADLINE)
    }

    fn record_failure_and_restart_before(&mut self, deadline: Instant) -> Result<FailureAction> {
        if std::env::var_os("PM_HALIDE_WORKER_LOG").is_some() {
            eprintln!("[pm-engine] worker failed pid={} exit={:?}",self.child.id(),self.child.try_wait());
        }
        let action = self.lifecycle.record_failure();
        if action == FailureAction::RestartAndReplay {
            if let Err(error) = self.restart_and_replay_before(deadline) {
                self.last_recovery_code = Some(transport_error_code(&error));
                let terminal = self.lifecycle.record_failure();
                debug_assert_eq!(terminal, FailureAction::BecomeUnavailable);
                force_terminate_child_before(&mut self.child, deadline);
                return Err(error).context("Halide worker restart/replay failed");
            }
        } else {
            force_terminate_child_before(&mut self.child, deadline);
        }
        Ok(action)
    }

    pub fn explicit_retry(&mut self) -> Result<()> {
        self.lifecycle.explicit_retry()?;
        let deadline = Instant::now() + CACHE_DEADLINE;
        if let Err(error) = self.restart_and_replay_before(deadline) {
            self.last_recovery_code = Some(transport_error_code(&error));
            let terminal = self.lifecycle.record_failure();
            debug_assert_eq!(terminal, FailureAction::BecomeUnavailable);
            force_terminate_child_before(&mut self.child, deadline);
            return Err(error).context("explicit Halide worker retry failed");
        }
        Ok(())
    }

    fn retry_initial_source(
        &mut self,
        mapping: &SealedMemfd,
        descriptor: pm_render_contract::MappingDescriptor,
        encoding: SourceEncoding,
        metadata: SourceMetadata,
        source_analysis_revision: u64,
        deadline: Instant,
    ) -> AttemptResult<()> {
        force_terminate_child_before(&mut self.child, deadline);
        self.verify_pinned_worker()
            .map_err(AttemptError::Transport)?;
        let (socket, child) =
            spawn_transport(&self.worker_path).map_err(AttemptError::Transport)?;
        self.socket = socket;
        self.child = child;
        self.expect_ack_once(
            &Message::LoadSource {
                descriptor,
                encoding,
                metadata,
                source_analysis_revision,
            },
            &[mapping.as_fd()],
            deadline,
            "initial source load after restart",
        )
    }

    fn recover_after_ambiguous_update_before(
        &mut self,
        operation: &str,
        deadline: Instant,
        error: anyhow::Error,
    ) -> anyhow::Error {
        if self.lifecycle.active_snapshot().is_none() {
            return error.context(format!("initial Halide {operation} failed"));
        }
        match self.record_failure_and_restart_before(deadline) {
            Ok(FailureAction::RestartAndReplay) => error.context(format!(
                "Halide {operation} failed; prior state was replayed"
            )),
            Ok(FailureAction::BecomeUnavailable) => error.context(format!(
                "Halide {operation} failed; renderer is unavailable"
            )),
            Err(restart_error) => error.context(format!(
                "Halide {operation} failed and recovery failed: {restart_error:#}"
            )),
        }
    }

    fn maintenance_restart_and_replay_before(&mut self, deadline: Instant) -> Result<()> {
        self.last_recovery_code = Some(ErrorCode::MappingCapacity);
        self.lifecycle.maintenance_restart()?;
        if let Err(first_error) = self.restart_and_replay_before(deadline) {
            return match self.record_failure_and_restart_before(deadline)? {
                FailureAction::RestartAndReplay => Ok(()),
                FailureAction::BecomeUnavailable => Err(first_error)
                    .context("mapping-history maintenance restart failed terminally"),
            };
        }
        Ok(())
    }

    fn restart_and_replay_before(&mut self, deadline: Instant) -> Result<()> {
        let source_contract = self.source_contract;
        let replay = self
            .replay
            .iter()
            .map(|(key, entry)| {
                let descriptor = entry.mapping.descriptor();
                let message = match key {
                    ReplayKey::Source => {
                        let (encoding, metadata, source_analysis_revision) = source_contract
                            .context("source replay is missing its encoding/metadata contract")?;
                        Message::LoadSource {
                            descriptor,
                            encoding,
                            metadata,
                            source_analysis_revision,
                        }
                    }
                    ReplayKey::Sidecar(kind) => Message::LoadSidecar {
                        kind: *kind,
                        source_revision: entry.source_revision,
                        descriptor,
                    },
                };
                Ok((message, entry.mapping.duplicate_fd()?))
            })
            .collect::<Result<Vec<(Message, SharedHandle)>>>()?;

        force_terminate_child_before(&mut self.child, deadline);
        self.verify_pinned_worker()?;
        let (socket, child) = spawn_transport(&self.worker_path)?;
        self.socket = socket;
        self.child = child;
        for (message, fd) in replay {
            self.expect_ack_once(&message, &[as_shared_handle(&fd)], deadline, "restart replay")
                .map_err(AttemptError::into_error)?;
        }
        self.lifecycle.worker_ready()?;
        Ok(())
    }

    fn request_frame_once(
        &mut self,
        snapshot: RevisionSnapshot,
        region: RenderRegion,
        purpose: RenderPurpose,
        deadline: Instant,
        operation: &str,
        parameters: Option<RenderParameterBlock>,
    ) -> AttemptResult<ReadOnlyMapping> {
        let request_id =
            next_request_id(&mut self.next_request_id).map_err(AttemptError::Transport)?;
        let message = parameters.map_or(
            Message::Render {
                snapshot,
                region,
                purpose,
            },
            |parameters| Message::RenderAdjusted {
                snapshot,
                region,
                purpose,
                parameters: Box::new(parameters),
            },
        );
        self.send_before(request_id, &message, &[], deadline, operation)?;
        let packet = self.recv_before(deadline, operation)?;
        validate_frame_response(
            &mut self.lifecycle,
            request_id,
            snapshot,
            region.extent,
            if parameters.is_some_and(|p|p.get(pm_render_contract::render_parameter_index::EXPORT_HDR)==1.0) {ElementType::F32} else {ElementType::U8},
            packet,
        )
    }

    fn expect_ack_once(
        &mut self,
        message: &Message,
        fds: &[SharedHandleRef<'_>],
        deadline: Instant,
        operation: &str,
    ) -> AttemptResult<()> {
        let request_id =
            next_request_id(&mut self.next_request_id).map_err(AttemptError::Transport)?;
        self.send_before(request_id, message, fds, deadline, operation)?;
        let packet = self.recv_before(deadline, operation)?;
        if packet.request_id != request_id {
            return Err(AttemptError::Transport(anyhow!(
                "worker ACK request mismatch: expected {request_id}, received {}",
                packet.request_id
            )));
        }
        match packet.message {
            Message::Ack { acked_request_id } if acked_request_id == request_id => Ok(()),
            Message::Error {
                code,
                retryable,
                detail,
            } => Err(AttemptError::worker(code, retryable, detail)),
            other => Err(AttemptError::Transport(anyhow!(
                "worker returned the wrong ACK response: {other:?}"
            ))),
        }
    }

    fn round_trip_once(
        &mut self,
        message: &Message,
        fds: &[SharedHandleRef<'_>],
        deadline: Instant,
        operation: &str,
    ) -> AttemptResult<Message> {
        let request_id =
            next_request_id(&mut self.next_request_id).map_err(AttemptError::Transport)?;
        self.send_before(request_id, message, fds, deadline, operation)?;
        let packet = self.recv_before(deadline, operation)?;
        if packet.request_id != request_id {
            return Err(AttemptError::Transport(anyhow!(
                "worker response request mismatch: expected {request_id}, received {}",
                packet.request_id
            )));
        }
        match packet.message {
            Message::Error {
                code,
                retryable,
                detail,
            } => Err(AttemptError::worker(code, retryable, detail)),
            message => Ok(message),
        }
    }

    fn send_before(
        &self,
        request_id: u64,
        message: &Message,
        fds: &[SharedHandleRef<'_>],
        deadline: Instant,
        operation: &str,
    ) -> AttemptResult<()> {
        self.prepare_socket(deadline, operation)?;
        self.socket
            .send(request_id, message, fds)
            .map_err(|error| AttemptError::Transport(protocol_transport_error(operation, error)))
    }

    fn recv_before(&self, deadline: Instant, operation: &str) -> AttemptResult<Packet> {
        self.prepare_socket(deadline, operation)?;
        self.socket
            .recv()
            .map_err(|error| AttemptError::Transport(protocol_transport_error(operation, error)))
    }

    fn prepare_socket(&self, deadline: Instant, operation: &str) -> AttemptResult<()> {
        let remaining = deadline
            .checked_duration_since(Instant::now())
            .filter(|remaining| !remaining.is_zero())
            .ok_or_else(|| {
                AttemptError::Transport(
                    ProtocolError::Deadline {
                        operation: operation.into(),
                    }
                    .into(),
                )
            })?;
        // Floor to microseconds so the Linux timeval never rounds up to tv_usec=1_000_000.
        let timeout_micros = u64::try_from(remaining.as_micros())
            .unwrap_or(u64::MAX)
            .max(1);
        let socket_timeout = Duration::from_micros(timeout_micros);
        self.socket.set_timeout(socket_timeout).map_err(|error| {
            AttemptError::Transport(anyhow!(
                "failed to configure {operation} socket deadline ({remaining:?} remaining): {error}"
            ))
        })
    }

    fn shutdown_gracefully(&mut self) -> ShutdownOutcome {
        let deadline = Instant::now() + SHUTDOWN_DEADLINE;
        let result = self.expect_ack_once(&Message::Shutdown, &[], deadline, "graceful shutdown");
        if result.is_ok() && wait_for_child_until(&mut self.child, deadline) {
            return ShutdownOutcome::Graceful;
        }
        force_terminate_child_before(&mut self.child, deadline);
        ShutdownOutcome::Forced
    }
}

impl Drop for HalideClient {
    fn drop(&mut self) {
        if !self.closed {
            let _ = self.shutdown_gracefully();
        }
    }
}

fn validate_frame_response(
    lifecycle: &mut Lifecycle,
    request_id: u64,
    snapshot: RevisionSnapshot,
    extent: RenderExtent,
    element_type:ElementType,
    mut packet: Packet,
) -> AttemptResult<ReadOnlyMapping> {
    if packet.request_id != request_id {
        return Err(AttemptError::Transport(anyhow!(
            "worker frame request mismatch: expected {request_id}, received {}",
            packet.request_id
        )));
    }
    match packet.message {
        Message::Frame {
            snapshot: returned,
            descriptor,
        } => {
            if returned != snapshot
                || descriptor.element_type!=element_type
                || descriptor.width != extent.width
                || descriptor.height != extent.height
            {
                return Err(AttemptError::Transport(anyhow!(
                    "worker returned a stale or wrong-sized frame"
                )));
            }
            let fd = packet.fds.pop().ok_or_else(|| {
                AttemptError::Transport(anyhow!("worker frame omitted its memfd"))
            })?;
            if !packet.fds.is_empty() {
                return Err(AttemptError::Transport(anyhow!(
                    "worker frame included extra memfds"
                )));
            }
            let mapping = ReadOnlyMapping::from_received(fd, descriptor)
                .map_err(|error| AttemptError::Transport(error.into()))?;
            if !lifecycle.accepts_frame(returned) {
                return Err(AttemptError::Transport(anyhow!(
                    "worker frame no longer matches the latest generation"
                )));
            }
            Ok(mapping)
        }
        Message::Error {
            code,
            retryable,
            detail,
        } => Err(AttemptError::worker(code, retryable, detail)),
        other => Err(AttemptError::Transport(anyhow!(
            "worker returned the wrong frame response: {other:?}"
        ))),
    }
}

fn transport_error_code(error: &anyhow::Error) -> ErrorCode {
    for cause in error.chain() {
        if let Some(protocol) = cause.downcast_ref::<ProtocolError>() {
            if protocol.is_timeout() {
                return ErrorCode::Deadline;
            }
            if matches!(
                protocol,
                ProtocolError::DescriptorCount { .. }
                    | ProtocolError::InvalidPacket(_)
                    | ProtocolError::SchemaMismatch { .. }
            ) {
                return ErrorCode::BadMessage;
            }
        }
    }
    ErrorCode::RendererUnavailable
}

fn protocol_transport_error(operation: &str, error: ProtocolError) -> anyhow::Error {
    if error.is_timeout() {
        ProtocolError::Deadline {
            operation: operation.into(),
        }
        .into()
    } else {
        anyhow!("Halide {operation} transport failure: {error}")
    }
}

#[cfg(target_os = "linux")]
fn spawn_transport(worker_path: &Path) -> Result<(ProtocolSocket, Child)> {
    if !worker_path.is_file() {
        bail!("Halide worker binary is missing: {}", worker_path.display());
    }
    let (parent_socket, child_socket) = ProtocolSocket::pair()?;
    let child_fd = child_socket.into_owned_fd();
    let raw_child_fd = child_fd.as_raw_fd();
    let mut command = Command::new(worker_path);
    command
        .arg("serve")
        .arg("--fd")
        .arg(CHILD_PROTOCOL_FD.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(if std::env::var_os("PM_HALIDE_WORKER_LOG").is_some() {
            Stdio::inherit()
        } else {
            Stdio::null()
        })
        .process_group(0);
    unsafe {
        command.pre_exec(move || {
            if libc::dup2(raw_child_fd, CHILD_PROTOCOL_FD) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::fcntl(CHILD_PROTOCOL_FD, libc::F_SETFD, 0) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let child = command.spawn().context("failed to spawn Halide worker")?;
    drop(child_fd);
    Ok((parent_socket, child))
}

#[cfg(not(target_os = "linux"))]
fn spawn_transport(worker_path: &Path) -> Result<(ProtocolSocket, Child)> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SESSION_SEQ: AtomicU64 = AtomicU64::new(1);

    if !worker_path.is_file() {
        bail!("Halide worker binary is missing: {}", worker_path.display());
    }
    let listener = std::net::TcpListener::bind("127.0.0.1:0")
        .context("bind loopback listener for Halide worker")?;
    let addr = listener.local_addr()?;
    listener.set_nonblocking(true)?;

    let seq = SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let mut hasher = Sha256::new();
    hasher.update(std::process::id().to_le_bytes());
    hasher.update(seq.to_le_bytes());
    hasher.update(nanos.to_le_bytes());
    let digest = hasher.finalize();
    let token: String = digest.iter().take(16).map(|b| format!("{b:02x}")).collect();
    let shm_dir = pm_render_contract::shm_dir()?;

    let mut command = Command::new(worker_path);
    command
        .arg("serve")
        .arg("--addr")
        .arg(addr.to_string())
        .env("PM_PROTOCOL_TOKEN", &token)
        .env("PM_SHM_DIR", &shm_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(if std::env::var_os("PM_HALIDE_WORKER_LOG").is_some() {
            Stdio::inherit()
        } else {
            Stdio::null()
        });
    let mut child = command.spawn().context("failed to spawn Halide worker")?;

    let deadline = Instant::now() + STARTUP_DEADLINE;
    let stream = loop {
        match listener.accept() {
            Ok((stream, _)) => break stream,
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                if let Some(status) = child.try_wait()? {
                    bail!("Halide worker exited before connecting: {status}");
                }
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    bail!("Halide worker failed to connect within startup deadline");
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(error) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(error).context("accept Halide worker connection");
            }
        }
    };
    stream.set_nonblocking(false)?;
    stream.set_read_timeout(Some(STARTUP_DEADLINE))?;
    let mut received_token = [0u8; 32];
    (&stream)
        .read_exact(&mut received_token)
        .context("read Halide worker auth token")?;
    if received_token.as_slice() != token.as_bytes() {
        let _ = child.kill();
        let _ = child.wait();
        bail!("Halide worker presented invalid session token");
    }
    Ok((ProtocolSocket::from_tcp_stream(stream), child))
}

fn next_request_id(next: &mut u64) -> Result<u64> {
    let request_id = *next;
    *next = next.checked_add(1).context("request ID overflow")?;
    if request_id == 0 {
        bail!("request ID wrapped to zero");
    }
    Ok(request_id)
}

fn wait_for_child_until(child: &mut Child, deadline: Instant) -> bool {
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return true,
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(5));
            }
            _ => return false,
        }
    }
}

fn force_terminate_child_before(child: &mut Child, deadline: Instant) {
    #[cfg(target_os = "linux")]
    {
        let pid = child.id() as libc::pid_t;
        unsafe {
            libc::kill(-pid, libc::SIGKILL);
        }
        let reap_deadline = (Instant::now() + FORCE_REAP_GRACE).min(deadline);
        if wait_for_child_until(child, reap_deadline) {
            return;
        }
        std::thread::spawn(move || unsafe {
            let mut status = 0;
            let _ = libc::waitpid(pid, &mut status, 0);
        });
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = child.kill();
        let reap_deadline = (Instant::now() + FORCE_REAP_GRACE).min(deadline);
        let _ = wait_for_child_until(child, reap_deadline);
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use pm_render_contract::{ElementType, MappingDescriptor, MappingRole};
    use std::os::unix::process::CommandExt;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(1);

    fn test_temp_root() -> PathBuf {
        let root = std::env::var_os("PM_BUILD_TMP")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        std::fs::create_dir_all(&root).expect("create client-test temp root");
        root
    }

    fn snapshot(generation: u64) -> RevisionSnapshot {
        RevisionSnapshot {
            source_id: 9,
            source_revision: 1,
            source_analysis_revision: 1,
            ai_revision: 0,
            geometry_revision: 0,
            curve_revision: 0,
            sidecars: Default::default(),
            schema_revision: 1,
            aot_revision: 1,
            params_revision: generation,
            generation,
        }
    }

    #[test]
    fn worker_spawn_errors_do_not_expose_internal_execution_paths() {
        use std::os::unix::fs::PermissionsExt;

        let root = test_temp_root().join(format!(
            "pixelmaster-worker-spawn-error-{}-{}",
            std::process::id(),
            TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&root).unwrap();
        let worker = root.join("invalid-worker");
        std::fs::write(&worker, b"#!/definitely/missing/pixelmaster-interpreter\n").unwrap();
        std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o700)).unwrap();
        let error = spawn_transport(&worker).unwrap_err();
        let rendered = format!("{error:#}");
        assert!(rendered.contains("failed to spawn Halide worker"));
        assert!(!rendered.contains(worker.to_string_lossy().as_ref()));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn forced_termination_kills_and_reaps_the_worker_process_group() {
        let root = test_temp_root().join(format!(
            "pixelmaster-worker-group-{}-{}",
            std::process::id(),
            TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&root).unwrap();
        let descendant_pid_file = root.join("descendant-pid");
        let script = format!(
            "sleep 30 & printf '%s' $! > '{}'; wait",
            descendant_pid_file.display()
        );
        let mut command = Command::new("/bin/sh");
        command
            .arg("-c")
            .arg(script)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .process_group(0);
        let mut child = command.spawn().unwrap();
        for _ in 0..100 {
            if descendant_pid_file.is_file() {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        let descendant: libc::pid_t = std::fs::read_to_string(&descendant_pid_file)
            .unwrap()
            .parse()
            .unwrap();
        force_terminate_child_before(&mut child, Instant::now() + Duration::from_secs(1));
        assert!(child.try_wait().unwrap().is_some());
        for _ in 0..100 {
            if unsafe { libc::kill(descendant, 0) } < 0 {
                break;
            }
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(unsafe { libc::kill(descendant, 0) }, -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ESRCH)
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn only_explicit_retryable_renderer_failures_use_fault_restart() {
        for code in [ErrorCode::Deadline, ErrorCode::RendererUnavailable] {
            assert!(WorkerAttemptError {
                code,
                retryable: true,
                detail: String::new(),
            }
            .requires_fault_restart());
        }
        for (code, retryable) in [
            (ErrorCode::RendererUnavailable, false),
            (ErrorCode::MappingCapacity, true),
            (ErrorCode::BadDescriptor, true),
            (ErrorCode::StaleRevision, true),
        ] {
            assert!(!WorkerAttemptError {
                code,
                retryable,
                detail: String::new(),
            }
            .requires_fault_restart());
        }
    }

    #[test]
    fn full_canvas_portraiture_preparation_has_a_bounded_export_budget() {
        use pm_render_contract::render_parameter_index as index;
        let extent = RenderExtent::preview(1024, 1024).unwrap();
        let first = RenderRegion::export_tile(extent, 0, 0, 4688, 7028, 0).unwrap();
        let later = RenderRegion::export_tile(extent, 1024, 1024, 4688, 7028, 0).unwrap();
        let whole = RenderRegion::preview(extent);
        let mut parameters = RenderParameterBlock::default();
        assert_eq!(adjusted_export_deadline(first, &parameters), Duration::from_secs(5));
        parameters.set(index::SKIN_SMOOTH, 85.0);
        assert_eq!(adjusted_export_deadline(first, &parameters), Duration::from_secs(30));
        assert_eq!(adjusted_export_deadline(later, &parameters), Duration::from_secs(30));
        assert_eq!(adjusted_export_deadline(whole, &parameters), Duration::from_secs(5));
        parameters.set(index::SKIN_SMOOTH, 0.0);
        parameters.set(index::NEUTRAL_GRAY_STEREOSCOPIC, 70.0);
        assert_eq!(adjusted_export_deadline(later, &parameters), Duration::from_secs(30));
        assert_eq!(PREVIEW_DEADLINE, Duration::from_millis(250));
        assert_eq!(CACHE_DEADLINE, Duration::from_secs(2));
    }

    #[test]
    fn only_authenticated_opencl_portraiture_gets_the_device_compile_budget() {
        use pm_render_contract::render_parameter_index as index;
        let extent = RenderExtent::preview(128, 96).unwrap();
        let first = RenderRegion::export_tile(extent, 0, 0, 4688, 7028, 0).unwrap();
        let later = RenderRegion::export_tile(extent, 128, 96, 4688, 7028, 0).unwrap();
        let whole = RenderRegion::preview(extent);
        for (region, ordinary) in [
            (first, EXPORT_TILE_DEADLINE),
            (later, EXPORT_TILE_DEADLINE),
            (whole, EXPORT_TILE_DEADLINE),
            (whole, ADJUSTED_PREVIEW_DEADLINE),
        ] {
            for feature in [index::SKIN_SMOOTH, index::NEUTRAL_GRAY_STEREOSCOPIC] {
                for value in [0.0, 0.00001, -0.00001, 85.0, -70.0] {
                    let mut parameters = RenderParameterBlock::default();
                    parameters.set(feature, value);
                    // HDR/output format and exposure do not select the compile budget.
                    parameters.set(index::HDR_ENABLED, 1.0);
                    parameters.set(index::EXPORT_HDR, 1.0);
                    parameters.set(index::EXPOSURE, 2.0);
                    for backend in [None, Some(HalideBackend::Cpu), Some(HalideBackend::Cuda), Some(HalideBackend::Opencl)] {
                        let budget = adjusted_render_deadline(backend, region, &parameters, ordinary);
                        let expected = if backend == Some(HalideBackend::Opencl) && value.abs() > 0.00001 {
                            Duration::from_secs(120)
                        } else {
                            ordinary
                        };
                        assert_eq!(budget, expected);
                        assert!(budget <= Duration::from_secs(120));
                    }
                }
            }
        }
        let mut parameters = RenderParameterBlock::default();
        parameters.set(index::SKIN_SMOOTH, 85.0);
        for (width, height) in [(49, 96), (128, 49), (49, 49), (50, 50)] {
            let region = RenderRegion::preview(RenderExtent::preview(width, height).unwrap());
            assert_eq!(
                adjusted_render_deadline(Some(HalideBackend::Opencl), region, &parameters, ADJUSTED_PREVIEW_DEADLINE),
                Duration::from_secs(if width > 49 && height > 49 { 120 } else { 30 }),
            );
        }
        assert_eq!(PREVIEW_DEADLINE, Duration::from_millis(250));
        assert_eq!(CACHE_DEADLINE, Duration::from_secs(2));
    }

    #[test]
    fn ai_worker_round_trips_use_the_two_second_cache_deadline() {
        assert_eq!(CACHE_DEADLINE, Duration::from_secs(2));
    }

    #[test]
    fn frame_response_maps_exact_generation_and_rejects_stale_response() {
        let mut lifecycle = Lifecycle::default();
        lifecycle.open_source(snapshot(1)).unwrap();
        lifecycle.worker_ready().unwrap();
        lifecycle.begin_render(snapshot(2)).unwrap();
        let descriptor =
            MappingDescriptor::tight(MappingRole::Frame, ElementType::U8, 1, 1, 4, 9, 2).unwrap();
        let frame = SealedMemfd::create("pm-client-frame", descriptor, &[1, 2, 3, 255]).unwrap();
        let packet = Packet {
            request_id: 7,
            message: Message::Frame {
                snapshot: snapshot(2),
                descriptor,
            },
            fds: vec![frame.into_fd()],
        };
        let mapped = validate_frame_response(
            &mut lifecycle,
            7,
            snapshot(2),
            RenderExtent::preview(1, 1).unwrap(),
            ElementType::U8,
            packet,
        )
        .map_err(AttemptError::into_error)
        .unwrap();
        assert_eq!(mapped.as_slice(), &[1, 2, 3, 255]);
        assert_eq!(lifecycle.state(), RendererState::Ready);

        lifecycle.begin_render(snapshot(3)).unwrap();
        let stale_descriptor = MappingDescriptor {
            revision: 2,
            ..descriptor
        };
        let stale = SealedMemfd::create("pm-client-stale-frame", stale_descriptor, &[4, 5, 6, 255])
            .unwrap();
        let stale_packet = Packet {
            request_id: 8,
            message: Message::Frame {
                snapshot: snapshot(2),
                descriptor: stale_descriptor,
            },
            fds: vec![stale.into_fd()],
        };
        assert!(validate_frame_response(
            &mut lifecycle,
            8,
            snapshot(3),
            RenderExtent::preview(1, 1).unwrap(),
            ElementType::U8,
            stale_packet,
        )
        .is_err());
        assert_eq!(lifecycle.state(), RendererState::Rendering);
    }
}
