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
    if matches!(backend, Some(HalideBackend::Opencl | HalideBackend::Metal))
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

}

mod render;
mod transport;
use transport::*;

#[cfg(all(test, target_os = "linux"))]
mod tests;
