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
    RevisionDomain, RevisionSnapshot, SealedMemfd, SharedHandle, SidecarKind,
    TensorBundleDescriptor, TensorModel, WireWorkerState, AOT_PIPELINE_REVISION,
    RENDER_SCHEMA_REVISION,
};
#[cfg(feature = "halide-aot")]
use pm_render_contract::{
    SealedTensorBundle, SharedHandleRef, TensorDirection,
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


mod ai;
mod dispatch;
#[cfg(test)]
mod tests;

pub use dispatch::{serve, serve_with_mapping_capacity, serve_with_test_configuration};
