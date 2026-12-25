use super::artifact::*;
#[path = "cache/media.rs"]
mod media;
use crate::{CancellationToken, OperationStamp};
use pm_render_contract::gpu_budget::GpuPriority;
pub use media::*;
use std::{
    collections::HashMap,
    marker::PhantomData,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Condvar, Mutex, Weak,
    },
    time::{Duration, Instant},
};

#[derive(Clone)]
enum CancellationSource {
    Request {
        token: CancellationToken,
        stamp: OperationStamp,
        interest: Option<(CancellationToken, OperationStamp)>,
        priority: GpuPriority,
    },
    Production(ProductionContext),
}

#[derive(Clone)]
pub struct RequestCancellation {
    source: CancellationSource,
}
impl RequestCancellation {
    pub fn new(token: CancellationToken, stamp: OperationStamp) -> Self {
        Self {
            source: CancellationSource::Request {
                token,
                stamp,
                interest: None,
                priority: GpuPriority::Foreground,
            },
        }
    }
    pub(crate) fn subscriber(
        mut self,
        interest: Option<(CancellationToken, OperationStamp)>,
        priority: GpuPriority,
    ) -> Self {
        if let CancellationSource::Request {
            interest: slot,
            priority: prio,
            ..
        } = &mut self.source
        {
            *slot = interest;
            *prio = priority;
        }
        self
    }
    /// Subscribe an upstream flight to a parent flight's shared consumer set.
    /// Caller must never form a cycle between flights.
    pub(crate) fn from_production(production: ProductionContext) -> Self {
        Self {
            source: CancellationSource::Production(production),
        }
    }
    pub fn capture(token: &CancellationToken) -> Self {
        Self::new(token.clone(), token.capture())
    }
    pub fn check(&self) -> Result<(), MaterialError> {
        match &self.source {
            CancellationSource::Request {
                token,
                stamp,
                interest,
                ..
            } => {
                if let Some((token, stamp)) = interest {
                    token
                        .check_stamp(stamp)
                        .map_err(|_| MaterialError::Cancelled)?;
                }
                token
                    .check_stamp(stamp)
                    .map_err(|_| MaterialError::Cancelled)
            }
            CancellationSource::Production(production) => production.check_cancelled(),
        }
    }
    fn active_scheduling(&self, joined: Instant) -> Option<(GpuPriority, Instant, Option<Instant>)> {
        match &self.source {
            CancellationSource::Request { priority, .. } => {
                self.check().ok()?;
                let export_since = (*priority == GpuPriority::ExportActive).then_some(joined);
                Some((*priority, joined, export_since))
            }
            CancellationSource::Production(production) => {
                let (priority, since, export_since) = production.scheduling_interest();
                Some((priority, since?, export_since))
            }
        }
    }
    fn is_nested_production(&self) -> bool {
        matches!(self.source, CancellationSource::Production(_))
    }
    fn trace_priority(&self) -> GpuPriority {
        match &self.source {
            CancellationSource::Request { priority, .. } => *priority,
            CancellationSource::Production(production) => production.priority(),
        }
    }
}

/// Owner-close cancellation that never takes the Session lock or retains cache allocations.
#[derive(Clone)]
pub struct ModelWorkCancellation(Arc<Mutex<Weak<CacheManager>>>);
impl ModelWorkCancellation {
    pub(crate) fn new(cache: &Arc<CacheManager>) -> Self {
        Self(Arc::new(Mutex::new(Arc::downgrade(cache))))
    }
    pub(crate) fn bind(&self, cache: &Arc<CacheManager>) {
        *self.0.lock().unwrap_or_else(|p| p.into_inner()) = Arc::downgrade(cache);
    }
    pub fn cancel(&self) {
        let cache = self.0.lock().unwrap_or_else(|p| p.into_inner()).upgrade();
        if let Some(cache) = cache {
            cache.cancel_model_productions();
        }
    }
}

struct Resident {
    descriptor: ArtifactDescriptor,
    value: HostMaterial,
    accounting: Option<Arc<AtomicU64>>,
}
impl Drop for Resident {
    fn drop(&mut self) {
        if let Some(accounting) = &self.accounting {
            accounting.fetch_sub(self.descriptor.resident_bytes, Ordering::AcqRel);
        }
    }
}
/// Clones pin a single immutable allocation; views never charge the same allocation again.
pub struct MaterialLease<T: CacheMaterial> {
    resident: Arc<Resident>,
    typed: PhantomData<T>,
}
impl<T: CacheMaterial> Clone for MaterialLease<T> {
    fn clone(&self) -> Self {
        Self {
            resident: self.resident.clone(),
            typed: PhantomData,
        }
    }
}
impl<T: CacheMaterial> MaterialLease<T> {
    pub fn descriptor(&self) -> &ArtifactDescriptor {
        &self.resident.descriptor
    }
    pub fn material(&self) -> &T {
        T::from_host(&self.resident.value).expect("validated typed lease")
    }
    pub(crate) fn is_borrowed(&self) -> bool {
        self.resident.accounting.is_none()
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
pub enum CacheAccess {
    #[serde(rename = "hit")]
    Hit,
    #[serde(rename = "miss")]
    Produced,
    #[serde(rename = "pending")]
    Shared,
    /// Validated external working material; neither retained nor charged by this cache.
    #[serde(rename = "borrowed")]
    Borrowed,
}
#[derive(Default)]
pub struct CacheObservation {
    accesses: Mutex<Vec<CacheAccess>>,
    materials: Mutex<super::StageMaterialTrace>,
}
impl CacheObservation {
    pub(crate) fn begin(&self, request: &ArtifactRequest, access: Option<CacheAccess>) -> usize {
        self.record_native(super::MaterialLookup {
            request: super::LookupRequest::Artifact(request.clone()), access, output: None,
        })
    }
    pub(crate) fn bound<T: CacheMaterial>(&self, index: usize, lease: &MaterialLease<T>) {
        let identity = super::MaterialIdentity::Artifact(lease.descriptor().clone());
        let mut trace = self.materials.lock().unwrap_or_else(|p| p.into_inner());
        trace.lookups[index].output = Some(identity.clone());
        trace.outputs.push(identity);
    }
    pub(crate) fn input<T: CacheMaterial>(&self, lease: &MaterialLease<T>) {
        self.materials.lock().unwrap_or_else(|p| p.into_inner()).inputs
            .push(super::MaterialIdentity::Artifact(lease.descriptor().clone()));
    }
    pub(crate) fn output<T: CacheMaterial>(&self, lease: &MaterialLease<T>) {
        self.materials.lock().unwrap_or_else(|p| p.into_inner()).outputs
            .push(super::MaterialIdentity::Artifact(lease.descriptor().clone()));
    }
    pub(crate) fn take_materials(&self) -> super::StageMaterialTrace {
        std::mem::take(&mut *self.materials.lock().unwrap_or_else(|p| p.into_inner()))
    }
    pub(crate) fn restore(&self, trace: super::StageMaterialTrace) {
        *self.materials.lock().unwrap_or_else(|p| p.into_inner()) = trace;
    }
    pub(crate) fn input_identity(&self, identity: super::MaterialIdentity) {
        self.materials.lock().unwrap_or_else(|p| p.into_inner()).inputs.push(identity);
    }
    pub(crate) fn output_identity(&self, identity: super::MaterialIdentity) {
        let mut trace = self.materials.lock().unwrap_or_else(|p| p.into_inner());
        if !trace.outputs.contains(&identity) { trace.outputs.push(identity); }
    }
    pub(crate) fn bind_native(&self, index: usize, output: super::MaterialIdentity) {
        let mut trace = self.materials.lock().unwrap_or_else(|p| p.into_inner());
        trace.lookups[index].output = Some(output.clone());
        trace.outputs.push(output);
    }
    pub(crate) fn record_native(&self, lookup: super::MaterialLookup) -> usize {
        if let Some(access) = lookup.access { self.record(access); }
        let mut trace = self.materials.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(output) = &lookup.output { trace.outputs.push(output.clone()); }
        let index = trace.lookups.len();
        trace.lookups.push(lookup);
        index
    }
    pub(crate) fn record(&self, access: CacheAccess) {
        self.accesses
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(access);
    }
    pub(crate) fn take(&self) -> Vec<CacheAccess> {
        std::mem::take(&mut *self.accesses.lock().unwrap_or_else(|p| p.into_inner()))
    }
}
pub struct AcquiredMaterial<T: CacheMaterial> {
    pub lease: MaterialLease<T>,
    pub access: CacheAccess,
}

struct Flight {
    contract: MaterialContract,
    resource_cancelled: AtomicBool,
    transient: AtomicBool,
    result: Mutex<Option<Result<Arc<Resident>, MaterialError>>>,
    changed: Condvar,
    consumers: Mutex<Vec<(u64, RequestCancellation, Instant)>>,
    next_consumer: AtomicU64,
}
impl Flight {
    fn new(contract: MaterialContract) -> Self {
        Self {
            contract,
            resource_cancelled: AtomicBool::new(false),
            transient: AtomicBool::new(false),
            result: Mutex::new(None),
            changed: Condvar::new(),
            consumers: Mutex::new(Vec::new()),
            next_consumer: AtomicU64::new(0),
        }
    }
    fn join(self: &Arc<Self>, cancel: &RequestCancellation) -> Option<Interest> {
        let mut consumers = self.consumers.lock().unwrap_or_else(|p| p.into_inner());
        if self.resource_cancelled.load(Ordering::Acquire) {
            return None;
        }
        let id = self.next_consumer.fetch_add(1, Ordering::Relaxed);
        consumers.push((id, cancel.clone(), Instant::now()));
        Some(Interest {
            flight: self.clone(),
            id,
        })
    }
}
struct Interest {
    flight: Arc<Flight>,
    id: u64,
}
impl Drop for Interest {
    fn drop(&mut self) {
        self.flight
            .consumers
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .retain(|(id, ..)| *id != self.id);
    }
}
/// Providers check shared interest, not the initiating request's cancellation token.
/// A cancelled initiating request cannot abort a load still needed by another consumer.
#[derive(Clone)]
pub struct ProductionContext {
    flight: Arc<Flight>,
}
impl ProductionContext {
    /// The result can serve current subscribers, but not a future request for the preferred EP.
    pub(crate) fn prevent_reuse(&self) {
        self.flight.transient.store(true, Ordering::Release);
    }

    pub(crate) fn priority(&self) -> GpuPriority {
        self.scheduling_interest().0
    }

    /// A foreground join neither inherits nor resets an export's wait.
    pub(crate) fn scheduling_interest(&self) -> (GpuPriority, Option<Instant>, Option<Instant>) {
        if self.flight.resource_cancelled.load(Ordering::Acquire) {
            return (GpuPriority::Speculative, None, None);
        }
        let consumers = self.flight.consumers.lock().unwrap_or_else(|p| p.into_inner());
        let mut priority = GpuPriority::Speculative;
        let mut since = None;
        let mut export_since = None;
        for (_, request, joined) in consumers.iter() {
            if let Some((req_priority, req_since, req_export_since)) =
                request.active_scheduling(*joined)
            {
                if since.is_none() || req_priority < priority {
                    priority = req_priority;
                    since = Some(req_since);
                }
                if let Some(exp) = req_export_since {
                    export_since = Some(export_since.map_or(exp, |cur: Instant| cur.min(exp)));
                }
            }
        }
        (priority, since, export_since)
    }
    /// A started raw-model job belongs to the cache, not one UI consumer.
    pub(crate) fn check_model_production(&self) -> Result<(), MaterialError> {
        if self.flight.resource_cancelled.load(Ordering::Acquire) {
            Err(MaterialError::Cancelled)
        } else {
            Ok(())
        }
    }

    pub fn check_cancelled(&self) -> Result<(), MaterialError> {
        if self.flight.resource_cancelled.load(Ordering::Acquire) {
            return Err(MaterialError::Cancelled);
        }
        let consumers = self.flight.consumers.lock().unwrap_or_else(|p| p.into_inner());
        if consumers.iter().any(|(_, c, _)| c.check().is_ok()) {
            Ok(())
        } else {
            // Seal the flight before releasing the same lock used by join().
            self.flight.resource_cancelled.store(true, Ordering::Release);
            Err(MaterialError::Cancelled)
        }
    }
}

enum Entry {
    Loading(Arc<Flight>),
    Ready { value: Arc<Resident>, touched: u64 },
}
#[derive(Default)]
struct CacheState {
    entries: HashMap<ArtifactKey, Entry>,
    clock: u64,
}

/// Host single-flight and typed access to the existing GPU graph and disk owners.
/// Representations retain their native leases and original accounting; no mirrored cache.
pub struct CacheManager {
    media: media::MediaState,
    closed: AtomicBool,
    state: Mutex<CacheState>,
    pending_changed: Condvar,
    resident_bytes: Arc<AtomicU64>,
    host_budget: u64,
    max_pending: usize,
    wait_for_pending_slot: bool,
    allow_unretained_on_pressure: bool,
}
impl CacheManager {
    pub fn new(host_budget: u64, max_pending: usize) -> Self {
        Self {
            media: media::MediaState::default(),
            closed: AtomicBool::new(false),
            state: Mutex::new(CacheState::default()),
            pending_changed: Condvar::new(),
            resident_bytes: Arc::new(AtomicU64::new(0)),
            host_budget,
            max_pending,
            wait_for_pending_slot: false,
            allow_unretained_on_pressure: false,
        }
    }
    /// Wait for an active flight to finish instead of failing immediately with `QuotaBlocked`,
    /// and deliver freshly produced materials unretained when pinned entries fill `host_budget`.
    pub(crate) fn with_backpressure_throttling(mut self) -> Self {
        self.wait_for_pending_slot = true;
        self.allow_unretained_on_pressure = true;
        self
    }
    pub fn for_ram_budgets(budgets: pm_cache::RamLruBudgets) -> Self {
        let max_pending = if pm_ai::session::pm_ai_cpu_enabled() {
            4
        } else {
            8
        };
        Self::new(
            budgets
                .decode_lru_bytes
                .saturating_add(budgets.semantic_lru_bytes),
            max_pending,
        )
        .with_backpressure_throttling()
    }
    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes.load(Ordering::Acquire)
    }
    pub fn close(&self) {
        self.closed.store(true, Ordering::Release);
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        for entry in state.entries.values() {
            if let Entry::Loading(flight) = entry {
                flight.resource_cancelled.store(true, Ordering::Release);
                flight.changed.notify_all();
            }
        }
        state.entries.clear();
        self.pending_changed.notify_all();
    }
    fn check_open(&self) -> Result<(), MaterialError> {
        if self.closed.load(Ordering::Acquire) {
            Err(MaterialError::Unavailable("cache owner closed".into()))
        } else {
            Ok(())
        }
    }
    pub(crate) fn cancel_model_productions(&self) {
        let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        for entry in state.entries.values() {
            if let Entry::Loading(flight) = entry {
                if flight.contract.kind == MaterialKind::ModelOutput {
                    flight.resource_cancelled.store(true, Ordering::Release);
                }
            }
        }
    }
    /// A cheap negative filter. Delivery still requires the complete artifact key and contract.
    pub(crate) fn has_ready_analysis(&self, source_id: ContentDigest) -> bool {
        self.state.lock().unwrap_or_else(|p| p.into_inner()).entries.values().any(|entry| {
            matches!(entry, Entry::Ready { value, .. }
                if value.descriptor.contract.kind == MaterialKind::CombinedAnalysis
                    && value.descriptor.contract.source_id == source_id)
        })
    }

    /// Called after analysis installation. Existing leases remain valid and charged;
    /// a Loading entry may be this very installation's producer and must survive.
    pub fn invalidate_analysis(&self, source_id: ContentDigest) {
        self.state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entries
            .retain(|_, entry| {
                !matches!(entry, Entry::Ready { value, .. }
                if value.descriptor.contract.kind == MaterialKind::CombinedAnalysis
                    && value.descriptor.contract.source_id == source_id)
            });
    }
    #[cfg(test)]
    pub(crate) fn test_consumer_count(&self, key: ArtifactKey) -> usize {
        let state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        match state.entries.get(&key) {
            Some(Entry::Loading(f)) => f.consumers.lock().unwrap_or_else(|p| p.into_inner()).len(),
            _ => 0,
        }
    }
    /// Non-blocking lookup of an already committed host material. Never joins an in-flight
    /// producer, allowing Base requests to probe ready Full materials without creating a cycle.
    pub(crate) fn get_ready<T: CacheMaterial>(
        &self,
        request: &ArtifactRequest,
    ) -> Result<Option<AcquiredMaterial<T>>, MaterialError> {
        self.check_open()?;
        request.contract.validate()?;
        if request.contract.kind != T::KIND {
            return Err(MaterialError::ContractMismatch("requested material type"));
        }
        if !matches!(
            request.location,
            RequiredLocation::Host | RequiredLocation::Any
        ) {
            return Err(MaterialError::UnsupportedRepresentation);
        }
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        self.check_open()?;
        state.clock = state.clock.wrapping_add(1);
        let clock = state.clock;
        match state.entries.get_mut(&request.key) {
            Some(Entry::Ready { value, touched }) => {
                *touched = clock;
                self.bind(value.clone(), request, CacheAccess::Hit)
                    .map(Some)
            }
            _ => Ok(None),
        }
    }
    /// Demote a superseded entry to the tail of LRU so budget pressure evicts it first
    /// without discarding it while RAM headroom remains.
    pub(crate) fn demote_lru(&self, key: ArtifactKey) {
        let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(Entry::Ready { touched, .. }) = state.entries.get_mut(&key) {
            *touched = 0;
        }
    }
    pub fn acquire<T: CacheMaterial>(
        &self,
        request: &ArtifactRequest,
        cancel: &RequestCancellation,
        provider: impl FnOnce(&ProductionContext) -> Result<ProducedMaterial<T>, MaterialError>,
    ) -> Result<AcquiredMaterial<T>, MaterialError> {
        self.acquire_observed(request, cancel, None, provider)
    }
    pub fn acquire_observed<T: CacheMaterial>(
        &self,
        request: &ArtifactRequest,
        cancel: &RequestCancellation,
        observation: Option<&CacheObservation>,
        provider: impl FnOnce(&ProductionContext) -> Result<ProducedMaterial<T>, MaterialError>,
    ) -> Result<AcquiredMaterial<T>, MaterialError> {
        self.acquire_inner(request, cancel, observation, false, provider)
    }
    /// A completed pure model output can outlive its cancelled UI consumer. This never
    /// starts work without live interest, and the initiating caller still returns Cancelled.
    pub(crate) fn acquire_model_output(
        &self,
        request: &ArtifactRequest,
        cancel: &RequestCancellation,
        observation: Option<&CacheObservation>,
        provider: impl FnOnce(
            &ProductionContext,
        ) -> Result<ProducedMaterial<ModelRgbBatchMaterial>, MaterialError>,
    ) -> Result<AcquiredMaterial<ModelRgbBatchMaterial>, MaterialError> {
        self.acquire_inner(request, cancel, observation, true, provider)
    }
    fn acquire_inner<T: CacheMaterial>(
        &self,
        request: &ArtifactRequest,
        cancel: &RequestCancellation,
        observation: Option<&CacheObservation>,
        retain_completed_output: bool,
        provider: impl FnOnce(&ProductionContext) -> Result<ProducedMaterial<T>, MaterialError>,
    ) -> Result<AcquiredMaterial<T>, MaterialError> {
        cancel.check()?;
        self.check_open()?;
        request.contract.validate()?;
        if request.contract.kind != T::KIND {
            return Err(MaterialError::ContractMismatch("requested material type"));
        }
        if !matches!(
            request.location,
            RequiredLocation::Host | RequiredLocation::Any
        ) {
            return Err(MaterialError::UnsupportedRepresentation);
        }
        let (flight, produce, interest, observation_index) = loop {
            cancel.check()?;
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            self.check_open()?;
            state.clock = state.clock.wrapping_add(1);
            let clock = state.clock;
            break match state.entries.get_mut(&request.key) {
                Some(Entry::Ready { value, touched }) => {
                    *touched = clock;
                    let result = self.bind(value.clone(), request, CacheAccess::Hit);
                    if let Some(o) = observation {
                        let index = o.begin(request, result.as_ref().ok().map(|_| CacheAccess::Hit));
                        if let Ok(acquired) = &result { o.bound(index, &acquired.lease); }
                    }
                    return result;
                }
                Some(Entry::Loading(flight)) => {
                    if flight.contract != request.contract {
                        if let Some(o) = observation { o.begin(request, None); }
                        return Err(MaterialError::ContractMismatch(
                            "in-flight material contract/quality",
                        ));
                    }
                    let Some(interest) = flight.join(cancel) else {
                        // The old producer is draining. Do not inherit its cancellation
                        // or launch a second producer before cleanup has finished.
                        let old = flight.clone();
                        drop(state);
                        let result = old.result.lock().unwrap_or_else(|p| p.into_inner());
                        drop(old.changed.wait_timeout_while(result, Duration::from_millis(5), |r| r.is_none())
                            .unwrap_or_else(|p| p.into_inner()));
                        continue;
                    };
                    let index = observation.map(|o| o.begin(request, Some(CacheAccess::Shared)));
                    (flight.clone(), false, interest, index)
                }
                None => {
                    let pending_count = state
                        .entries
                        .values()
                        .filter(|e| matches!(e, Entry::Loading(_)))
                        .count();
                    if pending_count >= self.max_pending && !cancel.is_nested_production() {
                        if self.wait_for_pending_slot {
                            // Bound concurrent admissions cleanly (especially in PM_AI_CPU=1 mode)
                            // instead of failing preview with MaterialError::QuotaBlocked.
                            let _ = self
                                .pending_changed
                                .wait_timeout(state, Duration::from_millis(15))
                                .unwrap_or_else(|p| p.into_inner());
                            continue;
                        }
                        return Err(MaterialError::QuotaBlocked);
                    }
                    let flight = Arc::new(Flight::new(request.contract.clone()));
                    let index = observation.map(|o| o.begin(request, Some(CacheAccess::Produced)));
                    let interest = flight.join(cancel).expect("new flight accepts its owner");
                    state
                        .entries
                        .insert(request.key, Entry::Loading(flight.clone()));
                    (flight, true, interest, index)
                }
            }
        };
        let _interest = interest;
        if !produce {
            if request.contract.kind == MaterialKind::CombinedAnalysis {
                pm_ai::portrait_trace::event("analysis_join", || serde_json::json!({
                    "key":pm_ai::portrait_trace::hex(request.key.0), "priority":format!("{:?}", cancel.trace_priority())
                }));
            }
            let mut result = flight.result.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                cancel.check()?;
                self.check_open()?;
                if let Some(result) = result.as_ref() {
                    let acquired = self.bind(result.clone()?, request, CacheAccess::Shared)?;
                    if acquired.access == CacheAccess::Borrowed {
                        if let Some(o) = observation {
                            o.record(CacheAccess::Borrowed);
                        }
                    }
                    if let (Some(o), Some(index)) = (observation, observation_index) {
                        o.bound(index, &acquired.lease);
                    }
                    return Ok(acquired);
                }
                // Existing pm-cache wait() cannot observe cancellation during a blocking wait.
                result = flight
                    .changed
                    .wait_timeout(result, Duration::from_millis(5))
                    .unwrap_or_else(|p| p.into_inner())
                    .0;
            }
        }
        let mut guard = ProducerGuard {
            manager: self,
            key: request.key,
            flight: flight.clone(),
            finished: false,
        };
        let context = ProductionContext { flight };
        let result = (|| {
            context.check_cancelled()?;
            let output = provider(&context)?;
            if retain_completed_output {
                context.check_model_production()?;
            } else {
                context.check_cancelled()?;
            }
            if output.contract != request.contract {
                return Err(MaterialError::ContractMismatch(
                    "provider output contract/quality",
                ));
            }
            output.value.validate(&output.contract)?;
            if retain_completed_output {
                context.check_model_production()?;
            } else {
                context.check_cancelled()?;
            }
            let bytes = output.value.resident_bytes();
            let mut state = self.state.lock().unwrap_or_else(|p| p.into_inner());
            self.check_open()?;
            // Serialize the last resource cancellation check with cancel_model_productions.
            context.check_model_production()?;
            let retained = !context.flight.transient.load(Ordering::Acquire) && match self.make_room(&mut state, bytes) {
                Ok(()) => true,
                Err(MaterialError::QuotaBlocked)
                    if output.value.has_external_owner() || self.allow_unretained_on_pressure =>
                {
                    false
                }
                Err(error) => return Err(error),
            };
            let id = next_artifact_id()?;
            let accounting = if retained {
                self.resident_bytes.fetch_add(bytes, Ordering::AcqRel);
                Some(self.resident_bytes.clone())
            } else {
                None
            };
            let resident = Arc::new(Resident {
                descriptor: ArtifactDescriptor {
                    id,
                    key: request.key,
                    contract: output.contract,
                    producer: output.producer,
                    resident_bytes: bytes,
                },
                value: output.value.into_host(),
                accounting,
            });
            if retained {
                let touched = state.clock;
                state.entries.insert(
                    request.key,
                    Entry::Ready {
                        value: resident.clone(),
                        touched,
                    },
                );
            }
            Ok(resident)
        })();
        guard.finish(result.clone());
        cancel.check()?;
        let acquired = self.bind(result?, request, CacheAccess::Produced)?;
        if acquired.access == CacheAccess::Borrowed {
            if let Some(o) = observation {
                o.record(CacheAccess::Borrowed);
            }
        }
        if let (Some(o), Some(index)) = (observation, observation_index) {
            o.bound(index, &acquired.lease);
        }
        Ok(acquired)
    }
    fn bind<T: CacheMaterial>(
        &self,
        value: Arc<Resident>,
        request: &ArtifactRequest,
        access: CacheAccess,
    ) -> Result<AcquiredMaterial<T>, MaterialError> {
        if value.descriptor.contract != request.contract || T::from_host(&value.value).is_none() {
            return Err(MaterialError::ContractMismatch(
                "cached material type/contract/quality",
            ));
        }
        let access = if value.accounting.is_none() {
            CacheAccess::Borrowed
        } else {
            access
        };
        Ok(AcquiredMaterial {
            lease: MaterialLease {
                resident: value,
                typed: PhantomData,
            },
            access,
        })
    }
    fn make_room(&self, state: &mut CacheState, bytes: u64) -> Result<(), MaterialError> {
        if bytes > self.host_budget {
            return Err(MaterialError::QuotaBlocked);
        }
        while self
            .resident_bytes()
            .checked_add(bytes)
            .is_none_or(|total| total > self.host_budget)
        {
            let oldest = state
                .entries
                .iter()
                .filter_map(|(key, entry)| match entry {
                    Entry::Ready { value, touched } if Arc::strong_count(value) == 1 => {
                        Some((*key, *touched))
                    }
                    _ => None,
                })
                .min_by_key(|(_, touched)| *touched)
                .map(|(key, _)| key);
            if let Some(key) = oldest {
                state.entries.remove(&key);
            } else {
                return Err(MaterialError::QuotaBlocked);
            }
        }
        Ok(())
    }
}
struct ProducerGuard<'a> {
    manager: &'a CacheManager,
    key: ArtifactKey,
    flight: Arc<Flight>,
    finished: bool,
}
impl ProducerGuard<'_> {
    fn finish(&mut self, result: Result<Arc<Resident>, MaterialError>) {
        let mut state = self.manager.state.lock().unwrap_or_else(|p| p.into_inner());
        if matches!(state.entries.get(&self.key), Some(Entry::Loading(f)) if Arc::ptr_eq(f, &self.flight))
        {
            state.entries.remove(&self.key);
        }
        *self.flight.result.lock().unwrap_or_else(|p| p.into_inner()) = Some(result);
        self.finished = true;
        self.flight.changed.notify_all();
        self.manager.pending_changed.notify_all();
    }
}
impl Drop for ProducerGuard<'_> {
    fn drop(&mut self) {
        if !self.finished {
            self.finish(Err(MaterialError::ProducerFailed(
                "provider dropped or panicked".into(),
            )));
        }
    }
}
