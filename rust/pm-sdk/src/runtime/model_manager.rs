//! Shared model-session residency, single-flight loading, active leases, and budget-aware LRU.
//!
//! Retouch and analysis use typed adapters over this shared resource owner.

use super::GlobalGpuBudgetCoordinator;
use pm_cache::sha256_bytes;
use pm_render_contract::gpu_budget::{
    GpuAdmissionDecision, GpuBudgetCoordinator, GpuModelSlotState, GpuReservationRequest,
};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, Weak};

/// Model operations needed for residency; construction and execution remain with the caller.
pub trait ManagedModel: Send + 'static {
    /// Stable budget-reclaim namespace; retouch preserves its existing hook identifier.
    const RECLAIM_HOOK_ID: &'static str;

    fn is_loaded(&self) -> bool;
    fn is_cpu(&self) -> bool;
    fn unload(&mut self);
}

const ORT_RUNTIME_DIGEST: &str = "pm-ort-runtime-v2";

/// Full model & execution-provider session key (`ModelManager` stays shared across photos,
/// switches, and decoupled `Export` transactions).
#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ModelKey {
    pub preset_key: &'static str,
    pub actual_model_sha256: [u8; 32],
    pub external_weights_sha256: Option<[u8; 32]>,
    pub runtime_digest: &'static str,
    pub ep: &'static str,
    pub device_uuid: String,
    pub tiling_mode: &'static str,
    pub precision: &'static str,
    pub session_options_hash: [u8; 32],
}

impl ModelKey {
    pub fn build(
        preset_key: &'static str,
        model_sha256: [u8; 32],
        external_weights_sha256: Option<[u8; 32]>,
        cpu: bool,
        device_identity: &str,
        optimize_graph: bool,
    ) -> Self {
        Self::build_with_contract(
            preset_key,
            model_sha256,
            external_weights_sha256,
            if cpu { "cpu" } else { "cuda" },
            device_identity,
            "default",
            optimize_graph,
        )
    }

    pub fn build_with_contract(
        preset_key: &'static str,
        model_sha256: [u8; 32],
        external_weights_sha256: Option<[u8; 32]>,
        ep: &'static str,
        device_uuid: &str,
        tiling_mode: &'static str,
        optimize_graph: bool,
    ) -> Self {
        let mut opts_buf = Vec::with_capacity(96);
        opts_buf.extend_from_slice(ep.as_bytes());
        opts_buf.push(0);
        opts_buf.extend_from_slice(tiling_mode.as_bytes());
        opts_buf.push(u8::from(optimize_graph));
        opts_buf.extend_from_slice(device_uuid.as_bytes());
        Self {
            preset_key,
            actual_model_sha256: model_sha256,
            external_weights_sha256,
            runtime_digest: ORT_RUNTIME_DIGEST,
            ep,
            device_uuid: device_uuid.to_string(),
            tiling_mode,
            precision: "fp32",
            session_options_hash: sha256_bytes(&opts_buf),
        }
    }

    pub const fn is_cpu(&self) -> bool {
        matches!(self.ep.as_bytes(), b"cpu" | b"Cpu" | b"CPU")
    }

    pub fn slot_label(&self) -> String {
        let mut hex = String::with_capacity(16);
        for b in &self.actual_model_sha256[..8] {
            hex.push_str(&format!("{b:02x}"));
        }
        let mut identity = Vec::new();
        for field in [
            self.preset_key,
            self.runtime_digest,
            self.ep,
            &self.device_uuid,
            self.tiling_mode,
            self.precision,
        ] {
            identity.extend_from_slice(&(field.len() as u64).to_le_bytes());
            identity.extend_from_slice(field.as_bytes());
        }
        identity.extend_from_slice(&self.actual_model_sha256);
        identity.push(u8::from(self.external_weights_sha256.is_some()));
        if let Some(external) = self.external_weights_sha256 {
            identity.extend_from_slice(&external);
        }
        identity.extend_from_slice(&self.session_options_hash);
        let digest = sha256_bytes(&identity);
        let identity_hex: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        format!(
            "{}:{}:{}:{}:{}:{}",
            self.preset_key, self.ep, self.device_uuid, self.tiling_mode, hex, identity_hex
        )
    }
}

struct PooledModelEntry<M: ManagedModel> {
    slot: Arc<Mutex<Option<M>>>,
    resident_bytes: u64,
    slot_label: String,
    device_uuid: String,
    state: GpuModelSlotState,
    generation: u64,
    leases: usize,
    cpu: bool,
}

struct PoolInner<M: ManagedModel> {
    next_generation: u64,
    entries: HashMap<ModelKey, PooledModelEntry<M>>,
    lru: VecDeque<ModelKey>,
}

/// Process-local key-indexed pool coordinating `Loading` / `Running` / `Ready` / `Evicting` /
/// `Unloaded` transitions against `GlobalGpuBudgetCoordinator`. Shared across UI & persistent
/// Worker bridges. All ORT teardown and budget-coordinator updates occur strictly outside pool
/// metadata locks so reentrant LRU reclamation never deadlocks or resurrects evicted slots.
/// Keep one manager per model adapter and clone its `Arc` across clients and photos.
pub struct ModelManager<M: ManagedModel> {
    inner: Mutex<PoolInner<M>>,
    cvar: Condvar,
}

impl<M: ManagedModel> Default for ModelManager<M> {
    fn default() -> Self {
        Self {
            inner: Mutex::new(PoolInner {
                next_generation: 1,
                entries: HashMap::new(),
                lru: VecDeque::new(),
            }),
            cvar: Condvar::new(),
        }
    }
}

pub enum AcquireSlotOutcome<M: ManagedModel> {
    Hit {
        slot: Arc<Mutex<Option<M>>>,
        lease: PoolSlotLease<M>,
        #[allow(dead_code)]
        resident_bytes: u64,
    },
    LoadOwner(LoadingTicket<M>),
}

pub struct PoolSlotLease<M: ManagedModel> {
    pool: Arc<ModelManager<M>>,
    key: ModelKey,
    generation: u64,
    gpu: Arc<GlobalGpuBudgetCoordinator>,
    released: bool,
}

impl<M: ManagedModel> PoolSlotLease<M> {
    #[cfg(test)]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    fn release_inner(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        let transition_ready = {
            let mut inner = self.pool.inner.lock().unwrap_or_else(|p| p.into_inner());
            let mut notify_args = None;
            if let Some(entry) = inner.entries.get_mut(&self.key) {
                entry.leases = entry.leases.saturating_sub(1);
                if entry.generation == self.generation
                    && entry.leases == 0
                    && entry.state == GpuModelSlotState::Running
                {
                    entry.state = GpuModelSlotState::Ready;
                    if !entry.cpu {
                        notify_args = Some((entry.slot_label.clone(), entry.resident_bytes));
                    }
                }
                if entry.leases == 0 {
                    self.pool.cvar.notify_all();
                }
            }
            notify_args
        };
        if let Some((label, bytes)) = transition_ready {
            let _ = self.gpu.transition_slot_if_generation(
                &label,
                self.generation,
                GpuModelSlotState::Ready,
                bytes,
            );
        }
    }
}

impl<M: ManagedModel> Drop for PoolSlotLease<M> {
    fn drop(&mut self) {
        self.release_inner();
    }
}

/// Single-flight load ticket held while loading/initializing one model slot. Dropping without
/// calling `finish_ready` or `finish_running` rolls back the slot cleanly with 0 ghost bytes.
pub struct LoadingTicket<M: ManagedModel> {
    pool: Arc<ModelManager<M>>,
    key: ModelKey,
    slot: Arc<Mutex<Option<M>>>,
    slot_label: String,
    generation: u64,
    gpu: Arc<GlobalGpuBudgetCoordinator>,
    completed: bool,
}

impl<M: ManagedModel> LoadingTicket<M> {
    #[cfg(test)]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn slot(&self) -> &Arc<Mutex<Option<M>>> {
        &self.slot
    }

    /// Admit this loading slot into the GPU budget coordinator before ORT allocates weights.
    /// Reclaim hooks run outside locks if the pool is at capacity.
    pub fn reserve_gpu_slot(&self, request: &GpuReservationRequest) -> GpuAdmissionDecision {
        self.pool.ensure_reclaim_hook(&self.gpu);
        self.gpu
            .try_acquire_model_slot(&self.slot_label, self.generation, request)
    }

    /// Transition the loaded slot to `Running` and return an active pin lease.
    /// If `actual_cpu` became `true` (ORT fell back internally), any reserved GPU slot bytes are
    /// immediately cleared so the GPU ledger reflects reality.
    pub fn finish_running(mut self, resident_bytes: u64, actual_cpu: bool) -> PoolSlotLease<M> {
        self.completed = true;
        {
            let mut inner = self.pool.inner.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(entry) = inner.entries.get_mut(&self.key) {
                if entry.generation == self.generation {
                    entry.resident_bytes = resident_bytes;
                    entry.cpu = actual_cpu;
                    entry.state = GpuModelSlotState::Running;
                    // Keep `leases >= 1` already acquired at ticket allocation.
                    if entry.leases == 0 {
                        entry.leases = 1;
                    }
                    touch_lru_locked(&mut inner.lru, &self.key);
                }
            }
            self.pool.cvar.notify_all();
        }
        if actual_cpu {
            let _ = self.gpu.transition_slot_if_generation(
                &self.slot_label,
                self.generation,
                GpuModelSlotState::Unloaded,
                0,
            );
        } else {
            let _ = self.gpu.transition_slot_if_generation(
                &self.slot_label,
                self.generation,
                GpuModelSlotState::Running,
                resident_bytes,
            );
        }
        PoolSlotLease {
            pool: Arc::clone(&self.pool),
            key: self.key.clone(),
            generation: self.generation,
            gpu: Arc::clone(&self.gpu),
            released: false,
        }
    }

    /// Transition a background-prewarmed slot directly to `Ready` with `leases == 0`.
    pub fn finish_ready(mut self, resident_bytes: u64, actual_cpu: bool) {
        self.completed = true;
        {
            let mut inner = self.pool.inner.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(entry) = inner.entries.get_mut(&self.key) {
                if entry.generation == self.generation {
                    entry.resident_bytes = resident_bytes;
                    entry.cpu = actual_cpu;
                    entry.leases = entry.leases.saturating_sub(1);
                    entry.state = if entry.leases == 0 {
                        GpuModelSlotState::Ready
                    } else {
                        GpuModelSlotState::Running
                    };
                    touch_lru_locked(&mut inner.lru, &self.key);
                }
            }
            self.pool.cvar.notify_all();
        }
        if actual_cpu {
            let _ = self.gpu.transition_slot_if_generation(
                &self.slot_label,
                self.generation,
                GpuModelSlotState::Unloaded,
                0,
            );
        } else {
            let _ = self.gpu.transition_slot_if_generation(
                &self.slot_label,
                self.generation,
                GpuModelSlotState::Ready,
                resident_bytes,
            );
        }
    }

    pub fn cancel(mut self) {
        self.abort_locked();
    }

    fn abort_locked(&mut self) {
        if self.completed {
            return;
        }
        self.completed = true;
        {
            let mut inner = self.pool.inner.lock().unwrap_or_else(|p| p.into_inner());
            let should_remove = inner
                .entries
                .get(&self.key)
                .is_some_and(|e| e.generation == self.generation);
            if should_remove {
                inner.entries.remove(&self.key);
                inner.lru.retain(|k| k != &self.key);
            }
            self.pool.cvar.notify_all();
        }
        let _ = self.gpu.transition_slot_if_generation(
            &self.slot_label,
            self.generation,
            GpuModelSlotState::Unloaded,
            0,
        );
    }
}

impl<M: ManagedModel> Drop for LoadingTicket<M> {
    fn drop(&mut self) {
        self.abort_locked();
    }
}

fn touch_lru_locked(lru: &mut VecDeque<ModelKey>, key: &ModelKey) {
    if let Some(pos) = lru.iter().position(|k| k == key) {
        lru.remove(pos);
    }
    lru.push_back(key.clone());
}

impl<M: ManagedModel> ModelManager<M> {
    /// Ensure this pool's non-blocking reentrant LRU reclaim hook is registered on `gpu`.
    /// Safe to call repeatedly; keeps one hook per model-adapter namespace and physical device.
    pub fn ensure_reclaim_hook(self: &Arc<Self>, gpu: &Arc<GlobalGpuBudgetCoordinator>) {
        let pool_weak: Weak<ModelManager<M>> = Arc::downgrade(self);
        let gpu_weak: Weak<GlobalGpuBudgetCoordinator> = Arc::downgrade(gpu);
        let canonical_uuid = gpu.device_key().canonical_uuid_or_key();
        let hook_id = format!("{}:{canonical_uuid}", M::RECLAIM_HOOK_ID);
        gpu.register_keyed_reclaim_hook(
            hook_id,
            Arc::new(move || {
                let (Some(pool), Some(gpu_ref)) = (pool_weak.upgrade(), gpu_weak.upgrade()) else {
                    return 0;
                };
                pool.evict_coldest_ready_for_device(&gpu_ref)
            }),
        );
    }

    /// Reuse-before-reserve entry point with single-flight `Loading` arbitration:
    /// - On hit with verified loaded session & matching EP, borrows active lease (`leases += 1`)
    ///   and leaves `adds_model_session = false` for caller workspace reservation.
    /// - Concurrent callers for an uncached key sleep cleanly on `cvar` until `Loading` finishes.
    /// - Winner receives `LoadOwner(LoadingTicket)` pinning its slot until load finishes or aborts.
    pub fn acquire_or_begin_load(
        self: &Arc<Self>,
        key: &ModelKey,
        new_slot: Arc<Mutex<Option<M>>>,
        gpu: &Arc<GlobalGpuBudgetCoordinator>,
    ) -> AcquireSlotOutcome<M> {
        self.acquire_or_begin_load_checked(key, new_slot, gpu, &|| Ok(()))
            .expect("uncancellable model acquisition")
    }

    /// Cancellation removes only this waiter; the shared loading owner keeps its ticket.
    pub fn acquire_or_begin_load_checked(
        self: &Arc<Self>,
        key: &ModelKey,
        new_slot: Arc<Mutex<Option<M>>>,
        gpu: &Arc<GlobalGpuBudgetCoordinator>,
        check: &dyn Fn() -> anyhow::Result<()>,
    ) -> anyhow::Result<AcquireSlotOutcome<M>> {
        check()?;
        self.ensure_reclaim_hook(gpu);
        loop {
            enum Step<M: ManagedModel> {
                HitCheck {
                    slot: Arc<Mutex<Option<M>>>,
                    generation: u64,
                    resident_bytes: u64,
                    slot_label: String,
                    cpu: bool,
                },
                Winner(LoadingTicket<M>),
            }

            let step = {
                let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                loop {
                    match inner.entries.get(key).map(|e| e.state) {
                        Some(GpuModelSlotState::Loading) | Some(GpuModelSlotState::Evicting) => {
                            drop(inner);
                            check()?;
                            inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                            if inner.entries.get(key).is_some_and(|e| {
                                matches!(
                                    e.state,
                                    GpuModelSlotState::Loading | GpuModelSlotState::Evicting
                                )
                            }) {
                                inner = self
                                    .cvar
                                    .wait_timeout(inner, std::time::Duration::from_millis(20))
                                    .unwrap_or_else(|p| p.into_inner())
                                    .0;
                            }
                        }
                        Some(GpuModelSlotState::Ready) | Some(GpuModelSlotState::Running) => {
                            let entry = inner.entries.get_mut(key).unwrap();
                            entry.leases += 1;
                            entry.state = GpuModelSlotState::Running;
                            let gen = entry.generation;
                            let bytes = entry.resident_bytes;
                            let label = entry.slot_label.clone();
                            let cpu = entry.cpu;
                            let slot = Arc::clone(&entry.slot);
                            touch_lru_locked(&mut inner.lru, key);
                            break Step::HitCheck {
                                slot,
                                generation: gen,
                                resident_bytes: bytes,
                                slot_label: label,
                                cpu,
                            };
                        }
                        Some(GpuModelSlotState::Unloaded) | None => {
                            // A caller's old handle may still belong to another pinned contract.
                            let slot = if inner.entries.values().any(|entry| {
                                Arc::ptr_eq(&entry.slot, &new_slot)
                            }) {
                                Arc::new(Mutex::new(None))
                            } else {
                                Arc::clone(&new_slot)
                            };
                            let gen = inner.next_generation;
                            inner.next_generation += 1;
                            let label = key.slot_label();
                            inner.entries.insert(
                                key.clone(),
                                PooledModelEntry {
                                    slot: Arc::clone(&slot),
                                    resident_bytes: 0,
                                    slot_label: label.clone(),
                                    device_uuid: key.device_uuid.clone(),
                                    state: GpuModelSlotState::Loading,
                                    generation: gen,
                                    leases: 1,
                                    cpu: key.is_cpu(),
                                },
                            );
                            break Step::Winner(LoadingTicket {
                                pool: Arc::clone(self),
                                key: key.clone(),
                                slot,
                                slot_label: label,
                                generation: gen,
                                gpu: Arc::clone(gpu),
                                completed: false,
                            });
                        }
                    }
                }
            };

            match step {
                Step::Winner(ticket) => {
                    check()?;
                    return Ok(AcquireSlotOutcome::LoadOwner(ticket));
                }
                Step::HitCheck {
                    slot,
                    generation,
                    resident_bytes,
                    slot_label,
                    cpu,
                } => {
                    let mut lease = PoolSlotLease {
                        pool: Arc::clone(self),
                        key: key.clone(),
                        generation,
                        gpu: Arc::clone(gpu),
                        released: false,
                    };
                    let verified_loaded = loop {
                        check()?;
                        match slot.try_lock() {
                            Ok(guard) => {
                                break guard.as_ref().is_some_and(|model| {
                                    model.is_loaded() && (cpu || !model.is_cpu())
                                })
                            }
                            Err(std::sync::TryLockError::Poisoned(_)) => break false,
                            Err(std::sync::TryLockError::WouldBlock) => {
                                std::thread::park_timeout(std::time::Duration::from_millis(10))
                            }
                        }
                    };

                    if verified_loaded {
                        if !cpu {
                            let _ = gpu.transition_slot_if_generation(
                                &slot_label,
                                generation,
                                GpuModelSlotState::Running,
                                resident_bytes,
                            );
                        }
                        return Ok(AcquireSlotOutcome::Hit {
                            slot,
                            lease,
                            resident_bytes,
                        });
                    }

                    // Stale unloaded handle found under `entries`; purge cleanly & retry.
                    lease.released = true;
                    {
                        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                        if let Some(entry) = inner.entries.get_mut(key) {
                            entry.leases = entry.leases.saturating_sub(1);
                            if entry.generation == generation && entry.leases == 0 {
                                inner.entries.remove(key);
                                inner.lru.retain(|k| k != key);
                            }
                        }
                        self.cvar.notify_all();
                    }
                    if !cpu {
                        let _ = gpu.transition_slot_if_generation(
                            &slot_label,
                            generation,
                            GpuModelSlotState::Unloaded,
                            0,
                        );
                    }
                }
            }
        }
    }

    /// Reentrant LRU eviction invoked outside all `GlobalGpuBudgetCoordinator` locks.
    /// Picks coldest `Ready && leases == 0`, marks `Evicting`, DROPS pool lock, unloads ORT,
    /// then clears entry and updates ledger by `generation`.
    pub fn evict_coldest_ready_for_device(&self, gpu: &GlobalGpuBudgetCoordinator) -> usize {
        let target_uuid = gpu.device_key().canonical_uuid_or_key();
        let candidate = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let PoolInner { entries, lru, .. } = &mut *inner;
            let mut picked = None;
            for key in lru.iter() {
                let Some(entry) = entries.get_mut(key) else {
                    continue;
                };
                if entry.cpu || entry.state != GpuModelSlotState::Ready || entry.leases != 0 {
                    continue;
                }
                let device_matches = entry.device_uuid == target_uuid
                    || entry.device_uuid == "default"
                    || target_uuid.starts_with("name:");
                if !device_matches {
                    continue;
                }
                entry.state = GpuModelSlotState::Evicting;
                picked = Some((
                    key.clone(),
                    Arc::clone(&entry.slot),
                    entry.slot_label.clone(),
                    entry.generation,
                ));
                break;
            }
            picked
        };

        let Some((key, slot_arc, slot_label, evict_gen)) = candidate else {
            return 0;
        };

        // Never block inside reclaim on a concurrently locked ORT session.
        let Ok(mut slot_guard) = slot_arc.try_lock() else {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(entry) = inner.entries.get_mut(&key) {
                if entry.generation == evict_gen && entry.state == GpuModelSlotState::Evicting {
                    entry.state = GpuModelSlotState::Ready;
                }
            }
            self.cvar.notify_all();
            return 0;
        };
        if let Some(model) = slot_guard.as_mut() {
            model.unload();
        }
        drop(slot_guard);

        let removed = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let remove_ok = inner.entries.get(&key).is_some_and(|e| {
                e.generation == evict_gen && e.state == GpuModelSlotState::Evicting
            });
            if remove_ok {
                inner.entries.remove(&key);
                inner.lru.retain(|k| k != &key);
            }
            self.cvar.notify_all();
            remove_ok
        };

        if removed {
            let _ = gpu.transition_slot_if_generation(
                &slot_label,
                evict_gen,
                GpuModelSlotState::Unloaded,
                0,
            );
            1
        } else {
            0
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn acquire_slot(&self, key: &ModelKey) -> Option<Arc<Mutex<Option<M>>>> {
        let slot = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let slot = {
                let entry = inner.entries.get(key)?;
                if !matches!(
                    entry.state,
                    GpuModelSlotState::Ready | GpuModelSlotState::Running
                ) {
                    return None;
                }
                Arc::clone(&entry.slot)
            };
            touch_lru_locked(&mut inner.lru, key);
            slot
        };
        let guard = slot.lock().ok()?;
        let loaded = guard.as_ref().is_some_and(|m| m.is_loaded());
        drop(guard);
        if !loaded {
            return None;
        }
        Some(slot)
    }

    #[allow(dead_code)]
    pub(crate) fn touch(&self, key: &ModelKey) {
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        touch_lru_locked(&mut inner.lru, key);
    }

    #[allow(dead_code)]
    pub fn resident_count(&self) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entries
            .values()
            .filter(|e| {
                matches!(
                    e.state,
                    GpuModelSlotState::Ready | GpuModelSlotState::Running
                )
            })
            .count()
    }

    #[allow(dead_code)]
    pub(crate) fn register_loaded_slot(
        &self,
        key: ModelKey,
        slot: Arc<Mutex<Option<M>>>,
        resident_bytes: u64,
        gpu: &GlobalGpuBudgetCoordinator,
        cpu: bool,
    ) {
        let slot_label = key.slot_label();
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let gen = if let Some(existing) = inner.entries.get(&key) {
            existing.generation
        } else {
            let g = inner.next_generation;
            inner.next_generation += 1;
            g
        };
        inner.entries.insert(
            key.clone(),
            PooledModelEntry {
                slot,
                resident_bytes,
                slot_label: slot_label.clone(),
                device_uuid: key.device_uuid.clone(),
                state: GpuModelSlotState::Ready,
                generation: gen,
                leases: 0,
                cpu,
            },
        );
        touch_lru_locked(&mut inner.lru, &key);
        self.cvar.notify_all();
        drop(inner);
        if !cpu {
            if !gpu.transition_slot_if_generation(
                &slot_label,
                gen,
                GpuModelSlotState::Ready,
                resident_bytes,
            ) {
                gpu.set_model_slot_state(&slot_label, GpuModelSlotState::Ready, resident_bytes);
            }
        }
    }

    #[allow(dead_code)]
    pub(crate) fn mark_loading(
        &self,
        slot_label: &str,
        resident_bytes: u64,
        gpu: &GlobalGpuBudgetCoordinator,
    ) {
        gpu.set_model_slot_state(slot_label, GpuModelSlotState::Loading, resident_bytes);
    }

    pub fn mark_unloaded(&self, key: &ModelKey, gpu: &GlobalGpuBudgetCoordinator) -> bool {
        let picked = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let Some(entry) = inner.entries.get_mut(key) else {
                inner.lru.retain(|k| k != key);
                return false;
            };
            if entry.leases > 0 {
                return false;
            }
            entry.state = GpuModelSlotState::Evicting;
            (
                Arc::clone(&entry.slot),
                entry.slot_label.clone(),
                entry.generation,
                entry.cpu,
            )
        };
        let (slot_arc, slot_label, gen, cpu) = picked;
        let Ok(mut guard) = slot_arc.try_lock() else {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if let Some(entry) = inner.entries.get_mut(key) {
                if entry.generation == gen && entry.state == GpuModelSlotState::Evicting {
                    entry.state = GpuModelSlotState::Ready;
                }
            }
            self.cvar.notify_all();
            return false;
        };
        if let Some(model) = guard.as_mut() {
            model.unload();
        }
        drop(guard);
        {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.entries.get(key).is_some_and(|e| e.generation == gen) {
                inner.entries.remove(key);
                inner.lru.retain(|k| k != key);
            }
            self.cvar.notify_all();
        }
        if !cpu {
            if !gpu.transition_slot_if_generation(&slot_label, gen, GpuModelSlotState::Unloaded, 0)
            {
                gpu.set_model_slot_state(&slot_label, GpuModelSlotState::Unloaded, 0);
            }
        }
        true
    }

    /// Byte-bounded host residency, using the same lease-aware LRU as GPU reclamation.
    /// Active models may temporarily exceed the limit; their release triggers the next trim.
    pub fn trim_idle_cpu_to_budget(&self, budget: u64, gpu: &GlobalGpuBudgetCoordinator) -> usize {
        let (mut bytes, candidates) = {
            let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let bytes = inner
                .entries
                .values()
                .filter(|e| e.cpu)
                .map(|e| e.resident_bytes)
                .sum::<u64>();
            let candidates: Vec<_> = inner
                .lru
                .iter()
                .filter_map(|key| {
                    let entry = inner.entries.get(key)?;
                    (entry.cpu && entry.leases == 0 && entry.state == GpuModelSlotState::Ready)
                        .then(|| (key.clone(), entry.resident_bytes))
                })
                .collect();
            (bytes, candidates)
        };
        let mut unloaded = 0;
        for (key, resident_bytes) in candidates {
            if bytes <= budget {
                break;
            }
            if self.mark_unloaded(&key, gpu) {
                bytes = bytes.saturating_sub(resident_bytes);
                unloaded += 1;
            }
        }
        unloaded
    }

    /// Reclaim all idle (not locked by active render/export) pooled sessions on idle trim or pressure.
    pub fn unload_idle_models(&self, gpu: &GlobalGpuBudgetCoordinator) -> usize {
        let keys: Vec<ModelKey> = self
            .inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .lru
            .iter()
            .cloned()
            .collect();
        let mut unloaded = 0usize;
        for key in keys {
            if self.mark_unloaded(&key, gpu) {
                unloaded += 1;
            }
        }
        unloaded
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime::{PhysicalVramProbe, PhysicalVramSample};
    use pm_render_contract::gpu_budget::{
        GpuBudgetTierConfig, GpuConsumerKind, GpuPriority, PhysicalDeviceKey,
    };

    #[test]
    fn cancelled_waiter_does_not_cancel_single_flight_owner_or_other_photos() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            mpsc,
        };
        use std::time::Duration;
        let gpu = test_gpu();
        let manager = Arc::new(ModelManager::<MockModel>::default());
        let key = test_key(&gpu, true);
        let AcquireSlotOutcome::LoadOwner(ticket) =
            manager.acquire_or_begin_load(&key, Arc::new(Mutex::new(None)), &gpu)
        else {
            panic!("load owner");
        };
        let cancel = Arc::new(AtomicBool::new(false));
        let (waiting, started) = mpsc::channel();
        let (done, finished) = mpsc::channel();
        let waiter = {
            let manager = manager.clone();
            let gpu = gpu.clone();
            let key = key.clone();
            let cancel = cancel.clone();
            std::thread::spawn(move || {
                let checks = std::cell::Cell::new(0);
                let result = manager.acquire_or_begin_load_checked(
                    &key,
                    Arc::new(Mutex::new(None)),
                    &gpu,
                    &|| {
                        checks.set(checks.get() + 1);
                        if checks.get() == 2 {
                            waiting.send(()).unwrap();
                        }
                        anyhow::ensure!(!cancel.load(Ordering::Acquire), "cancelled waiter");
                        Ok(())
                    },
                );
                done.send(result.is_err()).unwrap();
            })
        };
        started.recv_timeout(Duration::from_secs(2)).unwrap();
        cancel.store(true, Ordering::Release);
        assert!(finished.recv_timeout(Duration::from_secs(2)).unwrap());
        waiter.join().unwrap();
        assert_eq!(manager.inner.lock().unwrap().entries[&key].leases, 1);
        *ticket.slot().lock().unwrap() = Some(MockModel {
            cpu: true,
            ..MockModel::gpu()
        });
        ticket.finish_ready(100, true);
        let AcquireSlotOutcome::Hit { lease, .. } =
            manager.acquire_or_begin_load(&key, Arc::new(Mutex::new(None)), &gpu)
        else {
            panic!("later photo reuses owner result");
        };
        drop(lease);
        assert_eq!(manager.resident_count(), 1);
        assert_eq!(gpu.snapshot().ort_session_bytes, 0);
    }

    #[test]
    fn cancelled_busy_wait_releases_only_its_lease() {
        use std::sync::{
            atomic::{AtomicBool, Ordering},
            mpsc,
        };
        use std::time::Duration;
        let gpu = test_gpu();
        let manager = Arc::new(ModelManager::<MockModel>::default());
        let key = test_key(&gpu, true);
        let slot = Arc::new(Mutex::new(Some(MockModel {
            cpu: true,
            ..MockModel::gpu()
        })));
        let AcquireSlotOutcome::LoadOwner(ticket) =
            manager.acquire_or_begin_load(&key, slot.clone(), &gpu)
        else {
            panic!("owner");
        };
        let active = ticket.finish_running(100, true);
        let busy = slot.lock().unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        let (waiting, started) = mpsc::channel();
        let (done, finished) = mpsc::channel();
        let waiter = {
            let manager = manager.clone();
            let gpu = gpu.clone();
            let key = key.clone();
            let cancel = cancel.clone();
            std::thread::spawn(move || {
                let checks = std::cell::Cell::new(0);
                let result = manager.acquire_or_begin_load_checked(
                    &key,
                    Arc::new(Mutex::new(None)),
                    &gpu,
                    &|| {
                        checks.set(checks.get() + 1);
                        if checks.get() == 2 {
                            waiting.send(()).unwrap();
                        }
                        anyhow::ensure!(!cancel.load(Ordering::Acquire), "cancelled busy wait");
                        Ok(())
                    },
                );
                done.send(result.is_err()).unwrap();
            })
        };
        // Cancellation completes even while the other photo still holds the model mutex.
        started.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(manager.inner.lock().unwrap().entries[&key].leases, 2);
        cancel.store(true, Ordering::Release);
        assert!(finished.recv_timeout(Duration::from_secs(2)).unwrap());
        waiter.join().unwrap();
        assert_eq!(manager.inner.lock().unwrap().entries[&key].leases, 1);
        assert_eq!(manager.trim_idle_cpu_to_budget(0, &gpu), 0);
        drop(busy);
        drop(active);
        assert_eq!(manager.trim_idle_cpu_to_budget(0, &gpu), 1);
        assert_eq!(manager.resident_count(), 0);
    }

    #[test]
    fn host_budget_evicts_coldest_idle_models_and_preserves_busy_models() {
        let gpu = test_gpu();
        let manager = Arc::new(ModelManager::<MockModel>::default());
        let mut keys = Vec::new();
        for id in 0..3 {
            let mut key = test_key(&gpu, true);
            key.actual_model_sha256 = [id; 32];
            let slot = Arc::new(Mutex::new(Some(MockModel {
                cpu: true,
                ..MockModel::gpu()
            })));
            let AcquireSlotOutcome::LoadOwner(ticket) =
                manager.acquire_or_begin_load(&key, slot, &gpu)
            else {
                panic!("owner");
            };
            ticket.finish_ready(100, true);
            keys.push(key);
        }
        let AcquireSlotOutcome::Hit { lease: active, .. } =
            manager.acquire_or_begin_load(&keys[0], Arc::new(Mutex::new(None)), &gpu)
        else {
            panic!("hit");
        };
        assert_eq!(manager.trim_idle_cpu_to_budget(200, &gpu), 1);
        assert!(manager.acquire_slot(&keys[1]).is_none());
        assert!(manager.acquire_slot(&keys[2]).is_some());
        assert_eq!(manager.trim_idle_cpu_to_budget(0, &gpu), 1);
        assert_eq!(manager.resident_count(), 1);
        drop(active);
        assert_eq!(manager.trim_idle_cpu_to_budget(0, &gpu), 1);
        assert_eq!(manager.resident_count(), 0);
        assert_eq!(gpu.snapshot().reserved_sessions, 0);
    }

    struct MockModel {
        loaded: bool,
        cpu: bool,
        on_access: Option<Box<dyn Fn() + Send>>,
    }

    impl MockModel {
        fn gpu() -> Self {
            Self {
                loaded: true,
                cpu: false,
                on_access: None,
            }
        }

        fn check_lock_order(&self) {
            if let Some(check) = &self.on_access {
                check();
            }
        }
    }

    impl ManagedModel for MockModel {
        const RECLAIM_HOOK_ID: &'static str = "mock_model_pool";

        fn is_loaded(&self) -> bool {
            self.check_lock_order();
            self.loaded
        }
        fn is_cpu(&self) -> bool {
            self.check_lock_order();
            self.cpu
        }
        fn unload(&mut self) {
            self.check_lock_order();
            self.loaded = false;
        }
    }

    struct FixedProbe(Mutex<PhysicalVramSample>);
    impl PhysicalVramProbe for FixedProbe {
        fn probe(&self, _key: &PhysicalDeviceKey) -> Option<PhysicalVramSample> {
            Some(*self.0.lock().unwrap())
        }
    }

    impl ModelManager<MockModel> {
        fn insert_ready_slot_for_test(
            self: &Arc<Self>,
            key: ModelKey,
            resident_bytes: u64,
            gpu: &Arc<GlobalGpuBudgetCoordinator>,
        ) -> u64 {
            self.ensure_reclaim_hook(gpu);
            let ticket = match self.acquire_or_begin_load(
                &key,
                Arc::new(Mutex::new(Some(MockModel::gpu()))),
                gpu,
            ) {
                AcquireSlotOutcome::LoadOwner(t) => t,
                AcquireSlotOutcome::Hit { lease, .. } => {
                    let g = lease.generation();
                    return g;
                }
            };
            let gen = ticket.generation();
            let dec = ticket.reserve_gpu_slot(&GpuReservationRequest {
                consumer: GpuConsumerKind::ModelLoad,
                priority: GpuPriority::Foreground,
                resident_bytes,
                verified_peak_workspace_bytes: Some(64 * 1024 * 1024),
                fallback_workspace_bytes: 64 * 1024 * 1024,
                adds_model_session: true,
                allow_cpu_fallback: true,
                label: key.slot_label(),
            });
            assert!(matches!(dec, GpuAdmissionDecision::Granted { .. }));
            if let GpuAdmissionDecision::Granted { reservation_id } = dec {
                gpu.release(reservation_id, None);
            }
            ticket.finish_ready(resident_bytes, false);
            gen
        }
    }

    #[test]
    fn model_pool_key_distinguishes_weights_provider_and_options() {
        let k1 = ModelKey::build("neutral_gray", [1; 32], None, false, "RTX 4090", true);
        let k2 = ModelKey::build("neutral_gray", [2; 32], None, false, "RTX 4090", true);
        let k3 = ModelKey::build(
            "neutral_gray",
            [1; 32],
            Some([9; 32]),
            false,
            "RTX 4090",
            true,
        );
        let k4 = ModelKey::build("neutral_gray", [1; 32], None, true, "RTX 4090", true);
        let k5 = ModelKey::build_with_contract(
            "neutral_gray",
            [1; 32],
            None,
            "cuda",
            "RTX 4090",
            "tiled",
            true,
        );
        assert_ne!(k1, k2);
        assert_ne!(k1, k3);
        assert_ne!(k1, k4);
        assert_ne!(k1, k5);
        assert_ne!(
            k1,
            ModelKey::build("neutral_gray", [1; 32], None, false, "GPU-other", true)
        );
        assert_ne!(
            k1,
            ModelKey::build("neutral_gray", [1; 32], None, false, "RTX 4090", false)
        );
        assert_eq!(k1.runtime_digest, "pm-ort-runtime-v2");
        assert_eq!(k1.precision, "fp32");
        assert!(k1
            .slot_label()
            .starts_with("neutral_gray:cuda:RTX 4090:default:0101010101010101:"));
        for other in [&k2, &k3, &k4, &k5] {
            assert_ne!(k1.slot_label(), other.slot_label());
        }
        assert_eq!(
            k1.session_options_hash,
            [
                219, 204, 151, 194, 103, 210, 48, 83, 75, 127, 14, 24, 27, 0, 191, 142, 172, 158,
                87, 70, 252, 226, 45, 8, 173, 128, 251, 205, 58, 19, 255, 48,
            ]
        );
    }

    fn test_gpu() -> Arc<GlobalGpuBudgetCoordinator> {
        const GIB: u64 = 1024 * 1024 * 1024;
        Arc::new(GlobalGpuBudgetCoordinator::new(
            PhysicalDeviceKey {
                adapter_name: "Mock GPU".into(),
                backend: "cuda".into(),
                uuid: Some("GPU-mock-residency".into()),
                ..Default::default()
            },
            Arc::new(FixedProbe(Mutex::new(PhysicalVramSample {
                total_bytes: 12 * GIB,
                free_bytes: 10 * GIB,
                used_bytes: 2 * GIB,
            }))),
            None,
        ))
    }

    fn test_key(gpu: &GlobalGpuBudgetCoordinator, cpu: bool) -> ModelKey {
        ModelKey::build(
            "mock",
            [37; 32],
            None,
            cpu,
            &gpu.device_key().canonical_uuid_or_key(),
            true,
        )
    }

    fn reserve(ticket: &LoadingTicket<MockModel>, gpu: &GlobalGpuBudgetCoordinator) {
        let decision = ticket.reserve_gpu_slot(&GpuReservationRequest {
            consumer: GpuConsumerKind::ModelLoad,
            priority: GpuPriority::Foreground,
            resident_bytes: 128 * 1024 * 1024,
            verified_peak_workspace_bytes: Some(64 * 1024 * 1024),
            fallback_workspace_bytes: 64 * 1024 * 1024,
            adds_model_session: true,
            allow_cpu_fallback: true,
            label: "mock-load".into(),
        });
        let GpuAdmissionDecision::Granted { reservation_id } = decision else {
            panic!("expected mock budget admission");
        };
        gpu.release(reservation_id, None);
    }

    #[test]
    fn clients_share_cpu_residency_across_photos_and_active_leases_prevent_idle_trim() {
        let gpu = test_gpu();
        let manager = Arc::new(ModelManager::<MockModel>::default());
        let key = test_key(&gpu, true);
        let slot = Arc::new(Mutex::new(Some(MockModel {
            cpu: true,
            ..MockModel::gpu()
        })));
        let AcquireSlotOutcome::LoadOwner(ticket) =
            manager.acquire_or_begin_load(&key, Arc::clone(&slot), &gpu)
        else {
            panic!("first photo must own loading");
        };
        let first_photo = ticket.finish_running(128 * 1024 * 1024, true);
        let second_client = Arc::clone(&manager);
        let unused_slot = Arc::new(Mutex::new(None));
        let AcquireSlotOutcome::Hit {
            slot: second_slot,
            lease: second_photo,
            ..
        } = second_client.acquire_or_begin_load(&key, Arc::clone(&unused_slot), &gpu)
        else {
            panic!("second photo must reuse the resident model");
        };
        assert!(Arc::ptr_eq(&slot, &second_slot));
        assert!(unused_slot.lock().unwrap().is_none());
        assert_eq!(gpu.reclaim_hook_count(), 1);
        assert_eq!(manager.resident_count(), 1);
        assert_eq!(manager.unload_idle_models(&gpu), 0);
        assert!(!manager.mark_unloaded(&key, &gpu));
        drop(first_photo);
        assert_eq!(second_client.unload_idle_models(&gpu), 0);
        drop(second_photo);
        drop(second_client);

        let third_client = Arc::clone(&manager);
        let AcquireSlotOutcome::Hit {
            slot: third_slot,
            lease,
            ..
        } = third_client.acquire_or_begin_load(&key, unused_slot, &gpu)
        else {
            panic!("later photo must retain the same cross-photo residency");
        };
        assert!(Arc::ptr_eq(&slot, &third_slot));
        assert_eq!(gpu.snapshot().reserved_sessions, 0);
        assert_eq!(gpu.snapshot().ort_session_bytes, 0);
        assert_eq!(manager.evict_coldest_ready_for_device(&gpu), 0);
        drop(lease);
        assert_eq!(third_client.unload_idle_models(&gpu), 1);
        assert!(!slot.lock().unwrap().as_ref().unwrap().loaded);
    }

    #[test]
    fn reclaim_never_blocks_on_model_lock_and_model_calls_run_outside_metadata_and_budget_locks() {
        let manager = Arc::new(ModelManager::<MockModel>::default());
        struct LockOrderProbe(Weak<ModelManager<MockModel>>);
        impl PhysicalVramProbe for LockOrderProbe {
            fn probe(&self, _key: &PhysicalDeviceKey) -> Option<PhysicalVramSample> {
                let manager = self.0.upgrade().unwrap();
                assert!(
                    manager.inner.try_lock().is_ok(),
                    "budget operation under metadata lock"
                );
                const GIB: u64 = 1024 * 1024 * 1024;
                Some(PhysicalVramSample {
                    total_bytes: 12 * GIB,
                    free_bytes: 10 * GIB,
                    used_bytes: 2 * GIB,
                })
            }
        }
        let gpu = Arc::new(GlobalGpuBudgetCoordinator::new(
            PhysicalDeviceKey {
                uuid: Some("GPU-lock-order".into()),
                ..Default::default()
            },
            Arc::new(LockOrderProbe(Arc::downgrade(&manager))),
            None,
        ));
        let weak = Arc::downgrade(&manager);
        let gpu_for_check = Arc::clone(&gpu);
        let slot = Arc::new(Mutex::new(Some(MockModel {
            on_access: Some(Box::new(move || {
                let manager = weak.upgrade().unwrap();
                assert!(
                    manager.inner.try_lock().is_ok(),
                    "model operation under metadata lock"
                );
                let _ = gpu_for_check.snapshot();
            })),
            ..MockModel::gpu()
        })));
        let key = test_key(&gpu, false);
        let AcquireSlotOutcome::LoadOwner(ticket) =
            manager.acquire_or_begin_load(&key, Arc::clone(&slot), &gpu)
        else {
            panic!("expected loading ticket");
        };
        reserve(&ticket, &gpu);
        ticket.finish_ready(128 * 1024 * 1024, false);
        let AcquireSlotOutcome::Hit { lease, .. } =
            manager.acquire_or_begin_load(&key, Arc::new(Mutex::new(None)), &gpu)
        else {
            panic!("loaded/provider checks should hit");
        };
        drop(lease);
        let held = slot.lock().unwrap();
        assert_eq!(manager.evict_coldest_ready_for_device(&gpu), 0);
        assert!(!manager.mark_unloaded(&key, &gpu));
        assert_eq!(manager.resident_count(), 1);
        assert_eq!(gpu.snapshot().reserved_sessions, 1);
        drop(held);
        assert_eq!(manager.evict_coldest_ready_for_device(&gpu), 1);
        assert!(!slot.lock().unwrap().as_ref().unwrap().loaded);
        assert_eq!(gpu.snapshot().reserved_sessions, 0);
    }

    #[test]
    fn dropped_loading_ticket_releases_budget_and_wakes_waiter_into_new_generation() {
        use std::sync::mpsc;
        use std::time::Duration;

        let gpu = test_gpu();
        let manager = Arc::new(ModelManager::<MockModel>::default());
        let key = test_key(&gpu, false);
        let AcquireSlotOutcome::LoadOwner(ticket) =
            manager.acquire_or_begin_load(&key, Arc::new(Mutex::new(None)), &gpu)
        else {
            panic!("expected loading ticket");
        };
        reserve(&ticket, &gpu);
        let generation = ticket.generation();
        let (started_tx, started_rx) = mpsc::channel();
        let (result_tx, result_rx) = mpsc::channel();
        let waiter = {
            let manager = Arc::clone(&manager);
            let gpu = Arc::clone(&gpu);
            let key = key.clone();
            std::thread::spawn(move || {
                started_tx.send(()).unwrap();
                result_tx
                    .send(manager.acquire_or_begin_load(&key, Arc::new(Mutex::new(None)), &gpu))
                    .unwrap();
            })
        };
        started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(matches!(
            result_rx.recv_timeout(Duration::from_millis(25)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        let held_slot = Arc::clone(ticket.slot());
        let guard = held_slot.lock().unwrap();
        drop(ticket);
        let AcquireSlotOutcome::LoadOwner(retry) =
            result_rx.recv_timeout(Duration::from_secs(2)).unwrap()
        else {
            panic!("canceled owner's waiter must retry loading");
        };
        assert!(retry.generation() > generation);
        assert_eq!(gpu.snapshot().reserved_sessions, 0);
        assert_eq!(gpu.snapshot().ort_session_bytes, 0);
        drop(guard);
        drop(retry);
        waiter.join().unwrap();
        assert!(manager.inner.lock().unwrap().entries.is_empty());
    }

    #[test]
    fn unloaded_or_wrong_provider_session_is_reloaded_instead_of_reused() {
        for loaded in [false, true] {
            let gpu = test_gpu();
            let manager = Arc::new(ModelManager::<MockModel>::default());
            let key = test_key(&gpu, false);
            let old_slot = Arc::new(Mutex::new(Some(MockModel {
                loaded,
                cpu: true,
                ..MockModel::gpu()
            })));
            let AcquireSlotOutcome::LoadOwner(ticket) =
                manager.acquire_or_begin_load(&key, old_slot, &gpu)
            else {
                panic!("expected first owner");
            };
            let old_generation = ticket.generation();
            reserve(&ticket, &gpu);
            ticket.finish_ready(128 * 1024 * 1024, false);
            let replacement = Arc::new(Mutex::new(None));
            let AcquireSlotOutcome::LoadOwner(retry) =
                manager.acquire_or_begin_load(&key, Arc::clone(&replacement), &gpu)
            else {
                panic!("stale or mismatched provider must not hit");
            };
            assert!(retry.generation() > old_generation);
            assert!(Arc::ptr_eq(retry.slot(), &replacement));
            assert_eq!(gpu.snapshot().reserved_sessions, 0);
            assert_eq!(gpu.snapshot().ort_session_bytes, 0);
        }
    }

    #[test]
    fn actual_cpu_fallback_clears_reserved_gpu_bytes_for_running_and_prewarmed_models() {
        for prewarmed in [false, true] {
            let gpu = test_gpu();
            let manager = Arc::new(ModelManager::<MockModel>::default());
            let key = test_key(&gpu, false);
            let slot = Arc::new(Mutex::new(Some(MockModel {
                cpu: true,
                ..MockModel::gpu()
            })));
            let AcquireSlotOutcome::LoadOwner(ticket) =
                manager.acquire_or_begin_load(&key, Arc::clone(&slot), &gpu)
            else {
                panic!("expected first owner");
            };
            reserve(&ticket, &gpu);
            assert_eq!(gpu.snapshot().reserved_sessions, 1);
            let lease = if prewarmed {
                ticket.finish_ready(128 * 1024 * 1024, true);
                None
            } else {
                Some(ticket.finish_running(128 * 1024 * 1024, true))
            };
            assert_eq!(gpu.snapshot().reserved_sessions, 0);
            assert_eq!(gpu.snapshot().ort_session_bytes, 0);
            let AcquireSlotOutcome::Hit {
                slot: reused,
                lease: reused_lease,
                ..
            } = manager.acquire_or_begin_load(&key, Arc::new(Mutex::new(None)), &gpu)
            else {
                panic!("actual fallback remains a resident session");
            };
            assert!(Arc::ptr_eq(&slot, &reused));
            drop(reused_lease);
            drop(lease);
            assert_eq!(gpu.snapshot().reserved_sessions, 0);
            assert_eq!(gpu.snapshot().ort_session_bytes, 0);
            assert_eq!(manager.evict_coldest_ready_for_device(&gpu), 0);
            assert_eq!(manager.unload_idle_models(&gpu), 1);
        }
    }

    #[test]
    fn different_contracts_cannot_alias_a_slot_and_evict_an_active_model() {
        let gpu = test_gpu();
        let manager = Arc::new(ModelManager::<MockModel>::default());
        let prewarm = test_key(&gpu, false);
        let slot = Arc::new(Mutex::new(Some(MockModel::gpu())));
        let AcquireSlotOutcome::LoadOwner(ticket) =
            manager.acquire_or_begin_load(&prewarm, slot.clone(), &gpu)
        else { panic!("prewarm owner"); };
        reserve(&ticket, &gpu);
        ticket.finish_ready(128 * 1024 * 1024, false);
        let mut foreground = prewarm.clone();
        foreground.tiling_mode = "single_pass";
        let AcquireSlotOutcome::LoadOwner(ticket) =
            manager.acquire_or_begin_load(&foreground, slot.clone(), &gpu)
        else { panic!("different contract must load its own session"); };
        let foreground_slot = ticket.slot().clone();
        *foreground_slot.lock().unwrap() = Some(MockModel::gpu());
        reserve(&ticket, &gpu);
        let lease = ticket.finish_running(128 * 1024 * 1024, false);
        assert_eq!(manager.evict_coldest_ready_for_device(&gpu), 1);
        assert!(foreground_slot.lock().unwrap().as_ref().unwrap().loaded, "an idle alias must never unload an active model");
        assert_eq!(gpu.snapshot().reserved_sessions, 1);
        drop(lease);
        assert_eq!(manager.evict_coldest_ready_for_device(&gpu), 1);
        assert_eq!(gpu.snapshot().reserved_sessions, 0);
    }

    #[test]
    fn first_retouch_load_reclaims_analysis_residency_without_evicting_active_leases() {
        struct AnalysisMock(MockModel);
        impl ManagedModel for AnalysisMock {
            const RECLAIM_HOOK_ID: &'static str = "analysis_mock_model_pool";
            fn is_loaded(&self) -> bool { self.0.is_loaded() }
            fn is_cpu(&self) -> bool { self.0.is_cpu() }
            fn unload(&mut self) { self.0.unload(); }
        }
        const MIB: u64 = 1024 * 1024;
        let gpu = test_gpu();
        gpu.set_tier_override_for_test(Some(GpuBudgetTierConfig {
            global_session_cap: 12,
            ..GpuBudgetTierConfig::tier_16gb(16 * 1024 * MIB)
        }));
        let analysis = Arc::new(ModelManager::<AnalysisMock>::default());
        let retouch = Arc::new(ModelManager::<MockModel>::default());
        let mut slots = Vec::new();
        let mut active = None;
        for index in 0..13u8 {
            let mut key = test_key(&gpu, index == 12);
            key.actual_model_sha256 = [index; 32];
            let slot = Arc::new(Mutex::new(Some(AnalysisMock(MockModel {
                cpu: index == 12,
                ..MockModel::gpu()
            }))));
            let AcquireSlotOutcome::LoadOwner(ticket) =
                analysis.acquire_or_begin_load(&key, slot.clone(), &gpu)
            else { panic!("new analysis model must load"); };
            if index < 12 {
                let decision = ticket.reserve_gpu_slot(&GpuReservationRequest {
                    consumer: GpuConsumerKind::Analysis,
                    priority: GpuPriority::Foreground,
                    resident_bytes: 128 * MIB,
                    verified_peak_workspace_bytes: None,
                    fallback_workspace_bytes: 128 * MIB,
                    adds_model_session: true,
                    allow_cpu_fallback: false,
                    label: key.slot_label(),
                });
                let GpuAdmissionDecision::Granted { reservation_id } = decision
                else { panic!("analysis admission: {decision:?}"); };
                gpu.release(reservation_id, None);
            }
            if index == 0 {
                active = Some(ticket.finish_running(128 * MIB, false));
            } else {
                ticket.finish_ready(128 * MIB, index == 12);
            }
            slots.push(slot);
        }
        assert_eq!(gpu.snapshot().reserved_sessions, 12);
        let mut key = test_key(&gpu, false);
        key.preset_key = "first-retouch";
        let AcquireSlotOutcome::LoadOwner(ticket) = retouch.acquire_or_begin_load(
            &key, Arc::new(Mutex::new(None)), &gpu,
        ) else { panic!("first retouch must load"); };
        reserve(&ticket, &gpu);
        assert_eq!(gpu.reclaim_hook_count(), 2);
        assert_eq!(gpu.snapshot().reserved_sessions, 12);
        assert_eq!(gpu.snapshot().ort_session_bytes, 12 * 128 * MIB);
        assert!(slots[0].lock().unwrap().as_ref().unwrap().is_loaded());
        assert!(!slots[1].lock().unwrap().as_ref().unwrap().is_loaded());
        assert!(slots[12].lock().unwrap().as_ref().unwrap().is_loaded());
        drop(ticket);
        drop(active);
        assert_eq!(analysis.unload_idle_models(&gpu), 12);
        assert_eq!(gpu.snapshot().reserved_sessions, 0);
        assert_eq!(gpu.snapshot().ort_session_bytes, 0);
    }

    #[test]
    fn full_pool_hit_slot9_plus_reuses_without_spurious_eviction_or_cpu_fallback() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;
        let gpu_key = PhysicalDeviceKey {
            adapter_name: "Test 12G".into(),
            backend: "cuda".into(),
            uuid: Some("GPU-aaaa-1111".into()),
            ..Default::default()
        };
        let gpu = Arc::new(GlobalGpuBudgetCoordinator::new(
            gpu_key.clone(),
            Arc::new(FixedProbe(Mutex::new(PhysicalVramSample {
                total_bytes: 12 * GIB,
                free_bytes: 10 * GIB,
                used_bytes: 2 * GIB,
            }))),
            None,
        ));
        gpu.set_tier_override_for_test(Some(GpuBudgetTierConfig {
            global_session_cap: 8,
            ..GpuBudgetTierConfig::tier_12gb(12 * GIB)
        }));
        assert_eq!(gpu.snapshot().global_session_cap, 8);

        let pool = Arc::new(ModelManager::<MockModel>::default());
        let uuid = gpu_key.canonical_uuid_or_key();
        // Fill all 8 session slots.
        let mut keys = Vec::new();
        for i in 0u8..8 {
            let k = ModelKey::build_with_contract(
                "blemish",
                [i + 1; 32],
                None,
                "cuda",
                &uuid,
                "single_pass",
                true,
            );
            pool.insert_ready_slot_for_test(k.clone(), 128 * MIB, &gpu);
            keys.push(k);
        }
        assert_eq!(pool.resident_count(), 8);
        assert_eq!(gpu.snapshot().reserved_sessions, 8);
        assert!(gpu.reclaim_hook_count() >= 1);

        // Slot #9 reuse of an already-resident key MUST hit pool and reserve workspace only (no eviction!)
        let hit_key = &keys[0];
        let outcome = pool.acquire_or_begin_load(hit_key, Arc::new(Mutex::new(None)), &gpu);
        let AcquireSlotOutcome::Hit { lease, .. } = outcome else {
            panic!("expected pool hit at 8/8 full pool");
        };
        let ws_dec = gpu.try_acquire(&GpuReservationRequest {
            consumer: GpuConsumerKind::ModelLoad,
            priority: GpuPriority::Foreground,
            resident_bytes: 0,
            verified_peak_workspace_bytes: Some(128 * MIB),
            fallback_workspace_bytes: 128 * MIB,
            adds_model_session: false,
            allow_cpu_fallback: true,
            label: "slot9-reuse-ws".into(),
        });
        assert!(matches!(ws_dec, GpuAdmissionDecision::Granted { .. }));
        if let GpuAdmissionDecision::Granted { reservation_id } = ws_dec {
            gpu.release(reservation_id, None);
        }
        drop(lease);
        assert_eq!(pool.resident_count(), 8);
        assert_eq!(gpu.snapshot().reserved_sessions, 8);

        // Requesting a 9th genuinely new model MUST trigger reentrant LRU eviction of coldest Ready slot
        // and stay on GPU instead of falling back to CPU!
        let k9 = ModelKey::build_with_contract(
            "flw",
            [99; 32],
            None,
            "cuda",
            &uuid,
            "single_pass",
            true,
        );
        pool.insert_ready_slot_for_test(k9.clone(), 128 * MIB, &gpu);
        assert_eq!(pool.resident_count(), 8);
        assert_eq!(gpu.snapshot().reserved_sessions, 8);
        // keys[0] was recently reused, so keys[1] was coldest and must have been evicted
        assert!(pool.acquire_slot(&keys[1]).is_none());
        assert!(pool.acquire_slot(&keys[0]).is_some());
        assert!(pool.acquire_slot(&k9).is_some());
    }

    #[test]
    fn concurrent_same_key_single_flight_and_cancel_leaves_zero_ghost_bytes() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;
        let gpu_key = PhysicalDeviceKey {
            adapter_name: "Test GPU".into(),
            backend: "cuda".into(),
            uuid: Some("GPU-bbbb-2222".into()),
            ..Default::default()
        };
        let gpu = Arc::new(GlobalGpuBudgetCoordinator::new(
            gpu_key.clone(),
            Arc::new(FixedProbe(Mutex::new(PhysicalVramSample {
                total_bytes: 12 * GIB,
                free_bytes: 10 * GIB,
                used_bytes: 2 * GIB,
            }))),
            None,
        ));
        let pool = Arc::new(ModelManager::<MockModel>::default());
        let uuid = gpu_key.canonical_uuid_or_key();
        let key = ModelKey::build_with_contract(
            "qyg",
            [42; 32],
            None,
            "cuda",
            &uuid,
            "single_pass",
            true,
        );

        // Winner acquires Loading ticket, reserves GPU slot, then cancels -> 0 ghost bytes!
        {
            let AcquireSlotOutcome::LoadOwner(ticket) =
                pool.acquire_or_begin_load(&key, Arc::new(Mutex::new(None)), &gpu)
            else {
                panic!("expected LoadOwner");
            };
            let dec = ticket.reserve_gpu_slot(&GpuReservationRequest {
                consumer: GpuConsumerKind::ModelLoad,
                priority: GpuPriority::Foreground,
                resident_bytes: 256 * MIB,
                verified_peak_workspace_bytes: Some(64 * MIB),
                fallback_workspace_bytes: 64 * MIB,
                adds_model_session: true,
                allow_cpu_fallback: true,
                label: key.slot_label(),
            });
            let GpuAdmissionDecision::Granted { reservation_id } = dec else {
                panic!("expected grant");
            };
            assert_eq!(gpu.snapshot().reserved_sessions, 1);
            assert_eq!(gpu.snapshot().ort_session_bytes, 256 * MIB);
            gpu.release(reservation_id, None);
            ticket.cancel();
        }
        assert_eq!(pool.resident_count(), 0);
        assert_eq!(gpu.snapshot().reserved_sessions, 0);
        assert_eq!(gpu.snapshot().ort_session_bytes, 0);

        // Concurrent threads for same key -> exactly 1 LoadOwner and 1 Condvar waiter turning into Hit
        let AcquireSlotOutcome::LoadOwner(ticket) =
            pool.acquire_or_begin_load(&key, Arc::new(Mutex::new(None)), &gpu)
        else {
            panic!("expected first LoadOwner");
        };
        let pool2 = Arc::clone(&pool);
        let gpu2 = Arc::clone(&gpu);
        let key2 = key.clone();
        let handle = std::thread::spawn(move || {
            pool2.acquire_or_begin_load(&key2, Arc::new(Mutex::new(None)), &gpu2)
        });
        std::thread::sleep(std::time::Duration::from_millis(25));
        *ticket.slot().lock().unwrap() = Some(MockModel::gpu());
        let dec = ticket.reserve_gpu_slot(&GpuReservationRequest {
            consumer: GpuConsumerKind::ModelLoad,
            priority: GpuPriority::Foreground,
            resident_bytes: 200 * MIB,
            verified_peak_workspace_bytes: Some(64 * MIB),
            fallback_workspace_bytes: 64 * MIB,
            adds_model_session: true,
            allow_cpu_fallback: true,
            label: key.slot_label(),
        });
        assert!(matches!(dec, GpuAdmissionDecision::Granted { .. }));
        if let GpuAdmissionDecision::Granted { reservation_id } = dec {
            gpu.release(reservation_id, None);
        }
        let lease1 = ticket.finish_running(200 * MIB, false);
        let waiter_outcome = handle.join().unwrap();
        let AcquireSlotOutcome::Hit { lease: lease2, .. } = waiter_outcome else {
            panic!("concurrent waiter must hit single-flight loaded slot");
        };
        assert_eq!(gpu.snapshot().reserved_sessions, 1);
        assert_eq!(gpu.snapshot().ort_session_bytes, 200 * MIB);

        // Active leases block eviction cleanly (`Running`), dropping both marks `Ready` and allows eviction.
        assert_eq!(pool.evict_coldest_ready_for_device(&gpu), 0);
        drop(lease1);
        assert_eq!(pool.evict_coldest_ready_for_device(&gpu), 0);
        drop(lease2);
        assert_eq!(pool.evict_coldest_ready_for_device(&gpu), 1);
        assert_eq!(gpu.snapshot().reserved_sessions, 0);
        assert_eq!(gpu.snapshot().ort_session_bytes, 0);
    }

    #[test]
    fn generation_safety_prevents_resurrection_on_late_drop() {
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: u64 = 1024 * 1024;
        let gpu_key = PhysicalDeviceKey {
            adapter_name: "Test GPU".into(),
            backend: "cuda".into(),
            uuid: Some("GPU-cccc-3333".into()),
            ..Default::default()
        };
        let gpu = Arc::new(GlobalGpuBudgetCoordinator::new(
            gpu_key.clone(),
            Arc::new(FixedProbe(Mutex::new(PhysicalVramSample {
                total_bytes: 12 * GIB,
                free_bytes: 10 * GIB,
                used_bytes: 2 * GIB,
            }))),
            None,
        ));
        let pool = Arc::new(ModelManager::<MockModel>::default());
        let key = ModelKey::build_with_contract(
            "textured",
            [7; 32],
            None,
            "cuda",
            &gpu_key.canonical_uuid_or_key(),
            "single_pass",
            true,
        );
        let old_gen = pool.insert_ready_slot_for_test(key.clone(), 128 * MIB, &gpu);
        // Simulate eviction transitioning slot to Evicting -> Unloaded
        assert!(gpu.transition_slot_if_generation(
            &key.slot_label(),
            old_gen,
            GpuModelSlotState::Evicting,
            128 * MIB
        ));
        // Late `Ready` transition under `Evicting` MUST be rejected
        assert!(!gpu.transition_slot_if_generation(
            &key.slot_label(),
            old_gen,
            GpuModelSlotState::Ready,
            128 * MIB
        ));
        assert!(gpu.transition_slot_if_generation(
            &key.slot_label(),
            old_gen,
            GpuModelSlotState::Unloaded,
            0
        ));
        assert_eq!(gpu.snapshot().reserved_sessions, 0);
        assert_eq!(gpu.snapshot().ort_session_bytes, 0);
    }
}
