//! Shared model-session residency, single-flight loading, active leases, and budget-aware LRU.
//!
//! Retouch and analysis use typed adapters over this shared resource owner.

use super::GlobalGpuBudgetCoordinator;
mod key;
mod leases;
mod reclaim;
#[cfg(test)]
mod tests;

pub use key::ModelKey;
use pm_render_contract::gpu_budget::GpuModelSlotState;
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex};

/// Model operations needed for residency; construction and execution remain with the caller.
pub trait ManagedModel: Send + 'static {
    /// Stable budget-reclaim namespace; retouch preserves its existing hook identifier.
    const RECLAIM_HOOK_ID: &'static str;

    fn is_loaded(&self) -> bool;
    fn is_cpu(&self) -> bool;
    fn unload(&mut self);
}

struct PooledModelEntry<M: ManagedModel> {
    slot: Arc<Mutex<Option<M>>>,
    resident_bytes: u64,
    slot_label: String,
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

fn touch_lru_locked(lru: &mut VecDeque<ModelKey>, key: &ModelKey) {
    if let Some(pos) = lru.iter().position(|k| k == key) {
        lru.remove(pos);
    }
    lru.push_back(key.clone());
}

impl<M: ManagedModel> ModelManager<M> {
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
                            let slot = if inner
                                .entries
                                .values()
                                .any(|entry| Arc::ptr_eq(&entry.slot, &new_slot))
                            {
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
                        return Ok(AcquireSlotOutcome::Hit { slot, lease });
                    }

                    // Stale unloaded handle found under `entries`; purge cleanly & retry.
                    lease.released = true;
                    {
                        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
                        if let Some(entry) = inner
                            .entries
                            .get_mut(key)
                            .filter(|e| e.generation == generation)
                        {
                            entry.leases = entry.leases.saturating_sub(1);
                            if entry.leases == 0 {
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
}
