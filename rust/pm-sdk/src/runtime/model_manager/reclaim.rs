use super::*;
use pm_render_contract::gpu_budget::GpuBudgetCoordinator;
use std::sync::Weak;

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

    /// Reclaim only idle GPU slots belonging to the requesting device.
    pub(super) fn evict_coldest_ready_for_device(&self, gpu: &GlobalGpuBudgetCoordinator) -> usize {
        let target_uuid = gpu.device_key().canonical_uuid_or_key();
        let candidate = {
            let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            inner.lru.iter().filter_map(|key| {
                let entry = inner.entries.get(key)?;
                (!entry.cpu && entry.idle() && key.device_uuid == target_uuid)
                    .then_some((key, entry))
            }).min_by_key(|(_, entry)| (entry.device_generation == gpu.device_generation(), !entry.speculative))
                .map(|(key, entry)| (key.clone(), entry.generation))
        };
        usize::from(candidate.is_some_and(|(key, generation)| self.evict(&key, generation, gpu)))
    }

    #[cfg(test)]
    pub(super) fn mark_unloaded(&self, key: &ModelKey, gpu: &GlobalGpuBudgetCoordinator) -> bool {
        let generation = self
            .inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entries
            .get(key)
            .map(|e| e.generation);
        generation.is_some_and(|generation| self.evict(key, generation, gpu))
    }

    // Candidates can be reloaded between the LRU snapshot and the eviction claim.
    fn evict(&self, key: &ModelKey, generation: u64, gpu: &GlobalGpuBudgetCoordinator) -> bool {
        if !key.is_cpu() && key.device_uuid != gpu.device_key().canonical_uuid_or_key() {
            return false;
        }
        let (slot, label, cpu) = {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            let Some(entry) = inner.entries.get_mut(key) else {
                return false;
            };
            if entry.generation != generation || !entry.idle() {
                return false;
            }
            entry.state = GpuModelSlotState::Evicting;
            (Arc::clone(&entry.slot), entry.slot_label.clone(), entry.cpu)
        };
        // ORT calls and ledger transitions never run under the pool metadata lock.
        let unlocked = if let Ok(mut guard) = slot.try_lock() {
            if let Some(model) = guard.as_mut() {
                model.unload();
            }
            true
        } else {
            false
        };
        if unlocked && !cpu {
            gpu.transition_slot_if_generation(&label, generation, GpuModelSlotState::Unloaded, 0);
        }
        let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let Some(entry) = inner.entries.get_mut(key) else {
            return false;
        };
        if entry.generation != generation || entry.state != GpuModelSlotState::Evicting {
            return false;
        }
        if unlocked {
            inner.entries.remove(key);
            inner.lru.retain(|k| k != key);
        } else {
            entry.state = GpuModelSlotState::Ready;
        }
        self.cvar.notify_all();
        unlocked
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
                    (entry.cpu && entry.idle())
                        .then(|| (key.clone(), entry.generation, entry.resident_bytes))
                })
                .collect();
            (bytes, candidates)
        };
        let mut unloaded = 0;
        for (key, generation, resident_bytes) in candidates {
            if bytes <= budget {
                break;
            }
            if self.evict(&key, generation, gpu) {
                bytes = bytes.saturating_sub(resident_bytes);
                unloaded += 1;
            }
        }
        unloaded
    }

    /// Reclaim all idle (not locked by active render/export) pooled sessions on idle trim or pressure.
    pub fn unload_idle_models(&self, gpu: &GlobalGpuBudgetCoordinator) -> usize {
        self.unload_idle_matching(gpu, |_| true)
    }

    pub(super) fn has_stale_device_generation(&self, device_uuid: &str, current_gen: u64) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        inner.entries.iter().any(|(key, entry)| {
            !entry.cpu
                && entry.idle()
                && key.device_uuid == device_uuid
                && entry.device_generation != current_gen
        })
    }

    /// Immediately isolate and evict all idle GPU slots belonging to superseded device generations.
    pub fn unload_stale_device_generation(&self, gpu: &GlobalGpuBudgetCoordinator) -> usize {
        let target_uuid = gpu.device_key().canonical_uuid_or_key();
        let current_gen = gpu.device_generation();
        let candidates: Vec<_> = {
            let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            inner
                .lru
                .iter()
                .filter_map(|key| {
                    let entry = inner.entries.get(key)?;
                    (!entry.cpu
                        && entry.idle()
                        && key.device_uuid == target_uuid
                        && entry.device_generation != current_gen)
                        .then(|| (key.clone(), entry.generation))
                })
                .collect()
        };
        candidates
            .into_iter()
            .filter(|(key, generation)| self.evict(key, *generation, gpu))
            .count()
    }

    pub(crate) fn unload_idle_matching(
        &self,
        gpu: &GlobalGpuBudgetCoordinator,
        matches: impl Fn(&M) -> bool,
    ) -> usize {
        let candidates: Vec<_> = {
            let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            inner
                .lru
                .iter()
                .filter_map(|key| {
                    let entry = inner.entries.get(key)?;
                    entry.idle().then(|| (key.clone(), entry.generation, entry.slot.clone()))
                })
                .collect()
        };
        candidates
            .into_iter()
            .filter(|(key, generation, slot)| {
                // Release the model lock before evict rechecks generation and active leases.
                let selected = slot.try_lock().is_ok_and(|model| model.as_ref().is_none_or(&matches));
                selected && self.evict(key, *generation, gpu)
            })
            .count()
    }
}

impl<M: ManagedModel> PooledModelEntry<M> {
    fn idle(&self) -> bool {
        self.leases == 0 && self.state == GpuModelSlotState::Ready
    }
}
