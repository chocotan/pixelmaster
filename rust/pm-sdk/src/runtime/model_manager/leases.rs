use super::*;
use pm_render_contract::gpu_budget::{GpuAdmissionDecision, GpuReservationRequest};

impl<M: ManagedModel> PoolSlotLease<M> {
    #[cfg(test)]
    pub(super) fn generation(&self) -> u64 {
        self.generation
    }
}

impl<M: ManagedModel> Drop for PoolSlotLease<M> {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        let transition_ready = {
            let mut inner = self.pool.inner.lock().unwrap_or_else(|p| p.into_inner());
            let mut notify_args = None;
            if let Some(entry) = inner.entries.get_mut(&self.key) {
                if entry.generation != self.generation {
                    return;
                }
                entry.leases = entry.leases.saturating_sub(1);
                if entry.leases == 0 && entry.state == GpuModelSlotState::Running {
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

impl<M: ManagedModel> LoadingTicket<M> {
    #[cfg(test)]
    pub(super) fn generation(&self) -> u64 {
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

    pub fn finish_running(mut self, resident_bytes: u64, actual_cpu: bool) -> PoolSlotLease<M> {
        self.publish(resident_bytes, actual_cpu, GpuModelSlotState::Running);
        PoolSlotLease {
            pool: Arc::clone(&self.pool),
            key: self.key.clone(),
            generation: self.generation,
            gpu: Arc::clone(&self.gpu),
            released: false,
        }
    }

    pub fn finish_ready(mut self, resident_bytes: u64, actual_cpu: bool) {
        self.publish(resident_bytes, actual_cpu, GpuModelSlotState::Ready);
    }

    fn publish(&mut self, bytes: u64, cpu: bool, state: GpuModelSlotState) {
        self.completed = true;
        // Keep Loading exclusive until the budget is published. A CPU fallback releases its GPU reservation.
        let (gpu_state, gpu_bytes) = if cpu {
            (GpuModelSlotState::Unloaded, 0)
        } else {
            (state, bytes)
        };
        self.gpu.transition_slot_if_generation(
            &self.slot_label,
            self.generation,
            gpu_state,
            gpu_bytes,
        );
        let mut inner = self.pool.inner.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(entry) = inner
            .entries
            .get_mut(&self.key)
            .filter(|e| e.generation == self.generation)
        {
            entry.resident_bytes = bytes;
            entry.cpu = cpu;
            entry.leases = usize::from(state == GpuModelSlotState::Running);
            entry.state = state;
            touch_lru_locked(&mut inner.lru, &self.key);
        }
        self.pool.cvar.notify_all();
    }

    pub fn cancel(mut self) {
        self.abort();
    }

    fn abort(&mut self) {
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
        self.abort();
    }
}
