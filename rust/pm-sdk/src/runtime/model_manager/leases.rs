use super::*;
use pm_render_contract::gpu_budget::{GpuAdmissionDecision, GpuBudgetCoordinator, GpuReservationRequest};
use std::sync::atomic::Ordering;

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
        let mut drain = None;
        let transition_ready = {
            let mut inner = self.pool.inner.lock().unwrap_or_else(|p| p.into_inner());
            let mut notify_args = None;
            if let Some(entry) = inner.entries.get_mut(&self.key) {
                if entry.generation != self.generation {
                    return;
                }
                entry.leases = entry.leases.saturating_sub(1);
                if entry.leases == 0 && (entry.state == GpuModelSlotState::Evicting
                    || (!entry.cpu && entry.device_generation != self.gpu.device_generation())) {
                    entry.state = GpuModelSlotState::Evicting;
                    drain = Some((entry.slot.clone(), entry.slot_label.clone(), entry.cpu));
                }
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
        if let Some((slot, label, cpu)) = drain {
            if let Ok(mut guard) = slot.try_lock() {
                if let Some(model) = guard.as_mut() { model.unload(); }
            }
            if !cpu {
                self.gpu.transition_slot_if_generation(&label, self.generation, GpuModelSlotState::Unloaded, 0);
            }
            let mut inner = self.pool.inner.lock().unwrap_or_else(|p| p.into_inner());
            if inner.entries.get(&self.key).is_some_and(|e| e.generation == self.generation) {
                inner.entries.remove(&self.key);
                inner.lru.retain(|k| k != &self.key);
            }
            self.pool.cvar.notify_all();
        }
        self.gpu.trace_model("lease_drop", &self.key, self.generation, None);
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
        self.reserve_gpu_slot_with_transfer(request, 0)
    }

    pub(crate) fn reserve_gpu_slot_with_transfer(&self, request: &GpuReservationRequest, transfer_bytes: u64) -> GpuAdmissionDecision {
        if self.key.is_cpu() || self.device_generation != self.gpu.device_generation() {
            return GpuAdmissionDecision::Rejected { reason: "invalid CPU or stale device GPU slot".into() };
        }
        let device = self.gpu.device_key();
        if self.key.ep.eq_ignore_ascii_case("cuda") && device.physical_uuid().is_none()
            && (device.backend.starts_with("wgpu-") || device == &Default::default()) {
            let reason = "no verified renderer UUID for CUDA model".to_string();
            self.gpu.trace_model("missing_device", &self.key, self.generation, None);
            return if request.allow_cpu_fallback {
                GpuAdmissionDecision::DegradeToCpu { reason }
            } else {
                GpuAdmissionDecision::Rejected { reason }
            };
        }
        self.pool.ensure_reclaim_hook(&self.gpu);
        let decision = self.gpu.try_acquire_inner(request, Some((&self.slot_label, self.generation)), transfer_bytes);
        if let GpuAdmissionDecision::Granted { reservation_id } = &decision {
            self.reservation.store(*reservation_id, Ordering::Release);
        }
        decision
    }

    /// Compatibility entry point for callers that expect publication to succeed.
    pub fn finish_running(self, resident_bytes: u64, actual_cpu: bool) -> PoolSlotLease<M> {
        self.finish_running_checked(resident_bytes, actual_cpu)
            .expect("model load rolled back instead of acquiring a lease")
    }

    pub fn finish_running_checked(
        mut self,
        resident_bytes: u64,
        actual_cpu: bool,
    ) -> anyhow::Result<PoolSlotLease<M>> {
        self.publish(resident_bytes, actual_cpu, GpuModelSlotState::Running)?;
        Ok(PoolSlotLease {
            pool: Arc::clone(&self.pool),
            key: self.key.clone(),
            generation: self.generation,
            gpu: Arc::clone(&self.gpu),
            released: false,
        })
    }

    pub fn finish_ready(self, resident_bytes: u64, actual_cpu: bool) {
        let _ = self.finish_ready_checked(resident_bytes, actual_cpu);
    }

    pub fn finish_ready_checked(mut self, resident_bytes: u64, actual_cpu: bool) -> anyhow::Result<()> {
        self.publish(resident_bytes, actual_cpu, GpuModelSlotState::Ready)
    }

    pub(crate) fn check_device_generation(&self) -> anyhow::Result<()> {
        anyhow::ensure!(self.key.is_cpu() || self.gpu.device_generation() == self.device_generation,
            "device lost during model load");
        Ok(())
    }

    fn publish(&mut self, bytes: u64, cpu: bool, state: GpuModelSlotState) -> anyhow::Result<()> {
        let ep = if cpu { "cpu" } else { self.key.ep };
        let verified = self.slot.try_lock().is_ok_and(|slot| {
            slot.as_ref().is_some_and(|model| model.is_loaded() && model.matches_provider(ep))
        });
        anyhow::ensure!(verified && (!self.key.is_cpu() || cpu),
            "model session not loaded or provider does not match {ep}");

        // Keep the original Loading claim intact until commit so Drop can roll back any error.
        let fallback = cpu && !self.key.is_cpu();
        if !self.key.is_cpu() {
            self.check_device_generation()?;
            let id = self.reservation.load(Ordering::Acquire);
            let (gpu_state, gpu_bytes) = if cpu { (GpuModelSlotState::Unloaded, 0) } else { (state, bytes) };
            anyhow::ensure!(id != 0 && self.gpu.transition_slot_if_generation(
                &self.slot_label, self.generation, gpu_state, gpu_bytes,
            ), "GPU model slot reservation lost during load");
            if cpu { self.gpu.release(id, None); }
        }

        let target = if fallback { self.key.cpu_fallback() } else { self.key.clone() };
        let mut inner = self.pool.inner.lock().unwrap_or_else(|p| p.into_inner());
        self.check_device_generation()?;
        anyhow::ensure!(inner.entries.get(&self.key).is_some_and(|entry| {
            entry.generation == self.generation && entry.state == GpuModelSlotState::Loading
        }), "model loading claim lost");
        anyhow::ensure!(!fallback || !inner.entries.contains_key(&target),
            "CPU fallback slot already occupied");
        let mut entry = inner.entries.remove(&self.key).unwrap();
        if fallback {
            entry.slot_label = target.slot_label();
        }
        entry.resident_bytes = bytes;
        entry.cpu = cpu;
        entry.leases = usize::from(state == GpuModelSlotState::Running);
        entry.state = state;
        self.key = target;
        inner.entries.insert(self.key.clone(), entry);
        touch_lru_locked(&mut inner.lru, &self.key);
        self.completed = true;
        self.pool.cvar.notify_all();
        drop(inner);
        self.gpu.trace_model("publish", &self.key, self.generation, Some(ep));
        Ok(())
    }

    pub fn cancel(mut self) {
        self.abort();
    }

    fn abort(&mut self) {
        if self.completed {
            return;
        }
        self.completed = true;
        // Keep the Loading claim until teardown and rollback finish. A caller may
        // still hold the slot mutex when cancelling, so never block on that mutex.
        if let Ok(mut guard) = self.slot.try_lock() {
            if let Some(model) = guard.as_mut() { model.unload(); }
        }
        let reservation = self.reservation.load(Ordering::Acquire);
        if reservation != 0 {
            self.gpu.release(reservation, None);
            self.gpu.transition_slot_if_generation(
                &self.slot_label, self.generation, GpuModelSlotState::Unloaded, 0,
            );
        }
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
    }
}

impl<M: ManagedModel> Drop for LoadingTicket<M> {
    fn drop(&mut self) {
        self.abort();
    }
}
