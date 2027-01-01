use super::{GlobalGpuBudgetCoordinator, PhysicalVramSample};
use pm_render_contract::gpu_budget::{
    peak_reservation_bytes, GpuAdmissionDecision, GpuBudgetCoordinator, GpuBudgetSnapshot, GpuBudgetTierConfig,
    GpuConsumerKind, GpuModelSlotState, GpuOwnerFootprint, GpuPriority, GpuReservationRequest,
};
use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;

pub type ReclaimHook = Arc<dyn Fn() + Send + Sync>;
pub type ProgressReclaimHook = Arc<dyn Fn() -> usize + Send + Sync>;

pub(super) const DEFAULT_LEGACY_OWNER_ID: &str = "__legacy_default__";

#[derive(Clone)]
pub(super) struct RegisteredReclaimHook {
    pub(super) id: Option<String>,
    pub(super) hook: ProgressReclaimHook,
}

#[derive(Clone, Debug)]
pub(super) struct SlotLedgerEntry {
    pub(super) state: GpuModelSlotState,
    pub(super) generation: u64,
    pub(super) resident_bytes: u64,
}

#[derive(Clone, Debug)]
pub(super) struct ActiveReservation {
    pub(super) resident_bytes: u64,
    pub(super) workspace_bytes: u64,
    pub(super) transfer_bytes: u64,
    pub(super) adds_model_session: bool,
    pub(super) priority: GpuPriority,
    pub(super) consumer: GpuConsumerKind,
    pub(super) exclusive: bool,
    pub(super) thread: std::thread::ThreadId,
}

#[derive(Default)]
pub(super) struct LedgerState {
    pub(super) wgpu_working_set_bytes: u64,
    pub(super) wgpu_idle_pool_bytes: u64,
    pub(super) ort_session_bytes: u64,
    pub(super) active_workspace_bytes: u64,
    pub(super) cuda_context_bytes: u64,
    pub(super) pipeline_build_bytes: u64,
    pub(super) pm_ai_bytes: u64,
    pub(super) staging_bytes: u64,
    pub(super) reserved_sessions: usize,
    pub(super) ledger_peak_bytes: u64,
    pub(super) physical_used_peak_bytes: u64,
    pub(super) next_id: u64,
    pub(super) reservations: HashMap<u64, ActiveReservation>,
    pub(super) slot_states: HashMap<String, SlotLedgerEntry>,
    pub(super) owners: HashMap<String, GpuOwnerFootprint>,
    pub(super) pending_pools: HashMap<String, u64>,
    pub(super) verified_shape_peaks: HashMap<(String, String), u64>,
    pub(super) reclaim_hooks: Vec<RegisteredReclaimHook>,
    pub(super) engine_evict_hooks: HashMap<String, ProgressReclaimHook>,
}

impl LedgerState {
    // Once a loading slot is published the next sample includes its residency.
    // Workspaces without a materialization signal remain commitments until release.
    pub(super) fn pending_bytes(&self) -> u64 {
        self.reservations.values().map(|r| {
            r.resident_bytes.saturating_add(r.workspace_bytes).saturating_add(r.transfer_bytes)
        }).chain(self.slot_states.values()
            .filter(|s| s.state == GpuModelSlotState::Loading).map(|s| s.resident_bytes))
            .chain(self.pending_pools.values().copied()).fold(0, u64::saturating_add)
    }

    pub(super) fn check_growth(&self, delta: u64, physical_delta: u64, tier: &GpuBudgetTierConfig,
        sample: Option<PhysicalVramSample>, headroom: u64) -> Result<(), String> {
        self.check_growth_with_floor(delta, physical_delta, tier, sample, headroom, None)
    }

    pub(super) fn check_growth_with_floor(
        &self,
        delta: u64,
        physical_delta: u64,
        tier: &GpuBudgetTierConfig,
        sample: Option<PhysicalVramSample>,
        headroom: u64,
        floor_override: Option<u64>,
    ) -> Result<(), String> {
        let cap = tier.app_cap_bytes.saturating_sub(headroom);
        let total = self.total_bytes();
        if delta > cap.saturating_sub(total) || total > cap {
            return Err(format!("{} GPU ledger {} + {} exceeds cap {} (headroom {})",
                tier.tier_name, total, delta, cap, headroom));
        }
        if let Some(s) = sample {
            let pending = self.pending_bytes();
            let base_floor = floor_override.unwrap_or(tier.min_physical_free_bytes);
            let floor = base_floor.saturating_add(headroom);
            if s.free_bytes < floor.saturating_add(pending).saturating_add(physical_delta) {
                return Err(format!("physical free {} < pending {} + new {} + floor {}",
                    s.free_bytes, pending, physical_delta, floor));
            }
        }
        Ok(())
    }

    pub(super) fn recompute_component_aggregates(&mut self) {
        let mut wgpu_work = 0u64;
        let mut wgpu_idle = 0u64;
        let mut pipe = 0u64;
        let mut cuda_ctx = 0u64;
        let mut pm_ai = 0u64;
        let mut staging = 0u64;
        let mut owner_ort = 0u64;
        let mut owner_ws = 0u64;
        for owner in self.owners.values() {
            wgpu_work = wgpu_work.saturating_add(owner.wgpu_working_set_bytes);
            wgpu_idle = wgpu_idle.saturating_add(owner.wgpu_idle_pool_bytes);
            pipe = pipe.saturating_add(owner.pipeline_build_bytes);
            cuda_ctx = cuda_ctx.saturating_add(owner.cuda_context_bytes);
            pm_ai = pm_ai.saturating_add(owner.pm_ai_bytes);
            staging = staging.saturating_add(owner.staging_bytes);
            owner_ort = owner_ort.saturating_add(owner.ort_session_bytes);
            owner_ws = owner_ws.saturating_add(owner.active_workspace_bytes);
        }

        let mut slot_ort = 0u64;
        let mut slot_count = 0usize;
        for slot in self.slot_states.values() {
            if slot.state.counts_toward_budget() {
                slot_ort = slot_ort.saturating_add(slot.resident_bytes);
                slot_count += 1;
            }
        }

        let mut res_ort = 0u64;
        let mut res_sessions = 0usize;
        let mut res_ws = 0u64;
        for res in self.reservations.values() {
            if res.adds_model_session {
                res_ort = res_ort.saturating_add(res.resident_bytes);
                res_sessions += 1;
            }
            res_ws = res_ws.saturating_add(res.workspace_bytes);
            staging = staging.saturating_add(res.transfer_bytes);
        }

        self.wgpu_working_set_bytes = wgpu_work;
        self.wgpu_idle_pool_bytes = wgpu_idle;
        self.pipeline_build_bytes = pipe;
        self.cuda_context_bytes = cuda_ctx;
        self.pm_ai_bytes = pm_ai;
        self.staging_bytes = staging;
        self.ort_session_bytes = slot_ort.saturating_add(res_ort).saturating_add(owner_ort);
        self.reserved_sessions = slot_count.saturating_add(res_sessions);
        // Roll pm-ai & staging into `active_workspace_bytes` so `GpuBudgetSnapshot::total_ledger_bytes`
        // accurately accounts all non-session GPU buffers without breaking snapshot fields.
        self.active_workspace_bytes = res_ws
            .saturating_add(owner_ws)
            .saturating_add(pm_ai)
            .saturating_add(staging);
    }

    pub(super) fn total_bytes(&self) -> u64 {
        // Project only the charges. This runs under the ledger lock, so it
        // must not call the coordinator's snapshot() or probe physical VRAM.
        GpuBudgetSnapshot {
            wgpu_working_set_bytes: self.wgpu_working_set_bytes,
            wgpu_idle_pool_bytes: self.wgpu_idle_pool_bytes,
            ort_session_bytes: self.ort_session_bytes,
            active_workspace_bytes: self.active_workspace_bytes,
            cuda_context_bytes: self.cuda_context_bytes,
            pipeline_build_bytes: self.pipeline_build_bytes,
            ..Default::default()
        }
        .total_ledger_bytes()
    }

    pub(super) fn recompute_peaks(&mut self, sample: Option<PhysicalVramSample>) {
        self.recompute_component_aggregates();
        let total = self.total_bytes();
        self.ledger_peak_bytes = self.ledger_peak_bytes.max(total);
        if let Some(s) = sample {
            self.physical_used_peak_bytes = self.physical_used_peak_bytes.max(s.used_bytes);
        }
    }
}

impl GlobalGpuBudgetCoordinator {
    fn evaluate_and_reserve(
        &self,
        request: &GpuReservationRequest,
        tier: &GpuBudgetTierConfig,
        sample: Option<PhysicalVramSample>,
        st: &mut LedgerState,
        slot_binding: Option<(&str, u64)>,
        transfer_bytes: u64,
        allow_export_floor_backoff: bool,
    ) -> std::result::Result<u64, String> {
        st.recompute_component_aggregates();
        if request.priority == GpuPriority::Speculative {
            if tier.conservative_mode || sample.is_none() {
                return Err("conservative unknown-VRAM mode forbids speculative GPU prewarm".into());
            }
            if self.foreground_active() || !st.reservations.is_empty() {
                return Err("foreground activity blocks speculative GPU prewarm".into());
            }
            if self.speculative_paused.load(Ordering::Acquire) {
                return Err("speculative GPU prewarm paused under memory pressure".into());
            }
        }

        let workspace_reserve = request
            .verified_peak_workspace_bytes
            .map(peak_reservation_bytes)
            .unwrap_or(request.fallback_workspace_bytes);

        if request.adds_model_session {
            if st.reserved_sessions >= tier.global_session_cap {
                return Err(format!(
                    "global GPU session cap reached ({}/{})",
                    st.reserved_sessions, tier.global_session_cap
                ));
            }
            if st.ort_session_bytes.saturating_add(request.resident_bytes)
                > tier.session_resident_cap_bytes
            {
                return Err(format!(
                    "session resident bytes {} exceeds tier cap {}",
                    st.ort_session_bytes.saturating_add(request.resident_bytes),
                    tier.session_resident_cap_bytes
                ));
            }
        }

        let needed_total = request
            .resident_bytes
            .saturating_add(workspace_reserve)
            .saturating_add(transfer_bytes);
        let headroom = match request.priority {
            GpuPriority::Speculative | GpuPriority::BackgroundPrep => 256 * 1024 * 1024,
            _ => 0,
        };
        let floor_override = if allow_export_floor_backoff && headroom == 0 {
            sample.and_then(|s| tier.export_backoff_floor_bytes(s.free_bytes))
        } else {
            None
        };
        let effective_floor = floor_override.unwrap_or(tier.min_physical_free_bytes);
        st.check_growth_with_floor(needed_total, needed_total, tier, sample, headroom, floor_override)?;

        let id = st.next_id;
        st.next_id += 1;

        let res_adds_session = if let Some((slot_key, generation)) = slot_binding {
            if request.adds_model_session {
                st.slot_states.insert(
                    slot_key.to_string(),
                    SlotLedgerEntry {
                        state: GpuModelSlotState::Loading,
                        generation,
                        resident_bytes: request.resident_bytes,
                    },
                );
            }
            false
        } else {
            request.adds_model_session
        };

        let transfer = if request.adds_model_session {
            transfer_bytes
        } else {
            transfer_bytes.saturating_add(request.resident_bytes)
        };
        st.reservations.insert(
            id,
            ActiveReservation {
                resident_bytes: if res_adds_session {
                    request.resident_bytes
                } else {
                    0
                },
                workspace_bytes: workspace_reserve,
                transfer_bytes: transfer,
                adds_model_session: res_adds_session,
                priority: request.priority,
                consumer: request.consumer,
                exclusive: tier.conservative_mode || request.verified_peak_workspace_bytes.is_none(),
                thread: std::thread::current().id(),
            },
        );
        st.recompute_peaks(sample);
        self.trace(st, "grant", || serde_json::json!({
            "id":id, "tier":tier.tier_name, "cap":tier.app_cap_bytes,
            "physical_free":sample.map(|s|s.free_bytes), "floor":effective_floor,
            "floor_relaxed":floor_override.is_some(),
            "consumer":request.consumer, "priority":request.priority, "slot":slot_binding, "label":request.label,
            "resident":if request.adds_model_session {request.resident_bytes} else {0},
            "workspace":workspace_reserve, "estimated":request.verified_peak_workspace_bytes.is_none(),
            "transfer":transfer, "headroom":headroom
        }));
        Ok(id)
    }

    pub(in crate::runtime) fn try_acquire_inner(
        &self,
        request: &GpuReservationRequest,
        slot_binding: Option<(&str, u64)>,
        transfer_bytes: u64,
    ) -> GpuAdmissionDecision {
        let refused = |reason: String| {
            let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            self.trace(&st, "deny", || serde_json::json!({"reason":reason, "priority":request.priority,
                "cpu_allowed":request.allow_cpu_fallback, "consumer":request.consumer}));
            if request.allow_cpu_fallback {
                GpuAdmissionDecision::DegradeToCpu { reason }
            } else {
                GpuAdmissionDecision::Rejected { reason }
            }
        };
        if request.verified_peak_workspace_bytes.is_none() && (request.fallback_workspace_bytes == 0
            || request.priority == GpuPriority::Speculative
            || (request.priority == GpuPriority::BackgroundPrep && matches!(request.consumer,
                GpuConsumerKind::ModelLoad | GpuConsumerKind::Warmup | GpuConsumerKind::RawAi))) {
            return refused("GPU workspace has no admissible bound".into());
        }
        if request.priority != GpuPriority::Speculative {
            self.prewarm_epoch.fetch_add(1, Ordering::AcqRel);
        }
        let attempt = |allow_export_backoff: bool| {
            let _gate = self.admission.lock().unwrap_or_else(|p| p.into_inner());
            let (tier, sample) = self.resolved_tier();
            let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
            if slot_binding.is_some_and(|(k, _)| !request.adds_model_session || st.slot_states.contains_key(k)) {
                return Err((false, "loading ticket cannot replace an existing GPU slot".into()));
            }
            let exclusive = tier.conservative_mode || request.verified_peak_workspace_bytes.is_none();
            let thread = std::thread::current().id();
            // Paired models (e.g. Landmark pairs, Qyd + WocanSeg) can borrow a second model
            // inside the same synchronous callback on the same thread.
            if st.reservations.values().any(|r| {
                let nested = r.thread == thread
                    && ((r.consumer == GpuConsumerKind::Analysis
                        && request.consumer == GpuConsumerKind::Analysis)
                        || (r.consumer == GpuConsumerKind::ModelLoad
                            && request.consumer == GpuConsumerKind::ModelLoad));
                !nested && (exclusive || r.exclusive)
            }) {
                return Err((false, "unverified or conservative GPU work requires exclusive execution".into()));
            }
            self.evaluate_and_reserve(
                request,
                &tier,
                sample,
                &mut st,
                slot_binding,
                transfer_bytes,
                allow_export_backoff,
            )
            .map_err(|reason| (request.priority != GpuPriority::Speculative, reason))
        };
        let first_err = match attempt(false) {
            Ok(reservation_id) => return GpuAdmissionDecision::Granted { reservation_id },
            Err((false, reason)) => return refused(reason),
            Err((true, reason)) => reason,
        };

        // Fixed downgrade chain: halt speculative work & run registered reclaim hooks outside locks.
        // Repeat up to bounded rounds while hooks make concrete freeing progress.
        self.speculative_paused.store(true, Ordering::Release);
        self.pressure_active.store(true, Ordering::Release);

        // Tier 2 floor backoff & cross-engine WGPU eviction apply ONLY to non-CPU-fallback
        // GPU work during an active export scope. Optional CUDA ONNX models (`allow_cpu_fallback`)
        // must keep the nominal physical floor (1 GiB on 24GB tier) so giant models such as
        // `body_parser` (~2.4 GiB) cleanly degrade to CPU instead of hitting CUDA BFCArena OOM
        // and pinning 1-2 GiB of process-wide CUDA/cuDNN context VRAM away from WGPU export.
        let export_backoff_allowed = self.export_active() && !request.allow_cpu_fallback;
        let evict_wgpu_engines = !request.allow_cpu_fallback;
        let mut last_err = first_err.clone();
        const MAX_RECLAIM_ROUNDS: usize = 16;
        for _ in 0..MAX_RECLAIM_ROUNDS {
            let hooks: Vec<ProgressReclaimHook> = {
                let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
                let mut list: Vec<_> = st
                    .reclaim_hooks
                    .iter()
                    .map(|h| h.hook.clone())
                    .collect();
                if evict_wgpu_engines {
                    list.extend(st.engine_evict_hooks.values().cloned());
                }
                list
            };
            if hooks.is_empty() {
                break;
            }
            let mut freed_any = 0usize;
            for hook in hooks {
                let freed = hook();
                if freed == 0 {
                    continue;
                }
                freed_any = freed_any.saturating_add(freed);
                match attempt(false) {
                    Ok(reservation_id) => return GpuAdmissionDecision::Granted { reservation_id },
                    Err((false, reason)) => return refused(reason),
                    Err((true, reason)) => last_err = reason,
                }
            }

            if freed_any == 0 {
                break;
            }
        }
        // Tier 2: During active export, relax the physical safety floor down to 256 MiB
        // (when physical free >= 384 MiB) after cache eviction has completed.
        if export_backoff_allowed {
            match attempt(true) {
                Ok(reservation_id) => return GpuAdmissionDecision::Granted { reservation_id },
                Err((false, reason)) => return refused(reason),
                Err((true, reason)) => last_err = reason,
            }
        }
        refused(format!("{first_err}; after reclaim: {last_err}"))
    }
}
