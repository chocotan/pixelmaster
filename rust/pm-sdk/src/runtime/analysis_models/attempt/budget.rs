//! Recompute admission for each attempt, including retries after device loss.
use super::*;
use crate::runtime::work_admission::{self, Permit};

const CUDA_DRIVER_ALLOWANCE: u64 = 128 << 20;
const UNCALIBRATED_CUDA_WORKSPACE: u64 = 256 << 20;

pub(super) struct Budget {
    pub(super) key: ModelKey,
    pub(super) label: String,
    pub(super) generation: u64,
    pub(super) arena: Option<usize>,
    pub(super) resident_bytes: u64,
    pub(super) shape_bound: &'static str,
    transfer_bytes: u64,
    verified_peak_workspace_bytes: Option<u64>,
    fallback_workspace_bytes: u64,
}

impl Budget {
    pub(super) fn unbounded(&self) -> bool {
        self.verified_peak_workspace_bytes.is_none() && self.fallback_workspace_bytes == 0
    }
}

impl Candidate<'_> {
    fn arena_limit(&self) -> Option<usize> {
        (self.target.ep() == "cuda").then(|| {
            let cap = self
                .target
                .gpu()
                .resolved_tier()
                .0
                .session_resident_cap_bytes;
            let available = cap.saturating_sub(CUDA_DRIVER_ALLOWANCE) as usize;
            let limit = cuda_arena_limit(self.model.kind).min(available.max(1));
            pm_ai::session::cuda_memory_limit_bytes().map_or(limit, |cap| limit.min(cap))
        })
    }

    pub(super) fn budget(&self) -> Budget {
        let cpu = self.target.is_cpu();
        let gpu = self.target.gpu();
        let model = self.model;
        let arena = self.arena_limit();
        let resident_bytes = arena.map_or_else(
            || model.host_estimate(),
            |limit| limit as u64 + CUDA_DRIVER_ALLOWANCE,
        );
        let transfer_bytes = if cpu {
            0
        } else {
            estimated_transfer_bytes(model.kind)
        };
        let mut key = model_key(
            model.kind,
            model.sha,
            model.external,
            self.target.ep(),
            self.target.device_uuid(),
        );
        key.session_options_hash = ArtifactKey::new(
            "analysis/session",
            1,
            &[
                &key.session_options_hash,
                &(arena.unwrap_or_default() as u64).to_le_bytes(),
                model.manifest_id.as_bytes(),
                model.name.as_bytes(),
                model.revision.as_bytes(),
            ],
        )
        .0;
        let label = key.slot_label();
        let shape_bound = workspace_shape_bound(model.kind);
        let generation = gpu.device_generation();
        let verified_peak_workspace_bytes = if cpu {
            None
        } else {
            gpu.verified_shape_peak_for_generation(generation, &label, shape_bound)
        };
        let fallback_workspace_bytes = if arena.is_some() {
            UNCALIBRATED_CUDA_WORKSPACE
        } else if !cpu {
            non_cuda_workspace_estimate(model.kind)
        } else {
            0
        };
        Budget {
            key,
            label,
            generation,
            arena,
            resident_bytes,
            shape_bound,
            transfer_bytes,
            verified_peak_workspace_bytes,
            fallback_workspace_bytes,
        }
    }

    pub(super) fn wait_for_work(&self, budget: &Budget) -> Result<Option<Permit>> {
        work_admission::admit_model(
            self.target.gpu(),
            self.model.name,
            self.target.is_cpu(),
            budget.verified_peak_workspace_bytes,
            budget.fallback_workspace_bytes,
            || {
                self.provider
                    .production
                    .as_ref()
                    .map_or((self.provider.priority, None, None), |p| {
                        p.scheduling_interest()
                    })
            },
            || self.provider.check(),
        )
    }

    pub(super) fn reserve_workspace(
        &self,
        budget: &Budget,
        acquisition: &AcquireSlotOutcome<AnalysisSession>,
        pool_wait_ms: f64,
    ) -> Option<GpuAdmissionDecision> {
        let adds_model_session = matches!(acquisition, AcquireSlotOutcome::LoadOwner(_));
        let request = GpuReservationRequest {
            consumer: GpuConsumerKind::Analysis,
            priority: self
                .provider
                .production
                .as_ref()
                .map_or(self.provider.priority, |p| p.priority()),
            resident_bytes: if adds_model_session {
                budget.resident_bytes
            } else {
                0
            },
            verified_peak_workspace_bytes: budget.verified_peak_workspace_bytes,
            fallback_workspace_bytes: budget.fallback_workspace_bytes,
            adds_model_session,
            allow_cpu_fallback: true,
            label: budget.label.clone(),
        };
        let started = trace::timer();
        let admission = if self.target.is_cpu() {
            None
        } else {
            Some(match acquisition {
                AcquireSlotOutcome::LoadOwner(ticket) => {
                    ticket.reserve_gpu_slot_with_transfer(&request, budget.transfer_bytes)
                }
                AcquireSlotOutcome::Hit { .. } => self
                    .target
                    .gpu()
                    .try_acquire_with_transfer(&request, budget.transfer_bytes),
            })
        };
        let budget_ms = trace::ms(started);
        trace::event("admission", || {
            json!({
                "model": self.model.name,
                "attempt_ep": self.target.ep(),
                "device": self.label,
                "pool_wait_ms": pool_wait_ms,
                "session_options_sha256": trace::hex(budget.key.session_options_hash),
                "slot": request.label,
                "shape_bound": budget.shape_bound,
                "verified_peak_workspace_bytes": budget.verified_peak_workspace_bytes,
                "session_arena_limit": budget.arena,
                "transfer_bytes": budget.transfer_bytes,
                "device_generation": budget.generation,
                "pool": if adds_model_session { "load_owner" } else { "hit" },
                "resident_bytes": request.resident_bytes,
                "fallback_workspace_bytes": budget.fallback_workspace_bytes,
                "cpu_budget_bytes": CPU_RESIDENT_BUDGET,
                "budget_ms": budget_ms,
                "decision": admission.as_ref().map(|d| format!("{d:?}"))
                    .unwrap_or_else(|| "cpu_no_gpu_request".into()),
            })
        });
        admission
    }
}
