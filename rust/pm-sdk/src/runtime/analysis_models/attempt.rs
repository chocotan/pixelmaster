//! A provider candidate owns its retry counters. Admission permits and leases
//! belong to one attempt and must not survive a retry or provider change.
use super::*;
use crate::runtime::ExecutionTarget;
use budget::Budget;
use execution::Execution;
use identity::ResolvedModel;
use retry::LossPhase;

mod budget;
mod execution;
mod retry;

pub(super) enum Decision {
    Completed,
    Retry,
    Next {
        error: anyhow::Error,
        deterministic: bool,
    },
}

pub(super) struct Candidate<'a> {
    provider: &'a SharedAnalysisModels,
    model: &'a ResolvedModel<'a>,
    target: &'a ExecutionTarget,
    label: String,
    next: Option<String>,
    first_ep: &'static str,
    deterministic_fallback: bool,
    device_loss_retried: bool,
    exclusive_waits: usize,
}

impl<'a> Candidate<'a> {
    pub(super) fn new(
        provider: &'a SharedAnalysisModels,
        model: &'a ResolvedModel<'a>,
        targets: &'a [ExecutionTarget],
        index: usize,
        deterministic_fallback: bool,
    ) -> Self {
        let target = &targets[index];
        Self {
            provider,
            model,
            target,
            label: target.display_label(),
            next: targets.get(index + 1).map(ExecutionTarget::display_label),
            first_ep: targets[0].ep(),
            deterministic_fallback,
            device_loss_retried: false,
            exclusive_waits: 0,
        }
    }

    pub(super) fn try_once(
        &mut self,
        run: &mut dyn FnMut(&mut AnalysisModel) -> Result<()>,
    ) -> Result<Decision> {
        self.provider.check()?;
        let gpu = self.target.gpu();
        let cpu = self.target.is_cpu();
        let budget = self.budget();
        if !cpu && budget.unbounded() {
            return Ok(self.unbounded_workspace());
        }

        // Waiting for admission must never pin a pool ticket.
        let work = self.wait_for_work(&budget)?;
        let started = trace::timer();
        let acquisition = match self.provider.manager.acquire_or_begin_load_checked(
            &budget.key,
            Arc::new(Mutex::new(None)),
            gpu,
            &|| self.provider.check(),
        ) {
            Ok(acquisition) => acquisition,
            Err(error) if self.device_lost(budget.generation, &error) => {
                drop(work);
                return self.recover(budget.generation, LossPhase::Acquire, Some(error));
            }
            Err(error) => return Err(error),
        };
        let pool_wait_ms = trace::ms(started);
        if !cpu && gpu.device_generation() != budget.generation {
            drop(acquisition);
            drop(work);
            return self.recover(budget.generation, LossPhase::PostAcquire, None);
        }
        let hot_hit = matches!(&acquisition, AcquireSlotOutcome::Hit { .. });
        let workspace = match self.reserve_workspace(&budget, &acquisition, pool_wait_ms) {
            None => None,
            Some(GpuAdmissionDecision::Granted { reservation_id }) => {
                Some(GpuReservationLease::new(reservation_id, gpu.clone()))
            }
            Some(denied) => {
                drop(acquisition);
                drop(work);
                return self.denied(budget.generation, denied);
            }
        };
        let cuda_device = if budget.arena.is_some() {
            self.target
                .cuda_device_id()
                .or_else(pm_ai::session::active_cuda_device_id)
        } else {
            None
        };
        let (slot, lease) = match acquisition {
            AcquireSlotOutcome::Hit { slot, lease } => (slot, lease),
            AcquireSlotOutcome::LoadOwner(ticket) => {
                let loaded = self.load(&budget);
                self.provider.check()?;
                let (model, session_trace) = match loaded {
                    Ok(loaded) => loaded,
                    Err(error) => {
                        let lost = self.device_lost(budget.generation, &error);
                        drop(ticket);
                        drop(workspace);
                        drop(work);
                        if lost {
                            return self.recover(budget.generation, LossPhase::Load, Some(error));
                        }
                        return Ok(self.load_failed(error));
                    }
                };
                let slot = ticket.slot().clone();
                self.install(&slot, model, session_trace, cuda_device)?;
                match ticket.finish_running_checked(budget.resident_bytes, cpu) {
                    Ok(lease) => (slot, lease),
                    Err(error) if !cpu && gpu.device_generation() != budget.generation => {
                        drop(workspace);
                        drop(work);
                        return self.recover(budget.generation, LossPhase::Publish, Some(error));
                    }
                    Err(error) => return Err(error),
                }
            }
        };
        let outcome = self.execute(&slot, &budget, cuda_device, hot_hit, run);
        drop(lease);
        drop(workspace);
        drop(work);
        match outcome {
            Ok(Execution::Lost(error)) => {
                self.recover(budget.generation, LossPhase::Execute, error)
            }
            Ok(Execution::Degrade(error)) => Ok(self.execution_failed(error)),
            completed => {
                self.provider
                    .manager
                    .trim_idle_cpu_to_budget(CPU_RESIDENT_BUDGET, &self.provider.gpu);
                completed.map(|_| Decision::Completed)
            }
        }
    }

    fn load(&self, budget: &Budget) -> Result<(AnalysisModel, Option<Arc<trace::SessionTrace>>)> {
        if self.target.is_cpu() {
            self.provider.manager.trim_idle_cpu_to_budget(
                CPU_RESIDENT_BUDGET.saturating_sub(budget.resident_bytes),
                &self.provider.gpu,
            );
        }
        let started = trace::timer();
        let loaded = self.model.kind.load_with_device_and_arena_limit(
            &self.model.path,
            self.target.ep(),
            self.target.cuda_device_id(),
            budget.arena,
        );
        let create_ms = trace::ms(started);
        trace::event("create", || {
            json!({
                "model": self.model.name,
                "attempt_ep": self.target.ep(),
                "device": self.label,
                "create_ms": create_ms,
                "ok": loaded.is_ok(),
                "session_id": loaded.as_ref().ok().and_then(|(_, t)| t.as_ref().map(|t| t.id)),
            })
        });
        loaded
    }

    fn install(
        &self,
        slot: &Mutex<Option<AnalysisSession>>,
        model: AnalysisModel,
        trace: Option<Arc<trace::SessionTrace>>,
        cuda_device: Option<i32>,
    ) -> Result<()> {
        let input = self.model;
        input.verify_after_load()?;
        let post_load_arena = cuda_device.and_then(|dev| model.cuda_arena_stats(dev).ok());
        let session = AnalysisSession {
            kind: input.kind,
            catalog: input.catalog.clone(),
            model_path: input.path.clone(),
            file_stamp: input.stamp.clone(),
            external_stamps: input.external_stamps.clone(),
            model: Some(model),
            trace,
            actual_ep: self.target.ep(),
            post_load_arena,
        };
        *slot
            .lock()
            .map_err(|_| anyhow::anyhow!("analysis model lock poisoned"))? = Some(session);
        Ok(())
    }
}
