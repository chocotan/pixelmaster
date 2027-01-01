//! Lock one leased model only for the callback and its allocator observations.
use super::*;
use pm_ai::session::CudaArenaStats;

pub(super) enum Execution {
    Completed,
    Lost(Option<anyhow::Error>),
    Degrade(anyhow::Error),
}

impl Candidate<'_> {
    fn lock_session<'a>(
        &self,
        slot: &'a Mutex<Option<AnalysisSession>>,
    ) -> Result<std::sync::MutexGuard<'a, Option<AnalysisSession>>> {
        loop {
            match slot.try_lock() {
                Ok(guard) => return Ok(guard),
                Err(std::sync::TryLockError::Poisoned(_)) => {
                    anyhow::bail!("analysis model lock poisoned")
                }
                Err(std::sync::TryLockError::WouldBlock) => {
                    self.provider.check()?;
                    std::thread::park_timeout(std::time::Duration::from_millis(10));
                }
            }
        }
    }

    pub(super) fn execute(
        &self,
        slot: &Mutex<Option<AnalysisSession>>,
        budget: &Budget,
        cuda_device: Option<i32>,
        hot_hit: bool,
        run: &mut dyn FnMut(&mut AnalysisModel) -> Result<()>,
    ) -> Result<Execution> {
        self.provider.check()?;
        let started = trace::timer();
        let mut guard = self.lock_session(slot)?;
        self.provider.check()?;
        let lock_wait_ms = trace::ms(started);
        let session = guard
            .as_mut()
            .context("leased analysis model was unloaded")?;
        let fallback = session.actual_ep != self.first_ep;
        let model = session
            .model
            .as_mut()
            .context("leased analysis model was unloaded")?;
        let before_allocs = cuda_device
            .and_then(|dev| model.cuda_arena_stats(dev).ok())
            .map(|stats| stats.num_allocs);
        let _trace_lease = session.trace.as_ref().map(|t| t.lease());

        let started = trace::timer();
        let result = run(model);
        let callback_ms = trace::ms(started);
        let (lost, degrade) = self.classify_execution(budget.generation, &result);
        if degrade {
            session.model = None;
        } else if !lost && result.is_ok() {
            if let (Some(device), Some(before)) = (cuda_device, before_allocs) {
                self.calibrate(model, budget, device, before, session.post_load_arena);
            }
        }
        let transient_fallback = fallback && !self.deterministic_fallback;
        if !lost && !degrade && (transient_fallback || (!self.model.strict && result.is_err())) {
            self.provider.mark_fallback();
        }
        trace::event("execute", || {
            json!({
                "model": self.model.name,
                "session_ep": session.actual_ep,
                "device": self.label,
                "session_id": session.trace.as_ref().map(|t| t.id),
                "hot_hit": hot_hit,
                "lock_wait_ms": lock_wait_ms,
                "callback_ms": callback_ms,
                "fallback": fallback,
                "device_loss": lost,
                "gpu_degrade": degrade,
                "error": result.as_ref().err().map(|e| format!("{e:#}")),
            })
        });

        // Preserve the observed device state even if cancellation supersedes the callback result.
        let result = self.provider.check().and(result);
        if lost {
            return Ok(Execution::Lost(result.err()));
        }
        match result {
            Err(error) if degrade => Ok(Execution::Degrade(error)),
            Err(error) => Err(error),
            Ok(()) => Ok(Execution::Completed),
        }
    }

    fn classify_execution(&self, generation: u64, result: &Result<()>) -> (bool, bool) {
        if self.target.is_cpu() {
            return (false, false);
        }
        let generation_changed = self.target.gpu().device_generation() != generation;
        let Err(error) = result else {
            return (generation_changed, false);
        };
        let message = format!("{error:#}");
        let lost = generation_changed || pm_ai::session::is_cuda_device_loss_message(&message);
        let degrade = !lost
            && self.next.is_some()
            && !error.is::<crate::SdkCancellation>()
            && pm_ai::session::is_gpu_provider_failure_message(&message);
        (lost, degrade)
    }

    /// Only calibrate a full shape bound with fresh allocations in this session's CUDA arena.
    fn calibrate(
        &self,
        model: &AnalysisModel,
        budget: &Budget,
        device: i32,
        before: u64,
        post_load: Option<CudaArenaStats>,
    ) {
        if !model.covered_shape_bound() {
            return;
        }
        let Ok(after) = model.cuda_arena_stats(device) else {
            return;
        };
        let delta_allocs = after.num_allocs.saturating_sub(before);
        if delta_allocs == 0 {
            return;
        }
        let baseline = post_load.map_or(0, |stats| stats.in_use_bytes);
        let arena_peak = after.max_in_use_bytes.max(after.total_allocated_bytes);
        let observed = arena_peak
            .saturating_sub(baseline)
            .max(after.max_alloc_size_bytes);
        if observed == 0 {
            return;
        }
        let recorded = self.target.gpu().record_verified_shape_peak_for_generation(
            budget.generation,
            &budget.label,
            budget.shape_bound,
            observed,
            "ort_cuda_arena_stats",
        );
        trace::event("cuda_calibrate", || {
            json!({
                "model": self.model.name,
                "slot": budget.label,
                "shape_bound": budget.shape_bound,
                "batch": 1,
                "device": self.label,
                "device_generation": budget.generation,
                "cuda_device": device,
                "baseline_in_use": baseline,
                "after_max_in_use": after.max_in_use_bytes,
                "after_total_allocated": after.total_allocated_bytes,
                "after_max_alloc_size": after.max_alloc_size_bytes,
                "delta_allocs": delta_allocs,
                "verified_peak_workspace_bytes": observed,
                "recorded": recorded,
                "source": "ort_cuda_arena_stats",
            })
        });
    }
}
