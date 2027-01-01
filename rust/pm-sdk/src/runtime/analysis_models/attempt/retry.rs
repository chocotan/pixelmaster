//! Retry or move to the next provider only after releasing this attempt's leases.
use super::*;

#[derive(Clone, Copy, PartialEq)]
pub(super) enum LossPhase {
    Acquire,
    PostAcquire,
    Admission,
    Load,
    Publish,
    Execute,
}

impl LossPhase {
    fn label(self) -> &'static str {
        match self {
            Self::Acquire => "acquire",
            Self::PostAcquire => "post_acquire",
            Self::Admission => "admission",
            Self::Load => "load",
            Self::Publish => "publish",
            Self::Execute => "execute",
        }
    }
}

impl Candidate<'_> {
    pub(super) fn device_lost(&self, generation: u64, error: &anyhow::Error) -> bool {
        !self.target.is_cpu()
            && (self.target.gpu().device_generation() != generation
                || pm_ai::session::is_cuda_device_loss_message(&format!("{error:#}")))
    }

    pub(super) fn recover(
        &mut self,
        generation: u64,
        phase: LossPhase,
        error: Option<anyhow::Error>,
    ) -> Result<Decision> {
        let gpu = self.target.gpu();
        if matches!(
            phase,
            LossPhase::Acquire | LossPhase::Load | LossPhase::Execute
        ) && gpu.device_generation() == generation
        {
            gpu.device_lost();
        }
        let evicted = self.provider.manager.unload_stale_device_generation(gpu);
        let model = self.model.name;
        let device = &self.label;
        if !self.device_loss_retried {
            self.device_loss_retried = true;
            trace::event("device_loss_recovery", || {
                let mut fields = json!({
                    "model": model, "phase": phase.label(), "device": device, "attempt": 1,
                    "old_generation": generation, "new_generation": gpu.device_generation(),
                    "evicted_stale_slots": evicted,
                });
                if !matches!(phase, LossPhase::PostAcquire | LossPhase::Admission) {
                    fields["reason"] = json!(error.as_ref().map(|e| format!("{e:#}")));
                }
                fields
            });
            return Ok(Decision::Retry);
        }

        let reason = error.as_ref().map(|e| format!("{e:#}"));
        let fields = || {
            let mut fields = json!({
                "model": model, "phase": phase.label(), "device": device,
                "old_generation": generation, "new_generation": gpu.device_generation(),
            });
            if phase != LossPhase::PostAcquire {
                fields["error"] = json!(reason);
            }
            fields
        };
        if let Some(next) = &self.next {
            let message = reason.as_deref().unwrap_or("device generation changed");
            match phase {
                LossPhase::Acquire => eprintln!(
                    "[pm-sdk] analysis '{model}' {device} device lost, degrading to {next}: {message}"
                ),
                LossPhase::PostAcquire => eprintln!(
                    "[pm-sdk] analysis '{model}' {device} device generation lost, degrading to {next}"
                ),
                _ => {
                    let operation = if phase == LossPhase::Execute { "execution" } else { phase.label() };
                    eprintln!("[pm-sdk] analysis '{model}' {device} {operation} lost device, degrading to {next}: {message}");
                }
            }
            trace::event("device_loss_fallback", || {
                let mut fields = fields();
                fields["next_target"] = json!(next);
                if phase == LossPhase::Execute {
                    fields["error"] = json!(message);
                }
                fields
            });
            let error = error.unwrap_or_else(|| match phase {
                LossPhase::PostAcquire => {
                    anyhow::anyhow!("device lost during recovery retry for {model} on {device}")
                }
                _ => anyhow::anyhow!("analysis device generation lost on {device}"),
            });
            return Ok(Decision::Next {
                error,
                deterministic: false,
            });
        }

        trace::event("device_loss_terminal", fields);
        match error {
            Some(error) if matches!(phase, LossPhase::Load | LossPhase::Execute) => {
                Err(error.context("analysis CUDA device lost during recovery retry"))
            }
            Some(error) => Err(error.context("analysis device lost during recovery retry")),
            None if phase == LossPhase::PostAcquire => {
                anyhow::bail!("device lost during recovery retry for {model}")
            }
            None => {
                anyhow::bail!("analysis device generation lost during recovery retry for {model}")
            }
        }
    }

    pub(super) fn unbounded_workspace(&self) -> Decision {
        let model = self.model.name;
        let device = &self.label;
        trace::event("fallback", || {
            json!({
                "model": model, "attempt_ep": self.target.ep(), "device": device,
                "next_ep": self.next, "reason": "unbounded_workspace",
            })
        });
        Decision::Next {
            error: anyhow::anyhow!("{model}: no workspace bound for {device}"),
            deterministic: false,
        }
    }

    pub(super) fn denied(
        &mut self,
        generation: u64,
        decision: GpuAdmissionDecision,
    ) -> Result<Decision> {
        let gpu = self.target.gpu();
        let exclusive = matches!(
            &decision,
            GpuAdmissionDecision::DegradeToCpu { reason } | GpuAdmissionDecision::Rejected { reason }
                if reason.contains("requires exclusive execution")
        );
        if !self.target.is_cpu()
            && exclusive
            && self.exclusive_waits < 3
            && gpu.wait_until_exclusive_clear(std::time::Duration::from_secs(2), || {
                self.provider.check()
            })?
        {
            self.exclusive_waits += 1;
            return Ok(Decision::Retry);
        }
        if !self.target.is_cpu()
            && gpu.device_generation() != generation
            && !self.device_loss_retried
        {
            return self.recover(generation, LossPhase::Admission, None);
        }
        // A planned CPU run preserves analysis cache eligibility.
        let deterministic =
            matches!(decision, GpuAdmissionDecision::DegradeToCpu { .. }) && self.next.is_some();
        let model = self.model.name;
        let device = &self.label;
        if let Some(next) = &self.next {
            eprintln!("[pm-sdk] analysis '{model}' {device} budget rejected, degrading to {next}: {decision:?}");
        }
        trace::event("fallback", || {
            json!({
                "model": model, "attempt_ep": self.target.ep(), "device": device,
                "next_ep": self.next, "reason": "budget", "decision": format!("{decision:?}"),
            })
        });
        Ok(Decision::Next {
            error: anyhow::anyhow!("analysis budget admission on {device}: {decision:?}"),
            deterministic,
        })
    }

    pub(super) fn load_failed(&self, error: anyhow::Error) -> Decision {
        let deterministic = is_deterministic_ep_load_fallback(
            self.target.ep(),
            self.next.is_some(),
            &format!("{error:#}"),
        );
        self.provider_failed("load", "load_failed", error, deterministic)
    }

    pub(super) fn execution_failed(&self, error: anyhow::Error) -> Decision {
        let _ = self
            .provider
            .manager
            .unload_idle_matching(self.target.gpu(), |s| !s.is_loaded());
        let deterministic = matches!(self.target.ep(), "coreml" | "directml")
            && self.next.is_some()
            && !pm_ai::session::is_cuda_oom_message(&format!("{error:#}"));
        self.provider_failed("execution", "execute_failed", error, deterministic)
    }

    fn provider_failed(
        &self,
        operation: &str,
        reason: &str,
        error: anyhow::Error,
        deterministic: bool,
    ) -> Decision {
        let model = self.model.name;
        let device = &self.label;
        if let Some(next) = &self.next {
            eprintln!("[pm-sdk] analysis '{model}' {device} {operation} failed, degrading to {next}: {error:#}");
        }
        trace::event("fallback", || {
            json!({
                "model": model, "attempt_ep": self.target.ep(), "device": device,
                "next_ep": self.next, "reason": reason, "error": format!("{error:#}"),
            })
        });
        Decision::Next {
            error,
            deterministic,
        }
    }
}
