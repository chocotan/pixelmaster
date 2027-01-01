//! Lazily acquire the verified ORT session and preserve the configured fallback policy.
use super::{RetouchEndpointModel, RetouchExecutionProvider, RetouchPreset, SessionContract};
use anyhow::{Context, Result};
use ort::session::Session;

pub(super) fn retouch_session_builder_with_ep(
    ep: Option<ort::execution_providers::ExecutionProviderDispatch>,
    cuda_dev: Option<i32>,
) -> Result<ort::session::builder::SessionBuilder> {
    let is_gpu = ep.is_some();
    anyhow::ensure!(
        cuda_dev.is_none_or(|id| is_gpu && id >= 0),
        "invalid CUDA device binding"
    );
    let provider = ep.unwrap_or_else(|| ort::ep::CPU::default().build().error_on_failure());
    // The LRU owns this arena: eviction drops its scratch along with the model weights.
    let builder = Session::builder()
        .map_err(|e| anyhow::anyhow!("ORT builder: {e:?}"))?
        .with_no_environment_execution_providers()
        .map_err(|e| anyhow::anyhow!("disable global GPU providers: {e:?}"))?
        .with_execution_providers([provider])
        .map_err(|e| anyhow::anyhow!("retouch provider registration: {e:?}"))?
        .with_optimization_level(ort::session::builder::GraphOptimizationLevel::Level3)
        .map_err(|e| anyhow::anyhow!("ORT optimization: {e:?}"))?
        .with_intra_threads(if is_gpu {
            1
        } else {
            crate::session::cpu_intra_threads()
        })
        .map_err(|e| anyhow::anyhow!("ORT threads: {e:?}"))?;
    Ok(builder)
}

impl RetouchEndpointModel {
    pub(super) fn session(&mut self) -> Result<&mut Session> {
        let contract = if self.preset == RetouchPreset::FaceTexturedSmooth {
            SessionContract::TexturedAligned142
        } else {
            SessionContract::Endpoint
        };
        self.session_for(contract)
    }

    pub(super) fn session_for(&mut self, contract: SessionContract) -> Result<&mut Session> {
        let contract = contract.for_preset(self.preset);
        if self.session.is_none() {
            // Never silently adopt replacement bytes between pool admission and lazy load.
            self.verified_model
                .as_ref()
                .context("missing retouch model digest")?
                .ensure_current(&self.paths.model)?;
            crate::session::ensure_ort_dylib()?;
            if self.prefer_cuda {
                self.try_accelerated(contract)?;
            }
            if self.session.is_none() {
                let cpu_session = self.load_optimized(
                    contract,
                    retouch_session_builder_with_ep(None, None)?,
                    "CPU",
                    None,
                )?;
                crate::session::record_session_cuda_shrink_device(&cpu_session, None);
                self.session = Some(cpu_session);
                self.execution_provider = Some(RetouchExecutionProvider::Cpu);
            }
            // Validate model ABI after every uncached load and optimized-cache rebuild.
            if matches!(
                contract,
                SessionContract::HyqEye
                    | SessionContract::TexturedAligned142
                    | SessionContract::QydDualHead
                    | SessionContract::WocanSeg
                    | SessionContract::Teeth
                    | SessionContract::Glasses
                    | SessionContract::GlassesGate
            ) {
                if let Err(error) = contract.validate(self.session.as_ref().expect("loaded above"))
                {
                    self.unload_session();
                    return Err(error);
                }
            }
            if let Err(error) = self
                .verified_model
                .as_ref()
                .expect("verified above")
                .ensure_current(&self.paths.model)
            {
                self.unload_session();
                return Err(error);
            }
            crate::portrait_trace::event("retouch_load", || {
                serde_json::json!({
                    "preset": self.preset.key(), "provider": self.execution_provider.map(|ep| ep.label()),
                })
            });
        }
        Ok(self.session.as_mut().expect("initialized above"))
    }

    /// A configured CPU override and a failed device attempt retain distinct
    /// fallback reasons. The caller loads CPU only when no session was acquired.
    fn try_accelerated(&mut self, contract: SessionContract) -> Result<()> {
        self.cuda_fallback_reason = None;
        if crate::session::pm_ai_cpu_enabled() {
            self.cuda_fallback_reason = Some("PM_AI_CPU is enabled".into());
            return Ok(());
        }
        let policy = crate::session::CudaExecutionPolicy {
            conv_algo_search: crate::session::configured_conv_algo_search(),
            conv_max_workspace: false,
            strict_fp32: true,
        };
        let providers = crate::session::accelerated_providers_for_device(
            policy,
            self.cuda_device_override,
            None,
        );
        let had_accelerated_provider = !providers.is_empty();
        let mut last_err: Option<String> = (!had_accelerated_provider)
            .then(|| "CUDA disabled or unavailable on the selected render adapter".into());
        for (kind, cuda_dev, ep) in providers {
            let attempt = retouch_session_builder_with_ep(Some(ep), cuda_dev)
                .and_then(|builder| self.load_optimized(contract, builder, kind.label(), cuda_dev));
            match attempt {
                Ok(session) => {
                    self.warmed_shapes.cuda_device_id = cuda_dev;
                    self.session = Some(session);
                    self.warmed_shapes.post_load_arena = self.cuda_arena_stats();
                    self.execution_provider = Some(match kind {
                        crate::session::AcceleratedProvider::Cuda => RetouchExecutionProvider::Cuda,
                        crate::session::AcceleratedProvider::CoreMl => {
                            RetouchExecutionProvider::CoreMl
                        }
                        crate::session::AcceleratedProvider::DirectMl => {
                            RetouchExecutionProvider::DirectMl
                        }
                    });
                    last_err = None;
                    break;
                }
                Err(error) => {
                    let msg = format!("{error:#}");
                    if self.strict_gpu && crate::session::is_cuda_device_loss_message(&msg) {
                        return Err(error);
                    }
                    let dev_label = cuda_dev
                        .map(|d| format!("{}:{d}", kind.label()))
                        .unwrap_or_else(|| kind.label().to_string());
                    if !self.strict_gpu {
                        eprintln!(
                            "[pm-ai] retouch {} {dev_label} session init failed, degrading to next provider: {msg}",
                            self.preset.key()
                        );
                    }
                    last_err = Some(msg);
                }
            }
        }
        self.cuda_fallback_reason = last_err;
        if let Some(reason) = &self.cuda_fallback_reason {
            if self.strict_gpu && self.session.is_none() {
                if let Some(dev) = self.cuda_device_override {
                    anyhow::bail!(
                        "retouch {} CUDA:{dev} session init failed: {reason}",
                        self.preset.key()
                    );
                }
                anyhow::bail!(
                    "retouch {} GPU session init failed: {reason}",
                    self.preset.key()
                );
            }
            if self.session.is_none() {
                eprintln!(
                    "[pm-ai] retouch {} GPU unavailable, degrading to CPU: {reason}",
                    self.preset.key()
                );
            }
        }

        Ok(())
    }
}
