//! Explicit targets for native stages outside the managed endpoint pool.
use super::{AcceleratedProvider, CudaExecutionPolicy};
use crate::inference_cancellation::InferenceRun;
use anyhow::{ensure, Context, Result};
use ort::session::{builder::GraphOptimizationLevel, Session};
use std::path::Path;

#[derive(Clone, PartialEq)]
pub(crate) struct TargetKey {
    provider: Option<AcceleratedProvider>,
    cuda: Option<i32>,
    device: String,
    generation: u64,
    cpu_only: bool,
    conv_algo: &'static str,
}

impl TargetKey {
    pub(crate) fn label(&self) -> &'static str {
        self.provider.map_or("CPU", AcceleratedProvider::label)
    }
}

/// One attempt for a whole native stage, including every face, tile and graph.
pub struct StandaloneTarget {
    pub(crate) key: TargetKey,
    ep: ort::execution_providers::ExecutionProviderDispatch,
    used: bool,
}

impl StandaloneTarget {
    fn candidates(cpu_only: bool, device: &str, generation: u64) -> Vec<Self> {
        let cpu_only = cpu_only || super::standalone_cpu_forced();
        let policy = CudaExecutionPolicy {
            conv_algo_search: super::configured_conv_algo_search(),
            conv_max_workspace: false,
            strict_fp32: true,
        };
        let conv_algo = policy.conv_algo_label();
        let candidate = |provider, cuda, ep| Self {
            key: TargetKey {
                provider,
                cuda,
                device: device.into(),
                generation,
                cpu_only,
                conv_algo,
            },
            ep,
            used: false,
        };
        let mut targets = Vec::new();
        if !cpu_only {
            // An ordinal override would suppress platform fallback on Windows.
            for (kind, cuda, ep) in super::accelerated_providers_for_device(policy, None, None) {
                targets.push(candidate(Some(kind), cuda, ep));
            }
        }
        targets.push(candidate(
            None,
            None,
            ort::ep::CPU::default().build().error_on_failure(),
        ));
        targets
    }

    /// The SDK owns the retry order. Never substitute an EP under its target key.
    pub fn for_device(
        cpu_only: bool,
        provider: &str,
        cuda: Option<i32>,
        device: &str,
        generation: u64,
    ) -> Result<Self> {
        Self::candidates(cpu_only, device, generation)
            .into_iter()
            .find(|t| t.key.label().eq_ignore_ascii_case(provider) && t.key.cuda == cuda)
            .with_context(|| {
                format!("GPU session init failed: target {provider} {cuda:?} unavailable")
            })
    }

    pub(crate) fn automatic<T>(mut run: impl FnMut(&mut Self) -> Result<T>) -> Result<T> {
        for mut target in Self::candidates(false, &super::render_device_cache_key(), 0) {
            match run(&mut target) {
                Err(error)
                    if target.key.provider.is_some()
                        && super::is_gpu_provider_failure_message(&format!("{error:#}")) =>
                {
                    eprintln!(
                        "[pm-ai] {} unavailable, trying next provider: {error:#}",
                        target.key.label()
                    );
                }
                result => return result,
            }
        }
        anyhow::bail!("no standalone inference target available")
    }

    pub fn observed_provider(&self) -> &'static str {
        if !self.used {
            return "Cached";
        }
        match self.key.provider {
            Some(AcceleratedProvider::Cuda) => "Cuda",
            Some(AcceleratedProvider::DirectMl) => "DirectMl",
            Some(AcceleratedProvider::CoreMl) => "CoreMl",
            None => "Cpu",
        }
    }

    fn check_policy(&self) -> Result<()> {
        // A low-memory export may have started while this stage waited on the session lock.
        ensure!(
            self.key.provider.is_none() || !super::standalone_cpu_forced(),
            "GPU session init failed: standalone inference now requires CPU"
        );
        Ok(())
    }

    pub(crate) fn begin_run(&mut self) -> Result<InferenceRun> {
        self.check_policy()?;
        let run = InferenceRun::new_with_cuda(self.key.cuda)?;
        self.used = true;
        Ok(run)
    }

    pub(crate) fn load(&self, path: &Path) -> Result<Session> {
        self.check_policy()?;
        super::ensure_ort_dylib()?;
        let result = self.build(path);
        if self.key.provider.is_some() {
            result.with_context(|| {
                format!(
                    "GPU session init failed: {} on {}",
                    path.display(),
                    self.key.label()
                )
            })
        } else {
            result.with_context(|| format!("load {} on CPU", path.display()))
        }
    }

    fn build(&self, path: &Path) -> Result<Session> {
        let gpu = self.key.provider.is_some();
        let builder =
            super::apply_shared_session_options_for_device(Session::builder()?, self.key.cuda)?;
        let mut builder = builder
            .with_no_environment_execution_providers()
            .and_then(|b| b.with_execution_providers([self.ep.clone()]))
            .and_then(|b| b.with_optimization_level(GraphOptimizationLevel::Level3))
            .and_then(|b| b.with_intra_threads(if gpu { 1 } else { super::cpu_intra_threads() }))
            .and_then(|b| b.with_inter_threads(1))
            .map_err(|e| anyhow::anyhow!("standalone session: {e}"))?;
        if self.key.provider == Some(AcceleratedProvider::DirectMl) {
            builder = builder
                .with_memory_pattern(false)
                .and_then(|b| b.with_parallel_execution(false))
                .map_err(|e| anyhow::anyhow!("DirectML session: {e}"))?;
        }
        if gpu {
            builder = builder
                .with_config_entry("session.record_ep_graph_assignment_info", "1")
                .map_err(|e| anyhow::anyhow!("provider tracing: {e}"))?;
        }
        let model = builder.commit_from_file(path)?;
        if let Some(kind) = self.key.provider {
            let expected = match kind {
                AcceleratedProvider::Cuda => "CUDAExecutionProvider",
                AcceleratedProvider::DirectMl => "DmlExecutionProvider",
                AcceleratedProvider::CoreMl => "CoreMLExecutionProvider",
            };
            // Host shape nodes are allowed, but registration alone is not acceleration.
            let assignments = crate::denoise::graph_assignments(&model)?;
            ensure!(
                assignments
                    .iter()
                    .any(|g| g.nodes() > 0 && g.provider() == expected),
                "{expected} assigned no graph nodes: {assignments:?}"
            );
            if assignments
                .iter()
                .any(|g| g.nodes() > 0 && g.provider() == "CPUExecutionProvider")
            {
                eprintln!(
                    "[pm-ai] {} {expected} graph assignments: {assignments:?}",
                    path.display()
                );
            }
        }
        super::record_session_cuda_shrink_device(&model, self.key.cuda);
        Ok(model)
    }
}
