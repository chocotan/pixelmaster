//! Analysis's typed adapter over the same ModelManager used by retouch.

use super::{AcquireSlotOutcome, GlobalGpuBudgetCoordinator, ManagedModel, ModelKey, ModelManager};
use crate::{cache_hub::SessionCacheHub, CancellationToken, OperationStamp};
use anyhow::{ensure, Context, Result};
use pm_ai::analysis_models::{AnalysisModel, AnalysisModelKind, AnalysisModelProvider};
use pm_render_contract::gpu_budget::{
    GpuAdmissionDecision, GpuBudgetCoordinator, GpuConsumerKind, GpuPriority, GpuReservationLease,
    GpuReservationRequest,
};
use std::{
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock},
};

const CPU_RESIDENT_BUDGET: u64 = 512 * 1024 * 1024;

struct AnalysisSession {
    model: Option<AnalysisModel>,
    cpu: bool,
}
impl ManagedModel for AnalysisSession {
    const RECLAIM_HOOK_ID: &'static str = "analysis_model_pool";
    fn is_loaded(&self) -> bool {
        self.model.is_some()
    }
    fn is_cpu(&self) -> bool {
        self.cpu
    }
    fn unload(&mut self) {
        self.model = None;
    }
}

fn global_manager() -> Arc<ModelManager<AnalysisSession>> {
    static GLOBAL: OnceLock<Arc<ModelManager<AnalysisSession>>> = OnceLock::new();
    GLOBAL
        .get_or_init(|| Arc::new(ModelManager::default()))
        .clone()
}

pub(crate) fn unload_idle_analysis_models(gpu: &GlobalGpuBudgetCoordinator) -> usize {
    global_manager().unload_idle_models(gpu)
}

pub(crate) struct SharedAnalysisModels {
    directory: PathBuf,
    cpu: bool,
    hub: Arc<SessionCacheHub>,
    manager: Arc<ModelManager<AnalysisSession>>,
    gpu: Arc<GlobalGpuBudgetCoordinator>,
    priority: GpuPriority,
    cancellation: Option<(CancellationToken, OperationStamp)>,
}
impl SharedAnalysisModels {
    pub(crate) fn new(
        directory: PathBuf,
        cpu: bool,
        hub: Arc<SessionCacheHub>,
        priority: GpuPriority,
        cancellation: Option<(CancellationToken, OperationStamp)>,
    ) -> Arc<Self> {
        Arc::new(Self {
            directory,
            cpu,
            gpu: hub.gpu_coordinator(),
            hub,
            manager: global_manager(),
            priority,
            cancellation,
        })
    }
    fn check(&self) -> Result<()> {
        if let Some((token, stamp)) = &self.cancellation {
            token.check_stamp(stamp)?;
        }
        Ok(())
    }
}

fn model_key(
    kind: AnalysisModelKind,
    sha: [u8; 32],
    external: Option<[u8; 32]>,
    ep: &'static str,
    device: &str,
) -> ModelKey {
    let mut key = ModelKey::build_with_contract(
        kind.filename(),
        sha,
        external,
        ep,
        if ep == "cpu" { "cpu" } else { device },
        "analysis",
        true,
    );
    let mut options = key.session_options_hash.to_vec();
    options.extend_from_slice(b"analysis-level3-explicit-ep-v1");
    options.push(u8::from(kind.strict_fp32()));
    options.extend_from_slice(&(kind.intra_threads(ep) as u64).to_le_bytes());
    key.session_options_hash = pm_cache::sha256_bytes(&options);
    key
}

impl AnalysisModelProvider for SharedAnalysisModels {
    fn with_model(
        &self,
        kind: AnalysisModelKind,
        run: &mut dyn FnMut(&mut AnalysisModel) -> Result<()>,
    ) -> Result<()> {
        self.check()?;
        let Some(path) = kind.resolve(&self.directory)? else {
            return Ok(());
        };
        let path = &path;
        let digests = self.hub.model_digests(path)?;
        let model_bytes = std::fs::metadata(path)?.len().saturating_add(
            crate::cache_hub::external_weights_candidate(path)
                .map(std::fs::metadata)
                .transpose()?
                .map_or(0, |metadata| metadata.len()),
        );
        // Estimates are conservative admission inputs, not measured VRAM peaks.
        let resident_bytes = model_bytes
            .saturating_mul(3)
            .saturating_div(2)
            .saturating_add(160 * 1024 * 1024);
        let mut last_error = None;
        for ep in kind.providers(self.cpu) {
            self.check()?;
            let cpu = ep == "cpu";
            let key = model_key(
                kind,
                digests.0,
                digests.1,
                ep,
                &self.gpu.device_key().canonical_uuid_or_key(),
            );
            let acquisition = self.manager.acquire_or_begin_load_checked(
                &key,
                Arc::new(Mutex::new(None)),
                &self.gpu,
                &|| self.check(),
            )?;
            let request = GpuReservationRequest {
                consumer: GpuConsumerKind::Analysis,
                priority: self.priority,
                resident_bytes,
                verified_peak_workspace_bytes: None,
                fallback_workspace_bytes: resident_bytes.max(256 * 1024 * 1024),
                adds_model_session: matches!(&acquisition, AcquireSlotOutcome::LoadOwner(_)),
                allow_cpu_fallback: true,
                label: key.slot_label(),
            };
            let mut request = request;
            if !request.adds_model_session {
                request.resident_bytes = 0;
            }
            let _workspace = if cpu {
                None
            } else {
                let admission = match &acquisition {
                    AcquireSlotOutcome::LoadOwner(ticket) => ticket.reserve_gpu_slot(&request),
                    AcquireSlotOutcome::Hit { .. } => self.gpu.try_acquire(&request),
                };
                match admission {
                    GpuAdmissionDecision::Granted { reservation_id } => {
                        Some(GpuReservationLease::new(reservation_id, self.gpu.clone()))
                    }
                    decision => {
                        last_error =
                            Some(anyhow::anyhow!("analysis budget admission: {decision:?}"));
                        drop(acquisition);
                        continue;
                    }
                }
            };
            let (slot, lease) = match acquisition {
                AcquireSlotOutcome::Hit { slot, lease, .. } => (slot, lease),
                AcquireSlotOutcome::LoadOwner(ticket) => {
                    if cpu {
                        self.manager.trim_idle_cpu_to_budget(
                            CPU_RESIDENT_BUDGET.saturating_sub(resident_bytes),
                            &self.gpu,
                        );
                    }
                    let loaded = kind.load(path, ep);
                    self.check()?;
                    match loaded {
                        Ok(model) => {
                            ensure!(
                                self.hub.model_digests(path)? == digests,
                                "analysis model changed during load"
                            );
                            let slot = ticket.slot().clone();
                            *slot
                                .lock()
                                .map_err(|_| anyhow::anyhow!("analysis model lock poisoned"))? =
                                Some(AnalysisSession {
                                    model: Some(model),
                                    cpu,
                                });
                            let lease = ticket.finish_running(resident_bytes, cpu);
                            (slot, lease)
                        }
                        Err(error) => {
                            last_error = Some(error);
                            continue;
                        }
                    }
                }
            };
            let result = (|| {
                self.check()?;
                let mut guard = loop {
                    match slot.try_lock() {
                        Ok(guard) => break guard,
                        Err(std::sync::TryLockError::Poisoned(_)) => {
                            anyhow::bail!("analysis model lock poisoned")
                        }
                        Err(std::sync::TryLockError::WouldBlock) => {
                            self.check()?;
                            std::thread::park_timeout(std::time::Duration::from_millis(10));
                        }
                    }
                };
                self.check()?;
                let model = guard
                    .as_mut()
                    .and_then(|session| session.model.as_mut())
                    .context("leased analysis model was unloaded")?;
                let result = run(model);
                self.check()?;
                result
            })();
            drop(lease);
            self.manager
                .trim_idle_cpu_to_budget(CPU_RESIDENT_BUDGET, &self.gpu);
            return result;
        }
        self.check()?;
        if kind.strict() {
            return Err(last_error.context("no analysis execution provider available")?);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn analysis_clients_share_manager_and_keys_separate_models_devices_providers_and_options() {
        assert!(Arc::ptr_eq(&global_manager(), &global_manager()));
        let kind = AnalysisModelKind::Scrfd;
        let key = model_key(kind, [1; 32], None, "cuda", "GPU-one");
        for changed in [
            model_key(kind, [2; 32], None, "cuda", "GPU-one"),
            model_key(kind, [1; 32], Some([3; 32]), "cuda", "GPU-one"),
            model_key(kind, [1; 32], None, "cuda", "GPU-two"),
            model_key(kind, [1; 32], None, "cpu", "GPU-one"),
            model_key(
                AnalysisModelKind::Landmark142,
                [1; 32],
                None,
                "cuda",
                "GPU-one",
            ),
        ] {
            assert_ne!(key, changed);
            assert_ne!(key.slot_label(), changed.slot_label());
        }
        let mut options = key.clone();
        options.session_options_hash[0] ^= 1;
        assert_ne!(key.slot_label(), options.slot_label());
        assert_eq!(
            model_key(kind, [1; 32], None, "cpu", "GPU-one"),
            model_key(kind, [1; 32], None, "cpu", "GPU-two")
        );
    }
}
