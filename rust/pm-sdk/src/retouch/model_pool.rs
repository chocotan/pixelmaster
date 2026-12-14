//! Typed retouch adapter and business policies for shared runtime model residency.

pub(crate) use super::features::preprocess::RetouchPreprocessCache;
use super::*;
use crate::cache_hub::SessionCacheHub;
use crate::runtime::model_manager::{self, ManagedModel, ModelManager};
use pm_render_contract::gpu_budget::{
    GpuAdmissionDecision, GpuConsumerKind, GpuPriority, GpuReservationLease, GpuReservationRequest,
};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

pub(crate) type RetouchModelPool = ModelManager<RetouchEndpointModel>;
pub(crate) type RetouchModelKey = model_manager::ModelKey;
pub(crate) type AcquireSlotOutcome = model_manager::AcquireSlotOutcome<RetouchEndpointModel>;
pub(crate) type PoolSlotLease = model_manager::PoolSlotLease<RetouchEndpointModel>;

pub(super) fn preferred_provider(cpu: bool) -> &'static str {
    if cpu {
        "cpu"
    } else if cfg!(windows) {
        "auto"
    } else if cfg!(target_os = "macos") {
        "coreml"
    } else {
        "cuda"
    }
}

impl ManagedModel for RetouchEndpointModel {
    const RECLAIM_HOOK_ID: &'static str = "retouch_model_pool";

    fn is_loaded(&self) -> bool {
        self.session_loaded()
    }

    fn is_cpu(&self) -> bool {
        self.execution_provider() == Some(pm_ai::retouch_endpoint::RetouchExecutionProvider::Cpu)
    }

    fn unload(&mut self) {
        self.unload_session();
    }
}

impl ModelManager<RetouchEndpointModel> {
    pub fn global() -> Arc<Self> {
        static GLOBAL: OnceLock<Arc<RetouchModelPool>> = OnceLock::new();
        Arc::clone(GLOBAL.get_or_init(|| Arc::new(Self::default())))
    }
}

pub(crate) struct WarmupState {
    pub foreground: Arc<AtomicUsize>,
    generation: Arc<AtomicU64>,
    preprocess_epoch: Arc<Mutex<u64>>,
}

impl Default for WarmupState {
    fn default() -> Self {
        Self {
            foreground: Arc::new(AtomicUsize::new(0)),
            generation: Arc::new(AtomicU64::new(0)),
            preprocess_epoch: Arc::new(Mutex::new(0)),
        }
    }
}

pub(crate) struct ForegroundLease {
    foreground: Arc<AtomicUsize>,
    gpu_coord: Option<Arc<crate::runtime::GlobalGpuBudgetCoordinator>>,
}

impl WarmupState {
    pub fn enter(&self) -> ForegroundLease {
        self.foreground.fetch_add(1, Ordering::AcqRel);
        ForegroundLease {
            foreground: self.foreground.clone(),
            gpu_coord: None,
        }
    }

    pub fn enter_with_gpu(
        &self,
        gpu_coord: Arc<crate::runtime::GlobalGpuBudgetCoordinator>,
    ) -> ForegroundLease {
        let count = self.foreground.fetch_add(1, Ordering::AcqRel) + 1;
        if count == 1 {
            gpu_coord.set_foreground_active(true);
        }
        ForegroundLease {
            foreground: self.foreground.clone(),
            gpu_coord: Some(gpu_coord),
        }
    }

    pub fn invalidate(&self) {
        self.generation.fetch_add(1, Ordering::AcqRel);
        let mut epoch = self
            .preprocess_epoch
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        *epoch = epoch.wrapping_add(1);
    }

    pub(in crate::retouch) fn preprocess_epoch(&self) -> (Arc<Mutex<u64>>, u64) {
        let epoch = *self
            .preprocess_epoch
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        (Arc::clone(&self.preprocess_epoch), epoch)
    }
}

impl Drop for ForegroundLease {
    fn drop(&mut self) {
        let prev = self.foreground.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            if let Some(gpu) = &self.gpu_coord {
                gpu.set_foreground_active(false);
            }
        }
    }
}

pub(crate) fn estimate_model_resident_bytes(preset: pm_ai::retouch_endpoint::RetouchPreset) -> u64 {
    preset
        .model_bytes()
        .saturating_mul(3)
        .saturating_div(2)
        .saturating_add(160 * 1024 * 1024)
        .max(192 * 1024 * 1024)
}

impl Session {
    /// Speculative startup prewarm after `first_paint + idle` (`P0-1`, `P1-1`).
    /// Never bypasses GPU tier caps (`conservative_unknown` => `startup_top_k == 0`), always
    /// uses `canonical_prewarm_shape()` (`256/512/832px`), and yields on foreground work.
    pub fn prewarm_retouch_background(&mut self) {
        if self.doc.analysis.is_none() {
            return;
        }
        let Some(directory) = self.config.retouch_models_dir.clone() else {
            return;
        };
        if let Err(error) = self.configure_ai_runtime() {
            eprintln!("[pm-sdk] prewarm runtime unavailable: {error:#}");
            return;
        }

        let gpu_coord = self.cache_hub.gpu_coordinator();
        let (tier, _) = gpu_coord.resolved_tier();
        let cpu =
            self.config.backend == crate::Backend::Cpu || pm_ai::session::pm_ai_cpu_enabled();

        // In conservative unknown-VRAM mode, speculative GPU prewarm is explicitly forbidden.
        if !cpu && (tier.conservative_mode || tier.startup_top_k == 0) {
            return;
        }

        let mut jobs = Vec::new();
        let max_warmup = if cpu {
            self.retouch
                .vram_strategy
                .max_resident_cpu_retouch_sessions()
        } else {
            tier.startup_top_k
                .min(self.retouch.vram_strategy.max_resident_retouch_sessions())
        };
        if max_warmup == 0 {
            return;
        }

        for spec in super::registry::registered_model_warmup_stages() {
            if jobs.len() >= max_warmup {
                break;
            }
            let index = spec.id.index();
            let key = spec.preset.key();
            let paths = pm_ai::model_paths::resolve_retouch_paths(&directory, key);
            if !paths.model.is_file() {
                continue;
            }
            self.retouch.touch_model(index);
            jobs.push((
                STAGE_SPECS[index].preset,
                self.retouch.models[index].clone(),
                paths.model.clone(),
                if spec.id.is_tiled() { "tiled" } else { "single_pass" },
            ));
        }

        let generation = self.warmup.generation.fetch_add(1, Ordering::AcqRel) + 1;
        let current = self.warmup.generation.clone();
        let foreground = self.warmup.foreground.clone();
        let cache_dir = self.config.cache_dir.clone();
        let cache_store = self.cache_hub.store().cloned();
        let slots = self.retouch.models.clone();
        let cpu_limit = self
            .retouch
            .vram_strategy
            .max_resident_cpu_retouch_sessions();
        let device_uuid = gpu_coord.device_key().canonical_uuid_or_key();
        let cache_hub = Arc::clone(&self.cache_hub);
        let pool = Arc::clone(&self.retouch_pool);
        pool.ensure_reclaim_hook(&gpu_coord);

        let result = std::thread::Builder::new()
            .name("pm-retouch-prewarm".into())
            .spawn(move || {
                for (preset, slot, model_path, tiling) in jobs {
                    while foreground.load(Ordering::Acquire) > 0 {
                        if current.load(Ordering::Acquire) != generation {
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(20));
                    }
                    if current.load(Ordering::Acquire) != generation
                        || gpu_coord.pressure_trim_requested()
                    {
                        return;
                    }
                    let cpu_residents = slots
                        .iter()
                        .filter_map(|s| s.try_lock().ok())
                        .filter(|s| {
                            s.as_ref().is_some_and(|m| {
                                m.session_loaded()
                                    && m.execution_provider()
                                        == Some(
                                            pm_ai::retouch_endpoint::RetouchExecutionProvider::Cpu,
                                        )
                            })
                        })
                        .count();
                    if cpu_residents >= cpu_limit
                        && slot
                            .try_lock()
                            .ok()
                            .is_some_and(|m| m.as_ref().is_none_or(|m| !m.session_loaded()))
                    {
                        break;
                    }

                    let resident_bytes = estimate_model_resident_bytes(preset);
                    let (model_sha, ext_sha) = cache_hub
                        .model_digests(&model_path)
                        .unwrap_or(([0; 32], None));
                    let mut use_cpu = cpu;
                    let mut pool_key = RetouchModelKey::build_with_contract(
                        preset.key(),
                        model_sha,
                        ext_sha,
                        preferred_provider(use_cpu),
                        &device_uuid,
                        tiling,
                        true,
                    );
                    let ticket = match pool.acquire_or_begin_load(
                        &pool_key,
                        Arc::clone(&slot),
                        &gpu_coord,
                    ) {
                        AcquireSlotOutcome::Hit { .. } => {
                            continue;
                        }
                        AcquireSlotOutcome::LoadOwner(t) => t,
                    };

                    let mut _gpu_lease: Option<GpuReservationLease> = None;
                    let active_ticket = if !use_cpu {
                        let req = GpuReservationRequest {
                            consumer: GpuConsumerKind::Warmup,
                            priority: GpuPriority::Speculative,
                            resident_bytes,
                            verified_peak_workspace_bytes: Some(
                                preset.model_bytes().max(48 * 1024 * 1024),
                            ),
                            fallback_workspace_bytes: 96 * 1024 * 1024,
                            adds_model_session: true,
                            allow_cpu_fallback: false,
                            label: format!("warmup:{}", preset.key()),
                        };
                        match ticket.reserve_gpu_slot(&req) {
                            GpuAdmissionDecision::Granted { reservation_id } => {
                                _gpu_lease = Some(GpuReservationLease::new(
                                    reservation_id,
                                    gpu_coord.clone(),
                                ));
                                ticket
                            }
                            GpuAdmissionDecision::DegradeToCpu { .. } => {
                                ticket.cancel();
                                use_cpu = true;
                                pool_key = RetouchModelKey::build_with_contract(
                                    preset.key(),
                                    model_sha,
                                    ext_sha,
                                    "cpu",
                                    &device_uuid,
                                    tiling,
                                    true,
                                );
                                match pool.acquire_or_begin_load(
                                    &pool_key,
                                    Arc::clone(&slot),
                                    &gpu_coord,
                                ) {
                                    AcquireSlotOutcome::Hit { .. } => continue,
                                    AcquireSlotOutcome::LoadOwner(t) => t,
                                }
                            }
                            GpuAdmissionDecision::Rejected { .. } => {
                                ticket.cancel();
                                return;
                            }
                        }
                    } else {
                        ticket
                    };

                    let slot = Arc::clone(active_ticket.slot());
                    let outcome = (|| -> Result<bool> {
                        let mut guard = slot
                            .lock()
                            .map_err(|_| anyhow::anyhow!("model prewarm lock poisoned"))?;
                        if guard.is_none() {
                            let paths =
                                pm_ai::model_paths::resolve_retouch_paths(&directory, preset.key());
                            let mut model = if use_cpu {
                                RetouchEndpointModel::new_research(preset, paths)?
                            } else {
                                RetouchEndpointModel::new_accelerated(preset, paths)?
                            };
                            model.set_cache_dir(cache_dir.clone());
                            model.set_cache_store(cache_store.clone());
                            *guard = Some(model);
                        }
                        let model = guard.as_mut().unwrap();
                        let (pw, ph) = model.canonical_prewarm_shape();
                        model.prewarm_shape(ph, pw)?;
                        Ok(model.execution_provider()
                            == Some(pm_ai::retouch_endpoint::RetouchExecutionProvider::Cpu))
                    })();

                    match outcome {
                        Ok(actual_cpu) => {
                            active_ticket.finish_ready(resident_bytes, use_cpu || actual_cpu);
                        }
                        Err(error) => {
                            active_ticket.cancel();
                            eprintln!("[pm-sdk] prewarm {}: {error:#}", preset.key());
                        }
                    }
                    std::thread::yield_now();
                }
            });
        if let Err(error) = result {
            eprintln!("[pm-sdk] could not start model prewarm: {error}");
        }
    }
}

/// Keep `SessionCacheHub` type referenced from `model_pool.rs`.
#[allow(dead_code)]
fn _cache_hub_link(_hub: &SessionCacheHub) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retouch_clients_share_the_runtime_model_manager() {
        let first: Arc<ModelManager<RetouchEndpointModel>> = RetouchModelPool::global();
        let second = RetouchModelPool::global();
        assert!(Arc::ptr_eq(&first, &second));
        assert_eq!(RetouchEndpointModel::RECLAIM_HOOK_ID, "retouch_model_pool");
    }

    #[test]
    fn foreground_lease_always_releases_background_work_and_switch_invalidates_old_jobs() {
        let state = WarmupState::default();
        let generation = state.generation.load(Ordering::Acquire);
        {
            let _lease = state.enter();
            assert!(state.foreground.load(Ordering::Acquire) > 0);
            {
                let _nested = state.enter();
                assert_eq!(state.foreground.load(Ordering::Acquire), 2);
            }
            assert_eq!(state.foreground.load(Ordering::Acquire), 1);
            state.invalidate();
            assert_ne!(state.generation.load(Ordering::Acquire), generation);
        }
        assert_eq!(state.foreground.load(Ordering::Acquire), 0);
    }
}
