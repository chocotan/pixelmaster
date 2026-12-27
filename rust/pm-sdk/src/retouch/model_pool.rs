//! Typed retouch adapter and business policies for shared runtime model residency.

pub(crate) use super::features::preprocess::RetouchPreprocessCache;
use super::*;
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

impl ManagedModel for RetouchEndpointModel {
    const RECLAIM_HOOK_ID: &'static str = "retouch_model_pool";

    fn is_loaded(&self) -> bool {
        self.session_loaded()
    }

    fn is_cpu(&self) -> bool {
        self.execution_provider() == Some(pm_ai::retouch_endpoint::RetouchExecutionProvider::Cpu)
    }

    fn matches_provider(&self, ep: &str) -> bool {
        self.execution_provider().is_some_and(|provider| provider.label().eq_ignore_ascii_case(ep))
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

impl Drop for WarmupState {
    fn drop(&mut self) {
        self.generation.fetch_add(1, Ordering::AcqRel);
    }
}

pub(crate) struct ForegroundLease {
    foreground: Arc<AtomicUsize>,
    gpu_coord: Option<Arc<crate::runtime::GlobalGpuBudgetCoordinator>>,
}

impl WarmupState {
    pub fn enter(&self) -> ForegroundLease {
        self.foreground.fetch_add(1, Ordering::AcqRel);
        self.generation.fetch_add(1, Ordering::AcqRel);
        ForegroundLease {
            foreground: self.foreground.clone(),
            gpu_coord: None,
        }
    }

    pub fn enter_with_gpu(
        &self,
        gpu_coord: Arc<crate::runtime::GlobalGpuBudgetCoordinator>,
    ) -> ForegroundLease {
        let mut lease = self.enter();
        gpu_coord.enter_foreground();
        lease.gpu_coord = Some(gpu_coord);
        lease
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
        self.foreground.fetch_sub(1, Ordering::AcqRel);
        if let Some(gpu) = &self.gpu_coord {
            gpu.leave_foreground();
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
    /// Only recent explicit model requests are candidates. Never discover or enable stages.
    pub fn prewarm_retouch_background(&mut self) {
        let generation = self.warmup.generation.fetch_add(1, Ordering::AcqRel) + 1;
        if self.doc.analysis.is_none() || self.retouch.model_lru.is_empty()
            || self.warmup.foreground.load(Ordering::Acquire) != 0 {
            return;
        }
        let Some(directory) = self.config.retouch_models_dir.clone() else {
            return;
        };
        let gpu_coord = self.cache_hub.gpu_coordinator();
        let epoch = gpu_coord.prewarm_epoch();
        if gpu_coord.pressure_trim_requested() { gpu_coord.clear_pressure_flags_if_relaxed(); }
        if !gpu_coord.can_prewarm(epoch) { return; }
        let (tier, _) = gpu_coord.resolved_tier();
        let cpu =
            self.config.backend == crate::Backend::Cpu || pm_ai::session::pm_ai_cpu_enabled();

        // In conservative unknown-VRAM mode, speculative GPU prewarm is explicitly forbidden.
        if !cpu && (tier.conservative_mode || tier.startup_top_k == 0
            || gpu_coord.device_key().physical_uuid().is_none()) {
            return;
        }

        let limit = if cpu {
            self.retouch.vram_strategy.max_resident_cpu_retouch_sessions()
        } else {
            self.retouch.vram_strategy.max_resident_retouch_sessions()
        };
        let max_warmup = if cpu {
            limit.min(1)
        } else {
            let free_slots = tier.global_session_cap.saturating_sub(gpu_coord.snapshot().reserved_sessions);
            limit.min(tier.startup_top_k).min(free_slots)
        };
        let jobs: Vec<_> = self.retouch.model_lru.iter().rev().filter_map(|&i| {
            let spec = STAGE_SPECS[i];
            if matches!(
                spec.id,
                StageId::HairSmooth
                    | StageId::JawlineEnhance
                    | StageId::ClothesWrinkle
                    | StageId::FaceNeutralGrayFlat
                    | StageId::FaceNeutralGrayStereo
            ) || (spec.id == StageId::FaceDeoil && pm_ai::qyg_v21::is_installed(&directory))
                || (spec.id == StageId::EyelidEnhance && pm_ai::eyelid_v2::is_installed(&directory))
            {
                return None;
            }
            let digests = self.retouch.last_model_digests[i]?;
            Some((spec.preset, digests, if spec.id.is_tiled() { "tiled" } else { "single_pass" }))
        }).collect();
        if max_warmup == 0 || jobs.is_empty() || self.configure_ai_runtime().is_err() { return; }
        let current = self.warmup.generation.clone();
        let foreground = self.warmup.foreground.clone();
        let cache_dir = self.config.cache_dir.clone();
        let cache_store = self.cache_hub.store().cloned();
        let device_uuid = gpu_coord.device_key().canonical_uuid_or_key();
        let cache_hub = Arc::clone(&self.cache_hub);
        let pool = Arc::clone(&self.retouch_pool);
        pool.ensure_reclaim_hook(&gpu_coord);

        let result = std::thread::Builder::new()
            .name("pm-retouch-prewarm".into())
            .spawn(move || {
                let idle = || current.load(Ordering::Acquire) == generation
                    && foreground.load(Ordering::Acquire) == 0 && gpu_coord.can_prewarm(epoch)
                    && Arc::ptr_eq(&cache_hub.gpu_coordinator(), &gpu_coord);
                let mut warmed = 0;
                for (preset, digests, tiling) in jobs {
                    if warmed >= max_warmup || !idle() { return; }
                    let resident_bytes = estimate_model_resident_bytes(preset);
                    let ep = if cpu { "cpu" } else { "cuda" };
                    let key = RetouchModelKey::build_with_contract(
                        preset.key(), digests.0, digests.1, ep, &device_uuid, tiling, true,
                    );
                    let paths = pm_ai::model_paths::resolve_retouch_paths(&directory, preset.key());
                    if cache_hub.model_digests(&paths.model).ok() != Some(digests) { continue; }
                    let candidate = if cpu {
                        RetouchEndpointModel::new_research(preset, paths)
                    } else if let Some(dev) = pm_ai::session::active_cuda_device_id() {
                        RetouchEndpointModel::new_cuda_on_device(preset, paths, dev)
                    } else {
                        RetouchEndpointModel::new_accelerated_strict(preset, paths)
                    };
                    let Ok(mut model) = candidate else { continue };
                    model.set_cache_dir(cache_dir.clone());
                    model.set_cache_store(cache_store.clone());
                    let (h, w) = model.canonical_prewarm_shape();
                    let shape = format!("1x{}x{h}x{w}", preset.input_channels());
                    let peak = gpu_coord.verified_shape_peak(&key.slot_label(), &shape);
                    if !cpu && peak.is_none() { continue; }
                    if !idle() { return; }
                    let Some(ticket) = pool.try_begin_prewarm(&key, &gpu_coord, limit) else { continue };
                    let _workspace = if !cpu {
                        let req = GpuReservationRequest {
                            consumer: GpuConsumerKind::Warmup,
                            priority: GpuPriority::Speculative,
                            resident_bytes,
                            verified_peak_workspace_bytes: peak,
                            fallback_workspace_bytes: 0,
                            adds_model_session: true,
                            allow_cpu_fallback: false,
                            label: format!("warmup:{}", preset.key()),
                        };
                        let transfer = (h * w * (preset.input_channels() + preset.output_channels()) * 4) as u64;
                        match ticket.reserve_gpu_slot_with_transfer(&req, transfer) {
                            GpuAdmissionDecision::Granted { reservation_id } => {
                                Some(GpuReservationLease::new(reservation_id, gpu_coord.clone()))
                            }
                            _ => return,
                        }
                    } else {
                        None
                    };
                    // Drop the candidate before returning the slot and workspace on any failure.
                    let mut model = model;
                    if !idle() || model.prewarm_shape(h, w).is_err() || !idle() { return; }
                    if !model.matches_provider(ep) || !model.is_shape_warmed(h, w)
                        || cache_hub.model_digests(model.model_path()).ok() != Some(digests)
                        || !idle() { return; }
                    *ticket.slot().lock().unwrap_or_else(|p| p.into_inner()) = Some(model);
                    if !idle() { return; }
                    if ticket.finish_ready_checked(resident_bytes, cpu).is_err() { return; }
                    warmed += 1;
                }
            });
        if let Err(error) = result {
            eprintln!("[pm-sdk] could not start model prewarm: {error}");
        }
    }
}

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
