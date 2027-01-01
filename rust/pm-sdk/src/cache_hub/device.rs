//! Physical adapter pinning and transfer of an idle renderer to a foreground session.
use super::{BackgroundCacheHandle, SessionCacheHub};
use anyhow::Result;
use pm_cache::CachePartition;
use pm_render_contract::gpu_budget::{GpuBudgetCoordinator, PhysicalDeviceKey};
use pm_render_contract::GpuIdentity;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub(super) type Renderer = (Box<dyn pm_engine::RenderBackend>, String);

pub(super) struct GpuBinding {
    identity: Option<GpuIdentity>,
    coordinator: Arc<crate::runtime::GlobalGpuBudgetCoordinator>,
}

impl SessionCacheHub {
    pub(super) fn unbound_gpu(root: Option<&Path>) -> GpuBinding {
        let lock_dir = root.map(|r| r.join(CachePartition::IndexAndControl.subdir()));
        GpuBinding {
            identity: None,
            coordinator: crate::runtime::global_gpu_coordinator(PhysicalDeviceKey::default(), lock_dir),
        }
    }

    pub fn gpu_coordinator(&self) -> Arc<crate::runtime::GlobalGpuBudgetCoordinator> {
        self.gpu.lock().unwrap_or_else(|p| p.into_inner()).coordinator.clone()
    }

    pub fn gpu_lock_dir(&self) -> Option<PathBuf> {
        self.cache_root
            .as_ref()
            .map(|r| r.join(CachePartition::IndexAndControl.subdir()))
    }

    pub(crate) fn execution_targets(&self, cpu_only: bool) -> Vec<crate::runtime::ExecutionTarget> {
        crate::runtime::ordered_execution_targets(
            self.gpu_coordinator(),
            self.gpu_lock_dir(),
            cpu_only,
        )
    }

    pub fn update_gpu_device_identity(&self, identity: &GpuIdentity) -> Result<()> {
        let key = PhysicalDeviceKey::from_renderer(identity);
        let lock_dir = self
            .cache_root
            .as_ref()
            .map(|r| r.join(CachePartition::IndexAndControl.subdir()));
        let coordinator = crate::runtime::global_gpu_coordinator(key, lock_dir);
        let mut gpu = self.gpu.lock().unwrap_or_else(|p| p.into_inner());
        anyhow::ensure!(gpu.identity.is_none() || Arc::ptr_eq(&gpu.coordinator, &coordinator),
            "renderer device differs from the adapter pinned for background analysis");
        *gpu = GpuBinding { identity: Some(identity.clone()), coordinator };
        Ok(())
    }

    pub(crate) fn take_renderer(&self, config: &crate::SdkConfig) -> Result<Renderer> {
        let mut pending = self.pending_renderer.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(renderer) = pending.take() {
            return Ok(renderer);
        }
        let renderer = config.spawn()?;
        self.update_gpu_device_identity(renderer.0.backend_identity())?;
        Ok(renderer)
    }

    pub(crate) fn close_renderer(hub: &mut Arc<Self>) {
        let pending = hub.pending_renderer.lock().unwrap_or_else(|p| p.into_inner()).take();
        drop(pending);
        if let Some(owned) = Arc::get_mut(hub) {
            owned.gpu = Mutex::new(Self::unbound_gpu(owned.cache_root.as_deref()));
        } else {
            // Earlier jobs keep their device and ledger. Do not reopen or reconcile a live store.
            *hub = Arc::new(Self::with_storage(
                hub.cache_root.clone(), hub.store.clone(), hub.raw_coordinator.clone(),
            ));
        }
    }

    pub(crate) fn renderer_identity(&self) -> Option<GpuIdentity> {
        self.gpu.lock().unwrap_or_else(|p| p.into_inner()).identity.clone()
    }

    pub(crate) fn ensure_analysis_device(&self, config: &crate::SdkConfig) -> Result<()> {
        if config.backend == crate::Backend::Cpu || pm_ai::session::pm_ai_cpu_enabled() {
            return Ok(());
        }
        #[cfg(all(feature = "wgpu-backend", any(
            target_os = "linux", target_os = "windows", all(target_os = "macos", target_arch = "aarch64")
        )))]
        if self.renderer_identity().is_none() {
            // request_device can skip the first adapter. Hand off the usable renderer to Session.
            let mut pending = self.pending_renderer.lock().unwrap_or_else(|p| p.into_inner());
            if self.renderer_identity().is_none() {
                let renderer = config.spawn_renderer(true)?;
                self.update_gpu_device_identity(renderer.0.backend_identity())?;
                *pending = Some(renderer);
            }
        }
        Ok(())
    }
}

impl BackgroundCacheHandle {
    pub fn gpu_budget_snapshot(&self) -> pm_render_contract::gpu_budget::GpuBudgetSnapshot {
        self.hub.gpu_coordinator().snapshot()
    }
}
