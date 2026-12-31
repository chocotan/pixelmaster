use crate::pipeline_cache::{
    default_gpu_cache_dir, ManagedPipelineCache, PipelineCacheSlot, ValidationScopeGuard,
    ValidationToken,
};
use anyhow::{anyhow, bail, Context, Result};
use pm_render_contract::GpuIdentity;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

static CONTEXT_SEQ: AtomicU64 = AtomicU64::new(1);

/// Adapter indices are the unfiltered `Instance::enumerate_adapters` indices.
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub identity: GpuIdentity,
    context_id: u64,
    failure: Arc<Mutex<Option<String>>>,
    cancellation: Mutex<Option<Arc<std::sync::atomic::AtomicBool>>>,
    validation_guard: Mutex<()>,
    pipeline_cache: Option<Arc<ManagedPipelineCache>>,
}

impl GpuContext {
    pub fn new() -> Result<Self> {
        Self::new_with_cache_slot(PipelineCacheSlot::Ui, default_gpu_cache_dir())
    }

    /// Preserve the original enumeration indices for diagnostics and device identity.
    pub fn adapter_indices(adapters: &[wgpu::Adapter], selector: &str) -> Result<Vec<usize>> {
        let index = std::env::var_os(selector)
            .map(|value| {
                value
                    .to_str()
                    .and_then(|s| s.parse::<usize>().ok())
                    .with_context(|| format!("{selector} must be a nonnegative integer"))
            })
            .transpose()?;
        let low_power = match std::env::var("PM_GPU_PREFER").as_deref() {
            Ok("low_power") => true,
            Ok("high_performance") | Err(_) => false,
            Ok(other) => {
                bail!("invalid PM_GPU_PREFER={other}; expected low_power or high_performance")
            }
        };
        if let Some(index) = index {
            if index >= adapters.len() {
                bail!("{selector}={index} is outside enumerate_adapters");
            }
            return Ok(vec![index]);
        }
        let mut indices: Vec<_> = (0..adapters.len()).collect();
        indices.sort_by_key(|&index| {
            let info = adapters[index].get_info();
            adapter_rank(info.backend, info.device_type, low_power)
        });
        Ok(indices)
    }

    pub fn new_with_cache_slot(
        slot: PipelineCacheSlot,
        cache_dir: Option<PathBuf>,
    ) -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
            ..Default::default()
        });
        let adapters = instance.enumerate_adapters(wgpu::Backends::all());
        let mut errors = Vec::new();
        for index in Self::adapter_indices(&adapters, "PM_GPU_INDEX")? {
            let adapter = &adapters[index];
            let info = adapter.get_info();
            let supported = adapter.limits();
            let mut limits = wgpu::Limits::default().using_resolution(supported.clone());
            // A full analysis bank can exceed WebGPU's default 128 MiB binding limit.
            limits.max_storage_buffer_binding_size = supported.max_storage_buffer_binding_size;
            limits.max_buffer_size = supported.max_buffer_size;
            let supports_pipeline_cache = adapter.features().contains(wgpu::Features::PIPELINE_CACHE);
            let required_features = if supports_pipeline_cache {
                wgpu::Features::PIPELINE_CACHE
            } else {
                wgpu::Features::empty()
            };
            match pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("PixelMaster Phase 0"),
                    required_features,
                    required_limits: limits,
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            )) {
                Ok((device,queue)) => return Ok(Self::from_device(adapter, index, device, queue, slot, cache_dir)),
                Err(error) => errors.push(format!("{}: {error}", info.name)),
            }
        }
        bail!(
            "no usable Vulkan/DX12/Metal adapter (including software): {}",
            errors.join("; ")
        )
    }

    /// Wrap the actual presentation device. Cloning wgpu handles shares the queue and its ordering.
    pub fn from_device(
        adapter: &wgpu::Adapter, index: usize, device: wgpu::Device, queue: wgpu::Queue,
        slot: PipelineCacheSlot, cache_dir: Option<PathBuf>,
    ) -> Self {
        let info = adapter.get_info();
        let supports_pipeline_cache = device.features().contains(wgpu::Features::PIPELINE_CACHE);
        let failure = Arc::new(Mutex::new(None));
        let uncaptured = failure.clone();
        device.on_uncaptured_error(Box::new(move |error| {
            if let Ok(mut failure) = uncaptured.lock() {
                *failure = Some(error.to_string());
            }
        }));
        let lost = failure.clone();
        let uuid = crate::device_identity::adapter_uuid(adapter, &device).unwrap_or_default();
        let budget_key = pm_render_contract::gpu_budget::PhysicalDeviceKey {
            adapter_name: info.name.clone(),
            backend: format!("wgpu-{:?}", info.backend).to_lowercase(),
            uuid: Some(uuid.clone()),
            device_index: Some(index as i32),
            ..Default::default()
        }.canonical_uuid_or_key();
        if let Some(vram) = crate::device_identity::query_adapter_vram(adapter) {
            pm_render_contract::gpu_budget::register_adapter_vram(&budget_key, vram);
        }
        device.set_device_lost_callback(move |reason, message| {
            if matches!(reason, wgpu::DeviceLostReason::Unknown) {
                if let Some(coordinator) = pm_render_contract::gpu_budget::lookup_gpu_budget(&budget_key) {
                    coordinator.device_lost();
                }
            }
            if let Ok(mut failure) = lost.lock() {
                *failure = Some(format!("device lost: {reason:?}: {message}"));
            }
        });
        let pipeline_cache = if supports_pipeline_cache {
            Some(Arc::new(ManagedPipelineCache::load_or_create(
                &device,
                &info,
                slot,
                cache_dir.as_deref(),
            )))
        } else {
            None
        };
        Self {
            device,
            queue,
            identity: GpuIdentity {
                backend: format!("wgpu-{:?}", info.backend).to_lowercase(),
                device_index: index as i32,
                name: info.name,
                uuid,
                compute_capability_major: 0,
                compute_capability_minor: 0,
                cuda_driver_api_version: 0,
                nvidia_kernel_driver: String::new(),
                halide_target: String::new(),
                ptx_target: String::new(),
                platform_name: format!("{:?}", info.backend),
                platform_vendor: info.driver,
                device_vendor: format!("0x{:04x}", info.vendor),
                device_type: format!("{:?}", info.device_type),
            },
            context_id: CONTEXT_SEQ.fetch_add(1, Ordering::Relaxed),
            failure,
            cancellation: Mutex::new(None),
            validation_guard: Mutex::new(()),
            pipeline_cache,
        }
    }

    pub fn pipeline_cache(&self) -> Option<&wgpu::PipelineCache> {
        self.pipeline_cache.as_ref().map(|c| c.raw())
    }

    pub fn pipeline_cache_path(&self) -> Option<PathBuf> {
        self.pipeline_cache
            .as_ref()
            .and_then(|c| c.path().map(PathBuf::from))
    }

    pub fn mark_pipeline_cache_dirty(&self) {
        if let Some(cache) = &self.pipeline_cache {
            cache.mark_dirty();
        }
    }

    pub fn maybe_save_pipeline_cache(&self) {
        if let Some(cache) = &self.pipeline_cache {
            ManagedPipelineCache::maybe_save_throttled(cache);
        }
    }

    pub fn flush_pipeline_cache(&self) -> Result<()> {
        if let Some(cache) = &self.pipeline_cache {
            cache.flush_now()?;
        }
        Ok(())
    }

    /// Execute `f` inside a single-device serialized error scope (`P0-3`).
    /// Reentrant on the same thread+device so nested constructors never deadlock `validation_guard`.
    pub fn with_validation_scope<F, R>(&self, label: &str, f: F) -> Result<R>
    where
        F: FnOnce(&wgpu::Device, &ValidationToken<'_>) -> Result<R>,
    {
        let guard = ValidationScopeGuard::acquire(self.context_id, &self.validation_guard);
        let token = guard.token();
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let res = f(&self.device, &token);
        let err = pollster::block_on(self.device.pop_error_scope());
        drop(guard);
        if let Some(err) = err {
            bail!("{label} pipeline validation failed: {err}");
        }
        self.check()?;
        res
    }

    /// Execute `f` inside serialized Validation + OutOfMemory scopes on this device.
    pub fn with_validation_and_oom_scope<F, R>(&self, label: &str, f: F) -> Result<R>
    where
        F: FnOnce(&wgpu::Device, &ValidationToken<'_>) -> Result<R>,
    {
        let guard = ValidationScopeGuard::acquire(self.context_id, &self.validation_guard);
        let token = guard.token();
        self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let res = f(&self.device, &token);
        self.device.poll(wgpu::Maintain::Wait);
        let validation = pollster::block_on(self.device.pop_error_scope());
        let oom = pollster::block_on(self.device.pop_error_scope());
        drop(guard);
        if let Some(err) = validation {
            bail!("{label} validation failed: {err}");
        }
        if let Some(err) = oom {
            bail!("{label} out-of-memory: {err}");
        }
        self.check()?;
        res
    }

    pub fn set_cancellation_flag(&self,flag:Option<Arc<std::sync::atomic::AtomicBool>>) {
        *self.cancellation.lock().unwrap_or_else(|p|p.into_inner())=flag;
    }
    pub(crate) fn cancellation_flag(&self)->Arc<std::sync::atomic::AtomicBool> {
        self.cancellation.lock().unwrap_or_else(|p|p.into_inner()).clone().unwrap_or_default()
    }
    pub(crate) fn check_cancellation(&self)->Result<()> {
        if self.cancellation_flag().load(std::sync::atomic::Ordering::Acquire) {bail!("GPU render cancelled before submission");}
        Ok(())
    }
    pub fn check(&self) -> Result<()> {
        let failure = self
            .failure
            .lock()
            .map_err(|_| anyhow!("GPU error state poisoned"))?;
        if let Some(error) = failure.as_ref() {
            bail!("GPU unavailable: {error}");
        }
        Ok(())
    }
}

fn adapter_rank(backend: wgpu::Backend, kind: wgpu::DeviceType, low_power: bool) -> (bool, u8, u8) {
    (
        kind == wgpu::DeviceType::Cpu,
        backend_rank(backend),
        device_rank(kind, low_power),
    )
}

fn backend_rank(backend: wgpu::Backend) -> u8 {
    #[cfg(target_os = "windows")]
    let preferred = wgpu::Backend::Dx12;
    #[cfg(target_os = "macos")]
    let preferred = wgpu::Backend::Metal;
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let preferred = wgpu::Backend::Vulkan;
    u8::from(backend != preferred)
}

fn device_rank(kind: wgpu::DeviceType, low_power: bool) -> u8 {
    match (kind, low_power) {
        (wgpu::DeviceType::IntegratedGpu, true) | (wgpu::DeviceType::DiscreteGpu, false) => 0,
        (wgpu::DeviceType::DiscreteGpu, true) | (wgpu::DeviceType::IntegratedGpu, false) => 1,
        (wgpu::DeviceType::VirtualGpu, _) => 2,
        (wgpu::DeviceType::Other, _) => 3,
        (wgpu::DeviceType::Cpu, _) => 4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_preference_keeps_software_as_last_resort() {
        for low in [true, false] {
            assert!(
                device_rank(wgpu::DeviceType::Cpu, low)
                    > device_rank(wgpu::DeviceType::DiscreteGpu, low)
            );
        }
        assert_eq!(device_rank(wgpu::DeviceType::IntegratedGpu, true), 0);
        assert_eq!(device_rank(wgpu::DeviceType::DiscreteGpu, false), 0);
        for preferred in [
            wgpu::Backend::Vulkan,
            wgpu::Backend::Dx12,
            wgpu::Backend::Metal,
        ] {
            for alternate in [
                wgpu::Backend::Vulkan,
                wgpu::Backend::Dx12,
                wgpu::Backend::Metal,
            ] {
                assert!(
                    adapter_rank(alternate, wgpu::DeviceType::DiscreteGpu, false)
                        < adapter_rank(preferred, wgpu::DeviceType::Cpu, false)
                );
            }
        }
    }
}
