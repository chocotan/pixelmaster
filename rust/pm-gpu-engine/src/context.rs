use anyhow::{anyhow, bail, Context, Result};
use pm_render_contract::GpuIdentity;
use std::sync::{Arc, Mutex};

/// Adapter indices are the unfiltered `Instance::enumerate_adapters` indices.
pub struct GpuContext {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub identity: GpuIdentity,
    failure: Arc<Mutex<Option<String>>>,
}

impl GpuContext {
    pub fn new() -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
            ..Default::default()
        });
        let adapters = instance.enumerate_adapters(wgpu::Backends::all());
        let index = std::env::var("PM_GPU_INDEX")
            .ok()
            .map(|value| {
                value
                    .parse::<usize>()
                    .context("PM_GPU_INDEX must be a nonnegative integer")
            })
            .transpose()?;
        let low_power = match std::env::var("PM_GPU_PREFER").as_deref() {
            Ok("low_power") => true,
            Ok("high_performance") | Err(_) => false,
            Ok(other) => {
                bail!("invalid PM_GPU_PREFER={other}; expected low_power or high_performance")
            }
        };
        let mut candidates: Vec<_> = adapters.into_iter().enumerate().collect();
        if let Some(index) = index {
            candidates.retain(|(candidate, _)| *candidate == index);
            if candidates.is_empty() {
                bail!("PM_GPU_INDEX={index} is outside enumerate_adapters");
            }
        } else {
            candidates.sort_by_key(|(_, adapter)| {
                let info = adapter.get_info();
                adapter_rank(info.backend, info.device_type, low_power)
            });
        }
        let mut errors = Vec::new();
        for (index, adapter) in candidates {
            let info = adapter.get_info();
            let supported = adapter.limits();
            let mut limits = wgpu::Limits::default().using_resolution(supported.clone());
            // A full analysis bank can exceed WebGPU's default 128 MiB binding limit.
            let storage_cap = crate::texture_pool::DEFAULT_TEXTURE_BUDGET
                .min(supported.max_buffer_size)
                .min(u64::from(supported.max_storage_buffer_binding_size));
            limits.max_storage_buffer_binding_size = storage_cap as u32;
            limits.max_buffer_size = limits.max_buffer_size.min(supported.max_buffer_size).max(storage_cap);
            match pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("PixelMaster Phase 0"),
                    required_features: wgpu::Features::empty(),
                    required_limits: limits,
                    memory_hints: wgpu::MemoryHints::MemoryUsage,
                },
                None,
            )) {
                Ok((device, queue)) => {
                    let failure = Arc::new(Mutex::new(None));
                    let uncaptured = failure.clone();
                    device.on_uncaptured_error(Box::new(move |error| {
                        if let Ok(mut failure) = uncaptured.lock() {
                            *failure = Some(error.to_string());
                        }
                    }));
                    let lost = failure.clone();
                    device.set_device_lost_callback(move |reason, message| {
                        if let Ok(mut failure) = lost.lock() {
                            *failure = Some(format!("device lost: {reason:?}: {message}"));
                        }
                    });
                    return Ok(Self {
                        device,
                        queue,
                        identity: GpuIdentity {
                            backend: format!("wgpu-{:?}", info.backend).to_lowercase(),
                            device_index: index as i32,
                            name: info.name,
                            // wgpu does not expose a portable device UUID.
                            uuid: String::new(),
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
                        failure,
                    });
                }
                Err(error) => errors.push(format!("{}: {error}", info.name)),
            }
        }
        bail!(
            "no usable Vulkan/DX12/Metal adapter (including software): {}",
            errors.join("; ")
        )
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
