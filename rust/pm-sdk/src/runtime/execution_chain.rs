//! Ordered AI execution-target degradation chain:
//! Primary GPU -> Secondary visible CUDA GPUs in ordinal order -> Platform GPU fallback -> CPU.
//!
//! Deliberately does NOT pre-select by free VRAM: callers always attempt the primary GPU first
//! and degrade along the chain only when a target is unavailable, VRAM-rejected, or fails.

use super::{global_gpu_coordinator, GlobalGpuBudgetCoordinator};
use pm_render_contract::gpu_budget::{GpuBudgetCoordinator as _, PhysicalDeviceKey};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Clone)]
pub(crate) enum ExecutionTarget {
    Gpu {
        /// Execution provider key used in `ModelKey` (`"cuda"`, `"coreml"`, `"directml"`).
        ep: &'static str,
        /// Explicit CUDA visible ordinal when `ep == "cuda"`.
        cuda_device_id: Option<i32>,
        /// Independent per-physical-GPU budget coordinator (own NVML probe, ledger, reclaim hooks).
        gpu: Arc<GlobalGpuBudgetCoordinator>,
        /// Canonical device key matching `gpu.device_key().canonical_uuid_or_key()`.
        device_uuid: String,
    },
    Cpu {
        /// Primary coordinator used for `ModelManager` CPU housekeeping and trace compatibility.
        gpu: Arc<GlobalGpuBudgetCoordinator>,
        /// `true` when CPU was explicitly requested (`Backend::Cpu` or `PM_AI_CPU=1`).
        explicit_cpu: bool,
    },
}

impl ExecutionTarget {
    pub(crate) fn ep(&self) -> &'static str {
        match self {
            Self::Gpu { ep, .. } => ep,
            Self::Cpu { .. } => "cpu",
        }
    }

    pub(crate) fn is_gpu(&self) -> bool {
        matches!(self, Self::Gpu { .. })
    }

    pub(crate) fn is_cpu(&self) -> bool {
        matches!(self, Self::Cpu { .. })
    }

    pub(crate) fn is_explicit_cpu(&self) -> bool {
        matches!(self, Self::Cpu { explicit_cpu: true, .. })
    }

    pub(crate) fn cuda_device_id(&self) -> Option<i32> {
        match self {
            Self::Gpu { cuda_device_id, .. } => *cuda_device_id,
            Self::Cpu { .. } => None,
        }
    }

    pub(crate) fn gpu(&self) -> &Arc<GlobalGpuBudgetCoordinator> {
        match self {
            Self::Gpu { gpu, .. } | Self::Cpu { gpu, .. } => gpu,
        }
    }

    pub(crate) fn device_uuid(&self) -> &str {
        match self {
            Self::Gpu { device_uuid, .. } => device_uuid,
            Self::Cpu { .. } => "cpu",
        }
    }

    pub(crate) fn display_label(&self) -> String {
        match self {
            Self::Gpu {
                ep,
                cuda_device_id: Some(dev),
                ..
            } => format!("{}:{dev}", ep.to_ascii_uppercase()),
            Self::Gpu {
                ep,
                cuda_device_id: None,
                ..
            } => ep.to_ascii_uppercase(),
            Self::Cpu { .. } => "CPU".to_string(),
        }
    }
}

/// Build the strict ordered execution-target chain for one ONNX model operation:
/// - Explicit CPU mode (`cpu_only` or `PM_AI_CPU=1`): `[Cpu(explicit=true)]`.
/// - GPU mode: `[PrimaryGpu, SecondaryCudaGpu1, ..., (DirectML on Windows), Cpu(explicit=false)]`.
pub(crate) fn ordered_execution_targets(
    primary_gpu: Arc<GlobalGpuBudgetCoordinator>,
    lock_dir: Option<PathBuf>,
    cpu_only: bool,
) -> Vec<ExecutionTarget> {
    if cpu_only || pm_ai::session::pm_ai_cpu_enabled() {
        return vec![ExecutionTarget::Cpu {
            gpu: primary_gpu,
            explicit_cpu: true,
        }];
    }

    let mut targets = Vec::new();
    let primary_uuid_key = primary_gpu.device_key().canonical_uuid_or_key();
    let primary_physical_uuid = primary_gpu.device_key().physical_uuid();

    #[cfg(target_os = "macos")]
    {
        let _ = (&lock_dir, &primary_physical_uuid);
        targets.push(ExecutionTarget::Gpu {
            ep: "coreml",
            cuda_device_id: None,
            gpu: Arc::clone(&primary_gpu),
            device_uuid: primary_uuid_key.clone(),
        });
    }

    #[cfg(not(target_os = "macos"))]
    {
        let cuda_devices = pm_ai::session::ordered_cuda_devices();
        let primary_matches_visible = primary_physical_uuid.as_ref().is_some_and(|p_uuid| {
            cuda_devices.iter().any(|c| {
                c.uuid
                    .as_deref()
                    .and_then(|u| {
                        PhysicalDeviceKey {
                            uuid: Some(u.to_string()),
                            ..Default::default()
                        }
                        .physical_uuid()
                    })
                    .as_deref()
                    == Some(p_uuid.as_str())
            })
        });

        if primary_matches_visible {
            let mut seen_uuids = Vec::new();
            // 1. Primary GPU strictly first (preserving the renderer's exact coordinator instance).
            if let Some(primary_candidate) = cuda_devices.iter().find(|c| {
                c.uuid
                    .as_deref()
                    .and_then(|u| {
                        PhysicalDeviceKey {
                            uuid: Some(u.to_string()),
                            ..Default::default()
                        }
                        .physical_uuid()
                    })
                    == primary_physical_uuid
            }) {
                seen_uuids.push(primary_uuid_key.clone());
                targets.push(ExecutionTarget::Gpu {
                    ep: "cuda",
                    cuda_device_id: Some(primary_candidate.ordinal),
                    gpu: Arc::clone(&primary_gpu),
                    device_uuid: primary_uuid_key.clone(),
                });
            }
            // 2. Remaining visible CUDA GPUs in strict ordinal order, each with its own coordinator.
            for candidate in &cuda_devices {
                let Some(raw_uuid) = candidate.uuid.as_ref() else {
                    continue;
                };
                let sec_key = PhysicalDeviceKey {
                    adapter_name: format!("CUDA:{}", candidate.ordinal),
                    backend: "cuda".into(),
                    pci_bus_id: None,
                    uuid: Some(raw_uuid.clone()),
                    device_index: Some(candidate.ordinal),
                };
                if sec_key.physical_uuid().is_none() {
                    continue;
                }
                let sec_uuid = sec_key.canonical_uuid_or_key();
                if seen_uuids.iter().any(|u| u == &sec_uuid) {
                    continue;
                }
                seen_uuids.push(sec_uuid.clone());
                let sec_coord = global_gpu_coordinator(sec_key, lock_dir.clone());
                targets.push(ExecutionTarget::Gpu {
                    ep: "cuda",
                    cuda_device_id: Some(candidate.ordinal),
                    gpu: sec_coord,
                    device_uuid: sec_uuid,
                });
            }
        } else if let Some(first_cuda) = cuda_devices.first() {
            // Single-device, Windows (without Linux CUDA UUID probe), unbound headless,
            // or isolated synthetic-device tests: attempt primary coordinator first, then degrade.
            targets.push(ExecutionTarget::Gpu {
                ep: "cuda",
                cuda_device_id: Some(first_cuda.ordinal),
                gpu: Arc::clone(&primary_gpu),
                device_uuid: primary_uuid_key.clone(),
            });
        }

        #[cfg(target_os = "windows")]
        {
            targets.push(ExecutionTarget::Gpu {
                ep: "directml",
                cuda_device_id: None,
                gpu: Arc::clone(&primary_gpu),
                device_uuid: primary_uuid_key,
            });
        }
    }

    targets.push(ExecutionTarget::Cpu {
        gpu: primary_gpu,
        explicit_cpu: false,
    });
    targets
}
