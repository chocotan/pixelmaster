use super::GlobalGpuBudgetCoordinator;
use pm_render_contract::gpu_budget::{GpuBudgetTierConfig, PhysicalDeviceKey};
use std::sync::atomic::Ordering;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PhysicalVramSample {
    pub total_bytes: u64,
    pub free_bytes: u64,
    pub used_bytes: u64,
}

pub trait PhysicalVramProbe: Send + Sync {
    fn probe(&self, key: &PhysicalDeviceKey) -> Option<PhysicalVramSample>;
}

/// Real NVML physical VRAM probe via dynamic `libnvidia-ml.so.1` lookup.
/// Returns `None` cleanly whenever NVML is unavailable so the coordinator falls back to
/// conservative unknown-VRAM mode instead of guessing.
#[derive(Debug, Default)]
pub struct NvmlPhysicalVramProbe;

#[cfg(target_os = "linux")]
mod nvml_dl {
    use super::PhysicalVramSample;
    use pm_render_contract::gpu_budget::PhysicalDeviceKey;
    use std::ffi::{c_char, c_int, c_void, CString};
    use std::sync::OnceLock;

    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct NvmlMemory {
        total: u64,
        free: u64,
        used: u64,
    }

    struct NvmlSymbols {
        by_uuid: unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int,
        mem_info: unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int,
    }

    // Function pointers resolved from `RTLD_NODELETE` NVML handle live for process lifetime.
    unsafe impl Send for NvmlSymbols {}
    unsafe impl Sync for NvmlSymbols {}

    fn nvml_symbols() -> Option<&'static NvmlSymbols> {
        static SYMS: OnceLock<Option<NvmlSymbols>> = OnceLock::new();
        SYMS.get_or_init(|| unsafe {
            // RTLD_NOW (0x2) | RTLD_NODELETE (0x1000) keeps NVML initialized once per process.
            let handle = dlopen(c"libnvidia-ml.so.1".as_ptr(), 0x1002);
            if handle.is_null() {
                return None;
            }
            let init_sym = dlsym(handle, c"nvmlInit_v2".as_ptr());
            let by_uuid_sym = dlsym(handle, c"nvmlDeviceGetHandleByUUID".as_ptr());
            let mem_sym = dlsym(handle, c"nvmlDeviceGetMemoryInfo".as_ptr());
            if init_sym.is_null() || mem_sym.is_null() || by_uuid_sym.is_null() {
                return None;
            }
            let init: unsafe extern "C" fn() -> c_int = std::mem::transmute(init_sym);
            if init() != 0 {
                return None;
            }
            Some(NvmlSymbols {
                by_uuid: std::mem::transmute(by_uuid_sym),
                mem_info: std::mem::transmute(mem_sym),
            })
        })
        .as_ref()
    }

    pub(super) fn query(key: &PhysicalDeviceKey) -> Option<PhysicalVramSample> {
        // Vulkan and CUDA ordinals are not NVML indices, even on a single visible adapter.
        let hex = key.physical_uuid()?;
        let uuid = CString::new(format!(
            "GPU-{}-{}-{}-{}-{}",
            &hex[..8],
            &hex[8..12],
            &hex[12..16],
            &hex[16..20],
            &hex[20..]
        ))
        .ok()?;
        let syms = nvml_symbols()?;
        unsafe {
            let mut dev = std::ptr::null_mut();
            if (syms.by_uuid)(uuid.as_ptr(), &mut dev) != 0 || dev.is_null() {
                return None;
            }
            let mut mem = NvmlMemory::default();
            if (syms.mem_info)(dev, &mut mem) == 0 && mem.total > 0 {
                Some(PhysicalVramSample {
                    total_bytes: mem.total,
                    free_bytes: mem.free,
                    used_bytes: mem.used,
                })
            } else {
                None
            }
        }
    }
}

impl PhysicalVramProbe for NvmlPhysicalVramProbe {
    fn probe(&self, key: &PhysicalDeviceKey) -> Option<PhysicalVramSample> {
        #[cfg(target_os = "linux")]
        {
            nvml_dl::query(key)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = key;
            None
        }
    }
}

impl GlobalGpuBudgetCoordinator {
    pub fn set_tier_override_for_test(&self, tier: Option<GpuBudgetTierConfig>) {
        *self.tier_override.lock().unwrap_or_else(|p| p.into_inner()) = tier;
    }

    pub fn resolved_tier(&self) -> (GpuBudgetTierConfig, Option<PhysicalVramSample>) {
        // Probe strictly outside `self.state` and `self.tier_override` locks.
        let sample = self.probe.probe(&self.device_key).filter(|s| {
            s.total_bytes > 0 && s.free_bytes <= s.total_bytes && s.used_bytes <= s.total_bytes
        });
        let override_tier = self
            .tier_override
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone();
        let mut tier = override_tier.unwrap_or_else(|| {
            GpuBudgetTierConfig::for_total_vram_bytes(sample.map(|s| s.total_bytes))
        });
        if let Some(limit) = self.app_limit {
            tier.app_cap_bytes = tier.app_cap_bytes.min(limit);
            tier.session_resident_cap_bytes =
                tier.session_resident_cap_bytes.min(tier.app_cap_bytes);
        }
        (tier, sample)
    }

    pub fn clear_pressure_flags_if_relaxed(&self) {
        let (tier, sample) = self.resolved_tier();
        let st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        let under_app = st.total_bytes() <= tier.app_cap_bytes / 5 * 4;
        let under_phys = sample.is_none_or(|s| {
            s.free_bytes.saturating_sub(st.pending_bytes()) >= tier.min_physical_free_bytes
        });
        if under_app && under_phys {
            self.pressure_active.store(false, Ordering::Release);
            self.speculative_paused.store(false, Ordering::Release);
        }
    }
}
