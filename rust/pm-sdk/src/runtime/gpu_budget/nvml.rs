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

/// Real NVML physical VRAM probe via dynamic `libnvidia-ml.so.1` or system `nvml.dll` lookup.
/// Returns `None` cleanly whenever NVML is unavailable so the coordinator falls back to
/// conservative unknown-VRAM mode instead of guessing.
#[derive(Debug, Default)]
pub struct NvmlPhysicalVramProbe;

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod nvml_dl {
    use super::PhysicalVramSample;
    use pm_render_contract::gpu_budget::PhysicalDeviceKey;
    use std::ffi::{c_char, c_int, c_void, CStr, CString};
    use std::sync::OnceLock;

    #[cfg(target_os = "linux")]
    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    #[cfg(target_os = "windows")]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetSystemDirectoryA(path: *mut u8, size: u32) -> u32;
        fn LoadLibraryA(path: *const u8) -> *mut c_void;
        fn GetProcAddress(
            module: *mut c_void,
            name: *const c_char,
        ) -> Option<unsafe extern "system" fn() -> isize>;
    }

    #[cfg(target_os = "windows")]
    fn load_system_nvml() -> Option<*mut c_void> {
        // Never search the current directory or PATH for the driver DLL.
        let mut path = [0u8; 260];
        let suffix = b"\\nvml.dll\0";
        let len = unsafe { GetSystemDirectoryA(path.as_mut_ptr(), path.len() as u32) } as usize;
        if len == 0 || len > path.len() - suffix.len() {
            return None;
        }
        path[len..len + suffix.len()].copy_from_slice(suffix);
        Some(unsafe { LoadLibraryA(path.as_ptr()) })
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
        #[cfg(target_os = "windows")]
        count: unsafe extern "C" fn(*mut u32) -> c_int,
        #[cfg(target_os = "windows")]
        by_index: unsafe extern "C" fn(u32, *mut *mut c_void) -> c_int,
        #[cfg(target_os = "windows")]
        name: unsafe extern "C" fn(*mut c_void, *mut c_char, u32) -> c_int,
    }

    fn nvml_symbols() -> Option<&'static NvmlSymbols> {
        static SYMS: OnceLock<Option<NvmlSymbols>> = OnceLock::new();
        SYMS.get_or_init(|| unsafe {
            // Keep the module loaded for the lifetime of the cached NVML function pointers.
            #[cfg(target_os = "linux")]
            let handle = dlopen(c"libnvidia-ml.so.1".as_ptr(), 0x1002); // RTLD_NOW | RTLD_NODELETE
            #[cfg(target_os = "windows")]
            let handle = load_system_nvml()?;
            if handle.is_null() {
                return None;
            }
            #[cfg(target_os = "linux")]
            let symbol = |name: &CStr| std::ptr::NonNull::new(dlsym(handle, name.as_ptr()));
            #[cfg(target_os = "windows")]
            let symbol = |name: &CStr| GetProcAddress(handle, name.as_ptr());
            let init: unsafe extern "C" fn() -> c_int = std::mem::transmute(symbol(c"nvmlInit_v2")?);
            let syms = NvmlSymbols {
                by_uuid: std::mem::transmute(symbol(c"nvmlDeviceGetHandleByUUID")?),
                mem_info: std::mem::transmute(symbol(c"nvmlDeviceGetMemoryInfo")?),
                #[cfg(target_os = "windows")]
                count: std::mem::transmute(symbol(c"nvmlDeviceGetCount_v2")?),
                #[cfg(target_os = "windows")]
                by_index: std::mem::transmute(symbol(c"nvmlDeviceGetHandleByIndex_v2")?),
                #[cfg(target_os = "windows")]
                name: std::mem::transmute(symbol(c"nvmlDeviceGetName")?),
            };
            (init() == 0).then_some(syms)
        })
        .as_ref()
    }

    #[cfg(target_os = "windows")]
    fn unique_device(syms: &NvmlSymbols, adapter_name: &str) -> Option<*mut c_void> {
        let mut count = 0;
        if unsafe { (syms.count)(&mut count) } != 0 {
            return None;
        }
        // An unreadable device could be a second match. Never use a partial enumeration.
        let mut matched = None;
        for index in 0..count {
            let mut dev = std::ptr::null_mut();
            let mut name = [0u8; 96]; // NVML_DEVICE_NAME_BUFFER_SIZE
            unsafe {
                if (syms.by_index)(index, &mut dev) != 0
                    || dev.is_null()
                    || (syms.name)(dev, name.as_mut_ptr().cast(), name.len() as u32) != 0
                {
                    return None;
                }
            }
            let name = CStr::from_bytes_until_nul(&name).ok()?.to_bytes();
            if name.is_empty() {
                return None;
            }
            if name == adapter_name.as_bytes() {
                if matched.is_some() {
                    return None;
                }
                matched = Some(dev);
            }
        }
        matched
    }

    fn resolve_device(key: &PhysicalDeviceKey) -> Option<(&'static NvmlSymbols, *mut c_void)> {
        // Vulkan and CUDA ordinals are not NVML indices, even on a single visible adapter.
        #[cfg(target_os = "windows")]
        if key.uuid.as_deref().is_none_or(|id| id.starts_with("luid:")) && key.adapter_name.starts_with("NVIDIA ") {
            let syms = nvml_symbols()?;
            return Some((syms, unique_device(syms, &key.adapter_name)?));
        }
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
            Some((syms, dev))
        }
    }

    pub(super) fn query(key: &PhysicalDeviceKey) -> Option<PhysicalVramSample> {
        let (syms, dev) = resolve_device(key)?;
        unsafe {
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

#[cfg(target_os = "macos")]
mod macos_mem {
    use super::PhysicalVramSample;
    use pm_render_contract::gpu_budget::PhysicalDeviceKey;
    use std::ffi::{c_char, c_int, c_void};

    const HOST_VM_INFO64: c_int = 4;

    #[repr(C, align(8))]
    #[allow(dead_code)]
    #[derive(Clone, Copy, Default)]
    struct VmStatistics64 {
        free_count: u32,
        active_count: u32,
        inactive_count: u32,
        wire_count: u32,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: u32,
        speculative_count: u32,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: u32,
        throttled_count: u32,
        external_page_count: u32,
        internal_page_count: u32,
        total_uncompressed_pages_in_compressor: u64,
    }

    unsafe extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            oldp: *mut c_void,
            oldlenp: *mut usize,
            newp: *const c_void,
            newlen: usize,
        ) -> c_int;
        fn mach_host_self() -> u32;
        fn host_statistics64(
            host_priv: u32,
            flavor: c_int,
            host_info64_out: *mut c_void,
            host_info64_out_cnt: *mut u32,
        ) -> c_int;
    }

    fn sysctl_u64(name: &std::ffi::CStr) -> Option<u64> {
        let mut value: u64 = 0;
        let mut len = std::mem::size_of::<u64>();
        let rc = unsafe {
            sysctlbyname(
                name.as_ptr(),
                (&mut value as *mut u64).cast::<c_void>(),
                &mut len,
                std::ptr::null(),
                0,
            )
        };
        (rc == 0 && len == std::mem::size_of::<u64>() && value > 0).then_some(value)
    }

    fn sysctl_i32(name: &std::ffi::CStr) -> Option<i32> {
        let mut value: i32 = 0;
        let mut len = std::mem::size_of::<i32>();
        let rc = unsafe {
            sysctlbyname(
                name.as_ptr(),
                (&mut value as *mut i32).cast::<c_void>(),
                &mut len,
                std::ptr::null(),
                0,
            )
        };
        (rc == 0 && len == std::mem::size_of::<i32>()).then_some(value)
    }

    pub(crate) fn physical_ram_bytes() -> Option<u64> {
        sysctl_u64(c"hw.memsize")
    }

    fn available_ram_bytes(total_ram: u64) -> Option<u64> {
        let page_size = sysctl_i32(c"hw.pagesize")
            .filter(|&p| p > 0)
            .map(|p| p as u64)
            .unwrap_or(16384);
        let mut stats = VmStatistics64::default();
        let mut count = (std::mem::size_of::<VmStatistics64>() / std::mem::size_of::<u32>()) as u32;
        let rc = unsafe {
            host_statistics64(
                mach_host_self(),
                HOST_VM_INFO64,
                (&mut stats as *mut VmStatistics64).cast::<c_void>(),
                &mut count,
            )
        };
        if rc != 0 {
            return None;
        }
        // Match Activity Monitor's non-reclaimable footprint (app internal + wired + compressed - purgeable).
        let used_pages = u64::from(stats.internal_page_count)
            .saturating_add(u64::from(stats.wire_count))
            .saturating_add(u64::from(stats.compressor_page_count))
            .saturating_sub(u64::from(stats.purgeable_count));
        let used_bytes = used_pages.saturating_mul(page_size);
        Some(total_ram.saturating_sub(used_bytes))
    }

    pub(super) fn query(_key: &PhysicalDeviceKey) -> Option<PhysicalVramSample> {
        let total_ram = physical_ram_bytes()?;
        let is_apple_silicon =
            cfg!(target_arch = "aarch64") || sysctl_i32(c"hw.optional.arm64") == Some(1);
        // Apple Silicon unified memory exposes ~67-75% as Metal recommendedMaxWorkingSetSize;
        // 70% maps 16 GB -> 11.2 GiB (12gb tier), 24 GB -> 16.8 GiB (16gb tier), 36+ GB -> 24gb tier.
        let gpu_total = if is_apple_silicon {
            (total_ram / 100).saturating_mul(70)
        } else {
            (total_ram / 2).min(12 * 1024 * 1024 * 1024)
        };
        if gpu_total == 0 {
            return None;
        }
        let free_bytes = available_ram_bytes(total_ram)
            .map(|avail| avail.min(gpu_total))
            .unwrap_or_else(|| (gpu_total / 4).saturating_mul(3));
        let used_bytes = gpu_total.saturating_sub(free_bytes);
        Some(PhysicalVramSample {
            total_bytes: gpu_total,
            free_bytes,
            used_bytes,
        })
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn macos_physical_ram_bytes() -> Option<u64> {
    macos_mem::physical_ram_bytes()
}

fn apply_simulated_free_cap(sample: PhysicalVramSample) -> PhysicalVramSample {
    let cap = std::env::var("PM_GPU_SIMULATED_FREE_MIB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .and_then(|mib| mib.checked_mul(1024 * 1024));
    match cap {
        Some(limit) if limit < sample.free_bytes => {
            let free_bytes = limit.min(sample.total_bytes);
            PhysicalVramSample {
                total_bytes: sample.total_bytes,
                free_bytes,
                used_bytes: sample.total_bytes.saturating_sub(free_bytes),
            }
        }
        _ => sample,
    }
}

impl PhysicalVramProbe for NvmlPhysicalVramProbe {
    fn probe(&self, key: &PhysicalDeviceKey) -> Option<PhysicalVramSample> {
        let adapter_fallback = || {
            pm_render_contract::gpu_budget::lookup_adapter_vram(&key.canonical_uuid_or_key()).map(
                |s| PhysicalVramSample {
                    total_bytes: s.total_bytes,
                    free_bytes: s.free_bytes,
                    used_bytes: s.used_bytes,
                },
            )
        };
        #[cfg(any(target_os = "linux", target_os = "windows"))]
        {
            nvml_dl::query(key)
                .or_else(adapter_fallback)
                .map(apply_simulated_free_cap)
        }
        #[cfg(target_os = "macos")]
        {
            macos_mem::query(key)
                .or_else(adapter_fallback)
                .map(apply_simulated_free_cap)
        }
        #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
        {
            adapter_fallback().map(apply_simulated_free_cap)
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
            if tier.conservative_mode && limit > tier.app_cap_bytes {
                // Allow explicit user `PM_GPU_BUDGET_MIB` to lift an unknown-VRAM device out of
                // the 4 GiB / 4-session conservative fallback.
                let mut upgraded = GpuBudgetTierConfig::for_total_vram_bytes(Some(limit));
                upgraded.app_cap_bytes = limit;
                upgraded.session_resident_cap_bytes =
                    upgraded.session_resident_cap_bytes.min(limit);
                tier = upgraded;
            } else {
                let effective = sample.map(|s| limit.min(s.total_bytes)).unwrap_or(limit);
                tier.app_cap_bytes = effective;
                tier.session_resident_cap_bytes =
                    tier.session_resident_cap_bytes.min(tier.app_cap_bytes);
            }
        }
        if let Some(cap) = self.session_cap_override {
            tier.global_session_cap = cap;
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
