//! Physical device identity only: renderer ordinals and names are never UUID evidence.
use anyhow::{ensure, Context, Result};

pub fn canonical_uuid(value: &str) -> Option<String> {
    let value = value.trim();
    let value = value.strip_prefix("GPU-").unwrap_or(value);
    let hex: String = value.chars().filter(|&c| c != '-').collect();
    (hex.len() == 32
        && hex.bytes().all(|b| b.is_ascii_hexdigit())
        && hex.bytes().any(|b| b != b'0'))
    .then(|| hex.to_ascii_lowercase())
}

pub fn uuid_matches(a: &str, b: &str) -> bool {
    canonical_uuid(a).is_some_and(|a| canonical_uuid(b).as_ref() == Some(&a))
}

fn format_uuid(bytes: [u8; 16]) -> Option<String> {
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    canonical_uuid(&hex)?;
    Some(format!(
        "GPU-{}-{}-{}-{}-{}",
        &hex[..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..]
    ))
}

pub(crate) fn adapter_uuid(adapter: &wgpu::Adapter, _device: &wgpu::Device) -> Option<String> {
    #[cfg(target_os = "windows")]
    let info = adapter.get_info();
    #[cfg(target_os = "windows")]
    if info.backend == wgpu::Backend::Dx12 {
        // SAFETY: copy the native LUID while the adapter is borrowed, then release the HAL lock.
        let luid = unsafe {
            adapter.as_hal::<wgpu::hal::api::Dx12, _, _>(|hal| {
                let id = hal?.raw_adapter().GetDesc2().ok()?.AdapterLuid;
                Some((id.HighPart as u64) << 32 | u64::from(id.LowPart))
            })
        }.filter(|id| *id != 0)?;
        if info.vendor == 0x10de {
            if let Some(uuid) = windows_cuda::uuid_for_luid(luid) {
                return Some(uuid);
            }
        }
        return Some(format!("luid:{luid:016x}"));
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    // SAFETY: query only the selected adapter's physical device, inside its HAL borrow.
    unsafe {
        adapter.as_hal::<wgpu::hal::api::Vulkan, _, _>(|hal| {
            let hal = hal?;
            let shared = hal.shared_instance();
            let mut id = ash::vk::PhysicalDeviceIDProperties::default();
            let mut properties = ash::vk::PhysicalDeviceProperties2::default().push_next(&mut id);
            if shared.instance_api_version() >= ash::vk::API_VERSION_1_1 {
                shared
                    .raw_instance()
                    .get_physical_device_properties2(hal.raw_physical_device(), &mut properties);
            } else if shared
                .extensions()
                .contains(&ash::khr::get_physical_device_properties2::NAME)
            {
                ash::khr::get_physical_device_properties2::Instance::new(
                    shared.entry(),
                    shared.raw_instance(),
                )
                .get_physical_device_properties2(hal.raw_physical_device(), &mut properties);
            } else {
                return None;
            }
            #[cfg(target_os = "windows")]
            if id.device_luid_valid != 0 && (info.vendor != 0x10de || id.device_uuid == [0; 16]) {
                let luid = u64::from_le_bytes(id.device_luid);
                if luid != 0 {
                    return Some(format!("luid:{luid:016x}"));
                }
            }
            format_uuid(id.device_uuid)
        })
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    // SAFETY: use the renderer's own Metal device; never assume CoreML placement.
    unsafe {
        let _ = adapter;
        _device.as_hal::<wgpu::hal::api::Metal, _, _>(|hal| {
            let id = hal?.raw_device().lock().registry_id();
            (id != 0).then(|| format!("metal:{id:016x}"))
        })
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", all(target_os = "macos", target_arch = "aarch64"))))]
    {
        let _ = adapter;
        None
    }
}

/// Real non-NVIDIA (and fallback) physical VRAM budget probe using Vulkan `VK_EXT_memory_budget`
/// or DX12 `GetDesc2()` DedicatedVideoMemory.
pub fn query_adapter_vram(
    adapter: &wgpu::Adapter,
) -> Option<pm_render_contract::gpu_budget::AdapterVramStats> {
    use pm_render_contract::gpu_budget::AdapterVramStats;
    #[cfg(target_os = "windows")]
    if adapter.get_info().backend == wgpu::Backend::Dx12 {
        let dedicated = unsafe {
            adapter.as_hal::<wgpu::hal::api::Dx12, _, _>(|hal| {
                let desc = hal?.raw_adapter().GetDesc2().ok()?;
                Some(desc.DedicatedVideoMemory as u64)
            })
        }
        .filter(|&bytes| bytes > 0)?;
        return Some(AdapterVramStats {
            total_bytes: dedicated,
            free_bytes: (dedicated / 4).saturating_mul(3),
            used_bytes: dedicated / 4,
        });
    }
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    unsafe {
        adapter.as_hal::<wgpu::hal::api::Vulkan, _, _>(|hal| {
            let hal = hal?;
            let shared = hal.shared_instance();
            let raw_inst = shared.raw_instance();
            let phys = hal.raw_physical_device();
            let mut budget = ash::vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut props2 = ash::vk::PhysicalDeviceMemoryProperties2::default();
            let has_budget_ext = hal
                .physical_device_capabilities()
                .supports_extension(ash::ext::memory_budget::NAME);
            if has_budget_ext {
                props2 = props2.push_next(&mut budget);
            }
            if shared.instance_api_version() >= ash::vk::API_VERSION_1_1 {
                raw_inst.get_physical_device_memory_properties2(phys, &mut props2);
            } else if shared
                .extensions()
                .contains(&ash::khr::get_physical_device_properties2::NAME)
            {
                ash::khr::get_physical_device_properties2::Instance::new(
                    shared.entry(),
                    raw_inst,
                )
                .get_physical_device_memory_properties2(phys, &mut props2);
            } else {
                let mem = raw_inst.get_physical_device_memory_properties(phys);
                props2.memory_properties = mem;
            }
            let mem_props = props2.memory_properties;
            let _ = props2;
            let count = (mem_props.memory_heap_count as usize)
                .min(mem_props.memory_heaps.len());
            let mut total = 0u64;
            let mut budget_sum = 0u64;
            let mut usage_sum = 0u64;
            for idx in 0..count {
                let heap = mem_props.memory_heaps[idx];
                if heap.flags.contains(ash::vk::MemoryHeapFlags::DEVICE_LOCAL) {
                    total = total.saturating_add(heap.size);
                    if has_budget_ext {
                        budget_sum = budget_sum.saturating_add(budget.heap_budget[idx]);
                        usage_sum = usage_sum.saturating_add(budget.heap_usage[idx]);
                    }
                }
            }
            if total == 0 && budget_sum == 0 {
                return None;
            }
            let total_bytes = total.max(budget_sum);
            let (free_bytes, used_bytes) = if has_budget_ext && budget_sum > 0 {
                let free = budget_sum.saturating_sub(usage_sum).min(total_bytes);
                let used = usage_sum.min(total_bytes);
                (free, used)
            } else {
                ((total_bytes / 4).saturating_mul(3), total_bytes / 4)
            };
            Some(AdapterVramStats {
                total_bytes,
                free_bytes,
                used_bytes,
            })
        })
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = adapter;
        None
    }
}

/// CUDA's own visible device list already applies CVD and CUDA_DEVICE_ORDER.
/// No NVML/nvidia-smi ordinal is substituted for a CUDA ordinal.
#[cfg(target_os = "linux")]
pub fn cuda_visible_uuids() -> Result<Vec<String>> {
    use std::ffi::{c_int, c_void};
    struct Library(*mut c_void);
    impl Drop for Library {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { libc::dlclose(self.0); }
            }
        }
    }
    unsafe {
        let library = Library(libc::dlopen(
            c"libcuda.so.1".as_ptr(),
            libc::RTLD_NOW | libc::RTLD_LOCAL,
        ));
        ensure!(
            !library.0.is_null(),
            "CUDA driver unavailable for physical UUID verification"
        );
        let symbol = |name: &std::ffi::CStr| -> Result<*mut c_void> {
            let value = libc::dlsym(library.0, name.as_ptr());
            ensure!(
                !value.is_null(),
                "CUDA identity symbol unavailable: {}",
                name.to_string_lossy()
            );
            Ok(value)
        };
        let init: unsafe extern "C" fn(u32) -> c_int = std::mem::transmute(symbol(c"cuInit")?);
        let count: unsafe extern "C" fn(*mut c_int) -> c_int =
            std::mem::transmute(symbol(c"cuDeviceGetCount")?);
        let get: unsafe extern "C" fn(*mut c_int, c_int) -> c_int =
            std::mem::transmute(symbol(c"cuDeviceGet")?);
        let uuid: unsafe extern "C" fn(*mut [u8; 16], c_int) -> c_int =
            std::mem::transmute(symbol(c"cuDeviceGetUuid_v2")?);
        ensure!(init(0) == 0, "CUDA identity initialization failed");
        let mut devices = 0;
        ensure!(
            count(&mut devices) == 0 && devices >= 0,
            "CUDA visible enumeration failed"
        );
        (0..devices)
            .map(|ordinal| {
                let mut device = 0;
                let mut bytes = [0; 16];
                ensure!(
                    get(&mut device, ordinal) == 0 && uuid(&mut bytes, device) == 0,
                    "CUDA visible physical UUID unavailable"
                );
                format_uuid(bytes).context("CUDA returned an invalid physical UUID")
            })
            .collect()
    }
}

#[cfg(target_os = "windows")]
mod windows_cuda {
    use super::*;
    use std::ffi::{c_char, c_int, c_void, CStr};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetSystemDirectoryA(path: *mut u8, size: u32) -> u32;
        fn LoadLibraryA(path: *const u8) -> *mut c_void;
        fn FreeLibrary(module: *mut c_void) -> i32;
        fn GetProcAddress(module: *mut c_void, name: *const c_char)
            -> Option<unsafe extern "system" fn() -> isize>;
    }

    struct Driver(*mut c_void);
    impl Drop for Driver {
        fn drop(&mut self) {
            unsafe { FreeLibrary(self.0); }
        }
    }

    pub(super) fn devices() -> Result<Vec<(String, Option<u64>)>> {
        // SAFETY: resolve the driver only from the system directory; keep it loaded for all calls.
        unsafe {
            let size = GetSystemDirectoryA(std::ptr::null_mut(), 0);
            ensure!(size > 1, "Windows system directory unavailable");
            let mut path = vec![0; size as usize];
            let len = GetSystemDirectoryA(path.as_mut_ptr(), size);
            ensure!(len > 0 && len < size, "Windows system directory changed");
            path.truncate(len as usize);
            path.extend_from_slice(b"\\nvcuda.dll\0");
            let handle = LoadLibraryA(path.as_ptr());
            ensure!(!handle.is_null(), "CUDA driver unavailable for physical UUID verification");
            let driver = Driver(handle);
            let symbol = |name: &CStr| GetProcAddress(driver.0, name.as_ptr())
                .with_context(|| format!("CUDA identity symbol unavailable: {}", name.to_string_lossy()));
            let init: unsafe extern "system" fn(u32) -> c_int = std::mem::transmute(symbol(c"cuInit")?);
            let count: unsafe extern "system" fn(*mut c_int) -> c_int = std::mem::transmute(symbol(c"cuDeviceGetCount")?);
            let get: unsafe extern "system" fn(*mut c_int, c_int) -> c_int = std::mem::transmute(symbol(c"cuDeviceGet")?);
            let uuid: unsafe extern "system" fn(*mut [u8; 16], c_int) -> c_int = std::mem::transmute(
                symbol(c"cuDeviceGetUuid_v2").or_else(|_| symbol(c"cuDeviceGetUuid"))?,
            );
            type GetLuid = unsafe extern "system" fn(*mut [u8; 8], *mut u32, c_int) -> c_int;
            let luid: Option<GetLuid> = std::mem::transmute(GetProcAddress(driver.0, c"cuDeviceGetLuid".as_ptr()));
            ensure!(init(0) == 0, "CUDA identity initialization failed");
            let mut devices = 0;
            ensure!(count(&mut devices) == 0 && devices >= 0, "CUDA visible enumeration failed");
            (0..devices).map(|ordinal| {
                let mut device = 0;
                let mut bytes = [0; 16];
                ensure!(get(&mut device, ordinal) == 0 && uuid(&mut bytes, device) == 0,
                    "CUDA visible physical UUID unavailable");
                let uuid = format_uuid(bytes).context("CUDA returned an invalid physical UUID")?;
                let id = luid.and_then(|query| {
                    let mut bytes = [0; 8];
                    let mut mask = 0;
                    (query(&mut bytes, &mut mask, device) == 0 && mask != 0)
                        .then(|| u64::from_le_bytes(bytes)).filter(|id| *id != 0)
                });
                Ok((uuid, id))
            }).collect()
        }
    }

    pub(super) fn uuid_for_luid(luid: u64) -> Option<String> {
        if std::env::var("CUDA_VISIBLE_DEVICES").is_ok_and(|s| matches!(s.trim(), "" | "-1")) {
            return None;
        }
        let mut matched = None;
        for (uuid, id) in devices().ok()? {
            if id? == luid {
                if matched.is_some() {
                    return None; // Linked adapters cannot establish a unique physical UUID.
                }
                matched = Some(uuid);
            }
        }
        matched
    }
}

#[cfg(target_os = "windows")]
pub fn cuda_visible_uuids() -> Result<Vec<String>> {
    Ok(windows_cuda::devices()?.into_iter().map(|(uuid, _)| uuid).collect())
}

pub fn cuda_ordinal_for_uuid(
    renderer: &str,
    visible: &[String],
    explicit: Option<i32>,
) -> Result<i32> {
    ensure!(
        canonical_uuid(renderer).is_some(),
        "renderer physical UUID unavailable"
    );
    let matches: Vec<_> = visible
        .iter()
        .enumerate()
        .filter(|(_, uuid)| uuid_matches(renderer, uuid))
        .map(|(index, _)| index as i32)
        .collect();
    ensure!(
        matches.len() == 1,
        "renderer physical UUID is missing or ambiguous in CUDA visible devices"
    );
    let ordinal = matches[0];
    ensure!(
        explicit.is_none_or(|id| id == ordinal),
        "PM_CUDA_DEVICE_ID differs from renderer physical UUID"
    );
    Ok(ordinal)
}

#[cfg(test)]
mod tests {
    use super::*;
    const A: &str = "GPU-11223344-5566-7788-99aa-bbccddeeff00";
    const B: &str = "GPU-11223344-5566-7788-99aa-bbccddeeff01";
    #[test]
    fn physical_uuid_survives_format_and_visible_order() {
        assert!(uuid_matches(A, "112233445566778899AABBCCDDEEFF00"));
        assert_eq!(
            cuda_ordinal_for_uuid(A, &[B.into(), A.into()], None).unwrap(),
            1
        );
        assert_eq!(
            cuda_ordinal_for_uuid(A, &[A.into(), B.into()], Some(0)).unwrap(),
            0
        );
        assert_eq!(cuda_ordinal_for_uuid(B, &[B.into()], Some(0)).unwrap(), 0);
        assert!(cuda_ordinal_for_uuid(A, &[B.into(), A.into()], Some(0)).is_err());
    }
    #[test]
    fn same_name_different_uuid_never_matches() {
        // Both cards may be named NVIDIA RTX A4000; names are deliberately absent from matching.
        assert!(!uuid_matches(A, B));
        assert!(cuda_ordinal_for_uuid(A, &[B.into()], None).is_err());
        assert!(cuda_ordinal_for_uuid(A, &[A.into(), A.into()], None).is_err());
    }
    #[test]
    fn missing_and_invalid_identity_fail_closed() {
        for missing in [
            "",
            "NVIDIA RTX A4000",
            "1",
            "00000000-0000-0000-0000-000000000000",
            "GPU-bad",
        ] {
            assert!(!uuid_matches(missing, missing));
            assert!(cuda_ordinal_for_uuid(missing, &[A.into()], None).is_err());
        }
        assert!(cuda_ordinal_for_uuid(A, &[], None).is_err());
        assert_eq!(format_uuid([0; 16]), None);
        assert_eq!(
            format_uuid([0x11; 16]).as_deref(),
            Some("GPU-11111111-1111-1111-1111-111111111111")
        );
    }
}
