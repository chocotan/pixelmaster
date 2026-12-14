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

pub(crate) fn adapter_uuid(adapter: &wgpu::Adapter) -> Option<String> {
    #[cfg(windows)]
    if adapter.get_info().backend == wgpu::Backend::Dx12 {
        // DXGI and CUDA share an adapter LUID, not enumeration order. wgpu uses node 0.
        let luid = unsafe {
            adapter.as_hal::<wgpu::hal::api::Dx12, _, _>(|hal| {
                let desc = hal?.raw_adapter().GetDesc2().ok()?;
                (desc.VendorId == 0x10de).then_some(desc.AdapterLuid)
            })
        }?;
        let luid = (luid.HighPart as u64) << 32 | u64::from(luid.LowPart);
        if luid == 0
            || std::env::var("PM_AI_CPU").as_deref() == Ok("1")
            || std::env::var("CUDA_VISIBLE_DEVICES").is_ok_and(|v| matches!(v.trim(), "" | "-1"))
        {
            return None;
        }
        let mut matches = cuda_devices().ok()?.into_iter().filter(|d| d.luid == Some(luid));
        let device = matches.next()?;
        return matches.next().is_none().then_some(device.uuid);
    }
    #[cfg(any(target_os = "linux", windows))]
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
            format_uuid(id.device_uuid)
        })
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = adapter;
        None
    }
}

/// CUDA's own visible device list already applies CVD and CUDA_DEVICE_ORDER.
/// No NVML/nvidia-smi ordinal is substituted for a CUDA ordinal.
#[cfg(any(target_os = "linux", windows))]
pub fn cuda_visible_uuids() -> Result<Vec<String>> {
    Ok(cuda_devices()?.into_iter().map(|d| d.uuid).collect())
}

#[cfg(any(target_os = "linux", windows))]
struct CudaDevice {
    uuid: String,
    #[cfg(windows)]
    luid: Option<u64>,
}

#[cfg(any(target_os = "linux", windows))]
fn cuda_devices() -> Result<Vec<CudaDevice>> {
    use std::ffi::c_int;
    // SAFETY: CUDAAPI uses the system ABI; all symbols are borrowed until enumeration ends.
    unsafe {
        #[cfg(target_os = "linux")]
        let library = {
            use libloading::os::unix::{Library, RTLD_LOCAL, RTLD_NOW};
            Library::open(Some("libcuda.so.1"), RTLD_NOW | RTLD_LOCAL)
                .context("CUDA driver unavailable for physical UUID verification")?
        };
        #[cfg(windows)]
        let library = {
            use libloading::os::windows::{Library, LOAD_LIBRARY_SEARCH_SYSTEM32};
            Library::load_with_flags("nvcuda.dll", LOAD_LIBRARY_SEARCH_SYSTEM32)?
        };
        let init = library.get::<unsafe extern "system" fn(u32) -> c_int>(b"cuInit")?;
        let count = library.get::<unsafe extern "system" fn(*mut c_int) -> c_int>(b"cuDeviceGetCount")?;
        let get = library.get::<unsafe extern "system" fn(*mut c_int, c_int) -> c_int>(b"cuDeviceGet")?;
        let uuid = library.get::<unsafe extern "system" fn(*mut [u8; 16], c_int) -> c_int>(b"cuDeviceGetUuid_v2")?;
        #[cfg(windows)]
        let luid = library.get::<unsafe extern "system" fn(*mut u64, *mut u32, c_int) -> c_int>(b"cuDeviceGetLuid")?;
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
                Ok(CudaDevice {
                    uuid: format_uuid(bytes).context("CUDA returned an invalid physical UUID")?,
                    #[cfg(windows)]
                    luid: {
                        let (mut id, mut mask) = (0, 0);
                        (luid(&mut id, &mut mask, device) == 0 && mask == 1).then_some(id)
                    },
                })
            })
            .collect()
    }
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
