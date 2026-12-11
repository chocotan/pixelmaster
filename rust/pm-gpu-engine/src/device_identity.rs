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
    #[cfg(target_os = "linux")]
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
    #[cfg(not(target_os = "linux"))]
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
