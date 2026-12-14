use anyhow::Result;
use ort::{
    memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType},
    session::Session,
    AsPointer,
};
use serde::Serialize;
use std::{collections::BTreeMap, ffi::CStr, path::Path};

pub(super) fn provider(model: &super::RawNindDenoise) {
    let Some(identity) = &model.identity else { return; };
    pm_render_contract::raw_timing::observe_provider(pm_render_contract::raw_timing::RawProviderTiming {
        model: "rawnind_bayer.onnx".into(),
        weights_sha256: identity.weights_sha256().into(),
        load_session_id: identity.load_session_id(),
        graph_providers: identity.graph_assignments().iter().map(|g| g.provider().to_owned()).collect(),
        selected_cuda_device_id: identity.selected_cuda_device_id(),
        gpu_uuid: identity.gpu_uuid().map(str::to_owned),
    });
}


/// Per-allocator observations only. This excludes allocations bypassing this arena,
/// library/context/thread heaps and caller buffers, and is never a total runtime bound.
#[derive(Debug, Serialize)]
pub struct RawNindAllocatorObservation {
    scope: String,
    memory_info: Option<String>,
    statistics: BTreeMap<String, String>,
    error: Option<String>,
}
impl RawNindAllocatorObservation {
    pub fn scope(&self) -> &str {
        &self.scope
    }
    pub fn memory_info(&self) -> Option<&str> {
        self.memory_info.as_deref()
    }
    pub fn statistics(&self) -> &BTreeMap<String, String> {
        &self.statistics
    }
    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }
}

pub(super) fn allocators(session: &Session, cuda: bool, cuda_device: Option<i32>) -> Vec<RawNindAllocatorObservation> {
    let mut result = vec![observe(
        "session default allocator (not the EP arena)",
        Ok(session.allocator()),
    )];
    for (scope, device) in [
        ("CPU EP arena", AllocationDevice::CPU),
        ("CUDA EP arena", AllocationDevice::CUDA),
        ("CUDA pinned arena", AllocationDevice::CUDA_PINNED),
    ] {
        if device != AllocationDevice::CPU && !cuda {
            continue;
        }
        let allocator = (|| -> Result<Allocator> {
            let ordinal = arena_ordinal(device, cuda_device)?;
            let info = MemoryInfo::new(device, ordinal, AllocatorType::Arena, MemoryType::Default)?;
            Ok(Allocator::new(session, info)?)
        })();
        result.push(observe(
            scope,
            allocator.as_ref().map_err(|e| anyhow::anyhow!("{e}")),
        ));
    }
    result
}
#[cfg(feature = "wgpu-backend")]
pub(super) fn host_arena_bytes(session: &Session, cuda_device: Option<i32>) -> Result<u64> {
    let mut bytes = 0u64;
    for (device, ordinal) in std::iter::once((AllocationDevice::CPU, 0))
        .chain(cuda_device.map(|id| (AllocationDevice::CUDA_PINNED, id)))
    {
        let info = MemoryInfo::new(device, ordinal, AllocatorType::Arena, MemoryType::Default)?;
        let allocator = Allocator::new(session, info)?;
        let stats = statistics(&allocator)?;
        bytes = bytes.checked_add(arena_allocated_bytes(&stats)?)
            .ok_or_else(|| anyhow::anyhow!("RAW host arena bytes overflow"))?;
    }
    Ok(bytes)
}

#[cfg(feature = "wgpu-backend")]
pub(super) fn gpu_arena_bytes(session: &Session, cuda_device: i32) -> Result<u64> {
    let ordinal = arena_ordinal(AllocationDevice::CUDA, Some(cuda_device))?;
    let info = MemoryInfo::new(AllocationDevice::CUDA, ordinal, AllocatorType::Arena, MemoryType::Default)?;
    let allocator = Allocator::new(session, info)?;
    arena_allocated_bytes(&statistics(&allocator)?)
}

fn arena_ordinal(device: AllocationDevice, cuda_device: Option<i32>) -> Result<i32> {
    if device == AllocationDevice::CPU { return Ok(0); }
    let ordinal = cuda_device.ok_or_else(|| anyhow::anyhow!("RAW selected CUDA allocator device unavailable"))?;
    anyhow::ensure!(ordinal >= 0, "RAW selected CUDA allocator device is negative");
    Ok(ordinal)
}

#[cfg(feature = "wgpu-backend")]
fn arena_allocated_bytes(stats: &BTreeMap<String, String>) -> Result<u64> {
    Ok(stats.get("TotalAllocated")
        .ok_or_else(|| anyhow::anyhow!("RAW arena TotalAllocated unavailable"))?
        .parse::<u64>()?)
}

#[cfg(test)]
#[test]
fn cuda_and_pinned_observations_never_substitute_device_zero() {
    assert_eq!(arena_ordinal(AllocationDevice::CPU, None).unwrap(), 0);
    for device in [AllocationDevice::CUDA, AllocationDevice::CUDA_PINNED] {
        assert_eq!(arena_ordinal(device, Some(1)).unwrap(), 1);
        assert_eq!(arena_ordinal(device, Some(0)).unwrap(), 0);
        assert!(arena_ordinal(device, None).is_err());
        assert!(arena_ordinal(device, Some(-1)).is_err());
    }
}

#[cfg(all(test, feature = "wgpu-backend"))]
#[test]
fn host_arena_floor_requires_actual_nonnegative_capacity_evidence() {
    let mut stats = BTreeMap::new();
    assert!(arena_allocated_bytes(&stats).is_err());
    for invalid in ["-1", "unknown", "18446744073709551616"] {
        stats.insert("TotalAllocated".into(), invalid.into());
        assert!(arena_allocated_bytes(&stats).is_err());
    }
    stats.insert("TotalAllocated".into(), "541065280".into());
    assert_eq!(arena_allocated_bytes(&stats).unwrap(), 541_065_280);
}

fn observe(scope: &str, allocator: Result<&Allocator>) -> RawNindAllocatorObservation {
    let mut o = RawNindAllocatorObservation {
        scope: scope.into(),
        memory_info: None,
        statistics: BTreeMap::new(),
        error: None,
    };
    let result = (|| -> Result<()> {
        let allocator = allocator?;
        // ort rc.13 MemoryInfo::to_owned() returns CPU metadata even for a CUDA
        // allocator; query the real allocator instead of its cached Rust copy.
        o.memory_info = Some(allocator_info(allocator)?);
        o.statistics = statistics(allocator)?;
        Ok(())
    })();
    if let Err(e) = result {
        o.error = Some(format!("{e:#}"));
    }
    o
}
fn allocator_info(allocator: &Allocator) -> Result<String> {
    let api = ort::api();
    let mut ptr = std::ptr::null();
    let mut name = std::ptr::null();
    let mut id = 0;
    let mut ty = ort::sys::OrtAllocatorType::OrtDeviceAllocator;
    let mut mem = ort::sys::OrtMemType::OrtMemTypeDefault;
    unsafe {
        ort::Error::result_from_status((api.AllocatorGetInfo)(allocator.ptr(), &mut ptr))?;
        anyhow::ensure!(!ptr.is_null(), "null allocator memory info");
        ort::Error::result_from_status((api.MemoryInfoGetName)(ptr, &mut name))?;
        ort::Error::result_from_status((api.MemoryInfoGetId)(ptr, &mut id))?;
        ort::Error::result_from_status((api.MemoryInfoGetType)(ptr, &mut ty))?;
        ort::Error::result_from_status((api.MemoryInfoGetMemType)(ptr, &mut mem))?;
        anyhow::ensure!(!name.is_null(), "null allocator name");
        Ok(format!(
            "{}/id={id}/{ty:?}/{mem:?}",
            CStr::from_ptr(name).to_str()?
        ))
    }
}
fn statistics(allocator: &Allocator) -> Result<BTreeMap<String, String>> {
    let api = ort::api();
    let mut pairs = std::ptr::null_mut();
    unsafe {
        ort::Error::result_from_status((api.AllocatorGetStats)(allocator.ptr(), &mut pairs))?;
    }
    anyhow::ensure!(!pairs.is_null(), "ORT allocator returned no statistics");
    let result = (|| -> Result<_> {
        let mut keys = std::ptr::null();
        let mut values = std::ptr::null();
        let mut count = 0;
        unsafe {
            (api.GetKeyValuePairs)(pairs, &mut keys, &mut values, &mut count);
        }
        anyhow::ensure!(
            count == 0 || (!keys.is_null() && !values.is_null()),
            "null allocator statistics"
        );
        let mut result = BTreeMap::new();
        for i in 0..count {
            unsafe {
                let key = *keys.add(i);
                let value = *values.add(i);
                anyhow::ensure!(
                    !key.is_null() && !value.is_null(),
                    "null allocator statistic"
                );
                result.insert(
                    CStr::from_ptr(key).to_str()?.into(),
                    CStr::from_ptr(value).to_str()?.into(),
                );
            }
        }
        Ok(result)
    })();
    unsafe {
        (api.ReleaseKeyValuePairs)(pairs);
    }
    result
}

// Resolve the actual ORT implementation, including when another caller initialized ort first.
#[cfg(target_os = "linux")]
pub(super) fn runtime_library() -> Option<std::path::PathBuf> {
    use std::{
        ffi::{c_char, c_int, c_void},
        os::unix::ffi::OsStrExt,
    };
    #[repr(C)]
    struct DlInfo {
        filename: *const c_char,
        base: *mut c_void,
        symbol: *const c_char,
        address: *mut c_void,
    }
    #[link(name = "dl")]
    unsafe extern "C" {
        fn dladdr(address: *const c_void, info: *mut DlInfo) -> c_int;
    }
    let mut info = DlInfo {
        filename: std::ptr::null(),
        base: std::ptr::null_mut(),
        symbol: std::ptr::null(),
        address: std::ptr::null_mut(),
    };
    unsafe {
        if dladdr(ort::api().GetBuildInfoString as *const c_void, &mut info) == 0
            || info.filename.is_null()
        {
            return None;
        }
        let path = Path::new(std::ffi::OsStr::from_bytes(
            CStr::from_ptr(info.filename).to_bytes(),
        ));
        Some(std::fs::canonicalize(path).unwrap_or_else(|_| path.into()))
    }
}
#[cfg(not(target_os = "linux"))]
pub(super) fn runtime_library() -> Option<std::path::PathBuf> {
    None
}

// Query the already-loaded handle; do not open a second runtime or trust its filename.
#[cfg(target_os = "linux")]
pub(super) fn runtime_version(path: &Path) -> Option<String> {
    use std::{
        ffi::{c_char, c_int, c_void, CString},
        os::unix::ffi::OsStrExt,
    };
    #[link(name = "dl")]
    unsafe extern "C" {
        fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }
    let path = CString::new(path.as_os_str().as_bytes()).ok()?;
    unsafe {
        let handle = dlopen(path.as_ptr(), 2 | 4); // RTLD_NOW | RTLD_NOLOAD on Linux.
        if handle.is_null() {
            return None;
        }
        let symbol = dlsym(handle, c"OrtGetApiBase".as_ptr());
        let result = if symbol.is_null() {
            None
        } else {
            let get: unsafe extern "system" fn() -> *const ort::sys::OrtApiBase =
                std::mem::transmute(symbol);
            let base = get();
            if base.is_null() {
                None
            } else {
                let version = ((*base).GetVersionString)();
                if version.is_null() {
                    None
                } else {
                    CStr::from_ptr(version).to_str().ok().map(str::to_owned)
                }
            }
        };
        dlclose(handle);
        result
    }
}
#[cfg(not(target_os = "linux"))]
pub(super) fn runtime_version(_: &Path) -> Option<String> {
    None
}
