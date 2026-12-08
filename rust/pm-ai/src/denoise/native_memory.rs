//! Linux process accounting used only by the explicit empirical calibration API.
use anyhow::{Context, Result};
use std::ffi::{c_char, c_int, c_void, CStr, CString};

pub(super) fn host_bytes() -> Result<(u64, u64)> {
    let status = std::fs::read_to_string("/proc/self/status")?;
    let read = |key: &str| -> Result<u64> {
        let line = status
            .lines()
            .find(|s| s.starts_with(key))
            .context("missing process memory statistic")?;
        line.split_whitespace()
            .nth(1)
            .context("missing memory value")?
            .parse::<u64>()?
            .checked_mul(1024)
            .context("process memory statistic overflow")
    };
    Ok((read("VmRSS:")?, read("VmHWM:")?))
}

#[link(name = "dl")]
unsafe extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}
struct Library(*mut c_void);
impl Library {
    fn open(name: &CStr, flags: c_int) -> Result<Self> {
        let handle = unsafe { dlopen(name.as_ptr(), flags) };
        anyhow::ensure!(
            !handle.is_null(),
            "accounting library unavailable: {}",
            name.to_string_lossy()
        );
        Ok(Self(handle))
    }
    fn symbol(&self, name: &CStr) -> Result<*mut c_void> {
        let symbol = unsafe { dlsym(self.0, name.as_ptr()) };
        anyhow::ensure!(
            !symbol.is_null(),
            "accounting symbol unavailable: {}",
            name.to_string_lossy()
        );
        Ok(symbol)
    }
}
impl Drop for Library {
    fn drop(&mut self) {
        unsafe {
            dlclose(self.0);
        }
    }
}

pub(super) fn cuda_uuid(ordinal: i32) -> Result<String> {
    // A successfully constructed CUDA session already loaded this exact driver.
    let lib = Library::open(c"libcuda.so.1", 2 | 4)?;
    unsafe {
        let get: unsafe extern "C" fn(*mut c_int, c_int) -> c_int =
            std::mem::transmute(lib.symbol(c"cuDeviceGet")?);
        let uuid: unsafe extern "C" fn(*mut [u8; 16], c_int) -> c_int =
            std::mem::transmute(lib.symbol(c"cuDeviceGetUuid_v2")?);
        let mut device = 0;
        anyhow::ensure!(
            get(&mut device, ordinal) == 0,
            "CUDA accounting device ordinal unavailable"
        );
        let mut value = [0; 16];
        anyhow::ensure!(
            uuid(&mut value, device) == 0,
            "CUDA physical UUID unavailable"
        );
        let hex = value.iter().map(|b| format!("{b:02x}")).collect::<String>();
        Ok(format!(
            "GPU-{}-{}-{}-{}-{}",
            &hex[..8],
            &hex[8..12],
            &hex[12..16],
            &hex[16..20],
            &hex[20..]
        ))
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ProcessInfo {
    pid: u32,
    used_gpu_memory: u64,
    gpu_instance_id: u32,
    compute_instance_id: u32,
}
type Processes = unsafe extern "C" fn(*mut c_void, *mut u32, *mut ProcessInfo) -> c_int;
pub(super) struct GpuAccounting {
    _library: Library,
    handle: *mut c_void,
    processes: Processes,
    shutdown: unsafe extern "C" fn() -> c_int,
}
impl GpuAccounting {
    pub(super) fn new(uuid: &str) -> Result<Self> {
        let lib = Library::open(c"libnvidia-ml.so.1", 2)?;
        unsafe {
            let init: unsafe extern "C" fn() -> c_int =
                std::mem::transmute(lib.symbol(c"nvmlInit_v2")?);
            let shutdown = std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> c_int>(
                lib.symbol(c"nvmlShutdown")?,
            );
            let get: unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int =
                std::mem::transmute(lib.symbol(c"nvmlDeviceGetHandleByUUID")?);
            let processes = std::mem::transmute::<*mut c_void, Processes>(
                lib.symbol(c"nvmlDeviceGetComputeRunningProcesses_v2")?,
            );
            let name = CString::new(uuid)?;
            anyhow::ensure!(init() == 0, "NVML accounting initialization failed");
            let mut handle = std::ptr::null_mut();
            if get(name.as_ptr(), &mut handle) != 0 || handle.is_null() {
                shutdown();
                anyhow::bail!("NVML physical CUDA UUID unavailable");
            }
            Ok(Self {
                _library: lib,
                handle,
                processes,
                shutdown,
            })
        }
    }
    pub(super) fn bytes(&self) -> Result<u64> {
        let mut info = vec![ProcessInfo::default(); 128];
        let mut count = info.len() as u32;
        let code = unsafe { (self.processes)(self.handle, &mut count, info.as_mut_ptr()) };
        anyhow::ensure!(
            code == 0 && count as usize <= info.len(),
            "NVML process accounting unavailable: status={code}, count={count}"
        );
        info[..count as usize]
            .iter()
            .filter(|p| p.pid == std::process::id())
            .try_fold(0u64, |a, p| {
                anyhow::ensure!(
                    p.used_gpu_memory != u64::MAX,
                    "NVML memory accounting unsupported on this platform"
                );
                a.checked_add(p.used_gpu_memory)
                    .context("GPU process memory overflow")
            })
    }
}
impl Drop for GpuAccounting {
    fn drop(&mut self) {
        unsafe {
            (self.shutdown)();
        }
    }
}

pub(super) fn fallback_gpu_residency() -> Result<Option<String>> {
    let lib = Library::open(c"libnvidia-ml.so.1", 2)?;
    unsafe {
        let init: unsafe extern "C" fn() -> c_int =
            std::mem::transmute(lib.symbol(c"nvmlInit_v2")?);
        let shutdown: unsafe extern "C" fn() -> c_int =
            std::mem::transmute(lib.symbol(c"nvmlShutdown")?);
        let count_fn: unsafe extern "C" fn(*mut u32) -> c_int =
            std::mem::transmute(lib.symbol(c"nvmlDeviceGetCount_v2")?);
        let handle_fn: unsafe extern "C" fn(u32, *mut *mut c_void) -> c_int =
            std::mem::transmute(lib.symbol(c"nvmlDeviceGetHandleByIndex_v2")?);
        let uuid_fn: unsafe extern "C" fn(*mut c_void, *mut c_char, u32) -> c_int =
            std::mem::transmute(lib.symbol(c"nvmlDeviceGetUUID")?);
        anyhow::ensure!(
            init() == 0,
            "fallback NVML accounting initialization failed"
        );
        let result = (|| -> Result<_> {
            let mut count = 0;
            anyhow::ensure!(count_fn(&mut count) == 0, "fallback GPU enumeration failed");
            let mut allocated = Vec::new();
            for index in 0..count {
                let mut handle = std::ptr::null_mut();
                let mut name = [0 as c_char; 96];
                anyhow::ensure!(
                    handle_fn(index, &mut handle) == 0
                        && uuid_fn(handle, name.as_mut_ptr(), name.len() as u32) == 0,
                    "fallback physical GPU identity unavailable"
                );
                let uuid = CStr::from_ptr(name.as_ptr()).to_str()?.to_owned();
                if GpuAccounting::new(&uuid)?.bytes()? > 0 {
                    allocated.push(uuid);
                }
            }
            anyhow::ensure!(allocated.len()<=1,"CPU fallback process has residual allocations on multiple GPUs; cannot represent them as one ModelRuntimeMemory/device");
            Ok(allocated.pop())
        })();
        shutdown();
        result
    }
}

pub(super) fn machine_digest() -> Result<String> {
    use sha2::{Digest, Sha256};
    let mut digest = Sha256::new();
    digest.update(std::fs::read("/etc/machine-id")?);
    digest.update(std::fs::read("/proc/sys/kernel/random/boot_id")?);
    // Boot identity prevents importing an estimate across driver/machine restarts.
    Ok(format!("{:x}", digest.finalize()))
}

pub(super) fn current_executable_digest() -> Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut file = std::fs::File::open(std::env::current_exe()?)?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

#[cfg(test)]
#[test]
fn live_host_accounting_and_machine_identity_are_positive() {
    let (rss, peak) = host_bytes().unwrap();
    assert!(rss > 0 && peak >= rss);
    assert_eq!(machine_digest().unwrap().len(), 64);
    assert_eq!(current_executable_digest().unwrap().len(), 64);
    assert!(std::path::Path::new("/proc/self/status").is_file());
}
