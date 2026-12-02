use anyhow::{bail, Context, Result};
use pm_render_contract::{GpuIdentity, WorkerResponse, CONTRACT_VERSION};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
#[cfg(target_os = "linux")]
use std::ffi::CString;
use std::fmt;
use std::fs::File;
#[cfg(target_os = "linux")]
use std::io::{ErrorKind, Seek, SeekFrom, Write};
use std::io::Read;
#[cfg(target_os = "linux")]
use std::os::fd::{AsRawFd, FromRawFd};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
#[cfg(target_os = "linux")]
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::thread;
use std::time::{Duration, Instant};

const PROBE_DEADLINE: Duration = Duration::from_secs(2);
const OPENCL_PROBE_DEADLINE: Duration = Duration::from_secs(20);
const PROBE_OUTPUT_LIMIT: usize = 64 * 1024;
const PROBE_POLL_INTERVAL: Duration = Duration::from_millis(5);

fn probe_deadline(expected: Option<HalideBackend>) -> Duration {
    match expected {
        Some(HalideBackend::Cpu | HalideBackend::Cuda) => PROBE_DEADLINE,
        // Cold OpenCL compilation measured 8.1s; overrides lack trusted backend
        // metadata before probe completes, so they need the same allowance.
        Some(HalideBackend::Opencl) | None => OPENCL_PROBE_DEADLINE,
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum HalideBackend {
    Cuda,
    Opencl,
    Cpu,
}

impl HalideBackend {
    pub const ORDERED: [Self; 3] = [Self::Cuda, Self::Opencl, Self::Cpu];

    pub const fn worker_name(self) -> &'static str {
        #[cfg(windows)]
        {
            match self {
                Self::Cuda => "pm-halide-worker-cuda.exe",
                Self::Opencl => "pm-halide-worker-opencl.exe",
                Self::Cpu => "pm-halide-worker-cpu.exe",
            }
        }
        #[cfg(not(windows))]
        {
            match self {
                Self::Cuda => "pm-halide-worker-cuda",
                Self::Opencl => "pm-halide-worker-opencl",
                Self::Cpu => "pm-halide-worker-cpu",
            }
        }
    }

    const fn target(self) -> &'static str {
        match self {
            Self::Cuda => "host-cuda-cuda_capability_86",
            Self::Opencl => "host-opencl",
            Self::Cpu => {
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                {
                    "x86-64-linux-sse41"
                }
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                {
                    "arm-64-osx"
                }
                #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
                {
                    "x86-64-osx-sse41"
                }
                #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
                {
                    "x86-64-windows-sse41"
                }
                #[cfg(not(any(
                    all(target_os = "linux", target_arch = "x86_64"),
                    all(target_os = "macos", target_arch = "aarch64"),
                    all(target_os = "macos", target_arch = "x86_64"),
                    all(target_os = "windows", target_arch = "x86_64"),
                )))]
                {
                    "host"
                }
            }
        }
    }
}

impl fmt::Display for HalideBackend {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Cuda => "cuda",
            Self::Opencl => "opencl",
            Self::Cpu => "cpu",
        })
    }
}

#[derive(Debug)]
pub struct ResolvedHalideWorker {
    pub backend: HalideBackend,
    pub path: PathBuf,
    pub identity: GpuIdentity,
    pub(crate) executable: PinnedWorkerExecutable,
}

#[derive(Debug)]
#[doc(hidden)]
pub struct PinnedWorkerExecutable {
    #[cfg(target_os = "linux")]
    file: File,
    #[cfg(not(target_os = "linux"))]
    path: PathBuf,
    sha256: String,
}

impl PinnedWorkerExecutable {
    /// Snapshot a worker pathname into the same sealed executable authority used
    /// by product backend selection. Qualification tools consume this opaque
    /// handle so probe, measured serve, and restart all execute identical bytes.
    #[doc(hidden)]
    pub fn snapshot(path: &Path) -> Result<Self> {
        let path = canonical_worker(path)?;
        pin_worker_executable(&path)
    }

    pub(crate) fn execution_path(&self) -> PathBuf {
        #[cfg(target_os = "linux")]
        {
            PathBuf::from(format!(
                "/proc/{}/fd/{}",
                std::process::id(),
                self.file.as_raw_fd()
            ))
        }
        #[cfg(not(target_os = "linux"))]
        {
            self.path.clone()
        }
    }

    #[doc(hidden)]
    pub fn run_and_wait(&self, argument: &str) -> Result<Output> {
        Command::new(self.execution_path())
            .arg(argument)
            .output()
            .with_context(|| format!("run sealed Halide worker with {argument}"))
    }

    #[doc(hidden)]
    pub fn verify_seals(&self) -> Result<()> {
        #[cfg(target_os = "linux")]
        {
            let seals = unsafe { libc::fcntl(self.file.as_raw_fd(), libc::F_GET_SEALS) };
            if seals < 0 {
                return Err(std::io::Error::last_os_error())
                    .context("read sealed Halide worker executable seals");
            }
            let required =
                libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL;
            if seals & required != required {
                bail!("sealed Halide worker executable is missing required seals");
            }
        }
        self.verify()
    }

    #[doc(hidden)]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    pub(crate) fn verify(&self) -> Result<()> {
        let path = self.execution_path();
        let bytes = std::fs::read(&path).context("read sealed product worker executable")?;
        let actual = format!("{:x}", Sha256::digest(bytes));
        if actual != self.sha256 {
            bail!("sealed product Halide worker bytes changed");
        }
        Ok(())
    }
}

pub fn resolve_product_worker() -> Result<ResolvedHalideWorker> {
    if let Some(path) = std::env::var_os("PM_HALIDE_WORKER") {
        let path = canonical_worker(&PathBuf::from(path))
            .context("PM_HALIDE_WORKER is missing or not a regular file")?;
        let executable = pin_worker_executable(&path)?;
        let identity = probe_execution_path(&executable.execution_path(), None)
            .with_context(|| format!("PM_HALIDE_WORKER probe failed: {}", path.display()))?;
        let backend = parse_backend(&identity.backend)?;
        return Ok(ResolvedHalideWorker {
            backend,
            path,
            identity,
            executable,
        });
    }

    let exe = std::env::current_exe().context("resolve current executable path")?;
    resolve_from_roots(&candidate_roots(&exe))
}

fn resolve_from_roots(roots: &[PathBuf]) -> Result<ResolvedHalideWorker> {
    let mut failures = Vec::new();
    for backend in HalideBackend::ORDERED {
        let mut found = false;
        for root in roots {
            let candidate = root.join(backend.worker_name());
            if !candidate.is_file() {
                continue;
            }
            found = true;
            let path = match canonical_worker(&candidate) {
                Ok(path) => path,
                Err(error) => {
                    failures.push(format!("{backend}: {error:#}"));
                    continue;
                }
            };
            let executable = match pin_worker_executable(&path) {
                Ok(executable) => executable,
                Err(error) => {
                    failures.push(format!("{backend}: {error:#}"));
                    continue;
                }
            };
            match probe_execution_path(&executable.execution_path(), Some(backend)) {
                Ok(identity) => {
                    return Ok(ResolvedHalideWorker {
                        backend,
                        path,
                        identity,
                        executable,
                    });
                }
                Err(error) => failures.push(format!("{backend}: {error:#}")),
            }
        }
        if !found {
            failures.push(format!("{backend}: {} not found", backend.worker_name()));
        }
    }
    bail!(
        "no usable Halide backend (selection order: CUDA -> OpenCL -> CPU): {}",
        failures.join("; ")
    )
}

fn candidate_roots(current_exe: &Path) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(parent) = current_exe.parent() {
        roots.push(parent.to_path_buf());
        roots.push(parent.join("halide-workers"));
        if let Some(grandparent) = parent.parent() {
            roots.push(grandparent.to_path_buf());
        }
    }
    roots
}

fn canonical_worker(path: &Path) -> Result<PathBuf> {
    let canonical = path
        .canonicalize()
        .with_context(|| format!("canonicalize Halide worker {}", path.display()))?;
    let metadata = canonical
        .metadata()
        .with_context(|| format!("inspect Halide worker {}", canonical.display()))?;
    if !metadata.is_file() {
        bail!(
            "Halide worker is not a regular file: {}",
            canonical.display()
        );
    }
    Ok(canonical)
}

pub(crate) fn resolve_explicit_worker(
    path: &Path,
    expected: Option<HalideBackend>,
) -> Result<ResolvedHalideWorker> {
    let path = canonical_worker(path)?;
    let executable = pin_worker_executable(&path)?;
    let identity = probe_execution_path(&executable.execution_path(), expected)?;
    let backend = parse_backend(&identity.backend)?;
    Ok(ResolvedHalideWorker {
        backend,
        path,
        identity,
        executable,
    })
}

#[cfg(target_os = "linux")]
fn pin_worker_executable(path: &Path) -> Result<PinnedWorkerExecutable> {
    let mut source = File::open(path)
        .with_context(|| format!("open Halide worker executable {}", path.display()))?;
    let metadata = source
        .metadata()
        .with_context(|| format!("inspect Halide worker executable {}", path.display()))?;
    if !metadata.is_file() || metadata.permissions().mode() & 0o111 == 0 {
        bail!(
            "Halide worker must be a regular executable: {}",
            path.display()
        );
    }
    let mut bytes = Vec::with_capacity(metadata.len().try_into().unwrap_or(0));
    source
        .read_to_end(&mut bytes)
        .with_context(|| format!("snapshot Halide worker executable {}", path.display()))?;
    let sha256 = format!("{:x}", Sha256::digest(&bytes));

    const MFD_EXEC: libc::c_uint = 0x0010;
    let worker_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .unwrap_or("pm-halide-worker");
    let name = CString::new(worker_name).context("Halide worker filename contains NUL")?;
    let base_flags = libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING;
    let mut raw_fd = unsafe { libc::memfd_create(name.as_ptr(), base_flags | MFD_EXEC) };
    if raw_fd < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINVAL) {
        raw_fd = unsafe { libc::memfd_create(name.as_ptr(), base_flags) };
    }
    if raw_fd < 0 {
        return Err(std::io::Error::last_os_error()).context("create product worker memfd");
    }
    let mut file = unsafe { File::from_raw_fd(raw_fd) };
    file.write_all(&bytes)
        .context("write product worker executable memfd")?;
    file.seek(SeekFrom::Start(0))
        .context("rewind product worker executable memfd")?;
    if unsafe { libc::fchmod(file.as_raw_fd(), 0o500) } < 0 {
        return Err(std::io::Error::last_os_error())
            .context("make product worker memfd executable");
    }
    if unsafe {
        libc::fcntl(
            file.as_raw_fd(),
            libc::F_ADD_SEALS,
            libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL,
        )
    } < 0
    {
        return Err(std::io::Error::last_os_error()).context("seal product worker memfd");
    }
    Ok(PinnedWorkerExecutable { file, sha256 })
}

#[cfg(not(target_os = "linux"))]
fn pin_worker_executable(path: &Path) -> Result<PinnedWorkerExecutable> {
    let mut source = File::open(path)
        .with_context(|| format!("open Halide worker executable {}", path.display()))?;
    let metadata = source
        .metadata()
        .with_context(|| format!("inspect Halide worker executable {}", path.display()))?;
    #[cfg(unix)]
    if !metadata.is_file() || metadata.permissions().mode() & 0o111 == 0 {
        bail!(
            "Halide worker must be a regular executable: {}",
            path.display()
        );
    }
    #[cfg(not(unix))]
    if !metadata.is_file() {
        bail!(
            "Halide worker must be a regular executable: {}",
            path.display()
        );
    }
    let mut bytes = Vec::with_capacity(metadata.len().try_into().unwrap_or(0));
    source
        .read_to_end(&mut bytes)
        .with_context(|| format!("snapshot Halide worker executable {}", path.display()))?;
    let sha256 = format!("{:x}", Sha256::digest(&bytes));
    Ok(PinnedWorkerExecutable {
        path: path.to_path_buf(),
        sha256,
    })
}

struct ProbeChild {
    child: Child,
    #[cfg(target_os = "linux")]
    process_group: libc::pid_t,
}

impl ProbeChild {
    fn spawn(path: &Path) -> Result<Self> {
        let mut command = Command::new(path);
        command
            .arg("probe")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(target_os = "linux")]
        command.process_group(0);
        let child = command.spawn().context("failed to launch backend probe")?;
        #[cfg(target_os = "linux")]
        let process_group = child
            .id()
            .try_into()
            .context("backend probe PID overflow")?;
        Ok(Self {
            child,
            #[cfg(target_os = "linux")]
            process_group,
        })
    }

    fn kill_group(&mut self) {
        #[cfg(target_os = "linux")]
        unsafe {
            libc::kill(-self.process_group, libc::SIGKILL);
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = self.child.kill();
        }
    }
}

impl Drop for ProbeChild {
    fn drop(&mut self) {
        self.kill_group();
        let _ = self.child.wait();
    }
}

pub fn probe_worker(path: &Path, expected: Option<HalideBackend>) -> Result<GpuIdentity> {
    let path = canonical_worker(path)?;
    probe_execution_path(&path, expected)
}

fn probe_execution_path(path: &Path, expected: Option<HalideBackend>) -> Result<GpuIdentity> {
    let mut child = ProbeChild::spawn(path)?;
    let stdout = child
        .child
        .stdout
        .take()
        .context("backend probe stdout was not captured")?;
    let stderr = child
        .child
        .stderr
        .take()
        .context("backend probe stderr was not captured")?;
    let budget = probe_deadline(expected);
    let deadline = Instant::now() + budget;

    #[cfg(target_os = "linux")]
    let (status, stdout_bytes) = {
        let mut stdout = stdout;
        let mut stderr = stderr;
        set_nonblocking(&stdout)?;
        set_nonblocking(&stderr)?;
        let mut stdout_bytes = Vec::new();
        let mut stderr_bytes = Vec::new();
        let status = loop {
            drain_pipe(&mut stdout, &mut stdout_bytes, "stdout", deadline, budget)?;
            drain_pipe(&mut stderr, &mut stderr_bytes, "stderr", deadline, budget)?;
            if let Some(status) = child.child.try_wait().context("poll backend probe")? {
                child.kill_group();
                drain_pipe(&mut stdout, &mut stdout_bytes, "stdout", deadline, budget)?;
                drain_pipe(&mut stderr, &mut stderr_bytes, "stderr", deadline, budget)?;
                break status;
            }
            if Instant::now() >= deadline {
                child.kill_group();
                let _ = child.child.wait();
                bail!(
                    "backend probe exceeded the {}-second deadline",
                    budget.as_secs()
                );
            }
            thread::sleep(PROBE_POLL_INTERVAL);
        };
        (status, stdout_bytes)
    };

    #[cfg(not(target_os = "linux"))]
    let (status, stdout_bytes) = {
        let out_handle = thread::spawn(move || read_bounded(stdout, PROBE_OUTPUT_LIMIT));
        let err_handle = thread::spawn(move || read_bounded(stderr, PROBE_OUTPUT_LIMIT));
        let status = loop {
            if let Some(status) = child.child.try_wait().context("poll backend probe")? {
                child.kill_group();
                break status;
            }
            if Instant::now() >= deadline {
                child.kill_group();
                let _ = child.child.wait();
                bail!(
                    "backend probe exceeded the {}-second deadline",
                    budget.as_secs()
                );
            }
            thread::sleep(PROBE_POLL_INTERVAL);
        };
        let stdout_bytes = out_handle
            .join()
            .map_err(|_| anyhow::anyhow!("backend probe stdout reader panicked"))??;
        let _stderr_bytes = err_handle
            .join()
            .map_err(|_| anyhow::anyhow!("backend probe stderr reader panicked"))??;
        (status, stdout_bytes)
    };
    if !status.success() {
        bail!("backend probe exited with {status}");
    }
    let response: WorkerResponse = serde_json::from_slice(&stdout_bytes)
        .context("backend probe did not return a valid worker response")?;
    let identity = match response {
        WorkerResponse::Probe {
            contract_version,
            identity,
        } if contract_version == CONTRACT_VERSION => identity,
        WorkerResponse::Probe {
            contract_version, ..
        } => bail!("backend probe contract version mismatch: {contract_version}"),
        WorkerResponse::Render { .. } => bail!("backend probe returned a render response"),
    };
    let actual = parse_backend(&identity.backend)?;
    if let Some(expected) = expected {
        if actual != expected {
            bail!("backend identity mismatch: expected {expected}, got {actual}");
        }
    }
    if identity.halide_target != actual.target() {
        bail!(
            "backend target mismatch: expected {}, got {}",
            actual.target(),
            identity.halide_target
        );
    }
    validate_backend_identity(actual, &identity)?;
    Ok(identity)
}

fn validate_backend_identity(backend: HalideBackend, identity: &GpuIdentity) -> Result<()> {
    match backend {
        HalideBackend::Cuda => {
            let valid_uuid = identity.uuid.len() == 32
                && identity.uuid.chars().all(|value| value.is_ascii_hexdigit());
            if identity.device_index < 0
                || identity.name.is_empty()
                || !valid_uuid
                || identity.compute_capability_major <= 0
                || identity.compute_capability_minor < 0
                || identity.cuda_driver_api_version <= 0
                || identity.nvidia_kernel_driver.is_empty()
                || identity.ptx_target != "sm_86"
                || identity.device_vendor != "NVIDIA"
                || identity.device_type != "gpu"
            {
                bail!("CUDA backend returned an incomplete device identity");
            }
        }
        HalideBackend::Opencl => {
            if identity.name.is_empty()
                || identity.platform_name.is_empty()
                || identity.platform_vendor.is_empty()
                || identity.device_vendor.is_empty()
                || !matches!(identity.device_type.as_str(), "gpu" | "cpu" | "accelerator")
            {
                bail!("OpenCL backend returned an incomplete platform/device identity");
            }
        }
        HalideBackend::Cpu => {
            if identity.name.is_empty()
                || identity.device_index != -1
                || identity.device_type != "cpu"
            {
                bail!("CPU backend returned an invalid host identity");
            }
        }
    }
    Ok(())
}

fn parse_backend(value: &str) -> Result<HalideBackend> {
    match value {
        "cuda" => Ok(HalideBackend::Cuda),
        "opencl" => Ok(HalideBackend::Opencl),
        "cpu" => Ok(HalideBackend::Cpu),
        _ => bail!("unknown Halide backend identity: {value}"),
    }
}

#[cfg(not(target_os = "linux"))]
fn read_bounded<R: Read>(mut reader: R, limit: usize) -> Result<Vec<u8>> {
    let mut retained = Vec::new();
    let mut buffer = [0_u8; 8192];
    loop {
        let count = reader.read(&mut buffer)?;
        if count == 0 {
            return Ok(retained);
        }
        if retained.len().saturating_add(count) > limit {
            bail!("backend probe exceeded the {limit}-byte output limit");
        }
        retained.extend_from_slice(&buffer[..count]);
    }
}

#[cfg(target_os = "linux")]
fn set_nonblocking<T: AsRawFd>(stream: &T) -> Result<()> {
    let fd = stream.as_raw_fd();
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
        bail!(
            "configure nonblocking backend probe pipe: {}",
            std::io::Error::last_os_error()
        );
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn drain_pipe<R: Read>(
    reader: &mut R,
    retained: &mut Vec<u8>,
    stream: &str,
    deadline: Instant,
    budget: Duration,
) -> Result<()> {
    let mut buffer = [0_u8; 8192];
    loop {
        if Instant::now() >= deadline {
            bail!(
                "backend probe exceeded the {}-second deadline",
                budget.as_secs()
            );
        }
        match reader.read(&mut buffer) {
            Ok(0) => return Ok(()),
            Ok(count) => {
                let remaining = PROBE_OUTPUT_LIMIT.saturating_sub(retained.len());
                if count > remaining {
                    bail!("backend probe exceeded the {PROBE_OUTPUT_LIMIT}-byte output limit");
                }
                retained.extend_from_slice(&buffer[..count]);
                if Instant::now() >= deadline {
                    bail!(
                        "backend probe exceeded the {}-second deadline",
                        budget.as_secs()
                    );
                }
            }
            Err(error) if error.kind() == ErrorKind::WouldBlock => return Ok(()),
            Err(error) => {
                return Err(error).with_context(|| format!("read backend probe {stream}"))
            }
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    use std::os::unix::fs::PermissionsExt;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(1);

    fn temp_root() -> PathBuf {
        let base = std::env::var_os("PM_BUILD_TMP")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        std::fs::create_dir_all(&base).unwrap();
        let root = base.join(format!(
            "pixelmaster-backend-selection-{}-{}",
            std::process::id(),
            TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&root).unwrap();
        root
    }

    fn worker(root: &Path, backend: HalideBackend, body: &str) {
        write_executable(&root.join(backend.worker_name()), body);
    }

    fn write_executable(path: &Path, body: &str) {
        use std::io::Write;

        let mut file = std::fs::File::create(path).unwrap();
        write!(file, "#!/bin/sh\n{body}\n").unwrap();
        file.sync_all().unwrap();
        drop(file);
        let mut permissions = std::fs::metadata(path).unwrap().permissions();
        permissions.set_mode(0o700);
        std::fs::set_permissions(path, permissions).unwrap();
        // Some Linux filesystems briefly retain ETXTBSY after a writer closes.
        // Keep parallel probe fixtures deterministic without changing product retries.
        std::thread::sleep(Duration::from_millis(5));
    }

    fn successful_probe(backend: HalideBackend) -> String {
        let (
            device_index,
            name,
            capability_major,
            capability_minor,
            ptx_target,
            platform_name,
            platform_vendor,
            device_vendor,
            device_type,
        ) = match backend {
            HalideBackend::Cuda => (0, "test CUDA", 12, 0, "sm_86", "", "", "NVIDIA", "gpu"),
            HalideBackend::Opencl => (
                0,
                "test OpenCL",
                0,
                0,
                "",
                "test platform",
                "test vendor",
                "test vendor",
                "gpu",
            ),
            HalideBackend::Cpu => (-1, "test CPU", 0, 0, "", "", "", "", "cpu"),
        };
        format!(
            "printf '%s\\n' '{{\"kind\":\"probe\",\"contract_version\":{},\"identity\":{{\"backend\":\"{backend}\",\"device_index\":{device_index},\"name\":\"{name}\",\"uuid\":\"0123456789abcdef0123456789abcdef\",\"compute_capability_major\":{capability_major},\"compute_capability_minor\":{capability_minor},\"cuda_driver_api_version\":13030,\"nvidia_kernel_driver\":\"610.57.04\",\"halide_target\":\"{}\",\"ptx_target\":\"{ptx_target}\",\"platform_name\":\"{platform_name}\",\"platform_vendor\":\"{platform_vendor}\",\"device_vendor\":\"{device_vendor}\",\"device_type\":\"{device_type}\"}}}}'",
            CONTRACT_VERSION,
            backend.target()
        )
    }

    #[test]
    fn packaged_workers_are_discovered_without_an_override() {
        let root = temp_root();
        let bundle = root.join("pixelmaster-gpui");
        let workers = bundle.join("halide-workers");
        std::fs::create_dir_all(&workers).unwrap();
        worker(&workers, HalideBackend::Cuda, "exit 9");
        worker(&workers, HalideBackend::Cpu, &successful_probe(HalideBackend::Cpu));
        let roots = candidate_roots(&bundle.join("pixelmaster-gpui"));
        let resolved = resolve_from_roots(&roots).unwrap();
        assert_eq!(resolved.backend, HalideBackend::Cpu);
        assert_eq!(resolved.path, workers.join("pm-halide-worker-cpu"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn selection_falls_back_in_strict_backend_order() {
        let root = temp_root();
        worker(&root, HalideBackend::Cuda, "exit 9");
        worker(
            &root,
            HalideBackend::Opencl,
            &successful_probe(HalideBackend::Opencl),
        );
        worker(
            &root,
            HalideBackend::Cpu,
            &successful_probe(HalideBackend::Cpu),
        );
        let resolved = resolve_from_roots(std::slice::from_ref(&root)).unwrap();
        assert_eq!(resolved.backend, HalideBackend::Opencl);
        assert_eq!(resolved.path, root.join("pm-halide-worker-opencl"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn selection_rejects_mismatched_identity_and_reaches_cpu() {
        let root = temp_root();
        worker(
            &root,
            HalideBackend::Cuda,
            &successful_probe(HalideBackend::Cpu),
        );
        worker(
            &root,
            HalideBackend::Cpu,
            &successful_probe(HalideBackend::Cpu),
        );
        let resolved = resolve_from_roots(std::slice::from_ref(&root)).unwrap();
        assert_eq!(resolved.backend, HalideBackend::Cpu);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cpu_probe_requires_the_explicit_sse41_baseline() {
        let root = temp_root();
        let path = root.join(HalideBackend::Cpu.worker_name());
        let portable = successful_probe(HalideBackend::Cpu);
        write_executable(&path, &portable);
        let resolved = resolve_explicit_worker(&path, Some(HalideBackend::Cpu)).unwrap();
        assert_eq!(resolved.identity.halide_target, "x86-64-linux-sse41");
        for unsupported in ["host", "x86-64-linux-avx2-sse41"] {
            write_executable(
                &path,
                &portable.replace("x86-64-linux-sse41", unsupported),
            );
            assert!(resolve_explicit_worker(&path, Some(HalideBackend::Cpu)).is_err());
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn incomplete_cuda_identity_is_rejected_before_cpu_fallback() {
        let root = temp_root();
        worker(
            &root,
            HalideBackend::Cuda,
            &format!(
                "printf '%s\\n' '{{\"kind\":\"probe\",\"contract_version\":{},\"identity\":{{\"backend\":\"cuda\",\"device_index\":0,\"name\":\"device\",\"uuid\":\"\",\"compute_capability_major\":12,\"compute_capability_minor\":0,\"cuda_driver_api_version\":0,\"nvidia_kernel_driver\":\"\",\"halide_target\":\"host-cuda-cuda_capability_86\",\"ptx_target\":\"sm_86\",\"device_vendor\":\"NVIDIA\",\"device_type\":\"gpu\"}}}}'",
                CONTRACT_VERSION
            ),
        );
        worker(
            &root,
            HalideBackend::Cpu,
            &successful_probe(HalideBackend::Cpu),
        );
        let resolved = resolve_from_roots(std::slice::from_ref(&root)).unwrap();
        assert_eq!(resolved.backend, HalideBackend::Cpu);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn incomplete_opencl_identity_is_rejected_before_cpu_fallback() {
        let root = temp_root();
        worker(
            &root,
            HalideBackend::Opencl,
            &format!(
                "printf '%s\\n' '{{\"kind\":\"probe\",\"contract_version\":{},\"identity\":{{\"backend\":\"opencl\",\"device_index\":0,\"name\":\"device\",\"uuid\":\"\",\"compute_capability_major\":0,\"compute_capability_minor\":0,\"cuda_driver_api_version\":0,\"nvidia_kernel_driver\":\"\",\"halide_target\":\"host-opencl\",\"ptx_target\":\"\"}}}}'",
                CONTRACT_VERSION
            ),
        );
        worker(
            &root,
            HalideBackend::Cpu,
            &successful_probe(HalideBackend::Cpu),
        );
        let resolved = resolve_from_roots(std::slice::from_ref(&root)).unwrap();
        assert_eq!(resolved.backend, HalideBackend::Cpu);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn cold_start_budget_applies_to_known_backends_and_unclassified_override() {
        let root = temp_root();
        // A misleading filename must not classify an explicit override's backend.
        let path = root.join(HalideBackend::Cpu.worker_name());
        for expected in [None, Some(HalideBackend::Opencl)] {
            let backend = expected.unwrap_or(HalideBackend::Opencl);
            write_executable(&path, &format!("sleep 2.1\n{}", successful_probe(backend)));
            let started = Instant::now();
            let resolved = resolve_explicit_worker(&path, expected).unwrap();
            assert_eq!(resolved.backend, backend);
            assert!(started.elapsed() > Duration::from_secs(2));
            assert!(started.elapsed() < probe_deadline(expected));
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn pipe_deadline_reports_the_actual_startup_budget() {
        for expected in [
            None,
            Some(HalideBackend::Opencl),
            Some(HalideBackend::Cpu),
            Some(HalideBackend::Cuda),
        ] {
            let budget = probe_deadline(expected);
            let seconds = match expected {
                Some(HalideBackend::Cpu | HalideBackend::Cuda) => 2,
                _ => 20,
            };
            assert_eq!(budget, Duration::from_secs(seconds));
            let mut reader = std::io::Cursor::new(b"untrusted output");
            let error = drain_pipe(
                &mut reader,
                &mut Vec::new(),
                "stdout",
                Instant::now(),
                budget,
            )
            .unwrap_err();
            assert_eq!(
                error.to_string(),
                format!("backend probe exceeded the {seconds}-second deadline")
            );
            assert_eq!(reader.position(), 0);
        }
    }

    #[test]
    fn timed_out_probe_is_reaped() {
        let root = temp_root();
        let path = root.join("slow-worker");
        let pid_file = root.join("pid");
        write_executable(
            &path,
            &format!(
                "printf '%s' $$ > '{}'\n{}\nsleep 30",
                pid_file.display(),
                successful_probe(HalideBackend::Opencl)
            ),
        );
        let started = Instant::now();
        let error = probe_worker(&path, None).unwrap_err();
        assert_eq!(
            error.to_string(),
            format!(
                "backend probe exceeded the {}-second deadline",
                OPENCL_PROBE_DEADLINE.as_secs()
            )
        );
        assert!(started.elapsed() >= OPENCL_PROBE_DEADLINE);
        assert!(started.elapsed() < OPENCL_PROBE_DEADLINE + Duration::from_secs(1));
        let pid: libc::pid_t = std::fs::read_to_string(&pid_file).unwrap().parse().unwrap();
        assert_eq!(unsafe { libc::kill(pid, 0) }, -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ESRCH)
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn escaped_descendant_cannot_hold_probe_pipes_open() {
        let root = temp_root();
        let path = root.join("escaped-worker");
        let escaped_pid_file = root.join("escaped-pid");
        write_executable(
            &path,
            &format!(
                "setsid sh -c 'printf %s $$ > {}; sleep 30' &\nfor attempt in $(seq 1 100); do test -s '{}' && break; sleep 0.01; done\ntest -s '{}' || exit 8\n{}",
                escaped_pid_file.display(),
                escaped_pid_file.display(),
                escaped_pid_file.display(),
                successful_probe(HalideBackend::Cpu)
            ),
        );
        let started = Instant::now();
        let identity = probe_worker(&path, Some(HalideBackend::Cpu)).unwrap();
        assert_eq!(identity.backend, "cpu");
        assert!(started.elapsed() < Duration::from_secs(1));
        for _ in 0..100 {
            if escaped_pid_file.is_file() {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        let escaped_pid: libc::pid_t = std::fs::read_to_string(&escaped_pid_file)
            .unwrap()
            .parse()
            .unwrap();
        unsafe {
            libc::kill(escaped_pid, libc::SIGKILL);
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn oversized_probe_output_is_rejected() {
        let root = temp_root();
        let path = root.join("noisy-worker");
        write_executable(&path, "head -c 70000 /dev/zero");
        let error = probe_worker(&path, None).unwrap_err();
        assert!(
            error.to_string().contains("output limit"),
            "unexpected oversized-probe error: {error:#}"
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn exact_probe_output_limit_is_not_classified_as_overflow() {
        let root = temp_root();
        let path = root.join("exact-limit-worker");
        write_executable(&path, "head -c 65536 /dev/zero");
        let error = probe_worker(&path, None).unwrap_err();
        let rendered = error.to_string();
        assert!(
            rendered.contains("valid worker response"),
            "unexpected exact-limit error: {error:#}"
        );
        assert!(!rendered.contains("output limit"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn continuously_writing_probe_is_bounded_and_reaped() {
        let root = temp_root();
        let path = root.join("continuous-noisy-worker");
        let pid_file = root.join("continuous-noisy-pid");
        write_executable(
            &path,
            &format!(
                "printf '%s' $$ > {}\nwhile :; do printf '0123456789abcdef'; done",
                pid_file.display()
            ),
        );
        let started = Instant::now();
        let error = probe_worker(&path, None).unwrap_err();
        assert!(
            error.to_string().contains("output limit"),
            "unexpected continuous-probe error: {error:#}"
        );
        assert!(started.elapsed() < Duration::from_secs(1));
        let pid: libc::pid_t = std::fs::read_to_string(&pid_file).unwrap().parse().unwrap();
        assert_eq!(unsafe { libc::kill(pid, 0) }, -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ESRCH)
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn failed_probe_does_not_echo_worker_controlled_stderr() {
        let root = temp_root();
        let path = root.join("stderr-worker");
        write_executable(&path, "printf '%s' \"$0\" >&2; exit 9");
        let error = probe_worker(&path, None).unwrap_err();
        let rendered = format!("{error:#}");
        assert!(rendered.contains("backend probe exited"));
        assert!(!rendered.contains("/proc/"));
        assert!(!rendered.contains("stderr-worker"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn backend_probe_spawn_errors_do_not_expose_internal_proc_fd_paths() {
        let error = match ProbeChild::spawn(Path::new("/proc/self/fd/2147483647")) {
            Ok(_) => panic!("invalid proc-fd path unexpectedly spawned"),
            Err(error) => error,
        };
        let rendered = format!("{error:#}");
        assert!(rendered.contains("failed to launch backend probe"));
        assert!(!rendered.contains("/proc/"));
    }

    #[test]
    fn backend_order_and_names_are_stable() {
        assert_eq!(
            HalideBackend::ORDERED,
            [
                HalideBackend::Cuda,
                HalideBackend::Opencl,
                HalideBackend::Cpu
            ]
        );
        assert_eq!(HalideBackend::Cuda.worker_name(), "pm-halide-worker-cuda");
        assert_eq!(
            HalideBackend::Opencl.worker_name(),
            "pm-halide-worker-opencl"
        );
        assert_eq!(HalideBackend::Cpu.worker_name(), "pm-halide-worker-cpu");
    }
}
