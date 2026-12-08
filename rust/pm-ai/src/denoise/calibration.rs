//! Explicit empirical accounting for an already-loaded fixed RawNIND session.
//! No calibration file, caller-supplied byte count, or hard-bound claim is accepted.
use super::RawNindDenoise;
use anyhow::{Context, Result};
use pm_gpu_engine::aux::raw_denoise::job::ModelRuntimeMemory;
use serde::Serialize;

impl RawNindDenoise {
    pub fn runtime_estimate(&self) -> Option<&RawNindRuntimeEstimate> {
        self.runtime_estimate.as_ref()
    }
    /// Opt-in live calibration on this session; cached per load ID. The result is
    /// an empirical estimate with explicit scope/limits, never a hard allocation cap.
    pub fn calibrate_runtime_estimate(&mut self) -> Result<&RawNindRuntimeEstimate> {
        if self.runtime_estimate.is_none() {
            self.runtime_estimate = Some(measure(self)?);
        }
        Ok(self.runtime_estimate.as_ref().expect("calibrated above"))
    }
}

#[derive(Debug, Serialize)]
pub struct RawNindRuntimeEstimate {
    load_session_id: u64,
    identity_sha256: String,
    machine_boot_sha256: String,
    executable_sha256: String,
    input_sha256: String,
    gpu_uuid: Option<String>,
    prior_execution_attempts: u64,
    host_peak_bytes: u64,
    gpu_sampled_peak_bytes: u64,
    host_observed_growth_bytes: u64,
    gpu_observed_growth_bytes: u64,
    estimated_host_bytes: u64,
    estimated_gpu_bytes: u64,
    sample_interval_ms: u32,
    samples: Vec<RawNindMemorySample>,
    runs: Vec<RawNindCalibrationRun>,
    assurance: &'static str,
    limitations: &'static str,
}
#[derive(Debug, Serialize)]
pub struct RawNindMemorySample {
    calibration_run: u32,
    elapsed_ms: f64,
    host_rss_bytes: u64,
    host_lifetime_hwm_bytes: u64,
    gpu_process_bytes: u64,
}
#[derive(Debug, Serialize)]
pub struct RawNindCalibrationRun {
    phase: &'static str,
    elapsed_ms: f64,
    output_sha256: String,
    output_mean: f64,
}
impl RawNindCalibrationRun {
    pub fn phase(&self) -> &str {
        self.phase
    }
    pub fn elapsed_ms(&self) -> f64 {
        self.elapsed_ms
    }
    pub fn output_sha256(&self) -> &str {
        &self.output_sha256
    }
}
impl RawNindRuntimeEstimate {
    pub fn load_session_id(&self) -> u64 {
        self.load_session_id
    }
    pub fn identity_sha256(&self) -> &str {
        &self.identity_sha256
    }
    pub fn machine_boot_sha256(&self) -> &str {
        &self.machine_boot_sha256
    }
    pub fn gpu_uuid(&self) -> Option<&str> {
        self.gpu_uuid.as_deref()
    }
    pub fn runs(&self) -> &[RawNindCalibrationRun] {
        &self.runs
    }
    pub fn assurance(&self) -> &str {
        self.assurance
    }
    pub fn limitations(&self) -> &str {
        self.limitations
    }
    /// Opt-in caller estimate, never an enforced upper bound. Charge once per
    /// load_session_id, and match the physical GPU UUID before using GPU bytes.
    pub fn memory(&self) -> ModelRuntimeMemory {
        ModelRuntimeMemory {
            host_bytes: self.estimated_host_bytes,
            gpu_bytes: self.estimated_gpu_bytes,
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub(super) fn measure(_: &mut RawNindDenoise) -> Result<RawNindRuntimeEstimate> {
    anyhow::bail!("RawNIND runtime estimate unsupported: live process/device accounting is only implemented for Linux CPU/CUDA")
}

#[cfg(target_os = "linux")]
pub(super) fn measure(model: &mut RawNindDenoise) -> Result<RawNindRuntimeEstimate> {
    use super::native_memory as native;
    use crate::owned_executor::{
        OwnedModelExecutor, OwnedPreparedAiInput, OwnedTensorBundle, TensorValues,
    };
    use pm_render_contract::{AiTransaction, AiTransform, TensorDirection, TensorModel};
    use sha2::{Digest, Sha256};
    let identity = model.identity();
    anyhow::ensure!(
        identity.runtime_library_verified()
            && identity.runtime_version().is_some()
            && identity.graph_assignment_error().is_none(),
        "RawNIND runtime estimate requires actual runtime/provider evidence"
    );
    let cuda = identity.registered_accelerator() == Some("CUDA");
    anyhow::ensure!(
        identity.graph_assignments().iter().all(|g| matches!(
            g.provider(),
            "CPUExecutionProvider" | "CUDAExecutionProvider"
        )),
        "RawNIND runtime estimate unsupported for this actual provider"
    );
    anyhow::ensure!(
        cuda || identity
            .graph_assignments()
            .iter()
            .all(|g| g.provider() == "CPUExecutionProvider"),
        "RawNIND CUDA device selection evidence missing"
    );
    let gpu_uuid = if cuda {
        let ordinal = identity
            .input_devices()
            .iter()
            .find(|d| d.allocator() == "Cuda")
            .map(|d| d.device_id())
            .unwrap_or(0);
        // Default device 0 is the explicit unchanged CUDA construction option when
        // all inputs happen to stay on CPU; its UUID is still queried from CUDA.
        Some(native::cuda_uuid(ordinal)?)
    } else if !identity.accelerator_failures().is_empty() {
        native::fallback_gpu_residency()?
    } else {
        None
    };
    let identity_sha256 = format!("{:x}", Sha256::digest(serde_json::to_vec(identity)?));
    let load_session_id = identity.load_session_id();
    let machine_boot_sha256 = native::machine_digest()?;
    let executable_sha256 = native::current_executable_digest()?;
    let prior_execution_attempts = model.execution_stats().attempts();
    let transaction = AiTransaction {
        model: TensorModel::RawNindBayer,
        request_id: 1,
        source_id: 1,
        source_revision: 1,
        source_analysis_revision: 1,
        tensor_revision: 1,
        ai_revision: 1,
        auxiliary_revision: 1,
        transform: AiTransform {
            identity: 1,
            output_width: 1024,
            output_height: 1024,
            source_from_output: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        },
    };
    let values = (0..4 * 512 * 512)
        .map(|i| 0.25 + (i % 17) as f32 / 1024.0)
        .collect::<Vec<_>>();
    let input_sha256 = format!(
        "{:x}",
        Sha256::digest(
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        )
    );
    let bundle = OwnedTensorBundle::pack(
        &transaction,
        TensorDirection::Input,
        vec![TensorValues {
            slot: 0,
            shape: vec![1, 4, 512, 512],
            values,
        }],
    )?;
    let input = OwnedPreparedAiInput {
        transaction,
        bundle,
    };
    let collector = Collector::start(gpu_uuid.clone())?;
    let mut runs = Vec::<RawNindCalibrationRun>::new();
    for (index, phase) in [
        "first_calibration_owned",
        "steady_calibration_owned_1",
        "steady_calibration_owned_2",
    ]
    .into_iter()
    .enumerate()
    {
        collector
            .run
            .store(index as u32, std::sync::atomic::Ordering::Relaxed);
        let start = std::time::Instant::now();
        let output = model.execute_owned(input.clone())?;
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        anyhow::ensure!(
            output.nchw(0)?.0 == [1, 3, 1024, 1024]
                && output.values().iter().all(|v| v.is_finite()),
            "invalid RawNIND calibration output"
        );
        let output_mean = output.values().iter().map(|v| f64::from(*v)).sum::<f64>()
            / output.values().len() as f64;
        let mut hash = Sha256::new();
        for v in output.values() {
            hash.update(v.to_le_bytes());
        }
        let output_sha256 = format!("{:x}", hash.finalize());
        if let Some(previous) = runs.last() {
            anyhow::ensure!(
                previous.output_sha256 == output_sha256,
                "fixed RawNIND calibration is not repeatable"
            );
        }
        runs.push(RawNindCalibrationRun {
            phase,
            elapsed_ms,
            output_sha256,
            output_mean,
        });
    }
    let samples = collector.finish()?;
    let host_peak_bytes = samples
        .iter()
        .map(|s| s.host_lifetime_hwm_bytes)
        .max()
        .context("no host memory samples")?;
    let gpu_sampled_peak_bytes = samples
        .iter()
        .map(|s| s.gpu_process_bytes)
        .max()
        .unwrap_or(0);
    anyhow::ensure!(
        gpu_uuid.is_none() || gpu_sampled_peak_bytes > 0,
        "CUDA session has no usable NVML process accounting"
    );
    let host_observed_growth_bytes = samples
        .windows(2)
        .map(|s| s[1].host_rss_bytes.saturating_sub(s[0].host_rss_bytes))
        .max()
        .unwrap_or(0);
    let gpu_observed_growth_bytes = samples
        .windows(2)
        .map(|s| {
            s[1].gpu_process_bytes
                .saturating_sub(s[0].gpu_process_bytes)
        })
        .max()
        .unwrap_or(0);
    let estimated_host_bytes = host_peak_bytes
        .checked_add(host_observed_growth_bytes)
        .context("host estimate overflow")?;
    let estimated_gpu_bytes = gpu_sampled_peak_bytes
        .checked_add(gpu_observed_growth_bytes)
        .context("GPU estimate overflow")?;
    Ok(RawNindRuntimeEstimate { load_session_id,identity_sha256,machine_boot_sha256,executable_sha256,input_sha256,
        gpu_uuid,prior_execution_attempts,host_peak_bytes,gpu_sampled_peak_bytes,host_observed_growth_bytes,gpu_observed_growth_bytes,
        estimated_host_bytes,estimated_gpu_bytes,sample_interval_ms:1,samples,runs,
        assurance:"empirical fixed-input process-peak estimate plus largest observed positive warmup growth; NOT an enforced upper bound",
        limitations:"Full-process host HWM (including init and unrelated allocations) and per-UUID whole-process NVML memory overcount session-only residency. GPU is sampled and may miss transients, including GPU initialization before calibration. Future inputs/content, allocator/library changes, concurrency and unobserved peaks can exceed the estimate. Same loaded session, runtime/config, machine boot and physical device only; no cross-session/file import. GPU reservation requires caller verification of this UUID against its actual wgpu device; CUDA ordinal is not a wgpu index." })
}

#[cfg(target_os = "linux")]
struct Collector {
    run: std::sync::Arc<std::sync::atomic::AtomicU32>,
    stop: Option<std::sync::mpsc::Sender<()>>,
    thread: Option<std::thread::JoinHandle<Result<Vec<RawNindMemorySample>>>>,
}
#[cfg(target_os = "linux")]
impl Collector {
    fn start(uuid: Option<String>) -> Result<Self> {
        let (stop_tx, stop_rx) = std::sync::mpsc::channel();
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
        let run = std::sync::Arc::new(std::sync::atomic::AtomicU32::new(0));
        let sample_run = run.clone();
        let thread = std::thread::spawn(move || {
            let result = (|| -> Result<_> {
                let gpu = uuid
                    .as_deref()
                    .map(super::native_memory::GpuAccounting::new)
                    .transpose()?;
                let start = std::time::Instant::now();
                let mut samples = Vec::new();
                loop {
                    let calibration_run = sample_run.load(std::sync::atomic::Ordering::Relaxed);
                    let (host_rss_bytes, host_lifetime_hwm_bytes) =
                        super::native_memory::host_bytes()?;
                    let gpu_process_bytes =
                        gpu.as_ref().map(|g| g.bytes()).transpose()?.unwrap_or(0);
                    samples.push(RawNindMemorySample {
                        calibration_run,
                        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
                        host_rss_bytes,
                        host_lifetime_hwm_bytes,
                        gpu_process_bytes,
                    });
                    if samples.len() == 1 {
                        let _ = ready_tx.send(Ok(()));
                    }
                    match stop_rx.recv_timeout(std::time::Duration::from_millis(1)) {
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => (),
                        _ => break,
                    }
                }
                Ok(samples)
            })();
            if let Err(error) = &result {
                let _ = ready_tx.send(Err(format!("{error:#}")));
            }
            result
        });
        let collector = Self {
            run,
            stop: Some(stop_tx),
            thread: Some(thread),
        };
        ready_rx
            .recv()
            .context("memory sampler stopped before initialization")?
            .map_err(|e| anyhow::anyhow!(e))?;
        Ok(collector)
    }
    fn finish(mut self) -> Result<Vec<RawNindMemorySample>> {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        self.thread
            .take()
            .context("missing sampler")?
            .join()
            .map_err(|_| anyhow::anyhow!("memory sampler panicked"))?
    }
}
#[cfg(target_os = "linux")]
impl Drop for Collector {
    fn drop(&mut self) {
        if let Some(stop) = self.stop.take() {
            let _ = stop.send(());
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}
