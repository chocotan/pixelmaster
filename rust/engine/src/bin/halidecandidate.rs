use anyhow::{bail, Context, Result};
use pm_render_contract::{
    CandidateCase, GpuIdentity, RenderExtent, RenderMetrics, WorkerResponse, CONTRACT_VERSION,
    U1_EXTENTS,
};
use serde::Serialize;
use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Debug, Serialize)]
struct CandidateReport {
    schema_version: u32,
    identity: GpuIdentity,
    timeout_kill_ms: f64,
    restart_probe_succeeded: bool,
    quick: bool,
    sony_inputs: usize,
    sony_checksums: Vec<u64>,
    renders: Vec<RenderMetrics>,
}

struct ChildOutput {
    stdout: String,
    stderr: String,
    timed_out: bool,
    elapsed: Duration,
}

struct PrivateSource {
    path: PathBuf,
}

impl PrivateSource {
    fn create(path: PathBuf, bytes: &[u8]) -> Result<Self> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)
            .with_context(|| format!("failed to create private source {}", path.display()))?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for PrivateSource {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("halidecandidate: {error:#}");
        std::process::exit(2);
    }
}

fn default_candidate_report() -> PathBuf {
    let build_root = std::env::var_os("PM_BUILD_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            std::env::current_dir()
                .unwrap_or_else(|_| PathBuf::from("."))
                .join("build")
        });
    build_root.join("evidence/halide-u1/candidate-report.json")
}

fn run() -> Result<()> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let worker = PathBuf::from(required_option(&arguments, "--worker")?);
    let output = option(&arguments, "--output")?
        .map(PathBuf::from)
        .unwrap_or_else(default_candidate_report);
    let quick = arguments.iter().any(|argument| argument == "--quick");
    if !worker.is_file() {
        bail!("worker binary is missing: {}", worker.display());
    }
    if let Some(parent) = output.parent() {
        fs::create_dir_all(parent)?;
    }

    let identity = expect_probe(invoke_json(&worker, &["probe"], Duration::from_secs(2))?)?;
    validate_identity(&identity)?;

    let mut renders = Vec::new();
    let extents: &[RenderExtent] = if quick { &U1_EXTENTS[..1] } else { &U1_EXTENTS };
    for extent in extents {
        let metrics = render(
            &worker,
            *extent,
            CandidateCase::Ramp,
            0.0,
            if quick { 8 } else { 30 },
        )?;
        validate_latency(&metrics)?;
        renders.push(metrics);
    }

    let baseline = renders
        .first()
        .context("candidate did not produce a baseline render")?
        .clone();
    for case in [
        CandidateCase::Neutral,
        CandidateCase::Extreme,
        CandidateCase::NanInjection,
        CandidateCase::EmptyMask,
        CandidateCase::EdgeSampling,
    ] {
        let metrics = render(&worker, U1_EXTENTS[0], case, 0.0, 5)?;
        validate_case(&baseline, &metrics)?;
        renders.push(metrics);
    }

    let low = render(&worker, U1_EXTENTS[0], CandidateCase::Neutral, -1.0, 5)?;
    let neutral = render(&worker, U1_EXTENTS[0], CandidateCase::Neutral, 0.0, 5)?;
    let high = render(&worker, U1_EXTENTS[0], CandidateCase::Neutral, 1.0, 5)?;
    if !(low.mean_luma < neutral.mean_luma && neutral.mean_luma < high.mean_luma) {
        bail!(
            "exposure monotonicity failed: {} !< {} !< {}",
            low.mean_luma,
            neutral.mean_luma,
            high.mean_luma
        );
    }
    renders.extend([low, neutral, high]);

    let sony_checksums = if quick {
        Vec::new()
    } else {
        let corpus = PathBuf::from(required_option(&arguments, "--raw-corpus")?);
        qualify_sony_corpus(
            &worker,
            &corpus,
            output
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
                .unwrap_or(Path::new(".")),
        )?
    };

    let hung = invoke(
        &worker,
        &["hang", "--milliseconds", "30000"],
        Duration::from_millis(100),
    )?;
    if !hung.timed_out || hung.elapsed > Duration::from_millis(750) {
        bail!("worker hang was not terminated within the U1 watchdog bound");
    }
    let restart_identity = expect_probe(invoke_json(&worker, &["probe"], Duration::from_secs(2))?)?;
    validate_identity(&restart_identity)?;
    let restart_probe_succeeded = restart_identity == identity;
    if !restart_probe_succeeded {
        bail!("worker restart probe did not reproduce the attested GPU identity");
    }

    let report = CandidateReport {
        schema_version: 1,
        identity,
        timeout_kill_ms: hung.elapsed.as_secs_f64() * 1000.0,
        restart_probe_succeeded,
        quick,
        sony_inputs: sony_checksums.len(),
        sony_checksums,
        renders,
    };
    fs::write(&output, serde_json::to_vec_pretty(&report)?)?;
    println!("Halide CUDA U1 candidate passed: {}", output.display());
    Ok(())
}

fn render(
    worker: &Path,
    extent: RenderExtent,
    case: CandidateCase,
    exposure: f32,
    samples: u32,
) -> Result<RenderMetrics> {
    let width = extent.width.to_string();
    let height = extent.height.to_string();
    let exposure_text = exposure.to_string();
    let samples_text = samples.to_string();
    let case_name = match case {
        CandidateCase::Neutral => "neutral",
        CandidateCase::Ramp => "ramp",
        CandidateCase::Extreme => "extreme",
        CandidateCase::NanInjection => "nan-injection",
        CandidateCase::EmptyMask => "empty-mask",
        CandidateCase::EdgeSampling => "edge-sampling",
    };
    let arguments = [
        "render",
        "--width",
        width.as_str(),
        "--height",
        height.as_str(),
        "--case",
        case_name,
        "--exposure",
        exposure_text.as_str(),
        "--samples",
        samples_text.as_str(),
    ];
    let metrics = match invoke_json(worker, &arguments, Duration::from_secs(2))? {
        WorkerResponse::Render {
            contract_version,
            metrics,
        } if contract_version == CONTRACT_VERSION => metrics,
        WorkerResponse::Render {
            contract_version, ..
        } => bail!("render protocol version mismatch: {contract_version}"),
        _ => bail!("render returned the wrong response kind"),
    };
    validate_response(&metrics, extent, case, exposure, samples)?;
    validate_output(&metrics)?;
    validate_latency(&metrics)?;
    Ok(metrics)
}

fn qualify_sony_corpus(worker: &Path, corpus: &Path, scratch: &Path) -> Result<Vec<u64>> {
    if !corpus.is_dir() {
        bail!("Sony U1 corpus is not a directory: {}", corpus.display());
    }
    let mut raw_paths: Vec<PathBuf> = fs::read_dir(corpus)?
        .filter_map(|entry| entry.ok().map(|value| value.path()))
        .filter(|path| {
            path.extension()
                .and_then(|value| value.to_str())
                .is_some_and(|value| value.eq_ignore_ascii_case("arw"))
        })
        .collect();
    raw_paths.sort();
    if raw_paths.len() < 12 {
        bail!("Sony U1 corpus requires at least 12 ARW files");
    }
    raw_paths.truncate(12);

    let mut checksums = Vec::with_capacity(raw_paths.len());
    for (index, path) in raw_paths.iter().enumerate() {
        let decoded = pm_engine::decode::decode_file(path)
            .with_context(|| format!("LibRaw failed for private Sony input {}", index + 1))?;
        if !decoded.is_linear() {
            bail!(
                "private Sony input {} did not decode as scene-linear",
                index + 1
            );
        }
        if !decoded.format.to_ascii_uppercase().contains("SONY") {
            bail!("private ARW input {} is not identified as Sony", index + 1);
        }
        let width = 768;
        let height = 512;
        let extent = RenderExtent::preview(width, height)?;
        let mut source_rgb = Vec::with_capacity(extent.pixels() as usize * 3);
        for y in 0..height {
            for x in 0..width {
                let source_x = ((u64::from(x) * u64::from(decoded.width)) / u64::from(width))
                    .min(u64::from(decoded.width - 1)) as usize;
                let source_y = ((u64::from(y) * u64::from(decoded.height)) / u64::from(height))
                    .min(u64::from(decoded.height - 1)) as usize;
                let pixel = (source_y * decoded.width as usize + source_x) * 8;
                for channel in 0..3 {
                    let offset = pixel + channel * 2;
                    let value = half::f16::from_le_bytes([
                        decoded.pixels_f16[offset],
                        decoded.pixels_f16[offset + 1],
                    ])
                    .to_f32();
                    source_rgb.push(if value.is_finite() { value } else { 0.0 });
                }
            }
        }
        let mut bytes = Vec::with_capacity(source_rgb.len() * 4);
        for value in source_rgb {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let private_path =
            scratch.join(format!("sony-source-{}-{index}.rgbf32", std::process::id()));
        let private_source = PrivateSource::create(private_path, &bytes)?;
        let metrics = render_source(worker, extent, private_source.path(), 5)?;
        validate_output(&metrics)?;
        if metrics.non_finite_inputs != 0
            || metrics.mean_luma <= 0.0
            || metrics.mean_luma >= 255.0
            || metrics.min_channel >= metrics.max_channel
        {
            bail!(
                "private Sony input {} produced degenerate output",
                index + 1
            );
        }
        checksums.push(metrics.checksum);
    }
    let unique: HashSet<u64> = checksums.iter().copied().collect();
    if unique.len() != checksums.len() {
        bail!("private Sony outputs are not source-dependent");
    }
    Ok(checksums)
}

fn render_source(
    worker: &Path,
    extent: RenderExtent,
    private_source: &Path,
    samples: u32,
) -> Result<RenderMetrics> {
    let width = extent.width.to_string();
    let height = extent.height.to_string();
    let samples_text = samples.to_string();
    let source = private_source
        .to_str()
        .context("private source path is not UTF-8")?;
    let arguments = [
        "render-source",
        "--width",
        width.as_str(),
        "--height",
        height.as_str(),
        "--source-rgb-f32",
        source,
        "--samples",
        samples_text.as_str(),
    ];
    let metrics = match invoke_json(worker, &arguments, Duration::from_secs(2))? {
        WorkerResponse::Render {
            contract_version,
            metrics,
        } if contract_version == CONTRACT_VERSION => metrics,
        WorkerResponse::Render {
            contract_version, ..
        } => bail!("render-source protocol version mismatch: {contract_version}"),
        _ => bail!("render-source returned the wrong response kind"),
    };
    validate_response(&metrics, extent, CandidateCase::Ramp, 0.0, samples)?;
    validate_latency(&metrics)?;
    Ok(metrics)
}

fn expect_probe(response: WorkerResponse) -> Result<GpuIdentity> {
    match response {
        WorkerResponse::Probe {
            contract_version,
            identity,
        } if contract_version == CONTRACT_VERSION => Ok(identity),
        WorkerResponse::Probe {
            contract_version, ..
        } => bail!("probe protocol version mismatch: {contract_version}"),
        _ => bail!("probe returned the wrong response kind"),
    }
}

fn validate_identity(identity: &GpuIdentity) -> Result<()> {
    let uuid_is_valid =
        identity.uuid.len() == 32 && identity.uuid.chars().all(|value| value.is_ascii_hexdigit());
    if identity.backend != "cuda"
        || identity.device_index != 0
        || identity.name != "NVIDIA GeForce RTX 5090"
        || !uuid_is_valid
        || identity.compute_capability_major != 12
        || identity.compute_capability_minor != 0
        || identity.cuda_driver_api_version < 13_000
        || identity.nvidia_kernel_driver != "610.57.04"
        || identity.halide_target != "host-cuda-cuda_capability_86"
        || identity.ptx_target != "sm_86"
    {
        bail!("GPU tuple is not allowlisted: {identity:?}");
    }
    Ok(())
}

fn validate_response(
    metrics: &RenderMetrics,
    extent: RenderExtent,
    case: CandidateCase,
    exposure: f32,
    samples: u32,
) -> Result<()> {
    if metrics.extent != extent
        || metrics.case != case
        || metrics.exposure.to_bits() != exposure.to_bits()
        || metrics.samples != samples
    {
        bail!("worker response does not match its request: {metrics:?}");
    }
    Ok(())
}

fn validate_case(baseline: &RenderMetrics, metrics: &RenderMetrics) -> Result<()> {
    validate_output(metrics)?;
    match metrics.case {
        CandidateCase::Neutral => {
            if metrics.min_channel != metrics.max_channel
                || metrics.mean_luma <= 0.0
                || metrics.mean_luma >= 255.0
                || metrics.non_finite_inputs != 0
            {
                bail!("neutral-axis case failed: {metrics:?}");
            }
        }
        CandidateCase::Extreme => {
            if metrics.min_channel != 0
                || metrics.max_channel != 255
                || metrics.checksum == baseline.checksum
                || metrics.non_finite_inputs != 0
            {
                bail!("extreme-input case failed: {metrics:?}");
            }
        }
        CandidateCase::NanInjection => {
            if metrics.non_finite_inputs != 1 || metrics.checksum == baseline.checksum {
                bail!("NaN sanitization case failed: {metrics:?}");
            }
        }
        CandidateCase::EmptyMask => {
            if metrics.non_finite_inputs != 0 || metrics.checksum == baseline.checksum {
                bail!("empty-mask case failed: {metrics:?}");
            }
        }
        CandidateCase::EdgeSampling => {
            if metrics.non_finite_inputs != 0
                || metrics.checksum == baseline.checksum
                || metrics.min_channel == 0
                || metrics.max_channel != 255
            {
                bail!("edge-sampling case failed: {metrics:?}");
            }
        }
        CandidateCase::Ramp => bail!("ramp case is not an exceptional-case assertion"),
    }
    Ok(())
}

fn validate_output(metrics: &RenderMetrics) -> Result<()> {
    let timings = [
        metrics.command_wall_ms,
        metrics.submit_p95_ms,
        metrics.submit_p99_ms,
        metrics.device_sync_p95_ms,
        metrics.readback_p95_ms,
        metrics.total_p95_ms,
        metrics.total_p99_ms,
    ];
    if metrics.checksum == 0
        || !metrics.mean_luma.is_finite()
        || timings
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        || metrics.min_channel > metrics.max_channel
        || metrics.mean_luma + 1e-6 < f64::from(metrics.min_channel)
        || metrics.mean_luma - 1e-6 > f64::from(metrics.max_channel)
    {
        bail!("invalid candidate output: {metrics:?}");
    }
    Ok(())
}

fn validate_latency(metrics: &RenderMetrics) -> Result<()> {
    if metrics.command_wall_ms > 2_000.0 || metrics.submit_p99_ms > 1.0 {
        bail!("worker cold-command or submit-overhead gate failed: {metrics:?}");
    }
    if metrics.extent == U1_EXTENTS[0]
        && (metrics.total_p95_ms > 16.7 || metrics.total_p99_ms > 33.0)
    {
        bail!("small-preview latency gate failed: {metrics:?}");
    }
    if metrics.extent == U1_EXTENTS[1] && metrics.readback_p95_ms > 4.0 {
        bail!("standard-preview readback gate failed: {metrics:?}");
    }
    if (metrics.extent == U1_EXTENTS[2] || metrics.extent == U1_EXTENTS[3])
        && (metrics.readback_p95_ms > 12.0 || metrics.total_p95_ms > 50.0)
    {
        bail!("maximum-envelope latency gate failed: {metrics:?}");
    }
    Ok(())
}

fn invoke_json(worker: &Path, arguments: &[&str], timeout: Duration) -> Result<WorkerResponse> {
    let output = invoke(worker, arguments, timeout)?;
    if output.timed_out {
        bail!("worker timed out for command: {}", arguments.join(" "));
    }
    serde_json::from_str(output.stdout.trim()).with_context(|| {
        format!(
            "invalid worker JSON for {}: stdout={:?}, stderr={:?}",
            arguments.join(" "),
            output.stdout,
            output.stderr
        )
    })
}

fn invoke(worker: &Path, arguments: &[&str], timeout: Duration) -> Result<ChildOutput> {
    let begin = Instant::now();
    let mut child = Command::new(worker)
        .args(arguments)
        .env("HL_GPU_DEVICE", "0")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to start {}", worker.display()))?;
    let mut timed_out = false;
    let status = 'wait_for_child: loop {
        if begin.elapsed() >= timeout {
            timed_out = true;
            if let Some(status) = child.try_wait()? {
                break status;
            }
            child.kill()?;
            let reap_started = Instant::now();
            loop {
                if let Some(status) = child.try_wait()? {
                    break 'wait_for_child status;
                }
                if reap_started.elapsed() >= Duration::from_millis(500) {
                    bail!("worker did not exit within 500 ms after SIGKILL");
                }
                thread::sleep(Duration::from_millis(5));
            }
        }
        if let Some(status) = child.try_wait()? {
            break status;
        }
        thread::sleep(Duration::from_millis(5));
    };
    let mut stdout = String::new();
    let mut stderr = String::new();
    child.stdout.take().unwrap().read_to_string(&mut stdout)?;
    child.stderr.take().unwrap().read_to_string(&mut stderr)?;
    if !timed_out && !status.success() {
        bail!(
            "worker failed for {}: status={}, stdout={:?}, stderr={:?}",
            arguments.join(" "),
            status,
            stdout,
            stderr
        );
    }
    Ok(ChildOutput {
        stdout,
        stderr,
        timed_out,
        elapsed: begin.elapsed(),
    })
}

fn required_option<'a>(arguments: &'a [String], name: &str) -> Result<&'a str> {
    option(arguments, name)?.with_context(|| format!("missing {name}"))
}

fn option<'a>(arguments: &'a [String], name: &str) -> Result<Option<&'a str>> {
    for pair in arguments.windows(2) {
        if pair[0] == name {
            return Ok(Some(pair[1].as_str()));
        }
    }
    Ok(None)
}
