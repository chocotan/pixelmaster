use anyhow::{bail, Context, Result};
use pm_engine::PinnedWorkerExecutable;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::ffi::CString;
use std::fs::{self, File};
use std::io::{Seek, SeekFrom, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};

const AOT_SOURCE_MANIFEST: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/aot-manifest.toml");
const GENERATOR_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/generator/pm_generators.cpp");
const SOURCE_CACHE_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/generator/source_cache.cpp");
const REMOVE_CACHE_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/generator/remove_cache.cpp");
const GRAPH_REMOVE_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/generator/graph/remove.h");
const CUSTOM_MASK_GENERATOR: &[u8]=include_bytes!("../../../../pm-halide-worker/halide/generator/custom_mask.cpp");
const CUSTOM_MASK_GRAPH: &[u8]=include_bytes!("../../../../pm-halide-worker/halide/generator/graph/custom_mask.h");
const CUSTOM_MASK_BRIDGE: &[u8]=include_bytes!("../../../../pm-halide-worker/halide/runtime/custom_mask_bridge.h");
const CUSTOM_MASK_CONTRACT: &[u8]=include_bytes!("../../../../pm-halide-worker/halide/tests/custom_mask_contract.cpp");
const DENOISE_GENERATOR:&[u8]=include_bytes!("../../../../pm-halide-worker/halide/generator/denoise_cache.cpp");
const DENOISE_BRIDGE:&[u8]=include_bytes!("../../../../pm-halide-worker/halide/runtime/denoise_bridge.cpp");
const AI_HOST_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/generator/ai_host.cpp");
const WARP_CACHE_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/generator/warp_cache.cpp");
const RENDER_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/generator/render.cpp");
const TONE_COLOR_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/generator/tone_color.cpp");
const GRAPH_COMMON_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/generator/graph/common.h");
const GRAPH_DETAIL_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/generator/graph/detail.h");
const GRAPH_PORTRAIT_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/generator/graph/portrait.h");
const GRAPH_PORTRAITURE_CPU_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/generator/graph/portraiture_cpu.h");
const GRAPH_MOISTURIZING_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/generator/graph/moisturizing.h");
const GRAPH_HLFREQ_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/generator/graph/hlfreq.h");
const GRAPH_BRIGHT_EYE_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/generator/graph/bright_eye.h");
const BRIGHT_EYE_CONTRACT_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/tests/bright_eye_contract.cpp");
const SOURCE_HALF_CONTRACT_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/tests/source_half_contract.cpp");
const PREPARED_PORTRAITURE_CONTRACT_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/tests/prepared_portraiture_contract.cpp");
const GRAPH_SKIN_WHITEN_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/generator/graph/skin_whiten.h");
const SKIN_WHITEN_LUT: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/assets/pixcake/skin-whiten.rgb");
const GRAPH_COMPOSITION_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/generator/graph/composition.h");
const UPSTREAM_SOURCES: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/upstream-sources.toml");
const UPSTREAM_VERIFIER_SOURCE: &[u8] =
    include_bytes!("../../../../../scripts/verify-halide-upstream-sources.py");
const PREVIEW_SCHEDULE_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/schedule/preview.h");
const EXPORT_SCHEDULE_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/schedule/export.h");
const BRIDGE_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/runtime/candidate_bridge.cpp");
const SOURCE_BRIDGE_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/runtime/source_bridge.cpp");
const AI_BRIDGE_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/runtime/ai_bridge.cpp");
const GENERATOR_CONTRACT_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/tests/generator_contract.cpp");
const PORTRAITURE_CPU_CONTRACT_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/tests/portraiture_cpu_contract.cpp");
const MOISTURIZING_CONTRACT_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/tests/moisturizing_contract.cpp");
const HLFREQ_CONTRACT_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/tests/hlfreq_contract.cpp");
const SKIN_WHITEN_CONTRACT_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/tests/skin_whiten_contract.cpp");
const RESOURCE_BUDGET_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/resource-budget.toml");
const SKIN_RUDDY_LUT: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/assets/pixcake/skin-ruddy.rgb");
const SKIN_COLOR_CONTRACT_SOURCE: &[u8] =
    include_bytes!("../../../../pm-halide-worker/halide/tests/skin_color_contract.cpp");
const GRAPH_TEETH_WHITEN: &[u8] = include_bytes!("../../../../pm-halide-worker/halide/generator/graph/teeth_whiten.h");
const TEETH_WHITEN_CONTRACT: &[u8] = include_bytes!("../../../../pm-halide-worker/halide/tests/teeth_whiten_contract.cpp");
const TEETH_WHITEN_LUT: &[u8] = include_bytes!("../../../../pm-halide-worker/halide/assets/pixcake/teeth-whiten.rgb");
const TEETH_BRIGHT_LUT: &[u8] = include_bytes!("../../../../pm-halide-worker/halide/assets/pixcake/teeth-bright.rgb");
const CMAKE_SOURCE: &[u8] = include_bytes!("../../../../pm-halide-worker/halide/CMakeLists.txt");
const SKIN_COLD_LUT: &[u8] = include_bytes!("../../../../pm-halide-worker/halide/assets/pixcake/skin-cold.rgb");
const SKIN_WARM_LUT: &[u8] = include_bytes!("../../../../pm-halide-worker/halide/assets/pixcake/skin-warm.rgb");
const SKIN_TINT_GREEN_LUT: &[u8] = include_bytes!("../../../../pm-halide-worker/halide/assets/pixcake/skin-tint-green.rgb");
const SKIN_TINT_MAGENTA_LUT: &[u8] = include_bytes!("../../../../pm-halide-worker/halide/assets/pixcake/skin-tint-magenta.rgb");
const SKIN_TEMPERATURE_CONTRACT: &[u8] = include_bytes!("../../../../pm-halide-worker/halide/tests/skin_temperature_contract.cpp");
const CUDA_NATIVE_BRIDGE: &[u8] = include_bytes!("../../../../pm-halide-worker/halide/runtime/cuda_native.cpp");
const CUDA_NATIVE_HEADER: &[u8] = include_bytes!("../../../../pm-halide-worker/halide/runtime/cuda_native.h");
const CUDA_NATIVE_CONTRACT: &[u8] = include_bytes!("../../../../pm-halide-worker/halide/tests/runtime_native_contract.cpp");
const CUDA_NATIVE_BUILDER: &[u8] = include_bytes!("../../../../../scripts/build-halide-cuda-native.py");

const BUILD_MANIFEST_NAME: &str = "aot-build-manifest.txt";
const LINKED_ARCHIVE: &str = "libpm_halide_u1.a";
const DETAIL_GUIDE_OBJECT: &str = "pm_u6_detail_guide.o";
const TONE_STATISTICS_OBJECT: &str = "pm_u8_tone_statistics.o";
const SOURCE_RGB_STATISTICS_OBJECT: &str = "pm_u8_source_rgb_statistics.o";
const INPAINT_LOOKUP_OBJECT: &str = "pm_u6_inpaint_lookup.o";
const PREVIEW_OBJECT: &str = "pm_u5_render_preview.o";
const EXPORT_OBJECT: &str = "pm_u5_render_export.o";
const PREVIEW_DEVICE_CODE: &str = "pm_u5_render_preview.device_code";
const EXPORT_DEVICE_CODE: &str = "pm_u5_render_export.device_code";
const CUDA_NATIVE_BRIDGE_OBJECT: &str = "cuda_native.cpp.o";
const CUDA_NATIVE_OBJECT: &str = "cuda-native/cuda_native_images.o";
const CUDA_NATIVE_REPORT: &str = "cuda-native/cuda-native-build.json";

#[derive(Deserialize)]
struct AotSourceManifest {
    schema_version: u32,
    target_request: String,
    ptx_target: String,
    schedule_revision: String,
    sources: AotSourceHashes,
    expected_artifacts: AotExpectedArtifacts,
}

type AotSourceHashes = BTreeMap<String, String>;

#[derive(Clone, Deserialize, Serialize)]
pub struct AotExpectedArtifacts {
    detail_guide_object_sha256: String,
    tone_statistics_object_sha256: String,
    source_rgb_statistics_object_sha256: String,
    inpaint_lookup_object_sha256: String,
    tone_color_preview_object_sha256: String,
    tone_color_export_object_sha256: String,
    tone_color_preview_device_code_sha256: String,
    tone_color_export_device_code_sha256: String,
    cuda_native_bridge_object_sha256: String,
    cuda_native_object_sha256: String,
    cuda_native_report_sha256: String,
    linked_archive_sha256: String,
}

#[derive(Clone)]
struct CurrentSourceIdentity {
    manifest_sha256: String,
    target_request: String,
    ptx_target: String,
    schedule_revision: String,
    sources: AotSourceHashes,
    expected_artifacts: AotExpectedArtifacts,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EmbeddedAotArtifacts {
    tone_color_preview_object_sha256: String,
    tone_color_export_object_sha256: String,
    tone_color_preview_device_code_sha256: String,
    tone_color_export_device_code_sha256: String,
    linked_archive_sha256: String,
}

#[cfg(test)]
impl EmbeddedAotArtifacts {
    fn from_expected(expected: &AotExpectedArtifacts, linked_archive_sha256: String) -> Self {
        Self {
            tone_color_preview_object_sha256: expected.tone_color_preview_object_sha256.clone(),
            tone_color_export_object_sha256: expected.tone_color_export_object_sha256.clone(),
            tone_color_preview_device_code_sha256: expected
                .tone_color_preview_device_code_sha256
                .clone(),
            tone_color_export_device_code_sha256: expected
                .tone_color_export_device_code_sha256
                .clone(),
            linked_archive_sha256,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct EmbeddedAotIdentity {
    schema_version: u32,
    backend: String,
    target_request: String,
    aot_build_dir: PathBuf,
    deterministic_manifest_sha256: String,
    artifacts: EmbeddedAotArtifacts,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HalidePerformanceReport {
    schema_version: u32,
    harness: HarnessReport,
    worker: WorkerReport,
    aot: AotReport,
    source: SourceReport,
    measurement: MeasurementReport,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct HarnessReport {
    measured_process_executable_sha256: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct WorkerReport {
    path: PathBuf,
    sha256: String,
    measured_process_executable_sha256: String,
    aot_build_dir: PathBuf,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct AotReport {
    canonical_build_dir: PathBuf,
    deterministic_manifest_sha256: String,
    target_request: String,
    ptx_target: String,
    schedule_revision: String,
    artifacts: AotReportArtifacts,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct AotReportArtifacts {
    detail_guide_object_sha256: String,
    tone_statistics_object_sha256: String,
    source_rgb_statistics_object_sha256: String,
    inpaint_lookup_object_sha256: String,
    tone_color_preview_object_sha256: String,
    tone_color_export_object_sha256: String,
    tone_color_preview_device_code_sha256: String,
    tone_color_export_device_code_sha256: String,
    cuda_native_bridge_object_sha256: String,
    cuda_native_object_sha256: String,
    cuda_native_report_sha256: String,
    linked_archive_sha256: String,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct SourceReport {
    input_sha256: String,
    aot_source_manifest_sha256: String,
    hashes: AotSourceHashes,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct MeasurementReport {
    schedule: String,
    width: u32,
    height: u32,
    pixels: u64,
    warmup_count: usize,
    measured_sample_count: usize,
    maximum_total_p95_budget_ms: Option<f32>,
    measured_total_p95_ms: f32,
    gate_passed: Option<bool>,
}

pub struct PerformanceMeasurement<'a> {
    pub schedule: &'a str,
    pub width: u32,
    pub height: u32,
    pub warmup_count: usize,
    pub measured_sample_count: usize,
    pub maximum_total_p95_budget_ms: Option<f32>,
    pub measured_total_p95_ms: f32,
    pub input_sha256: String,
}

struct MeasuredHarness {
    measured_process_executable_sha256: String,
}

impl MeasuredHarness {
    fn capture() -> Result<Self> {
        let process_executable = Path::new("/proc/self/exe");
        let metadata = fs::metadata(process_executable)
            .context("inspect measured tonecheck process executable")?;
        anyhow::ensure!(
            metadata.is_file() && metadata.permissions().mode() & 0o111 != 0,
            "measured tonecheck process must reference a regular executable file"
        );
        Ok(Self {
            measured_process_executable_sha256: sha256_file(process_executable)
                .context("hash measured tonecheck process executable")?,
        })
    }

    fn verify_current_process(&self) -> Result<String> {
        let process_sha256 = sha256_file(Path::new("/proc/self/exe"))
            .context("rehash measured tonecheck process executable")?;
        anyhow::ensure!(
            process_sha256 == self.measured_process_executable_sha256,
            "measured tonecheck process executable changed during qualification"
        );
        Ok(process_sha256)
    }
}

struct PinnedExecutable {
    requested_path: PathBuf,
    sha256: String,
    executable: Option<PinnedWorkerExecutable>,
}

impl PinnedExecutable {
    fn query_aot_identity(&self) -> Result<EmbeddedAotIdentity> {
        let executable = self
            .executable
            .as_ref()
            .context("measured worker executable ownership was already transferred")?;
        let output = executable.run_and_wait("aot-build-identity")?;
        parse_worker_aot_identity(output)
    }

    fn take(&mut self) -> Result<PinnedWorkerExecutable> {
        self.executable
            .take()
            .context("measured worker executable ownership was already transferred")
    }
}

pub struct PinnedInput {
    path: PathBuf,
    sha256: String,
    _file: File,
}

impl PinnedInput {
    pub fn snapshot(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).context("read private tonecheck input")?;
        let sha256 = sha256_bytes(&bytes);
        let name = CString::new("pm-tonecheck-input").expect("static memfd name");
        let raw_fd = unsafe {
            libc::memfd_create(name.as_ptr(), libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING)
        };
        if raw_fd < 0 {
            return Err(std::io::Error::last_os_error()).context("create tonecheck input memfd");
        }
        let mut file = unsafe { File::from_raw_fd(raw_fd) };
        file.write_all(&bytes)
            .context("write tonecheck input memfd")?;
        file.seek(SeekFrom::Start(0))
            .context("rewind tonecheck input memfd")?;
        let seal_result = unsafe {
            libc::fcntl(
                file.as_raw_fd(),
                libc::F_ADD_SEALS,
                libc::F_SEAL_WRITE | libc::F_SEAL_GROW | libc::F_SEAL_SHRINK | libc::F_SEAL_SEAL,
            )
        };
        if seal_result < 0 {
            return Err(std::io::Error::last_os_error()).context("seal tonecheck input memfd");
        }
        let path = proc_fd_path(file.as_raw_fd());
        anyhow::ensure!(
            sha256_file(&path)? == sha256,
            "sealed tonecheck input bytes changed before decode"
        );
        Ok(Self {
            path,
            sha256,
            _file: file,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn sha256(&self) -> &str {
        &self.sha256
    }
}

#[derive(Debug)]
pub(super) struct VerifiedWorkerProcess {
    executable_sha256: String,
}

pub struct HalideProvenance {
    harness: MeasuredHarness,
    worker: PinnedExecutable,
    worker_aot_build_dir: PathBuf,
    canonical_aot_build_dir: PathBuf,
    deterministic_manifest_sha256: String,
    linked_archive_sha256: String,
    source: CurrentSourceIdentity,
}

impl HalideProvenance {
    pub fn verify(worker: &Path, canonical_aot_build_dir: &Path) -> Result<Self> {
        let harness = MeasuredHarness::capture()?;
        let worker = pin_executable(worker)?;
        let embedded_aot = worker.query_aot_identity()?;
        let worker_aot_build_dir = embedded_aot.aot_build_dir.clone();
        let canonical_aot_build_dir =
            canonical_aot_build_dir.canonicalize().with_context(|| {
                format!(
                    "canonicalize PM_HALIDE_CANONICAL_AOT_DIR {}",
                    canonical_aot_build_dir.display()
                )
            })?;

        let canonical_manifest = fs::read(canonical_aot_build_dir.join(BUILD_MANIFEST_NAME))
            .context("read canonical deterministic AOT manifest")?;
        let deterministic_manifest_sha256 = sha256_bytes(&canonical_manifest);
        let build = parse_build_manifest(&canonical_manifest)?;
        let source = current_source_identity()?;
        validate_build_identity(&build, &source)?;
        let linked_archive_sha256 =
            validate_artifact_bytes(&canonical_aot_build_dir, &build, &source)?;
        require_embedded_aot_identity_matches(
            &embedded_aot,
            &deterministic_manifest_sha256,
            &source.expected_artifacts,
            &linked_archive_sha256,
        )?;

        Ok(Self {
            harness,
            worker,
            worker_aot_build_dir,
            canonical_aot_build_dir,
            deterministic_manifest_sha256,
            linked_archive_sha256,
            source,
        })
    }

    pub fn take_measured_worker(&mut self) -> Result<PinnedWorkerExecutable> {
        self.worker.take()
    }

    pub fn worker_sha256(&self) -> &str {
        &self.worker.sha256
    }

    pub(super) fn verify_measured_process(&self, pid: u32) -> Result<VerifiedWorkerProcess> {
        let process_executable = PathBuf::from(format!("/proc/{pid}/exe"));
        let process_sha256 = sha256_file(&process_executable)
            .with_context(|| format!("hash measured worker process {pid} executable"))?;
        anyhow::ensure!(
            process_sha256 == self.worker.sha256,
            "measured worker process executable does not match the provenance-checked binary"
        );
        Ok(VerifiedWorkerProcess {
            executable_sha256: process_sha256,
        })
    }

    pub fn verify_worker_process(&self, pid: u32) -> Result<()> {
        self.verify_measured_process(pid).map(|_| ())
    }

    pub fn performance_report(
        &self,
        measured_process: VerifiedWorkerProcess,
        measurement: PerformanceMeasurement<'_>,
    ) -> Result<HalidePerformanceReport> {
        let gate_passed = measurement
            .maximum_total_p95_budget_ms
            .map(|budget| measurement.measured_total_p95_ms <= budget);
        Ok(HalidePerformanceReport {
            schema_version: 7,
            harness: HarnessReport {
                measured_process_executable_sha256: self.harness.verify_current_process()?,
            },
            worker: WorkerReport {
                path: self.worker.requested_path.clone(),
                sha256: self.worker.sha256.clone(),
                measured_process_executable_sha256: measured_process.executable_sha256,
                aot_build_dir: self.worker_aot_build_dir.clone(),
            },
            aot: AotReport {
                canonical_build_dir: self.canonical_aot_build_dir.clone(),
                deterministic_manifest_sha256: self.deterministic_manifest_sha256.clone(),
                target_request: self.source.target_request.clone(),
                ptx_target: self.source.ptx_target.clone(),
                schedule_revision: self.source.schedule_revision.clone(),
                artifacts: AotReportArtifacts {
                    detail_guide_object_sha256: self
                        .source
                        .expected_artifacts
                        .detail_guide_object_sha256
                        .clone(),
                    tone_statistics_object_sha256: self
                        .source
                        .expected_artifacts
                        .tone_statistics_object_sha256
                        .clone(),
                    source_rgb_statistics_object_sha256: self
                        .source
                        .expected_artifacts
                        .source_rgb_statistics_object_sha256
                        .clone(),
                    inpaint_lookup_object_sha256: self
                        .source
                        .expected_artifacts
                        .inpaint_lookup_object_sha256
                        .clone(),
                    tone_color_preview_object_sha256: self
                        .source
                        .expected_artifacts
                        .tone_color_preview_object_sha256
                        .clone(),
                    tone_color_export_object_sha256: self
                        .source
                        .expected_artifacts
                        .tone_color_export_object_sha256
                        .clone(),
                    tone_color_preview_device_code_sha256: self
                        .source
                        .expected_artifacts
                        .tone_color_preview_device_code_sha256
                        .clone(),
                    tone_color_export_device_code_sha256: self
                        .source
                        .expected_artifacts
                        .tone_color_export_device_code_sha256
                        .clone(),
                    cuda_native_bridge_object_sha256: self.source.expected_artifacts.cuda_native_bridge_object_sha256.clone(),
                    cuda_native_object_sha256: self.source.expected_artifacts.cuda_native_object_sha256.clone(),
                    cuda_native_report_sha256: self.source.expected_artifacts.cuda_native_report_sha256.clone(),
                    linked_archive_sha256: self.linked_archive_sha256.clone(),
                },
            },
            source: SourceReport {
                input_sha256: measurement.input_sha256,
                aot_source_manifest_sha256: self.source.manifest_sha256.clone(),
                hashes: self.source.sources.clone(),
            },
            measurement: MeasurementReport {
                schedule: measurement.schedule.to_owned(),
                width: measurement.width,
                height: measurement.height,
                pixels: u64::from(measurement.width) * u64::from(measurement.height),
                warmup_count: measurement.warmup_count,
                measured_sample_count: measurement.measured_sample_count,
                maximum_total_p95_budget_ms: measurement.maximum_total_p95_budget_ms,
                measured_total_p95_ms: measurement.measured_total_p95_ms,
                gate_passed,
            },
        })
    }
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("read {} for SHA-256", path.display()))?;
    Ok(sha256_bytes(&bytes))
}

fn sha256_bytes(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn proc_fd_path(fd: i32) -> PathBuf {
    PathBuf::from(format!("/proc/{}/fd/{fd}", std::process::id()))
}

fn pin_executable(worker: &Path) -> Result<PinnedExecutable> {
    let requested_path = worker
        .canonicalize()
        .with_context(|| format!("canonicalize measured worker {}", worker.display()))?;
    let executable = PinnedWorkerExecutable::snapshot(&requested_path)?;
    let sha256 = executable.sha256().to_owned();
    Ok(PinnedExecutable {
        requested_path,
        sha256,
        executable: Some(executable),
    })
}

fn parse_worker_aot_identity(output: std::process::Output) -> Result<EmbeddedAotIdentity> {
    if !output.status.success() {
        bail!(
            "measured worker rejected aot-build-identity: status={}",
            output.status
        );
    }
    anyhow::ensure!(
        output.stderr.is_empty(),
        "measured worker aot-build-identity emitted unexpected stderr"
    );
    serde_json::from_slice(&output.stdout)
        .context("measured worker aot-build-identity output is not canonical JSON")
}

fn parse_build_manifest(bytes: &[u8]) -> Result<BTreeMap<String, String>> {
    let text = std::str::from_utf8(bytes).context("deterministic AOT manifest is not UTF-8")?;
    let mut values = BTreeMap::new();
    for (index, line) in text.lines().enumerate() {
        anyhow::ensure!(
            !line.is_empty() && line.trim() == line,
            "invalid deterministic AOT manifest line {}",
            index + 1
        );
        let (key, value) = line
            .split_once('=')
            .with_context(|| format!("malformed deterministic AOT manifest line {}", index + 1))?;
        anyhow::ensure!(
            !key.is_empty()
                && key
                    .bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
                && !value.is_empty(),
            "invalid deterministic AOT manifest entry on line {}",
            index + 1
        );
        anyhow::ensure!(
            values.insert(key.to_owned(), value.to_owned()).is_none(),
            "duplicate deterministic AOT manifest key {key}"
        );
    }
    anyhow::ensure!(!values.is_empty(), "deterministic AOT manifest is empty");
    Ok(values)
}

fn require_embedded_aot_identity_matches(
    embedded: &EmbeddedAotIdentity,
    canonical_manifest_sha256: &str,
    expected_artifacts: &AotExpectedArtifacts,
    linked_archive_sha256: &str,
) -> Result<()> {
    anyhow::ensure!(
        embedded.schema_version == 3,
        "measured worker embedded AOT identity has an unsupported schema"
    );
    anyhow::ensure!(
        embedded.backend == "cuda" && embedded.target_request == "host-cuda-cuda_capability_86",
        "measured worker is not the canonical CUDA backend"
    );
    anyhow::ensure!(
        embedded.aot_build_dir.is_absolute(),
        "measured worker embedded AOT build directory must be absolute"
    );
    anyhow::ensure!(
        embedded.deterministic_manifest_sha256 == canonical_manifest_sha256,
        "measured worker embedded AOT manifest does not match canonical evidence"
    );
    for (name, actual, expected) in [
        (
            PREVIEW_OBJECT,
            &embedded.artifacts.tone_color_preview_object_sha256,
            &expected_artifacts.tone_color_preview_object_sha256,
        ),
        (
            EXPORT_OBJECT,
            &embedded.artifacts.tone_color_export_object_sha256,
            &expected_artifacts.tone_color_export_object_sha256,
        ),
        (
            PREVIEW_DEVICE_CODE,
            &embedded.artifacts.tone_color_preview_device_code_sha256,
            &expected_artifacts.tone_color_preview_device_code_sha256,
        ),
        (
            EXPORT_DEVICE_CODE,
            &embedded.artifacts.tone_color_export_device_code_sha256,
            &expected_artifacts.tone_color_export_device_code_sha256,
        ),
    ] {
        anyhow::ensure!(
            actual == expected,
            "measured worker embedded AOT artifact {name} does not match canonical identity"
        );
    }
    anyhow::ensure!(
        embedded.artifacts.linked_archive_sha256 == linked_archive_sha256,
        "measured worker linked AOT archive does not match canonical evidence"
    );
    Ok(())
}

fn current_source_identity() -> Result<CurrentSourceIdentity> {
    let manifest: AotSourceManifest = toml::from_str(
        std::str::from_utf8(AOT_SOURCE_MANIFEST).context("AOT source manifest is not UTF-8")?,
    )
    .context("parse AOT source manifest")?;
    anyhow::ensure!(manifest.schema_version == 7, "unexpected AOT source schema");
    let embedded_sources = embedded_source_hashes();
    require_source_hashes_match(&manifest.sources, &embedded_sources)?;
    Ok(CurrentSourceIdentity {
        manifest_sha256: sha256_bytes(AOT_SOURCE_MANIFEST),
        target_request: manifest.target_request,
        ptx_target: manifest.ptx_target,
        schedule_revision: manifest.schedule_revision,
        sources: embedded_sources,
        expected_artifacts: manifest.expected_artifacts,
    })
}

fn embedded_source_hashes() -> AotSourceHashes {
    [
        ("generator_sha256", GENERATOR_SOURCE),
        ("source_cache_sha256", SOURCE_CACHE_SOURCE),
        ("remove_cache_sha256", REMOVE_CACHE_SOURCE),
        ("graph_remove_sha256", GRAPH_REMOVE_SOURCE),
        ("custom_mask_generator_sha256",CUSTOM_MASK_GENERATOR),
        ("custom_mask_graph_sha256",CUSTOM_MASK_GRAPH),
        ("custom_mask_bridge_sha256",CUSTOM_MASK_BRIDGE),
        ("custom_mask_contract_sha256",CUSTOM_MASK_CONTRACT),
        ("denoise_generator_sha256",DENOISE_GENERATOR),
        ("denoise_bridge_sha256",DENOISE_BRIDGE),
        ("ai_host_sha256", AI_HOST_SOURCE),
        ("warp_cache_sha256", WARP_CACHE_SOURCE),
        ("render_sha256", RENDER_SOURCE),
        ("tone_color_sha256", TONE_COLOR_SOURCE),
        ("graph_common_sha256", GRAPH_COMMON_SOURCE),
        ("graph_detail_sha256", GRAPH_DETAIL_SOURCE),
        ("graph_portrait_sha256", GRAPH_PORTRAIT_SOURCE),
        (
            "graph_portraiture_cpu_sha256",
            GRAPH_PORTRAITURE_CPU_SOURCE,
        ),
        ("graph_composition_sha256", GRAPH_COMPOSITION_SOURCE),
        ("graph_moisturizing_sha256", GRAPH_MOISTURIZING_SOURCE),
        ("graph_hlfreq_sha256", GRAPH_HLFREQ_SOURCE),
        ("graph_bright_eye_sha256", GRAPH_BRIGHT_EYE_SOURCE),
        ("bright_eye_contract_sha256", BRIGHT_EYE_CONTRACT_SOURCE),
        ("source_half_contract_sha256", SOURCE_HALF_CONTRACT_SOURCE),
        ("prepared_portraiture_contract_sha256", PREPARED_PORTRAITURE_CONTRACT_SOURCE),
        ("moisturizing_contract_sha256", MOISTURIZING_CONTRACT_SOURCE),
        ("hlfreq_contract_sha256", HLFREQ_CONTRACT_SOURCE),
        ("graph_skin_whiten_sha256", GRAPH_SKIN_WHITEN_SOURCE),
        ("skin_whiten_contract_sha256", SKIN_WHITEN_CONTRACT_SOURCE),
        ("skin_whiten_lut_sha256", SKIN_WHITEN_LUT),
        ("skin_ruddy_lut_sha256", SKIN_RUDDY_LUT),
        ("skin_cold_lut_sha256", SKIN_COLD_LUT),
        ("skin_warm_lut_sha256", SKIN_WARM_LUT),
        ("skin_tint_green_lut_sha256", SKIN_TINT_GREEN_LUT),
        ("skin_tint_magenta_lut_sha256", SKIN_TINT_MAGENTA_LUT),
        ("skin_temperature_contract_sha256", SKIN_TEMPERATURE_CONTRACT),
        ("skin_color_contract_sha256", SKIN_COLOR_CONTRACT_SOURCE),
        ("graph_teeth_whiten_sha256", GRAPH_TEETH_WHITEN),
        ("teeth_whiten_contract_sha256", TEETH_WHITEN_CONTRACT),
        ("teeth_whiten_lut_sha256", TEETH_WHITEN_LUT),
        ("teeth_bright_lut_sha256", TEETH_BRIGHT_LUT),

        ("upstream_sources_sha256", UPSTREAM_SOURCES),
        ("upstream_verifier_sha256", UPSTREAM_VERIFIER_SOURCE),
        ("preview_schedule_sha256", PREVIEW_SCHEDULE_SOURCE),
        ("export_schedule_sha256", EXPORT_SCHEDULE_SOURCE),
        ("bridge_sha256", BRIDGE_SOURCE),
        ("source_bridge_sha256", SOURCE_BRIDGE_SOURCE),
        ("ai_bridge_sha256", AI_BRIDGE_SOURCE),
        ("generator_contract_sha256", GENERATOR_CONTRACT_SOURCE),
        (
            "portraiture_cpu_contract_sha256",
            PORTRAITURE_CPU_CONTRACT_SOURCE,
        ),
        ("resource_budget_sha256", RESOURCE_BUDGET_SOURCE),
        ("cmake_sha256", CMAKE_SOURCE),
        ("cuda_native_bridge_sha256", CUDA_NATIVE_BRIDGE),
        ("cuda_native_header_sha256", CUDA_NATIVE_HEADER),
        ("cuda_native_contract_sha256", CUDA_NATIVE_CONTRACT),
        ("cuda_native_builder_sha256", CUDA_NATIVE_BUILDER),
    ]
    .into_iter()
    .map(|(key, bytes)| (key.to_owned(), sha256_bytes(bytes)))
    .collect()
}

fn require_source_hashes_match(
    manifest: &AotSourceHashes,
    embedded: &AotSourceHashes,
) -> Result<()> {
    anyhow::ensure!(
        manifest.len() == embedded.len(),
        "AOT source manifest does not describe the exact embedded source set"
    );
    for (key, expected) in manifest {
        let actual = embedded
            .get(key)
            .with_context(|| format!("AOT source manifest contains unknown identity {key}"))?;
        anyhow::ensure!(
            actual == expected,
            "embedded source {key} does not match the AOT source manifest"
        );
    }
    Ok(())
}

fn validate_build_identity(
    build: &BTreeMap<String, String>,
    source: &CurrentSourceIdentity,
) -> Result<()> {
    require_build_value(build, "schema_version", "7")?;
    require_build_value(build, "target_request", &source.target_request)?;
    require_build_value(build, "ptx_target", &source.ptx_target)?;
    require_build_value(build, "schedule_revision", &source.schedule_revision)?;
    for (key, expected) in &source.sources {
        require_build_value(build, key, expected)?;
    }
    require_build_value(build, "cuda_native_enabled", "true")?;
    for (key, expected) in [
        ("cuda_native_bridge_object_sha256", &source.expected_artifacts.cuda_native_bridge_object_sha256),
        ("cuda_native_object_sha256", &source.expected_artifacts.cuda_native_object_sha256),
        ("cuda_native_report_sha256", &source.expected_artifacts.cuda_native_report_sha256),
    ] {
        require_build_value(build, key, expected)?;
    }
    require_build_value(build, "upstream_source_tree_verified", "true")?;
    require_build_value(build, "graph_module_count", "5")?;
    require_build_value(build, "shared_memory_probe_verified", "true")?;
    require_build_value(build, "shared_memory_widening_negative_verified", "true")?;
    require_build_value(build, "u5_preview_shared_memory_bytes", "5184")?;
    require_build_value(build, "u5_export_shared_memory_bytes", "5440")?;
    require_build_value(build, "u5_max_shared_memory_bytes", "5440")?;
    require_build_value(
        build,
        "detail_guide_object_sha256",
        &source.expected_artifacts.detail_guide_object_sha256,
    )?;
    require_build_value(
        build,
        "tone_statistics_object_sha256",
        &source.expected_artifacts.tone_statistics_object_sha256,
    )?;
    require_build_value(
        build,
        "source_rgb_statistics_object_sha256",
        &source
            .expected_artifacts
            .source_rgb_statistics_object_sha256,
    )?;
    require_build_value(
        build,
        "inpaint_lookup_object_sha256",
        &source.expected_artifacts.inpaint_lookup_object_sha256,
    )?;
    require_build_value(
        build,
        "linked_archive_sha256",
        &source.expected_artifacts.linked_archive_sha256,
    )?;
    require_build_value(
        build,
        "tone_color_preview_object_sha256",
        &source.expected_artifacts.tone_color_preview_object_sha256,
    )?;
    require_build_value(
        build,
        "tone_color_export_object_sha256",
        &source.expected_artifacts.tone_color_export_object_sha256,
    )?;
    require_build_value(
        build,
        "u5_preview_device_code_sha256",
        &source
            .expected_artifacts
            .tone_color_preview_device_code_sha256,
    )?;
    require_build_value(
        build,
        "u5_export_device_code_sha256",
        &source
            .expected_artifacts
            .tone_color_export_device_code_sha256,
    )?;
    Ok(())
}

fn require_build_value(build: &BTreeMap<String, String>, key: &str, expected: &str) -> Result<()> {
    let actual = build
        .get(key)
        .with_context(|| format!("deterministic AOT manifest is missing {key}"))?;
    anyhow::ensure!(
        actual == expected,
        "deterministic AOT manifest {key} does not match the current source manifest"
    );
    Ok(())
}

fn validate_artifact_bytes(
    worker_build_dir: &Path,
    build: &BTreeMap<String, String>,
    source: &CurrentSourceIdentity,
) -> Result<String> {
    let cmake = worker_build_dir.join("cmake");
    for (artifact, build_key, expected) in [
        (
            DETAIL_GUIDE_OBJECT,
            "detail_guide_object_sha256",
            source
                .expected_artifacts
                .detail_guide_object_sha256
                .as_str(),
        ),
        (
            TONE_STATISTICS_OBJECT,
            "tone_statistics_object_sha256",
            source
                .expected_artifacts
                .tone_statistics_object_sha256
                .as_str(),
        ),
        (
            SOURCE_RGB_STATISTICS_OBJECT,
            "source_rgb_statistics_object_sha256",
            source
                .expected_artifacts
                .source_rgb_statistics_object_sha256
                .as_str(),
        ),
        (
            INPAINT_LOOKUP_OBJECT,
            "inpaint_lookup_object_sha256",
            source
                .expected_artifacts
                .inpaint_lookup_object_sha256
                .as_str(),
        ),
        (
            PREVIEW_OBJECT,
            "tone_color_preview_object_sha256",
            source
                .expected_artifacts
                .tone_color_preview_object_sha256
                .as_str(),
        ),
        (
            EXPORT_OBJECT,
            "tone_color_export_object_sha256",
            source
                .expected_artifacts
                .tone_color_export_object_sha256
                .as_str(),
        ),
        (
            PREVIEW_DEVICE_CODE,
            "u5_preview_device_code_sha256",
            source
                .expected_artifacts
                .tone_color_preview_device_code_sha256
                .as_str(),
        ),
        (
            EXPORT_DEVICE_CODE,
            "u5_export_device_code_sha256",
            source
                .expected_artifacts
                .tone_color_export_device_code_sha256
                .as_str(),
        ),
        (CUDA_NATIVE_BRIDGE_OBJECT, "cuda_native_bridge_object_sha256", source.expected_artifacts.cuda_native_bridge_object_sha256.as_str()),
        (CUDA_NATIVE_OBJECT, "cuda_native_object_sha256", source.expected_artifacts.cuda_native_object_sha256.as_str()),
        (CUDA_NATIVE_REPORT, "cuda_native_report_sha256", source.expected_artifacts.cuda_native_report_sha256.as_str()),
    ] {
        let actual = sha256_file(&cmake.join(artifact))?;
        require_build_value(build, build_key, &actual)?;
        anyhow::ensure!(
            actual == expected,
            "measured worker artifact {artifact} does not match the current source manifest"
        );
    }
    let linked_archive_sha256 = sha256_file(&cmake.join(LINKED_ARCHIVE))?;
    require_build_value(build, "linked_archive_sha256", &linked_archive_sha256)?;
    anyhow::ensure!(
        linked_archive_sha256 == source.expected_artifacts.linked_archive_sha256,
        "measured worker linked archive does not match the current source manifest"
    );
    Ok(linked_archive_sha256)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_temp_root() -> PathBuf {
        let root = std::env::var_os("PM_BUILD_TMP")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        std::fs::create_dir_all(&root).expect("create provenance-test temp root");
        root
    }

    fn complete_build_identity(
        source: &CurrentSourceIdentity,
        upstream_source_tree_verified: bool,
    ) -> BTreeMap<String, String> {
        let mut build = source.sources.clone();
        for (key, value) in [
            ("schema_version", "7".to_owned()),
            ("target_request", source.target_request.clone()),
            ("ptx_target", source.ptx_target.clone()),
            ("schedule_revision", source.schedule_revision.clone()),
            (
                "upstream_source_tree_verified",
                upstream_source_tree_verified.to_string(),
            ),
            ("graph_module_count", "5".to_owned()),
            ("shared_memory_probe_verified", "true".to_owned()),
            (
                "shared_memory_widening_negative_verified",
                "true".to_owned(),
            ),
            ("u5_preview_shared_memory_bytes", "5184".to_owned()),
            ("u5_export_shared_memory_bytes", "5440".to_owned()),
            ("u5_max_shared_memory_bytes", "5440".to_owned()),
            ("cuda_native_enabled", "true".to_owned()),
            ("cuda_native_bridge_object_sha256", source.expected_artifacts.cuda_native_bridge_object_sha256.clone()),
            ("cuda_native_object_sha256", source.expected_artifacts.cuda_native_object_sha256.clone()),
            ("cuda_native_report_sha256", source.expected_artifacts.cuda_native_report_sha256.clone()),
            (
                "detail_guide_object_sha256",
                source.expected_artifacts.detail_guide_object_sha256.clone(),
            ),
            (
                "tone_statistics_object_sha256",
                source
                    .expected_artifacts
                    .tone_statistics_object_sha256
                    .clone(),
            ),
            (
                "source_rgb_statistics_object_sha256",
                source
                    .expected_artifacts
                    .source_rgb_statistics_object_sha256
                    .clone(),
            ),
            (
                "inpaint_lookup_object_sha256",
                source
                    .expected_artifacts
                    .inpaint_lookup_object_sha256
                    .clone(),
            ),
            (
                "linked_archive_sha256",
                source.expected_artifacts.linked_archive_sha256.clone(),
            ),
            (
                "tone_color_preview_object_sha256",
                source
                    .expected_artifacts
                    .tone_color_preview_object_sha256
                    .clone(),
            ),
            (
                "tone_color_export_object_sha256",
                source
                    .expected_artifacts
                    .tone_color_export_object_sha256
                    .clone(),
            ),
            (
                "u5_preview_device_code_sha256",
                source
                    .expected_artifacts
                    .tone_color_preview_device_code_sha256
                    .clone(),
            ),
            (
                "u5_export_device_code_sha256",
                source
                    .expected_artifacts
                    .tone_color_export_device_code_sha256
                    .clone(),
            ),
        ] {
            build.insert(key.to_owned(), value);
        }
        build
    }

    #[test]
    fn measured_harness_identity_is_live_and_substitution_is_rejected() {
        let mut harness = MeasuredHarness::capture().unwrap();
        assert_eq!(
            harness.verify_current_process().unwrap(),
            sha256_file(Path::new("/proc/self/exe")).unwrap()
        );

        harness.measured_process_executable_sha256 = "0".repeat(64);
        let error = harness.verify_current_process().unwrap_err();
        assert!(error.to_string().contains("changed during qualification"));
    }

    #[test]
    fn performance_report_strictly_serializes_measured_harness_identity() {
        let worker = pin_executable(&std::env::current_exe().unwrap()).unwrap();
        let provenance = HalideProvenance {
            harness: MeasuredHarness::capture().unwrap(),
            worker,
            worker_aot_build_dir: PathBuf::from("/worker/aot"),
            canonical_aot_build_dir: PathBuf::from("/canonical/aot"),
            deterministic_manifest_sha256: sha256_bytes(b"manifest"),
            linked_archive_sha256: sha256_bytes(b"archive"),
            source: current_source_identity().unwrap(),
        };
        let measured_process = provenance
            .verify_measured_process(std::process::id())
            .unwrap();
        let report = provenance
            .performance_report(
                measured_process,
                PerformanceMeasurement {
                    schedule: "preview",
                    width: 4096,
                    height: 6141,
                    warmup_count: 1,
                    measured_sample_count: 24,
                    maximum_total_p95_budget_ms: Some(50.0),
                    measured_total_p95_ms: 37.0,
                    input_sha256: sha256_bytes(b"input"),
                },
            )
            .unwrap();
        let value = serde_json::to_value(report).unwrap();
        assert_eq!(value["schema_version"], 7);
        assert_eq!(value.as_object().unwrap().len(), 6);
        assert_eq!(value["harness"].as_object().unwrap().len(), 1);
        assert_eq!(value["aot"]["artifacts"].as_object().unwrap().len(), 12);
        assert_eq!(
            value["harness"]["measured_process_executable_sha256"],
            sha256_file(Path::new("/proc/self/exe")).unwrap()
        );
        serde_json::from_value::<HalidePerformanceReport>(value.clone()).unwrap();

        let mut unknown = value.clone();
        unknown["harness"]
            .as_object_mut()
            .unwrap()
            .insert("unexpected".to_owned(), serde_json::Value::Bool(true));
        assert!(serde_json::from_value::<HalidePerformanceReport>(unknown).is_err());

        let mut missing = value;
        missing["harness"]
            .as_object_mut()
            .unwrap()
            .remove("measured_process_executable_sha256");
        assert!(serde_json::from_value::<HalidePerformanceReport>(missing).is_err());
    }

    #[test]
    fn unverified_upstream_source_tree_cannot_qualify_performance() {
        let source = current_source_identity().unwrap();
        let mut build = complete_build_identity(&source, false);
        let error = validate_build_identity(&build, &source).unwrap_err();
        assert!(error.to_string().contains("upstream_source_tree_verified"));

        build.insert(
            "upstream_source_tree_verified".to_owned(),
            "true".to_owned(),
        );
        validate_build_identity(&build, &source).unwrap();
    }

    #[test]
    fn generated_shared_memory_attestation_is_required_for_qualification() {
        let source = current_source_identity().unwrap();
        let mut build = complete_build_identity(&source, true);
        build.insert(
            "shared_memory_probe_verified".to_owned(),
            "false".to_owned(),
        );
        assert!(validate_build_identity(&build, &source)
            .unwrap_err()
            .to_string()
            .contains("shared_memory_probe_verified"));

        let mut widened = complete_build_identity(&source, true);
        widened.insert(
            "u5_preview_shared_memory_bytes".to_owned(),
            "6404".to_owned(),
        );
        assert!(validate_build_identity(&widened, &source)
            .unwrap_err()
            .to_string()
            .contains("u5_preview_shared_memory_bytes"));
    }

    #[test]
    fn coherently_stale_u6_guide_identity_cannot_qualify_performance() {
        let source = current_source_identity().unwrap();
        let mut stale_build = complete_build_identity(&source, true);
        for key in [
            "source_cache_sha256",
            "source_bridge_sha256",
            "detail_guide_object_sha256",
            "inpaint_lookup_object_sha256",
            "linked_archive_sha256",
        ] {
            stale_build.insert(key.to_owned(), "0".repeat(64));
        }

        let error = validate_build_identity(&stale_build, &source).unwrap_err();
        assert!(error.to_string().contains("does not match"));
    }

    #[test]
    fn coherently_stale_linked_archive_cannot_qualify_performance() {
        let source = current_source_identity().unwrap();
        let mut stale_build = complete_build_identity(&source, true);
        stale_build.insert("linked_archive_sha256".to_owned(), "0".repeat(64));

        let error = validate_build_identity(&stale_build, &source).unwrap_err();
        assert!(error.to_string().contains("linked_archive_sha256"));
    }

    #[test]
    fn build_manifest_parser_rejects_duplicate_and_malformed_keys() {
        assert!(parse_build_manifest(b"schema_version=5\nschema_version=6\n").is_err());
        assert!(parse_build_manifest(b"schema_version=5\nmalformed\n").is_err());
    }

    #[test]
    fn stale_worker_manifest_is_not_canonical() {
        let source = current_source_identity().unwrap();
        let embedded = EmbeddedAotIdentity {
            schema_version: 3,
            backend: "cuda".to_owned(),
            target_request: "host-cuda-cuda_capability_86".to_owned(),
            aot_build_dir: PathBuf::from("/tmp/worker-aot"),
            deterministic_manifest_sha256: sha256_bytes(b"stale"),
            artifacts: EmbeddedAotArtifacts::from_expected(
                &source.expected_artifacts,
                sha256_bytes(b"linked-archive"),
            ),
        };
        let error = require_embedded_aot_identity_matches(
            &embedded,
            &sha256_bytes(b"canonical"),
            &source.expected_artifacts,
            &sha256_bytes(b"linked-archive"),
        )
        .unwrap_err();
        assert!(error.to_string().contains("does not match"));
    }

    #[test]
    fn substituted_linked_archive_is_rejected() {
        let source = current_source_identity().unwrap();
        let embedded = EmbeddedAotIdentity {
            schema_version: 3,
            backend: "cuda".to_owned(),
            target_request: "host-cuda-cuda_capability_86".to_owned(),
            aot_build_dir: PathBuf::from("/tmp/worker-aot"),
            deterministic_manifest_sha256: sha256_bytes(b"canonical"),
            artifacts: EmbeddedAotArtifacts::from_expected(
                &source.expected_artifacts,
                sha256_bytes(b"linked-archive"),
            ),
        };
        let error = require_embedded_aot_identity_matches(
            &embedded,
            &sha256_bytes(b"canonical"),
            &source.expected_artifacts,
            &sha256_bytes(b"substituted-archive"),
        )
        .unwrap_err();
        assert!(error.to_string().contains("linked AOT archive"));
    }

    #[test]
    fn atomic_aot_directory_substitution_is_rejected() {
        let root = test_temp_root().join(format!(
            "pixelmaster-tonecheck-provenance-aot-directory-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let reported = root.join("reported");
        let original = root.join("original");
        let replacement = root.join("replacement");
        fs::create_dir_all(&reported).unwrap();
        fs::create_dir_all(&replacement).unwrap();
        fs::write(reported.join(BUILD_MANIFEST_NAME), b"compile-time").unwrap();
        fs::write(replacement.join(BUILD_MANIFEST_NAME), b"substituted").unwrap();

        let source = current_source_identity().unwrap();
        let embedded = EmbeddedAotIdentity {
            schema_version: 3,
            backend: "cuda".to_owned(),
            target_request: "host-cuda-cuda_capability_86".to_owned(),
            aot_build_dir: reported.clone(),
            deterministic_manifest_sha256: sha256_bytes(b"compile-time"),
            artifacts: EmbeddedAotArtifacts::from_expected(
                &source.expected_artifacts,
                sha256_bytes(b"linked-archive"),
            ),
        };
        fs::rename(&reported, &original).unwrap();
        fs::rename(&replacement, &reported).unwrap();
        let observed = sha256_file(&reported.join(BUILD_MANIFEST_NAME)).unwrap();
        let error = require_embedded_aot_identity_matches(
            &embedded,
            &observed,
            &source.expected_artifacts,
            &sha256_bytes(b"linked-archive"),
        )
        .unwrap_err();
        assert!(error.to_string().contains("does not match"));

        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn skin_whiten_inputs_match_build_inputs_and_reject_substitution() {
        let sources = embedded_source_hashes();
        let halide_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../pm-halide-worker/halide");
        assert_eq!(SKIN_WHITEN_LUT.len(), 786432);
        assert_eq!(SKIN_RUDDY_LUT.len(), 786432);
        assert_eq!(sources["skin_ruddy_lut_sha256"],
            "fac7e59f2eb16b31ea38179fe0a460c56a6492d411e86994166ecc81a3ff25c0");
        assert_eq!(
            sources["skin_whiten_lut_sha256"],
            "a0f6aaed19e2bd2aa521b7ac0269914308238182066c219c878469f0b0a5e0ad"
        );
        for (key, relative) in [
            ("graph_skin_whiten_sha256", "generator/graph/skin_whiten.h"),
            ("skin_whiten_contract_sha256", "tests/skin_whiten_contract.cpp"),
            ("skin_whiten_lut_sha256", "assets/pixcake/skin-whiten.rgb"),
            ("skin_ruddy_lut_sha256", "assets/pixcake/skin-ruddy.rgb"),
            ("skin_color_contract_sha256", "tests/skin_color_contract.cpp"),
            ("graph_bright_eye_sha256", "generator/graph/bright_eye.h"),
            ("bright_eye_contract_sha256", "tests/bright_eye_contract.cpp"),
            ("source_half_contract_sha256", "tests/source_half_contract.cpp"),
            ("prepared_portraiture_contract_sha256", "tests/prepared_portraiture_contract.cpp"),
            ("graph_teeth_whiten_sha256", "generator/graph/teeth_whiten.h"),
            ("teeth_whiten_contract_sha256", "tests/teeth_whiten_contract.cpp"),
            ("teeth_whiten_lut_sha256", "assets/pixcake/teeth-whiten.rgb"),
            ("teeth_bright_lut_sha256", "assets/pixcake/teeth-bright.rgb"),

        ] {
            assert_eq!(sources[key], sha256_file(&halide_dir.join(relative)).unwrap());
            let mut substituted = sources.clone();
            substituted.insert(key.to_owned(), "0".repeat(64));
            let error = require_source_hashes_match(&sources, &substituted).unwrap_err();
            assert!(error.to_string().contains(key));
            substituted.remove(key);
            assert!(require_source_hashes_match(&sources, &substituted).is_err());
        }
    }

    #[test]
    fn checked_in_source_manifest_matches_every_embedded_source() {
        let source = current_source_identity().unwrap();
        assert_eq!(source.sources.len(), 56);

        let mut substituted = source.sources.clone();
        substituted.insert("tone_color_sha256".to_owned(), "0".repeat(64));
        let error = require_source_hashes_match(&source.sources, &substituted).unwrap_err();
        assert!(error.to_string().contains("does not match"));
    }

    #[test]
    fn substituted_worker_process_is_rejected() {
        let mut worker = pin_executable(&std::env::current_exe().unwrap()).unwrap();
        worker.sha256 = "0".repeat(64);
        let provenance = HalideProvenance {
            harness: MeasuredHarness::capture().unwrap(),
            worker,
            worker_aot_build_dir: PathBuf::new(),
            canonical_aot_build_dir: PathBuf::new(),
            deterministic_manifest_sha256: String::new(),
            linked_archive_sha256: String::new(),
            source: current_source_identity().unwrap(),
        };
        let error = provenance
            .verify_measured_process(std::process::id())
            .unwrap_err();
        assert!(error
            .to_string()
            .contains("does not match the provenance-checked binary"));
    }

    #[test]
    fn failed_aot_identity_does_not_echo_worker_controlled_stderr() {
        use std::os::unix::fs::PermissionsExt;

        let root = test_temp_root().join(format!(
            "pixelmaster-tonecheck-aot-stderr-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let worker = root.join("stderr-worker");
        fs::write(&worker, b"#!/bin/sh\nprintf '%s' \"$0\" >&2\nexit 9\n").unwrap();
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o700)).unwrap();
        let pinned = pin_executable(&worker).unwrap();
        let error = match pinned.query_aot_identity() {
            Ok(_) => panic!("failing aot identity unexpectedly succeeded"),
            Err(error) => error,
        };
        let rendered = format!("{error:#}");
        assert!(rendered.contains("rejected aot-build-identity"));
        assert!(!rendered.contains("/proc/"));
        assert!(!rendered.contains("stderr-worker"));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn executable_fd_survives_atomic_path_replacement() {
        let root = test_temp_root().join(format!(
            "pixelmaster-tonecheck-provenance-executable-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let worker = root.join("worker");
        let replacement = root.join("replacement");
        fs::write(&worker, b"#!/bin/sh\nprintf '%s\\n' old\n").unwrap();
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o700)).unwrap();
        let pinned = pin_executable(&worker).unwrap();

        fs::write(&replacement, b"#!/bin/sh\nprintf '%s\\n' new\n").unwrap();
        fs::set_permissions(&replacement, fs::Permissions::from_mode(0o700)).unwrap();
        fs::rename(&replacement, &worker).unwrap();

        let output = pinned
            .executable
            .as_ref()
            .unwrap()
            .run_and_wait("")
            .unwrap();
        assert!(output.status.success());
        assert_eq!(output.stdout, b"old\n");
        drop(pinned);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn executable_snapshot_survives_in_place_source_mutation() {
        let root = test_temp_root().join(format!(
            "pixelmaster-tonecheck-provenance-executable-in-place-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let worker = root.join("worker");
        let original = b"#!/bin/sh\nprintf '%s\\n' old\n";
        fs::write(&worker, original).unwrap();
        fs::set_permissions(&worker, fs::Permissions::from_mode(0o700)).unwrap();
        let pinned = pin_executable(&worker).unwrap();

        fs::write(&worker, b"#!/bin/sh\nprintf '%s\\n' new\n").unwrap();
        let output = pinned
            .executable
            .as_ref()
            .unwrap()
            .run_and_wait("")
            .unwrap();
        assert!(output.status.success());
        assert_eq!(output.stdout, b"old\n");
        assert_eq!(pinned.sha256, sha256_bytes(original));
        pinned.executable.as_ref().unwrap().verify_seals().unwrap();
        drop(pinned);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn executable_ownership_can_only_be_transferred_once() {
        let mut pinned = pin_executable(&std::env::current_exe().unwrap()).unwrap();
        let sha256 = pinned.sha256.clone();
        let executable = pinned.take().unwrap();
        assert_eq!(executable.sha256(), sha256);
        assert!(pinned
            .take()
            .unwrap_err()
            .to_string()
            .contains("transferred"));
    }

    #[test]
    fn private_input_snapshot_is_sealed_and_path_independent() {
        let root = test_temp_root().join(format!(
            "pixelmaster-tonecheck-provenance-input-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&root).unwrap();
        let input = root.join("input.raw");
        fs::write(&input, b"measured-input").unwrap();
        let pinned = PinnedInput::snapshot(&input).unwrap();
        fs::write(&input, b"replacement").unwrap();

        assert_eq!(pinned.sha256(), sha256_bytes(b"measured-input"));
        assert_eq!(fs::read(pinned.path()).unwrap(), b"measured-input");
        let mut writer = fs::OpenOptions::new()
            .write(true)
            .open(pinned.path())
            .unwrap();
        assert!(writer.write_all(b"substituted").is_err());
        drop(pinned);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn substituted_object_device_code_or_linked_archive_is_rejected() {
        let root = test_temp_root().join(format!(
            "pixelmaster-tonecheck-provenance-artifacts-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        let cmake = root.join("cmake");
        fs::create_dir_all(&cmake).unwrap();

        let fixtures: [(&str, &str, &[u8]); 12] = [
            (
                DETAIL_GUIDE_OBJECT,
                "detail_guide_object_sha256",
                b"detail-guide-object",
            ),
            (
                TONE_STATISTICS_OBJECT,
                "tone_statistics_object_sha256",
                b"tone-statistics-object",
            ),
            (
                SOURCE_RGB_STATISTICS_OBJECT,
                "source_rgb_statistics_object_sha256",
                b"source-rgb-statistics-object",
            ),
            (
                INPAINT_LOOKUP_OBJECT,
                "inpaint_lookup_object_sha256",
                b"inpaint-lookup-object",
            ),
            (
                PREVIEW_OBJECT,
                "tone_color_preview_object_sha256",
                b"preview-object",
            ),
            (
                EXPORT_OBJECT,
                "tone_color_export_object_sha256",
                b"export-object",
            ),
            (
                PREVIEW_DEVICE_CODE,
                "u5_preview_device_code_sha256",
                b"preview-ptx",
            ),
            (
                EXPORT_DEVICE_CODE,
                "u5_export_device_code_sha256",
                b"export-ptx",
            ),
            (
                LINKED_ARCHIVE,
                "linked_archive_sha256",
                b"current-linked-archive",
            ),
            (CUDA_NATIVE_BRIDGE_OBJECT, "cuda_native_bridge_object_sha256", b"native-bridge"),
            (CUDA_NATIVE_OBJECT, "cuda_native_object_sha256", b"native-images"),
            (CUDA_NATIVE_REPORT, "cuda_native_report_sha256", b"native-report"),
        ];
        for (name, _, bytes) in fixtures {
            fs::create_dir_all(cmake.join(name).parent().unwrap()).unwrap();
            fs::write(cmake.join(name), bytes).unwrap();
        }

        let mut source = current_source_identity().unwrap();
        source.expected_artifacts = AotExpectedArtifacts {
            detail_guide_object_sha256: sha256_bytes(fixtures[0].2),
            tone_statistics_object_sha256: sha256_bytes(fixtures[1].2),
            source_rgb_statistics_object_sha256: sha256_bytes(fixtures[2].2),
            inpaint_lookup_object_sha256: sha256_bytes(fixtures[3].2),
            tone_color_preview_object_sha256: sha256_bytes(fixtures[4].2),
            tone_color_export_object_sha256: sha256_bytes(fixtures[5].2),
            tone_color_preview_device_code_sha256: sha256_bytes(fixtures[6].2),
            tone_color_export_device_code_sha256: sha256_bytes(fixtures[7].2),
            linked_archive_sha256: sha256_bytes(fixtures[8].2),
            cuda_native_bridge_object_sha256: sha256_bytes(fixtures[9].2),
            cuda_native_object_sha256: sha256_bytes(fixtures[10].2),
            cuda_native_report_sha256: sha256_bytes(fixtures[11].2),
        };
        let mut build = BTreeMap::new();
        for (_, key, bytes) in fixtures {
            build.insert(key.to_owned(), sha256_bytes(bytes));
        }
        assert_eq!(
            validate_artifact_bytes(&root, &build, &source).unwrap(),
            source.expected_artifacts.linked_archive_sha256
        );

        for (name, _, original) in fixtures {
            fs::write(cmake.join(name), b"substituted").unwrap();
            assert!(validate_artifact_bytes(&root, &build, &source).is_err());
            fs::write(cmake.join(name), original).unwrap();
        }
        fs::remove_dir_all(root).unwrap();
    }
}
