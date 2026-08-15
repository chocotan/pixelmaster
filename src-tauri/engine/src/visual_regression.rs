use crate::AdjustParams;
use anyhow::{bail, Context, Result};
use image::{imageops, Rgb, RgbImage};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub const VISUAL_SUITE_SCHEMA_VERSION: u32 = 1;
pub const VISUAL_SESSION_SCHEMA_VERSION: u32 = 2;
pub const VISUAL_BASELINE_SCHEMA_VERSION: u32 = 2;
pub const VISUAL_REPORT_SCHEMA_VERSION: u32 = 2;
const LAPLACIAN_REFERENCE_EPSILON: f64 = 1e-12;

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum VisualCurve {
    #[default]
    Linear,
    SCurve,
    Fade,
    RgbSplit,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VisualSuite {
    pub schema_version: u32,
    pub suite: String,
    pub input_sha256: String,
    pub render_width: u32,
    #[serde(default)]
    pub golden: GoldenThresholds,
    pub cases: Vec<VisualCase>,
    #[serde(default)]
    pub assertions: Vec<VisualAssertion>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VisualCase {
    pub id: String,
    #[serde(default)]
    pub params: AdjustParams,
    #[serde(default)]
    pub curve: VisualCurve,
    #[serde(default)]
    pub local_mask: bool,
    #[serde(default = "default_true")]
    pub golden: bool,
    #[serde(default)]
    pub thresholds: Option<GoldenThresholds>,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct GoldenThresholds {
    pub max_absolute_error: u8,
    pub max_rmse: f64,
    pub min_ssim: f64,
    pub max_delta_e_p95: f64,
}

impl Default for GoldenThresholds {
    fn default() -> Self {
        Self {
            max_absolute_error: 0,
            max_rmse: 0.0,
            min_ssim: 1.0,
            max_delta_e_p95: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum VisualRegion {
    #[default]
    Full,
    InsideLocalMask,
    OutsideLocalMask,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "kebab-case", deny_unknown_fields)]
pub enum VisualAssertion {
    Exact {
        id: String,
        actual: String,
        reference: String,
        #[serde(default)]
        region: VisualRegion,
        #[serde(default)]
        roi: Option<[f64; 4]>,
        #[serde(default)]
        max_absolute_error: u8,
    },
    MeanLumaDelta {
        id: String,
        actual: String,
        reference: String,
        #[serde(default)]
        region: VisualRegion,
        #[serde(default)]
        roi: Option<[f64; 4]>,
        #[serde(default)]
        min: Option<f64>,
        #[serde(default)]
        max: Option<f64>,
    },
    LumaStddevDelta {
        id: String,
        actual: String,
        reference: String,
        #[serde(default)]
        region: VisualRegion,
        #[serde(default)]
        roi: Option<[f64; 4]>,
        #[serde(default)]
        min: Option<f64>,
        #[serde(default)]
        max: Option<f64>,
    },
    LumaBinDelta {
        id: String,
        actual: String,
        reference: String,
        luma_min: f64,
        luma_max: f64,
        #[serde(default)]
        region: VisualRegion,
        #[serde(default)]
        roi: Option<[f64; 4]>,
        #[serde(default)]
        min: Option<f64>,
        #[serde(default)]
        max: Option<f64>,
    },
    LinearChromaticityP95 {
        id: String,
        actual: String,
        reference: String,
        #[serde(default)]
        region: VisualRegion,
        #[serde(default)]
        roi: Option<[f64; 4]>,
        #[serde(default)]
        min: Option<f64>,
        #[serde(default)]
        max: Option<f64>,
    },
    LaplacianEnergyRatio {
        id: String,
        actual: String,
        reference: String,
        #[serde(default)]
        region: VisualRegion,
        #[serde(default)]
        roi: Option<[f64; 4]>,
        #[serde(default)]
        min: Option<f64>,
        #[serde(default)]
        max: Option<f64>,
    },
    VisibleRmse {
        id: String,
        actual: String,
        reference: String,
        #[serde(default)]
        region: VisualRegion,
        #[serde(default)]
        roi: Option<[f64; 4]>,
        #[serde(default)]
        min: Option<f64>,
        #[serde(default)]
        max: Option<f64>,
    },
}

impl VisualAssertion {
    fn id(&self) -> &str {
        match self {
            Self::Exact { id, .. }
            | Self::MeanLumaDelta { id, .. }
            | Self::LumaStddevDelta { id, .. }
            | Self::LumaBinDelta { id, .. }
            | Self::LinearChromaticityP95 { id, .. }
            | Self::LaplacianEnergyRatio { id, .. }
            | Self::VisibleRmse { id, .. } => id,
        }
    }

    fn pair(&self) -> (&str, &str) {
        match self {
            Self::Exact {
                actual, reference, ..
            }
            | Self::MeanLumaDelta {
                actual, reference, ..
            }
            | Self::LumaStddevDelta {
                actual, reference, ..
            }
            | Self::LumaBinDelta {
                actual, reference, ..
            }
            | Self::LinearChromaticityP95 {
                actual, reference, ..
            }
            | Self::LaplacianEnergyRatio {
                actual, reference, ..
            }
            | Self::VisibleRmse {
                actual, reference, ..
            } => (actual, reference),
        }
    }
}

#[derive(Clone, Debug)]
pub struct LoadedVisualSuite {
    pub suite: VisualSuite,
    pub sha256: String,
}

pub fn load_visual_suite(path: &Path) -> Result<LoadedVisualSuite> {
    let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
    let text = std::str::from_utf8(&bytes).context("visual suite must be UTF-8 TOML")?;
    let suite: VisualSuite = toml::from_str(text).context("parse visual suite TOML")?;
    validate_parameter_keys(text)?;
    validate_suite(&suite)?;
    Ok(LoadedVisualSuite {
        suite,
        sha256: sha256_bytes(&bytes),
    })
}

fn validate_parameter_keys(text: &str) -> Result<()> {
    let document: toml::Value = toml::from_str(text).context("parse visual suite structure")?;
    let allowed = serde_json::to_value(AdjustParams::default())?
        .as_object()
        .context("AdjustParams must serialize as an object")?
        .keys()
        .cloned()
        .collect::<BTreeSet<_>>();
    let cases = document
        .get("cases")
        .and_then(toml::Value::as_array)
        .context("visual suite cases must be an array")?;
    for case in cases {
        if let Some(parameters) = case.get("params") {
            let table = parameters
                .as_table()
                .context("visual case params must be a TOML table")?;
            for key in table.keys() {
                if !allowed.contains(key) {
                    bail!("unknown visual adjustment parameter: {key}");
                }
            }
        }
    }
    Ok(())
}

fn validate_suite(suite: &VisualSuite) -> Result<()> {
    if suite.schema_version != VISUAL_SUITE_SCHEMA_VERSION {
        bail!(
            "visual suite schema mismatch: expected {}, got {}",
            VISUAL_SUITE_SCHEMA_VERSION,
            suite.schema_version
        );
    }
    validate_identifier("suite", &suite.suite)?;
    validate_sha256("input_sha256", &suite.input_sha256)?;
    if !(1..=4096).contains(&suite.render_width) {
        bail!("visual suite render_width is out of range");
    }
    if suite.cases.is_empty() {
        bail!("visual suite contains no cases");
    }
    validate_golden_thresholds(suite.golden)?;
    let mut case_ids = BTreeSet::new();
    for case in &suite.cases {
        validate_identifier("case id", &case.id)?;
        if !case_ids.insert(case.id.as_str()) {
            bail!("duplicate visual case id: {}", case.id);
        }
        if !adjustment_parameters_are_finite(&case.params)? {
            bail!("visual case {} contains non-finite parameters", case.id);
        }
        if case.local_mask != (case.params.lt_mask > 0.5) {
            bail!(
                "visual case {} local_mask must agree with params.ltMask",
                case.id
            );
        }
        if case.local_mask && case.params.lt_semantic != 0.0 && case.params.lt_semantic != 2.0 {
            bail!(
                "visual case {} uses the U8x1 compatibility mask and requires ltSemantic 0 or 2",
                case.id
            );
        }
        if let Some(thresholds) = case.thresholds {
            validate_golden_thresholds(thresholds)?;
        }
    }
    let mut assertion_ids = BTreeSet::new();
    for assertion in &suite.assertions {
        validate_identifier("assertion id", assertion.id())?;
        if !assertion_ids.insert(assertion.id()) {
            bail!("duplicate visual assertion id: {}", assertion.id());
        }
        let (actual, reference) = assertion.pair();
        if !case_ids.contains(actual) {
            bail!(
                "visual assertion {} references missing case {actual}",
                assertion.id()
            );
        }
        if !case_ids.contains(reference) {
            bail!(
                "visual assertion {} references missing case {reference}",
                assertion.id()
            );
        }
        validate_assertion(assertion)?;
    }
    Ok(())
}

fn adjustment_parameters_are_finite(params: &AdjustParams) -> Result<bool> {
    fn finite(value: &serde_json::Value) -> bool {
        match value {
            serde_json::Value::Number(number) => number.as_f64().is_some_and(f64::is_finite),
            serde_json::Value::Array(values) => values.iter().all(finite),
            serde_json::Value::Object(values) => values.values().all(finite),
            _ => false,
        }
    }
    Ok(finite(&serde_json::to_value(params)?))
}

fn validate_identifier(label: &str, value: &str) -> Result<()> {
    if value.is_empty()
        || value.len() > 80
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
    {
        bail!("{label} must use lowercase ASCII letters, digits, and hyphens");
    }
    Ok(())
}

fn validate_sha256(label: &str, value: &str) -> Result<()> {
    if value.len() != 64
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        bail!("{label} must be 64 lowercase hexadecimal characters");
    }
    Ok(())
}

fn validate_golden_thresholds(value: GoldenThresholds) -> Result<()> {
    if !value.max_rmse.is_finite()
        || value.max_rmse < 0.0
        || !value.min_ssim.is_finite()
        || !(0.0..=1.0).contains(&value.min_ssim)
        || !value.max_delta_e_p95.is_finite()
        || value.max_delta_e_p95 < 0.0
    {
        bail!("golden thresholds are invalid");
    }
    Ok(())
}

fn validate_assertion(assertion: &VisualAssertion) -> Result<()> {
    let (roi, min, max) = match assertion {
        VisualAssertion::Exact { roi, .. } => (*roi, None, None),
        VisualAssertion::MeanLumaDelta { roi, min, max, .. }
        | VisualAssertion::LumaStddevDelta { roi, min, max, .. }
        | VisualAssertion::LinearChromaticityP95 { roi, min, max, .. }
        | VisualAssertion::LaplacianEnergyRatio { roi, min, max, .. }
        | VisualAssertion::VisibleRmse { roi, min, max, .. } => (*roi, *min, *max),
        VisualAssertion::LumaBinDelta {
            roi,
            min,
            max,
            luma_min,
            luma_max,
            ..
        } => {
            if !luma_min.is_finite()
                || !luma_max.is_finite()
                || *luma_min < 0.0
                || *luma_max > 1.0
                || luma_min >= luma_max
            {
                bail!("luma-bin assertion has invalid bounds");
            }
            (*roi, *min, *max)
        }
    };
    if let Some([x, y, width, height]) = roi {
        if ![x, y, width, height].into_iter().all(f64::is_finite)
            || x < 0.0
            || y < 0.0
            || width <= 0.0
            || height <= 0.0
            || x + width > 1.0
            || y + height > 1.0
        {
            bail!("visual assertion ROI is outside normalized image bounds");
        }
    }
    if min.is_none() && max.is_none() && !matches!(assertion, VisualAssertion::Exact { .. }) {
        bail!("visual assertion must define min and/or max");
    }
    if min.is_some_and(|value| !value.is_finite())
        || max.is_some_and(|value| !value.is_finite())
        || min.zip(max).is_some_and(|(lower, upper)| lower > upper)
    {
        bail!("visual assertion threshold is invalid");
    }
    Ok(())
}

#[derive(Clone, Debug, Deserialize)]
struct PerformanceReport {
    schema_version: u32,
    harness: PerformanceHarness,
    worker: PerformanceWorker,
    aot: PerformanceAot,
    source: PerformanceSource,
    measurement: PerformanceMeasurement,
}

#[derive(Clone, Debug, Deserialize)]
struct PerformanceHarness {
    measured_process_executable_sha256: String,
}

#[derive(Clone, Debug, Deserialize)]
struct PerformanceWorker {
    sha256: String,
}

#[derive(Clone, Debug, Deserialize)]
struct PerformanceAot {
    deterministic_manifest_sha256: String,
    target_request: String,
    schedule_revision: String,
}

#[derive(Clone, Debug, Deserialize)]
struct PerformanceSource {
    input_sha256: String,
    aot_source_manifest_sha256: String,
    hashes: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Deserialize)]
struct PerformanceMeasurement {
    width: u32,
    height: u32,
    gate_passed: Option<bool>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct VisualAuthorityIdentity {
    pub performance_schema_version: u32,
    pub harness_executable_sha256: String,
    pub worker_sha256: String,
    pub deterministic_aot_manifest_sha256: String,
    pub target_request: String,
    pub schedule_revision: String,
    pub source_manifest_sha256: String,
    pub source_hashes: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VisualRenderFrame {
    pub file: String,
    pub sha256: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VisualRenderSession {
    pub schema_version: u32,
    pub suite: String,
    pub backend: String,
    pub input_sha256: String,
    pub preset_manifest_sha256: String,
    pub width: u32,
    pub height: u32,
    pub performance_report_sha256: String,
    pub authority: VisualAuthorityIdentity,
    pub frames: BTreeMap<String, VisualRenderFrame>,
}

fn validate_render_filename(case: &str, filename: &str) -> Result<()> {
    validate_identifier("rendered case", case)?;
    validate_relative_basename("rendered frame", filename)?;
    let suffix = format!("-{case}.png");
    let prefix = filename
        .strip_suffix(&suffix)
        .with_context(|| format!("rendered frame filename does not match case {case}"))?;
    if prefix.is_empty() || !prefix.bytes().all(|byte| byte.is_ascii_digit()) {
        bail!("rendered frame filename requires a numeric prefix for case {case}");
    }
    Ok(())
}

fn validate_baseline_filename(case: &str, filename: &str) -> Result<()> {
    validate_identifier("baseline case", case)?;
    validate_relative_basename("baseline frame", filename)?;
    if filename != format!("{case}.png") {
        bail!("baseline frame filename must equal {case}.png");
    }
    Ok(())
}

fn validate_relative_basename(label: &str, filename: &str) -> Result<()> {
    let path = Path::new(filename);
    if filename.is_empty()
        || filename.contains('/')
        || filename.contains('\\')
        || path.is_absolute()
        || path.parent().is_some_and(|parent| parent != Path::new(""))
        || path.file_name().and_then(|value| value.to_str()) != Some(filename)
    {
        bail!("{label} filename must be a relative basename without separators");
    }
    Ok(())
}

fn validate_regular_file(path: &Path, label: &str) -> Result<()> {
    let metadata = fs::symlink_metadata(path)
        .with_context(|| format!("inspect {label} {}", path.display()))?;
    if !metadata.file_type().is_file() {
        bail!("{label} must be a regular file: {}", path.display());
    }
    Ok(())
}

fn validate_directory_if_exists(path: &Path, label: &str) -> Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_dir() => Ok(true),
        Ok(_) => bail!("{label} must be a real directory: {}", path.display()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(error) => Err(error).with_context(|| format!("inspect {label} {}", path.display())),
    }
}

fn validate_render_frame(actual_dir: &Path, case: &str, frame: &VisualRenderFrame) -> Result<()> {
    validate_render_filename(case, &frame.file)?;
    validate_sha256("rendered frame sha256", &frame.sha256)?;
    let path = actual_dir.join(&frame.file);
    validate_regular_file(&path, "rendered visual frame")?;
    if sha256_file(&path)? != frame.sha256 {
        bail!("rendered visual frame hash mismatch: {case}");
    }
    Ok(())
}

fn validate_authority(authority: &VisualAuthorityIdentity) -> Result<()> {
    if authority.performance_schema_version == 0 {
        bail!("performance report schema version must be nonzero");
    }
    validate_sha256(
        "harness executable sha256",
        &authority.harness_executable_sha256,
    )?;
    validate_sha256("worker sha256", &authority.worker_sha256)?;
    validate_sha256(
        "deterministic AOT manifest sha256",
        &authority.deterministic_aot_manifest_sha256,
    )?;
    validate_sha256("source manifest sha256", &authority.source_manifest_sha256)?;
    if authority.target_request.is_empty() || authority.schedule_revision.is_empty() {
        bail!("visual authority target and schedule must not be empty");
    }
    if authority.source_hashes.is_empty() {
        bail!("visual authority source hashes must not be empty");
    }
    for (name, hash) in &authority.source_hashes {
        if name.is_empty() {
            bail!("visual authority source hash name must not be empty");
        }
        validate_sha256("visual authority source hash", hash)?;
    }
    Ok(())
}

pub fn publish_visual_render_session(
    output_dir: &Path,
    loaded: &LoadedVisualSuite,
    backend: &str,
    frames: &[(String, String)],
) -> Result<()> {
    validate_identifier("backend", backend)?;
    let performance_path = output_dir.join("performance-report.json");
    let performance_bytes = fs::read(&performance_path)
        .with_context(|| format!("read {}", performance_path.display()))?;
    let performance: PerformanceReport =
        serde_json::from_slice(&performance_bytes).context("parse tonecheck performance report")?;
    if performance.measurement.gate_passed == Some(false) {
        bail!("tonecheck performance report did not pass its gate");
    }
    if performance.source.input_sha256 != loaded.suite.input_sha256 {
        bail!("tonecheck input SHA-256 does not match visual suite");
    }
    if performance.measurement.width != loaded.suite.render_width {
        bail!("tonecheck width does not match visual suite");
    }
    let mut frame_map = BTreeMap::new();
    for (case, filename) in frames {
        validate_render_filename(case, filename)?;
        let path = output_dir.join(filename);
        validate_regular_file(&path, "rendered visual frame")?;
        let entry = VisualRenderFrame {
            file: filename.clone(),
            sha256: sha256_file(&path)?,
        };
        if frame_map.insert(case.clone(), entry).is_some() {
            bail!("duplicate rendered visual case: {case}");
        }
    }
    if frame_map.len() != loaded.suite.cases.len()
        || loaded
            .suite
            .cases
            .iter()
            .any(|case| !frame_map.contains_key(&case.id))
    {
        bail!("rendered visual frame set does not match suite cases");
    }
    let session = VisualRenderSession {
        schema_version: VISUAL_SESSION_SCHEMA_VERSION,
        suite: loaded.suite.suite.clone(),
        backend: backend.to_owned(),
        input_sha256: performance.source.input_sha256.clone(),
        preset_manifest_sha256: loaded.sha256.clone(),
        width: performance.measurement.width,
        height: performance.measurement.height,
        performance_report_sha256: sha256_bytes(&performance_bytes),
        authority: authority_from_performance(&performance),
        frames: frame_map,
    };
    validate_authority(&session.authority)?;
    atomic_write_json(&output_dir.join("render-session.json"), &session)
}

fn authority_from_performance(performance: &PerformanceReport) -> VisualAuthorityIdentity {
    VisualAuthorityIdentity {
        performance_schema_version: performance.schema_version,
        harness_executable_sha256: performance
            .harness
            .measured_process_executable_sha256
            .clone(),
        worker_sha256: performance.worker.sha256.clone(),
        deterministic_aot_manifest_sha256: performance.aot.deterministic_manifest_sha256.clone(),
        target_request: performance.aot.target_request.clone(),
        schedule_revision: performance.aot.schedule_revision.clone(),
        source_manifest_sha256: performance.source.aot_source_manifest_sha256.clone(),
        source_hashes: performance.source.hashes.clone(),
    }
}

fn load_render_session(actual_dir: &Path) -> Result<VisualRenderSession> {
    let session_path = actual_dir.join("render-session.json");
    let session: VisualRenderSession = serde_json::from_slice(
        &fs::read(&session_path).with_context(|| format!("read {}", session_path.display()))?,
    )
    .context("parse visual render session")?;
    if session.schema_version != VISUAL_SESSION_SCHEMA_VERSION {
        bail!("visual render-session schema mismatch");
    }
    validate_identifier("render-session suite", &session.suite)?;
    validate_identifier("render-session backend", &session.backend)?;
    validate_sha256("render-session input_sha256", &session.input_sha256)?;
    validate_sha256(
        "render-session preset_manifest_sha256",
        &session.preset_manifest_sha256,
    )?;
    validate_sha256(
        "render-session performance_report_sha256",
        &session.performance_report_sha256,
    )?;
    validate_authority(&session.authority)?;
    if session.frames.is_empty() {
        bail!("visual render session contains no frames");
    }
    for (case, frame) in &session.frames {
        validate_render_frame(actual_dir, case, frame)?;
    }
    let performance_path = actual_dir.join("performance-report.json");
    let performance_bytes = fs::read(&performance_path)
        .with_context(|| format!("read {}", performance_path.display()))?;
    let measured = sha256_bytes(&performance_bytes);
    if measured != session.performance_report_sha256 {
        bail!("render-session performance report binding mismatch");
    }
    let performance: PerformanceReport = serde_json::from_slice(&performance_bytes)
        .context("parse bound tonecheck performance report")?;
    if session.input_sha256 != performance.source.input_sha256
        || session.width != performance.measurement.width
        || session.height != performance.measurement.height
        || session.authority != authority_from_performance(&performance)
    {
        bail!("render-session provenance fields do not match bound performance report");
    }
    Ok(session)
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VisualBaselineManifest {
    pub schema_version: u32,
    pub suite: String,
    pub backend: String,
    pub input_sha256: String,
    pub preset_manifest_sha256: String,
    pub width: u32,
    pub height: u32,
    pub authority: VisualAuthorityIdentity,
    pub approval: VisualApproval,
    pub frames: BTreeMap<String, BaselineFrame>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VisualApproval {
    pub reason: String,
    pub approved_unix_seconds: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BaselineFrame {
    pub file: String,
    pub sha256: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct GoldenMetrics {
    pub changed_pixels: u64,
    pub max_absolute_error: u8,
    pub mae: f64,
    pub rmse: f64,
    pub p95_absolute_error: f64,
    pub p99_absolute_error: f64,
    pub ssim: f64,
    pub delta_e_p95: f64,
    pub delta_e_max: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct GoldenResult {
    pub case: String,
    pub passed: bool,
    pub metrics: GoldenMetrics,
    pub failures: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct AssertionResult {
    pub id: String,
    pub kind: String,
    pub passed: bool,
    pub score: f64,
    pub threshold_min: Option<f64>,
    pub threshold_max: Option<f64>,
    pub failures: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct VisualReport {
    pub schema_version: u32,
    pub suite: String,
    pub backend: String,
    pub passed: bool,
    pub authority_drift: Vec<String>,
    pub golden: Vec<GoldenResult>,
    pub assertions: Vec<AssertionResult>,
}

#[derive(Clone)]
struct LoadedFrame {
    image: RgbImage,
}

fn load_baseline_manifest(baseline_dir: &Path) -> Result<VisualBaselineManifest> {
    if !validate_directory_if_exists(baseline_dir, "approved baseline directory")? {
        bail!(
            "approved baseline directory is missing: {}",
            baseline_dir.display()
        );
    }
    let manifest_path = baseline_dir.join("baseline-manifest.json");
    validate_regular_file(&manifest_path, "approved baseline manifest")?;
    let baseline: VisualBaselineManifest = serde_json::from_slice(
        &fs::read(&manifest_path)
            .with_context(|| format!("read approved baseline {}", manifest_path.display()))?,
    )
    .context("parse approved baseline manifest")?;
    if baseline.schema_version != VISUAL_BASELINE_SCHEMA_VERSION {
        bail!("approved baseline schema mismatch");
    }
    validate_identifier("baseline suite", &baseline.suite)?;
    validate_identifier("baseline backend", &baseline.backend)?;
    validate_sha256("baseline input_sha256", &baseline.input_sha256)?;
    validate_sha256(
        "baseline preset_manifest_sha256",
        &baseline.preset_manifest_sha256,
    )?;
    validate_authority(&baseline.authority)?;
    if baseline.approval.reason.trim().is_empty() {
        bail!("approved baseline reason must not be empty");
    }
    if baseline.frames.is_empty() {
        bail!("approved baseline contains no frames");
    }
    for (case, frame) in &baseline.frames {
        validate_baseline_filename(case, &frame.file)?;
        validate_sha256("baseline frame sha256", &frame.sha256)?;
        let path = baseline_dir.join(&frame.file);
        validate_regular_file(&path, "approved baseline frame")?;
        if sha256_file(&path)? != frame.sha256 {
            bail!("approved baseline frame hash mismatch: {case}");
        }
    }
    Ok(baseline)
}

pub fn compare_visual_run(
    suite_path: &Path,
    actual_dir: &Path,
    baseline_dir: &Path,
    report_dir: &Path,
    backend: &str,
) -> Result<VisualReport> {
    let loaded = load_visual_suite(suite_path)?;
    let session = load_render_session(actual_dir)?;
    validate_session(&loaded, &session, backend)?;
    let baseline = load_baseline_manifest(baseline_dir)?;
    validate_baseline_binding(&loaded, &session, &baseline, backend)?;
    create_private_dir_new(report_dir)?;

    let actual_frames = load_actual_frames(actual_dir, &session, &loaded.suite)?;
    let assertions = evaluate_assertions(&loaded.suite, &actual_frames)?;
    write_failed_exact_assertion_artifacts(&loaded.suite, &actual_frames, &assertions, report_dir)?;
    let mut golden = Vec::new();
    for case in loaded.suite.cases.iter().filter(|case| case.golden) {
        let actual = actual_frames
            .get(&case.id)
            .with_context(|| format!("missing actual frame {}", case.id))?;
        let baseline_frame = baseline
            .frames
            .get(&case.id)
            .with_context(|| format!("missing baseline frame {}", case.id))?;
        let baseline_path = baseline_dir.join(&baseline_frame.file);
        let reference = load_rgb_bound(
            &baseline_path,
            &baseline_frame.sha256,
            "approved baseline frame",
        )?;
        ensure_same_dimensions(&actual.image, &reference)?;
        let metrics = golden_metrics(&reference, &actual.image)?;
        let thresholds = case.thresholds.unwrap_or(loaded.suite.golden);
        let failures = golden_failures(&metrics, thresholds);
        if !failures.is_empty() {
            write_failure_artifacts(report_dir, &case.id, &reference, &actual.image)?;
        }
        golden.push(GoldenResult {
            case: case.id.clone(),
            passed: failures.is_empty(),
            metrics,
            failures,
        });
    }
    let authority_drift = authority_drift(&baseline.authority, &session.authority);
    let passed =
        golden.iter().all(|result| result.passed) && assertions.iter().all(|result| result.passed);
    let report = VisualReport {
        schema_version: VISUAL_REPORT_SCHEMA_VERSION,
        suite: loaded.suite.suite,
        backend: backend.to_owned(),
        passed,
        authority_drift,
        golden,
        assertions,
    };
    publish_report(report_dir, &report)?;
    if !report.passed {
        bail!(
            "visual regression failed; report_dir={}",
            report_dir.display()
        );
    }
    Ok(report)
}

pub struct ApproveOptions<'a> {
    pub suite_path: &'a Path,
    pub actual_dir: &'a Path,
    pub baseline_dir: &'a Path,
    pub report_dir: &'a Path,
    pub backend: &'a str,
    pub reason: &'a str,
    pub replace: bool,
    pub rebind: bool,
}

pub fn approve_visual_run(options: ApproveOptions<'_>) -> Result<VisualReport> {
    if options.reason.trim().is_empty() {
        bail!("visual baseline approval reason must not be empty");
    }
    let loaded = load_visual_suite(options.suite_path)?;
    let session = load_render_session(options.actual_dir)?;
    validate_session(&loaded, &session, options.backend)?;
    let actual_frames = load_actual_frames(options.actual_dir, &session, &loaded.suite)?;
    let assertions = evaluate_assertions(&loaded.suite, &actual_frames)?;
    let passed = assertions.iter().all(|result| result.passed);
    create_private_dir_new(options.report_dir)?;
    write_failed_exact_assertion_artifacts(
        &loaded.suite,
        &actual_frames,
        &assertions,
        options.report_dir,
    )?;
    let report = VisualReport {
        schema_version: VISUAL_REPORT_SCHEMA_VERSION,
        suite: loaded.suite.suite.clone(),
        backend: options.backend.to_owned(),
        passed,
        authority_drift: Vec::new(),
        golden: Vec::new(),
        assertions,
    };
    publish_report(options.report_dir, &report)?;
    if !passed {
        bail!(
            "visual behavior assertions failed; baseline approval refused; report_dir={}",
            options.report_dir.display()
        );
    }

    let target_exists =
        validate_directory_if_exists(options.baseline_dir, "approved baseline directory")?;
    validate_approval_replacement(target_exists, options.replace)?;

    let new_manifest = baseline_manifest(&loaded, &session, options.reason, &actual_frames)?;
    if target_exists {
        let old = load_baseline_manifest(options.baseline_dir)?;
        if baseline_rebind_required(&old, &new_manifest) && !options.rebind {
            bail!("baseline authority or binding changed; pass --rebind explicitly");
        }
    }
    install_baseline_atomically(
        options.baseline_dir,
        options.actual_dir,
        &session,
        &new_manifest,
        target_exists,
    )?;
    Ok(report)
}

fn validate_approval_replacement(target_exists: bool, replace: bool) -> Result<()> {
    if target_exists && !replace {
        bail!("approved baseline already exists; pass --replace explicitly");
    }
    if !target_exists && replace {
        bail!("--replace requires an existing approved baseline");
    }
    Ok(())
}

fn validate_session(
    loaded: &LoadedVisualSuite,
    session: &VisualRenderSession,
    backend: &str,
) -> Result<()> {
    validate_identifier("backend", backend)?;
    if session.suite != loaded.suite.suite
        || session.backend != backend
        || session.input_sha256 != loaded.suite.input_sha256
        || session.preset_manifest_sha256 != loaded.sha256
        || session.width != loaded.suite.render_width
    {
        bail!("visual render session does not match suite/backend binding");
    }
    if session.height == 0 {
        bail!("visual render session height is zero");
    }
    if session.frames.len() != loaded.suite.cases.len() {
        bail!("visual render session frame count mismatch");
    }
    for case in &loaded.suite.cases {
        if !session.frames.contains_key(&case.id) {
            bail!("visual render session is missing case {}", case.id);
        }
    }
    Ok(())
}

fn validate_baseline_binding(
    loaded: &LoadedVisualSuite,
    session: &VisualRenderSession,
    baseline: &VisualBaselineManifest,
    backend: &str,
) -> Result<()> {
    if baseline.schema_version != VISUAL_BASELINE_SCHEMA_VERSION
        || baseline.suite != loaded.suite.suite
        || baseline.backend != backend
        || baseline.input_sha256 != session.input_sha256
        || baseline.preset_manifest_sha256 != loaded.sha256
        || baseline.width != session.width
        || baseline.height != session.height
    {
        bail!("approved baseline binding does not match current visual run");
    }
    validate_authority(&baseline.authority)?;
    let expected = loaded
        .suite
        .cases
        .iter()
        .filter(|case| case.golden)
        .map(|case| case.id.as_str())
        .collect::<BTreeSet<_>>();
    let actual = baseline
        .frames
        .keys()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    if expected != actual {
        bail!("approved baseline frame set does not match golden cases");
    }
    Ok(())
}

fn baseline_rebind_required(old: &VisualBaselineManifest, new: &VisualBaselineManifest) -> bool {
    old.schema_version != new.schema_version
        || old.suite != new.suite
        || old.backend != new.backend
        || old.input_sha256 != new.input_sha256
        || old.preset_manifest_sha256 != new.preset_manifest_sha256
        || old.width != new.width
        || old.height != new.height
        || old.authority != new.authority
}

fn baseline_manifest(
    loaded: &LoadedVisualSuite,
    session: &VisualRenderSession,
    reason: &str,
    actual_frames: &BTreeMap<String, LoadedFrame>,
) -> Result<VisualBaselineManifest> {
    let mut frames = BTreeMap::new();
    for case in loaded.suite.cases.iter().filter(|case| case.golden) {
        let source_frame = session
            .frames
            .get(&case.id)
            .with_context(|| format!("missing rendered frame {}", case.id))?;
        validate_render_filename(&case.id, &source_frame.file)?;
        let _ = actual_frames
            .get(&case.id)
            .with_context(|| format!("missing loaded frame {}", case.id))?;
        frames.insert(
            case.id.clone(),
            BaselineFrame {
                file: format!("{}.png", case.id),
                sha256: String::new(),
            },
        );
    }
    Ok(VisualBaselineManifest {
        schema_version: VISUAL_BASELINE_SCHEMA_VERSION,
        suite: loaded.suite.suite.clone(),
        backend: session.backend.clone(),
        input_sha256: session.input_sha256.clone(),
        preset_manifest_sha256: session.preset_manifest_sha256.clone(),
        width: session.width,
        height: session.height,
        authority: session.authority.clone(),
        approval: VisualApproval {
            reason: reason.trim().to_owned(),
            approved_unix_seconds: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .context("system clock precedes UNIX epoch")?
                .as_secs(),
        },
        frames,
    })
}

fn install_baseline_atomically(
    target: &Path,
    actual_dir: &Path,
    session: &VisualRenderSession,
    manifest_template: &VisualBaselineManifest,
    replace: bool,
) -> Result<()> {
    let parent = target
        .parent()
        .context("baseline directory has no parent")?;
    create_private_dir_all(parent)?;
    let name = target
        .file_name()
        .and_then(|value| value.to_str())
        .context("baseline directory name is invalid")?;
    let temporary = parent.join(format!(".{name}.{}.tmp", std::process::id()));
    let backup = parent.join(format!(".{name}.{}.old", std::process::id()));
    if temporary.exists() || backup.exists() {
        bail!("stale visual baseline transaction path exists");
    }
    create_private_dir_new(&temporary)?;
    let result = (|| -> Result<()> {
        let mut manifest = manifest_template.clone();
        for (case, baseline_frame) in &mut manifest.frames {
            let actual_frame = session
                .frames
                .get(case)
                .with_context(|| format!("missing rendered frame {case}"))?;
            validate_render_frame(actual_dir, case, actual_frame)?;
            validate_baseline_filename(case, &baseline_frame.file)?;
            let source = actual_dir.join(&actual_frame.file);
            let destination = temporary.join(&baseline_frame.file);
            let bytes = fs::read(&source).with_context(|| {
                format!(
                    "read approved frame {} for private baseline",
                    source.display()
                )
            })?;
            if sha256_bytes(&bytes) != actual_frame.sha256 {
                bail!("rendered visual frame changed before approval copy: {case}");
            }
            fs::write(&destination, bytes).with_context(|| {
                format!(
                    "copy approved frame {} to private baseline",
                    source.display()
                )
            })?;
            set_private_file(&destination)?;
            baseline_frame.sha256 = sha256_file(&destination)?;
            if baseline_frame.sha256 != actual_frame.sha256 {
                bail!("approved baseline copy hash mismatch: {case}");
            }
        }
        atomic_write_json(&temporary.join("baseline-manifest.json"), &manifest)?;
        if replace {
            fs::rename(target, &backup).context("move existing baseline aside")?;
        }
        if let Err(error) = fs::rename(&temporary, target) {
            if replace {
                let _ = fs::rename(&backup, target);
            }
            return Err(error).context("publish visual baseline directory");
        }
        if replace {
            fs::remove_dir_all(&backup).context("remove replaced baseline backup")?;
        }
        Ok(())
    })();
    if temporary.exists() {
        let _ = fs::remove_dir_all(&temporary);
    }
    result
}

fn authority_drift(
    baseline: &VisualAuthorityIdentity,
    current: &VisualAuthorityIdentity,
) -> Vec<String> {
    let mut drift = Vec::new();
    if baseline.performance_schema_version != current.performance_schema_version {
        drift.push("performance-schema-version".to_owned());
    }
    if baseline.harness_executable_sha256 != current.harness_executable_sha256 {
        drift.push("harness-executable-sha256".to_owned());
    }
    if baseline.worker_sha256 != current.worker_sha256 {
        drift.push("worker-sha256".to_owned());
    }
    if baseline.deterministic_aot_manifest_sha256 != current.deterministic_aot_manifest_sha256 {
        drift.push("aot-manifest-sha256".to_owned());
    }
    if baseline.target_request != current.target_request {
        drift.push("target-request".to_owned());
    }
    if baseline.schedule_revision != current.schedule_revision {
        drift.push("schedule-revision".to_owned());
    }
    if baseline.source_manifest_sha256 != current.source_manifest_sha256 {
        drift.push("source-manifest-sha256".to_owned());
    }
    if baseline.source_hashes != current.source_hashes {
        drift.push("source-hashes".to_owned());
    }
    drift
}

fn load_actual_frames(
    actual_dir: &Path,
    session: &VisualRenderSession,
    suite: &VisualSuite,
) -> Result<BTreeMap<String, LoadedFrame>> {
    let mut frames = BTreeMap::new();
    for case in &suite.cases {
        let frame = session
            .frames
            .get(&case.id)
            .with_context(|| format!("missing rendered frame mapping {}", case.id))?;
        validate_render_filename(&case.id, &frame.file)?;
        validate_sha256("rendered frame sha256", &frame.sha256)?;
        let path = actual_dir.join(&frame.file);
        validate_regular_file(&path, "rendered visual frame")?;
        let image = load_rgb_bound(&path, &frame.sha256, "rendered visual frame")?;
        if image.width() != session.width || image.height() != session.height {
            bail!(
                "rendered frame dimensions do not match session: {}",
                case.id
            );
        }
        frames.insert(case.id.clone(), LoadedFrame { image });
    }
    Ok(frames)
}

fn load_rgb_bound(path: &Path, expected_sha256: &str, label: &str) -> Result<RgbImage> {
    let bytes = fs::read(path).with_context(|| format!("read bound {label} {}", path.display()))?;
    if sha256_bytes(&bytes) != expected_sha256 {
        bail!("{label} hash changed before decode: {}", path.display());
    }
    if image::guess_format(&bytes).context("detect bound visual image format")?
        != image::ImageFormat::Png
    {
        bail!(
            "{label} must contain lossless PNG bytes: {}",
            path.display()
        );
    }
    Ok(
        image::load_from_memory_with_format(&bytes, image::ImageFormat::Png)
            .with_context(|| format!("decode lossless {label} {}", path.display()))?
            .to_rgb8(),
    )
}

fn ensure_same_dimensions(a: &RgbImage, b: &RgbImage) -> Result<()> {
    if a.dimensions() != b.dimensions() {
        bail!("visual frame dimensions differ; resampling is forbidden");
    }
    Ok(())
}

fn golden_metrics(reference: &RgbImage, actual: &RgbImage) -> Result<GoldenMetrics> {
    ensure_same_dimensions(reference, actual)?;
    let pixels = u64::from(reference.width()) * u64::from(reference.height());
    if pixels == 0 {
        bail!("visual frame is empty");
    }
    let mut changed_pixels = 0u64;
    let mut max_absolute_error = 0u8;
    let mut absolute = Vec::with_capacity((pixels * 3) as usize);
    let mut sum_abs = 0.0;
    let mut sum_sq = 0.0;
    let mut delta_e = Vec::with_capacity(pixels as usize);
    for (left, right) in reference.pixels().zip(actual.pixels()) {
        let mut changed = false;
        for channel in 0..3 {
            let difference = left[channel].abs_diff(right[channel]);
            changed |= difference != 0;
            max_absolute_error = max_absolute_error.max(difference);
            absolute.push(f64::from(difference));
            sum_abs += f64::from(difference);
            sum_sq += f64::from(difference) * f64::from(difference);
        }
        changed_pixels += u64::from(changed);
        delta_e.push(ciede2000(rgb8_to_lab(*left), rgb8_to_lab(*right)));
    }
    absolute.sort_by(f64::total_cmp);
    delta_e.sort_by(f64::total_cmp);
    let channel_count = absolute.len() as f64;
    Ok(GoldenMetrics {
        changed_pixels,
        max_absolute_error,
        mae: sum_abs / channel_count,
        rmse: (sum_sq / channel_count).sqrt(),
        p95_absolute_error: percentile(&absolute, 0.95)?,
        p99_absolute_error: percentile(&absolute, 0.99)?,
        ssim: ssim_8x8(reference, actual)?,
        delta_e_p95: percentile(&delta_e, 0.95)?,
        delta_e_max: *delta_e.last().context("DeltaE sample set is empty")?,
    })
}

fn golden_failures(metrics: &GoldenMetrics, thresholds: GoldenThresholds) -> Vec<String> {
    let mut failures = Vec::new();
    if metrics.max_absolute_error > thresholds.max_absolute_error {
        failures.push(format!(
            "max absolute error {} exceeds {}",
            metrics.max_absolute_error, thresholds.max_absolute_error
        ));
    }
    if metrics.rmse > thresholds.max_rmse {
        failures.push(format!(
            "RMSE {:.6} exceeds {:.6}",
            metrics.rmse, thresholds.max_rmse
        ));
    }
    if metrics.ssim < thresholds.min_ssim {
        failures.push(format!(
            "SSIM {:.9} is below {:.9}",
            metrics.ssim, thresholds.min_ssim
        ));
    }
    if metrics.delta_e_p95 > thresholds.max_delta_e_p95 {
        failures.push(format!(
            "DeltaE2000 p95 {:.6} exceeds {:.6}",
            metrics.delta_e_p95, thresholds.max_delta_e_p95
        ));
    }
    failures
}

fn evaluate_assertions(
    suite: &VisualSuite,
    frames: &BTreeMap<String, LoadedFrame>,
) -> Result<Vec<AssertionResult>> {
    let mut results = Vec::new();
    for assertion in &suite.assertions {
        let (actual_name, reference_name) = assertion.pair();
        let actual = &frames
            .get(actual_name)
            .with_context(|| format!("assertion case is missing: {actual_name}"))?
            .image;
        let reference = &frames
            .get(reference_name)
            .with_context(|| format!("assertion case is missing: {reference_name}"))?
            .image;
        ensure_same_dimensions(actual, reference)?;
        let (kind, score, min, max, exact_max) = match assertion {
            VisualAssertion::Exact {
                region,
                roi,
                max_absolute_error,
                ..
            } => (
                "exact",
                region_max_absolute(actual, reference, *region, *roi)?,
                None,
                None,
                Some(f64::from(*max_absolute_error)),
            ),
            VisualAssertion::MeanLumaDelta {
                region,
                roi,
                min,
                max,
                ..
            } => (
                "mean-luma-delta",
                region_mean_luma(actual, *region, *roi)?
                    - region_mean_luma(reference, *region, *roi)?,
                *min,
                *max,
                None,
            ),
            VisualAssertion::LumaStddevDelta {
                region,
                roi,
                min,
                max,
                ..
            } => (
                "luma-stddev-delta",
                region_luma_stddev(actual, *region, *roi)?
                    - region_luma_stddev(reference, *region, *roi)?,
                *min,
                *max,
                None,
            ),
            VisualAssertion::LumaBinDelta {
                region,
                roi,
                luma_min,
                luma_max,
                min,
                max,
                ..
            } => (
                "luma-bin-delta",
                luma_bin_delta(actual, reference, *region, *roi, *luma_min, *luma_max)?,
                *min,
                *max,
                None,
            ),
            VisualAssertion::LinearChromaticityP95 {
                region,
                roi,
                min,
                max,
                ..
            } => (
                "linear-chromaticity-p95",
                linear_chromaticity_p95(actual, reference, *region, *roi)?,
                *min,
                *max,
                None,
            ),
            VisualAssertion::LaplacianEnergyRatio {
                region,
                roi,
                min,
                max,
                ..
            } => {
                let reference_energy = laplacian_energy(reference, *region, *roi)?;
                if reference_energy < LAPLACIAN_REFERENCE_EPSILON {
                    bail!(
                        "assertion {} reference Laplacian energy {:.12} is below epsilon {:.12}",
                        assertion.id(),
                        reference_energy,
                        LAPLACIAN_REFERENCE_EPSILON
                    );
                }
                (
                    "laplacian-energy-ratio",
                    laplacian_energy(actual, *region, *roi)? / reference_energy,
                    *min,
                    *max,
                    None,
                )
            }
            VisualAssertion::VisibleRmse {
                region,
                roi,
                min,
                max,
                ..
            } => (
                "visible-rmse",
                region_rmse(actual, reference, *region, *roi)?,
                *min,
                *max,
                None,
            ),
        };
        if !score.is_finite() {
            bail!("assertion {} produced a non-finite score", assertion.id());
        }
        let mut failures = Vec::new();
        if let Some(limit) = exact_max {
            if score > limit {
                failures.push(format!("score {score:.9} exceeds {limit:.9}"));
            }
        } else {
            if min.is_some_and(|limit| score < limit) {
                failures.push(format!("score {score:.9} is below {:.9}", min.unwrap()));
            }
            if max.is_some_and(|limit| score > limit) {
                failures.push(format!("score {score:.9} exceeds {:.9}", max.unwrap()));
            }
        }
        results.push(AssertionResult {
            id: assertion.id().to_owned(),
            kind: kind.to_owned(),
            passed: failures.is_empty(),
            score,
            threshold_min: min,
            threshold_max: exact_max.or(max),
            failures,
        });
    }
    Ok(results)
}

fn write_failed_exact_assertion_artifacts(
    suite: &VisualSuite,
    frames: &BTreeMap<String, LoadedFrame>,
    results: &[AssertionResult],
    report_dir: &Path,
) -> Result<()> {
    let failed = results
        .iter()
        .filter(|result| !result.passed && result.kind == "exact")
        .map(|result| result.id.as_str())
        .collect::<BTreeSet<_>>();
    for assertion in &suite.assertions {
        let VisualAssertion::Exact {
            id,
            actual,
            reference,
            ..
        } = assertion
        else {
            continue;
        };
        if !failed.contains(id.as_str()) {
            continue;
        }
        let actual = &frames
            .get(actual)
            .with_context(|| format!("missing exact assertion actual frame {actual}"))?
            .image;
        let reference = &frames
            .get(reference)
            .with_context(|| format!("missing exact assertion reference frame {reference}"))?
            .image;
        write_failure_artifacts(report_dir, id, reference, actual)?;
    }
    Ok(())
}

fn compatibility_coverage_is_zero(x: u32, y: u32, width: u32, height: u32) -> bool {
    let x_start = x.saturating_sub(1);
    let y_start = y.saturating_sub(1);
    let x_end = (x + 1).min(width - 1);
    let y_end = (y + 1).min(height - 1);
    (y_start..=y_end).all(|sample_y| {
        (x_start..=x_end).all(|sample_x| ellipse_mask_value(sample_x, sample_y, width, height) == 0)
    })
}

fn selected_indices(
    image: &RgbImage,
    region: VisualRegion,
    roi: Option<[f64; 4]>,
) -> Result<Vec<usize>> {
    let (width, height) = image.dimensions();
    let mut indices = Vec::new();
    for y in 0..height {
        for x in 0..width {
            let center_x = (f64::from(x) + 0.5) / f64::from(width);
            let center_y = (f64::from(y) + 0.5) / f64::from(height);
            let in_roi = roi.is_none_or(|[rx, ry, rw, rh]| {
                center_x >= rx && center_x < rx + rw && center_y >= ry && center_y < ry + rh
            });
            let coverage = ellipse_mask_value(x, y, width, height);
            let in_region = match region {
                VisualRegion::Full => true,
                VisualRegion::InsideLocalMask => coverage != 0,
                VisualRegion::OutsideLocalMask => {
                    compatibility_coverage_is_zero(x, y, width, height)
                }
            };
            if in_roi && in_region {
                indices.push((y * width + x) as usize);
            }
        }
    }
    if indices.is_empty() {
        bail!("visual assertion selected an empty region");
    }
    Ok(indices)
}

pub fn ellipse_mask_value(x: u32, y: u32, width: u32, height: u32) -> u8 {
    let u = x as f32 / width.max(1) as f32;
    let v = y as f32 / height.max(1) as f32;
    let dx = (u - 0.49) / 0.25;
    let dy = (v - 0.52) / 0.48;
    let distance = (dx * dx + dy * dy).sqrt();
    let value = ((1.08 - distance) / 0.16).clamp(0.0, 1.0);
    (value * 255.0).round() as u8
}

fn pixel_luma(pixel: Rgb<u8>) -> f64 {
    (f64::from(pixel[0]) * 0.2126 + f64::from(pixel[1]) * 0.7152 + f64::from(pixel[2]) * 0.0722)
        / 255.0
}

fn raw_pixel(raw: &[u8], index: usize) -> Rgb<u8> {
    Rgb([raw[index * 3], raw[index * 3 + 1], raw[index * 3 + 2]])
}

fn region_mean_luma(image: &RgbImage, region: VisualRegion, roi: Option<[f64; 4]>) -> Result<f64> {
    let indices = selected_indices(image, region, roi)?;
    let raw = image.as_raw();
    Ok(indices
        .iter()
        .map(|index| pixel_luma(raw_pixel(raw, *index)))
        .sum::<f64>()
        / indices.len() as f64)
}

fn region_luma_stddev(
    image: &RgbImage,
    region: VisualRegion,
    roi: Option<[f64; 4]>,
) -> Result<f64> {
    let indices = selected_indices(image, region, roi)?;
    let raw = image.as_raw();
    let values = indices
        .iter()
        .map(|index| pixel_luma(raw_pixel(raw, *index)))
        .collect::<Vec<_>>();
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    Ok((values
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f64>()
        / values.len() as f64)
        .sqrt())
}

fn region_max_absolute(
    actual: &RgbImage,
    reference: &RgbImage,
    region: VisualRegion,
    roi: Option<[f64; 4]>,
) -> Result<f64> {
    let indices = selected_indices(actual, region, roi)?;
    let actual_raw = actual.as_raw();
    let reference_raw = reference.as_raw();
    let mut maximum = 0u8;
    for index in indices {
        for channel in 0..3 {
            maximum = maximum
                .max(actual_raw[index * 3 + channel].abs_diff(reference_raw[index * 3 + channel]));
        }
    }
    Ok(f64::from(maximum))
}

fn region_rmse(
    actual: &RgbImage,
    reference: &RgbImage,
    region: VisualRegion,
    roi: Option<[f64; 4]>,
) -> Result<f64> {
    let indices = selected_indices(actual, region, roi)?;
    let actual_raw = actual.as_raw();
    let reference_raw = reference.as_raw();
    let mut sum = 0.0;
    let count = indices.len() * 3;
    for index in indices {
        for channel in 0..3 {
            let difference = f64::from(actual_raw[index * 3 + channel])
                - f64::from(reference_raw[index * 3 + channel]);
            sum += difference * difference;
        }
    }
    Ok((sum / count as f64).sqrt())
}

fn luma_bin_delta(
    actual: &RgbImage,
    reference: &RgbImage,
    region: VisualRegion,
    roi: Option<[f64; 4]>,
    luma_min: f64,
    luma_max: f64,
) -> Result<f64> {
    let indices = selected_indices(actual, region, roi)?;
    let actual_pixels = actual.as_raw();
    let reference_pixels = reference.as_raw();
    let mut sum = 0.0;
    let mut count = 0usize;
    for index in indices {
        let reference_pixel = Rgb([
            reference_pixels[index * 3],
            reference_pixels[index * 3 + 1],
            reference_pixels[index * 3 + 2],
        ]);
        let reference_luma = pixel_luma(reference_pixel);
        let reference_in_bin = if luma_max == 1.0 {
            reference_luma >= luma_min && reference_luma <= luma_max
        } else {
            reference_luma >= luma_min && reference_luma < luma_max
        };
        if reference_in_bin {
            let actual_pixel = Rgb([
                actual_pixels[index * 3],
                actual_pixels[index * 3 + 1],
                actual_pixels[index * 3 + 2],
            ]);
            sum += pixel_luma(actual_pixel) - reference_luma;
            count += 1;
        }
    }
    if count == 0 {
        bail!("luma-bin assertion selected no pixels");
    }
    Ok(sum / count as f64)
}

fn linear_chromaticity_p95(
    actual: &RgbImage,
    reference: &RgbImage,
    region: VisualRegion,
    roi: Option<[f64; 4]>,
) -> Result<f64> {
    let indices = selected_indices(actual, region, roi)?;
    let actual_raw = actual.as_raw();
    let reference_raw = reference.as_raw();
    let mut differences = Vec::new();
    for index in indices {
        let a = [
            srgb8_to_linear(actual_raw[index * 3]),
            srgb8_to_linear(actual_raw[index * 3 + 1]),
            srgb8_to_linear(actual_raw[index * 3 + 2]),
        ];
        let b = [
            srgb8_to_linear(reference_raw[index * 3]),
            srgb8_to_linear(reference_raw[index * 3 + 1]),
            srgb8_to_linear(reference_raw[index * 3 + 2]),
        ];
        let a_sum = a.iter().sum::<f64>();
        let b_sum = b.iter().sum::<f64>();
        // Normalized chromaticity is unstable at quantized black. A linear RGB
        // sum of 0.003 retains the scene content while excluding that singularity.
        if a_sum > 0.003 && b_sum > 0.003 {
            differences.push(
                (0..3)
                    .map(|channel| (a[channel] / a_sum - b[channel] / b_sum).abs())
                    .fold(0.0f64, f64::max),
            );
        }
    }
    if differences.is_empty() {
        bail!("chromaticity assertion selected no finite non-black pixels");
    }
    differences.sort_by(f64::total_cmp);
    percentile(&differences, 0.95)
}

fn laplacian_energy(image: &RgbImage, region: VisualRegion, roi: Option<[f64; 4]>) -> Result<f64> {
    let (width, height) = image.dimensions();
    if width < 3 || height < 3 {
        bail!("image is too small for Laplacian energy");
    }
    let selected = selected_indices(image, region, roi)?
        .into_iter()
        .collect::<BTreeSet<_>>();
    let mut sum = 0.0;
    let mut count = 0usize;
    for y in 1..height - 1 {
        for x in 1..width - 1 {
            let index = (y * width + x) as usize;
            if !selected.contains(&index) {
                continue;
            }
            let center = pixel_luma(*image.get_pixel(x, y));
            let laplacian = 4.0 * center
                - pixel_luma(*image.get_pixel(x - 1, y))
                - pixel_luma(*image.get_pixel(x + 1, y))
                - pixel_luma(*image.get_pixel(x, y - 1))
                - pixel_luma(*image.get_pixel(x, y + 1));
            sum += laplacian * laplacian;
            count += 1;
        }
    }
    if count == 0 {
        bail!("Laplacian assertion selected no interior pixels");
    }
    Ok(sum / count as f64)
}

pub fn ssim_8x8(reference: &RgbImage, actual: &RgbImage) -> Result<f64> {
    ensure_same_dimensions(reference, actual)?;
    let (width, height) = reference.dimensions();
    if width == 0 || height == 0 {
        bail!("SSIM image is empty");
    }
    const C1: f64 = 6.5025; // (0.01 * 255)^2
    const C2: f64 = 58.5225; // (0.03 * 255)^2
    let mut weighted_sum = 0.0;
    let mut pixel_count = 0u64;
    for origin_y in (0..height).step_by(8) {
        for origin_x in (0..width).step_by(8) {
            let end_x = (origin_x + 8).min(width);
            let end_y = (origin_y + 8).min(height);
            let count = f64::from((end_x - origin_x) * (end_y - origin_y));
            let mut mean_a = 0.0;
            let mut mean_b = 0.0;
            for y in origin_y..end_y {
                for x in origin_x..end_x {
                    mean_a += pixel_luma_255(*reference.get_pixel(x, y));
                    mean_b += pixel_luma_255(*actual.get_pixel(x, y));
                }
            }
            mean_a /= count;
            mean_b /= count;
            let mut variance_a = 0.0;
            let mut variance_b = 0.0;
            let mut covariance = 0.0;
            for y in origin_y..end_y {
                for x in origin_x..end_x {
                    let a = pixel_luma_255(*reference.get_pixel(x, y)) - mean_a;
                    let b = pixel_luma_255(*actual.get_pixel(x, y)) - mean_b;
                    variance_a += a * a;
                    variance_b += b * b;
                    covariance += a * b;
                }
            }
            variance_a /= count;
            variance_b /= count;
            covariance /= count;
            let numerator = (2.0 * mean_a * mean_b + C1) * (2.0 * covariance + C2);
            let denominator =
                (mean_a * mean_a + mean_b * mean_b + C1) * (variance_a + variance_b + C2);
            let window_ssim = numerator / denominator;
            weighted_sum += window_ssim * count;
            pixel_count += count as u64;
        }
    }
    let value = weighted_sum / pixel_count as f64;
    if !value.is_finite() {
        bail!("SSIM produced a non-finite value");
    }
    Ok(value)
}

fn pixel_luma_255(pixel: Rgb<u8>) -> f64 {
    f64::from(pixel[0]) * 0.2126 + f64::from(pixel[1]) * 0.7152 + f64::from(pixel[2]) * 0.0722
}

/// Returns the nearest-rank percentile: sort ascending, select rank
/// `ceil(N * quantile)` using one-based ranks, and clamp rank zero to one.
fn percentile(sorted: &[f64], quantile: f64) -> Result<f64> {
    if sorted.is_empty() || !quantile.is_finite() || !(0.0..=1.0).contains(&quantile) {
        bail!("invalid percentile input");
    }
    let rank = ((sorted.len() as f64 * quantile).ceil() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 1);
    Ok(sorted[rank])
}

#[derive(Clone, Copy, Debug)]
pub struct Lab {
    pub l: f64,
    pub a: f64,
    pub b: f64,
}

fn srgb8_to_linear(value: u8) -> f64 {
    let value = f64::from(value) / 255.0;
    if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn rgb8_to_lab(pixel: Rgb<u8>) -> Lab {
    let r = srgb8_to_linear(pixel[0]);
    let g = srgb8_to_linear(pixel[1]);
    let b = srgb8_to_linear(pixel[2]);
    let x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375;
    let y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750;
    let z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041;
    fn lab_f(value: f64) -> f64 {
        let delta = 6.0 / 29.0;
        if value > delta * delta * delta {
            value.cbrt()
        } else {
            value / (3.0 * delta * delta) + 4.0 / 29.0
        }
    }
    let fx = lab_f(x / 0.95047);
    let fy = lab_f(y);
    let fz = lab_f(z / 1.08883);
    Lab {
        l: 116.0 * fy - 16.0,
        a: 500.0 * (fx - fy),
        b: 200.0 * (fy - fz),
    }
}

pub fn ciede2000(first: Lab, second: Lab) -> f64 {
    let c1 = (first.a * first.a + first.b * first.b).sqrt();
    let c2 = (second.a * second.a + second.b * second.b).sqrt();
    let mean_c = (c1 + c2) / 2.0;
    let mean_c7 = mean_c.powi(7);
    let g = 0.5 * (1.0 - (mean_c7 / (mean_c7 + 25.0f64.powi(7))).sqrt());
    let a1_prime = (1.0 + g) * first.a;
    let a2_prime = (1.0 + g) * second.a;
    let c1_prime = (a1_prime * a1_prime + first.b * first.b).sqrt();
    let c2_prime = (a2_prime * a2_prime + second.b * second.b).sqrt();
    let h1_prime = hue_degrees(first.b, a1_prime);
    let h2_prime = hue_degrees(second.b, a2_prime);
    let delta_l = second.l - first.l;
    let delta_c = c2_prime - c1_prime;
    let delta_h_angle = if c1_prime * c2_prime == 0.0 {
        0.0
    } else if (h2_prime - h1_prime).abs() <= 180.0 {
        h2_prime - h1_prime
    } else if h2_prime <= h1_prime {
        h2_prime - h1_prime + 360.0
    } else {
        h2_prime - h1_prime - 360.0
    };
    let delta_h = 2.0 * (c1_prime * c2_prime).sqrt() * (delta_h_angle.to_radians() / 2.0).sin();
    let mean_l = (first.l + second.l) / 2.0;
    let mean_c_prime = (c1_prime + c2_prime) / 2.0;
    let mean_h = if c1_prime * c2_prime == 0.0 {
        h1_prime + h2_prime
    } else if (h1_prime - h2_prime).abs() <= 180.0 {
        (h1_prime + h2_prime) / 2.0
    } else if h1_prime + h2_prime < 360.0 {
        (h1_prime + h2_prime + 360.0) / 2.0
    } else {
        (h1_prime + h2_prime - 360.0) / 2.0
    };
    let t = 1.0 - 0.17 * (mean_h - 30.0).to_radians().cos()
        + 0.24 * (2.0 * mean_h).to_radians().cos()
        + 0.32 * (3.0 * mean_h + 6.0).to_radians().cos()
        - 0.20 * (4.0 * mean_h - 63.0).to_radians().cos();
    let delta_theta = 30.0 * (-((mean_h - 275.0) / 25.0).powi(2)).exp();
    let mean_c_prime7 = mean_c_prime.powi(7);
    let r_c = 2.0 * (mean_c_prime7 / (mean_c_prime7 + 25.0f64.powi(7))).sqrt();
    let s_l = 1.0 + 0.015 * (mean_l - 50.0).powi(2) / (20.0 + (mean_l - 50.0).powi(2)).sqrt();
    let s_c = 1.0 + 0.045 * mean_c_prime;
    let s_h = 1.0 + 0.015 * mean_c_prime * t;
    let r_t = -r_c * (2.0 * delta_theta).to_radians().sin();
    let l_term = delta_l / s_l;
    let c_term = delta_c / s_c;
    let h_term = delta_h / s_h;
    (l_term * l_term + c_term * c_term + h_term * h_term + r_t * c_term * h_term).sqrt()
}

fn hue_degrees(b: f64, a: f64) -> f64 {
    let angle = b.atan2(a).to_degrees();
    if angle < 0.0 {
        angle + 360.0
    } else {
        angle
    }
}

fn write_failure_artifacts(
    report_dir: &Path,
    case: &str,
    baseline: &RgbImage,
    actual: &RgbImage,
) -> Result<()> {
    let mut difference = RgbImage::new(actual.width(), actual.height());
    let mut heatmap = RgbImage::new(actual.width(), actual.height());
    for (index, (left, right)) in baseline.pixels().zip(actual.pixels()).enumerate() {
        let x = index as u32 % actual.width();
        let y = index as u32 / actual.width();
        difference.put_pixel(
            x,
            y,
            Rgb([
                left[0].abs_diff(right[0]),
                left[1].abs_diff(right[1]),
                left[2].abs_diff(right[2]),
            ]),
        );
        let delta = ciede2000(rgb8_to_lab(*left), rgb8_to_lab(*right));
        let scaled = (delta / 5.0).clamp(0.0, 1.0);
        heatmap.put_pixel(
            x,
            y,
            Rgb([
                (255.0 * scaled) as u8,
                (32.0 * scaled) as u8,
                (255.0 * scaled) as u8,
            ]),
        );
    }
    save_private_image(&difference, &report_dir.join(format!("{case}-diff.png")))?;
    save_private_image(&heatmap, &report_dir.join(format!("{case}-heatmap.png")))?;
    let max_width = 384u32;
    let thumb_width = actual.width().min(max_width);
    let thumb_height = ((actual.height() as f64 / actual.width() as f64) * f64::from(thumb_width))
        .round()
        .max(1.0) as u32;
    let baseline_thumb = imageops::resize(
        baseline,
        thumb_width,
        thumb_height,
        imageops::FilterType::Triangle,
    );
    let actual_thumb = imageops::resize(
        actual,
        thumb_width,
        thumb_height,
        imageops::FilterType::Triangle,
    );
    let heatmap_thumb = imageops::resize(
        &heatmap,
        thumb_width,
        thumb_height,
        imageops::FilterType::Triangle,
    );
    let mut triptych = RgbImage::new(thumb_width * 3, thumb_height);
    imageops::overlay(&mut triptych, &baseline_thumb, 0, 0);
    imageops::overlay(&mut triptych, &actual_thumb, i64::from(thumb_width), 0);
    imageops::overlay(&mut triptych, &heatmap_thumb, i64::from(thumb_width * 2), 0);
    save_private_image(&triptych, &report_dir.join(format!("{case}-triptych.png")))
}

fn save_private_image(image: &RgbImage, path: &Path) -> Result<()> {
    image
        .save(path)
        .with_context(|| format!("write private image {}", path.display()))?;
    set_private_file(path)
}

fn publish_report(report_dir: &Path, report: &VisualReport) -> Result<()> {
    atomic_write_json(&report_dir.join("report.json"), report)?;
    let mut summary = String::new();
    summary.push_str(&format!("# Visual regression: {}\n\n", report.suite));
    summary.push_str(&format!("- Backend: `{}`\n", report.backend));
    summary.push_str(&format!(
        "- Result: `{}`\n",
        if report.passed { "PASS" } else { "FAIL" }
    ));
    summary.push_str(&format!("- Golden cases: `{}`\n", report.golden.len()));
    summary.push_str(&format!(
        "- Relational assertions: `{}`\n",
        report.assertions.len()
    ));
    if !report.authority_drift.is_empty() {
        summary.push_str(&format!(
            "- Authority drift: `{}`\n",
            report.authority_drift.join(", ")
        ));
    }
    summary.push_str("\n## Failures\n\n");
    let mut failure_count = 0usize;
    for result in &report.golden {
        for failure in &result.failures {
            summary.push_str(&format!("- `{}`: {}\n", result.case, failure));
            failure_count += 1;
        }
    }
    for result in &report.assertions {
        for failure in &result.failures {
            summary.push_str(&format!("- `{}`: {}\n", result.id, failure));
            failure_count += 1;
        }
    }
    if failure_count == 0 {
        summary.push_str("- None.\n");
    }
    atomic_write(&report_dir.join("summary.md"), summary.as_bytes())
}

fn atomic_write_json<T: Serialize>(path: &Path, value: &T) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(value)?;
    atomic_write(path, &bytes)
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().context("atomic output has no parent")?;
    create_private_dir_all(parent)?;
    let file_name = path
        .file_name()
        .and_then(|value| value.to_str())
        .context("invalid output filename")?;
    let temporary = parent.join(format!(".{file_name}.{}.tmp", std::process::id()));
    if temporary.exists() {
        bail!("stale atomic output exists: {}", temporary.display());
    }
    fs::write(&temporary, bytes).with_context(|| format!("write {}", temporary.display()))?;
    set_private_file(&temporary)?;
    fs::rename(&temporary, path).with_context(|| format!("publish {}", path.display()))?;
    set_private_file(path)
}

fn create_private_dir_new(path: &Path) -> Result<()> {
    fs::create_dir(path).with_context(|| format!("create private directory {}", path.display()))?;
    set_private_dir(path)
}

fn create_private_dir_all(path: &Path) -> Result<()> {
    fs::create_dir_all(path)
        .with_context(|| format!("create private directory {}", path.display()))?;
    set_private_dir(path)
}

#[cfg(unix)]
fn set_private_dir(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))
        .with_context(|| format!("chmod 0700 {}", path.display()))
}

#[cfg(not(unix))]
fn set_private_dir(_path: &Path) -> Result<()> {
    Ok(())
}

#[cfg(unix)]
fn set_private_file(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))
        .with_context(|| format!("chmod 0600 {}", path.display()))
}

#[cfg(not(unix))]
fn set_private_file(_path: &Path) -> Result<()> {
    Ok(())
}

pub fn sha256_file(path: &Path) -> Result<String> {
    Ok(sha256_bytes(&fs::read(path).with_context(|| {
        format!("read {} for SHA-256", path.display())
    })?))
}

fn sha256_bytes(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_TEMP: AtomicU64 = AtomicU64::new(1);

    fn temporary_path(name: &str) -> PathBuf {
        let root = std::env::var_os("PM_BUILD_TMP")
            .map(PathBuf::from)
            .unwrap_or_else(std::env::temp_dir);
        std::fs::create_dir_all(&root).expect("create visual-test temp root");
        root.join(format!(
            "pixelmaster-visual-regression-{}-{}-{name}",
            std::process::id(),
            NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
        ))
    }

    fn test_authority() -> VisualAuthorityIdentity {
        VisualAuthorityIdentity {
            performance_schema_version: 6,
            harness_executable_sha256: "1".repeat(64),
            worker_sha256: "2".repeat(64),
            deterministic_aot_manifest_sha256: "3".repeat(64),
            target_request: "host-cuda".into(),
            schedule_revision: "schedule-v1".into(),
            source_manifest_sha256: "4".repeat(64),
            source_hashes: BTreeMap::from([("graph".into(), "5".repeat(64))]),
        }
    }

    fn test_case(id: &str) -> VisualCase {
        VisualCase {
            id: id.into(),
            params: AdjustParams::default(),
            curve: VisualCurve::Linear,
            local_mask: false,
            golden: true,
            thresholds: None,
        }
    }

    #[test]
    fn ciede2000_matches_all_sharma_reference_vectors() {
        let pairs = [
            ([50.0, 2.6772, -79.7751], [50.0, 0.0, -82.7485], 2.0425),
            ([50.0, 3.1571, -77.2803], [50.0, 0.0, -82.7485], 2.8615),
            ([50.0, 2.8361, -74.0200], [50.0, 0.0, -82.7485], 3.4412),
            ([50.0, -1.3802, -84.2814], [50.0, 0.0, -82.7485], 1.0000),
            ([50.0, -1.1848, -84.8006], [50.0, 0.0, -82.7485], 1.0000),
            ([50.0, -0.9009, -85.5211], [50.0, 0.0, -82.7485], 1.0000),
            ([50.0, 0.0, 0.0], [50.0, -1.0, 2.0], 2.3669),
            ([50.0, -1.0, 2.0], [50.0, 0.0, 0.0], 2.3669),
            ([50.0, 2.49, -0.001], [50.0, -2.49, 0.0009], 7.1792),
            ([50.0, 2.49, -0.001], [50.0, -2.49, 0.0010], 7.1792),
            ([50.0, 2.49, -0.001], [50.0, -2.49, 0.0011], 7.2195),
            ([50.0, 2.49, -0.001], [50.0, -2.49, 0.0012], 7.2195),
            ([50.0, -0.001, 2.49], [50.0, 0.0009, -2.49], 4.8045),
            ([50.0, -0.001, 2.49], [50.0, 0.0010, -2.49], 4.8045),
            ([50.0, -0.001, 2.49], [50.0, 0.0011, -2.49], 4.7461),
            ([50.0, -0.001, 2.49], [50.0, 0.0012, -2.49], 4.7461),
            ([50.0, 2.5, 0.0], [50.0, 0.0, -2.5], 4.3065),
            ([50.0, 2.5, 0.0], [73.0, 25.0, -18.0], 27.1492),
            ([50.0, 2.5, 0.0], [61.0, -5.0, 29.0], 22.8977),
            ([50.0, 2.5, 0.0], [56.0, -27.0, -3.0], 31.9030),
            ([50.0, 2.5, 0.0], [58.0, 24.0, 15.0], 19.4535),
            ([50.0, 2.5, 0.0], [50.0, 3.1736, 0.5854], 1.0000),
            ([50.0, 2.5, 0.0], [50.0, 3.2972, 0.0], 1.0000),
            ([50.0, 2.5, 0.0], [50.0, 1.8634, 0.5757], 1.0000),
            ([50.0, 2.5, 0.0], [50.0, 3.2592, 0.3350], 1.0000),
            (
                [60.2574, -34.0099, 36.2677],
                [60.4626, -34.1751, 39.4387],
                1.2644,
            ),
            (
                [63.0109, -31.0961, -5.8663],
                [62.8187, -29.7946, -4.0864],
                1.2630,
            ),
            (
                [61.2901, 3.7196, -5.3901],
                [61.4292, 2.2480, -4.9620],
                1.8731,
            ),
            (
                [35.0831, -44.1164, 3.7933],
                [35.0232, -40.0716, 1.5901],
                1.8645,
            ),
            (
                [22.7233, 20.0904, -46.6940],
                [23.0331, 14.9730, -42.5619],
                2.0373,
            ),
            (
                [36.4612, 47.8580, 18.3852],
                [36.2715, 50.5065, 21.2231],
                1.4146,
            ),
            (
                [90.8027, -2.0831, 1.4410],
                [91.1528, -1.6435, 0.0447],
                1.4441,
            ),
            (
                [90.9257, -0.5406, -0.9208],
                [88.6381, -0.8985, -0.7239],
                1.5381,
            ),
            (
                [6.7747, -0.2908, -2.4247],
                [5.8714, -0.0985, -2.2286],
                0.6377,
            ),
        ];
        for (index, (first, second, expected)) in pairs.into_iter().enumerate() {
            let first = Lab {
                l: first[0],
                a: first[1],
                b: first[2],
            };
            let second = Lab {
                l: second[0],
                a: second[1],
                b: second[2],
            };
            let actual = ciede2000(first, second);
            assert!(
                (actual - expected).abs() < 0.0001,
                "Sharma vector {}: expected {expected}, got {actual}",
                index + 1
            );
        }
    }

    #[test]
    fn identity_metrics_are_exact() {
        let image = RgbImage::from_fn(17, 11, |x, y| {
            Rgb([(x * 7) as u8, (y * 11) as u8, ((x + y) * 5) as u8])
        });
        let metrics = golden_metrics(&image, &image).unwrap();
        assert_eq!(metrics.changed_pixels, 0);
        assert_eq!(metrics.max_absolute_error, 0);
        assert_eq!(metrics.rmse, 0.0);
        assert!((metrics.ssim - 1.0).abs() < 1e-12);
        assert_eq!(metrics.delta_e_p95, 0.0);
    }

    #[test]
    fn ssim_partial_windows_are_weighted_by_pixel_count() {
        let reference = RgbImage::from_pixel(9, 8, Rgb([0, 0, 0]));
        let mut actual = reference.clone();
        for y in 0..8 {
            actual.put_pixel(8, y, Rgb([255, 255, 255]));
        }
        let reference_main = imageops::crop_imm(&reference, 0, 0, 8, 8).to_image();
        let actual_main = imageops::crop_imm(&actual, 0, 0, 8, 8).to_image();
        let reference_edge = imageops::crop_imm(&reference, 8, 0, 1, 8).to_image();
        let actual_edge = imageops::crop_imm(&actual, 8, 0, 1, 8).to_image();
        let expected = (ssim_8x8(&reference_main, &actual_main).unwrap() * 64.0
            + ssim_8x8(&reference_edge, &actual_edge).unwrap() * 8.0)
            / 72.0;
        assert!((ssim_8x8(&reference, &actual).unwrap() - expected).abs() < 1e-12);
    }

    #[test]
    fn strict_schema_rejects_unknown_fields_and_duplicate_cases() {
        let unknown = r#"
            schema_version = 1
            suite = "test-suite"
            input_sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            render_width = 16
            surprise = true
            [[cases]]
            id = "neutral"
        "#;
        assert!(toml::from_str::<VisualSuite>(unknown).is_err());

        let unknown_parameter = r#"
            schema_version = 1
            suite = "test-suite"
            input_sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
            render_width = 16
            [[cases]]
            id = "neutral"
            params = { typoBrightness = 1.0 }
        "#;
        assert!(validate_parameter_keys(unknown_parameter)
            .unwrap_err()
            .to_string()
            .contains("unknown visual adjustment parameter"));

        let duplicate = VisualSuite {
            schema_version: 1,
            suite: "test-suite".into(),
            input_sha256: "a".repeat(64),
            render_width: 16,
            golden: GoldenThresholds::default(),
            cases: vec![
                VisualCase {
                    id: "neutral".into(),
                    params: AdjustParams::default(),
                    curve: VisualCurve::Linear,
                    local_mask: false,
                    golden: true,
                    thresholds: None,
                },
                VisualCase {
                    id: "neutral".into(),
                    params: AdjustParams::default(),
                    curve: VisualCurve::Linear,
                    local_mask: false,
                    golden: true,
                    thresholds: None,
                },
            ],
            assertions: Vec::new(),
        };
        assert!(validate_suite(&duplicate)
            .unwrap_err()
            .to_string()
            .contains("duplicate"));
    }

    #[test]
    fn missing_assertion_case_and_empty_region_fail_closed() {
        let suite = VisualSuite {
            schema_version: 1,
            suite: "test-suite".into(),
            input_sha256: "a".repeat(64),
            render_width: 16,
            golden: GoldenThresholds::default(),
            cases: vec![VisualCase {
                id: "neutral".into(),
                params: AdjustParams::default(),
                curve: VisualCurve::Linear,
                local_mask: false,
                golden: true,
                thresholds: None,
            }],
            assertions: vec![VisualAssertion::VisibleRmse {
                id: "missing-pair".into(),
                actual: "missing".into(),
                reference: "neutral".into(),
                region: VisualRegion::Full,
                roi: None,
                min: Some(1.0),
                max: None,
            }],
        };
        assert!(validate_suite(&suite)
            .unwrap_err()
            .to_string()
            .contains("missing case"));
        let image = RgbImage::new(8, 8);
        assert!(
            selected_indices(&image, VisualRegion::Full, Some([0.0, 0.0, 0.0001, 0.0001])).is_err()
        );
    }

    #[test]
    fn replacement_requires_rebind_when_authority_changes() {
        assert!(validate_approval_replacement(true, false).is_err());
        assert!(validate_approval_replacement(false, true).is_err());
        validate_approval_replacement(false, false).unwrap();
        validate_approval_replacement(true, true).unwrap();

        let authority = VisualAuthorityIdentity {
            performance_schema_version: 6,
            harness_executable_sha256: "0".repeat(64),
            worker_sha256: "a".repeat(64),
            deterministic_aot_manifest_sha256: "b".repeat(64),
            target_request: "host".into(),
            schedule_revision: "schedule".into(),
            source_manifest_sha256: "c".repeat(64),
            source_hashes: BTreeMap::new(),
        };
        let manifest = VisualBaselineManifest {
            schema_version: 1,
            suite: "test-suite".into(),
            backend: "cpu".into(),
            input_sha256: "d".repeat(64),
            preset_manifest_sha256: "e".repeat(64),
            width: 16,
            height: 16,
            authority: authority.clone(),
            approval: VisualApproval {
                reason: "test".into(),
                approved_unix_seconds: 1,
            },
            frames: BTreeMap::new(),
        };
        let mut changed = manifest.clone();
        assert!(!baseline_rebind_required(&manifest, &changed));
        changed.authority.worker_sha256 = "f".repeat(64);
        assert!(baseline_rebind_required(&manifest, &changed));
    }

    #[test]
    fn nearest_rank_percentile_is_stable() {
        let values = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(percentile(&values, 0.0).unwrap(), 1.0);
        assert_eq!(percentile(&values, 0.5).unwrap(), 3.0);
        assert_eq!(percentile(&values, 0.8).unwrap(), 4.0);
        assert_eq!(percentile(&values, 0.81).unwrap(), 5.0);
        assert_eq!(percentile(&values, 1.0).unwrap(), 5.0);
    }

    #[test]
    fn luma_bin_includes_exact_white_at_closed_upper_endpoint() {
        let reference = RgbImage::from_pixel(1, 1, Rgb([255, 255, 255]));
        let actual = RgbImage::from_pixel(1, 1, Rgb([254, 254, 254]));
        assert!(luma_bin_delta(&actual, &reference, VisualRegion::Full, None, 0.9, 1.0).is_ok());
    }

    #[test]
    fn laplacian_ratio_rejects_flat_reference() {
        let image = RgbImage::from_pixel(8, 8, Rgb([64, 64, 64]));
        let frames = BTreeMap::from([
            (
                "actual".into(),
                LoadedFrame {
                    image: image.clone(),
                },
            ),
            ("reference".into(), LoadedFrame { image }),
        ]);
        let suite = VisualSuite {
            schema_version: 1,
            suite: "test-suite".into(),
            input_sha256: "a".repeat(64),
            render_width: 8,
            golden: GoldenThresholds::default(),
            cases: vec![test_case("actual"), test_case("reference")],
            assertions: vec![VisualAssertion::LaplacianEnergyRatio {
                id: "flat-detail".into(),
                actual: "actual".into(),
                reference: "reference".into(),
                region: VisualRegion::Full,
                roi: None,
                min: Some(1.0),
                max: None,
            }],
        };
        assert!(evaluate_assertions(&suite, &frames)
            .unwrap_err()
            .to_string()
            .contains("below epsilon"));
    }

    #[test]
    fn frame_paths_and_content_hashes_fail_closed() {
        for invalid in ["/tmp/00-neutral.png", "../00-neutral.png", "00-other.png"] {
            assert!(
                validate_render_filename("neutral", invalid).is_err(),
                "{invalid}"
            );
        }
        validate_render_filename("neutral", "00-neutral.png").unwrap();
        for invalid in ["/tmp/neutral.png", "../neutral.png", "other.png"] {
            assert!(
                validate_baseline_filename("neutral", invalid).is_err(),
                "{invalid}"
            );
        }

        let root = temporary_path("swapped-frames");
        fs::create_dir(&root).unwrap();
        let first = root.join("00-first.png");
        let second = root.join("01-second.png");
        RgbImage::from_pixel(2, 2, Rgb([1, 2, 3]))
            .save(&first)
            .unwrap();
        RgbImage::from_pixel(2, 2, Rgb([4, 5, 6]))
            .save(&second)
            .unwrap();
        let first_entry = VisualRenderFrame {
            file: "00-first.png".into(),
            sha256: sha256_file(&first).unwrap(),
        };
        let first_bytes = fs::read(&first).unwrap();
        let second_bytes = fs::read(&second).unwrap();
        fs::write(&first, second_bytes).unwrap();
        fs::write(&second, first_bytes).unwrap();
        assert!(validate_render_frame(&root, "first", &first_entry)
            .unwrap_err()
            .to_string()
            .contains("hash mismatch"));

        let disguised = root.join("02-disguised.png");
        image::DynamicImage::ImageRgb8(RgbImage::from_pixel(2, 2, Rgb([7, 8, 9])))
            .save_with_format(&disguised, image::ImageFormat::Jpeg)
            .unwrap();
        let disguised_sha256 = sha256_file(&disguised).unwrap();
        assert!(
            load_rgb_bound(&disguised, &disguised_sha256, "rendered visual frame")
                .unwrap_err()
                .to_string()
                .contains("lossless PNG bytes")
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn baseline_root_symlink_is_rejected() {
        use std::os::unix::fs::symlink;

        let target = temporary_path("baseline-target");
        let link = temporary_path("baseline-link");
        fs::create_dir(&target).unwrap();
        symlink(&target, &link).unwrap();
        assert!(
            validate_directory_if_exists(&link, "approved baseline directory")
                .unwrap_err()
                .to_string()
                .contains("real directory")
        );
        fs::remove_file(link).unwrap();
        fs::remove_dir(target).unwrap();
    }

    #[test]
    fn baseline_paths_hashes_and_unknown_fields_fail_closed() {
        let root = temporary_path("baseline-validation");
        fs::create_dir(&root).unwrap();
        let frame_path = root.join("neutral.png");
        fs::write(&frame_path, b"approved-frame").unwrap();
        let mut manifest = VisualBaselineManifest {
            schema_version: VISUAL_BASELINE_SCHEMA_VERSION,
            suite: "test-suite".into(),
            backend: "cuda".into(),
            input_sha256: "a".repeat(64),
            preset_manifest_sha256: "b".repeat(64),
            width: 2,
            height: 2,
            authority: test_authority(),
            approval: VisualApproval {
                reason: "approved".into(),
                approved_unix_seconds: 1,
            },
            frames: BTreeMap::from([(
                "neutral".into(),
                BaselineFrame {
                    file: "neutral.png".into(),
                    sha256: sha256_file(&frame_path).unwrap(),
                },
            )]),
        };
        atomic_write_json(&root.join("baseline-manifest.json"), &manifest).unwrap();
        load_baseline_manifest(&root).unwrap();

        manifest.frames.get_mut("neutral").unwrap().file = "../neutral.png".into();
        atomic_write_json(&root.join("baseline-manifest.json"), &manifest).unwrap();
        assert!(load_baseline_manifest(&root).is_err());
        manifest.frames.get_mut("neutral").unwrap().file = "neutral.png".into();
        manifest.frames.get_mut("neutral").unwrap().sha256 = "f".repeat(64);
        atomic_write_json(&root.join("baseline-manifest.json"), &manifest).unwrap();
        assert!(load_baseline_manifest(&root)
            .unwrap_err()
            .to_string()
            .contains("hash mismatch"));

        let mut session_value = serde_json::to_value(VisualRenderSession {
            schema_version: VISUAL_SESSION_SCHEMA_VERSION,
            suite: "test-suite".into(),
            backend: "cuda".into(),
            input_sha256: "a".repeat(64),
            preset_manifest_sha256: "b".repeat(64),
            width: 2,
            height: 2,
            performance_report_sha256: "c".repeat(64),
            authority: test_authority(),
            frames: BTreeMap::new(),
        })
        .unwrap();
        session_value
            .as_object_mut()
            .unwrap()
            .insert("unknown".into(), true.into());
        assert!(serde_json::from_value::<VisualRenderSession>(session_value).is_err());

        let mut baseline_value = serde_json::to_value(&manifest).unwrap();
        baseline_value
            .as_object_mut()
            .unwrap()
            .insert("unknown".into(), true.into());
        assert!(serde_json::from_value::<VisualBaselineManifest>(baseline_value).is_err());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn authority_drift_is_nonfatal_and_field_complete() {
        let baseline = test_authority();
        let mut current = baseline.clone();
        current.performance_schema_version += 1;
        current.harness_executable_sha256 = "6".repeat(64);
        current.worker_sha256 = "7".repeat(64);
        current.deterministic_aot_manifest_sha256 = "8".repeat(64);
        current.target_request = "host".into();
        current.schedule_revision = "schedule-v2".into();
        current.source_manifest_sha256 = "9".repeat(64);
        current.source_hashes.insert("graph".into(), "a".repeat(64));
        assert_eq!(
            authority_drift(&baseline, &current),
            vec![
                "performance-schema-version",
                "harness-executable-sha256",
                "worker-sha256",
                "aot-manifest-sha256",
                "target-request",
                "schedule-revision",
                "source-manifest-sha256",
                "source-hashes"
            ]
        );
    }

    #[test]
    fn u8x1_local_mask_rejects_unsupported_semantics() {
        let mut case = test_case("local");
        case.local_mask = true;
        case.params.lt_mask = 1.0;
        case.params.lt_semantic = 1.0;
        let suite = VisualSuite {
            schema_version: 1,
            suite: "test-suite".into(),
            input_sha256: "a".repeat(64),
            render_width: 16,
            golden: GoldenThresholds::default(),
            cases: vec![case],
            assertions: Vec::new(),
        };
        assert!(validate_suite(&suite)
            .unwrap_err()
            .to_string()
            .contains("ltSemantic 0 or 2"));
    }

    #[test]
    fn failing_assertion_refuses_approval_without_baseline_writes() {
        let root = temporary_path("approval-refusal");
        let actual_dir = root.join("actual");
        let report_dir = root.join("report");
        let baseline_dir = root.join("baseline");
        fs::create_dir_all(&actual_dir).unwrap();
        let suite_path = root.join("suite.toml");
        fs::write(
            &suite_path,
            r#"schema_version = 1
suite = "test-suite"
input_sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
render_width = 2
[[cases]]
id = "neutral"
[[cases]]
id = "changed"
golden = false
[[assertions]]
kind = "exact"
id = "must-reset"
actual = "changed"
reference = "neutral"
max_absolute_error = 0
"#,
        )
        .unwrap();
        let loaded = load_visual_suite(&suite_path).unwrap();
        let neutral_path = actual_dir.join("00-neutral.png");
        let changed_path = actual_dir.join("01-changed.png");
        RgbImage::from_pixel(2, 2, Rgb([10, 10, 10]))
            .save(&neutral_path)
            .unwrap();
        RgbImage::from_pixel(2, 2, Rgb([11, 10, 10]))
            .save(&changed_path)
            .unwrap();
        let authority = test_authority();
        let performance = serde_json::json!({
            "schema_version": authority.performance_schema_version,
            "harness": { "measured_process_executable_sha256": authority.harness_executable_sha256 },
            "worker": { "sha256": authority.worker_sha256 },
            "aot": {
                "deterministic_manifest_sha256": authority.deterministic_aot_manifest_sha256,
                "target_request": authority.target_request,
                "schedule_revision": authority.schedule_revision
            },
            "source": {
                "input_sha256": loaded.suite.input_sha256,
                "aot_source_manifest_sha256": authority.source_manifest_sha256,
                "hashes": authority.source_hashes
            },
            "measurement": { "width": 2, "height": 2, "gate_passed": true }
        });
        let performance_bytes = serde_json::to_vec_pretty(&performance).unwrap();
        fs::write(
            actual_dir.join("performance-report.json"),
            &performance_bytes,
        )
        .unwrap();
        let session = VisualRenderSession {
            schema_version: VISUAL_SESSION_SCHEMA_VERSION,
            suite: "test-suite".into(),
            backend: "cuda".into(),
            input_sha256: "a".repeat(64),
            preset_manifest_sha256: loaded.sha256,
            width: 2,
            height: 2,
            performance_report_sha256: sha256_bytes(&performance_bytes),
            authority,
            frames: BTreeMap::from([
                (
                    "neutral".into(),
                    VisualRenderFrame {
                        file: "00-neutral.png".into(),
                        sha256: sha256_file(&neutral_path).unwrap(),
                    },
                ),
                (
                    "changed".into(),
                    VisualRenderFrame {
                        file: "01-changed.png".into(),
                        sha256: sha256_file(&changed_path).unwrap(),
                    },
                ),
            ]),
        };
        atomic_write_json(&actual_dir.join("render-session.json"), &session).unwrap();
        let error = approve_visual_run(ApproveOptions {
            suite_path: &suite_path,
            actual_dir: &actual_dir,
            baseline_dir: &baseline_dir,
            report_dir: &report_dir,
            backend: "cuda",
            reason: "must not publish",
            replace: false,
            rebind: false,
        })
        .unwrap_err();
        assert!(error.to_string().contains("report_dir="));
        assert!(!baseline_dir.exists());
        assert!(report_dir.join("must-reset-diff.png").is_file());
        assert!(report_dir.join("must-reset-heatmap.png").is_file());
        assert!(report_dir.join("must-reset-triptych.png").is_file());
        let report: serde_json::Value =
            serde_json::from_slice(&fs::read(report_dir.join("report.json")).unwrap()).unwrap();
        assert_eq!(report["assertions"][0]["threshold_max"], 0.0);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn baseline_binding_mismatch_fails_closed() {
        let suite = VisualSuite {
            schema_version: 1,
            suite: "test-suite".into(),
            input_sha256: "a".repeat(64),
            render_width: 2,
            golden: GoldenThresholds::default(),
            cases: vec![test_case("neutral")],
            assertions: Vec::new(),
        };
        let loaded = LoadedVisualSuite {
            suite,
            sha256: "b".repeat(64),
        };
        let session = VisualRenderSession {
            schema_version: VISUAL_SESSION_SCHEMA_VERSION,
            suite: "test-suite".into(),
            backend: "cuda".into(),
            input_sha256: "a".repeat(64),
            preset_manifest_sha256: "b".repeat(64),
            width: 2,
            height: 2,
            performance_report_sha256: "c".repeat(64),
            authority: test_authority(),
            frames: BTreeMap::from([(
                "neutral".into(),
                VisualRenderFrame {
                    file: "00-neutral.png".into(),
                    sha256: "d".repeat(64),
                },
            )]),
        };
        let baseline = VisualBaselineManifest {
            schema_version: VISUAL_BASELINE_SCHEMA_VERSION,
            suite: "wrong-suite".into(),
            backend: "cuda".into(),
            input_sha256: "a".repeat(64),
            preset_manifest_sha256: "b".repeat(64),
            width: 2,
            height: 2,
            authority: test_authority(),
            approval: VisualApproval {
                reason: "approved".into(),
                approved_unix_seconds: 1,
            },
            frames: BTreeMap::from([(
                "neutral".into(),
                BaselineFrame {
                    file: "neutral.png".into(),
                    sha256: "d".repeat(64),
                },
            )]),
        };
        assert!(
            validate_baseline_binding(&loaded, &session, &baseline, "cuda")
                .unwrap_err()
                .to_string()
                .contains("binding")
        );
    }

    #[test]
    fn checked_in_tone_suite_is_valid() {
        let path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/visual/tone-core-v1.toml");
        let suite = load_visual_suite(&path).unwrap();
        assert_eq!(suite.suite.cases.len(), 18);
        assert_eq!(suite.suite.assertions.len(), 25);
    }

    #[test]
    #[cfg(unix)]
    fn atomic_output_is_private() {
        use std::os::unix::fs::PermissionsExt;
        let root = temporary_path("atomic");
        fs::create_dir(&root).unwrap();
        atomic_write(&root.join("result.json"), b"{}").unwrap();
        assert_eq!(
            fs::metadata(&root).unwrap().permissions().mode() & 0o777,
            0o700
        );
        assert_eq!(
            fs::metadata(root.join("result.json"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
        fs::remove_dir_all(root).unwrap();
    }
}
