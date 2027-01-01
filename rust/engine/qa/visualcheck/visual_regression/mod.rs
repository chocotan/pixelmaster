use anyhow::{bail, Context, Result};
use image::{imageops, Rgb, RgbImage};
use pm_engine::{render_params::validate_finite_params, AdjustParams};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub const VISUAL_SUITE_SCHEMA_VERSION: u32 = 1;
pub const VISUAL_SESSION_SCHEMA_VERSION: u32 = 3;
pub const VISUAL_BASELINE_SCHEMA_VERSION: u32 = 3;
pub const VISUAL_REPORT_SCHEMA_VERSION: u32 = 3;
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
    Ok(validate_finite_params(params).is_ok())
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
    renderer: PerformanceRenderer,
    pipeline: PerformancePipeline,
    source: PerformanceSource,
    measurement: PerformanceMeasurement,
}

#[derive(Clone, Debug, Deserialize)]
struct PerformanceHarness {
    measured_process_executable_sha256: String,
}

#[derive(Clone, Debug, Deserialize)]
struct PerformanceRenderer {
    sha256: String,
}

#[derive(Clone, Debug, Deserialize)]
struct PerformancePipeline {
    deterministic_manifest_sha256: String,
    target_request: String,
    schedule_revision: String,
}

#[derive(Clone, Debug, Deserialize)]
struct PerformanceSource {
    input_sha256: String,
    source_manifest_sha256: String,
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
    pub renderer_sha256: String,
    pub pipeline_manifest_sha256: String,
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
    validate_sha256("renderer sha256", &authority.renderer_sha256)?;
    validate_sha256(
        "pipeline manifest sha256",
        &authority.pipeline_manifest_sha256,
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
        serde_json::from_slice(&performance_bytes).context("parse render performance report")?;
    if performance.measurement.gate_passed == Some(false) {
        bail!("render performance report did not pass its gate");
    }
    if performance.source.input_sha256 != loaded.suite.input_sha256 {
        bail!("render input SHA-256 does not match visual suite");
    }
    if performance.measurement.width != loaded.suite.render_width {
        bail!("render width does not match visual suite");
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
        renderer_sha256: performance.renderer.sha256.clone(),
        pipeline_manifest_sha256: performance.pipeline.deterministic_manifest_sha256.clone(),
        target_request: performance.pipeline.target_request.clone(),
        schedule_revision: performance.pipeline.schedule_revision.clone(),
        source_manifest_sha256: performance.source.source_manifest_sha256.clone(),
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
        .context("parse bound render performance report")?;
    if session.input_sha256 != performance.source.input_sha256
        || session.width != performance.measurement.width
        || session.height != performance.measurement.height
        || session.authority != authority_from_performance(&performance)
    {
        bail!("render-session provenance fields do not match bound performance report");
    }
    Ok(session)
}


mod compare;
mod metrics;
pub use compare::*;
pub use metrics::*;

#[cfg(test)]
mod tests;
