//! Model artifact manifest for static metadata and `modelctl` download integrity verification.

use std::{collections::BTreeMap, fs::File, path::Path};

use anyhow::{Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};

const MANIFEST_JSON: &str = include_str!("../../../config/model-manifest.json");

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelManifest {
    pub schema_version: u32,
    pub reviewed_at: String,
    pub models: Vec<ModelRecord>,
    /// Additional reviewed releases per stable analysis adapter. Not supplied by path overrides.
    #[serde(default)]
    pub analysis_versions: BTreeMap<String, Vec<ModelRecord>>,
    /// Release-only pins keyed by the exact preset, including shared-model aliases.
    #[serde(default)]
    pub retouch_releases: BTreeMap<String, RetouchRelease>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RetouchRelease {
    pub model: ModelRecord,
    pub report_filename: String,
    pub report: ModelArtifact,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelRecord {
    pub id: String,
    pub filename: String,
    pub task: String,
    pub required: bool,
    pub source: ModelSource,
    pub artifact: ModelArtifact,
    /// Required sibling files consumed by the adapter, e.g. alignment templates.
    /// ONNX Runtime receives only `artifact.external_data` as initializers.
    #[serde(default)]
    pub companions: BTreeMap<String, ModelArtifact>,
    pub compliance: ModelCompliance,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelSource {
    pub project: String,
    pub revision: String,
    pub url: String,
    pub upstream: String,
}

#[derive(Debug, Clone, Deserialize, serde::Serialize)]
pub struct ModelArtifact {
    pub bytes: u64,
    pub sha256: String,
    /// Sibling files keyed by the exact ONNX external initializer filename.
    #[serde(default, rename = "externalData")]
    pub external_data: BTreeMap<String, ModelArtifact>,
}

impl PartialEq for ModelArtifact {
    fn eq(&self, other: &Self) -> bool {
        self.bytes == other.bytes
            && self.sha256.eq_ignore_ascii_case(&other.sha256)
            && self.external_data == other.external_data
    }
}

impl Eq for ModelArtifact {}

impl ModelArtifact {
    pub(crate) fn matches_sha(&self, digest: &[u8; 32]) -> bool {
        let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
        self.sha256.eq_ignore_ascii_case(&hex)
    }

    fn placeholder(&self) -> bool {
        self.bytes == 0 && self.sha256.is_empty() && self.external_data.is_empty()
    }

    fn validate(&self, filename: &str) -> Result<()> {
        anyhow::ensure!(
            self.bytes > 0
                && self.sha256.len() == 64
                && self.sha256.bytes().all(|c| c.is_ascii_hexdigit())
                && self.sha256.bytes().any(|c| c != b'0'),
            "{filename} 缺少有效的非零大小或 SHA-256，不能校验占位产物"
        );
        for (name, data) in &self.external_data {
            data.validate_sibling(filename, name)?;
        }
        Ok(())
    }

    fn validate_sibling(&self, graph: &str, name: &str) -> Result<()> {
        anyhow::ensure!(
            Path::new(name).file_name().and_then(|s| s.to_str()) == Some(name)
                && !name.contains(['\\', ':', '\0'])
                && !name.eq_ignore_ascii_case(graph)
                && self.external_data.is_empty(),
            "{graph} 配套文件声明无效: {name}"
        );
        self.validate(name)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCompliance {
    pub code_license: String,
    pub model_license: String,
    pub training_data: String,
    pub training_data_license: String,
    pub commercial_use: String,
    pub redistribution: String,
    pub approval: String,
    pub evidence_urls: Vec<String>,
    pub notes: String,
}

pub fn manifest() -> Result<ModelManifest> {
    let manifest: ModelManifest =
        serde_json::from_str(MANIFEST_JSON).context("解析 config/model-manifest.json 失败")?;
    validate_manifest(&manifest)?;
    Ok(manifest)
}

pub use self::manifest as verification_manifest;

pub fn validate_manifest(manifest: &ModelManifest) -> Result<()> {
    anyhow::ensure!(manifest.schema_version == 1, "不支持的模型清单版本");
    anyhow::ensure!(!manifest.reviewed_at.is_empty(), "模型清单缺少 reviewedAt");

    let mut ids = std::collections::HashSet::new();
    let mut filenames = std::collections::HashSet::new();
    for model in &manifest.models {
        anyhow::ensure!(ids.insert(&model.id), "重复模型 id: {}", model.id);
        if model.artifact.placeholder() {
            anyhow::ensure!(
                !model.required
                    && model.companions.is_empty()
                    && model.compliance.approval == "development_only"
                    && model.compliance.commercial_use == "pending"
                    && model.compliance.redistribution == "pending",
                "{} 的占位产物只能用于待审核的可选开发记录",
                model.id
            );
        } else {
            model.validate_artifacts()?;
        }
        anyhow::ensure!(
            filenames.insert(&model.filename),
            "重复模型文件名: {}",
            model.filename
        );
        validate_provenance(model)?;
    }
    let defaults = crate::model_paths::cached_default()?;
    for (preset, release) in &manifest.retouch_releases {
        let entry = defaults.retouch_models.get(preset)
            .with_context(|| format!("精修预设未登记: {preset}"))?;
        release.validate(preset, entry)?;
    }
    for (id, versions) in &manifest.analysis_versions {
        let (kind, _, _) = crate::analysis_models::AnalysisModelKind::ADAPTERS.iter()
            .find(|(_, key, _)| *key == id.as_str())
            .with_context(|| format!("未登记的分析适配器: {id}"))?;
        let original = manifest.models.iter().find(|m| m.filename == kind.filename());
        let mut revisions = std::collections::HashSet::new();
        if let Some(model) = original {
            revisions.insert((&model.id, &model.source.revision));
        }
        for model in versions {
            anyhow::ensure!(revisions.insert((&model.id, &model.source.revision)),
                "{id}: 重复模型版本 {}", model.source.revision);
            anyhow::ensure!(model.required == original.is_some_and(|m| m.required)
                && !model.id.is_empty() && model.filename.ends_with(".onnx")
                && !manifest.models.iter().any(|m| m.filename != kind.filename()
                    && (m.filename == model.filename || m.id == model.id)),
                "{id}: 版本与原始契约冲突");
            ensure_not_retired(&model.filename)?;
            model.validate_artifacts()?;
            validate_provenance(model)?;
        }
    }
    Ok(())
}

fn validate_provenance(model: &ModelRecord) -> Result<()> {
    // Self-hosted exports are repository references, never invented download URLs.
    let local = match model.source.project.as_str() {
        "PixelMaster Retouch" => model.source.url == format!("repo:ml/exports/retouch/{}", model.filename),
        "PixelMaster FaceParsing-SegNeXt" => model.source.url == format!("repo:ml/exports/custom/{}", model.filename),
        "PixelMaster Hair Smooth" => {
            model.source.url == format!("repo:ml/exports/hair_smooth/{}", model.filename)
        }
        "PixelMaster Jawline" => {
            model.source.url == format!("repo:ml/exports/jawline_enhance/{}", model.filename)
        }
        "PixelMaster EyeBag" => {
            model.source.url == format!("repo:ml/exports/eye_bag/{}", model.filename)
        }
        "PixelMaster BodyParser Clean HD" => {
            model.source.url == format!("repo:ml/exports/body_parser_clean/{}", model.filename)
        }
        "PixelMaster FaceParsing-Lite-26" => {
            model.source.url == format!("repo:ml/exports/face_parsing_lite_26/{}", model.filename)
        }
        "PixelMaster SpatialColorMatchNet" => {
            model.source.url == format!("repo:ml/exports/ai_color_match/{}", model.filename)
        }
        _ => false,
    };
    anyhow::ensure!(
        (model.source.url.starts_with("https://") || local) && !model.source.revision.is_empty(),
        "{} 缺少已登记的来源或 revision",
        model.id
    );
    anyhow::ensure!(
        !model.compliance.code_license.is_empty()
            && !model.compliance.model_license.is_empty()
            && !model.compliance.training_data.is_empty()
            && !model.compliance.training_data_license.is_empty()
            && !model.compliance.evidence_urls.is_empty(),
        "{} 的许可证或训练数据证据不完整",
        model.id
    );
    anyhow::ensure!(
        matches!(model.compliance.approval.as_str(), "approved" | "development_only" | "blocked"),
        "{} 的 approval 状态无效",
        model.id
    );
    Ok(())
}

impl ModelRecord {
    /// Stable order for file verification and dependency identity. External
    /// initializers keep their previous order, followed by adapter resources.
    pub fn sibling_artifacts(&self) -> impl Iterator<Item = (&String, &ModelArtifact)> {
        self.artifact.external_data.iter().chain(&self.companions)
    }

    fn validate_artifacts(&self) -> Result<()> {
        self.artifact.validate(&self.filename)?;
        let mut names = std::collections::HashSet::new();
        for (name, _) in self.sibling_artifacts() {
            anyhow::ensure!(
                names.insert(name.to_ascii_lowercase()),
                "{} 配套文件名重复: {name}", self.filename
            );
        }
        for (name, resource) in &self.companions {
            resource.validate_sibling(&self.filename, name)?;
        }
        Ok(())
    }

    pub fn distributable(&self) -> bool {
        self.compliance.approval == "approved"
            && self.compliance.commercial_use == "allowed"
            && self.compliance.redistribution == "allowed"
            && ensure_not_retired(&self.filename).is_ok()
    }
}

impl RetouchRelease {
    pub fn validate(&self, preset: &str, entry: &crate::model_paths::RetouchModelEntry) -> Result<()> {
        let m = &self.model;
        validate_provenance(m)?;
        anyhow::ensure!(m.id == preset && m.distributable(), "精修入口 {preset} 缺少逐项许可");
        anyhow::ensure!(
            m.filename == format!("{preset}.onnx") && entry.model == format!("retouch/{}", m.filename)
                && self.report_filename == format!("{}.export.json", m.filename)
                && entry.report == format!("retouch/{}", self.report_filename)
                && self.report.external_data.is_empty(),
            "精修入口 {preset} 权重或报告路径不符"
        );
        m.validate_artifacts()?;
        self.report.validate(&self.report_filename)
    }

    pub(crate) fn verify_report_artifact(&self, path: &Path) -> Result<()> {
        verify_regular_nonempty_file(path)?;
        verify_retouch_report_integrity(&self.model.id, &self.model.artifact, path)
    }

    pub fn verify_report(&self, path: &Path) -> Result<()> {
        self.verify_report_artifact(path)
    }

    /// Full cryptographic SHA-256 + JSON verification for `modelctl` release packaging checks.
    pub fn verify_report_integrity(&self, path: &Path) -> Result<()> {
        verify_artifact_integrity(&self.report, path)?;
        verify_retouch_report_integrity(&self.model.id, &self.model.artifact, path)
    }

    /// Release packaging additionally requires the independently reviewed visual summary.
    /// Local verify and runtime loading retain the historical report contract.
    pub fn verify_report_integrity_with_visual(&self, path: &Path) -> Result<()> {
        self.verify_report_integrity(path)?;
        let report: serde_json::Value = serde_json::from_reader(File::open(path)?)?;
        verify_visual_release_evidence(&self.model.id, &report, path)
    }
}

fn verify_retouch_report_integrity(preset: &str, artifact: &ModelArtifact, path: &Path) -> Result<()> {
    let report: serde_json::Value = serde_json::from_reader(File::open(path)?)?;
    anyhow::ensure!(
        report["eval_passed"].as_bool() == Some(true),
        "{preset} 精修报告必须满足 eval_passed=true: {}",
        path.display()
    );
    anyhow::ensure!(
        report["feature"].as_str() == Some(preset)
            && report["status"] == "passed"
            && report["onnx_bytes"].as_u64() == Some(artifact.bytes)
            && report["onnx_sha256"].as_str().is_some_and(|s| s.eq_ignore_ascii_case(&artifact.sha256)),
        "{preset} 精修报告未通过或与预设、权重不匹配"
    );
    Ok(())
}

fn verify_visual_release_evidence(
    preset: &str,
    report: &serde_json::Value,
    path: &Path,
) -> Result<()> {
    let visual = report["visual_review"].as_object().with_context(|| {
        format!("{preset} 缺少 visual_review 五票摘要: {}", path.display())
    })?;
    anyhow::ensure!(visual.get("scope").and_then(|v| v.as_str()) == Some("full"),
        "{preset} visual_review 必须覆盖 full 图集");
    anyhow::ensure!(visual.get("visual_passed").and_then(|v| v.as_bool()) == Some(true),
        "{preset} visual_review 未通过");
    anyhow::ensure!(matches!(visual.get("target_role").and_then(|v| v.as_str()), Some("candidate") | Some("live")),
        "{preset} visual_review 缺少有效 target_role");
    anyhow::ensure!(visual.get("received").and_then(|v| v.as_u64()) == Some(5),
        "{preset} visual_review 必须收到五票");
    anyhow::ensure!(visual.get("approved").and_then(|v| v.as_u64()).is_some_and(|n| n >= 3),
        "{preset} visual_review 至少需要三票认可");
    for key in ["review_sha256", "votes_sha256", "protocol_sha256"] {
        let digest = visual.get(key).and_then(|v| v.as_str()).unwrap_or_default();
        anyhow::ensure!(digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
            "{preset} visual_review 缺少有效 {key}");
    }
    Ok(())
}

// Local experiments are never entries in the distributable release inventory.
#[cfg(feature = "local-retouch")]
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct LocalPin {
    pub model: ModelArtifact,
    report: ModelArtifact,
}

#[cfg(feature = "local-retouch")]
impl LocalPin {
    pub fn inventory() -> Result<BTreeMap<String, Self>> {
        #[derive(Deserialize)]
        #[serde(rename_all = "camelCase", deny_unknown_fields)]
        struct Inventory {
            approval: String,
            commercial_use: String,
            redistribution: String,
            pins: BTreeMap<String, LocalPin>,
        }
        let local: Inventory = serde_json::from_str(include_str!("../../../config/local-retouch.json"))?;
        anyhow::ensure!(local.approval == "development_only" && local.commercial_use == "pending"
            && local.redistribution == "pending", "invalid local retouch policy");
        for (name, pin) in &local.pins {
            pin.model.validate(name)?;
            pin.report.validate(name)?;
            anyhow::ensure!(pin.model.external_data.is_empty() && pin.report.external_data.is_empty()
                && name.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'_'),
                "invalid local retouch pin: {name}");
        }
        Ok(local.pins)
    }
}

pub(crate) fn ensure_not_retired(filename: &str) -> Result<()> {
    use crate::analysis_models::AnalysisModelKind;
    anyhow::ensure!(
        !AnalysisModelKind::Landmark142.descriptor().retired_filenames.contains(&filename),
        "旧关键点模型 {filename} 已退休，请安装 {} 和 {}；不支持静默重定向",
        AnalysisModelKind::Landmark142.filename(),
        AnalysisModelKind::LandmarkExt52.filename()
    );
    anyhow::ensure!(
        !AnalysisModelKind::Pose.descriptor().retired_filenames.contains(&filename),
        "旧姿态模型 {filename} 已退休，请更新模型包并安装 {} 和 {}；不支持静默重定向",
        AnalysisModelKind::PersonDetector.filename(),
        AnalysisModelKind::Pose.filename()
    );
    anyhow::ensure!(
        !AnalysisModelKind::BodyParser.descriptor().retired_filenames.contains(&filename),
        "旧人体模型 {filename} 已退休，请安装 {}；不支持静默重定向",
        crate::body_parser::MODEL_FILENAME
    );
    Ok(())
}

pub fn find_by_filename(filename: &str) -> Result<ModelRecord> {
    ensure_not_retired(filename)?;
    let manifest = manifest()?;
    manifest.models.into_iter()
        .chain(manifest.analysis_versions.into_values().flatten())
        .find(|model| model.filename == filename)
        .with_context(|| format!("模型文件未登记: {filename}"))
}

/// Stable dependency identity for a produced artifact.
///
/// Model files are treated as a set and resolved through the embedded manifest, so the
/// dependency follows reviewed artifact SHA-256 values rather than local paths or mtimes.
pub fn artifact_dependency_digest(
    model_filenames: &[&str],
    postprocess_revision: &str,
    schema_revision: &str,
) -> Result<String> {
    let manifest = verification_manifest()?;
    artifact_dependency_digest_from_manifest(
        &manifest,
        model_filenames,
        postprocess_revision,
        schema_revision,
    )
}

fn artifact_dependency_digest_from_manifest(
    manifest: &ModelManifest,
    model_filenames: &[&str],
    postprocess_revision: &str,
    schema_revision: &str,
) -> Result<String> {
    anyhow::ensure!(!model_filenames.is_empty(), "artifact dependency 缺少模型");
    anyhow::ensure!(
        !postprocess_revision.is_empty(),
        "artifact dependency 缺少 postprocess revision"
    );
    anyhow::ensure!(
        !schema_revision.is_empty(),
        "artifact dependency 缺少 schema revision"
    );

    let filenames = model_filenames
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>();
    let mut models = Vec::with_capacity(filenames.len());
    for filename in filenames {
        ensure_not_retired(filename)?;
        models.push(
            manifest
                .models
                .iter()
                .chain(manifest.analysis_versions.values().flatten())
                .find(|model| model.filename == filename)
                .with_context(|| format!("模型文件未登记: {filename}"))?,
        );
    }
    models.sort_by(|left, right| left.id.cmp(&right.id));

    let mut hasher = Sha256::new();
    hasher.update(b"pixelmaster-artifact-dependency\0");
    hash_dependency_field(&mut hasher, postprocess_revision);
    hash_dependency_field(&mut hasher, schema_revision);
    hasher.update((models.len() as u32).to_be_bytes());
    for model in models {
        anyhow::ensure!(!model.artifact.placeholder(), "{} 缺少依赖摘要", model.id);
        hash_dependency_field(&mut hasher, &model.id);
        hash_dependency_field(&mut hasher, &model.filename);
        hash_dependency_field(&mut hasher, &model.artifact.sha256);
        hasher.update(model.artifact.bytes.to_be_bytes());
        for (name, data) in model.sibling_artifacts() {
            hash_dependency_field(&mut hasher, name);
            hash_dependency_field(&mut hasher, &data.sha256);
            hasher.update(data.bytes.to_be_bytes());
        }
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn hash_dependency_field(hasher: &mut Sha256, value: &str) {
    hasher.update((value.len() as u32).to_be_bytes());
    hasher.update(value.as_bytes());
}

/// Lightweight runtime file presence check (registered, non-retired, regular non-empty file).
/// Does not read or SHA-256 hash model contents.
pub fn verify_model_path(filename: &str, path: impl AsRef<Path>) -> Result<()> {
    let model = find_by_filename(filename)?;
    verify_file(&model, path)
}

/// Check that the graph, external weights and adapter resources are non-empty
/// regular files. Content verification is handled by `verify_file_integrity`.
pub fn verify_file(model: &ModelRecord, path: impl AsRef<Path>) -> Result<()> {
    verify_file_while(model, path.as_ref(), &|| true)
}

pub(crate) fn verify_file_while(
    model: &ModelRecord,
    path: &Path,
    active: &dyn Fn() -> bool,
) -> Result<()> {
    anyhow::ensure!(active(), "weight verification interrupted");
    ensure_not_retired(&model.filename)?;
    verify_regular_nonempty_file(path)?;
    for (name, _) in model.sibling_artifacts() {
        anyhow::ensure!(active(), "weight verification interrupted");
        verify_regular_nonempty_file(&path.with_file_name(name))?;
    }
    Ok(())
}

pub(crate) fn verify_regular_nonempty_file(path: &Path) -> Result<()> {
    let metadata = path
        .metadata()
        .with_context(|| format!("读取模型元数据失败: {}", path.display()))?;
    anyhow::ensure!(
        metadata.is_file() && metadata.len() > 0,
        "模型文件无效或为空: {} ({} bytes)",
        path.display(),
        metadata.len()
    );
    Ok(())
}

/// Fast non-SHA file identity stamp digest paired with `SourceFileStat`.
/// Preserved for signature compatibility; derives its 32-byte digest from `pm_cache::FileStamp`
/// without reading file contents.
pub fn cached_or_compute_file_sha256(path: &Path) -> Result<([u8; 32], pm_cache::SourceFileStat)> {
    let stamp = pm_cache::FileStamp::from_path(path)
        .with_context(|| format!("读取模型文件状态失败: {}", path.display()))?;
    let stat = pm_cache::stat_file(&stamp.canonical_path)
        .with_context(|| format!("读取模型文件状态失败: {}", stamp.canonical_path.display()))?;
    Ok((stamp.digest(), stat))
}

/// Full size and SHA-256 verification for downloads, packaging and revision-pinned
/// analysis models. Unchanged files reuse the cached check.
pub fn verify_file_integrity(model: &ModelRecord, path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    ensure_not_retired(&model.filename)?;
    model.validate_artifacts()?;
    verify_artifact_integrity(&model.artifact, path)?;
    for (name, data) in model.sibling_artifacts() {
        verify_artifact_integrity(data, &path.with_file_name(name))?;
    }
    Ok(())
}

/// Verify a single pinned file, including a staged download before installation.
pub fn verify_artifact_integrity(artifact: &ModelArtifact, path: &Path) -> Result<()> {
    use std::collections::HashMap;
    use std::io::Read;
    use std::sync::{Mutex, OnceLock};
    type VerifiedKey = (String, u64, u64, u64, i64, i64, String);
    static VERIFIED_ARTIFACTS: OnceLock<Mutex<HashMap<VerifiedKey, ()>>> = OnceLock::new();

    let metadata = path
        .metadata()
        .with_context(|| format!("读取模型元数据失败: {}", path.display()))?;
    anyhow::ensure!(
        metadata.is_file() && metadata.len() == artifact.bytes,
        "模型大小不匹配: {} ({} != {})",
        path.display(),
        metadata.len(),
        artifact.bytes
    );
    let canonical = std::fs::canonicalize(path)
        .with_context(|| format!("解析模型规范路径失败: {}", path.display()))?;
    let stamp = pm_cache::stat_file(&canonical)
        .with_context(|| format!("读取模型文件状态失败: {}", canonical.display()))?;
    let key: VerifiedKey = (
        stamp.canonical_path.clone(),
        stamp.volume_id,
        stamp.file_id,
        stamp.byte_len,
        stamp.mtime_ns,
        stamp.ctime_ns,
        artifact.sha256.clone(),
    );
    if VERIFIED_ARTIFACTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .contains_key(&key)
    {
        return Ok(());
    }
    let mut file =
        File::open(&canonical).with_context(|| format!("打开模型失败: {}", canonical.display()))?;
    let mut hash = Sha256::new();
    let mut bytes = 0u64;
    loop {
        let n = std::io::copy(&mut file.by_ref().take(1 << 20), &mut hash)?;
        bytes += n;
        if n < 1 << 20 {
            break;
        }
    }
    let sha: [u8; 32] = hash.finalize().into();
    let after = pm_cache::stat_file(&canonical)
        .with_context(|| format!("复核模型文件状态失败: {}", canonical.display()))?;
    anyhow::ensure!(
        bytes == stamp.byte_len && after == stamp,
        "模型文件在校验期间发生变化: {}",
        canonical.display()
    );
    anyhow::ensure!(
        stamp.byte_len == artifact.bytes && artifact.matches_sha(&sha),
        "模型 SHA-256 不匹配: {}",
        path.display()
    );
    let mut cache = VERIFIED_ARTIFACTS
        .get_or_init(Default::default)
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if cache.len() >= 512 {
        cache.clear();
    }
    cache.insert(key, ());
    Ok(())
}

/// Validate manifest schema and pinned artifact identities.
pub fn release_check(manifest: &ModelManifest) -> Result<()> {
    validate_manifest(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_manifest_is_valid_and_complete() {
        let manifest = manifest().unwrap();
        assert_eq!(manifest.models.len(), 26);
        assert!(manifest.models.iter().any(|model| {
            model.id == "xtrans-fast" && !model.required && model.compliance.approval == "approved"
        }));
        assert!(manifest.models.iter().any(|model| {
            model.id == "xtrans-best" && !model.required && model.compliance.approval == "approved"
        }));
        assert!(manifest.models.iter().any(|model| {
            model.id == "ai-color-match" && !model.required && model.compliance.approval == "approved"
        }));
        for filename in ["body_condition.onnx", "body_shaping.onnx", "body_shaping_local.onnx"] {
            let model = manifest.models.iter().find(|model| model.filename == filename).unwrap();
            assert!(!model.required);
            assert!(model.artifact.bytes > 0);
            assert_eq!(model.artifact.sha256.len(), 64);
            assert_eq!(model.compliance.approval, "approved");
        }
        let condition = find_by_filename(crate::body_condition_v1::MODEL_FILENAME).unwrap();
        assert!(condition.source.revision.contains(crate::body_condition_v1::INPUT_VERSION));
        assert!(condition.compliance.notes.contains("models/custom/body_condition.onnx"));
        for id in ["pm-landmark-142", "pm-landmark-ext52"] {
            assert!(manifest.models.iter().any(|model| model.id == id && model.required));
        }
        assert_eq!(
            manifest
                .models
                .iter()
                .filter(|model| model.required)
                .count(),
            7
        );
        assert!(manifest
            .models
            .iter()
            .any(|model| model.id == "scrfd-2.5g-bnkps" && model.required));
        assert!(manifest
            .models
            .iter()
            .any(|model| model.id == "pose-rtmpose-m-topdown" && model.required));
        assert!(manifest
            .models
            .iter()
            .any(|model| model.id == "face-parser" && model.required));
        assert!(manifest
            .models
            .iter()
            .any(|model| model.id == "body-parser" && model.required));
        assert!(manifest.models.iter().any(|model|
            model.id == "rawnind-utnet2-bayer" && !model.required));
    }

    #[test]
    fn artifact_dependency_digest_is_order_independent_and_revision_sensitive() {
        let models = ["scrfd_2.5g_bnkps.onnx", "pm_landmark_142.onnx"];
        let forward = artifact_dependency_digest(&models, "geometry-v1", "schema-v1").unwrap();
        let reverse = artifact_dependency_digest(
            &["pm_landmark_142.onnx", "scrfd_2.5g_bnkps.onnx"],
            "geometry-v1",
            "schema-v1",
        )
        .unwrap();
        let duplicate = artifact_dependency_digest(
            &[
                "scrfd_2.5g_bnkps.onnx",
                "pm_landmark_142.onnx",
                "scrfd_2.5g_bnkps.onnx",
            ],
            "geometry-v1",
            "schema-v1",
        )
        .unwrap();
        assert_eq!(forward, reverse);
        assert_eq!(forward, duplicate);
        assert_eq!(forward.len(), 64);
        assert_ne!(
            forward,
            artifact_dependency_digest(&models, "geometry-v2", "schema-v1").unwrap()
        );
        assert_ne!(
            forward,
            artifact_dependency_digest(&models, "geometry-v1", "schema-v2").unwrap()
        );
    }

    #[test]
    fn artifact_dependency_digest_tracks_embedded_model_sha() {
        let manifest = manifest().unwrap();
        let original = artifact_dependency_digest_from_manifest(
            &manifest,
            &[crate::body_parser::MODEL_FILENAME],
            "face-mask-v1",
            "schema-v1",
        )
        .unwrap();
        let mut changed = manifest.clone();
        changed
            .models
            .iter_mut()
            .find(|model| model.filename == crate::body_parser::MODEL_FILENAME)
            .unwrap()
            .artifact
            .sha256 = "0".repeat(64);
        let changed = artifact_dependency_digest_from_manifest(
            &changed,
            &[crate::body_parser::MODEL_FILENAME],
            "face-mask-v1",
            "schema-v1",
        )
        .unwrap();
        assert_ne!(original, changed);
    }

    #[test]
    fn current_inventory_passes_release_check() {
        let manifest = manifest().unwrap();
        release_check(&manifest).expect("manifest integrity check should pass");
    }
}
