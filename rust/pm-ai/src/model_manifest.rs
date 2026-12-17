//! Model artifact manifest for size and SHA-256 integrity verification.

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
            anyhow::ensure!(
                Path::new(name).file_name().and_then(|s| s.to_str()) == Some(name)
                    && !name.contains(['\\', ':'])
                    && name != filename
                    && data.external_data.is_empty(),
                "{filename} 外部权重声明无效: {name}"
            );
            data.validate(name)?;
        }
        Ok(())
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
                    && model.compliance.approval == "development_only"
                    && model.compliance.commercial_use == "pending"
                    && model.compliance.redistribution == "pending",
                "{} 的占位产物只能用于待审核的可选开发记录",
                model.id
            );
        } else {
            model.artifact.validate(&model.filename)?;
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
            model.artifact.validate(&model.filename)?;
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
    pub fn distributable(&self) -> bool {
        self.compliance.approval == "approved"
            && self.compliance.commercial_use == "allowed"
            && self.compliance.redistribution == "allowed"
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
        m.artifact.validate(&m.filename)?;
        self.report.validate(&self.report_filename)
    }

    pub(crate) fn verify_report_artifact(&self, path: &Path) -> Result<()> {
        verify_artifact(&self.report, path, &|| true)
    }

    pub fn verify_report(&self, path: &Path) -> Result<()> {
        self.verify_report_artifact(path)?;
        verify_retouch_report(&self.model.id, &self.model.artifact, path)
    }
}

fn verify_retouch_report(preset: &str, artifact: &ModelArtifact, path: &Path) -> Result<()> {
    let report: serde_json::Value = serde_json::from_reader(File::open(path)?)?;
    anyhow::ensure!(
        report["feature"].as_str() == Some(preset)
            && report["status"] == "passed"
            && report["onnx_bytes"].as_u64() == Some(artifact.bytes)
            && report["onnx_sha256"].as_str().is_some_and(|s| s.eq_ignore_ascii_case(&artifact.sha256)),
        "{preset} 精修报告未通过或与预设、权重不匹配"
    );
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

    pub fn verify(&self, name: &str, model: &Path, report: &Path) -> Result<()> {
        verify_artifact(&self.model, model, &|| true)?;
        verify_artifact(&self.report, report, &|| true)?;
        verify_retouch_report(name, &self.model, report)
    }
}

fn ensure_not_retired(filename: &str) -> Result<()> {
    anyhow::ensure!(
        !matches!(filename, "body_parsing_convnext29.onnx" | "body_parsing_convnext29_fp16.onnx" | "body_parsing_lite_v3.onnx"),
        "旧人体模型已退休，请安装 {}；不支持静默重定向",
        crate::body_parser::MODEL_FILENAME
    );
    Ok(())
}

pub fn find_by_filename(filename: &str) -> Result<ModelRecord> {
    ensure_not_retired(filename)?;
    manifest()?
        .models
        .into_iter()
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
        models.push(
            manifest
                .models
                .iter()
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
        for (name, data) in &model.artifact.external_data {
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

/// File-backed runtime integrity verification.
pub fn verify_model_path(filename: &str, path: impl AsRef<Path>) -> Result<()> {
    let model = find_by_filename(filename)?;
    verify_file(&model, path)
}

/// Verify exactly the supplied record, including any declared external weights.
pub fn verify_file(model: &ModelRecord, path: impl AsRef<Path>) -> Result<()> {
    verify_file_while(model, path.as_ref(), &|| true)
}

pub(crate) fn verify_file_while(model: &ModelRecord, path: &Path, active: &dyn Fn() -> bool) -> Result<()> {
    model.artifact.validate(&model.filename)?;
    verify_artifact(&model.artifact, path, active)?;
    check_companion(model, path)?;
    for (name, data) in &model.artifact.external_data {
        verify_artifact(data, &path.with_file_name(name), active)?;
    }
    Ok(())
}

pub(crate) fn check_companion(model: &ModelRecord, path: &Path) -> Result<()> {
    let companion = format!("{}.data", model.filename);
    if !model.artifact.external_data.contains_key(&companion) {
        anyhow::ensure!(
            matches!(path.with_file_name(&companion).symlink_metadata(), Err(e) if e.kind() == std::io::ErrorKind::NotFound),
            "{} 有未登记的外部权重: {companion}", model.id
        );
    }
    Ok(())
}

fn verified_file_sha_cache() -> &'static std::sync::Mutex<std::collections::HashMap<std::path::PathBuf, (pm_cache::SourceFileStat, [u8; 32])>> {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<std::path::PathBuf, (pm_cache::SourceFileStat, [u8; 32])>>> =
        std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// Compute (or reuse within this process) the verified disk SHA-256 for `path`.
/// On Unix, reuse requires exact canonical path and strong file identity (`len`, `mtime`, `ctime`, `dev`, `ino`).
/// Never skips cryptographic hashing on first observation or after any file modification.
pub fn cached_or_compute_file_sha256(path: &Path) -> Result<([u8; 32], pm_cache::SourceFileStat)> {
    file_sha256_while(path, &|| true)
}

fn file_sha256_while(path: &Path, active: &dyn Fn() -> bool) -> Result<([u8; 32], pm_cache::SourceFileStat)> {
    use std::io::Read;
    anyhow::ensure!(active(), "weight verification interrupted");
    let canonical = std::fs::canonicalize(path)
        .with_context(|| format!("解析模型规范路径失败: {}", path.display()))?;
    let stamp = pm_cache::stat_file(&canonical)
        .with_context(|| format!("读取模型文件状态失败: {}", canonical.display()))?;
    if cfg!(unix) {
        if let Some((cached_stamp, sha)) = verified_file_sha_cache()
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .get(&canonical)
            .cloned()
        {
            if cached_stamp == stamp {
                return Ok((sha, stamp));
            }
        }
    }
    let mut file =
        File::open(&canonical).with_context(|| format!("打开模型失败: {}", canonical.display()))?;
    let mut hash = Sha256::new();
    let mut bytes = 0;
    loop {
        let n = std::io::copy(&mut file.by_ref().take(1 << 20), &mut hash)?;
        anyhow::ensure!(active(), "weight verification interrupted");
        bytes += n;
        if n < 1 << 20 { break; }
    }
    let sha: [u8; 32] = hash.finalize().into();
    let after = pm_cache::stat_file(&canonical)
        .with_context(|| format!("复核模型文件状态失败: {}", canonical.display()))?;
    anyhow::ensure!(
        bytes == stamp.byte_len && after == stamp,
        "模型文件在校验期间发生变化: {}",
        canonical.display()
    );
    if cfg!(unix) {
        let mut guard = verified_file_sha_cache()
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        if guard.len() >= 256 {
            guard.clear();
        }
        guard.insert(canonical, (stamp.clone(), sha));
    }
    Ok((sha, stamp))
}

fn verify_artifact(artifact: &ModelArtifact, path: &Path, active: &dyn Fn() -> bool) -> Result<()> {
    let metadata = path
        .metadata()
        .with_context(|| format!("读取模型元数据失败: {}", path.display()))?;
    anyhow::ensure!(
        metadata.is_file() && metadata.len() == artifact.bytes,
        "模型大小不匹配: {} ({} != {})",
        path.display(), metadata.len(), artifact.bytes
    );
    let (sha, stamp) = file_sha256_while(path, active)?;
    anyhow::ensure!(
        stamp.byte_len == artifact.bytes && artifact.matches_sha(&sha),
        "模型 SHA-256 不匹配: {}", path.display()
    );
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
        assert_eq!(manifest.models.len(), 17);
        for filename in ["body_condition_v1.onnx", "body_shaping_v1.onnx", "body_shaping_local_v1.onnx"] {
            let model = manifest.models.iter().find(|model| model.filename == filename).unwrap();
            assert!(!model.required);
            assert!(model.artifact.bytes > 0);
            assert_eq!(model.artifact.sha256.len(), 64);
            assert_eq!(model.compliance.approval, "approved");
        }
        let condition = find_by_filename(crate::body_condition_v1::MODEL_FILENAME).unwrap();
        assert!(condition.source.revision.contains(crate::body_condition_v1::INPUT_VERSION));
        assert!(condition.compliance.notes.contains("ml/exports/body_condition_v1/"));
        for id in ["pm-landmark-142", "pm-landmark-ext52"] {
            assert!(manifest.models.iter().any(|model| model.id == id && !model.required));
        }
        assert_eq!(
            manifest
                .models
                .iter()
                .filter(|model| model.required)
                .count(),
            5
        );
        assert!(manifest
            .models
            .iter()
            .any(|model| model.id == "scrfd-2.5g-bnkps" && model.required));
        assert!(manifest
            .models
            .iter()
            .any(|model| model.id == "insightface-2d106" && model.required));
        assert!(manifest
            .models
            .iter()
            .any(|model| model.id == "yolov8n-pose" && model.required));
        assert!(manifest
            .models
            .iter()
            .any(|model| model.id == "face-parsing-segnext22-protected" && model.required));
        assert!(manifest
            .models
            .iter()
            .any(|model| model.id == "body-parsing-v5-base" && model.required));
        assert!(manifest.models.iter().any(|model|
            model.id == "rawnind-utnet2-bayer" && !model.required));
    }

    #[test]
    fn artifact_dependency_digest_is_order_independent_and_revision_sensitive() {
        let models = ["scrfd_2.5g_bnkps.onnx", "landmark_2d106.onnx"];
        let forward = artifact_dependency_digest(&models, "geometry-v1", "schema-v1").unwrap();
        let reverse = artifact_dependency_digest(
            &["landmark_2d106.onnx", "scrfd_2.5g_bnkps.onnx"],
            "geometry-v1",
            "schema-v1",
        )
        .unwrap();
        let duplicate = artifact_dependency_digest(
            &[
                "scrfd_2.5g_bnkps.onnx",
                "landmark_2d106.onnx",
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
