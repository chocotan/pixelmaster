//! Versioned model inventory and file availability checks.
//!
//! Embedded artifact digests and sizes describe dependency identity, not load admission.
//! ONNX Runtime validates replacement model contents; commercial packaging has a
//! separate approval gate exposed by `modelctl release-check`.

use std::{fs::File, path::Path};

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

#[derive(Debug, Clone, Deserialize)]
pub struct ModelArtifact {
    pub bytes: u64,
    pub sha256: String,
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

pub fn validate_manifest(manifest: &ModelManifest) -> Result<()> {
    anyhow::ensure!(manifest.schema_version == 1, "不支持的模型清单版本");
    anyhow::ensure!(!manifest.reviewed_at.is_empty(), "模型清单缺少 reviewedAt");

    let mut ids = std::collections::HashSet::new();
    let mut filenames = std::collections::HashSet::new();
    for model in &manifest.models {
        anyhow::ensure!(ids.insert(&model.id), "重复模型 id: {}", model.id);
        anyhow::ensure!(
            filenames.insert(&model.filename),
            "重复模型文件名: {}",
            model.filename
        );
        anyhow::ensure!(
            model.source.url.starts_with("https://") && !model.source.revision.is_empty(),
            "{} 缺少固定 HTTPS 来源或 revision",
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
            matches!(
                model.compliance.approval.as_str(),
                "approved" | "development_only" | "blocked"
            ),
            "{} 的 approval 状态无效",
            model.id
        );
    }
    Ok(())
}

pub fn find_by_filename(filename: &str) -> Result<ModelRecord> {
    anyhow::ensure!(
        filename != "body_parsing_convnext29.onnx",
        "旧人体模型已退休，请安装 body_parsing_v5_base.onnx；不支持静默重定向"
    );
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
    let manifest = manifest()?;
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
        hash_dependency_field(&mut hasher, &model.id);
        hash_dependency_field(&mut hasher, &model.filename);
        hash_dependency_field(&mut hasher, &model.artifact.sha256);
        hasher.update(model.artifact.bytes.to_be_bytes());
    }
    Ok(format!("{:x}", hasher.finalize()))
}

fn hash_dependency_field(hasher: &mut Sha256, value: &str) {
    hasher.update((value.len() as u32).to_be_bytes());
    hasher.update(value.as_bytes());
}

/// Verify a registered model path is readable and nonempty; ORT validates its contents.
pub fn verify_model_path(filename: &str, path: impl AsRef<Path>) -> Result<()> {
    let model = find_by_filename(filename)?;
    verify_file(&model, path)
}

/// Check file loadability without matching the inventory's artifact digest or size.
pub fn verify_file(model: &ModelRecord, path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    let metadata = path
        .metadata()
        .with_context(|| format!("读取模型元数据失败: {}", path.display()))?;
    anyhow::ensure!(
        metadata.is_file() && metadata.len() > 0,
        "模型 {} 必须是非空普通文件: {}",
        model.id,
        path.display()
    );
    File::open(path).with_context(|| format!("打开模型失败: {}", path.display()))?;
    Ok(())
}

pub fn release_check(manifest: &ModelManifest) -> Result<()> {
    let blocked: Vec<String> = manifest
        .models
        .iter()
        .filter(|model| {
            model.required
                && (model.compliance.approval != "approved"
                    || model.compliance.commercial_use != "allowed"
                    || model.compliance.redistribution != "allowed")
        })
        .map(|model| format!("{} ({})", model.id, model.compliance.approval))
        .collect();
    anyhow::ensure!(
        blocked.is_empty(),
        "正式发布被模型合规门禁阻止: {}",
        blocked.join(", ")
    );
    Ok(())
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
            assert_eq!(model.artifact.bytes, 0);
            assert!(model.artifact.sha256.is_empty());
            assert_eq!(model.source.url, "https://github.com/chocotan/pixelmaster");
            assert_eq!(model.compliance.approval, "development_only");
            assert_eq!(model.compliance.commercial_use, "pending");
            assert_eq!(model.compliance.redistribution, "pending");
            assert!(model.compliance.code_license.starts_with("GPL-3.0-or-later"));
            assert!(model.compliance.model_license.starts_with("pending:"));
            assert!(model.compliance.training_data_license.starts_with("pending:"));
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
            model.id=="rawnind-utnet2-bayer" && !model.required
                && model.compliance.approval=="development_only"));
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
            &["body_parsing_v5_base.onnx"],
            "face-mask-v1",
            "schema-v1",
        )
        .unwrap();
        let mut changed = manifest.clone();
        changed
            .models
            .iter_mut()
            .find(|model| model.filename == "body_parsing_v5_base.onnx")
            .unwrap()
            .artifact
            .sha256 = "0".repeat(64);
        let changed = artifact_dependency_digest_from_manifest(
            &changed,
            &["body_parsing_v5_base.onnx"],
            "face-mask-v1",
            "schema-v1",
        )
        .unwrap();
        assert_ne!(original, changed);
    }

    #[test]
    fn current_inventory_blocks_commercial_release() {
        let manifest = manifest().unwrap();
        let error = release_check(&manifest).unwrap_err().to_string();
        assert!(error.contains("正式发布被模型合规门禁阻止"));
        assert!(error.contains("scrfd-2.5g-bnkps"));
    }
}
