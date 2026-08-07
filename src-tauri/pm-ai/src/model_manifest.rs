//! Versioned model inventory and integrity gate.
//!
//! The manifest is embedded into the binary so replacing a local ONNX file
//! cannot also replace the expected digest. Commercial packaging has a
//! separate approval gate exposed by `modelctl release-check`.

use std::{
    fs::File,
    io::{BufReader, Read},
    path::Path,
};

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
        anyhow::ensure!(model.artifact.bytes > 0, "{} 缺少文件大小", model.id);
        anyhow::ensure!(
            model.artifact.sha256.len() == 64
                && model.artifact.sha256.bytes().all(|c| c.is_ascii_hexdigit()),
            "{} 的 SHA-256 格式无效",
            model.id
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
    manifest()?
        .models
        .into_iter()
        .find(|model| model.filename == filename)
        .with_context(|| format!("模型文件未登记: {filename}"))
}

pub fn verify_model_path(filename: &str, path: impl AsRef<Path>) -> Result<()> {
    let model = find_by_filename(filename)?;
    verify_file(&model, path)
}

pub fn verify_file(model: &ModelRecord, path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    let metadata = path
        .metadata()
        .with_context(|| format!("读取模型元数据失败: {}", path.display()))?;
    anyhow::ensure!(
        metadata.len() == model.artifact.bytes,
        "模型 {} 大小不匹配: expected {}, got {}",
        model.id,
        model.artifact.bytes,
        metadata.len()
    );

    let file = File::open(path).with_context(|| format!("打开模型失败: {}", path.display()))?;
    let mut reader = BufReader::with_capacity(1024 * 1024, file);
    let mut hasher = Sha256::new();
    let mut chunk = [0u8; 1024 * 1024];
    loop {
        let count = reader.read(&mut chunk)?;
        if count == 0 {
            break;
        }
        hasher.update(&chunk[..count]);
    }
    let actual = format!("{:x}", hasher.finalize());
    anyhow::ensure!(
        actual == model.artifact.sha256,
        "模型 {} SHA-256 不匹配: expected {}, got {}",
        model.id,
        model.artifact.sha256,
        actual
    );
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
        assert_eq!(manifest.models.len(), 6);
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
            .any(|model| model.id == "lama-fp32-512" && !model.required));
    }

    #[test]
    fn current_inventory_blocks_commercial_release() {
        let manifest = manifest().unwrap();
        let error = release_check(&manifest).unwrap_err().to_string();
        assert!(error.contains("正式发布被模型合规门禁阻止"));
        assert!(error.contains("scrfd-2.5g-bnkps"));
    }
}
