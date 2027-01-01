//! Central runtime lookup for model paths defined in `config/model-paths.json`.
//!
//! Resolves both organized subdirectories (`models/pretrained/...`, `models/custom/...`,
//! `ml/exports/retouch/...`) and legacy flat layouts (`models/<filename>`) so
//! tests and custom `--models` directories continue to work without hardcoded paths.

use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::OnceLock,
};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

mod catalog;
mod native;
pub use catalog::{ModelCatalogGuard, ModelCatalogSnapshot, VerifiedRuntimeBinding};
pub(crate) use native::{native_file, native_file_by_directory, native_model};
pub use native::textured_companions;

pub use crate::retouch_endpoint::RetouchPaths;

const DEFAULT_MODEL_PATHS_JSON: &str = include_str!("../../../config/model-paths.json");

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelPathsConfig {
    pub schema_version: u32,
    pub models_dir: String,
    #[serde(deserialize_with = "catalog::unique_entries")]
    pub pretrained: BTreeMap<String, RuntimeModelEntry>,
    #[serde(default, deserialize_with = "catalog::unique_entries")]
    pub custom: BTreeMap<String, RuntimeModelEntry>,
    pub retouch_models_dir: String,
    #[serde(default)]
    pub evaluations_dir: Option<String>,
    pub retouch_models: BTreeMap<String, RetouchModelEntry>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RuntimeModelEntry {
    pub category: String,
    pub filename: String,
    pub path: String,
    #[serde(default)]
    pub data_path: Option<String>,
    #[serde(default)]
    pub required: bool,
    #[serde(default)]
    pub manifest_id: Option<String>,
    #[serde(default)]
    pub development_only: bool,
    #[serde(default = "enabled_by_default")]
    pub enabled: bool,
    /// Optional pin to the reviewed source revision, never a replacement for the digest.
    #[serde(default)]
    pub version: Option<String>,
}

fn enabled_by_default() -> bool { true }

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RetouchModelEntry {
    pub model: String,
    pub report: String,
    #[serde(default)]
    pub legacy_model: Option<String>,
    #[serde(default)]
    pub reference_manifest: Option<String>,
    #[serde(default)]
    pub development_only: bool,
}

pub(crate) fn cached_default() -> Result<&'static ModelPathsConfig> {
    static CONFIG: OnceLock<Result<ModelPathsConfig, String>> = OnceLock::new();
    match CONFIG.get_or_init(|| {
        serde_json::from_str(DEFAULT_MODEL_PATHS_JSON).map_err(|e| format!("parse model-paths.json: {e}"))
    }) {
        Ok(cfg) => Ok(cfg),
        Err(msg) => anyhow::bail!("{msg}"),
    }
}

/// Load `config/model-paths.json`, honoring `PM_MODEL_PATHS_CONFIG` when set.
pub fn load_config() -> Result<ModelPathsConfig> {
    if let Some(snapshot) = ModelCatalogSnapshot::entered() {
        return Ok(snapshot.config().clone());
    }
    if let Some(custom_path) = std::env::var_os("PM_MODEL_PATHS_CONFIG") {
        let path = PathBuf::from(custom_path);
        let text = std::fs::read_to_string(&path)
            .with_context(|| format!("read PM_MODEL_PATHS_CONFIG {}", path.display()))?;
        return serde_json::from_str(&text)
            .with_context(|| format!("parse PM_MODEL_PATHS_CONFIG {}", path.display()));
    }
    Ok(cached_default()?.clone())
}

fn find_runtime_entry<'a>(
    cfg: &'a ModelPathsConfig,
    key_or_filename: &str,
) -> Option<&'a RuntimeModelEntry> {
    cfg.pretrained
        .get(key_or_filename)
        .or_else(|| cfg.custom.get(key_or_filename))
        .or_else(|| {
            cfg.pretrained
                .values()
                .chain(cfg.custom.values())
                .find(|entry| entry.filename == key_or_filename || entry.path == key_or_filename)
        })
}

/// Runtime discovery never revives a removed binding via a legacy flat filename.
pub fn runtime_discovery_allowed(key_or_filename: &str) -> bool {
    ModelCatalogSnapshot::capture_runtime().is_ok_and(|snapshot| snapshot.runtime_entry(key_or_filename).is_some())
}

/// Resolve a runtime model underneath `models_dir`.
pub fn resolve_runtime_model_file(models_dir: &Path, key_or_filename: &str) -> Option<PathBuf> {
    ModelCatalogSnapshot::capture_runtime().ok()?.runtime_path(models_dir, key_or_filename).ok()
}

fn configured_file(models_dir: &Path, entry: &RuntimeModelEntry) -> PathBuf {
    let organized = models_dir.join(&entry.path);
    // Preserve invalid entries too, so a flat copy never hides a broken installation.
    let absent = |path: &Path| matches!(path.symlink_metadata(), Err(e) if e.kind() == std::io::ErrorKind::NotFound);
    if absent(&organized) {
        let flat = models_dir.join(&entry.filename);
        if !absent(&flat) {
            return flat;
        }
    }
    organized
}

/// Resolve a runtime model (pretrained or custom) underneath `models_dir`.
///
/// Prefers the organized path configured in `config/model-paths.json`
/// (e.g. `pretrained/face/scrfd_2.5g_bnkps.onnx`), falling back to a flat
/// `models_dir/<filename>` layout when present on disk.
pub fn resolve_model_file(models_dir: &Path, key_or_filename: &str) -> PathBuf {
    if let Ok(cfg) = load_config() {
        if let Some(entry) = find_runtime_entry(&cfg, key_or_filename) {
            return configured_file(models_dir, entry);
        }
    }
    models_dir.join(key_or_filename)
}

/// Return the target organized path underneath `models_dir` (even if absent on disk),
/// used by fetch/verify tools when populating a clean directory tree.
pub fn target_model_file(models_dir: &Path, key_or_filename: &str) -> PathBuf {
    if let Ok(cfg) = load_config() {
        if let Some(entry) = find_runtime_entry(&cfg, key_or_filename) {
            return models_dir.join(&entry.path);
        }
    }
    models_dir.join(key_or_filename)
}

/// The alignment template next to the selected graph opts in to the native
/// dark-circle contract. A legacy masked graph has no companion template.
pub fn eye_dark_circles_template(model: &Path) -> Option<PathBuf> {
    let template = model.with_extension("template.bin");
    (template.is_file() && model.is_file()).then_some(template)
}

/// Resolve a retouch model preset (`textured`, `blemish`, `flw`, ...) under `retouch_models_dir`.
pub fn resolve_retouch_paths(
    retouch_models_dir: &Path,
    preset_key: &str,
) -> crate::retouch_endpoint::RetouchPaths {
    #[cfg(feature = "local-retouch")]
    if let Some(path) = crate::retouch_endpoint::candidate::path(preset_key) {
        return RetouchPaths::from_model(path);
    }
    if preset_key == "face_textured_smooth" {
        return crate::retouch_endpoint::RetouchPaths::from_model(
            retouch_models_dir.join("retouch/face_textured_smooth.onnx"),
        );
    }
    if let Ok(cfg) = load_config() {
        if let Some(entry) = cfg.retouch_models.get(preset_key) {
            let organized_model = retouch_models_dir.join(&entry.model);
            let organized_report = retouch_models_dir.join(&entry.report);
            let reference_manifest =
                resolve_reference_manifest(retouch_models_dir, entry.reference_manifest.as_deref());
            if organized_model.is_file() {
                return crate::retouch_endpoint::RetouchPaths {
                    model: organized_model,
                    report: organized_report,
                    reference_manifest,
                };
            }
            if let Some(legacy) = &entry.legacy_model {
                let legacy_model = retouch_models_dir.join(legacy);
                if legacy_model.is_file() {
                    let mut p = crate::retouch_endpoint::RetouchPaths::from_model(&legacy_model);
                    p.reference_manifest = reference_manifest;
                    return p;
                }
            }
            return crate::retouch_endpoint::RetouchPaths {
                model: organized_model,
                report: organized_report,
                reference_manifest,
            };
        }
    }
    let organized_fallback = retouch_models_dir
        .join("retouch")
        .join(format!("{preset_key}.onnx"));
    if organized_fallback.is_file() {
        return crate::retouch_endpoint::RetouchPaths::from_model(organized_fallback);
    }
    crate::retouch_endpoint::RetouchPaths::from_model(
        retouch_models_dir.join(format!("{preset_key}.onnx")),
    )
}

fn resolve_reference_manifest(
    retouch_models_dir: &Path,
    configured_rel: Option<&str>,
) -> Option<PathBuf> {
    let rel = configured_rel?;
    let primary = retouch_models_dir.join(rel);
    if primary.is_file() {
        return Some(primary);
    }
    // Support older `../data/pairs/<slug>/manifest.json` or `../data/pairs-<slug>/manifest.json` layouts.
    if let Some(suffix) = rel.rsplit("pairs/").next() {
        for fallback in [
            retouch_models_dir.join(format!("../data/pairs/{suffix}")),
            retouch_models_dir.join(format!("../data/pairs-{suffix}")),
        ] {
            if fallback.is_file() {
                return Some(fallback);
            }
        }
    }
    Some(primary)
}

/// Relocate legacy absolute paths saved inside immutable SHA-locked manifests/reports
/// (e.g. `/workspace/project/evaluations/...` or `.../data/pairs-...`)
/// into the active repository/ML workspace without touching the hashed JSON bytes.
pub fn relocate_legacy_ml_path(recorded: &str, hints: &[&Path]) -> PathBuf {
    let raw = Path::new(recorded);
    if raw.is_file() {
        return raw.to_path_buf();
    }

    if let Some(idx) = recorded.find("evaluations/") {
        let suffix = &recorded[idx + "evaluations/".len()..];
        for hint in hints {
            for ancestor in hint.ancestors().take(6) {
                for prefix in ["evaluations", "ml/evaluations"] {
                    let cand = ancestor.join(prefix).join(suffix);
                    if cand.is_file() {
                        return cand;
                    }
                }
            }
        }
        if let Ok(cfg) = load_config() {
            if let Some(ev_dir) = &cfg.evaluations_dir {
                let cand = PathBuf::from(ev_dir).join(suffix);
                if cand.is_file() {
                    return cand;
                }
            }
        }
    }

    if let Some(idx) = recorded.find("data/pairs-") {
        let suffix = &recorded[idx + "data/pairs-".len()..];
        for hint in hints {
            for ancestor in hint.ancestors().take(6) {
                for prefix in ["data/pairs", "ml/data/pairs"] {
                    let cand = ancestor.join(prefix).join(suffix);
                    if cand.is_file() {
                        return cand;
                    }
                }
                for shared in ["data/shared", "ml/data/shared"] {
                    let cand = ancestor.join(shared).join(format!("pairs-{suffix}"));
                    if cand.is_file() {
                        return cand;
                    }
                }
                for models_base in ["data/models", "ml/data/models"] {
                    let dir = ancestor.join(models_base);
                    if let Ok(entries) = std::fs::read_dir(&dir) {
                        for entry in entries.flatten() {
                            let cand = entry.path().join("pairs").join(suffix);
                            if cand.is_file() {
                                return cand;
                            }
                        }
                    }
                }
            }
        }
    }

    raw.to_path_buf()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_model_paths_config_validates_all_models_and_retouch_entries() {
        let cfg = load_config().expect("load embedded model-paths.json");
        assert_eq!(cfg.schema_version, 1);
        assert!(cfg.pretrained.contains_key("scrfd"));
        assert!(cfg.pretrained.contains_key("pose_topdown"));
        assert!(cfg.custom.contains_key("body_parser"));
        assert!(cfg.custom.contains_key("face_parser"));
        assert!(cfg.custom.contains_key("pm_landmark_142"));
        assert!(cfg.custom.contains_key("pm_landmark_ext52"));
        let condition = &cfg.custom["body_condition"];
        assert!(!condition.required);
        assert_eq!(condition.filename, crate::body_condition_v1::MODEL_FILENAME);
        assert_eq!(condition.path, "custom/body_condition.onnx");
        assert!(!Path::new(&condition.path).is_absolute());
        assert_eq!(condition.manifest_id.as_deref(), Some("body-condition"));
        for key in ["body_shaping", "body_shaping_local"] {
            let entry = &cfg.custom[key];
            assert!(!entry.required);
            assert_eq!(entry.filename, format!("{key}.onnx"));
            assert_eq!(entry.path, format!("custom/{key}.onnx"));
        }
        assert_eq!(cfg.retouch_models.len(), 48);
        for key in [
            "face_blemish",
            "face_wrinkles",
            "face_textured_smooth",
            "face_neutral_gray",
            "face_deoil",
            "face_mole",
            "face_skin_unify",
            "body_neutral_gray",
            "body_skin_unify",
            "foot_veins",
            "stretch_marks",
            "teeth_repair",
            "eyelid_enhance",
            "eyelid_remover",
            "eyelid_generator",
            "makeup_removal",
            "clavicle_enhance",
            "plump",
            "jawline_enhance",
            "tattoo_remove",
            "eye_redness",
            "eye_whiten",
            "eye_bag",
            "eye_dark_circles",
            "hand_veins",
            "hand_neutral",
            "glasses_glare",
            "lip_wrinkles",
            "neck_wrinkles",
            "double_chin",
            "armpit_fold",
            "hair_flyaway",
            "clothes_wrinkle_guide",
            "clothes_wrinkle_repair",
        ] {
            assert!(
                cfg.retouch_models.contains_key(key),
                "missing retouch model entry {key}"
            );
        }
    }

    #[test]
    fn existing_invalid_model_paths_are_preserved_for_strict_load_errors() {
        let tmp = std::env::temp_dir().join(format!("pm-model-paths-invalid-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let filename = crate::body_shaping_v1::MODEL_FILENAME;
        let organized = target_model_file(&tmp, filename);
        let flat = tmp.join(filename);
        std::fs::create_dir_all(&organized).unwrap();
        std::fs::write(&flat, b"fallback must not hide invalid organized path").unwrap();
        assert_eq!(resolve_model_file(&tmp, filename), organized);
        std::fs::remove_dir(&organized).unwrap();
        assert_eq!(resolve_model_file(&tmp, filename), flat);
        std::fs::remove_file(&flat).unwrap();
        std::fs::create_dir(&flat).unwrap();
        assert_eq!(resolve_model_file(&tmp, filename), flat);
        #[cfg(unix)] {
            std::os::unix::fs::symlink("missing.onnx", &organized).unwrap();
            assert_eq!(resolve_model_file(&tmp, filename), organized);
        }
        std::fs::remove_dir_all(tmp).unwrap();
    }

    #[test]
    fn resolves_organized_then_flat_fallback() {
        let tmp = std::env::temp_dir().join(format!("pm-model-paths-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let organized = tmp.join("pretrained/face/scrfd_2.5g_bnkps.onnx");
        std::fs::create_dir_all(organized.parent().unwrap()).unwrap();
        std::fs::write(&organized, b"ok").unwrap();
        assert_eq!(
            resolve_model_file(&tmp, "scrfd_2.5g_bnkps.onnx"),
            organized
        );
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
