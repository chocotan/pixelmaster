//! Dedicated retouch adapters own their role and template aliases. This module
//! owns directory precedence and the set of files required before first use.
use super::ModelCatalogSnapshot;
use crate::{cw_v6, eyelid_v2, jw_v6, qyg_v21, skin_db, sxb_v2, wrinkles_323};
use anyhow::{ensure, Context, Result};
use std::path::{Path, PathBuf};

pub(crate) fn native_file(dir: &Path, filename: &str) -> Option<PathBuf> {
    native_file_by_directory(dir, &[filename])
}

/// Search each directory in turn. An invalid installed file must not be
/// masked by a different file in the legacy flat layout.
pub(crate) fn native_file_by_directory(dir: &Path, filenames: &[&str]) -> Option<PathBuf> {
    let organized = dir.join("retouch");
    for root in [organized.as_path(), dir] {
        for filename in filenames {
            let path = root.join(filename);
            match path.symlink_metadata() {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(_) => return None,
                Ok(meta) if meta.is_symlink() => {
                    let actual = path.canonicalize().ok()?;
                    if !actual.starts_with(dir.canonicalize().ok()?) {
                        return None;
                    }
                    let target = actual.metadata().ok()?;
                    return (target.is_file() && target.len() > 0).then_some(path);
                }
                Ok(meta) => return (meta.is_file() && meta.len() > 0).then_some(path),
            }
        }
    }
    None
}

/// A nonstandard catalog binding is authoritative. Only the conventional
/// adapter layout supports historical filename-only model directories.
pub(crate) fn native_model(dir: &Path, preset: &str, filename: &str) -> Option<PathBuf> {
    let catalog = ModelCatalogSnapshot::capture_runtime().ok()?;
    if let Some(entry) = catalog.config().retouch_models.get(preset) {
        if entry.development_only {
            return None;
        }
        if entry.model.strip_prefix("retouch/") != Some(filename) {
            return catalog.verified_retouch_binding(dir, preset).ok().map(|b| b.path);
        }
    }
    native_file(dir, filename)
}

fn verify_files<const N: usize>(
    dir: &Path,
    key: &str,
    files: Option<[PathBuf; N]>,
    required: &str,
) -> Result<()> {
    let files = files.with_context(|| format!("{key}: missing or invalid {required}"))?;
    let root = dir.canonicalize()?;
    for path in files {
        let actual = path.canonicalize().with_context(|| format!("{key}: {}", path.display()))?;
        ensure!(actual.starts_with(&root), "{key}: {} outside model root", path.display());
        crate::model_manifest::verify_regular_nonempty_file(&actual)?;
    }
    Ok(())
}

/// The same files must be present during native alignment and represented in
/// both the fast preview stamp and the persisted effect identity.
pub fn textured_companions(model: &Path) -> [(&'static str, PathBuf); 2] {
    [
        ("face_textured_smooth_template", model.with_extension("template.json")),
        ("face_textured_smooth_report", model.with_extension("onnx.export.json")),
    ]
}

impl ModelCatalogSnapshot {
    /// Check the actual native inputs, including legacy template choices, or
    /// the configured graph for an ordinary preset. Release verification is
    /// independent and still requires the published names and content hashes.
    pub fn verify_retouch_inputs(&self, dir: &Path, key: &str) -> Result<()> {
        let _guard = self.enter();
        let aligned = "model or alignment template";
        match key {
            "face_wrinkles" => verify_files(dir, key, wrinkles_323::installed_files(dir), aligned),
            "lip_wrinkles" => verify_files(dir, key, cw_v6::installed_files(dir), aligned),
            "neck_wrinkles" => verify_files(dir, key, jw_v6::installed_files(dir), "coarse or detail model"),
            "face_deoil" => verify_files(dir, key, qyg_v21::installed_files(dir), aligned),
            "face_neutral_gray" => {
                for role in [skin_db::Role::Flat768, skin_db::Role::Stereo768] {
                    verify_files(dir, key, skin_db::installed_files(dir, role), aligned)?;
                }
                Ok(())
            }
            "double_chin" => verify_files(
                dir, key, sxb_v2::installed_files(dir), "fold model, shadow model or template",
            ),
            "eyelid_enhance" => verify_files(
                dir, key, eyelid_v2::installed_files(dir), "remover, generator or template",
            ),
            "face_textured_smooth" => {
                let model = super::resolve_retouch_paths(dir, key).model;
                let [(_, template), (_, report)] = textured_companions(&model);
                verify_files(dir, key, Some([model, template, report]), "model, template or report")
            }
            _ => self.verified_retouch_binding(dir, key).map(|_| ()).map_err(anyhow::Error::msg),
        }
    }
}
