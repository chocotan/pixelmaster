//! Atomic backup publication, discovery, retirement and relinking.
use super::{header, incomplete_recovery_message, sync_parent_dir, Document, FileStamp};
use crate::i18n::{is_en, tr};
use anyhow::{ensure, Context, Result};
use std::{
    fs,
    io::BufReader,
    path::{Path, PathBuf},
    time::SystemTime,
};

// Legacy clients delete an unreadable .autosave before opening the main
// project. Give each new container a separate recovery file as well.
fn autosave_paths(project_path: &Path) -> [PathBuf; 3] {
    [".autosave", ".autosave.v3", ".autosave.v4"].map(|suffix| {
        let mut path = project_path.as_os_str().to_os_string();
        path.push(suffix);
        PathBuf::from(path)
    })
}

pub(super) fn ordered_autosaves(project_path: &Path) -> [(Option<SystemTime>, PathBuf); 3] {
    let mut files = autosave_paths(project_path).map(|path| {
        let modified = fs::symlink_metadata(&path)
            .ok()
            .filter(|meta| meta.is_file() && meta.len() > 0)
            .and_then(|meta| meta.modified().ok());
        (modified, path)
    });
    // Stable order prefers the newest format for identical nonempty timestamps.
    files.reverse();
    files.sort_by_key(|(stamp, _)| std::cmp::Reverse(*stamp));
    files
}

pub(crate) fn autosave_path(project_path: &Path) -> PathBuf {
    let [(_, newest), ..] = ordered_autosaves(project_path);
    newest
}

pub(crate) fn has_valid_autosave(project_path: &Path, project_stamp: &FileStamp) -> bool {
    let [(Some(modified), path), ..] = ordered_autosaves(project_path) else {
        return false;
    };
    modified >= project_stamp.modified
        && fs::File::open(path)
            .ok()
            .and_then(|file| header(BufReader::new(file)).ok())
            .is_some()
}

fn remove_autosave_file(sidecar: &Path) -> Result<()> {
    match fs::remove_file(sidecar) {
        Ok(()) => {
            if let Some(dir) = sidecar.parent() {
                sync_parent_dir(dir);
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(err).with_context(|| {
                if is_en() {
                    format!("Failed to remove autosave backup {}", sidecar.display())
                } else {
                    format!("删除自动备份失败 {}", sidecar.display())
                }
            })
        }
    }
    Ok(())
}

pub(crate) fn remove_autosave_for(project_path: &Path) -> Result<()> {
    for sidecar in autosave_paths(project_path) {
        remove_autosave_file(&sidecar)?;
    }
    Ok(())
}

pub(crate) fn rename_autosave_for(old_path: &Path, new_path: &Path) {
    for (old, new) in autosave_paths(old_path)
        .into_iter()
        .zip(autosave_paths(new_path))
    {
        if old.is_file() && fs::rename(&old, &new).is_ok() {
            if let Some(dir) = new.parent() {
                sync_parent_dir(dir);
            }
        }
    }
}

impl Document {
    pub(crate) fn save_autosave(mut self, generation: u64) -> Result<bool> {
        ensure!(
            !self.incomplete_recovery,
            "{}",
            incomplete_recovery_message()
        );
        let path = self
            .project
            .path
            .clone()
            .with_context(|| tr("项目缺少保存路径"))?;
        let dir = path.parent().with_context(|| tr("缺少项目目录"))?;
        let sidecars = autosave_paths(&path);
        let [_, _, sidecar] = &sidecars;
        let tmp = Self::encode(&mut self.project, dir)?;
        let disk = self.disk.lock().unwrap_or_else(|e| e.into_inner());
        if generation != disk.generation {
            return Ok(false);
        }
        disk.stamp.check_project(&path)?;
        tmp.persist(sidecar).with_context(|| {
            if is_en() {
                format!("Failed to write autosave backup {}", sidecar.display())
            } else {
                format!("写入自动备份失败 {}", sidecar.display())
            }
        })?;
        sync_parent_dir(dir);
        // Promote before retiring the previous format so a crash cannot
        // discard the only durable copy of the user’s edits.
        for previous in &sidecars {
            if previous != sidecar {
                remove_autosave_file(previous)?;
            }
        }
        Ok(true)
    }
}
